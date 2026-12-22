//! rebuild_pcs [shrink] [set] [modes]: the block proof's main-trace and permutation commitments, opened together
//! at a random point and its next row as the prover opens them, with the BLAKE2s table rebuilt from its inputs
//! (`enable_rebuild`, docs/rebuild-on-card.md) against Plonky3 on the CPU: the roots, the opened values and the
//! whole proof must be equal. The BLAKE2s table is a real one (Blake2sCompressAir::trace_to_matrix of random
//! compressions, filled as in a 42-transfer block); the other tables are random.
//! `shrink` takes that many bits off every height (default 9: the BLAKE2s table at 2^14 rows). `set`: block (the
//! main tables of the 42-transfer block, widths 8, 64, 920, 1968, 8, 16, and permutation tables 72 and 464) or b2
//! (only the tables as tall as the BLAKE2s table: 1968 and 72, with two small ones; for full size on a 24 GB card).
//! `modes`: a comma list of cpu, resident (everything kept on the card), rebuild (the BLAKE2s table rebuilt from its
//! inputs) and hosted (rebuilt, and every other matrix kept in host memory); default cpu,resident,rebuild,hosted.
//! The first is the reference. P3GPU_REBUILD_CHECK=1 checks every row of the table against its inputs.
use std::time::Instant;

use p3_circuit::ops::Blake2sCompressCircuitRow;
use p3_circuit_prover::air::blake2s_air::Blake2sCompressAir;
use p3_commit::{ExtensionMmcs, OpeningRequest, Pcs, PolynomialSpace};
use p3_dft::Radix2DitParallel;
use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use p3_fri::{FriParameters, TwoAdicFriPcs};
use p3_koala_bear::KoalaBear as F;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use pq_blake2s_hash::Blake2sHash;
use pq_gpu_prover::{TreeCompress, TreeHash, BLAKE2S_TABLE_ROWS, BLAKE2S_TABLE_WIDTH};
use rayon::prelude::*;

type Tree = MerkleTreeMmcs<F, u8, TreeHash, TreeCompress, 2, 32>;
type EF = BinomialExtensionField<F, 8>;
type Ch = pq_blake2s_hash::challenger::Blake2sChallenger<F>;
type ThePcs = TwoAdicFriPcs<F, Radix2DitParallel<F>, Tree, ExtensionMmcs<F, EF, Tree>>;

fn tree() -> Tree {
    Tree::new(SerializingHasher::new(Blake2sHash), CompressionFunctionFromHasher::new(Blake2sHash), 0)
}

fn random(log_h: usize, w: usize, seed: u32) -> RowMajorMatrix<F> {
    let mut v = F::zero_vec(w << log_h);
    v.par_chunks_mut(1 << 16).enumerate().for_each(|(i, c)| {
        let mut x = seed.wrapping_mul(0x9e37_79b9) ^ (i as u32).wrapping_mul(0x85eb_ca6b) | 1;
        for e in c {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *e = F::from_u32(x % 0x7f00_0001);
        }
    });
    RowMajorMatrix::new(v, w)
}

/// A BLAKE2s table of 2^log_h rows filled as a 42-transfer block fills its 2^23 rows (491,925 compressions).
fn blake2s_table(log_h: usize) -> RowMajorMatrix<F> {
    let h = 1usize << log_h;
    let n = (h as u64 * 491_925 / (1 << 23)) as usize;
    let mut x = 0x2545_f491u32;
    let ops: Vec<Blake2sCompressCircuitRow> = (0..n.min(h / BLAKE2S_TABLE_ROWS))
        .map(|_| Blake2sCompressCircuitRow {
            input_wids: Vec::new(),
            output_wids: Vec::new(),
            input: core::array::from_fn(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x
            }),
        })
        .collect();
    let m = Blake2sCompressAir::<F, 8>::trace_to_matrix(&ops, h);
    assert_eq!(m.values.len(), h * BLAKE2S_TABLE_WIDTH);
    m
}

fn tables(set: &str, shrink: usize, main: bool) -> Vec<RowMajorMatrix<F>> {
    let lh = |l: usize| l.saturating_sub(shrink).max(5);
    let shapes: &[(usize, usize)] = match (set, main) {
        ("b2", true) => &[(11, 8), (23, 1968), (5, 16)],
        ("b2", false) => &[(23, 72)],
        (_, true) => &[(11, 8), (13, 64), (21, 920), (23, 1968), (17, 8), (5, 16)],
        (_, false) => &[(23, 72), (21, 464)],
    };
    shapes
        .iter()
        .enumerate()
        .map(|(i, &(l, w))| if w == BLAKE2S_TABLE_WIDTH { blake2s_table(lh(l)) } else { random(lh(l), w, i as u32 + if main { 1 } else { 11 }) })
        .collect()
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

struct Run {
    roots: Vec<[u8; 4]>,
    opened: Vec<u64>,
    proof: u64,
}

fn run(pcs: &ThePcs, set: &str, shrink: usize, mode: &str) -> Run {
    let t = Instant::now();
    let commits: Vec<Vec<RowMajorMatrix<F>>> = vec![tables(set, shrink, true), tables(set, shrink, false)];
    println!("{mode}: tables made in {:.1} s", t.elapsed().as_secs_f64());
    let mut datas = Vec::new();
    let mut roots = Vec::new();
    let mut points = Vec::new();
    let zeta = EF::from_basis_coefficients_fn(|i| F::from_u32(0x1234_5678 + 7 * i as u32));
    let (s0, p0, _) = pq_gpu_prover::rebuild_stats();
    let t = Instant::now();
    for mats in commits {
        let evals: Vec<_> = mats
            .into_iter()
            .map(|m| (<ThePcs as Pcs<EF, Ch>>::natural_domain_for_degree(pcs, m.values.len() / m.width), m))
            .collect();
        points.push(evals.iter().map(|e| vec![zeta, e.0.next_point(zeta).unwrap()]).collect::<Vec<_>>());
        let (root, data) = <ThePcs as Pcs<EF, Ch>>::commit(pcs, evals).expect("commit");
        let r = root.as_ref()[0];
        roots.push([r[0], r[1], r[2], r[3]]);
        datas.push(data);
    }
    let commit = t.elapsed().as_secs_f64();
    let mut ch = Ch::new(Vec::new());
    let t = Instant::now();
    let reqs = datas.iter().zip(points).map(|(d, p)| OpeningRequest { prover_data: d, points: p }).collect();
    let (opened, proof) = <ThePcs as Pcs<EF, Ch>>::open(pcs, reqs, &mut ch).expect("open");
    let open = t.elapsed().as_secs_f64();
    let (s1, p1, secs) = pq_gpu_prover::rebuild_stats();
    let r = pq_gpu_prover::resident_stats();
    println!(
        "{mode}: commit {commit:.2} s, open {open:.2} s; commits rebuilt {}, rebuild passes {} ({secs:.2} s in all so far); resident commits {}, declined {}, downloads {}, matrices in host memory {}",
        s1 - s0,
        p1 - p0,
        r[0],
        r[1],
        r[2],
        pq_gpu_prover::host_backed_mats()
    );
    let opened_h: Vec<u64> = opened
        .iter()
        .flatten()
        .map(|m| {
            fnv(m.iter().flatten().flat_map(|v: &EF| {
                BasedVectorSpace::<F>::as_basis_coefficients_slice(v)
                    .iter()
                    .flat_map(|c| format!("{c}").into_bytes())
                    .collect::<Vec<u8>>()
            }))
        })
        .collect();
    let bytes = bincode::serde::encode_to_vec(&proof, bincode::config::standard()).expect("proof as bytes");
    println!("{mode}: proof {} bytes", bytes.len());
    let proof_h = fnv(bytes);
    drop(datas);
    Run { roots, opened: opened_h, proof: proof_h }
}

fn main() {
    let shrink = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(9usize);
    let set = std::env::args().nth(2).unwrap_or_else(|| "block".into());
    let modes = std::env::args().nth(3).unwrap_or_else(|| "cpu,resident,rebuild,hosted".into());
    let fri = FriParameters {
        log_blowup: 1,
        log_final_poly_len: 4,
        max_log_arity: 2,
        num_queries: 214,
        // no grinding: its witness may be any that works, and the proofs are compared whole
        batch_proof_of_work_bits: 0,
        commit_proof_of_work_bits: 0,
        query_proof_of_work_bits: 0,
        mmcs: ExtensionMmcs::new(tree()),
    };
    let pcs = ThePcs::new(Radix2DitParallel::default(), tree(), fri);
    let mut first: Option<(String, Run)> = None;
    let mut bad = 0;
    for mode in modes.split(',') {
        match mode {
            "cpu" => pq_gpu_prover::disable(),
            "resident" | "rebuild" | "hosted" => {
                pq_gpu_prover::set_min_words(0);
                pq_gpu_prover::enable_resident();
                pq_gpu_prover::enable_rebuild(if mode == "resident" { usize::MAX } else { 0 });
                pq_gpu_prover::set_host_backed(mode == "hosted");
                pq_gpu_prover::set_resident_bytes(if mode == "hosted" { 0 } else { 18 << 30 });
            }
            m => panic!("unknown mode {m}"),
        }
        let r = run(&pcs, &set, shrink, mode);
        println!(
            "{mode}: roots {}, opened values {:016x}, proof {:016x}",
            r.roots.iter().map(|b| b.iter().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(" "),
            fnv(r.opened.iter().flat_map(|h| h.to_le_bytes())),
            r.proof
        );
        match &first {
            None => first = Some((mode.to_string(), r)),
            Some((m0, r0)) => {
                let same = r.roots == r0.roots && r.opened == r0.opened && r.proof == r0.proof;
                if same {
                    println!("{mode}: equal to {m0} (roots, opened values, proof)");
                } else {
                    bad += 1;
                    println!(
                        "{mode}: DIFFERS from {m0}: roots {}, opened values by matrix {:?}, proof {}",
                        r.roots == r0.roots,
                        r.opened.iter().zip(&r0.opened).map(|(a, b)| a == b).collect::<Vec<_>>(),
                        r.proof == r0.proof
                    );
                }
            }
        }
    }
    pq_gpu_prover::disable();
    assert_eq!(bad, 0, "a mode differs from the first");
}
