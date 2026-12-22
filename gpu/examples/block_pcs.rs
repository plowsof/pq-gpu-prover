//! block_pcs [cpu|gpu] [shrink] [repeats]: the block proof's main-trace commitment and its opening, alone, to
//! time them in seconds instead of in a whole proof. The six main tables of the 42-transfer block (heights 2^11,
//! 2^13, 2^21, 2^23, 2^17, 2^5; widths 8, 64, 920, 1968, 8, 16) with random values, committed with the block
//! proof's PCS (TwoAdicFriPcs, blowup 2, BLAKE2s tree, 214 queries, 24 bits of grinding) and opened at a random
//! point and its next row, as the prover opens them. `shrink` takes that many bits off every height (to try it on
//! a small machine); BLOCK_PCS_NO_OPEN=1 times the commitment only. Prints the seconds of each phase, the root and a digest of the opened values, to compare the two modes.
use std::time::Instant;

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
use pq_gpu_prover::{TreeCompress, TreeHash};
use rayon::prelude::*;

type Tree = MerkleTreeMmcs<F, u8, TreeHash, TreeCompress, 2, 32>;
type EF = BinomialExtensionField<F, 8>;
type Ch = pq_blake2s_hash::challenger::Blake2sChallenger<F>;
type ThePcs = TwoAdicFriPcs<F, Radix2DitParallel<F>, Tree, ExtensionMmcs<F, EF, Tree>>;

const TABLES: [(usize, usize); 6] = [(11, 8), (13, 64), (21, 920), (23, 1968), (17, 8), (5, 16)];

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

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "gpu".into());
    let arg = |i: usize, d: usize| std::env::args().nth(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (shrink, repeats) = (arg(2, 0), arg(3, 1));
    let fri = FriParameters {
        log_blowup: 1,
        log_final_poly_len: 4,
        max_log_arity: 2,
        num_queries: 214,
        batch_proof_of_work_bits: 0,
        commit_proof_of_work_bits: 0,
        query_proof_of_work_bits: 24,
        mmcs: ExtensionMmcs::new(tree()),
    };
    let pcs = ThePcs::new(Radix2DitParallel::default(), tree(), fri);
    if mode == "gpu" {
        pq_gpu_prover::enable();
    }
    for rep in 0..repeats {
        // made again each run rather than cloned: one copy of the traces at a time
        let t = Instant::now();
        let tables: Vec<RowMajorMatrix<F>> = TABLES
            .iter()
            .enumerate()
            .map(|(i, &(lh, w))| random(lh.saturating_sub(shrink).max(5), w, i as u32 + 1))
            .collect();
        let gb: f64 = tables.iter().map(|m| m.values.len() as f64 * 4e-9).sum();
        println!("{mode}: six tables, {gb:.1} GB of traces, made in {:.1} s", t.elapsed().as_secs_f64());
        let evals: Vec<_> = tables
            .into_iter()
            .map(|m| (<ThePcs as Pcs<EF, Ch>>::natural_domain_for_degree(&pcs, m.values.len() / m.width), m))
            .collect();
        let domains: Vec<_> = evals.iter().map(|e| e.0).collect();
        eprintln!("commit starts at {:.2}", pq_gpu_prover::clock_seconds());
        let c0 = pq_gpu_prover::c_times();
        let f0 = pq_gpu_prover::prefault_seconds();
        let t = Instant::now();
        let (root, data) = <ThePcs as Pcs<EF, Ch>>::commit(&pcs, evals).expect("commit");
        let commit = t.elapsed().as_secs_f64();
        let c1 = pq_gpu_prover::c_times();
        let zeta = EF::from_basis_coefficients_fn(|i| F::from_u32(0x1234_5678 + 7 * i as u32));
        let points: Vec<Vec<EF>> = domains.iter().map(|d| vec![zeta, d.next_point(zeta).unwrap()]).collect();
        if std::env::var_os("BLOCK_PCS_NO_OPEN").is_some() {
            let t = Instant::now();
            drop(data);
            println!(
                "{mode} run {rep}: commit {commit:.2} s, free {:.2} s; root {:02x}{:02x}{:02x}{:02x}",
                t.elapsed().as_secs_f64(), root.as_ref()[0][0], root.as_ref()[0][1], root.as_ref()[0][2], root.as_ref()[0][3]
            );
            let r: Vec<f64> = c1.iter().zip(c0).map(|(a, b)| a - b).collect();
            println!(
                "  columns: gathering {:.2}, waiting for a stage {:.2}, scattering {:.2}, waiting for a piece {:.2}; LDE kernels on the device {:.2}; touching output pages first {:.2}",
                r[9], r[10], r[11], r[12], r[13], pq_gpu_prover::prefault_seconds() - f0
            );
            continue;
        }
        let mut ch = Ch::new(Vec::new());
        let t = Instant::now();
        let (opened, proof) = <ThePcs as Pcs<EF, Ch>>::open(&pcs, vec![OpeningRequest { prover_data: &data, points }], &mut ch)
            .expect("open");
        let open = t.elapsed().as_secs_f64();
        let t = Instant::now();
        drop(data);
        let free = t.elapsed().as_secs_f64();
        let mut h = 0u64;
        for v in opened.iter().flatten().flatten().flatten() {
            let v: &EF = v;
            for c in BasedVectorSpace::<F>::as_basis_coefficients_slice(v) {
                h = h.rotate_left(5) ^ (*c).to_unique_u64_hack();
            }
        }
        // FRI's commitments and final polynomial, which depend on every opening sum, as one number
        let ph = format!("{:?} {:?}", proof.commit_phase_commits, proof.final_poly).bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        drop(proof);
        let r: Vec<f64> = c1.iter().zip(c0).map(|(a, b)| a - b).collect();
        println!(
            "{mode} run {rep}: commit {commit:.2} s, open {open:.2} s, free {free:.2} s; root {:02x}{:02x}{:02x}{:02x}, opened values {h:016x}, proof {ph:016x}",
            root.as_ref()[0][0], root.as_ref()[0][1], root.as_ref()[0][2], root.as_ref()[0][3]
        );
        // seconds summed over slots (csrc/p3gpu.cu's timers)
        println!(
            "  C side: LDE in {:.2}, kernel launches {:.2}, out {:.2}; tree in {:.2}, kernels {:.2}, out {:.2}; columns: gathering {:.2}, waiting for a stage {:.2}, scattering {:.2}, waiting for a piece {:.2}; LDE kernels on the device {:.2}; touching output pages first {:.2}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[9], r[10], r[11], r[12], r[13], pq_gpu_prover::prefault_seconds() - f0
        );
    }
}

trait Hack {
    fn to_unique_u64_hack(self) -> u64;
}
impl Hack for F {
    fn to_unique_u64_hack(self) -> u64 {
        use p3_field::PrimeField64;
        self.as_canonical_u64()
    }
}

