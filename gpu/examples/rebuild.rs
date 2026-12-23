//! rebuild [log rows] [log blowup] [slice columns] [check] [repeats]: the Merkle root of the block circuit's BLAKE2s
//! table with its extension rebuilt from the compression inputs in column slices, never kept whole
//! (pq_gpu_prover::blake2s_table_rebuild_commit, docs/rebuild-on-card.md), timed. check 1: the root must equal
//! blake2s_table_commit's (the whole extension on the card, so up to about 2^20 rows on a 24 GB card); check 2: it
//! must equal Plonky3's TwoAdicFriPcs::commit on the CPU (the table and its extension in host memory); 0: no check.
//! Defaults: 2^20 rows, blowup 2, 128-column slices, check 1, 3 repeats.
use std::time::Instant;

use p3_circuit::ops::Blake2sCompressCircuitRow;
use p3_circuit_prover::air::blake2s_air::Blake2sCompressAir;
use p3_commit::{ExtensionMmcs, Pcs};
use p3_dft::Radix2DitParallel;
use p3_field::extension::BinomialExtensionField;
use p3_fri::{FriParameters, TwoAdicFriPcs};
use p3_koala_bear::KoalaBear as F;
use p3_matrix::Matrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use pq_blake2s_hash::Blake2sHash;
use pq_gpu_prover::{BLAKE2S_TABLE_ROWS, TreeCompress, TreeHash};

type Tree = MerkleTreeMmcs<F, u8, TreeHash, TreeCompress, 2, 32>;
type EF = BinomialExtensionField<F, 8>;
type Ch = pq_blake2s_hash::challenger::Blake2sChallenger<F>;
type ThePcs = TwoAdicFriPcs<F, Radix2DitParallel<F>, Tree, ExtensionMmcs<F, EF, Tree>>;

fn tree() -> Tree {
    Tree::new(SerializingHasher::new(Blake2sHash), CompressionFunctionFromHasher::new(Blake2sHash), 0)
}

fn inputs(n: usize, seed: u32) -> Vec<[u32; 28]> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            core::array::from_fn(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x
            })
        })
        .collect()
}

fn cpu_root(inputs: &[[u32; 28]], height: usize, log_blowup: usize) -> (f64, [u8; 32]) {
    let ops: Vec<Blake2sCompressCircuitRow> = inputs
        .iter()
        .map(|i| Blake2sCompressCircuitRow { input_wids: Vec::new(), output_wids: Vec::new(), input: *i })
        .collect();
    let fri = FriParameters {
        log_blowup,
        log_final_poly_len: 4,
        max_log_arity: 2,
        num_queries: 100,
        batch_proof_of_work_bits: 0,
        commit_proof_of_work_bits: 0,
        query_proof_of_work_bits: 0,
        mmcs: ExtensionMmcs::new(tree()),
    };
    let pcs = ThePcs::new(Radix2DitParallel::default(), tree(), fri);
    let start = Instant::now();
    let trace = Blake2sCompressAir::<F, 8>::trace_to_matrix(&ops, height);
    let domain = <ThePcs as Pcs<EF, Ch>>::natural_domain_for_degree(&pcs, trace.height());
    let (root, data) = <ThePcs as Pcs<EF, Ch>>::commit(&pcs, vec![(domain, trace)]).expect("commit");
    let secs = start.elapsed().as_secs_f64();
    drop(data);
    (secs, root.as_ref()[0].into())
}

fn hex(b: &[u8; 32]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("a number")).collect();
    let log_rows = args.first().copied().unwrap_or(20);
    let log_blowup = args.get(1).copied().unwrap_or(1);
    let slice = args.get(2).copied().unwrap_or(128) as u32;
    let check = args.get(3).copied().unwrap_or(1);
    let repeats = args.get(4).copied().unwrap_or(3);

    let height = 1usize << log_rows;
    let inp = inputs(height / BLAKE2S_TABLE_ROWS, 11);
    let cells = ((pq_gpu_prover::BLAKE2S_TABLE_WIDTH << (log_rows + log_blowup)) as f64) / 1e9;
    println!(
        "table 2^{log_rows} x {}, {} compressions, blowup {}, {slice}-column slices: {cells:.2} billion extended cells",
        pq_gpu_prover::BLAKE2S_TABLE_WIDTH,
        inp.len(),
        1 << log_blowup
    );
    let mut best = f64::MAX;
    let mut root = [0u8; 32];
    for _ in 0..repeats {
        let start = Instant::now();
        root = pq_gpu_prover::blake2s_table_rebuild_commit(&inp, height, log_blowup, slice).expect("rebuilt commit");
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("rebuilt from inputs on the card: best {best:.3} s, {:.3} billion cells/s, root {}", cells / best, hex(&root));
    match check {
        1 => {
            let whole = pq_gpu_prover::blake2s_table_commit(&inp, height, log_blowup).expect("whole commit on the card");
            assert_eq!(root, whole, "the root differs from the whole extension's on the card");
            println!("root equals the whole extension's on the card");
        }
        2 => {
            let (s, cpu) = cpu_root(&inp, height, log_blowup);
            println!("cpu: {s:.3} s, {:.3} billion cells/s", cells / s);
            assert_eq!(root, cpu, "the root differs from the CPU's");
            println!("root equals the CPU's (Plonky3 TwoAdicFriPcs::commit)");
        }
        _ => {}
    }
}
