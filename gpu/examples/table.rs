//! table [log rows] [log blowup] [repeats]: the block circuit's BLAKE2s table from its compression inputs to the
//! Merkle root a prover commits to, as extended cells per second. On the CPU: Blake2sCompressAir::trace_to_matrix,
//! then Plonky3's TwoAdicFriPcs::commit. On the GPU: only the 112-byte inputs go to the card, which builds the table,
//! extends it and builds the tree (pq_gpu_prover::blake2s_table_commit). The roots must be equal, and first the
//! table built on the card must equal the prover's, cell for cell, on a small case.
//! Defaults: 2^20 rows (104,857 compressions), blowup 2, 3 repeats.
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

fn ops(inputs: &[[u32; 28]]) -> Vec<Blake2sCompressCircuitRow> {
    inputs
        .iter()
        .map(|i| Blake2sCompressCircuitRow { input_wids: Vec::new(), output_wids: Vec::new(), input: *i })
        .collect()
}

/// The CPU prover's way: build the table, then commit to it. Seconds and root.
fn cpu(ops: &[Blake2sCompressCircuitRow], height: usize, log_blowup: usize) -> (f64, [u8; 32]) {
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
    let trace = Blake2sCompressAir::<F, 8>::trace_to_matrix(ops, height);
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
    let repeats = args.get(2).copied().unwrap_or(3);

    // The table built on the card is the prover's, cell for cell.
    let small = inputs(400, 7);
    let want = Blake2sCompressAir::<F, 8>::trace_to_matrix(&ops(&small), 1 << 12);
    let got = pq_gpu_prover::blake2s_table(&small, 1 << 12).expect("the table on the card");
    assert_eq!(want.width(), pq_gpu_prover::BLAKE2S_TABLE_WIDTH);
    if let Some(i) = want.values.iter().zip(&got).position(|(a, b)| a != b) {
        panic!("the table differs at row {} column {}", i / want.width(), i % want.width());
    }
    println!("table built on the card equals Blake2sCompressAir::trace_to_matrix (2^12 rows)");

    let height = 1usize << log_rows;
    let inp = inputs(height / BLAKE2S_TABLE_ROWS, 11);
    let ops = ops(&inp);
    let cells = ((pq_gpu_prover::BLAKE2S_TABLE_WIDTH << (log_rows + log_blowup)) as f64) / 1e9;
    println!(
        "table 2^{log_rows} x {}, {} compressions, blowup {}: {cells:.2} billion extended cells",
        pq_gpu_prover::BLAKE2S_TABLE_WIDTH,
        inp.len(),
        1 << log_blowup
    );
    let mut best = f64::MAX;
    let mut cpu_root = [0u8; 32];
    for _ in 0..repeats {
        let (s, r) = cpu(&ops, height, log_blowup);
        best = best.min(s);
        cpu_root = r;
    }
    println!("cpu from inputs: best {best:.3} s, {:.3} billion cells/s", cells / best);
    let mut best = f64::MAX;
    let mut gpu_root = [0u8; 32];
    for _ in 0..repeats {
        let start = Instant::now();
        gpu_root = pq_gpu_prover::blake2s_table_commit(&inp, height, log_blowup).expect("commit on the card");
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("pq-gpu-prover from inputs: best {best:.3} s, {:.3} billion cells/s", cells / best);
    assert_eq!(cpu_root, gpu_root, "the roots differ");
    println!("roots equal: {}", hex(&cpu_root));
}
