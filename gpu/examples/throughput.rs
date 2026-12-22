//! throughput [log rows] [width] [log blowup] [repeats]: the metric to improve. One table's coset low-degree
//! extension and BLAKE2s Merkle commitment (what a block proof does to every table, about 80% of its work), on the
//! CPU with Plonky3 and through pq-gpu-prover, as extended cells per second. The roots must be equal.
//! It is the PCS commit the prover makes (TwoAdicFriPcs::commit), run three ways: Plonky3 on the CPU, the GPU hooks
//! (`enable`, the extension copied back), and kept on the card (`enable_resident`, as a GPU prover runs).
//! Defaults: 2^20 rows of 1968 columns (the block circuit's BLAKE2s table), blowup 2, 3 repeats.
use std::time::Instant;

use p3_commit::{ExtensionMmcs, Pcs};
use p3_field::extension::BinomialExtensionField;
use p3_fri::{FriParameters, TwoAdicFriPcs};
use p3_dft::Radix2DitParallel;
use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::KoalaBear as F;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use pq_blake2s_hash::Blake2sHash;
use pq_gpu_prover::{TreeCompress, TreeHash};

type Tree = MerkleTreeMmcs<F, u8, TreeHash, TreeCompress, 2, 32>;

type EF = BinomialExtensionField<F, 8>;
type Ch = pq_blake2s_hash::challenger::Blake2sChallenger<F>;
type ThePcs = TwoAdicFriPcs<F, Radix2DitParallel<F>, Tree, ExtensionMmcs<F, EF, Tree>>;

fn tree() -> Tree {
    Tree::new(SerializingHasher::new(Blake2sHash), CompressionFunctionFromHasher::new(Blake2sHash), 0)
}

fn run(trace: &RowMajorMatrix<F>, log_blowup: usize) -> (f64, [u8; 32]) {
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
    let domain = <ThePcs as Pcs<EF, Ch>>::natural_domain_for_degree(&pcs, trace.height());
    let input = trace.clone();
    let start = Instant::now();
    let (root, data) = <ThePcs as Pcs<EF, Ch>>::commit(&pcs, vec![(domain, input)]).expect("commit");
    let secs = start.elapsed().as_secs_f64();
    drop(data);
    (secs, root.as_ref()[0].into())
}

fn main() {
    let arg = |i: usize, d: usize| std::env::args().nth(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (log_rows, width, log_blowup, repeats) = (arg(1, 20), arg(2, 1968), arg(3, 1), arg(4, 3));
    let mut x = 1u32;
    let values: Vec<F> = (0..width << log_rows)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            F::from_u32(x % 0x7f00_0001)
        })
        .collect();
    let trace = RowMajorMatrix::new(values, width);
    let cells = ((width << (log_rows + log_blowup)) as f64) / 1e9;
    {
        let copy = trace.clone();
        let start = Instant::now();
        drop(copy);
        println!("  freeing one copy of the trace: {:.3} s", start.elapsed().as_secs_f64());
    }
    println!("table 2^{log_rows} x {width}, blowup {}: {cells:.2} billion extended cells", 1 << log_blowup);
    let mut roots = Vec::new();
    for (name, mode) in [("cpu", 0), ("pq-gpu-prover", 1), ("pq-gpu-prover resident", 2)] {
        let gpu = mode > 0;
        if mode == 1 {
            pq_gpu_prover::set_min_words(0);
            pq_gpu_prover::enable();
        } else if mode == 2 {
            pq_gpu_prover::set_min_words(0);
            pq_gpu_prover::enable_resident();
        }
        let before = pq_gpu_prover::c_times();
        let rust_before = pq_gpu_prover::times();
        let mut best = f64::MAX;
        for _ in 0..repeats {
            let (secs, root) = run(&trace, log_blowup);
            best = best.min(secs);
            roots.push(root);
        }
        if gpu {
            pq_gpu_prover::disable();
            // Seconds in the C code a run (csrc/p3gpu.cu's timers), the rest being Rust and Plonky3 on the CPU.
            let after = pq_gpu_prover::c_times();
            let t: Vec<f64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
            let r = repeats as f64;
            println!(
                "  per run: LDE copy in {:.3} s, LDE kernels {:.3} s, LDE copy out {:.3} s, upload {:.3} s, tree kernels {:.3} s, tree copy out {:.3} s",
                t[0] / r, t[1] / r, t[2] / r, t[3] / r, t[4] / r, t[5] / r
            );
            let rt = pq_gpu_prover::times();
            println!(
                "  per run, Rust side: LDE calls {:.3} s, tree rows {:.3} s, tree calls {:.3} s, waiting for a slot {:.3} s",
                (rt[0] - rust_before[0]) / r, (rt[1] - rust_before[1]) / r, (rt[2] - rust_before[2]) / r, (rt[3] - rust_before[3]) / r
            );
        }
        println!("{name}: best {best:.3} s, {:.3} billion cells/s", cells / best);
    }
    assert!(roots.windows(2).all(|w| w[0] == w[1]), "the roots differ");
    println!("roots equal: {}", roots[0].iter().map(|b| format!("{b:02x}")).collect::<String>());
}
