//! throughput [log rows] [width] [log blowup] [repeats]: the metric to improve. One table's coset low-degree
//! extension and BLAKE2s Merkle commitment (what a block proof does to every table, about 80% of its work), on the
//! CPU with Plonky3 and through pq-gpu-prover, as extended cells per second. The roots must be equal.
//! Defaults: 2^20 rows of 1968 columns (the block circuit's BLAKE2s table), blowup 2, 3 repeats.
use std::time::Instant;

use p3_commit::Mmcs;
use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_koala_bear::KoalaBear as F;
use p3_matrix::bitrev::BitReversibleMatrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use pq_blake2s_hash::Blake2sHash;
use pq_gpu_prover::{TreeCompress, TreeHash};

type Tree = MerkleTreeMmcs<F, u8, TreeHash, TreeCompress, 2, 32>;

fn run(trace: &RowMajorMatrix<F>, log_blowup: usize) -> (f64, [u8; 32]) {
    let mmcs = Tree::new(SerializingHasher::new(Blake2sHash), CompressionFunctionFromHasher::new(Blake2sHash), 0);
    let start = Instant::now();
    let lde = Radix2DitParallel::<F>::default()
        .coset_lde_batch(trace.clone(), log_blowup, F::GENERATOR)
        .bit_reverse_rows()
        .to_row_major_matrix();
    let (root, _tree) = mmcs.commit(vec![lde]);
    let secs = start.elapsed().as_secs_f64();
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
    println!("table 2^{log_rows} x {width}, blowup {}: {cells:.2} billion extended cells", 1 << log_blowup);
    let mut roots = Vec::new();
    for (name, gpu) in [("cpu", false), ("pq-gpu-prover", true)] {
        if gpu {
            pq_gpu_prover::set_min_words(0);
            pq_gpu_prover::enable();
        }
        let mut best = f64::MAX;
        for _ in 0..repeats {
            let (secs, root) = run(&trace, log_blowup);
            best = best.min(secs);
            roots.push(root);
        }
        if gpu {
            pq_gpu_prover::disable();
        }
        println!("{name}: best {best:.3} s, {:.3} billion cells/s", cells / best);
    }
    assert!(roots.windows(2).all(|w| w[0] == w[1]), "the roots differ");
    println!("roots equal: {}", roots[0].iter().map(|b| format!("{b:02x}")).collect::<String>());
}
