//! LDEs too big for the card go through it in column slices, and the tree that commits them takes the leaves the
//! slices made. P3GPU_LDE_SLICE_COLS forces slices here (16 columns), so this runs at any size and on the CPU build;
//! the commitment and the openings must equal Plonky3's.

use p3_commit::Mmcs;
use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
use p3_field::Field;
use p3_koala_bear::KoalaBear;
use p3_matrix::bitrev::BitReversibleMatrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use pq_blake2s_hash::Blake2sHash;
use pq_gpu_prover::{TreeCompress, TreeHash};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

type F = KoalaBear;

fn rand_mat(rng: &mut StdRng, h: usize, w: usize) -> RowMajorMatrix<F> {
    RowMajorMatrix::new((0..h * w).map(|_| rng.random()).collect(), w)
}

#[test]
fn sliced_lde_then_commit_matches() {
    // Set before any hook runs; this test is alone in its process.
    std::env::set_var("P3GPU_LDE_SLICE_COLS", "16");
    pq_gpu_prover::set_min_words(0);
    let dft = Radix2DitParallel::<F>::default();
    let mut rng = StdRng::seed_from_u64(7);
    // widths: whole slices, a partial last slice, narrower than one slice; a shorter matrix joins higher up
    for (shapes, added, cap) in [
        (vec![(256, 48)], 1, 0),
        (vec![(256, 40), (64, 9)], 2, 0),
        (vec![(128, 9)], 1, 1),
        (vec![(512, 33)], 1, 0),
        (vec![(64, 1968)], 1, 1),
    ] {
        let evals: Vec<_> = shapes.iter().map(|&(h, w)| rand_mat(&mut rng, h, w)).collect();
        let lde = |on: bool| -> Vec<RowMajorMatrix<F>> {
            if on { pq_gpu_prover::enable() } else { pq_gpu_prover::disable() }
            evals
                .iter()
                .map(|m| dft.coset_lde_batch(m.clone(), added, F::GENERATOR).bit_reverse_rows().to_row_major_matrix())
                .collect()
        };
        let mmcs = || MerkleTreeMmcs::<F, u8, TreeHash, TreeCompress, 2, 32>::new(
            SerializingHasher::new(Blake2sHash), CompressionFunctionFromHasher::new(Blake2sHash), cap);
        let cpu = lde(false);
        let (c_cpu, d_cpu) = mmcs().commit(cpu.clone());
        let (sliced, given) = (pq_gpu_prover::sliced_ldes(), pq_gpu_prover::trees_with_given_leaves());
        let gpu = lde(true);
        assert_eq!(cpu, gpu, "LDE differs for {shapes:?}");
        let m = mmcs();
        pq_gpu_prover::enable();
        let (c_gpu, d_gpu) = m.commit(gpu);
        pq_gpu_prover::disable();
        let widest = shapes.iter().filter(|s| s.1 > 0).count();
        assert!(pq_gpu_prover::sliced_ldes() >= sliced + widest, "LDEs did not go through in slices");
        assert_eq!(pq_gpu_prover::trees_with_given_leaves(), given + 1, "the tree did not take the sliced leaves");
        assert_eq!(c_cpu, c_gpu, "commitment differs for {shapes:?}");
        let rows = shapes[0].0 << added;
        for i in [0, rows / 3, rows - 1] {
            assert_eq!(mmcs().open_batch(i, &d_cpu).opening_proof, m.open_batch(i, &d_gpu).opening_proof);
        }
    }
}
