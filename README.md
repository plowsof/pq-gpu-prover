# pq-gpu-prover

Open-source GPU proving for Plonky3 STARKs over KoalaBear with BLAKE2s commitments: the setting of
[FCMP-PQ](https://github.com/plowsof/monero-pq-regtest/blob/master/FCMP-PQ.md), the post-quantum Monero proof of
concept, whose block proofs check every transaction proof inside one STARK.

No Poseidon anywhere, and no closed libraries: every kernel is here, under MIT or Apache-2.0.

## What runs on the GPU

Each step must give exactly what Plonky3's CPU code gives, word for word, so proofs do not change and a GPU prover's
proof verifies like any other. `gpu/tests/match_cpu.rs` checks that for every step.

| step | code | status |
|---|---|---|
| coset low-degree extension of every table | `gpu/csrc/p3gpu.cu` (`p3g_lde`) | equal to Plonky3 |
| BLAKE2s Merkle trees, tables of several heights in one tree | `p3g_tree` | equal to Plonky3 |
| extensions kept on the card from commit to opening | `enable_resident` | from the Poseidon2 version, being moved to BLAKE2s |
| constraints (the quotient), compiled to a program run per row | `p3g_quotient` | from the Poseidon2 version, being checked on the BLAKE2s tables |
| openings and the FRI reduction | `p3g_bary`, `p3g_reduce` | from the Poseidon2 version, being checked |

Next: traces built on the card, tables streamed in column blocks so tables larger than the card fit, one block's
chunks spread over several GPUs.

## Layout

- `gpu/`: the kernels (`csrc/p3gpu.cu`) and the Rust side that sets Plonky3's hooks (`src/lib.rs`).
- `vendor/`: Plonky3 0.9.0-rc.2's p3-dft, p3-merkle-tree, p3-matrix, p3-commit, p3-fri and p3-batch-stark with
  hooks added; with no hook set they behave as upstream.
- `blake2s-hash/`: BLAKE2s-256 as Plonky3's byte hasher, eight messages at a time with AVX2.

## Build and test

Without a GPU the kernels compile for the CPU, which is how the tests check them anywhere:

    cargo test --release -p pq-gpu-prover

On an NVIDIA GPU (CUDA 12, `CUDA_ARCH` default 89 for the RTX 40 series):

    cargo test --release -p pq-gpu-prover --features cuda

A prover uses it by patching its Plonky3 crates with `vendor/` and calling `pq_gpu_prover::enable()`.

## History

The kernels started as the Poseidon2 GPU path of monero-pq-regtest (December 2026), which ran a 42-transaction block
in 21 s on an RTX 4090 against 39-41 s on the CPU. Moving block proofs to BLAKE2s made them about 30 times heavier,
which is why this repository exists.
