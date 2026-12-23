# Build and use

Without a GPU the kernels compile for the CPU, which is how the tests check them anywhere:

    cargo test --release -p pq-gpu-prover

On an NVIDIA GPU (CUDA 12, `CUDA_ARCH` default 89 for the RTX 40 series, 86 for the 30 series):

    cargo test --release -p pq-gpu-prover --features cuda

## Use

A prover uses it by patching its Plonky3 crates with `vendor/` and calling one of:

- `pq_gpu_prover::enable_rebuild_mode()`: big tables rebuilt on the card, as in the [results](results.md). The circuit
  hands over its BLAKE2s table's 16 columns alone after `set_blake2s_bus_trace(pq_gpu_prover::rebuild_min_rows())`
  ([Plonky3-recursion fork](https://github.com/plowsof/Plonky3-recursion/tree/blake2s-bus-trace)); a whole table works
  too, with more memory.
- `pq_gpu_prover::enable()`: extensions and trees on the card, everything else in host memory.

## Layout

- `gpu/`: the kernels (`csrc/p3gpu.cu`) and the Rust side that sets Plonky3's hooks (`src/lib.rs`).
- `vendor/`: Plonky3 0.9.0-rc.2's p3-dft, p3-merkle-tree, p3-matrix, p3-commit, p3-fri and p3-batch-stark with
  hooks added; with no hook set they behave as upstream.
- `blake2s-hash/`: BLAKE2s-256 as Plonky3's byte hasher, eight messages at a time with AVX2.
- `bench/`: logs, and the scripts that draw the charts from them.
