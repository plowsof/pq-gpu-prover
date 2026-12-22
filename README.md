# pq-gpu-prover

GPU proving for Plonky3 STARKs over KoalaBear with BLAKE2s commitments, for the block proofs of
[FCMP-PQ](https://github.com/plowsof/monero-pq-regtest/blob/master/FCMP-PQ.md). No Poseidon. Every kernel is in
this repository, under the MIT licence.

A leaf proof checks a batch of transfer proofs. A fold proof checks the leaf proofs. A block ends as one proof of about
5 MB, checked in 30 to 45 ms.

![160 transfers go into 4 leaf proofs of 40, the 4 leaves into one fold, which gives one block proof](docs/block-tree.png)

## Results

All measured, 22 December 2026: RTX 3090 (24 GB, PCIe 4.0 x16) held to 225 W by its host (default 350 W), AMD EPYC
7443 on 23 threads, huge pages on. CPU: Plonky3 on another box of the same type; this box's CPU took 99.2 s at 42
transfers. Proving only. Every proof verified. How the numbers got here: [docs/history.md](docs/history.md).

| transfers | proofs | CPU | GPU | CPU / GPU | peak host memory, CPU | peak host memory, GPU |
|---|---|---|---|---|---|---|
| 2 | 1 | 1.97 s | 3.80 s | 0.5 | 10 GiB | 13 GiB |
| 8 | 1 | 9.29 s | 7.27 s | 1.3 | 40 GiB | 20 GiB |
| 16 | 1 | 22.96 s | 13.29 s | 1.7 | 79 GiB | 36 GiB |
| 24 | 1 | 52.47 s | 23.24 s | 2.3 | 146 GiB | 62 GiB |
| 42 | 1 | 95.71 s | 32.51 s | 2.9 | 242 GiB | 79 GiB |
| 80 | 2 leaves + fold | 191.3 + 44.5 = 235.8 s | 64.2 + 18.3 = 82.5 s | 2.9 | 238 GiB | 78 GiB |
| 160 | 4 leaves + fold | 383.0 + 95.6 = 478.6 s | 127.2 + 31.1 = 158.4 s | 3.0 | 238 GiB | 79 GiB |

![Proving time by block size, CPU against GPU](docs/block-time.png)

![Peak host memory by block size](docs/block-memory.png)

- One card proves a block of 80 transfers inside Monero's 120 s block time; 160 transfers take 158.4 s.
- The card pays from 8 transfers up. A 2-transfer proof is faster on the CPU.
- Peak host memory stops growing at one leaf: 79 GiB, a third of the CPU's.
- The power limit costs time: before the host lowered it, the previous version took 29.1 s and 29.8 s at 42
  transfers.
- One proof holds up to 71 transfers: past that the BLAKE2s table outgrows 2^23 rows, the most KoalaBear allows at
  blowup 2. 42 is the most timed here. The bigger blocks are leaves of 40, proved one after another, then one fold.
- The biggest fold run so far checks 4 leaves of 40 (499,504 compressions; a 2^23-row table holds 838,860).
- The circuit packs 28 arithmetic operations a row here. The card rebuilds the BLAKE2s table only while no other table
  is as tall; at 14 a row, the packing `pq-block-aggregate` uses, the arithmetic table is as tall at 2 and 8
  transfers (and, from operation counts, at 16 and 24), and the BLAKE2s table is then built whole on the CPU.
- Preparing the prover is paid once for each leaf size (43 s at 42 transfers). The first proof on a new machine also
  compiles the quotient's programs (87 to 90 s), then keeps them on disk (`P3GPU_JIT_CACHE`).

![Proving time of a 160-transfer block: one machine against four, CPU against GPU](docs/block-timeline.png)

Logs: [GPU](bench/block-rebuild-3090.txt), [CPU](bench/block-scaling-3090.txt).

### Where a 42-transfer leaf's time goes

32.5 s, by Plonky3's timers:

| step | seconds | on |
|---|---|---|
| the circuit's tables built | 0.9 | CPU |
| main tables committed | 6.0 | GPU (4.1 of it the BLAKE2s table: rebuilt, extended, hashed) |
| permutation traces | 2.3 | CPU |
| permutation tables committed | 1.8 | GPU |
| quotients | 10.5 | side by side: the BLAKE2s table on the GPU 10.5, the arithmetic table on the CPU 5.5 |
| openings and the FRI reduction | 6.1 | GPU |
| FRI | 4.2 | GPU (3.8 of it the BLAKE2s table's opened rows, rebuilt) |

### One table

The block circuit's BLAKE2s table at 2^20 rows x 1968 columns, extended at blowup 2 and committed from its
compression inputs: 0.089 s on an RTX 5090, 46.6 billion extended cells a second. An AMD EPYC 7B13 on 30 threads
does 0.73 billion ([log](bench/table.tsv), `gpu/examples/table`); an EPYC 9684X on 32 cores does 0.84 for the
extension and commit alone.

## What runs on the GPU

The BLAKE2s table of a 42-transfer leaf is 2^23 rows x 1968 columns: 66 GB, 132 GB extended. The card never holds it.
The circuit hands over 16 of its columns (0.5 GB), and the card rebuilds the rest in slices of columns each time it
is read ([docs/rebuild-on-card.md](docs/rebuild-on-card.md)).

Each step must give the same words as Plonky3's CPU code.

| step | code | checked by |
|---|---|---|
| coset low-degree extension | `p3g_lde`, `p3g_lde_cols` | `gpu/tests/match_cpu.rs`, `sliced.rs` |
| BLAKE2s Merkle trees, tables of several heights in one tree | `p3g_tree` | `match_cpu.rs` |
| the BLAKE2s table rebuilt from its inputs: leaves, opened rows, opening and row sums | `p3g_b2_leaves`, `p3g_b2_rows`, `p3g_b2_bary`, `p3g_b2_acc` | `gpu/examples/rebuild_pcs`: same roots, values and proof |
| its quotient, by groups of columns, each group's program compiled with NVRTC | `p3g_b2_quotient` | block circuit, `PQT_GPU=rebuild-check` |
| the small tables' quotients: the constraints compiled to a program run on each row (the arithmetic table's quotient stays on the CPU) | `p3g_quotient` | block circuit, `PQT_GPU=check` |
| openings and FRI reduction | `p3g_bary`, `p3g_reduce` | `gpu/examples/rebuild_pcs` |

## ICICLE

[ICICLE](https://github.com/ingonyama-zk/icicle)'s CUDA backend has BLAKE2s trees and KoalaBear NTTs, but it is
closed and checks a licence at start-up. On 22 December 2026 its licence server
(license.icicle.ingonyama.com:5053) refused connections, so it was not run. Its open CPU backend gives the same
extension and Merkle root as Plonky3 (pq-zk/icicle-bench in monero-pq-regtest).

## Layout

- `gpu/`: the kernels (`csrc/p3gpu.cu`) and the Rust side that sets Plonky3's hooks (`src/lib.rs`).
- `vendor/`: Plonky3 0.9.0-rc.2's p3-dft, p3-merkle-tree, p3-matrix, p3-commit, p3-fri and p3-batch-stark with
  hooks added; with no hook set they behave as upstream.
- `blake2s-hash/`: BLAKE2s-256 as Plonky3's byte hasher, eight messages at a time with AVX2.
- `bench/`: logs, and the scripts that draw the charts from them.

## Build and test

Without a GPU the kernels compile for the CPU, which is how the tests check them anywhere:

    cargo test --release -p pq-gpu-prover

On an NVIDIA GPU (CUDA 12, `CUDA_ARCH` default 89 for the RTX 40 series, 86 for the 30 series):

    cargo test --release -p pq-gpu-prover --features cuda

A prover uses it by patching its Plonky3 crates with `vendor/` and calling one of:

- `pq_gpu_prover::enable_rebuild_mode()`: big tables rebuilt on the card, as in the results above. The circuit hands
  over its BLAKE2s table's 16 columns alone after `set_blake2s_bus_trace(pq_gpu_prover::rebuild_min_rows())`
  ([Plonky3-recursion fork](https://github.com/plowsof/Plonky3-recursion/tree/blake2s-bus-trace)); a whole table
  works too, with more memory.
- `pq_gpu_prover::enable()`: extensions and trees on the card, everything else in host memory.
