# pq-gpu-prover

GPU proving for Plonky3 STARKs over KoalaBear with BLAKE2s commitments, for the block proofs of
[FCMP-PQ](https://github.com/plowsof/monero-pq-regtest/blob/master/FCMP-PQ.md). No Poseidon. Every kernel is in
this repository, under the MIT licence.

A leaf proof checks up to 42 transfer proofs. A fold proof checks up to 4 leaf proofs. A block ends as one proof of
about 5 MB, checked in about 30 ms.

![160 transfers go into 4 leaf proofs of 40, the 4 leaves into one fold, which gives one block proof](docs/block-tree.png)

![Proving time of a 160-transfer block: one machine against four, CPU against GPU](docs/block-timeline.png)

## What runs on the GPU

Each step must give the same words as Plonky3's CPU code (`gpu/tests/match_cpu.rs`).

| step | code | checked |
|---|---|---|
| coset low-degree extension | `p3g_lde`, `p3g_lde_cols` | equal to Plonky3 |
| tables bigger than the card: column slices, Merkle leaves absorbed on the card | `p3g_lde_cols`, `p3g_absorb` | equal to Plonky3 |
| BLAKE2s Merkle trees, tables of several heights in one tree | `p3g_tree` | equal to Plonky3 |
| extensions kept on the card from commit to opening | `enable_resident` | equal to Plonky3 (BLAKE2s commit) |
| quotient: the constraints compiled to a program run on each row | `p3g_quotient` | equal on the block circuit (`PQT_GPU=check`) |
| quotient of tables bigger than the card: 65% of rows on the card, the rest on the CPU (`P3GPU_QUOTIENT_ROWS=1`) | `quotient_streamed` | equal (`PQT_GPU=check`) |
| openings of matrices in host memory: 85% of rows on the card (`P3GPU_OPEN_SHARE`) | `p3g_host_dot`, `p3g_host_compress` | same proof bytes (`gpu/examples/block_pcs`) |
| openings and FRI reduction of extensions on the card | `p3g_bary`, `p3g_reduce` | being checked |

## One table

Shape: 2^20 rows x 1968 columns (the block circuit's BLAKE2s table) at blowup 2, 4.13 billion extended cells.
Metric: billions of extended cells a second. Every run compares the GPU's Merkle root with Plonky3's.

- `gpu/examples/throughput` (log `bench/throughput.tsv`): extension and commit of a table in host memory.
- `gpu/examples/table` (log `bench/table.tsv`): the card gets the 112-byte compression inputs, builds the table,
  extends and commits it. The CPU builds the table and commits it as the prover does.

Attempts 1 to 15: RTX 4090 against the same box's AMD EPYC 7B13, 30 threads. From attempt 16: RTX 5090; its box's
Ryzen 7 7800X3D does 0.30, so the GPU / CPU column divides by the EPYC 7B13's 0.730.

| attempt | metric | GPU | CPU | GPU / CPU |
|---|---|---|---|---|
| starting point: the Poseidon2-era kernels with BLAKE2s trees | commit | 0.344 | 0.440 | 0.8 |
| measured through the PCS commit, extensions kept on the card | commit | 1.999 | 0.767 | 2.6 |
| trace copied in through two pinned buffers | commit | 2.408 | 0.764 | 3.2 |
| trace freed on another thread after the commit | commit | 4.744 | 0.770 | 6.2 |
| NTT: 10 stages per pass in shared memory (2 passes, was 5) | commit | 5.343 | 0.823 | 6.5 |
| NTT: shifts for index math, twist folded into the forward NTT | commit | 6.044 | 0.777 | 7.8 |
| table built on the card from its inputs, extended in place | from inputs | 13.772 | 0.719 | 19.2 |
| NTT tiles: 8 columns, 512 threads a block (swept) | from inputs | 15.546 | 0.730 | 21.3 |
| leaf hash: 16-byte loads, unrolled schedule (no gain) | from inputs | 15.530 | 0.747 | 20.8 |
| leaf hash: rows staged through shared memory, coalesced | from inputs | 18.896 | 0.730 | 25.9 |
| NTT: tile twiddles in shared memory (no gain) | from inputs | 19.063 | 0.726 | 26.3 |
| LDE out of place in two column slices, fused last inverse + twist + first forward pass (card power-capped) | from inputs | 15.059 | 0.732 | 20.6 |
| plus NTT stages 3 at a time in registers | from inputs | 23.306 | 0.728 | 32.0 |
| RTX 5090, same code (baseline on the new card) | from inputs | 35.353 | 0.294 | 48.4 |
| last forward pass fused with the leaf hashes; shared twiddle tables; 32-bit Montgomery multiply; two emit blocks per SM | from inputs | 45.492 | 0.297 | 62.3 |
| twiddles stored with their Montgomery partner (3 multiplies a butterfly), branch-free reductions | from inputs | 46.572 | 0.296 | 63.8 |

The last attempt takes 0.089 s on the RTX 5090:

| part | seconds |
|---|---|
| inputs to the card | under 0.001 |
| per column slice (2): table, first inverse NTT pass, fused emit pass | 0.003 + 0.008 + 0.016 |
| last forward NTT stages and leaf hashes, one pass over the whole extension | 0.035 |
| tree above the leaves | under 0.001 |

The pass moves about 83 GB through device memory. The card copies at 1.50 TB/s (measured), which puts the floor at
0.055 s. The RTX 4090 box was power and thermal capped: about half its runs did the fused pass at 15.1 instead of
23.3.

With the table in host memory instead, the PCIe copy (8.25 GB, about 0.42 s) caps the GPU near 12 billion cells a
second. An AMD EPYC 9684X (32 cores) does 0.84.

<!-- chart: made by bench/chart.sh -->
![BLAKE2s commit of one table, attempt by attempt: GPU against CPU](docs/attempts.png)
<!-- end chart -->

## One block of 42 transfers

42 transfer proofs checked in one recursion circuit, proved with BLAKE2s at blowup 2. The BLAKE2s table is 2^23
rows x 1968 columns: 66 GB, 132 GB extended. One box, same build, 22 December 2026: RTX 5080 (16 GB, PCIe 4.0 x16),
AMD EPYC 7443 (48 threads), 503 GB RAM
([log](https://github.com/plowsof/monero-pq-regtest/blob/master/bench/results/block-gpu-5080.txt)).

| | CPU: Plonky3, 48 threads | GPU: pq-gpu-prover |
|---|---|---|
| **proving** | **136.6 s**, 136.3 s | **70.0 s** |
| preparing the prover (once for each circuit shape) | 67.9 s | 68.2 s |
| proof | 4,980,667 B, checked in 34 ms | 4,977,819 B, checked in 31 ms |
| peak host memory | 253 GB | 299 GB |
| day proof: 2 block proofs folded | 41.4 s | 23.4 s |
| day proof: 8 block proofs folded | 113.1 s | 59.4 s |

Proof sizes differ by a few KB from run to run (salts and grinding). Every proof verified, and a changed statement
was refused.

Where the GPU proof's time goes (Plonky3's timers, a 71.0 s run):

| step | seconds | on |
|---|---|---|
| commit the traces: extensions and Merkle trees | 23.4 | GPU (BLAKE2s table in column slices of 32: 13.7 s) |
| quotients of the two biggest tables | 13.0 | CPU |
| openings and the FRI reduction | 12.0 | CPU |
| traces built, then copied | 5.3 + 2.7 | CPU |
| permutation traces and their commitment | 9.1 | CPU, then GPU |
| quotient commitment | 2.0 | GPU |

Attempts, same block, same box:

| attempt | proving |
|---|---|
| CPU | 136.6 s |
| GPU, slices one after another through the slot's page-locked buffer | 97.5 s |
| gather, card and scatter on three threads | 80.5 s |
| quotients of the big tables on the card in pieces of rows | 104.0 s (opt-in since: `P3GPU_QUOTIENT_ROWS=1`) |
| copies through two stage buffers into place | 74.5 s |
| two slots on alternate slices | 71.6 s |
| free device memory read only for big matrices | 70.0 s |

## Block size against proving time

RTX 3090 (24 GB, PCIe 4.0 x16), AMD EPYC 7443 with 23 cores, huge pages on, 22 December 2026
([log](bench/block-scaling-3090.txt)). GPU hybrid: 65% of the quotient rows and 85% of the opening rows on the
card. Above 42 transfers: leaves of 40, proved one after another, then one fold. Every proof verified.

![Proving time by block size, CPU against GPU hybrid](docs/block-time.png)

| transfers | proofs | CPU | GPU hybrid | GPU / CPU | peak memory, CPU | peak memory, GPU |
|---|---|---|---|---|---|---|
| 2 | 1 | 1.97 s | 2.49 s | 0.8 | 10 GiB | not read |
| 8 | 1 | 9.29 s | 7.95 s | 1.2 | 40 GiB | not read |
| 16 | 1 | 22.96 s | 15.63 s | 1.5 | 79 GiB | 88 GiB |
| 24 | 1 | 52.47 s | 31.89 s | 1.6 | 146 GiB | 171 GiB |
| 42 | 1 | 95.71 s | 48.23 s | 2.0 | 242 GiB | not read |
| 80 | 2 leaves + fold | 191.3 + 44.5 = 235.8 s | 102.6 + 24.0 = 126.6 s | 1.9 | 238 GiB | 289 GiB |
| 160 | 4 leaves + fold | 383.0 + 95.6 = 478.6 s | 201.7 + 49.9 = 251.6 s | 1.9 | 238 GiB | 294 GiB |

![Peak memory by block size](docs/block-memory.png)

- Times are proving only. Preparing the prover is paid once for each leaf size (31 s at 42 transfers).
- Peak memory is about 5 to 6 GiB a transfer and stops growing at one leaf.
- One proof holds at most 42 transfers: the BLAKE2s table is then 2^23 rows, extended to 2^24, KoalaBear's largest
  evaluation domain.
- One fold holds at most 4 leaves of 40: 499,504 compressions for 4. Bigger blocks need a second level of folds
  (not built).
- CPU threads, 8 transfers: 18.8 s on 6, 10.7 s on 12, 9.2 s on 23.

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

## Build and test

Without a GPU the kernels compile for the CPU, which is how the tests check them anywhere:

    cargo test --release -p pq-gpu-prover

On an NVIDIA GPU (CUDA 12, `CUDA_ARCH` default 89 for the RTX 40 series):

    cargo test --release -p pq-gpu-prover --features cuda

A prover uses it by patching its Plonky3 crates with `vendor/` and calling `pq_gpu_prover::enable()`.
