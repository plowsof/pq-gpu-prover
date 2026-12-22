# pq-gpu-prover

Open-source GPU proving for Plonky3 STARKs over KoalaBear with BLAKE2s commitments: the setting of
[FCMP-PQ](https://github.com/plowsof/monero-pq-regtest/blob/master/FCMP-PQ.md), the post-quantum Monero proof of
concept, whose block proofs check every transaction proof inside one STARK.

No Poseidon anywhere, and no closed libraries: every kernel is here, under the MIT licence.

## What runs on the GPU

Each step must give exactly what Plonky3's CPU code gives, word for word, so proofs do not change and a GPU prover's
proof verifies like any other. `gpu/tests/match_cpu.rs` checks that for every step.

| step | code | status |
|---|---|---|
| coset low-degree extension of every table | `gpu/csrc/p3gpu.cu` (`p3g_lde`, `p3g_lde_cols`) | equal to Plonky3 |
| tables bigger than the card, in column slices, their Merkle leaves absorbed on the card | `p3g_lde_cols`, `p3g_absorb` | equal to Plonky3 |
| BLAKE2s Merkle trees, tables of several heights in one tree | `p3g_tree` | equal to Plonky3 |
| extensions kept on the card from commit to opening | `enable_resident` | equal to Plonky3 (BLAKE2s commit) |
| constraints (the quotient), compiled to a program run per row | `p3g_quotient` | equal to Plonky3 on the block circuit's tables (`PQT_GPU=check`) |
| quotients of tables bigger than the card: rows streamed through the card in pieces, 65% of them, while the CPU does the rest (`P3GPU_QUOTIENT_ROWS=1`, `P3GPU_QUOTIENT_SHARE`) | `quotient_streamed` | equal to Plonky3 (`PQT_GPU=check`); quotients under 2^31 words stay on the CPU |
| openings of matrices in host memory: 85% of the rows summed on the card while the CPU sums the rest (`P3GPU_OPEN_SHARE`) | `p3g_host_dot`, `p3g_host_compress` | same proof as the CPU's, bit for bit (`gpu/examples/block_pcs`) |
| openings and the FRI reduction of extensions kept on the card | `p3g_bary`, `p3g_reduce` | from the Poseidon2 version, being checked |

Next: traces built on the card; a block cut into fixed-size leaves that stay on the card, folded together, and
spread over several GPUs.

## Benchmarks

Two metrics, both seconds instead of a block proof's minutes, both checked against Plonky3 on every run:

- `gpu/examples/throughput` (`bench/try.sh`, log `bench/throughput.tsv`): one table's coset low-degree extension
  and BLAKE2s Merkle commitment through the PCS commit a prover makes, about 80% of a block proof's work. The table
  starts in host memory, as Plonky3 hands it over.
- `gpu/examples/table` (`bench/try-table.sh`, log `bench/table.tsv`): the block circuit's BLAKE2s table from its
  compression inputs to the Merkle root. The CPU builds the table (`Blake2sCompressAir::trace_to_matrix`) and
  commits as the prover does; the GPU gets only the 112-byte inputs of each compression, builds the table itself
  and extends and commits it in one buffer. Each run first checks that the GPU's table equals the prover's, cell
  for cell.

Both count billions of extended cells per second at the reference shape: 2^20 rows by 1968 columns (the block
circuit's BLAKE2s table) at blowup 2, 4.13 billion cells. Up to attempt 15: RTX 4090 against the same box's CPU,
an AMD EPYC 7B13 on 30 threads (Plonky3 on every core). From attempt 16: RTX 5090, whose box has only an 8-core
Ryzen 7 7800X3D (0.30 in the CPU column); the GPU / CPU column there divides by the EPYC 7B13's 0.730, the
strongest CPU measured on this table. Every attempt is logged, kept or not.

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

Where the 0.089 s of the last attempt (RTX 5090) goes: inputs to the card under 0.001 s; per column slice (two of
them) the table 0.003 s, the inverse NTT's first pass 0.008 s and the fused emit pass 0.016 s; then one pass over
the whole LDE that does the last forward NTT stages and the leaf hashes together, 0.035 s; the tree above the
leaves under 0.001 s. All of it moves about 83 GB through device memory. This card copies at 1.50 TB/s measured
(cudaMemcpy and a plain copy kernel; 1.69 TB/s reading only, 1.79 TB/s on paper), so moving 83 GB takes 0.055 s:
the current 0.089 s is 62% of that, and about 75 billion cells/s is this card's ceiling for this table.

What the tests showed on the way (timings with a pass's stores or arithmetic removed): the emit pass, which does
three NTTs per tile, is limited by arithmetic and by the SM waiting on its own loads; the last pass is limited by
its memory traffic (removing its hashing or its NTT changes nothing, removing its stores saves 10 ms), and it reads
only 64 bytes per row at a time. Wider
reads (16 columns, 64 bytes a row) gained 2%; shared twiddle tables and the 32-bit multiply gained 10%; letting
two blocks share an SM, so one computes while the other loads, gained 4% more.

The RTX 4090 box used up to attempt 15 is power and thermal capped (its counters show hours of thermal slowdown,
and the container may not change clocks or the power limit): about half its processes ran the fused pass at half
speed, 15.1 billion cells/s instead of 23.3. The RTX 5090 runs cool and steady. None of the changes is specific to
the 5090.

With the table in host memory, copying it over PCIe (8.25 GB, about 0.42 s) caps the GPU near 12 billion cells/s;
built on the card, only 12 MB of inputs cross. For scale, an AMD EPYC 9684X (Zen 4, 32 cores) commits the same
table at 0.84 billion cells/s.

<!-- chart: made by bench/chart.sh -->
```mermaid
xychart-beta
    title "Billion extended cells per second, attempt by attempt (bars: GPU, line: CPU)"
    x-axis "attempt" [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]
    y-axis "billion cells/s" 0 --> 54
    bar [0.344,0.332,1.999,2.408,4.744,5.343,6.044,13.772,15.546,15.530,18.896,19.063,15.059,23.281,23.306,35.353,45.492,45.405,46.572]
    line [0.440,0.448,0.767,0.764,0.770,0.823,0.777,0.719,0.730,0.747,0.730,0.726,0.732,0.745,0.728,0.294,0.297,0.296,0.296]
```
<!-- end chart -->

### A whole block proof

The block of FCMP-PQ's CPU benchmarks (bench/roles.sh in monero-pq-regtest): 42 transfer proofs checked in one
recursion circuit, whose run is proved with BLAKE2s at blowup 2. Its biggest table, the BLAKE2s compressions, is
2^23 rows by 1968 columns: 66 GB, 132 GB extended. CPU and GPU on one rented box, the same build, 22 December 2026:
NVIDIA RTX 5080 (16 GB, PCIe 4.0 x16), AMD EPYC 7443 (24 cores, 48 threads), 503 GB of RAM
([log](https://github.com/plowsof/monero-pq-regtest/blob/master/bench/results/block-gpu-5080.txt)).

| | CPU: Plonky3, 48 threads | GPU: pq-gpu-prover |
|---|---|---|
| **proving** | **136.6 s**, 136.3 s (two runs) | **70.0 s** |
| preparing the prover (once for each circuit shape) | 67.9 s | 68.2 s |
| proof | 4,980,667 B, checked in 34 ms | 4,977,819 B, checked in 31 ms |
| peak host memory | 253 GB | 299 GB |
| day proof: 2 block proofs folded | 41.4 s | 23.4 s |
| day proof: 8 block proofs folded | 113.1 s | 59.4 s |

Proofs differ by a few KB from run to run (salts and grinding); each one verifies, and a changed statement is
refused. On the box of the CPU benchmarks (also an EPYC 7443) the same block proved in 156.5 s.

The card holds 16 GB and the BLAKE2s table is 66 GB, so it goes through in column slices of 32: each slice is
gathered from the host table into a 64 MB page-locked stage buffer while the other stage buffer crosses PCIe,
extended on the card, absorbed into each row's BLAKE2s state there, and scattered back into its columns. Two slots
take alternate slices, so one slice's extension comes back while the next one goes in. The tree that commits the
table takes the finished row states as its leaves: nothing is uploaded again. The table takes 13.7 s this way.
Host memory still holds the trace and its extension, because
the quotient and the openings read every row of it.

Where the GPU proof's time goes (Plonky3's timers, a run before the last two changes, 71.0 s):

| step | seconds | on |
|---|---|---|
| commit the traces: extensions and Merkle trees | 23.4 | GPU, limited by PCIe and host copies |
| constraints (quotients) of the two biggest tables | 13.0 | CPU: their traces on the quotient domain are 132 and 15 GB |
| openings and the FRI reduction | 12.0 | CPU, reading every row of the extensions |
| traces of the circuit's tables built, then copied | 5.3 + 2.7 | CPU |
| permutation traces and their commitment | 9.1 | CPU, then GPU |
| quotient commitment | 2.0 | GPU |

How the 70 s came about, the same block on the same box each time:

| attempt | proving |
|---|---|
| CPU | 136.6 s |
| GPU, slices one after another through the slot's page-locked buffer | 97.5 s |
| gather, card and scatter on three threads | 80.5 s |
| the quotients of the big tables on the card in pieces of rows | 104.0 s: slower, now opt-in (`P3GPU_QUOTIENT_ROWS=1`) |
| copies through two stage buffers into place, no whole-matrix page-locked buffer | 74.5 s |
| two slots on alternate slices | 71.6 s |
| free device memory read only for big matrices | 70.0 s |

### Block size against proving time

The card and the CPU now share the work: the card takes most of the rows of the quotient and of the openings
while the CPU does the rest at the same time. Measured over block sizes on one machine type, two rentals of it on 22
December 2026: RTX 3090 (24 GB, PCIe 4.0 x16), AMD EPYC 7443 with 23 cores, huge pages on (`GLIBC_TUNABLES=
glibc.malloc.hugetlb=1`) for the CPU and the GPU alike ([log](bench/block-scaling-3090.txt)). Up to 42 transfers a
block is one proof. Above that it is leaves of 40 transfers proved one after another, then folded into one proof
by a circuit that checks them (the day-proof circuit of monero-pq-regtest). Every proof verified.

```mermaid
xychart-beta
    title "Proving time by transfers in the block (bars: GPU hybrid, rising line: CPU, flat line: 120 s block time)"
    x-axis "transfers in the block (not to scale)" [2, 8, 16, 24, 42, 80, 160]
    y-axis "seconds" 0 --> 500
    bar [2.5, 8.0, 15.6, 31.9, 48.2, 126.6, 251.6]
    line [2.0, 9.3, 23.0, 52.5, 95.7, 235.8, 478.6]
    line [120, 120, 120, 120, 120, 120, 120]
```

| transfers | proofs | CPU | GPU hybrid | GPU / CPU | peak memory, CPU | peak memory, GPU |
|---|---|---|---|---|---|---|
| 2 | 1 | 1.97 s | 2.49 s | 0.8 | 10 GiB | not read |
| 8 | 1 | 9.29 s | 7.95 s | 1.2 | 40 GiB | not read |
| 16 | 1 | 22.96 s | 15.63 s | 1.5 | 79 GiB | 88 GiB |
| 24 | 1 | 52.47 s | 31.89 s | 1.6 | 146 GiB | 171 GiB |
| 42 | 1 | 95.71 s | 48.23 s | 2.0 | 242 GiB | not read |
| 80 | 2 leaves + fold | 191.3 + 44.5 = 235.8 s | 102.6 + 24.0 = 126.6 s | 1.9 | 238 GiB | 289 GiB |
| 160 | 4 leaves + fold | 383.0 + 95.6 = 478.6 s | 201.7 + 49.9 = 251.6 s | 1.9 | 238 GiB | 294 GiB |

Peak memory by block size, CPU (the GPU hybrid takes 10 to 20% more host memory where it was read, plus the card's
24 GB):

```mermaid
xychart-beta
    title "Peak memory, CPU, by transfers in the block"
    x-axis "transfers in the block (not to scale)" [2, 8, 16, 24, 42, 80, 160]
    y-axis "GiB" 0 --> 300
    bar [10, 40, 79, 146, 242, 238, 238]
```

Memory follows the size of one proof, about 5 to 6 GiB a transfer, and stops growing at 42 transfers: above that
the block is leaves, and the leaves are proved one after another. So the leaf size sets the machine: 8-transfer
leaves fit in 64 GB (40 GiB measured), 16 in 128 GB (79 GiB), 40 in 256 GB (about 240 GiB). Smaller leaves mean
more of them, and one fold takes at most 4, so small leaves need the second level of folds; folds over small leaves
are not measured.

Times are proving only. Building and preparing a circuit is left out: it depends only on its size, so a prover
pays it once for each leaf size (at 42 transfers: 31 s to prepare).

What it shows:

- The card is worth it from about 8 transfers a proof, and gives 1.9 to 2x from 40 transfers up. On the smallest
  blocks its fixed costs make it slower than the CPU alone.
- One proof cannot hold more than 42 transfers: the BLAKE2s table is then 2^23 rows, extended to 2^24, KoalaBear's
  largest evaluation domain (84 transfers in one proof stops there, on the CPU and the GPU alike). Bigger blocks are
  leaves folded together, so memory stays at one leaf's worth, about 240 GiB on the CPU at 40 transfers a leaf,
  whatever the block's size.
- One fold checks at most 4 leaves of 40 transfers: it runs about 125,000 BLAKE2s compressions a leaf (499,504 for
  4), and 5 leaves, about 625,000, would not fit a 2^23-row table (not run). Bigger blocks need a second level of
  folds (not built yet).
- The fold adds about a quarter to the leaves (24 s for 2 leaves and 50 s for 4 on the GPU; 44 and 96 s on the CPU).
- With a block every 120 s, one of these machines keeps up with blocks of 42 transfers on the CPU (95.7 s) and just
  misses 80 on the GPU (126.6 s). The leaves do not depend on each other, so several machines or cards can prove
  them at once; that is not measured here.
- More cores help less and less: the 8-transfer proof took 18.8 s on 6 threads, 10.7 s on 12 and 9.2 s on 23. Small
  leaves are also cheaper per transfer on the CPU (1.2 s a transfer at 8, 2.3 s at 42) and need far less memory (40
  GiB at 8), so many ordinary CPU machines with small leaves are an alternative to one large server with a card.

### Against other GPU libraries

[ICICLE](https://github.com/ingonyama-zk/icicle) has BLAKE2s Merkle trees and KoalaBear NTTs in its CUDA backend,
but that backend is closed and checks a licence at start-up: on 22 December 2026 its free licence server
(license.icicle.ingonyama.com:5053) refused connections, so it could not be run. Its open CPU backend gives the same
extension and Merkle root as Plonky3 and this repository (pq-zk/icicle-bench in monero-pq-regtest). Other GPU
provers use Poseidon2 inside their recursion. Once one of them can commit with BLAKE2s, it gets measured here on the
same shape.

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
