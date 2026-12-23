# History

How the numbers in [results.md](results.md) came about: every attempt, kept or not, oldest first. That page holds
the current results only. All measured; "metric" and box are given for each table.

## One table: extension and commit

2^20 rows x 1968 columns (the block circuit's BLAKE2s table) at blowup 2, 4.13 billion extended cells. Billions of
extended cells a second; logs [throughput.tsv](../bench/throughput.tsv) ("commit") and [table.tsv](../bench/table.tsv)
("from inputs").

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

<!-- chart: made by bench/chart.sh -->
![BLAKE2s commit of one table, attempt by attempt: GPU against CPU](attempts.png)
<!-- end chart -->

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

## A 42-transfer leaf on an RTX 5080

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

## A 42-transfer leaf on an RTX 3090

The BLAKE2s table is 66 GB, 132 GB extended. First the card extended it in slices and host memory kept the result
(the hybrid); then the card rebuilt it from its compression inputs whenever it was read
([rebuild-on-card.md](rebuild-on-card.md) has the design and the notes). RTX 3090 (24 GB), AMD EPYC 7443, 23 cores.

| change | proved in | peak host memory |
|---|---|---|
| hybrid, the table extended on the card and kept in host memory | 52.4 s | 314.2 GB |
| rebuilt, first run | 92.9 s | 318.9 GB |
| only the matrix asked for copied back; matrices sharing a tree layer kept on the card | 51.3 s | 177.5 GB |
| row images built on every lane of a warp | 49.5 s | |
| quotient columns laid out contiguously; NTT tiles of 16 columns | 41.1 s | 177.3 GB |
| column groups merged by shared columns (128 wide, extended in place, in row chunks) | 38.9 s | 177.5 GB |
| each group's program compiled for the card (NVRTC) in place of the interpreter | 36.5 s | 177.5 GB |
| opening and row sums from the table on the trace domain, not its extension | 29.4 s | 177.5 GB |
| the table committed as a stand-in of zeros instead of a copy | 28.1 s | 176.0 GB |

Then, on another box of the same type (slower: the last row above took 29.8 s there):

| change | proved in | peak host memory |
|---|---|---|
| the circuit hands over the table's 16 bus columns, not the whole table | 29.1 s, 29.8 s | 137.7 GB |
| the arithmetic table's matrices read in place for its quotient, not copied twice | 32.3 s, 32.5 s (card at 225 W) | 84.7 GB |

The host lowered the card's power limit to 225 W (default 350 W) between the last two rows, so their times do not
compare. By step: hashing the BLAKE2s table's leaves, which only the card does, went from 3.0 s to 4.1 s, and that
table's quotient from 8.5 s to 10.5 s; the arithmetic table's quotient, which the last change is about, went from 9.6 s
to 5.5 s on the CPU.

## Block sizes with the hybrid

RTX 3090 (24 GB, PCIe 4.0 x16), AMD EPYC 7443 with 23 cores, huge pages on, 22 December 2026
([log](../bench/block-scaling-3090.txt)): 65% of the quotient rows and 85% of the opening rows on the card, the
extensions in host memory.

| transfers | proofs | CPU | GPU hybrid | GPU / CPU | peak memory, CPU | peak memory, GPU |
|---|---|---|---|---|---|---|
| 2 | 1 | 1.97 s | 2.49 s | 0.8 | 10 GiB | not read |
| 8 | 1 | 9.29 s | 7.95 s | 1.2 | 40 GiB | not read |
| 16 | 1 | 22.96 s | 15.63 s | 1.5 | 79 GiB | 88 GiB |
| 24 | 1 | 52.47 s | 31.89 s | 1.6 | 146 GiB | 171 GiB |
| 42 | 1 | 95.71 s | 48.23 s | 2.0 | 242 GiB | not read |
| 80 | 2 leaves + fold | 191.3 + 44.5 = 235.8 s | 102.6 + 24.0 = 126.6 s | 1.9 | 238 GiB | 289 GiB |
| 160 | 4 leaves + fold | 383.0 + 95.6 = 478.6 s | 201.7 + 49.9 = 251.6 s | 1.9 | 238 GiB | 294 GiB |

## Block sizes before the copies were removed

The same as the table in [results.md](results.md) one version earlier (pq-gpu-prover bce55d3), on the same box, 22
December 2026. The power limit fell to 225 W during it: the rows up to 42 transfers and the two leaves of 80 ran
before that, the fold of 80 and all of 160 after. Its log is `bench/block-rebuild-3090.txt` at commit 709f61d.

| transfers | GPU | peak memory |
|---|---|---|
| 2 | 3.75 s | 14 GiB |
| 8 | 7.63 s | 29 GiB |
| 16 | 14.08 s | 60 GiB |
| 24 | 22.70 s | 112 GiB |
| 42 | 29.08 s | 128 GiB |
| 80 | 59.1 + 18.2 = 77.3 s | 127 GiB |
| 160 | 127.4 + 31.3 = 158.7 s | 128 GiB |

## The same kernels on a CPU

23 December 2026: could a machine without a card save memory the same way? The rebuild mode with its kernels built
for the CPU (OpenMP, no vector code) proved 8 transfers in 24.0 GiB and 127 s, against 39.5 GiB and 9.7 s for Plonky3,
with the same quotients. Too slow to keep. Splitting a block into two proofs and a fold saves more: 42 transfers in
103 GiB and 135 s against 241 GiB and 99 s
([cpu-memory.txt](https://github.com/plowsof/monero-pq-regtest/blob/master/bench/results/cpu-memory.txt)).

## Before this repository

The kernels started as the Poseidon2 GPU path of monero-pq-regtest (December 2026), which ran a 42-transaction block
in 21 s on an RTX 4090 against 39 to 41 s on the CPU. Block proofs moved to BLAKE2s, and this repository followed.
