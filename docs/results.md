# Results

The numbers behind the [README](../README.md)'s graph: current ones only. Attempts and older versions:
[history.md](history.md).

![160 transfers go into 4 leaf proofs of 40, the 4 leaves into one fold, which gives one block proof](block-tree.png)

All measured, 22 December 2026: RTX 3090 (24 GB, PCIe 4.0 x16) held to 225 W by its host (default 350 W), AMD EPYC
7443 on 23 threads, huge pages on. CPU: Plonky3 on another box of the same type, but for 71 transfers on this one;
this box's CPU took 99.2 s at 42 transfers. Proving only. Every proof verified.

| transfers | proofs | CPU | GPU | CPU / GPU | peak host memory, CPU | peak host memory, GPU |
|---|---|---|---|---|---|---|
| 2 | 1 | 1.97 s | 3.80 s | 0.5 | 10 GiB | 13 GiB |
| 8 | 1 | 9.29 s | 7.27 s | 1.3 | 40 GiB | 20 GiB |
| 16 | 1 | 22.96 s | 13.29 s | 1.7 | 79 GiB | 36 GiB |
| 24 | 1 | 52.47 s | 23.24 s | 2.3 | 146 GiB | 62 GiB |
| 42 | 1 | 95.71 s | 32.51 s | 2.9 | 242 GiB | 79 GiB |
| **71** | 1 | 111.1 s | **40.2 s** | 2.8 | 313 GiB | 128 GiB |
| 80 | 2 leaves + fold | 191.3 + 44.5 = 235.8 s | 64.2 + 18.3 = 82.5 s | 2.9 | 238 GiB | 78 GiB |
| **142** | 2 leaves + fold | not run | 75.8 + 27.3 = **103.0 s** | | | 128 GiB |
| 160 | 4 leaves + fold | 383.0 + 95.6 = 478.6 s | 127.2 + 31.1 = 158.4 s | 3.0 | 238 GiB | 79 GiB |

![Proving time by block size, CPU against GPU](block-time.png)

![Peak RAM by block size](block-memory.png)

- One card proves a block of 142 transfers inside Monero's 120 s block time: two leaves of 71, then a fold, in one
  proof of 6.1 MB, 43 KB a transfer.
- A leaf of 71 transfers costs little more than one of 42, as its BLAKE2s table is no bigger: at 42, 41% of the rows
  are padding.
- The card pays from 8 transfers up. A 2-transfer proof is faster on the CPU.
- Peak host memory stops growing at one leaf: 79 GiB for leaves of 40 to 42 transfers, 128 GiB for leaves of 71.
- The power limit costs time: before the host lowered it, the previous version took 29.1 s and 29.8 s at 42
  transfers.
- One proof holds up to 71 transfers: past that the BLAKE2s table outgrows 2^23 rows, the most KoalaBear allows at
  blowup 2.
- The biggest fold run so far checks 4 leaves of 40 (499,504 compressions; a 2^23-row table holds 838,860).
- The circuit packs 28 arithmetic operations a row, 48 in the two rows with leaves of 71 (28 took 42.8 s and 141 GiB
  at 71, with a 5.1 MB proof). The card rebuilds the BLAKE2s table only while no other table is as tall. At 14 a row
  the arithmetic table is as tall at 8 transfers, and the card is slower than the CPU: `pq-block-aggregate` at blowup 8
  took 33.3 s with it and 22.8 s without. At 28 a row it took 11.5 s and 22.4 s, and 42 transfers 32.3 s and 98.9 s.
- These times leave out running the circuit: 4.7 s a block at 42 transfers, 7.9 s at 71.
- Building the circuit and preparing the prover are paid once for each leaf size (142 + 43 s at 42 transfers, 242 + 72
  s at 71). The first proof on a new machine also compiles the quotient's programs (87 to 90 s), then keeps them on
  disk (`P3GPU_JIT_CACHE`).

![Proving time of a 160-transfer block: one machine against four, CPU against GPU](block-timeline.png)

Logs: [GPU](../bench/block-rebuild-3090.txt), [CPU](../bench/block-scaling-3090.txt).

## Migration proofs

Folding migration proofs, 23 December 2026, another box of the same type. GB is 10^9 bytes. The card's limit was 225
W, 300 W for the Polyseed row.

| what is folded | CPU | GPU | peak memory, CPU | peak memory, GPU |
|---|---|---|---|---|
| 1 spend-key migration, blowup 8 | 23.0 s | **11.6 s** | 122 GB | **44 GB** |
| 8 spend-key migrations, blowup 2 | 126.3 s | **48.7 s** | 371 GB | **183 GB** |
| a whole Polyseed migration (20 proofs), blowup 2 | 101.5 s | **29.0 s** | 276 GB | **99 GB** |

The two spend-key rows need more than Plonky3-recursion's default of 2 steps of a sum in a row (`with_horner_pack_k`:
4 and 8 here). At 2 the arithmetic table is as tall as the BLAKE2s table: one migration took 39.8 s and 162 GB with
the card, and eight ran out of memory at 503 GB. Logs:
[migration-fold-gpu.txt](https://github.com/plowsof/monero-pq-regtest/blob/master/bench/results/migration-fold-gpu.txt).

## Where a 42-transfer leaf's time goes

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

## One table

The block circuit's BLAKE2s table at 2^20 rows x 1968 columns, extended at blowup 2 and committed from its
compression inputs: 0.089 s on an RTX 5090, 46.6 billion extended cells a second. An AMD EPYC 7B13 on 30 threads
does 0.73 billion ([log](../bench/table.tsv), `gpu/examples/table`); an EPYC 9684X on 32 cores does 0.84 for the
extension and commit alone.

## What runs on the GPU

The BLAKE2s table of a 42-transfer leaf is 2^23 rows x 1968 columns: 66 GB, 132 GB extended. The card never holds it.
The circuit hands over 16 of its columns (0.5 GB), and the card rebuilds the rest in slices of columns each time it
is read ([rebuild-on-card.md](rebuild-on-card.md)).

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
