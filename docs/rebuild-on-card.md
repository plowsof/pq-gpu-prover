# Plan: rebuild the BLAKE2s table on the card instead of storing it

Status: steps 1 to 6 done (see Results so far). Numbers marked *measured* come from the logs named; numbers marked
*estimate* are worked out from them and have not been run.

## Why

A 42-transfer leaf proves in 51.8 s with the GPU hybrid (*measured*, RTX 3090 + EPYC 7443, 22 December 2026). Its
biggest table, the BLAKE2s compressions, is 2^23 rows x 1968 columns: 66 GB, and 132 GB once extended. The card
holds 24 GB, so today the extension lives in host RAM. Every step that reads it moves it over PCIe again:

| step | today | what moves |
|---|---|---|
| commit | column slices to the card, extended, hashed, written back | 66 GB in, 132 GB out |
| quotient | rows streamed to the card (65%) and read by the CPU (35%) | most of 132 GB in |
| openings | sums over the extension, card 85%, CPU 15% | most of 132 GB in, twice |
| queries | 214 rows read from host memory | small |

Copies already run at the PCIe limit both ways: 18 to 21.5 GB/s against 20.2 GB/s for one contiguous copy
(*measured*, `regbench`). Registering host memory and copying straight to columns is slower (2.6 to 20 GB/s), so it
is dropped. The only way to go faster is to move less.

The table comes from 12 MB of compression inputs (491,925 compressions for 42 transfers). The card builds a 2^20-row
table from its inputs, extends it and commits it in 0.249 s, against 6.02 s on the CPU (*measured*,
`examples/table 20 1`, 16.6 billion extended cells a second). None of the open GPU provers handles tables bigger
than the card. They keep each piece on the card, and Airbender, Boojum and ZisK recompute data instead of storing
it (zksync-airbender `gpu_prover/src/prover/trace_holder.rs`, zksync-crypto-gpu `shivini/src/data_structures/cache.rs`,
pil2-proofman `stream_commit.cuh`).

## The idea

Keep only the compression inputs and the Merkle tree on the card. Whenever a step needs the extended table, rebuild
it from the inputs, a slice of columns at a time, use the slice, and drop it. Each BLAKE2s row is one compression, so
any set of columns can be rebuilt for all rows without the others.

The resident mode (`enable_resident`) already has a hook at every place the prover reads an extended table:

| hook | what it gives | with a rebuilt table |
|---|---|---|
| `DeviceHooks::commit` | leaf digests and tree | each slice: rebuild, extend, absorb leaf hashes, drop |
| `DeviceHooks::rows` | rows at query indices | one more pass: each slice gives its columns of those rows |
| `DeviceHooks::siblings` | Merkle paths | from the tree kept on the card |
| `OpenHooks::bary` | values at the opening point | per slice, column sums added up |
| `OpenHooks::reduce` | DEEP sums, one extension value a row | per slice, added into one 2^24-row sum on the card (512 MB) |
| `quotient_from_device` | the quotient | per group of constraints, see below |

So the plan adds a new kind of handle behind these hooks: "rebuilt from inputs", next to "resident on the card".
Plonky3's code above the hooks does not change.

## The hard part: the quotient

Each row's constraints read many of the 1968 columns, so the quotient cannot run one column slice at a time as it
is. But it is a sum: alpha^k times each constraint, added up. So:

1. Find the columns each constraint of the BLAKE2s AIR reads (this row and the next).
2. Group the constraints so that each group reads at most S columns (S about 64 to 128, set by card memory), in
   the way SP1 chunks constraints by the columns they touch.
3. For each group, rebuild just its columns, run the existing compiled constraint program on them (columns
   renumbered), and add its share into the quotient on the card.

What this costs depends on how much the groups' columns overlap. BLAKE2s rounds are local, so the overlap should be
small, but that has to be counted before anything is built (step 1 below).

The permutation (lookup) columns of the table, 72 of them, depend on the challenges. They are 2.4 GB, 4.8 GB
extended: they can stay stored, on the card or in host memory, as they are now.

## Steps, each with a gate

1. **Count, no GPU needed.** For the BLAKE2s AIR: columns per constraint, a grouping for S = 64 and 128, and the
   overlap factor (total columns rebuilt for the quotient / 1968). *Gate:* overlap under about 3, or rethink.
2. **One full-size rebuild pass, on a rented card.** Rebuild, extend and hash all 1968 columns of a 2^23-row table
   in slices, from inputs, timed. *Estimate:* about 2 s (8 times the 2^20 table). *Gate:* under 5 s.
3. **The rebuilt handle:** commit, rows, siblings, bary and reduce from inputs. Checked against Plonky3's CPU code
   word for word at small sizes (`match_cpu`-style tests, run on the rented box).
4. **The quotient by groups**, checked the same way (`PQT_GPU=check` on the block circuit).
5. **Host memory.** The circuit run hands the prover the compression inputs instead of the 66 GB table (a change in
   the Plonky3-recursion fork's BLAKE2s table). Until then the host still builds the table, but no longer stores its
   132 GB extension.
6. **Measure** a 42-transfer leaf and the 160-transfer block on the same box type, CPU against GPU, and update the
   README charts.

## Results so far

**Step 1, done (22 December 2026).** The BLAKE2s table's compiled constraint program (`P3GPU_GROUPS=1`, branch
`groups`): 2,747 constraints over all 1,968 columns. 1,960 read one column, 536 read two, the widest 49. Grouped
greedily into sets of at most 64 columns: 80 groups, 4,432 columns rebuilt in all, an overlap of 2.25 (32: 3.67,
128: 2.60, 256: 2.49). Under 3: go.

**Step 2, done (22 December 2026, RTX 3090 + EPYC 7443).** `examples/rebuild` (`blake2s_table_rebuild_commit`):

| table | slices | rebuilt commit | of which: building, extending, hashing | check |
|---|---|---|---|---|
| 2^20 x 1968, blowup 2 | 128 columns | 0.370 s | 0.08, 0.25, 0.04 s | root equal to the whole extension on the card (0.284 s) |
| 2^23 x 1968, blowup 2 | 128 columns | 4.25 s | 0.61, 3.32, 0.32 s | root equal to Plonky3's CPU commit (67.3 s) |
| 2^23 x 1968, blowup 2 | 64 columns | 4.71 s | 1.16, 3.24, 0.32 s | same root |

Under 5 s: go. It is about twice the estimate: each slice is extended by the general NTT path (about 8 billion cells a
second), not the fused kernels the whole-table path uses at 2^20 (16.6 billion). Every step after this one rebuilds the
table at least once, so a faster slice extension pays several times over.

**Step 3, done (22 December 2026, RTX 3090 + EPYC 7402P).** `enable_rebuild` in resident mode: a commit whose leaf
layer is one BLAKE2s table keeps only its compression inputs, read back from the table's 16 bus columns and checked
against it (sampled rows; every row with `P3GPU_REBUILD_CHECK=1`). Each hook then rebuilds the table a slice at a
time: leaves, the opening sums at both points in one pass, the row sums FRI's batch reduction needs, and the query
rows. Slices are as wide as free card memory allows (at most 128 columns), and a pass that fails is run again with
narrower slices. `examples/rebuild_pcs` commits and opens the main and permutation tables as the block proof does
(214 queries) and compares with Plonky3 on the CPU:

| tables | proof |
|---|---|
| block set at 2^14 and 2^16 BLAKE2s rows, every row checked | byte for byte the CPU's (3,254,535 and 3,343,078 bytes) |
| 2^23 x 1968 BLAKE2s, 2^23 x 72, two small | byte for byte the CPU's (2,531,957 bytes) |

At 2^23 (*measured*):

| | Plonky3 on the CPU (48 threads) | rebuilt on the card |
|---|---|---|
| commit | 80.8 s | 4.6 s (leaves pass 3.76 s) |
| open | 33.5 s | 12.1 s: opening sums 2.69 s, row sums 3.94 s, query rows 3.47 s |
| host memory for the table's extension | 132 GB | none |

Every pass costs about one rebuild, 3.5 to 4 s, almost all of it building and extending slices. A faster slice
extension (the fused kernels of `p3g_blake2s_lde`, made to work on one slice) is the lever for every pass at once.

Before the 42-transfer leaf can use this: its other big tables (2^21 x 920 main, 2^21 x 464 and 2^23 x 72
permutation, 2^21 x 371 and 2^23 x 42 preprocessed) need about 39 GB extended, more than the card, so they need
handles whose extensions stay in host memory behind the same hooks; and the quotient by groups (step 4).

**Step 4, done (22 December 2026, RTX 3090 + EPYC 7443, 23 cores).** The quotient by groups, then the 42-transfer
leaf end to end (`PQT_GPU=rebuild`). Each change was checked before the leaf ran: the full-size `rebuild_pcs` proof
stays byte for byte the same (proof hash `e32ea9b5b23dc2d1`), the 8-transfer leaf's five quotients equal the CPU's
(`PQT_GPU=rebuild-check`), and every leaf proof verifies. 42-transfer leaf, *measured*:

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

Where the 28.1 s goes (Plonky3's spans, *measured*): building the circuit's traces 1.5 s; main commit 5.1 s (table
leaves 3.2 s); permutation traces 2.1 s on the CPU; their commit 1.6 s; quotients 8.7 s (side by side: the arithmetic
table's on the CPU, 8.7 s, and this table's on the card, 7.9 s: 5.3 s rebuilding 3,116 columns in 25 groups, 2.6 s
running the compiled programs); openings 5.4 s; FRI queries 3.0 s (the query-rows pass 2.9 s).

Notes:
- Groups: 2,747 constraints merged by shared columns into 25 groups of at most 128 columns, 3,116 columns rebuilt
  (1.58 times the table; the first greedy grouping at 64 rebuilt 4,432).
- Compiled programs: one CUDA kernel a group, compiled once with NVRTC (87 s on 23 threads) and kept as cubins
  (`P3GPU_JIT_CACHE`); the quotient's result is the same as the interpreter's. `P3GPU_QUOTIENT_JIT=0` uses the
  interpreter.
- Opening sums: f(z) for f of degree < n is a sum over the trace domain H as well as over the coset gH, so the sums are
  made over the table as built (no extension) and scaled by g^n (z^n - 1)/(z^n - g^n). Row sums are linear in the
  columns: summed over H, then eight columns extended instead of 1,968. `P3GPU_B2_SUMS_ON_LDE=1` uses the extension.
- Stand-in: the prover copied every trace before committing, the 66 GB table too (1.6 s). The table's inputs are now
  taken from it first and zeros are committed in its place; a stand-in the card does not commit stops the proof
  (`P3GPU_COPY_TRACES=1` copies as before).
- The extension (NTT) reaches about 35 to 40% of the card's memory bandwidth (*estimate* from bytes moved and pass
  times); the leaves, quotient and query-rows passes all depend on it.

**Step 5, done (22 December 2026).** The circuit hands over the table's last 16 columns alone, the bus columns
(`set_blake2s_bus_trace` in the Plonky3-recursion fork, branch `blake2s-bus-trace`): 0.5 GB. They hold every
compression's input and output halves, so they determine the other 1,952 columns, and they are the only columns the
lookups read. The prover takes the inputs from them and commits zeros as a stand-in; a card that does not take the
table has it made whole again on the CPU. 42-transfer leaf, both ways on one box (RTX 3090 + EPYC 7443, 23 cores; a
slower one than step 4's), *measured*:

| handed over | proved in | peak host memory |
|---|---|---|
| the whole table | 29.8 s | 176.1 GB |
| its 16 bus columns | 29.1 s, 29.8 s | 137.7 GB |

The gain is memory, not time: building the circuit's tables went from 1.6 s to 1.0 s. It is 38 GB and not 66
because the table's padding rows (41% of them) were never written, so never held.

Checks: the bus columns equal the full table's last 16 (the fork's test); the 8-transfer leaf's five quotients equal
the CPU's; the 8-transfer leaf also proves and verifies with the table made whole on the CPU
(`P3GPU_COPY_TRACES=1`); the `rebuild_pcs` proof is unchanged.

Memory sampled five times a second: 25 GB while the circuit is built and run, 52 GB while the prover is prepared, 73
GB at the main commit, 85 GB at the permutation commit, then a peak of 136 GB in the quotient step, 108 GB of it held
until the proof ends. The quotient step is what to cut next: the arithmetic table's quotient runs on the CPU (only 5 of
the 6 tables' quotients are counted on the card), which first copies its three extended matrices, 29.4 GB, twice. The
process's memory map shows both copies: one gone after a second, one kept.

**Step 6, done (22 December 2026).** Those copies are gone: the prover reads the matrices the hooks already hold in
host memory, and does not lay a quotient out for the card when the card's program has too few registers for it (the
arithmetic table's needs 58 extension registers, the card's has 48). 42-transfer leaf, *measured*: 84.7 GB at the peak,
was 137.7 GB; the arithmetic table's quotient 5.5 s on the CPU, was 9.6 s. The peak is now at the permutation commit
(83 GB sampled); the quotient step adds nothing to it. The checks of step 5 pass again.

Every block size from 2 to 160 transfers is in [results.md](results.md). The host lowered the card's power limit to
225 W before those runs, so their times are not comparable with the ones above.

What to cut next, for time: at 225 W the card spends 9.55 s of the 10.5 s quotient step in the BLAKE2s table's passes,
6.7 s of it rebuilding columns, and the CPU's part takes 5.5 s beside it. Faster slices (table and extension) shorten
the main commit, the quotient and the opened rows together.

**When it applies.** The table must be alone at the greatest height of its commitment: tables of one height are hashed
together, row by row, in the leaves. Packing 28 arithmetic operations a row keeps the arithmetic table shorter; at 14
it is as tall at 2 and 8 transfers (and, from operation counts, at 16 and 24). The prover then copies or makes the
whole table on the CPU, as without rebuilding. (Before 846e320 it had already put the stand-in in the table's place,
and the commit stopped the proof: found with `pq-block-aggregate`, checked since with `PQT_ALU_LANES=14
PQT_GPU=rebuild-check P3GPU_REBUILD_MIN_ROWS=0`.)

## What it could give (*estimate*)

| | today (*measured*) | with rebuilding (*estimate*) |
|---|---|---|
| commit of the big table | about 17 s | about 2 s |
| openings | about 11 s | about 2 to 4 s (two passes) |
| quotient | about 12.6 s | about the same, more with overlap, less with a better constraint compiler |
| 42-transfer leaf | 51.8 s | about 20 to 30 s (*measured* after step 4: 28.1 s) |
| host memory per leaf | about 300 GiB | under 170 GiB after step 4 (*measured*: 176 GB), *measured* after step 5: 138 GB, after step 6: 85 GB |

Lower host memory matters as much as time: leaves would fit far cheaper machines.

## Risks

- The overlap in step 1 may be large, which makes the quotient expensive.
- The card must hold the inputs, the tree, one slice, the DEEP sum and the lookup columns at once: about 4 to 8 GB at
  S = 64, under the 16 GB of a 5080.
- Other tables stay on today's path; they are small.
- Proofs must stay identical to what the CPU makes: every step is checked against Plonky3's code.
