# Throughput log

Every attempt to make the GPU faster gets a row in `throughput.tsv`, kept or not, so progress can be charted.

The metric is `examples/throughput` (in `gpu/`): one table's coset low-degree extension and BLAKE2s Merkle
commitment, about 80% of a block proof's work, as billions of extended cells per second. Each run checks that the
GPU's Merkle root equals Plonky3's; a row with `roots_equal` = no is a failed attempt, never a result.

Columns: UTC time; commit of this repository; what was tried; `yes` if it stayed in the code; GPU and CPU of the
machine; table shape (log2 rows, columns, blowup); CPU and GPU throughput (best of 3 runs); roots equal; note.

The reference shape is 2^20 rows by 1968 columns at blowup 2: the block circuit's BLAKE2s table.
