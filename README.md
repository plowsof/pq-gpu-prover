# pq-gpu-prover

GPU proving for Plonky3 STARKs over KoalaBear with BLAKE2s commitments (no Poseidon), for the block proofs of
[FCMP-PQ](https://github.com/plowsof/monero-pq-regtest/blob/master/FCMP-PQ.md).

![Proving time by block size, CPU against GPU](docs/block-time.png)

One RTX 3090 proves a block of 142 transfers in 103 s, inside Monero's 120 s block time. The proof is 6.1 MB and is
checked in about 50 ms. The card was held to 225 W (default 350 W). The times are for proving alone, once the circuit
is built and has run.

- [Results](docs/results.md): every number, memory, where the time goes, what runs on the GPU
- [History](docs/history.md): attempts and improvements
- [How it works](docs/rebuild-on-card.md): tables bigger than the card, rebuilt from their inputs
- [Build and use](docs/build.md)

Every kernel is in this repository, under the MIT licence.
