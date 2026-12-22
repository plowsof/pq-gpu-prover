//! BLAKE2s-256 (unkeyed, 32-byte output) as the byte hasher of the proofs: Merkle leaves, Merkle nodes, the
//! transcript and its grinding. Plonky3 hashes those in batches through `hash_many`; this hashes eight messages
//! side by side with AVX2 (four with SSE4.1, one at a time elsewhere), so the digests are those of BLAKE2s-256 and
//! only the speed changes.

mod avx2;
pub mod challenger;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use blake2s_simd::many::{hash_many, HashManyJob};
use blake2s_simd::Params;
use p3_symmetric::CryptographicHasher;

/// BLAKE2s compressions done so far (64 bytes each, at least one a hash), counted when `COUNTING` is on: what a
/// verifier inside a block proof would have to prove.
pub static COMPRESSIONS: AtomicU64 = AtomicU64::new(0);
/// Turns the count on; off by default, as counting costs a shared atomic per hash.
pub static COUNTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn count(bytes: usize, messages: usize) {
    if COUNTING.load(Ordering::Relaxed) {
        COMPRESSIONS.fetch_add((bytes.div_ceil(64).max(1) * messages) as u64, Ordering::Relaxed);
    }
}

fn params() -> Params {
    let mut p = Params::new();
    p.hash_length(32);
    p
}

fn digest(h: &blake2s_simd::Hash) -> [u8; 32] {
    h.as_bytes().try_into().expect("32-byte digest")
}

fn has_avx2() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(avx2::available)
}

#[derive(Copy, Clone, Debug, Default)]
pub struct Blake2sHash;

impl CryptographicHasher<u8, [u8; 32]> for Blake2sHash {
    const LANES: usize = 8;

    fn hash_iter<I: IntoIterator<Item = u8>>(&self, input: I) -> [u8; 32] {
        let bytes: Vec<u8> = input.into_iter().collect();
        self.hash_slice(&bytes)
    }

    fn hash_slice(&self, input: &[u8]) -> [u8; 32] {
        count(input.len(), 1);
        digest(&params().hash(input))
    }

    fn hash_iter_slices<'a, I: IntoIterator<Item = &'a [u8]>>(&self, input: I) -> [u8; 32] {
        let mut s = params().to_state();
        let mut n = 0;
        for part in input {
            n += part.len();
            s.update(part);
        }
        count(n, 1);
        digest(&s.finalize())
    }

    fn hash_many(&self, input: &[u8], out: &mut [[u8; 32]]) {
        if out.is_empty() {
            return;
        }
        let len = input.len() / out.len();
        assert_eq!(len * out.len(), input.len(), "messages of one length");
        count(len, out.len());
        #[cfg(target_arch = "x86_64")]
        if (1..=64).contains(&len) && out.len() % 8 == 0 && has_avx2() {
            for (msgs, digests) in input.chunks_exact(8 * len).zip(out.chunks_exact_mut(8)) {
                // SAFETY: AVX2 is present
                unsafe { avx2::hash8(msgs, len, digests) };
            }
            return;
        }
        let p = params();
        let mut jobs: Vec<HashManyJob> = if len == 0 {
            (0..out.len()).map(|_| HashManyJob::new(&p, &[])).collect()
        } else {
            input.chunks_exact(len).map(|m| HashManyJob::new(&p, m)).collect()
        };
        hash_many(jobs.iter_mut());
        for (o, j) in out.iter_mut().zip(&jobs) {
            *o = digest(&j.to_hash());
        }
    }
}

#[cfg(test)]
mod tests {
    use blake2::{Blake2s256, Digest};

    use super::*;

    #[test]
    fn digests_are_blake2s_256() {
        for len in [0usize, 1, 36, 63, 64, 65, 128, 200, 1000] {
            let msg: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
            let want: [u8; 32] = Blake2s256::digest(&msg).into();
            assert_eq!(Blake2sHash.hash_slice(&msg), want, "{len}");
            assert_eq!(Blake2sHash.hash_iter(msg.iter().copied()), want);
            assert_eq!(Blake2sHash.hash_iter_slices([&msg[..len / 2], &msg[len / 2..]]), want);
            for n in [1usize, 3, 8, 9, 16, 17] {
                let many: Vec<u8> = (0..n).flat_map(|k| msg.iter().map(move |b| b ^ k as u8)).collect();
                let mut out = vec![[0u8; 32]; n];
                Blake2sHash.hash_many(&many, &mut out);
                for (k, o) in out.iter().enumerate() {
                    let m: Vec<u8> = msg.iter().map(|b| b ^ k as u8).collect();
                    let w: [u8; 32] = Blake2s256::digest(&m).into();
                    assert_eq!(*o, w, "{len} {n} {k}");
                }
            }
        }
    }
}
