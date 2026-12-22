//! Hashes a second of 36-byte messages (a grinding candidate) on one thread: one at a time, and through hash_many.
use std::time::Instant;

use p3_symmetric::CryptographicHasher;
use pq_blake2s_hash::Blake2sHash;

fn main() {
    let n = 1u32 << 22;
    let mut msg = [7u8; 36];
    let t = Instant::now();
    let mut acc = 0u8;
    for i in 0..n {
        msg[32..].copy_from_slice(&i.to_le_bytes());
        acc ^= Blake2sHash.hash_slice(&msg)[0];
    }
    let one = n as f64 / t.elapsed().as_secs_f64();
    let mut batch = vec![0u8; 36 * 8];
    let mut out = [[0u8; 32]; 8];
    let t = Instant::now();
    for i in 0..n / 8 {
        for k in 0..8 {
            batch[36 * k..36 * k + 32].copy_from_slice(&[7; 32]);
            batch[36 * k + 32..36 * k + 36].copy_from_slice(&(8 * i + k as u32).to_le_bytes());
        }
        Blake2sHash.hash_many(&batch, &mut out);
        acc ^= out[0][0];
    }
    let many = n as f64 / t.elapsed().as_secs_f64();
    let t = Instant::now();
    for i in 0..n {
        msg[32..].copy_from_slice(&i.to_le_bytes());
        use blake2::Digest;
        acc ^= blake2::Blake2s256::digest(msg)[0];
    }
    let old = n as f64 / t.elapsed().as_secs_f64();
    println!("one thread: blake2 crate {:.1} M/s, blake2s_simd one at a time {:.1} M/s, hash_many {:.1} M/s ({acc})", old / 1e6, one / 1e6, many / 1e6);
}
