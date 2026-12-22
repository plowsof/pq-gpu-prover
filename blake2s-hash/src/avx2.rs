//! Eight one-block BLAKE2s-256 hashes side by side with AVX2: messages of at most 64 bytes, all of one length,
//! which covers a grinding candidate (36 bytes) and a Merkle node (two digests, 64 bytes).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const IV: [u32; 8] = [0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A, 0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19];
const SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Hashes 8 messages of `len` (at most 64) bytes, back to back in `input`, into `out`. Call only if `available()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn hash8(input: &[u8], len: usize, out: &mut [[u8; 32]]) {
    debug_assert!(len <= 64 && input.len() == 8 * len && out.len() == 8);
    // the 16 message words of each lane, zero-padded
    let mut words = [[0u32; 8]; 16];
    for k in 0..8 {
        let mut block = [0u8; 64];
        block[..len].copy_from_slice(&input[k * len..(k + 1) * len]);
        for w in 0..16 {
            words[w][k] = u32::from_le_bytes(block[4 * w..4 * w + 4].try_into().unwrap());
        }
    }
    let m: [__m256i; 16] = core::array::from_fn(|w| _mm256_loadu_si256(words[w].as_ptr() as *const __m256i));
    let splat = |x: u32| _mm256_set1_epi32(x as i32);
    let h0 = IV[0] ^ 0x0101_0020;
    let h: [u32; 8] = [h0, IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7]];
    let mut v: [__m256i; 16] = [
        splat(h[0]), splat(h[1]), splat(h[2]), splat(h[3]), splat(h[4]), splat(h[5]), splat(h[6]), splat(h[7]),
        splat(IV[0]), splat(IV[1]), splat(IV[2]), splat(IV[3]),
        splat(IV[4] ^ len as u32), splat(IV[5]), splat(!IV[6]), splat(IV[7]),
    ];
    let r16 = _mm256_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    let r8 = _mm256_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    macro_rules! g {
        ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
            v[$a] = _mm256_add_epi32(_mm256_add_epi32(v[$a], v[$b]), $x);
            v[$d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[$d], v[$a]), r16);
            v[$c] = _mm256_add_epi32(v[$c], v[$d]);
            let t = _mm256_xor_si256(v[$b], v[$c]);
            v[$b] = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
            v[$a] = _mm256_add_epi32(_mm256_add_epi32(v[$a], v[$b]), $y);
            v[$d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[$d], v[$a]), r8);
            v[$c] = _mm256_add_epi32(v[$c], v[$d]);
            let t = _mm256_xor_si256(v[$b], v[$c]);
            v[$b] = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
        };
    }
    for s in &SIGMA {
        g!(0, 4, 8, 12, m[s[0]], m[s[1]]);
        g!(1, 5, 9, 13, m[s[2]], m[s[3]]);
        g!(2, 6, 10, 14, m[s[4]], m[s[5]]);
        g!(3, 7, 11, 15, m[s[6]], m[s[7]]);
        g!(0, 5, 10, 15, m[s[8]], m[s[9]]);
        g!(1, 6, 11, 12, m[s[10]], m[s[11]]);
        g!(2, 7, 8, 13, m[s[12]], m[s[13]]);
        g!(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    let mut res = [[0u32; 8]; 8];
    for i in 0..8 {
        let x = _mm256_xor_si256(_mm256_xor_si256(splat(h[i]), v[i]), v[i + 8]);
        _mm256_storeu_si256(res[i].as_mut_ptr() as *mut __m256i, x);
    }
    for (k, o) in out.iter_mut().enumerate() {
        for i in 0..8 {
            o[4 * i..4 * i + 4].copy_from_slice(&res[i][k].to_le_bytes());
        }
    }
}
