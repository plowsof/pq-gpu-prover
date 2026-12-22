//! The proofs' Fiat-Shamir transcript: BLAKE2s over bytes, like `SerializingChallenger32` over a
//! `HashChallenger<u8, Blake2sHash, 32>`, but a field element is sampled as 24 bytes taken mod p
//! instead of by rejection. A rejection loop draws a number of bytes that depends on the bytes, so
//! a recursion circuit cannot follow it with a fixed shape; 24 bytes mod p are within 2^-160 of
//! uniform for a 31-bit field and cost the circuit no more than a sum.
//!
//! Observing a field element absorbs its canonical value as 4 little-endian bytes; sampling bits
//! masks a 4-byte little-endian word; grinding is that of `SerializingChallenger32`.

use core::marker::PhantomData;

use p3_challenger::{
    ByteGrindingChallenger, CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger,
    HashChallenger,
};
use p3_field::{BasedVectorSpace, PrimeField32};
use p3_symmetric::{Hash, MerkleCap};

use crate::Blake2sHash;

/// Bytes drawn for one base field element.
pub const SAMPLE_BYTES: usize = 24;

#[derive(Clone, Debug)]
pub struct Blake2sChallenger<F> {
    inner: HashChallenger<u8, Blake2sHash, 32>,
    _marker: PhantomData<F>,
}

impl<F: PrimeField32> Blake2sChallenger<F> {
    pub fn new(initial_state: Vec<u8>) -> Self {
        Self { inner: HashChallenger::new(initial_state, Blake2sHash), _marker: PhantomData }
    }

    fn sample_base(&mut self) -> F {
        let bytes: [u8; SAMPLE_BYTES] = self.inner.sample_array();
        reduce(&bytes)
    }

    /// Hash what was observed since the last sample; drops one byte (as `SerializingChallenger32`).
    fn squeeze(&mut self) {
        let _: u8 = self.inner.sample();
    }
}

/// `bytes` as a little-endian integer, mod p.
pub fn reduce<F: PrimeField32>(bytes: &[u8]) -> F {
    let p = u64::from(F::ORDER_U32);
    let v = bytes.iter().rev().fold(0u64, |acc, &b| (acc * 256 + u64::from(b)) % p);
    F::from_u32(v as u32)
}

impl<F: PrimeField32> CanObserve<F> for Blake2sChallenger<F> {
    fn observe(&mut self, value: F) {
        self.inner.observe_slice(&value.as_canonical_u32().to_le_bytes());
    }
}

impl<F: PrimeField32, const N: usize> CanObserve<Hash<F, u8, N>> for Blake2sChallenger<F> {
    fn observe(&mut self, values: Hash<F, u8, N>) {
        self.inner.observe_slice(values.as_ref());
    }
}

impl<F: PrimeField32, const N: usize> CanObserve<&MerkleCap<F, [u8; N]>> for Blake2sChallenger<F> {
    fn observe(&mut self, cap: &MerkleCap<F, [u8; N]>) {
        for digest in cap.roots() {
            self.inner.observe_slice(digest);
        }
    }
}

impl<F: PrimeField32, const N: usize> CanObserve<MerkleCap<F, [u8; N]>> for Blake2sChallenger<F> {
    fn observe(&mut self, cap: MerkleCap<F, [u8; N]>) {
        self.observe(&cap);
    }
}

impl<F: PrimeField32, EF: BasedVectorSpace<F>> CanSample<EF> for Blake2sChallenger<F> {
    fn sample(&mut self) -> EF {
        EF::from_basis_coefficients_fn(|_| self.sample_base())
    }
}

impl<F: PrimeField32> CanSampleBits<usize> for Blake2sChallenger<F> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        assert!(bits < 32 && (1u64 << bits) < F::ORDER_U64);
        let word = u32::from_le_bytes(self.inner.sample_array()) as usize;
        word & ((1 << bits) - 1)
    }
}

impl<F: PrimeField32> GrindingChallenger for Blake2sChallenger<F> {
    type Witness = F;

    fn grind(&mut self, bits: usize) -> F {
        assert!(bits < 32 && (1u64 << bits) < F::ORDER_U64);
        if bits == 0 {
            return F::ZERO;
        }
        let mut squeezed = self.clone();
        squeezed.squeeze();
        let mask = (1usize << bits) - 1;
        let index = squeezed
            .inner
            .find_witness(
                u64::from(F::ORDER_U32),
                |i| F::from_u64(i).as_canonical_u32().to_le_bytes(),
                |bytes: [u8; 4]| (u32::from_le_bytes(bytes) as usize & mask) == 0,
            )
            .expect("no proof-of-work witness");
        let witness = F::from_u64(index);
        assert!(self.check_witness(bits, witness));
        witness
    }

    fn check_witness(&mut self, bits: usize, witness: F) -> bool {
        if bits == 0 {
            return true;
        }
        self.squeeze();
        self.observe(witness);
        self.sample_bits(bits) == 0
    }
}

impl<F: PrimeField32> FieldChallenger<F> for Blake2sChallenger<F> {}

#[cfg(test)]
mod tests {
    use super::*;
    use p3_field::PrimeCharacteristicRing;
    use p3_koala_bear::KoalaBear;

    #[test]
    fn reduce_is_the_integer_mod_p() {
        let mut b = [0u8; SAMPLE_BYTES];
        b[0] = 5;
        assert_eq!(reduce::<KoalaBear>(&b), KoalaBear::from_u32(5));
        b[4] = 1; // 2^32 mod p
        let p = u64::from(KoalaBear::ORDER_U32);
        assert_eq!(reduce::<KoalaBear>(&b), KoalaBear::from_u64((5 + (1u64 << 32)) % p));
        assert_eq!(reduce::<KoalaBear>(&[0xff; SAMPLE_BYTES]).as_canonical_u32() as u64, {
            let mut v = 0u128;
            for _ in 0..SAMPLE_BYTES {
                v = (v * 256 + 255) % p as u128;
            }
            v as u64
        });
    }

    #[test]
    fn grinding_round_trips() {
        let mut c = Blake2sChallenger::<KoalaBear>::new(vec![1, 2, 3]);
        c.observe(KoalaBear::from_u32(7));
        let mut v = c.clone();
        let w = c.grind(8);
        assert!(v.check_witness(8, w));
        let s1: KoalaBear = c.sample();
        let s2: KoalaBear = v.sample();
        assert_eq!(s1, s2);
    }
}
