//! Added to this copy of p3-merkle-tree (pq-zk/vendor): a hook that lets another crate hash a
//! Merkle tree elsewhere, such as on a GPU. With no hook set nothing changes.
//!
//! The tree's shape (layers, arities, which matrices join which layer) is planned here as always;
//! the hook only computes the digests, and must return exactly the layers the CPU code would:
//! layer 0 hashes the rows of its matrices with the hasher, each layer above compresses `arity`
//! children (the rest of the `N` slots zero) and, if it has matrices, compresses that with the
//! hash of the matching row (zero past their height). Every layer is padded with zero digests.
//! Field elements are passed as their 32-bit words (Montgomery form for MontyField31 fields).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

/// One matrix, readable a band of rows at a time.
pub struct HookMatrix<'a> {
    pub height: usize,
    pub width: usize,
    /// Copy rows `first..first + out.len() / width` into `out`, row-major.
    pub copy_rows: Box<dyn Fn(usize, &mut [u32]) + Sync + 'a>,
    /// The matrix as contiguous pieces side by side, when it is stored that way (vendored p3-matrix).
    pub parts: Option<Vec<p3_matrix::RawPart>>,
}

pub struct HookLayer<'a> {
    /// Children folded into each node: 0 at the leaves.
    pub arity: usize,
    /// Nodes computed in this layer, before padding.
    pub computed: usize,
    /// Length of the layer after padding with zero digests.
    pub padded: usize,
    /// Matrices hashed into this layer, all of one height, in insertion order.
    pub matrices: Vec<HookMatrix<'a>>,
}

/// `core::any::type_name` of every type the digests depend on.
pub struct HookTypes {
    pub field: &'static str,
    pub digest_word: &'static str,
    pub hasher: &'static str,
    pub compressor: &'static str,
    pub arity: usize,
    pub digest_elems: usize,
}

/// Returns every layer, each `padded` digests of [`digest_words`] words, or `None` to leave the work to the CPU code.
pub type TreeHook = fn(&HookTypes, &[HookLayer<'_>]) -> Option<Vec<Vec<u32>>>;

static HOOK: AtomicUsize = AtomicUsize::new(0);

/// Set the hook, or remove it with `None`.
pub fn set_tree_hook(hook: Option<TreeHook>) {
    HOOK.store(hook.map_or(0, |f| f as usize), Ordering::SeqCst);
}

/// Words a digest of `D` elements of `W` takes on the hook's side, or `None` if it does not travel as words:
/// digests of 32-bit words go word by word, digests of bytes (such as BLAKE2s's 32) four bytes a little-endian word.
pub fn digest_words<W, const D: usize>() -> Option<usize> {
    let size = core::mem::size_of::<W>();
    ((size == 4 || size == 1) && (D * size) % 4 == 0).then(|| D * size / 4)
}

/// One digest from its words ([`digest_words`] must be `Some`).
pub(crate) fn to_digest<W, const D: usize>(words: &[u32]) -> [W; D] {
    if core::mem::size_of::<W>() == 4 {
        core::array::from_fn(|i| unsafe { core::mem::transmute_copy::<u32, W>(&words[i]) })
    } else {
        core::array::from_fn(|i| unsafe { core::mem::transmute_copy::<u8, W>(&words[i / 4].to_le_bytes()[i % 4]) })
    }
}

/// Every digest of a layer from its words ([`digest_words`] must be `Some`), on several threads: the same as
/// [`to_digest`] on each.
pub(crate) fn to_digests<W: Copy + Send + Sync + Default, const D: usize>(words: &[u32]) -> alloc::vec::Vec<[W; D]> {
    use p3_maybe_rayon::prelude::*;
    let dw = digest_words::<W, D>().expect("digest words");
    let n = words.len() / dw;
    let mut out = alloc::vec![[W::default(); D]; n];
    out.par_chunks_mut(1 << 14).enumerate().for_each(|(k, part)| {
        let src = &words[k * (1 << 14) * dw..];
        if cfg!(target_endian = "little") {
            // A digest of D words of 1 or 4 bytes is its words' bytes in order, little-endian: the same bytes.
            let bytes = part.len() * D * core::mem::size_of::<W>();
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), part.as_mut_ptr().cast::<u8>(), bytes);
            }
        } else {
            for (d, c) in part.iter_mut().zip(src.chunks_exact(dw)) {
                *d = to_digest::<W, D>(c);
            }
        }
    });
    out
}

pub(crate) fn hook() -> Option<TreeHook> {
    let raw = HOOK.load(Ordering::SeqCst);
    (raw != 0).then(|| unsafe { core::mem::transmute::<usize, TreeHook>(raw) })
}
