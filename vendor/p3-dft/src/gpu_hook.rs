//! Added to this copy of p3-dft (pq-zk/vendor): a hook that lets another crate run
//! `Radix2DitParallel::coset_lde_batch` elsewhere, such as on a GPU. With no hook set nothing changes.
//!
//! The hook sees field elements as their 32-bit words (Montgomery form for MontyField31 fields) and
//! must return the same words the CPU code would store: the evaluations in bit-reversed row order.

use alloc::vec::Vec;
use core::any::type_name;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicUsize, Ordering};

use p3_field::TwoAdicField;
use p3_matrix::dense::RowMajorMatrix;

/// The input to one LDE: `values` is `height` rows of `width` words, row-major.
pub struct LdeRequest<'a> {
    /// `core::any::type_name` of the field.
    pub field: &'static str,
    pub values: &'a [u32],
    pub width: usize,
    pub added_bits: usize,
    /// The coset shift, as a word.
    pub shift: u32,
    /// Generator of the subgroup of size `height`, and of size `height << added_bits`, as words.
    pub g_small: u32,
    pub g_big: u32,
}

/// Returns `None` to leave the work to the CPU code.
pub type LdeHook = fn(&LdeRequest<'_>) -> Option<Vec<u32>>;

/// Frees an LDE's input once the hook is done with it: freeing gigabytes takes the operating system about 0.5 s
/// for 8 GB, which a hook can move off the prover's path, onto another thread. Without one it is dropped here.
pub type Release = fn(alloc::boxed::Box<dyn core::any::Any + Send>);

static RELEASE: AtomicUsize = AtomicUsize::new(0);

/// Set the release hook, or remove it with `None`.
pub fn set_release_hook(hook: Option<Release>) {
    RELEASE.store(hook.map_or(0, |f| f as usize), Ordering::SeqCst);
}

pub(crate) fn release() -> Option<Release> {
    match RELEASE.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a Release.
        p => Some(unsafe { core::mem::transmute::<usize, Release>(p) }),
    }
}

static HOOK: AtomicUsize = AtomicUsize::new(0);

/// Set the hook, or remove it with `None`.
pub fn set_lde_hook(hook: Option<LdeHook>) {
    HOOK.store(hook.map_or(0, |f| f as usize), Ordering::SeqCst);
}

fn word<F: Copy>(x: F) -> u32 {
    // Only called once the size check in `try_lde` passed.
    unsafe { core::mem::transmute_copy::<F, u32>(&x) }
}

pub(crate) fn try_lde<F: TwoAdicField>(
    mat: &RowMajorMatrix<F>,
    added_bits: usize,
    shift: F,
) -> Option<RowMajorMatrix<F>> {
    let raw = HOOK.load(Ordering::SeqCst);
    if raw == 0 || size_of::<F>() != 4 || align_of::<F>() != 4 || mat.values.is_empty() {
        return None;
    }
    let hook: LdeHook = unsafe { core::mem::transmute::<usize, LdeHook>(raw) };
    let width = mat.width;
    let height = mat.values.len() / width;
    if !height.is_power_of_two() {
        return None;
    }
    let log_h = height.trailing_zeros() as usize;
    let values = unsafe { core::slice::from_raw_parts(mat.values.as_ptr().cast::<u32>(), mat.values.len()) };
    let req = LdeRequest {
        field: type_name::<F>(),
        values,
        width,
        added_bits,
        shift: word(shift),
        g_small: word(F::two_adic_generator(log_h)),
        g_big: word(F::two_adic_generator(log_h + added_bits)),
    };
    let out = hook(&req)?;
    assert_eq!(out.len(), (height << added_bits) * width, "LDE hook returned the wrong size");
    // Same size and alignment, and the hook only answers for fields it knows.
    let mut out = core::mem::ManuallyDrop::new(out);
    let values = unsafe { Vec::from_raw_parts(out.as_mut_ptr().cast::<F>(), out.len(), out.capacity()) };
    Some(RowMajorMatrix::new(values, width))
}
