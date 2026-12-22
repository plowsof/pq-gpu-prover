//! Added to this copy of p3-fri (pq-zk/vendor): hooks that open matrices kept on a device, such as a GPU
//! (`Mmcs::commit_ldes_on_device`), without copying them back. With no hooks set nothing changes.
//!
//! Field elements are 32-bit words (Montgomery form for MontyField31 fields); an extension element is its
//! basis coefficients in order. Every result is a field value fixed by the inputs, so the device may compute it
//! in any order and must return exactly what the CPU code would.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

/// One term of a reduced opening (see [`ReduceRequest`]).
pub struct ReduceTerm<'a> {
    pub handle: u64,
    pub mat: usize,
    pub width: usize,
    /// Index into the request's points.
    pub point: usize,
    /// alpha to this term's offset.
    pub coeff: &'a [u32],
    /// sum_i alpha^i y_i over the matrix's claimed values at the point.
    pub y: &'a [u32],
}

/// For the `height` rows j of a group of matrices (bit-reversed LDEs, row j at x_j = g * omega^bitrev(j)),
/// with omega a generator of the subgroup of that size:
///
///     reduced[j] = sum over terms of coeff * (y - sum_i alpha^i * f_i(x_j)) / (z_point - x_j)
///
/// `alpha_pows` holds alpha^0 .. alpha^(w-1), w the widest matrix.
pub struct ReduceRequest<'a> {
    pub ext_degree: usize,
    pub height: usize,
    pub g: u32,
    pub omega: u32,
    pub points: &'a [Vec<u32>],
    pub alpha_pows: &'a [u32],
    pub terms: Vec<ReduceTerm<'a>>,
}

/// For the first `rows` rows j of a matrix (row j at x_j = g * omega^bitrev(j), omega of order `rows`), every
/// column's sum_j f(x_j) * x_j / (z - x_j), `width` extension values.
pub struct BaryRequest<'a> {
    pub ext_degree: usize,
    pub handle: u64,
    pub mat: usize,
    pub rows: usize,
    pub width: usize,
    pub g: u32,
    pub omega: u32,
    pub z: &'a [u32],
}

pub struct OpenHooks {
    /// The `(height, width)` of each matrix of a handle.
    pub dims: fn(u64) -> Option<Vec<(usize, usize)>>,
    pub bary: fn(&BaryRequest<'_>) -> Option<Vec<u32>>,
    pub reduce: fn(&ReduceRequest<'_>) -> Option<Vec<u32>>,
}

/// Hooks that take a share of the opening's sums over matrices left in host memory, while the CPU does the rest:
/// the device takes the last `split(height, width)` rows of a matrix (0: none).
pub struct HostOpenHooks {
    pub split: fn(usize, usize) -> usize,
    /// For each point p: `out[p][i] = sum_j weights[p][j] * m[j][i]` over the rows given (row-major, `width` words a
    /// row; `weights[p]` one extension value a row). `weights.len() * width` extension values.
    pub dot: fn(&[u32], usize, &[&[u32]]) -> Option<Vec<u32>>,
    /// `out[j] = sum_i alpha[i] * m[j][i]` for every row given; `alpha`: `width` extension values. One extension value
    /// a row.
    pub compress: fn(&[u32], usize, &[u32]) -> Option<Vec<u32>>,
}

static HOST_HOOKS: AtomicUsize = AtomicUsize::new(0);

pub fn set_host_open_hooks(hooks: Option<&'static HostOpenHooks>) {
    HOST_HOOKS.store(hooks.map_or(0, |h| h as *const HostOpenHooks as usize), Ordering::SeqCst);
}

pub(crate) fn host_hooks() -> Option<&'static HostOpenHooks> {
    match HOST_HOOKS.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a &'static HostOpenHooks.
        p => Some(unsafe { &*(p as *const HostOpenHooks) }),
    }
}

static HOOKS: AtomicUsize = AtomicUsize::new(0);

pub fn set_open_hooks(hooks: Option<&'static OpenHooks>) {
    HOOKS.store(hooks.map_or(0, |h| h as *const OpenHooks as usize), Ordering::SeqCst);
}

pub(crate) fn hooks() -> Option<&'static OpenHooks> {
    match HOOKS.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a &'static OpenHooks.
        p => Some(unsafe { &*(p as *const OpenHooks) }),
    }
}

/// Frees what a device commit no longer needs, such as the traces whose LDEs now live on the device; freeing
/// gigabytes takes the operating system a noticeable time (about 0.5 s for 8 GB), which a hook can move off the
/// prover's path, onto another thread. Without one the PCS drops them as usual.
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
