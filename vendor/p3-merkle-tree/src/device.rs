//! Added to this copy of p3-merkle-tree (pq-zk/vendor): Merkle trees whose leaf matrices stay on a device,
//! such as a GPU, computed there as coset LDEs (`Mmcs::commit_ldes_on_device`). The digests come back to the
//! host; rows are read from the device when opened. Anything that asks for the matrices themselves gets a
//! copy downloaded once. With no hooks set nothing changes.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use p3_commit::DeviceLde;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::{Dimensions, Matrix};

use crate::gpu_hook::HookTypes;

/// One layer of the tree, as planned by the CPU code: matrices are indices into the request's jobs.
pub struct DeviceLayer {
    /// Children folded into each node: 0 at the leaves.
    pub arity: usize,
    pub computed: usize,
    pub padded: usize,
    pub matrices: Vec<usize>,
}

pub struct DeviceCommitRequest<'a> {
    pub types: &'a HookTypes,
    pub jobs: &'a [DeviceLde<'a>],
    pub layers: Vec<DeviceLayer>,
}

/// Digest layers (`padded` digests of `gpu_hook::digest_words` words each, or empty for a layer left on the device), and the handle
/// of the LDEs and layers left on the device.
pub struct DeviceCommitted {
    pub handle: u64,
    pub layers: Vec<Vec<u32>>,
}

pub struct DeviceHooks {
    pub commit: fn(&DeviceCommitRequest<'_>) -> Option<DeviceCommitted>,
    /// Rows `(matrix, row)` of a handle's matrices, each its matrix's width in words, one after another.
    pub rows: fn(u64, &[(usize, usize)], &mut [u32]) -> bool,
    /// Digests `(layer, index)` of a handle's tree, each `gpu_hook::digest_words` words, one after another.
    pub siblings: fn(u64, &[(usize, usize)], &mut [u32]) -> bool,
    /// A whole matrix of a handle, row-major.
    pub download: fn(u64, usize, &mut [u32]) -> bool,
    pub free: fn(u64),
}

static HOOKS: AtomicUsize = AtomicUsize::new(0);

pub fn set_device_hooks(hooks: Option<&'static DeviceHooks>) {
    HOOKS.store(hooks.map_or(0, |h| h as *const DeviceHooks as usize), Ordering::SeqCst);
}

pub(crate) fn hooks() -> Option<&'static DeviceHooks> {
    match HOOKS.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a &'static DeviceHooks.
        p => Some(unsafe { &*(p as *const DeviceHooks) }),
    }
}

/// Leaf matrices on the device: their handle and shapes, and a host copy made on first request.
pub struct DeviceLeaves<F> {
    pub(crate) handle: u64,
    pub(crate) dims: Vec<Dimensions>,
    host: AtomicPtr<Vec<RowMajorMatrix<F>>>,
}

impl<F> fmt::Debug for DeviceLeaves<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceLeaves").field("handle", &self.handle).field("dims", &self.dims).finish()
    }
}

impl<F> DeviceLeaves<F> {
    pub(crate) fn new(handle: u64, dims: Vec<Dimensions>) -> Self {
        Self { handle, dims, host: AtomicPtr::new(core::ptr::null_mut()) }
    }
}

impl<F: Clone + Send + Sync> DeviceLeaves<F> {
    /// The matrices, downloaded the first time.
    pub(crate) fn host(&self) -> &Vec<RowMajorMatrix<F>> {
        let p = self.host.load(Ordering::Acquire);
        if !p.is_null() {
            // Set once below and freed only on drop.
            return unsafe { &*p };
        }
        assert_eq!(core::mem::size_of::<F>(), 4, "device leaves hold 32-bit field elements");
        let hooks = hooks().expect("device leaves without device hooks");
        let mats: Vec<RowMajorMatrix<F>> = self
            .dims
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let mut w = alloc::vec![0u32; d.height * d.width];
                assert!((hooks.download)(self.handle, i, &mut w), "device download failed");
                let mut w = core::mem::ManuallyDrop::new(w);
                // Same size and alignment; the words are field elements the device computed.
                let v = unsafe { Vec::from_raw_parts(w.as_mut_ptr().cast::<F>(), w.len(), w.capacity()) };
                RowMajorMatrix::new(v, d.width)
            })
            .collect();
        let b = Box::into_raw(Box::new(mats));
        match self.host.compare_exchange(core::ptr::null_mut(), b, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => unsafe { &*b },
            Err(other) => {
                drop(unsafe { Box::from_raw(b) });
                unsafe { &*other }
            }
        }
    }

    /// Rows `(matrix, row)`, each as field elements.
    pub(crate) fn rows(&self, req: &[(usize, usize)]) -> Vec<Vec<F>> {
        let p = self.host.load(Ordering::Acquire);
        if !p.is_null() {
            let mats = unsafe { &*p };
            return req.iter().map(|&(m, r)| mats[m].row_slice(r).unwrap().to_vec()).collect();
        }
        let hooks = hooks().expect("device leaves without device hooks");
        let total: usize = req.iter().map(|&(m, _)| self.dims[m].width).sum();
        let mut w = alloc::vec![0u32; total];
        assert!((hooks.rows)(self.handle, req, &mut w), "device row read failed");
        let mut off = 0;
        req.iter()
            .map(|&(m, _)| {
                let n = self.dims[m].width;
                let row = w[off..off + n]
                    .iter()
                    // F is one u32 (checked when the tree was made).
                    .map(|x| unsafe { core::mem::transmute_copy::<u32, F>(x) })
                    .collect();
                off += n;
                row
            })
            .collect()
    }
}

impl<F> Drop for DeviceLeaves<F> {
    fn drop(&mut self) {
        let p = *self.host.get_mut();
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) });
        }
        if let Some(h) = hooks() {
            (h.free)(self.handle);
        }
    }
}

/// A matrix that is only a shape: to plan a tree with the CPU code's planner without any data.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShapeOnly(pub Dimensions);

impl<T: Send + Sync + Clone> Matrix<T> for ShapeOnly {
    fn width(&self) -> usize {
        self.0.width
    }
    fn height(&self) -> usize {
        self.0.height
    }
}
