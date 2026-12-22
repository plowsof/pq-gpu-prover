//! Added to this copy of p3-merkle-tree (pq-zk/vendor): Merkle trees whose leaf matrices stay on a device,
//! such as a GPU, computed there as coset LDEs (`Mmcs::commit_ldes_on_device`). The digests come back to the
//! host; rows are read from the device when opened. Anything that asks for the matrices themselves gets a
//! copy downloaded once, or the device side's own if it is in host memory. With no hooks set nothing changes.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::mem::ManuallyDrop;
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
    /// A matrix of a handle that is in host memory already, lent instead of downloaded; None: download it.
    pub lend: fn(u64, usize) -> Option<Arc<Vec<u32>>>,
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

/// A matrix in host memory: its own copy, or the device side's, lent and kept alive here.
struct HostMat<F> {
    mat: ManuallyDrop<RowMajorMatrix<F>>,
    lent: Option<Arc<Vec<u32>>>,
}

impl<F> Drop for HostMat<F> {
    fn drop(&mut self) {
        if self.lent.is_none() {
            // Its own memory, dropped once, here; lent memory is the Arc's.
            unsafe { ManuallyDrop::drop(&mut self.mat) };
        }
    }
}

/// Leaf matrices on the device: their handle and shapes, and a host copy made on first request.
pub struct DeviceLeaves<F> {
    pub(crate) handle: u64,
    pub(crate) dims: Vec<Dimensions>,
    /// Matrices copied back or lent, each the first time it is asked for.
    host: Vec<AtomicPtr<HostMat<F>>>,
}

impl<F> fmt::Debug for DeviceLeaves<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceLeaves").field("handle", &self.handle).field("dims", &self.dims).finish()
    }
}

impl<F> DeviceLeaves<F> {
    pub(crate) fn new(handle: u64, dims: Vec<Dimensions>) -> Self {
        let host = dims.iter().map(|_| AtomicPtr::new(core::ptr::null_mut())).collect();
        Self { handle, dims, host }
    }
}

impl<F: Clone + Send + Sync> DeviceLeaves<F> {
    /// Matrix i, lent or downloaded the first time.
    pub(crate) fn host_mat(&self, i: usize) -> &RowMajorMatrix<F> {
        let p = self.host[i].load(Ordering::Acquire);
        if !p.is_null() {
            // Set once below and freed only on drop.
            return unsafe { &(*p).mat };
        }
        assert_eq!(core::mem::size_of::<F>(), 4, "device leaves hold 32-bit field elements");
        let hooks = hooks().expect("device leaves without device hooks");
        let d = &self.dims[i];
        let lent = (hooks.lend)(self.handle, i).filter(|w| w.len() == d.height * d.width);
        // Same size and alignment; the words are field elements the device computed.
        let v = if let Some(w) = &lent {
            // Only read, through shared references, and never freed or grown: HostMat keeps the Arc and leaves this
            // Vec undropped.
            unsafe { Vec::from_raw_parts(w.as_ptr().cast_mut().cast::<F>(), w.len(), w.len()) }
        } else {
            let mut w = alloc::vec![0u32; d.height * d.width];
            assert!((hooks.download)(self.handle, i, &mut w), "device download failed");
            let mut w = ManuallyDrop::new(w);
            unsafe { Vec::from_raw_parts(w.as_mut_ptr().cast::<F>(), w.len(), w.capacity()) }
        };
        let mat = ManuallyDrop::new(RowMajorMatrix::new(v, d.width));
        let b = Box::into_raw(Box::new(HostMat { mat, lent }));
        match self.host[i].compare_exchange(core::ptr::null_mut(), b, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => unsafe { &(*b).mat },
            Err(other) => {
                drop(unsafe { Box::from_raw(b) });
                unsafe { &(*other).mat }
            }
        }
    }

    /// The matrices, each downloaded the first time.
    pub(crate) fn host(&self) -> Vec<&RowMajorMatrix<F>> {
        (0..self.dims.len()).map(|i| self.host_mat(i)).collect()
    }

    /// Rows `(matrix, row)`, each as field elements, read from the device.
    pub(crate) fn rows(&self, req: &[(usize, usize)]) -> Vec<Vec<F>> {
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
        for p in &mut self.host {
            let p = *p.get_mut();
            if !p.is_null() {
                drop(unsafe { Box::from_raw(p) });
            }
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
