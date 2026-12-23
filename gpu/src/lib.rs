//! KoalaBear coset LDEs, BLAKE2s Merkle trees, the quotient and the openings on a GPU, for Plonky3 provers.
//!
//! [`enable`] sets the hooks in this repository's copies of Plonky3's crates (vendor/), so
//! `Radix2DitParallel::coset_lde_batch`, Merkle commits with BLAKE2s and the rest run in csrc/p3gpu.cu. Every
//! result must equal the CPU code's, word for word: the proofs do not change. Other fields, hashes and
//! small inputs stay on the CPU. Without the `cuda` feature the same kernels run on the CPU, slowly,
//! which is how the tests check them on a machine without a GPU.

use std::any::type_name;
use std::mem::transmute_copy;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, Once};

use p3_batch_stark::gpu_hook::{set_quotient_hook, QuotientRequest};
use p3_dft::gpu_hook::{set_lde_hook, LdeRequest};
use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::KoalaBear;
use p3_merkle_tree::gpu_hook::{set_tree_hook, HookLayer, HookTypes};
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use pq_blake2s_hash::Blake2sHash;
use rayon::prelude::*;

type F = KoalaBear;
/// The hasher and compressor the tree hooks accept: BLAKE2s-256 over the rows' bytes and over two digests.
pub type TreeHash = SerializingHasher<Blake2sHash>;
pub type TreeCompress = CompressionFunctionFromHasher<Blake2sHash, 2, 32>;
/// Words in a digest as the kernels hold it: 32 bytes.
const TD: usize = 8;

/// A piece of a layer's matrices on the device: `width` words a row (csrc/p3gpu.cu, PartRef).
#[repr(C)]
#[derive(Clone, Copy)]
struct PartRef {
    ptr: *const u32,
    width: u64,
}

extern "C" {
    fn p3g_init() -> i32;
    fn p3g_is_gpu() -> i32;
    fn p3g_times(out: *mut f64);
    fn p3g_max_slots() -> u32;
    fn p3g_upload(slot: u32, host: *const u32, words: u64) -> *mut u32;
    fn p3g_free(slot: u32, dev: *mut u32);
    fn p3g_alloc(slot: u32, words: u64) -> *mut u32;
    fn p3g_lde_cols(
        slot: u32, input: *const u32, h: u64, in_pitch: u64, c0: u64, w: u64, added_bits: u32, shift: u32,
        g_small: u32, g_big: u32, one: u32, out: *mut u32, out_pitch: u64, keep: i32, dev_out: *mut *mut u32,
    ) -> i32;
    fn p3g_mem_free() -> u64;
    fn p3g_qpin(slot: u32, words: u64) -> *mut u32;
    fn p3g_host_dot(slot: u32, m: *const u32, rows: u64, width: u64, weights: *const *const u32, np: u32, out: *mut u32) -> i32;
    fn p3g_host_compress(slot: u32, m: *const u32, rows: u64, width: u64, alpha: *const u32, out: *mut u32) -> i32;
    fn p3g_give_leaves(slot: u32, leaves: *mut u32);
    fn p3g_absorb(slot: u32, m: *const u32, rows: u64, cw: u64, c0: u64, w: u64, st: *mut u32) -> i32;
    fn p3g_lde(
        slot: u32,
        input: *const u32, h: u64, w: u64, added_bits: u32, shift: u32, g_small: u32, g_big: u32, one: u32,
        out: *mut *const u32, keep: i32, dev_out: *mut *mut u32,
    ) -> i32;
    fn p3g_quotient_limits(base_regs: *mut u32, ext_regs: *mut u32) -> u32;
    fn p3g_quotient(
        slot: u32, code: *const u32, n_ins: u64, bconst: *const u32, n_bconst: u64, econst: *const u32,
        n_econst: u64, rows: u64, next: u64, data_rows: u64, main: *const u32, mw: u64, prep: *const u32,
        pw: u64, perm: *const u32, permw: u64, permh: u64, sel: *const *const u32, w: u32, out: *mut u32,
    ) -> i32;
    fn p3g_tree(
        slot: u32,
        parts: *const PartRef, first: *const u32, count: *const u32, computed: *const u64, padded: *const u64,
        inj_height: *const u64, n_layers: u32, out: *mut *const u32, keep: i32, top: u64,
        dev_layers: *mut *mut u32,
    ) -> i32;
    fn p3g_quotient_dev(
        slot: u32, code: *const u32, n_ins: u64, bconst: *const u32, n_bconst: u64, econst: *const u32,
        n_econst: u64, rows: u64, next: u64, main: *const u32, mw: u64, prep: *const u32, pw: u64,
        perm: *const u32, permw: u64, sel: *const *const u32, w: u32, out: *mut u32,
    ) -> i32;
    fn p3g_gather(slot: u32, addrs: *const u64, lens: *const u64, n: u64, out: *mut *const u32) -> i32;
    fn p3g_download(slot: u32, dev: *const u32, words: u64, out: *mut *const u32) -> i32;
    fn p3g_bary(
        slot: u32, m: *const u32, width: u64, n: u64, g: u32, omega: u32, z: *const u32, frob: *const u32, w: u32,
        one: u32, out: *mut u32,
    ) -> i32;
    fn p3g_blake2s_table(
        slot: u32, inputs: *const u32, n_ops: u64, height: u64, added_bits: u32, one: u32, r2: u32, out: *mut u32,
    ) -> i32;
    fn p3g_blake2s_lde(
        slot: u32, inputs: *const u32, n_ops: u64, h: u64, added_bits: u32, shift: u32, g_small: u32, g_big: u32,
        one: u32, r2: u32, slice_cols: u32, dev_out: *mut *mut u32,
    ) -> i32;
    fn p3g_b2_table_rows(inputs: *const u32, n_ops: u64, rows: *const u64, n: u64, one: u32, r2: u32, out: *mut u32);
    fn p3g_b2_leaves(slot: u32, s: *const B2Src, slice_cols: u32) -> i32;
    fn p3g_b2_rows(slot: u32, s: *const B2Src, slice_cols: u32, rows: *const u64, n: u64, out: *mut u32) -> i32;
    fn p3g_b2_bary(
        slot: u32, s: *const B2Src, slice_cols: u32, g: u32, omega: u32, zs: *const u32, n_z: u64, frob: *const u32,
        w: u32, out: *mut u32, raw: u32,
    ) -> i32;
    fn p3g_b2_acc(
        slot: u32, s: *const B2Src, slice_cols: u32, alpha_pows: *const u32, acc: *mut *mut u32, raw: u32,
    ) -> i32;
    fn p3g_b2_download(slot: u32, s: *const B2Src, slice_cols: u32, out: *mut u32) -> i32;
    fn p3g_b2_stats(seconds: *mut f64, passes: *mut u64);
    fn p3g_reduce(
        slot: u32, h: u64, g: u32, omega: u32, points: *const u32, n_points: u64, alpha_pows: *const u32,
        n_alpha: u64, terms: *const Term, n_terms: u64, frob: *const u32, w: u32, one: u32, out: *mut *const u32,
    ) -> i32;
    fn p3g_b2_quotient(
        slot: u32, s: *const B2Src, n_groups: u32, gcols: *const u32, gcol_off: *const u64, code: *const u32,
        code_off: *const u64, bconst: *const u32, n_bconst: u64, econst: *const u32, n_econst: u64, rows: u64,
        next: u64, prep: *const u32, pw: u64, perm: *const u32, permw: u64, sel: *const *const u32, w: u32,
        out: *mut u32, jit: *const *mut core::ffi::c_void,
    ) -> i32;
    fn p3g_jit_build(
        src: *const core::ffi::c_char, n: u32, cache: *const core::ffi::c_char, fns: *mut *mut core::ffi::c_void,
        compile_seconds: *mut f64,
    ) -> i32;
    fn p3g_bary_weights(
        slot: u32, n: u64, g: u32, omega: u32, zs: *const u32, n_z: u64, frob: *const u32, w: u32, one: u32,
        out: *mut u32,
    ) -> i32;
}

/// A tree part whose "matrix" is the digests of its rows, made already (csrc/p3gpu.cu, PART_GIVEN).
const PART_GIVEN: u64 = !0;

/// A BLAKE2s table rebuilt from its compression inputs whenever it is read (csrc/p3gpu.cu, B2Src): din holds the
/// inputs on the device, 28 words a compression.
#[repr(C)]
#[derive(Clone, Copy)]
struct B2Src {
    din: *const u32,
    n_ops: u64,
    h: u64,
    added_bits: u32,
    shift: u32,
    g_small: u32,
    g_big: u32,
    one: u32,
    r2: u32,
}
// din is a device address, used only through the C code, from any thread.
unsafe impl Send for B2Src {}
unsafe impl Sync for B2Src {}

/// One term of a reduced opening (csrc/p3gpu.cu, Term).
#[repr(C)]
struct Term {
    m: *const u32,
    width: u64,
    point: u64,
    coeff: [u32; 8],
    y: [u32; 8],
}

/// LDE outputs left on the device for the Merkle tree that commits them next. A host buffer is recognised by
/// its address, its length and eight of its words, so a reused address with other contents is not mistaken
/// for it. A tree frees what it uses; the oldest go first past the budget.
struct Cached {
    host: usize,
    words: usize,
    sample: [u32; 8],
    dev: usize,
}

fn sample(words: &[u32]) -> [u32; 8] {
    core::array::from_fn(|i| words[i * (words.len() - 1) / 7])
}

static CACHE: Mutex<Vec<Cached>> = Mutex::new(Vec::new());
/// Device memory the cache may hold, in words (default 3 GiB of 32-bit words: 12 GiB).
static CACHE_WORDS: AtomicUsize = AtomicUsize::new(3 << 30);
static CACHE_HITS: AtomicUsize = AtomicUsize::new(0);

fn cache_put(slot: u32, host: &[u32], dev: *mut u32) {
    let mut c = CACHE.lock().unwrap();
    c.push(Cached { host: host.as_ptr() as usize, words: host.len(), sample: sample(host), dev: dev as usize });
    let budget = CACHE_WORDS.load(Ordering::Relaxed);
    while c.iter().map(|e| e.words).sum::<usize>() > budget {
        let old = c.remove(0);
        unsafe { p3g_free(slot, old.dev as *mut u32) };
    }
}

/// Take the device copy of `host` out of the cache, if it is there and unchanged.
fn cache_take(slot: u32, host: &[u32]) -> Option<*mut u32> {
    let mut c = CACHE.lock().unwrap();
    let i = c.iter().position(|e| e.host == host.as_ptr() as usize && e.words == host.len())?;
    let e = c.remove(i);
    if e.sample != sample(host) {
        unsafe { p3g_free(slot, e.dev as *mut u32) };
        return None;
    }
    Some(e.dev as *mut u32)
}

/// How many matrices a Merkle tree found already on the device.
pub fn cache_hits() -> usize {
    CACHE_HITS.load(Ordering::Relaxed)
}

/// Calls into the C code each hold a slot: its own CUDA stream and page-locked buffer, so calls in different
/// slots run on the card at once. The number of slots bounds how many LDEs and trees are on the card together
/// (device memory); P3GPU_SLOTS sets it (default 4).
struct Slots {
    free: Mutex<Vec<u32>>,
    ready: Condvar,
    total: AtomicUsize,
}
static SLOTS: Slots = Slots { free: Mutex::new(Vec::new()), ready: Condvar::new(), total: AtomicUsize::new(0) };

struct SlotGuard(u32);

impl SlotGuard {
    fn take() -> Self {
        let mut f = SLOTS.free.lock().unwrap();
        loop {
            if let Some(i) = f.pop() {
                return SlotGuard(i);
            }
            f = SLOTS.ready.wait(f).unwrap();
        }
    }
}

impl SlotGuard {
    /// Two slots at once (one when there is only one), taken together so that two callers never hold one each and
    /// wait for the other's.
    fn take_two() -> Vec<Self> {
        let want = SLOTS.total.load(Ordering::Relaxed).clamp(1, 2);
        let mut f = SLOTS.free.lock().unwrap();
        loop {
            if f.len() >= want {
                return (0..want).map(|_| SlotGuard(f.pop().unwrap())).collect();
            }
            f = SLOTS.ready.wait(f).unwrap();
        }
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        SLOTS.free.lock().unwrap().push(self.0);
        SLOTS.ready.notify_all();
    }
}

static INIT: Once = Once::new();
static FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// How many calls the card could not do (out of device memory, say) and the CPU did instead.
pub fn fallbacks() -> usize {
    FALLBACKS.load(Ordering::Relaxed)
}
/// Inputs smaller than this many field elements stay on the CPU.
static MIN_WORDS: AtomicUsize = AtomicUsize::new(1 << 16);
static LDE_CALLS: AtomicUsize = AtomicUsize::new(0);
static Q_CALLS: AtomicUsize = AtomicUsize::new(0);
static T_Q: AtomicUsize = AtomicUsize::new(0);
static TREE_CALLS: AtomicUsize = AtomicUsize::new(0);
// Microseconds spent: LDE in total, tree rows gathered on the CPU, tree in the C code.
static T_LDE: AtomicUsize = AtomicUsize::new(0);
static T_STAGE: AtomicUsize = AtomicUsize::new(0);
static T_TREE: AtomicUsize = AtomicUsize::new(0);
static T_WAIT: AtomicUsize = AtomicUsize::new(0);

fn add(t: &AtomicUsize, since: std::time::Instant) {
    t.fetch_add(since.elapsed().as_micros() as usize, Ordering::Relaxed);
}

/// Seconds spent in the LDE hook, gathering tree rows, building trees in the C code, and waiting for a slot
/// (summed over threads).
pub fn times() -> [f64; 4] {
    [&T_LDE, &T_STAGE, &T_TREE, &T_WAIT].map(|t| t.load(Ordering::Relaxed) as f64 / 1e6)
}

fn word(x: F) -> u32 {
    // KoalaBear is one u32 in Montgomery form.
    unsafe { transmute_copy::<F, u32>(&x) }
}

fn init() {
    INIT.call_once(|| {
        assert_eq!(unsafe { p3g_init() }, 0, "pq-gpu-prover: could not set up the GPU");
        p3_batch_stark::gpu_hook::set_clock(Some(clock_us));
        clock_us();
        let n = std::env::var("P3GPU_SLOTS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(4);
        let n = n.clamp(1, unsafe { p3g_max_slots() });
        *SLOTS.free.lock().unwrap() = (0..n).rev().collect();
        SLOTS.total.store(n as usize, Ordering::Relaxed);
    });
}

/// Run LDEs and Merkle trees through the kernels from now on.
fn clock_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// Seconds since the hooks were first enabled: the clock of the P3GPU_STATS lines' "ended at".
pub fn clock_seconds() -> f64 {
    clock_us() as f64 / 1e6
}

/// Seconds p3-batch-stark spent gathering the traces for the quotient hook (summed over threads).
pub fn quotient_gather_seconds() -> f64 {
    p3_batch_stark::gpu_hook::gather_seconds()
}

/// Quotients whose traces take more than a third of the card's free memory (P3GPU_QUOTIENT_MAX_WORDS: the limit in
/// words) stay on the CPU, or with P3GPU_QUOTIENT_ROWS=1 go through the card in pieces of rows. For the 42-transfer
/// block on an RTX 5080 with an EPYC 7443 the pieces were slower: proved in 104 s with them, 80.5 s without (the
/// BLAKE2s table's 132 GB on the quotient domain gathered and sent over PCIe).
/// The rows of a streamed quotient the card takes, the CPU computing the others at the same time
/// (P3GPU_QUOTIENT_SHARE, in percent, default 65), in multiples of 2^16 rows.
fn quotient_split(rows: usize) -> usize {
    let pct = std::env::var("P3GPU_QUOTIENT_SHARE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65).min(100);
    let k = rows * pct / 100;
    if k >= rows { rows } else { k / 65536 * 65536 }
}

/// Quotient programs with more registers than the kernels' interpreter has stay on the CPU (quotient_hook refuses
/// them), and the prover then does not copy their traces out first.
fn limit_registers() {
    let (mut nb, mut ne) = (0u32, 0u32);
    unsafe { p3g_quotient_limits(&mut nb, &mut ne) };
    p3_batch_stark::gpu_hook::set_max_registers(nb as usize, ne as usize);
}

fn limit_quotients() {
    limit_registers();
    p3_batch_stark::gpu_hook::set_quotient_split(Some(quotient_split));
    p3_batch_stark::gpu_hook::set_quotient_rows(std::env::var_os("P3GPU_QUOTIENT_ROWS").is_some());
    if let Some(v) = std::env::var("P3GPU_QUOTIENT_MAX_WORDS").ok().and_then(|v| v.parse::<usize>().ok()) {
        p3_batch_stark::gpu_hook::set_max_words(v);
        return;
    }
    let free = unsafe { p3g_mem_free() };
    if free != u64::MAX {
        p3_batch_stark::gpu_hook::set_max_words((free / 4 / 3) as usize);
    }
}

pub fn enable() {
    init();
    limit_quotients();
    set_lde_hook(Some(lde_hook));
    p3_dft::gpu_hook::set_release_hook(Some(release_later));
    set_tree_hook(Some(tree_hook));
    set_quotient_hook(Some(quotient_hook));
    if std::env::var("P3GPU_OPEN_SHARE").map_or(true, |v| v != "0") {
        p3_fri::gpu_hook::set_host_open_hooks(Some(&HOST_OPEN_HOOKS));
    }
}

/// Back to Plonky3's CPU code.
pub fn disable() {
    RESIDENT_ON.store(false, Ordering::SeqCst);
    p3_merkle_tree::device::set_device_hooks(None);
    p3_fri::gpu_hook::set_open_hooks(None);
    p3_fri::gpu_hook::set_host_open_hooks(None);
    p3_fri::gpu_hook::set_release_hook(None);
    p3_batch_stark::gpu_hook::set_commit_quotient_evals(false);
    set_lde_hook(None);
    p3_dft::gpu_hook::set_release_hook(None);
    set_tree_hook(None);
    set_quotient_hook(None);
}

/// Only the quotient through the kernels, LDEs and trees on the CPU: for tests.
pub fn enable_quotient_only() {
    init();
    limit_registers();
    set_lde_hook(None);
    set_tree_hook(None);
    set_quotient_hook(Some(quotient_hook));
}

/// With `on`, the CPU computes every quotient as well and a difference panics (p3-batch-stark's check).
pub fn check_quotients(on: bool) {
    p3_batch_stark::gpu_hook::set_check(on);
}

/// How many quotients were checked against the CPU's and found equal.
pub fn quotients_checked() -> usize {
    p3_batch_stark::gpu_hook::checked()
}

/// Seconds in the C code, summed over slots: LDE copy in, kernels, copy out; tree the same; quotient the same; then
/// for column copies: gathering, waiting for a free stage buffer, scattering, waiting for a piece to come back, and
/// the LDE kernels as the device timed them.
pub fn c_times() -> [f64; 16] {
    let mut t = [0f64; 16];
    unsafe { p3g_times(t.as_mut_ptr()) };
    t
}

/// True when built for a GPU, false when the kernels run on the CPU.
pub fn is_gpu() -> bool {
    unsafe { p3g_is_gpu() != 0 }
}

/// Inputs smaller than `words` field elements stay on the CPU (default 2^16).
pub fn set_min_words(words: usize) {
    MIN_WORDS.store(words, Ordering::SeqCst);
}

/// How many quotients the kernels have done, and the seconds spent on them (summed over threads).
pub fn quotients() -> (usize, f64) {
    (Q_CALLS.load(Ordering::SeqCst), T_Q.load(Ordering::Relaxed) as f64 / 1e6)
}

/// How many LDEs and Merkle trees the kernels have done.
pub fn calls() -> (usize, usize) {
    (LDE_CALLS.load(Ordering::SeqCst), TREE_CALLS.load(Ordering::SeqCst))
}

/// Copy out of the slot's page-locked buffer on several threads (the destination's pages get touched in
/// parallel). Plain threads, not rayon: this runs holding a slot, and a rayon worker waiting here could pick up
/// another prover task that waits for a slot, and deadlock.
fn copy_out(src: *const u32, dst: &mut [u32]) {
    let src = unsafe { std::slice::from_raw_parts(src, dst.len()) };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let chunk = dst.len().div_ceil(threads).max(1 << 16);
    std::thread::scope(|sc| {
        for (d, s) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            sc.spawn(move || d.copy_from_slice(s));
        }
    });
}

fn lde_hook(req: &LdeRequest<'_>) -> Option<Vec<u32>> {
    if req.field != type_name::<F>() || req.values.len() < MIN_WORDS.load(Ordering::SeqCst) {
        return None;
    }
    let h = req.values.len() / req.width;
    let n = (h << req.added_bits) * req.width;
    // A matrix whose input and LDE do not both fit on the card goes through in column slices.
    let need = (h + (h << req.added_bits)) * req.width * 4;
    let forced = std::env::var("P3GPU_LDE_SLICE_COLS").ok().and_then(|v| v.parse::<usize>().ok());
    // (free memory is read only for big matrices: smaller ones go whole, and fall back to slices if that fails)
    if forced.is_some() || (need > 1 << 30 && need as u64 > unsafe { p3g_mem_free() } / 10 * 8) {
        return lde_sliced(req, h, forced);
    }
    let t0 = std::time::Instant::now();
    let g = SlotGuard::take();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let mut out = Vec::<u32>::with_capacity(n);
    // Every word is written by p3g_lde_cols (or the vector is dropped).
    unsafe { out.set_len(n) };
    huge_pages(&mut out);
    let mut dev: *mut u32 = std::ptr::null_mut();
    let w = req.width as u64;
    let rc = unsafe {
        p3g_lde_cols(
            g.0, req.values.as_ptr(), h as u64, w, 0, w, req.added_bits as u32, req.shift, req.g_small, req.g_big,
            word(F::ONE), out.as_mut_ptr(), w, 1, &mut dev,
        )
    };
    if rc != 0 || dev.is_null() {
        drop(g);
        return lde_sliced(req, h, None);
    }
    cache_put(g.0, &out, dev);
    if std::env::var_os("P3GPU_STATS").is_some() && t0.elapsed().as_secs_f64() > 0.2 {
        eprintln!("LDE 2^{} x {} on the card: {:.2} s (ended at {:.2})", h.trailing_zeros(), req.width, t0.elapsed().as_secs_f64(), clock_us() as f64 / 1e6);
    }
    add(&T_LDE, t0);
    LDE_CALLS.fetch_add(1, Ordering::SeqCst);
    Some(out)
}

/// Leaf digests made with a sliced LDE (lde_sliced), on the device, for the tree that commits that LDE next: the
/// host LDE is recognised as the LDE cache recognises its matrices.
struct Leaves {
    host: usize,
    words: usize,
    sample: [u32; 8],
    dev: usize,
    rows: usize,
}
static LEAVES: Mutex<Vec<Leaves>> = Mutex::new(Vec::new());
static SLICED: AtomicUsize = AtomicUsize::new(0);
static GIVEN: AtomicUsize = AtomicUsize::new(0);

/// How many trees took their leaves from a sliced LDE.
pub fn trees_with_given_leaves() -> usize {
    GIVEN.load(Ordering::Relaxed)
}

/// How many LDEs went through the card in column slices.
pub fn sliced_ldes() -> usize {
    SLICED.load(Ordering::Relaxed)
}

fn leaves_drop(host: usize) {
    let mut l = LEAVES.lock().unwrap();
    while let Some(i) = l.iter().position(|e| e.host == host) {
        let e = l.remove(i);
        unsafe { p3g_free(0, e.dev as *mut u32) };
    }
}

fn leaves_take(host: &[u32], rows: usize) -> Option<*mut u32> {
    let mut l = LEAVES.lock().unwrap();
    let i = l.iter().position(|e| e.host == host.as_ptr() as usize && e.words == host.len() && e.rows == rows)?;
    let e = l.remove(i);
    if e.sample != sample(host) {
        unsafe { p3g_free(0, e.dev as *mut u32) };
        return None;
    }
    Some(e.dev as *mut u32)
}

/// The LDE of a matrix too big for the card, a column slice at a time: each slice is gathered from the host matrix,
/// extended on the card, absorbed into per-row BLAKE2s states there (the leaves of the tree that commits it), and
/// written back into its columns; the copies both ways go through stage buffers, host threads gathering or
/// scattering one while the other crosses PCIe. Two slots take alternate slices, so one slice's output comes back
/// while the next one's input goes in; the slices are absorbed in column order. Slices are as wide as a quarter of
/// the free device memory allows (P3GPU_LDE_SLICE_COLS forces a width), a multiple of 16 columns so that every
/// slice but the last is whole BLAKE2s blocks.
fn lde_sliced(req: &LdeRequest<'_>, h: usize, forced: Option<usize>) -> Option<Vec<u32>> {
    let w = req.width;
    let big = h << req.added_bits;
    let n = big * w;
    let t0 = std::time::Instant::now();
    let gs = SlotGuard::take_two();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let slots: Vec<u32> = gs.iter().map(|g| g.0).collect();
    let st = unsafe { p3g_alloc(slots[0], (big * TD) as u64) };
    if st.is_null() {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let mut out = Vec::<u32>::with_capacity(n);
    // Every word is written by the slices below (or the vector is dropped).
    unsafe { out.set_len(n) };
    huge_pages(&mut out);
    let mut cw = match forced {
        Some(c) => c.max(16) / 16 * 16,
        None => {
            let free = unsafe { p3g_mem_free() } as usize / 4;
            (free / ((h + big) * 4)).max(16) / 16 * 16
        }
    };
    loop {
        match slices(req, h, cw, &slots, st, &mut out) {
            Ok(()) => break,
            Err(()) if cw > 16 => cw = (cw / 2).max(16) / 16 * 16,
            Err(()) => {
                unsafe { p3g_free(slots[0], st) };
                FALLBACKS.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
    }
    {
        let mut l = LEAVES.lock().unwrap();
        while l.len() >= 4 {
            let old = l.remove(0);
            unsafe { p3g_free(slots[0], old.dev as *mut u32) };
        }
        l.push(Leaves { host: out.as_ptr() as usize, words: n, sample: sample(&out), dev: st as usize, rows: big });
    }
    drop(gs);
    if std::env::var_os("P3GPU_STATS").is_some() {
        eprintln!(
            "sliced LDE 2^{} x {w} -> 2^{} rows, slices of {cw} on {} slots: {:.2} s (ended at {:.2})",
            h.trailing_zeros(),
            big.trailing_zeros(),
            slots.len(),
            t0.elapsed().as_secs_f64(),
            clock_us() as f64 / 1e6
        );
    }
    add(&T_LDE, t0);
    LDE_CALLS.fetch_add(1, Ordering::SeqCst);
    SLICED.fetch_add(1, Ordering::SeqCst);
    Some(out)
}

/// One pass of lde_sliced at slice width cw, a thread for each slot. Err: the card failed (out of memory, say).
fn slices(req: &LdeRequest<'_>, h: usize, cw: usize, slots: &[u32], st: *mut u32, out: &mut [u32]) -> Result<(), ()> {
    let w = req.width;
    let big = h << req.added_bits;
    let ranges: Vec<(usize, usize)> = (0..w).step_by(cw).map(|c0| (c0, cw.min(w - c0))).collect();
    let next = AtomicUsize::new(0);
    // the slice whose turn it is to be absorbed; usize::MAX after a failure
    let turn = (Mutex::new(0usize), Condvar::new());
    let (st, dst) = (st as usize, out.as_mut_ptr() as usize);
    std::thread::scope(|sc| {
        for &slot in slots {
            let (ranges, next, turn) = (&ranges, &next, &turn);
            sc.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= ranges.len() {
                    return;
                }
                let (c0, c) = ranges[i];
                let mut dev: *mut u32 = std::ptr::null_mut();
                let rc = unsafe {
                    p3g_lde_cols(
                        slot, req.values.as_ptr(), h as u64, w as u64, c0 as u64, c as u64, req.added_bits as u32,
                        req.shift, req.g_small, req.g_big, word(F::ONE), dst as *mut u32, w as u64, 1, &mut dev,
                    )
                };
                let mut t = turn.0.lock().unwrap();
                while *t != i && *t != usize::MAX {
                    t = turn.1.wait(t).unwrap();
                }
                let ok = rc == 0
                    && !dev.is_null()
                    && *t == i
                    && unsafe { p3g_absorb(slot, dev, big as u64, c as u64, c0 as u64, w as u64, st as *mut u32) } == 0;
                *t = if ok { i + 1 } else { usize::MAX };
                drop(t);
                turn.1.notify_all();
                if !dev.is_null() {
                    unsafe { p3g_free(slot, dev) };
                }
                if !ok {
                    return;
                }
            });
        }
    });
    let done = *turn.0.lock().unwrap();
    if done == ranges.len() { Ok(()) } else { Err(()) }
}

static T_FAULT: AtomicUsize = AtomicUsize::new(0);

/// Seconds spent touching fresh output buffers in advance (P3GPU_PREFAULT=1), summed.
pub fn prefault_seconds() -> f64 {
    T_FAULT.load(Ordering::Relaxed) as f64 / 1e6
}

/// Ask for transparent huge pages on a big fresh buffer: 512 times fewer first-touch faults as it is filled. With
/// P3GPU_PREFAULT=1 its pages are also touched now, on many threads, to time that apart from the copies.
fn huge_pages(v: &mut [u32]) {
    huge_pages_only(v);
    if std::env::var_os("P3GPU_PREFAULT").is_some() && v.len() > 1 << 24 {
        let t = std::time::Instant::now();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(32);
        let per = v.len().div_ceil(threads).next_multiple_of(1024);
        std::thread::scope(|sc| {
            for c in v.chunks_mut(per) {
                sc.spawn(move || {
                    for i in (0..c.len()).step_by(1024) {
                        c[i] = 0;
                    }
                });
            }
        });
        add(&T_FAULT, t);
    }
}

fn huge_pages_only(v: &mut [u32]) {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        let a = v.as_mut_ptr() as usize;
        let start = a.next_multiple_of(4096);
        let end = (a + v.len() * 4) & !4095;
        if end > start {
            unsafe { madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE) };
        }
    }
}

fn tree_hook(t: &HookTypes, layers: &[HookLayer<'_>]) -> Option<Vec<Vec<u32>>> {
    if (RESIDENT_ON.load(Ordering::Relaxed) || CPU_ONLY.load(Ordering::Relaxed)) && !device_allowed() {
        return None;
    }
    if t.field != type_name::<F>()
        || t.digest_word != type_name::<u8>()
        || t.hasher != type_name::<TreeHash>()
        || t.compressor != type_name::<TreeCompress>()
        || t.arity != 2
        || t.digest_elems != 32
        || layers[1..].iter().any(|l| l.arity != 2)
    {
        return None;
    }
    let leaf_words: usize = layers[0].matrices.iter().map(|m| m.height * m.width).sum();
    if leaf_words < MIN_WORDS.load(Ordering::SeqCst) {
        return None;
    }

    // Matrices not stored as plain pieces are gathered row by row first, before taking a slot: rayon must not
    // run while a slot is held (a waiting worker could pick up another task that waits for one).
    enum Src<'b> {
        Raw(&'b [p3_matrix::RawPart]),
        Gathered(Vec<u32>, usize),
    }
    let t1 = std::time::Instant::now();
    let srcs: Vec<Vec<Src<'_>>> = layers
        .iter()
        .map(|l| {
            l.matrices
                .iter()
                .map(|m| {
                    let raw = m.parts.as_deref().filter(|ps| {
                        ps.iter().all(|p| p.row_bytes % 4 == 0 && p.height == m.height)
                            && ps.iter().map(|p| p.row_bytes / 4).sum::<usize>() == m.width
                    });
                    match raw {
                        Some(ps) => Src::Raw(ps),
                        None => {
                            let mut data = vec![0u32; m.height * m.width];
                            if m.width > 0 {
                                let band = (4096 / m.width).max(1) * m.width;
                                data.par_chunks_mut(band)
                                    .enumerate()
                                    .for_each(|(k, chunk)| (m.copy_rows)(k * (band / m.width), chunk));
                            }
                            Src::Gathered(data, m.width)
                        }
                    }
                })
                .collect()
        })
        .collect();
    add(&T_STAGE, t1);

    let t0 = std::time::Instant::now();
    let g = SlotGuard::take();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();

    // Every matrix as device parts, in layer order: from the cache, or uploaded as they lie.
    let mut parts = Vec::new();
    let mut to_free: Vec<*mut u32> = Vec::new();
    // Layer 0 made of one matrix whose leaves a sliced LDE already made: those leaves, and no upload.
    let mut given: Option<*mut u32> = None;
    if let [Src::Raw(ps)] = srcs[0].as_slice() {
        if let [p] = ps {
            let width = p.row_bytes / 4;
            if width > 0 && p.height == layers[0].computed {
                let host = unsafe { std::slice::from_raw_parts(p.ptr.cast::<u32>(), width * p.height) };
                given = leaves_take(host, p.height);
            }
        }
    }
    if given.is_none() {
        // leaves made for a matrix that shares its layer with others are no use: free them now
        for src in &srcs[0] {
            if let Src::Raw(ps) = src {
                for p in ps.iter() {
                    leaves_drop(p.ptr as usize);
                }
            }
        }
    }
    let (mut first, mut count, mut computed, mut padded, mut inj) = (vec![], vec![], vec![], vec![], vec![]);
    let mut failed = false;
    let mut put = |host: &[u32], width: usize, cached: bool, parts: &mut Vec<PartRef>| {
        let dev = match cached.then(|| cache_take(g.0, host)).flatten() {
            Some(d) => {
                CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                d
            }
            None => unsafe { p3g_upload(g.0, host.as_ptr(), host.len() as u64) },
        };
        if dev.is_null() {
            failed = true;
        } else {
            to_free.push(dev);
        }
        parts.push(PartRef { ptr: dev, width: width as u64 });
    };
    for (li, (l, ls)) in layers.iter().zip(&srcs).enumerate() {
        first.push(parts.len() as u32);
        computed.push(l.computed as u64);
        padded.push(l.padded as u64);
        inj.push(l.matrices.first().map_or(0, |m| m.height as u64));
        if li == 0 && given.is_some() {
            if let Src::Raw(ps) = &ls[0] {
                parts.push(PartRef { ptr: std::ptr::null(), width: (ps[0].row_bytes / 4) as u64 });
            }
            count.push(1);
            continue;
        }
        for src in ls {
            match src {
                Src::Raw(ps) => {
                    for p in ps.iter() {
                        let width = p.row_bytes / 4;
                        if width == 0 || p.height == 0 {
                            continue;
                        }
                        // The matrix is borrowed for this call, so its rows are valid to read.
                        let host = unsafe { std::slice::from_raw_parts(p.ptr.cast::<u32>(), width * p.height) };
                        put(host, width, true, &mut parts);
                    }
                }
                Src::Gathered(data, width) => {
                    if !data.is_empty() {
                        put(data, *width, false, &mut parts);
                    }
                }
            }
        }
        count.push(parts.len() as u32 - *first.last().unwrap());
    }
    let give_up = |to_free: &[*mut u32]| {
        for &d in to_free {
            unsafe { p3g_free(g.0, d) };
        }
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        None
    };
    if failed {
        if let Some(d) = given {
            unsafe { p3g_free(g.0, d) };
        }
        return give_up(&to_free);
    }
    if let Some(d) = given {
        unsafe { p3g_give_leaves(g.0, d) };
        GIVEN.fetch_add(1, Ordering::Relaxed);
    }

    let total: usize = padded.iter().sum::<u64>() as usize * TD;
    let mut buf: *const u32 = std::ptr::null();
    let rc = unsafe {
        p3g_tree(
            g.0,
            parts.as_ptr(), first.as_ptr(), count.as_ptr(), computed.as_ptr(), padded.as_ptr(), inj.as_ptr(),
            layers.len() as u32, &mut buf, 0, 0, std::ptr::null_mut(),
        )
    };
    if rc != 0 || buf.is_null() {
        return give_up(&to_free);
    }
    let mut out = Vec::<u32>::with_capacity(total);
    // Every word is written by copy_out below.
    unsafe { out.set_len(total) };
    copy_out(buf, &mut out);
    for d in to_free {
        unsafe { p3g_free(g.0, d) };
    }
    add(&T_TREE, t0);
    TREE_CALLS.fetch_add(1, Ordering::SeqCst);
    if std::env::var_os("P3GPU_STATS").is_some() && t1.elapsed().as_secs_f64() > 0.2 {
        eprintln!(
            "tree over {} layers, {leaf_words} leaf words: {:.2} s, rows gathered in {:.2} s (ended at {:.2})",
            layers.len(), t1.elapsed().as_secs_f64(), (t0 - t1).as_secs_f64(), clock_us() as f64 / 1e6
        );
    }
    let mut res = Vec::with_capacity(layers.len());
    let mut off = 0usize;
    for &p in &padded {
        let n = p as usize * TD;
        res.push(out[off..off + n].to_vec());
        off += n;
    }
    Some(res)
}

/// Quotients over fewer words stay on the CPU (P3GPU_QUOTIENT_MIN_WORDS, default 2^31).
fn quotient_min_words() -> usize {
    std::env::var("P3GPU_QUOTIENT_MIN_WORDS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 31)
}

/// Which main columns each constraint of a compiled quotient program reads, found by following the registers from
/// the column loads to the accumulator, and how the constraints group into sets of at most S columns: what a quotient
/// computed one column slice at a time would rebuild (docs/rebuild-on-card.md, step 1). P3GPU_GROUPS=1 prints it for
/// tables of at least P3GPU_GROUPS_MIN_WIDTH main columns (default 1000).
fn column_groups(req: &QuotientRequest<'_>) {
    use p3_batch_stark::gpu_hook::op;
    let mw = req.main_width;
    let words = mw.div_ceil(64).max(1);
    type Set = Vec<u64>;
    let new = || -> Set { vec![0u64; words] };
    let or = |a: &mut Set, b: &Set| a.iter_mut().zip(b).for_each(|(x, y)| *x |= *y);
    let count = |a: &Set| a.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let (mut bregs, mut eregs): (Vec<Set>, Vec<Set>) = (Vec::new(), Vec::new());
    let (mut bnext, mut enext): (Vec<bool>, Vec<bool>) = (Vec::new(), Vec::new());
    let mut perm_reads = 0usize;
    let mut cons: Vec<(Set, bool)> = Vec::new();
    let get = |v: &Vec<Set>, i: u32| v.get(i as usize).cloned().unwrap_or_else(new);
    let getn = |v: &Vec<bool>, i: u32| v.get(i as usize).copied().unwrap_or(false);
    let put = |v: &mut Vec<Set>, n: &mut Vec<bool>, i: u32, s: Set, nx: bool| {
        let i = i as usize;
        if v.len() <= i {
            v.resize(i + 1, vec![0u64; words]);
            n.resize(i + 1, false);
        }
        v[i] = s;
        n[i] = nx;
    };
    for ins in req.code.chunks_exact(4) {
        let (o, dst, a, b) = (ins[0], ins[1], ins[2], ins[3]);
        match o {
            op::B_MAIN => {
                let mut s = new();
                if (a as usize) < mw {
                    s[a as usize / 64] |= 1 << (a % 64);
                }
                put(&mut bregs, &mut bnext, dst, s, b != 0);
            }
            op::B_PREP | op::B_CONST | op::B_FIRST | op::B_LAST | op::B_TRANS => put(&mut bregs, &mut bnext, dst, new(), false),
            op::B_ADD | op::B_SUB | op::B_MUL => {
                let mut s = get(&bregs, a);
                or(&mut s, &get(&bregs, b));
                let nx = getn(&bnext, a) || getn(&bnext, b);
                put(&mut bregs, &mut bnext, dst, s, nx);
            }
            op::B_NEG => {
                let (s, nx) = (get(&bregs, a), getn(&bnext, a));
                put(&mut bregs, &mut bnext, dst, s, nx);
            }
            op::E_PERM => {
                perm_reads += 1;
                put(&mut eregs, &mut enext, dst, new(), b != 0);
            }
            op::E_CONST => put(&mut eregs, &mut enext, dst, new(), false),
            op::E_FROM_B => {
                let (s, nx) = (get(&bregs, a), getn(&bnext, a));
                put(&mut eregs, &mut enext, dst, s, nx);
            }
            op::E_ADD | op::E_SUB | op::E_MUL => {
                let mut s = get(&eregs, a);
                or(&mut s, &get(&eregs, b));
                let nx = getn(&enext, a) || getn(&enext, b);
                put(&mut eregs, &mut enext, dst, s, nx);
            }
            op::E_NEG => {
                let (s, nx) = (get(&eregs, a), getn(&enext, a));
                put(&mut eregs, &mut enext, dst, s, nx);
            }
            op::B_ACC => cons.push((get(&bregs, a), getn(&bnext, a))),
            op::E_ACC => cons.push((get(&eregs, a), getn(&enext, a))),
            _ => {}
        }
    }
    let mut all = new();
    cons.iter().for_each(|(s, _)| or(&mut all, s));
    let used = count(&all);
    let sizes: Vec<usize> = cons.iter().map(|(s, _)| count(s)).collect();
    let max = sizes.iter().copied().max().unwrap_or(0);
    let mean = sizes.iter().sum::<usize>() as f64 / sizes.len().max(1) as f64;
    let next = cons.iter().filter(|(_, n)| *n).count();
    let none = sizes.iter().filter(|&&n| n == 0).count();
    eprintln!(
        "column groups: {} constraints over {} of {} main columns ({} read the next row, {} read no main column, {} \
         permutation loads); columns a constraint: mean {:.1}, max {}",
        cons.len(), used, mw, next, none, perm_reads, mean, max
    );
    let mut hist = std::collections::BTreeMap::<usize, usize>::new();
    for &n in &sizes {
        let b = if n <= 8 { n } else { n.next_power_of_two() };
        *hist.entry(b).or_default() += 1;
    }
    eprintln!("column groups: constraints by columns read (up to): {hist:?}");
    // Best fit: constraints from the widest down, each into the group it widens least, if it stays within S.
    let mut order: Vec<usize> = (0..cons.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(sizes[i]), cons[i].0.iter().position(|w| *w != 0).unwrap_or(0)));
    for s_max in [32usize, 64, 128, 256] {
        let mut groups: Vec<(Set, usize)> = Vec::new();
        let mut too_wide = 0usize;
        for &i in &order {
            let c = &cons[i].0;
            if sizes[i] == 0 {
                continue;
            }
            if sizes[i] > s_max {
                too_wide += 1;
            }
            let mut best: Option<(usize, usize)> = None;
            for (g, (gs, gn)) in groups.iter().enumerate() {
                let added = c.iter().zip(gs).map(|(x, y)| (x & !y).count_ones() as usize).sum::<usize>();
                if gn + added <= s_max.max(sizes[i]) && best.is_none_or(|(_, b)| added < b) {
                    best = Some((g, added));
                    if added == 0 {
                        break;
                    }
                }
            }
            match best {
                Some((g, added)) => {
                    or(&mut groups[g].0, c);
                    groups[g].1 += added;
                }
                None => groups.push((c.clone(), sizes[i])),
            }
        }
        let total: usize = groups.iter().map(|(_, n)| n).sum();
        eprintln!(
            "column groups, at most {s_max} columns a group: {} groups, {} columns rebuilt in all, overlap {:.2} \
             ({} constraints wider than {s_max} get a group of their own)",
            groups.len(), total, total as f64 / used.max(1) as f64, too_wide
        );
    }
}

fn quotient_hook(req: &QuotientRequest<'_>) -> Option<Vec<u32>> {
    type EF = p3_field::extension::BinomialExtensionField<F, 8>;
    if std::env::var_os("P3GPU_GROUPS").is_some() {
        let min = std::env::var("P3GPU_GROUPS_MIN_WIDTH").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
        if req.main_width >= min {
            column_groups(req);
        }
    }
    if CPU_ONLY.load(Ordering::Relaxed) {
        return None;
    }
    if let Some(dev) = &req.device {
        let (mut nb, mut ne) = (0u32, 0u32);
        let d = unsafe { p3g_quotient_limits(&mut nb, &mut ne) } as usize;
        if req.field != type_name::<F>() || req.challenge != type_name::<EF>() || req.ext_degree != d
            || req.base_regs > nb || req.ext_regs > ne
        {
            if std::env::var_os("P3GPU_STATS").is_some() {
                eprintln!(
                    "quotient on the CPU: {} rows, main width {}, {} base and {} extension registers (the card's program \
                     has {nb} and {ne})",
                    req.rows, req.main_width, req.base_regs, req.ext_regs
                );
            }
            return None;
        }
        return quotient_from_device(req, dev);
    }
    let (mut nb, mut ne) = (0u32, 0u32);
    let d = unsafe { p3g_quotient_limits(&mut nb, &mut ne) } as usize;
    if req.field != type_name::<F>()
        || req.challenge != type_name::<EF>()
        || req.ext_degree != d
        || req.base_regs > nb
        || req.ext_regs > ne
        || req.rows * req.main_width.max(1) < MIN_WORDS.load(Ordering::SeqCst)
        || req.rows * req.main_width.max(1) < quotient_min_words()
    {
        return None;
    }
    if std::env::var_os("P3GPU_STATS").is_some() {
        eprintln!(
            "quotient: {} rows, {} instructions, {} base and {} extension registers, main width {}, perm width {}{}",
            req.rows, req.code.len() / 4, req.base_regs, req.ext_regs, req.main_width, req.perm_width,
            if req.stream.is_some() { ", streamed" } else { "" }
        );
    }
    if let Some(src) = req.stream {
        return quotient_streamed(req, src);
    }
    let t0 = std::time::Instant::now();
    let g = SlotGuard::take();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let mut out = vec![0u32; req.rows * d];
    let sel: [*const u32; 4] = req.selectors.map(|s| s.as_ptr());
    let rc = unsafe {
        p3g_quotient(
            g.0, req.code.as_ptr(), (req.code.len() / 4) as u64, req.base_consts.as_ptr(),
            req.base_consts.len() as u64, req.ext_consts.as_ptr(), (req.ext_consts.len() / d) as u64,
            req.rows as u64, req.next_step as u64, req.data_rows as u64, req.main.as_ptr(), req.main_width as u64,
            req.prep.as_ptr(),
            req.prep_width as u64, req.perm.as_ptr(), req.perm_width as u64, req.perm_height.max(1) as u64,
            sel.as_ptr(), word(F::from_u32(3)), out.as_mut_ptr(),
        )
    };
    drop(g);
    if rc != 0 {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    add(&T_Q, t0);
    Q_CALLS.fetch_add(1, Ordering::SeqCst);
    Some(out)
}

/// A quotient whose traces are too big to copy out whole: pieces of rows, each followed by the next rows of its
/// last rows, go through the card. Two slots take alternate pieces; for each, host threads copy the rows from the
/// source straight into the slot's page-locked buffer, so its copy to the card needs no staging, while the other
/// slot's piece is on the card.
fn quotient_streamed(req: &QuotientRequest<'_>, src: &dyn p3_batch_stark::gpu_hook::RowSource) -> Option<Vec<u32>> {
    let d = req.ext_degree;
    let (mw, pw, qw) = (req.main_width, req.prep_width, req.perm_width);
    let width = (mw + pw + qw).max(1);
    let next = req.next_step;
    let bytes = std::env::var("P3GPU_QUOTIENT_PIECE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512) << 20;
    let mut chunk = req.rows;
    while chunk > 1024 && (chunk + next) * width * 4 > bytes {
        chunk /= 2;
    }
    if req.rows % chunk != 0 {
        return None;
    }
    let n = chunk + next;
    let pieces = req.rows / chunk;
    let t0 = std::time::Instant::now();
    let gs = SlotGuard::take_two();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let mut out = vec![0u32; req.rows * d];
    let next_piece = AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let (t_gather, t_card) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let out_addr = out.as_mut_ptr() as usize;
    let threads = std::thread::available_parallelism().map_or(8, |v| v.get()).clamp(2, 32) / 2;
    std::thread::scope(|sc| {
        for g in &gs {
            let slot = g.0;
            let (next_piece, failed, t_gather, t_card) = (&next_piece, &failed, &t_gather, &t_card);
            sc.spawn(move || {
                let buf = unsafe { p3g_qpin(slot, (n * width) as u64) };
                if buf.is_null() {
                    failed.store(true, Ordering::SeqCst);
                    return;
                }
                loop {
                    let i = next_piece.fetch_add(1, Ordering::SeqCst);
                    if i >= pieces || failed.load(Ordering::SeqCst) {
                        return;
                    }
                    let r0 = i * chunk;
                    let tg = std::time::Instant::now();
                    // main, then prep, then perm, each n rows, one after another in the page-locked buffer
                    let all = unsafe { std::slice::from_raw_parts_mut(buf, n * width) };
                    let (main, rest) = all.split_at_mut(n * mw);
                    let (prep, rest) = rest.split_at_mut(n * pw);
                    let perm = &mut rest[..n * qw];
                    std::thread::scope(|ts| {
                        for (part, w, dst) in [(0usize, mw, main), (1, pw, prep), (2, qw, perm)] {
                            if w == 0 {
                                continue;
                            }
                            let per = n.div_ceil(threads).max(64);
                            for (k, piece) in dst.chunks_mut(per * w).enumerate() {
                                let rows = piece.len() / w;
                                ts.spawn(move || src.rows(part, r0 + k * per, rows, piece));
                            }
                        }
                    });
                    t_gather.fetch_add(tg.elapsed().as_micros() as usize, Ordering::Relaxed);
                    let tc = std::time::Instant::now();
                    let sel: [*const u32; 4] = req.selectors.map(|s| s[r0..].as_ptr());
                    let (mp, pp, qp) = (buf as *const u32, unsafe { buf.add(n * mw) } as *const u32, unsafe { buf.add(n * (mw + pw)) } as *const u32);
                    let rc = unsafe {
                        p3g_quotient(
                            slot, req.code.as_ptr(), (req.code.len() / 4) as u64, req.base_consts.as_ptr(),
                            req.base_consts.len() as u64, req.ext_consts.as_ptr(), (req.ext_consts.len() / d) as u64,
                            chunk as u64, next as u64, n as u64, mp, mw as u64, pp, pw as u64, qp, qw as u64,
                            n.max(1) as u64, sel.as_ptr(), word(F::from_u32(3)), (out_addr as *mut u32).add(r0 * d),
                        )
                    };
                    t_card.fetch_add(tc.elapsed().as_micros() as usize, Ordering::Relaxed);
                    if rc != 0 {
                        failed.store(true, Ordering::SeqCst);
                        return;
                    }
                }
            });
        }
    });
    drop(gs);
    if failed.load(Ordering::SeqCst) {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if std::env::var_os("P3GPU_STATS").is_some() {
        eprintln!(
            "streamed quotient 2^{} rows x {width} words, {pieces} pieces of 2^{} rows on 2 slots: {:.2} s (busy: copying rows {:.2}, card {:.2})",
            req.rows.trailing_zeros(), chunk.trailing_zeros(), t0.elapsed().as_secs_f64(),
            t_gather.load(Ordering::Relaxed) as f64 / 1e6, t_card.load(Ordering::Relaxed) as f64 / 1e6
        );
    }
    add(&T_Q, t0);
    Q_CALLS.fetch_add(1, Ordering::SeqCst);
    Some(out)
}

// ---- the opening's sums over big matrices in host memory: a share of the rows on the card (vendor p3-fri) ----

static OPEN_ROWS: AtomicUsize = AtomicUsize::new(0);
static T_OPEN: AtomicUsize = AtomicUsize::new(0);

/// Rows of opening sums done on the card, and the seconds it took (summed over calls).
pub fn open_share() -> (usize, f64) {
    (OPEN_ROWS.load(Ordering::Relaxed), T_OPEN.load(Ordering::Relaxed) as f64 / 1e6)
}

/// The card takes this share of the rows of matrices of at least 2^28 words (P3GPU_OPEN_MIN_WORDS; P3GPU_OPEN_SHARE,
/// in percent, default 85): it streams them over PCIe while the CPU sums the rest from memory.
fn open_split(rows: usize, width: usize) -> usize {
    let min = std::env::var("P3GPU_OPEN_MIN_WORDS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 28);
    if CPU_ONLY.load(Ordering::Relaxed) || rows * width < min {
        return 0;
    }
    let pct = std::env::var("P3GPU_OPEN_SHARE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(85).min(100);
    (rows * pct / 100) / 1024 * 1024
}

fn open_dot(m: &[u32], width: usize, weights: &[&[u32]]) -> Option<Vec<u32>> {
    let rows = m.len() / width;
    if weights.iter().any(|w| w.len() != rows * 8) {
        return None;
    }
    let g = SlotGuard::take();
    let t0 = std::time::Instant::now();
    let mut out = vec![0u32; weights.len() * width * 8];
    let ptrs: Vec<*const u32> = weights.iter().map(|w| w.as_ptr()).collect();
    let rc = unsafe { p3g_host_dot(g.0, m.as_ptr(), rows as u64, width as u64, ptrs.as_ptr(), ptrs.len() as u32, out.as_mut_ptr()) };
    drop(g);
    if rc != 0 {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    open_note("dot", rows, width, t0);
    Some(out)
}

fn open_compress(m: &[u32], width: usize, alpha: &[u32]) -> Option<Vec<u32>> {
    let rows = m.len() / width;
    if alpha.len() != width * 8 {
        return None;
    }
    let g = SlotGuard::take();
    let t0 = std::time::Instant::now();
    let mut out = vec![0u32; rows * 8];
    let rc = unsafe { p3g_host_compress(g.0, m.as_ptr(), rows as u64, width as u64, alpha.as_ptr(), out.as_mut_ptr()) };
    drop(g);
    if rc != 0 {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    open_note("compress", rows, width, t0);
    Some(out)
}

fn open_note(what: &str, rows: usize, width: usize, t0: std::time::Instant) {
    OPEN_ROWS.fetch_add(rows, Ordering::Relaxed);
    add(&T_OPEN, t0);
    if std::env::var_os("P3GPU_STATS").is_some() {
        eprintln!(
            "opening {what}: {rows} rows x {width} on the card: {:.2} s (ended at {:.2})",
            t0.elapsed().as_secs_f64(), clock_us() as f64 / 1e6
        );
    }
}

static HOST_OPEN_HOOKS: p3_fri::gpu_hook::HostOpenHooks =
    p3_fri::gpu_hook::HostOpenHooks { split: open_split, dot: open_dot, compress: open_compress };

// ---- matrices kept on the device: LDEs committed there, opened there (vendor p3-merkle-tree, p3-fri) ----

struct DevMat {
    ptr: usize,
    height: usize,
    width: usize,
    /// A BLAKE2s table kept as its inputs only, rebuilt when read (ptr is then 0).
    rebuilt: Option<B2Src>,
    /// An LDE kept in host memory, for a matrix the device had no room for (ptr is then 0).
    host: Option<std::sync::Arc<Vec<u32>>>,
}

impl DevMat {
    /// Bytes it holds on the device.
    fn bytes(&self) -> usize {
        match (&self.rebuilt, &self.host) {
            (Some(s), _) => s.n_ops as usize * 28 * 4,
            (None, Some(_)) => 0,
            (None, None) => self.height * self.width * 4,
        }
    }
}

static HOST_BACKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HOST_MATS: AtomicUsize = AtomicUsize::new(0);

/// In resident mode, a matrix the device has no room for keeps its LDE in host memory behind the same hooks, so
/// the rest of its commit and of the proof still runs on the device; without this the whole commit goes to the CPU.
/// The matrix must be the only one of its height in the commit (alone in its layer of the tree).
pub fn set_host_backed(on: bool) {
    HOST_BACKED.store(on, Ordering::SeqCst);
}

/// The most bytes of LDEs kept on the device at once (P3GPU_RESIDENT_GB sets it in gigabytes).
pub fn set_resident_bytes(bytes: usize) {
    RESIDENT_MAX.store(bytes, Ordering::SeqCst);
}

/// Matrices kept in host memory so far (set_host_backed).
pub fn host_backed_mats() -> usize {
    HOST_MATS.load(Ordering::Relaxed)
}

/// Resident mode for proofs whose tables do not all fit on the device: matrices with no room are kept in host
/// memory (set_host_backed) and BLAKE2s tables of at least 2^20 rows are rebuilt from their inputs whenever
/// read (enable_rebuild). P3GPU_RESIDENT_GB sets how much stays on the device (default 4 here), leaving the rest
/// for the passes over rebuilt tables; P3GPU_REBUILD_MIN_ROWS the smallest table rebuilt (to test small proofs).
pub fn enable_rebuild_mode() {
    if std::env::var_os("P3GPU_RESIDENT_GB").is_none() {
        RESIDENT_MAX.store(4 << 30, Ordering::SeqCst);
    }
    enable_resident();
    set_host_backed(true);
    let min = std::env::var("P3GPU_REBUILD_MIN_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 20);
    enable_rebuild(min);
}

/// With `on`, every quotient computed from matrices kept on the device is computed by the CPU too, from the same
/// matrices copied back, and a difference panics (slow: for tests).
pub fn check_device_quotients(on: bool) {
    p3_batch_stark::gpu_hook::set_check_device(on);
}

fn host_min_bytes() -> usize {
    std::env::var("P3GPU_HOST_MIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20
}

fn mat_host(handle: u64, mat: usize) -> Option<std::sync::Arc<Vec<u32>>> {
    with_reg(|r| r.get(&handle).and_then(|t| t.mats.get(mat)).and_then(|m| m.host.clone()))
}

/// A tree kept on the device: its LDEs, and its digest layers (address, digests).
struct DevTree {
    mats: Vec<DevMat>,
    layers: Vec<(usize, usize)>,
}

static REG: Mutex<Option<std::collections::HashMap<u64, DevTree>>> = Mutex::new(None);
/// Digest layers longer than this stay on the device; shorter ones are copied back with the commit.
const TOP_DIGESTS: usize = 4096;
static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(1);
/// Bytes of LDEs on the device now, and the most allowed (P3GPU_RESIDENT_GB, default 18).
static RESIDENT: AtomicUsize = AtomicUsize::new(0);
static RESIDENT_MAX: AtomicUsize = AtomicUsize::new(18 << 30);
static RESIDENT_PEAK: AtomicUsize = AtomicUsize::new(0);
static DEV_COMMITS: AtomicUsize = AtomicUsize::new(0);
static DEV_DECLINED: AtomicUsize = AtomicUsize::new(0);
static DEV_DOWNLOADS: AtomicUsize = AtomicUsize::new(0);
static DEV_REDUCES: AtomicUsize = AtomicUsize::new(0);

/// Commits kept on the device, commits it declined (no room), whole matrices copied back, reductions done there,
/// and the most bytes held at once.
pub fn resident_stats() -> [usize; 5] {
    [
        DEV_COMMITS.load(Ordering::Relaxed),
        DEV_DECLINED.load(Ordering::Relaxed),
        DEV_DOWNLOADS.load(Ordering::Relaxed),
        DEV_REDUCES.load(Ordering::Relaxed),
        RESIDENT_PEAK.load(Ordering::Relaxed),
    ]
}

fn with_reg<R>(f: impl FnOnce(&mut std::collections::HashMap<u64, DevTree>) -> R) -> R {
    let mut g = REG.lock().unwrap();
    f(g.get_or_insert_with(Default::default))
}

fn mat_ptr(handle: u64, mat: usize) -> Option<(usize, usize, usize)> {
    with_reg(|r| r.get(&handle).and_then(|t| t.mats.get(mat)).map(|m| (m.ptr, m.height, m.width)))
}

/// The source of a matrix kept as a rebuilt BLAKE2s table, if it is one.
fn mat_src(handle: u64, mat: usize) -> Option<B2Src> {
    with_reg(|r| r.get(&handle).and_then(|t| t.mats.get(mat)).and_then(|m| m.rebuilt))
}

fn reserve(bytes: usize) -> bool {
    let max = RESIDENT_MAX.load(Ordering::Relaxed);
    let mut cur = RESIDENT.load(Ordering::Relaxed);
    loop {
        if cur + bytes > max {
            return false;
        }
        match RESIDENT.compare_exchange(cur, cur + bytes, Ordering::SeqCst, Ordering::Relaxed) {
            Ok(_) => {
                RESIDENT_PEAK.fetch_max(cur + bytes, Ordering::Relaxed);
                return true;
            }
            Err(c) => cur = c,
        }
    }
}


/// Opening and row sums over a rebuilt table made from its LDE (P3GPU_B2_SUMS_ON_LDE set) rather than from the
/// table on the trace domain.
fn b2_on_lde() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("P3GPU_B2_SUMS_ON_LDE").is_some())
}

/// The Frobenius factors (3^((p-1)/8))^k, k = 0..7, for x^8 = 3.
fn frob() -> [u32; 8] {
    let c = F::from_u32(3).exp_u64((0x7f000001u64 - 1) / 8);
    core::array::from_fn(|k| word(c.exp_u64(k as u64)))
}

// ---- the BLAKE2s table kept as its inputs and rebuilt when read (docs/rebuild-on-card.md) ----

/// Tables of at least this many rows are rebuilt (enable_rebuild); usize::MAX: none.
static REBUILD_MIN_ROWS: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Columns a slice (P3GPU_REBUILD_COLS, a multiple of 16).
static REBUILD_COLS: AtomicUsize = AtomicUsize::new(128);
static REBUILT_COMMITS: AtomicUsize = AtomicUsize::new(0);
/// Opening sums made for the next row's point along with the one asked for: (handle, matrix, point, sums).
static BARY_NEXT: Mutex<Vec<(u64, usize, Vec<u32>, Vec<u32>)>> = Mutex::new(Vec::new());

/// With [`enable_resident`]: commit each BLAKE2s table of at least `min_rows` rows (as
/// Blake2sCompressAir::trace_to_matrix makes it, alone in its tree's leaf layer) as its compression inputs only,
/// and rebuild it on the device, a column slice at a time, whenever the prover reads it. The proof does not change.
/// P3GPU_REBUILD_COLS sets the slice width (default 128).
pub fn enable_rebuild(min_rows: usize) {
    if let Some(c) = std::env::var("P3GPU_REBUILD_COLS").ok().and_then(|v| v.parse::<usize>().ok()) {
        REBUILD_COLS.store(c, Ordering::SeqCst);
    }
    REBUILD_MIN_ROWS.store(min_rows, Ordering::SeqCst);
    p3_batch_stark::gpu_hook::set_trace_stand_in((min_rows != usize::MAX).then_some(stand_in as _));
    p3_batch_stark::gpu_hook::set_trace_expand(Some(table_from_bus));
}

/// The fewest rows of a BLAKE2s table that is rebuilt (usize::MAX: none is). The circuit's prover may hand over such
/// a table as its bus columns alone (p3-circuit-prover's set_blake2s_bus_trace).
pub fn rebuild_min_rows() -> usize {
    REBUILD_MIN_ROWS.load(Ordering::Relaxed)
}

/// The whole BLAKE2s table of a trace that holds only its bus columns, made on the CPU: for a commit that does not
/// rebuild it on the card.
fn table_from_bus(t: &p3_batch_stark::gpu_hook::TraceSource<'_>, out: &mut [u32]) -> bool {
    const W: usize = BLAKE2S_TABLE_WIDTH;
    if t.table_width != W || out.len() != t.height * W {
        return false;
    }
    let Some((inputs, n_ops)) = b2_inputs(t.values, t.width, t.height) else {
        return false;
    };
    let (one, r2) = (word(F::ONE), mont_r2());
    out[..n_ops * BLAKE2S_TABLE_ROWS * W].par_chunks_mut(1024 * W).enumerate().for_each(|(c, o)| {
        let rows: Vec<u64> = (0..o.len() / W).map(|r| (c * 1024 + r) as u64).collect();
        unsafe {
            p3g_b2_table_rows(inputs.as_ptr(), n_ops as u64, rows.as_ptr(), rows.len() as u64, one, r2, o.as_mut_ptr())
        };
    });
    true
}

/// BLAKE2s tables committed as stand-ins (stand_in): the address of the zeros given in their place, and their inputs.
static STOOD_IN: Mutex<Vec<(usize, (Vec<u32>, usize))>> = Mutex::new(Vec::new());

/// The prover's trace stand-in (p3_batch_stark::gpu_hook::set_trace_stand_in): a BLAKE2s table that will be rebuilt
/// is not copied for its commit, as only its inputs are read; they are taken now, under the address of the zeros
/// committed in its place. P3GPU_COPY_TRACES set: copied as before.
fn stand_in(t: &p3_batch_stark::gpu_hook::TraceSource<'_>, addr: usize) -> bool {
    // (dev_commit_inner rebuilds a table only when it is alone in the leaf layer)
    if t.table_width != BLAKE2S_TABLE_WIDTH
        || !t.alone
        || t.height < REBUILD_MIN_ROWS.load(Ordering::Relaxed)
        || CPU_ONLY.load(Ordering::Relaxed)
        || !device_allowed()
        || std::env::var_os("P3GPU_COPY_TRACES").is_some()
    {
        return false;
    }
    let Some(found) = b2_inputs(t.values, t.width, t.height) else {
        return false;
    };
    STOOD_IN.lock().unwrap().push((addr, found));
    true
}

fn take_stood_in(addr: usize) -> Option<(Vec<u32>, usize)> {
    let mut s = STOOD_IN.lock().unwrap();
    let i = s.iter().position(|e| e.0 == addr)?;
    Some(s.swap_remove(i).1)
}

/// Commits made with a rebuilt table, the passes that rebuilt it, and their seconds.
pub fn rebuild_stats() -> (usize, u64, f64) {
    let (mut secs, mut passes) = (0.0, 0u64);
    unsafe { p3g_b2_stats(&mut secs, &mut passes) };
    (REBUILT_COMMITS.load(Ordering::Relaxed), passes, secs)
}

/// Columns a slice for a pass over a rebuilt table: as many as fit in the device memory free now (a slice and its
/// extension at once), less `extra` bytes the pass holds besides, and at most P3GPU_REBUILD_COLS.
fn pass_cols(s: &B2Src, extra: usize) -> u32 {
    let free = unsafe { p3g_mem_free() } as usize;
    let per_col = (s.h as usize + ((s.h as usize) << s.added_bits)) * 4;
    let room = (free / 10 * 8).saturating_sub(extra + (768 << 20));
    ((room / per_col.max(1)) / 16 * 16).clamp(16, REBUILD_COLS.load(Ordering::Relaxed).max(16)) as u32
}

/// Runs a pass at `cols` columns a slice, and again at half as many each time it fails (out of device memory, say).
fn with_cols(mut cols: u32, mut pass: impl FnMut(u32) -> bool) -> bool {
    loop {
        if pass(cols) {
            return true;
        }
        if cols <= 16 {
            return false;
        }
        cols = (cols / 2).max(16) / 16 * 16;
        if std::env::var_os("P3GPU_STATS").is_some() {
            eprintln!("pq-gpu-prover: a pass over a rebuilt table failed; again with {cols}-column slices");
        }
    }
}

fn from_word(x: u32) -> F {
    // KoalaBear is one u32 in Montgomery form.
    unsafe { transmute_copy::<u32, F>(&x) }
}

/// The compression inputs of a prover's BLAKE2s table (p3-circuit-prover's Blake2sCompressAir::trace_to_matrix:
/// BLAKE2S_TABLE_ROWS rows a compression, then zero rows), and how many compressions, read back from the 16 bus
/// columns of each compression's first four rows, which hold its 56 16-bit input halves. `values` is the table or its
/// last `width` columns (at least the bus columns). None if it is not such a table: the table made again from the
/// inputs must equal it on a sample of rows (every row with P3GPU_REBUILD_CHECK=1).
fn b2_inputs(values: &[u32], width: usize, height: usize) -> Option<(Vec<u32>, usize)> {
    const W: usize = BLAKE2S_TABLE_WIDTH;
    const R: usize = BLAKE2S_TABLE_ROWS;
    if !(16..=W).contains(&width) || values.len() != height * width || height < R {
        return None;
    }
    let row = |r: usize| &values[r * width..(r + 1) * width];
    let block_zero = |k: usize| (k * R..(k + 1) * R).all(|r| row(r).iter().all(|&x| x == 0));
    // The compressions come first, then zero rows: they end at the first block of zero rows.
    let (mut lo, mut hi) = (0usize, height / R);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if block_zero(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let n_ops = lo;
    // the input half in bus column s of a compression's row p (csrc/p3gpu.cu, b2_cmap_build)
    let half_at = |p: usize, s: usize| -> Option<usize> {
        match p {
            0 => Some(if s < 8 { 48 + s } else { s - 8 }),
            1 => Some(8 + s),
            2 => Some(if s < 8 { 24 + s } else { 32 + s - 8 }),
            3 if s < 8 => Some(40 + s),
            _ => None,
        }
    };
    let mut inputs = vec![0u32; n_ops * 28];
    let ok = inputs.par_chunks_mut(28).enumerate().all(|(k, inp)| {
        for p in 0..4 {
            let r = row(k * R + p);
            for s in 0..16 {
                if let Some(i) = half_at(p, s) {
                    use p3_field::PrimeField32;
                    let v = from_word(r[width - 16 + s]).as_canonical_u32();
                    if v > 0xffff {
                        return false;
                    }
                    inp[i / 2] |= v << (16 * (i % 2));
                }
            }
        }
        true
    });
    if !ok {
        return None;
    }
    let rows: Vec<u64> = if std::env::var_os("P3GPU_REBUILD_CHECK").is_some() {
        (0..height as u64).collect()
    } else {
        // the first and last compressions, the first zero rows, the last row, and 4096 rows spread over the table
        let end = n_ops * R;
        let mut v: Vec<u64> = (0..(2 * R).min(height))
            .chain(end.saturating_sub(2 * R)..(end + 2 * R).min(height))
            .chain([height - 1])
            .map(|r| r as u64)
            .collect();
        let mut x = 0x9e37_79b9u64;
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(x % height as u64);
        }
        v
    };
    let (one, r2) = (word(F::ONE), mont_r2());
    let differs = rows.par_chunks(1024).any(|rs| {
        let mut out = vec![0u32; rs.len() * W];
        unsafe { p3g_b2_table_rows(inputs.as_ptr(), n_ops as u64, rs.as_ptr(), rs.len() as u64, one, r2, out.as_mut_ptr()) };
        rs.iter().enumerate().any(|(i, &r)| out[(i + 1) * W - width..(i + 1) * W] != *row(r as usize))
    });
    if differs {
        if std::env::var_os("P3GPU_STATS").is_some() {
            eprintln!("pq-gpu-prover: a 2^{} x {W} matrix is not a BLAKE2s table made from its bus columns", height.trailing_zeros());
        }
        return None;
    }
    Some((inputs, n_ops))
}

fn dev_commit(req: &p3_merkle_tree::device::DeviceCommitRequest<'_>) -> Option<p3_merkle_tree::device::DeviceCommitted> {
    let stood_in = {
        let s = STOOD_IN.lock().unwrap();
        req.jobs.iter().any(|j| s.iter().any(|e| e.0 == j.values.as_ptr() as usize))
    };
    let done = dev_commit_inner(req);
    // (the CPU would commit the zeros given in the table's place)
    assert!(
        done.is_some() || !stood_in,
        "pq-gpu-prover: a BLAKE2s table given as a stand-in was not committed on the card (P3GPU_COPY_TRACES=1 copies it)"
    );
    done
}

fn dev_commit_inner(
    req: &p3_merkle_tree::device::DeviceCommitRequest<'_>,
) -> Option<p3_merkle_tree::device::DeviceCommitted> {
    let t = req.types;
    if t.field != type_name::<F>()
        || t.digest_word != type_name::<u8>()
        || t.hasher != type_name::<TreeHash>()
        || t.compressor != type_name::<TreeCompress>()
        || t.arity != 2
        || t.digest_elems != 32
        || req.layers[1..].iter().any(|l| l.arity != 2)
        || req.jobs.iter().any(|j| j.field != type_name::<F>())
    {
        return None;
    }
    if !device_allowed() {
        return None;
    }
    // BLAKE2s tables kept as their inputs: each must be alone in the leaf layer, whose digests are made from it.
    // (Found before taking a slot: rayon must not run while one is held.)
    let min_rows = REBUILD_MIN_ROWS.load(Ordering::Relaxed);
    let rebuild: Vec<Option<(Vec<u32>, usize)>> = req
        .jobs
        .iter()
        .enumerate()
        .map(|(i, j)| {
            (j.width == BLAKE2S_TABLE_WIDTH && j.height >= min_rows && req.layers[0].matrices == [i])
                .then(|| take_stood_in(j.values.as_ptr() as usize).or_else(|| b2_inputs(j.values, j.width, j.height)))
                .flatten()
        })
        .collect();
    // a table given as a stand-in can only be rebuilt
    if {
        let st = STOOD_IN.lock().unwrap();
        req.jobs.iter().zip(&rebuild).any(|(j, rb)| rb.is_none() && st.iter().any(|e| e.0 == j.values.as_ptr() as usize))
    } {
        return None;
    }
    // Device memory for each matrix, in order, while there is room; with set_host_backed, a matrix alone in its
    // layer that does not fit keeps its LDE in host memory, made in column slices (with its row digests) before a
    // slot is taken here, as lde_sliced takes two.
    let host_ok = HOST_BACKED.load(Ordering::Relaxed);
    let mut bytes = 0usize;
    let mut host: Vec<Option<(Vec<u32>, *mut u32)>> = req.jobs.iter().map(|_| None).collect();
    let decline = |bytes: usize, host: &[Option<(Vec<u32>, *mut u32)>]| {
        RESIDENT.fetch_sub(bytes, Ordering::SeqCst);
        for (_, d) in host.iter().flatten() {
            unsafe { p3g_free(0, *d) };
        }
        DEV_DECLINED.fetch_add(1, Ordering::Relaxed);
        None
    };
    for (i, (j, rb)) in req.jobs.iter().zip(&rebuild).enumerate() {
        let b = match rb {
            Some((inputs, _)) => inputs.len() * 4,
            None => (j.height << j.added_bits) * j.width * 4,
        };
        // (a rebuilt table's inputs, a few MB, always stay; with set_host_backed, so do matrices under
        // P3GPU_HOST_MIN_MB, default 256: only big ones go to host memory)
        let small = host_ok && b < host_min_bytes();
        if rb.is_some() || small {
            RESIDENT.fetch_add(b, Ordering::SeqCst);
            RESIDENT_PEAK.fetch_max(RESIDENT.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        if rb.is_some() || small || reserve(b) {
            bytes += b;
            continue;
        }
        if !host_ok {
            return decline(bytes, &host);
        }
        // A matrix that shares its tree layer cannot be given as row digests alone: it stays on the device past
        // the limit (a soft one: the passes size themselves to the memory left).
        let alone = req.layers.iter().any(|l| l.matrices == [i]);
        if !alone || j.width == 0 {
            if std::env::var_os("P3GPU_STATS").is_some() {
                eprintln!(
                    "device commit: its 2^{} x {} matrix shares its tree layer, so it stays on the device past the limit",
                    (j.height << j.added_bits).trailing_zeros(), j.width
                );
            }
            RESIDENT.fetch_add(b, Ordering::SeqCst);
            RESIDENT_PEAK.fetch_max(RESIDENT.load(Ordering::Relaxed), Ordering::Relaxed);
            bytes += b;
            continue;
        }
        let lreq = LdeRequest {
            field: j.field,
            values: j.values,
            width: j.width,
            added_bits: j.added_bits,
            shift: j.shift,
            g_small: j.g_small,
            g_big: j.g_big,
        };
        let big = j.height << j.added_bits;
        let Some(lde) = lde_sliced(&lreq, j.height, None) else { return decline(bytes, &host) };
        let Some(digests) = leaves_take(&lde, big) else { return decline(bytes, &host) };
        host[i] = Some((lde, digests));
    }
    let t0 = std::time::Instant::now();
    let g = SlotGuard::take();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let mut devs: Vec<*mut u32> = Vec::with_capacity(req.jobs.len());
    let mut srcs: Vec<Option<B2Src>> = Vec::with_capacity(req.jobs.len());
    // row digests of host matrices not yet handed to the tree
    let owned = std::cell::RefCell::new(host.iter().flatten().map(|(_, d)| *d).collect::<Vec<*mut u32>>());
    let fail = |devs: &[*mut u32], srcs: &[Option<B2Src>]| {
        for &d in devs {
            unsafe { p3g_free(g.0, d) };
        }
        for s in srcs.iter().flatten() {
            unsafe { p3g_free(g.0, s.din as *mut u32) };
        }
        for &d in owned.borrow().iter() {
            unsafe { p3g_free(g.0, d) };
        }
        RESIDENT.fetch_sub(bytes, Ordering::SeqCst);
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        None
    };
    for ((j, rb), hm) in req.jobs.iter().zip(&rebuild).zip(&host) {
        if hm.is_some() {
            devs.push(std::ptr::null_mut());
            srcs.push(None);
            continue;
        }
        if let Some((inputs, n_ops)) = rb {
            let din = unsafe { p3g_upload(g.0, inputs.as_ptr(), inputs.len() as u64) };
            if din.is_null() {
                return fail(&devs, &srcs);
            }
            devs.push(std::ptr::null_mut());
            srcs.push(Some(B2Src {
                din,
                n_ops: *n_ops as u64,
                h: j.height as u64,
                added_bits: j.added_bits as u32,
                shift: j.shift,
                g_small: j.g_small,
                g_big: j.g_big,
                one: word(F::ONE),
                r2: mont_r2(),
            }));
            continue;
        }
        srcs.push(None);
        let mut dev: *mut u32 = std::ptr::null_mut();
        let rc = unsafe {
            p3g_lde(
                g.0, j.values.as_ptr(), j.height as u64, j.width as u64, j.added_bits as u32, j.shift, j.g_small,
                j.g_big, word(F::ONE), std::ptr::null_mut(), 1, &mut dev,
            )
        };
        if rc != 0 || dev.is_null() {
            return fail(&devs, &srcs);
        }
        devs.push(dev);
    }
    // The leaf layer's digests of a rebuilt table, which the tree below takes as given.
    if let Some(s) = req.layers[0].matrices.first().and_then(|&m| srcs[m]) {
        let big = (s.h as usize) << s.added_bits;
        if !with_cols(pass_cols(&s, big * TD * 4), |c| unsafe { p3g_b2_leaves(g.0, &s, c) } == 0) {
            return fail(&devs, &srcs);
        }
    }
    add(&T_LDE, t0);
    let t1 = std::time::Instant::now();
    let mut parts = Vec::new();
    let (mut first, mut count, mut computed, mut padded, mut inj) = (vec![], vec![], vec![], vec![], vec![]);
    // A matrix kept in host memory joins the tree as its row digests: given as the leaf layer, or as given rows.
    let mut injected_digests: Vec<*mut u32> = Vec::new();
    for (li, l) in req.layers.iter().enumerate() {
        first.push(parts.len() as u32);
        computed.push(l.computed as u64);
        padded.push(l.padded as u64);
        inj.push(l.matrices.first().map_or(0, |&m| (req.jobs[m].height << req.jobs[m].added_bits) as u64));
        for &m in &l.matrices {
            match &host[m] {
                Some((_, d)) if li == 0 => {
                    unsafe { p3g_give_leaves(g.0, *d) };
                    parts.push(PartRef { ptr: std::ptr::null(), width: req.jobs[m].width as u64 });
                }
                Some((_, d)) => {
                    injected_digests.push(*d);
                    parts.push(PartRef { ptr: *d, width: PART_GIVEN });
                }
                None => parts.push(PartRef { ptr: devs[m], width: req.jobs[m].width as u64 }),
            }
        }
        count.push(parts.len() as u32 - *first.last().unwrap());
    }
    let mut buf: *const u32 = std::ptr::null();
    let mut dev_layers: Vec<*mut u32> = vec![std::ptr::null_mut(); req.layers.len()];
    let rc = unsafe {
        p3g_tree(
            g.0, parts.as_ptr(), first.as_ptr(), count.as_ptr(), computed.as_ptr(), padded.as_ptr(), inj.as_ptr(),
            req.layers.len() as u32, &mut buf, 1, TOP_DIGESTS as u64, dev_layers.as_mut_ptr(),
        )
    };
    // Digests given as the leaf layer now belong to the tree (kept with it, or freed by p3g_tree on failure); given
    // rows are done with.
    for &d in &injected_digests {
        unsafe { p3g_free(g.0, d) };
    }
    owned.borrow_mut().clear();
    if rc != 0 || buf.is_null() {
        return fail(&devs, &srcs);
    }
    // The short layers, copied back; the rest left empty on the host and read from the device when opened.
    let mut layers = Vec::with_capacity(padded.len());
    let mut off = 0usize;
    for &p in &padded {
        let p = p as usize;
        if p <= TOP_DIGESTS {
            let n = p * TD;
            layers.push(unsafe { std::slice::from_raw_parts(buf.add(off), n) }.to_vec());
            off += n;
        } else {
            layers.push(Vec::new());
        }
    }
    drop(g);
    add(&T_TREE, t1);
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed) as u64;
    let mats = req
        .jobs
        .iter()
        .zip(&devs)
        .zip(&srcs)
        .zip(host)
        .map(|(((j, &d), s), hm)| DevMat {
            ptr: d as usize,
            height: j.height << j.added_bits,
            width: j.width,
            rebuilt: *s,
            host: hm.map(|(lde, _)| {
                HOST_MATS.fetch_add(1, Ordering::Relaxed);
                std::sync::Arc::new(lde)
            }),
        })
        .collect();
    let tree_layers = dev_layers.iter().zip(&padded).map(|(&p, &n)| (p as usize, n as usize)).collect();
    with_reg(|r| r.insert(handle, DevTree { mats, layers: tree_layers }));
    DEV_COMMITS.fetch_add(1, Ordering::Relaxed);
    if srcs.iter().any(|s| s.is_some()) {
        REBUILT_COMMITS.fetch_add(1, Ordering::Relaxed);
    }
    Some(p3_merkle_tree::device::DeviceCommitted { handle, layers })
}

fn dev_rows(handle: u64, req: &[(usize, usize)], out: &mut [u32]) -> bool {
    // Rows of matrices on the device are gathered; rows of a rebuilt table come from one pass over it.
    struct Plan {
        addrs: Vec<u64>,
        lens: Vec<u64>,
        offs: Vec<usize>,
        rebuilt: Vec<(B2Src, Vec<u64>, Vec<usize>)>,
        host: Vec<(std::sync::Arc<Vec<u32>>, usize, usize, usize)>,
        total: usize,
    }
    let Some(p) = with_reg(|r| {
        let mats = &r.get(&handle)?.mats;
        let mut p = Plan {
            addrs: Vec::new(),
            lens: Vec::new(),
            offs: Vec::new(),
            rebuilt: Vec::new(),
            host: Vec::new(),
            total: 0,
        };
        for &(m, row) in req {
            let dm = mats.get(m)?;
            if row >= dm.height {
                return None;
            }
            if let Some(hm) = &dm.host {
                p.host.push((hm.clone(), row, dm.width, p.total));
                p.total += dm.width;
                continue;
            }
            match dm.rebuilt {
                Some(s) => match p.rebuilt.iter_mut().find(|e| e.0.din == s.din) {
                    Some(e) => {
                        e.1.push(row as u64);
                        e.2.push(p.total);
                    }
                    None => p.rebuilt.push((s, vec![row as u64], vec![p.total])),
                },
                None => {
                    p.addrs.push((dm.ptr + row * dm.width * 4) as u64);
                    p.lens.push(dm.width as u64);
                    p.offs.push(p.total);
                }
            }
            p.total += dm.width;
        }
        Some(p)
    }) else {
        return false;
    };
    if p.total != out.len() {
        return false;
    }
    for (hm, row, w, off) in &p.host {
        out[*off..off + w].copy_from_slice(&hm[row * w..(row + 1) * w]);
    }
    if p.addrs.is_empty() && p.rebuilt.is_empty() {
        return true;
    }
    let g = SlotGuard::take();
    if !p.addrs.is_empty() {
        let mut buf: *const u32 = std::ptr::null();
        let rc = unsafe { p3g_gather(g.0, p.addrs.as_ptr(), p.lens.as_ptr(), p.addrs.len() as u64, &mut buf) };
        if rc != 0 || buf.is_null() {
            return false;
        }
        let n: u64 = p.lens.iter().sum();
        let src = unsafe { std::slice::from_raw_parts(buf, n as usize) };
        let mut o = 0;
        for (&off, &len) in p.offs.iter().zip(&p.lens) {
            let len = len as usize;
            out[off..off + len].copy_from_slice(&src[o..o + len]);
            o += len;
        }
    }
    const W: usize = BLAKE2S_TABLE_WIDTH;
    for (s, rows, offs) in &p.rebuilt {
        let mut tmp = vec![0u32; rows.len() * W];
        let ok = with_cols(pass_cols(s, rows.len() * W * 12), |c| unsafe {
            p3g_b2_rows(g.0, s, c, rows.as_ptr(), rows.len() as u64, tmp.as_mut_ptr())
        } == 0);
        if !ok {
            return false;
        }
        for (i, &off) in offs.iter().enumerate() {
            out[off..off + W].copy_from_slice(&tmp[i * W..(i + 1) * W]);
        }
    }
    true
}

fn dev_siblings(handle: u64, req: &[(usize, usize)], out: &mut [u32]) -> bool {
    let Some(addrs) = with_reg(|r| {
        let t = r.get(&handle)?;
        req.iter()
            .map(|&(l, i)| {
                let &(p, n) = t.layers.get(l)?;
                (i < n && p != 0).then_some((p + i * TD * 4) as u64)
            })
            .collect::<Option<Vec<u64>>>()
    }) else {
        return false;
    };
    if out.len() != req.len() * TD {
        return false;
    }
    let lens = vec![TD as u64; addrs.len()];
    let g = SlotGuard::take();
    let mut buf: *const u32 = std::ptr::null();
    let rc = unsafe { p3g_gather(g.0, addrs.as_ptr(), lens.as_ptr(), addrs.len() as u64, &mut buf) };
    if rc != 0 || buf.is_null() {
        return false;
    }
    out.copy_from_slice(unsafe { std::slice::from_raw_parts(buf, out.len()) });
    true
}

fn dev_download(handle: u64, mat: usize, out: &mut [u32]) -> bool {
    let Some((ptr, h, w)) = mat_ptr(handle, mat) else { return false };
    if h * w != out.len() {
        return false;
    }
    DEV_DOWNLOADS.fetch_add(1, Ordering::Relaxed);
    if let Some(hm) = mat_host(handle, mat) {
        out.copy_from_slice(&hm);
        return true;
    }
    let g = SlotGuard::take();
    if let Some(s) = mat_src(handle, mat) {
        return with_cols(pass_cols(&s, 0), |c| unsafe { p3g_b2_download(g.0, &s, c, out.as_mut_ptr()) } == 0);
    }
    let mut buf: *const u32 = std::ptr::null();
    let rc = unsafe { p3g_download(g.0, ptr as *const u32, out.len() as u64, &mut buf) };
    if rc != 0 || buf.is_null() {
        return false;
    }
    copy_out(buf, out);
    true
}

fn dev_free(handle: u64) {
    if let Some(t) = with_reg(|r| r.remove(&handle)) {
        let bytes: usize = t.mats.iter().map(|m| m.bytes()).sum();
        let mut hosted = Vec::new();
        for m in t.mats {
            match (m.rebuilt, m.host) {
                (Some(s), _) => unsafe { p3g_free(0, s.din as *mut u32) },
                (None, Some(hm)) => hosted.push(hm),
                (None, None) => unsafe { p3g_free(0, m.ptr as *mut u32) },
            }
        }
        // (gigabytes of host memory take the system a while to free: off the prover's path)
        if !hosted.is_empty() {
            release_later(Box::new(hosted));
        }
        BARY_NEXT.lock().unwrap().retain(|e| e.0 != handle);
        for (p, _) in t.layers {
            unsafe { p3g_free(0, p as *mut u32) };
        }
        RESIDENT.fetch_sub(bytes, Ordering::SeqCst);
    }
}

fn dev_dims(handle: u64) -> Option<Vec<(usize, usize)>> {
    with_reg(|r| r.get(&handle).map(|t| t.mats.iter().map(|m| (m.height, m.width)).collect()))
}

fn dev_bary(req: &p3_fri::gpu_hook::BaryRequest<'_>) -> Option<Vec<u32>> {
    if req.ext_degree != 8 || req.z.len() != 8 {
        return None;
    }
    let (ptr, h, w) = mat_ptr(req.handle, req.mat)?;
    if w != req.width || req.rows > h {
        return None;
    }
    let fr = frob();
    if let Some(s) = mat_src(req.handle, req.mat) {
        // The first h rows of the LDE are the table on the coset: rebuilt as such (no blowup), at this point and at
        // the next row's, which the prover asks for next.
        if req.rows as u64 != s.h || req.g != s.shift {
            return None;
        }
        {
            let mut next = BARY_NEXT.lock().unwrap();
            if let Some(i) = next.iter().position(|e| e.0 == req.handle && e.1 == req.mat && e.2 == req.z) {
                return Some(next.swap_remove(i).3);
            }
        }
        let om = from_word(req.omega);
        let z2: Vec<u32> = req.z.iter().map(|&x| word(from_word(x) * om)).collect();
        let zs: Vec<u32> = req.z.iter().chain(&z2).copied().collect();
        let mut out = vec![0u32; 2 * w * 8];
        let g = SlotGuard::take();
        // the weights, one extension value a row for each point, and the sums
        let extra = 2 * s.h as usize * 32 + (s.h as usize / 1024 + 1) * REBUILD_COLS.load(Ordering::Relaxed) * 32;
        let raw = !b2_on_lde();
        let ok = with_cols(pass_cols(&s, extra), |c| unsafe {
            p3g_b2_bary(
                g.0, &s, c, req.g, req.omega, zs.as_ptr(), 2, fr.as_ptr(), word(F::from_u32(3)), out.as_mut_ptr(),
                raw as u32,
            )
        } == 0);
        if !ok {
            return None;
        }
        if raw {
            // Sums over the trace domain H to the coset gH's: for f of degree < n, f(z) = (z^n - 1)/n S_H and
            // f(z) = (z^n - g^n)/(n g^n) S_gH, so S_gH = S_H g^n (z^n - 1)/(z^n - g^n).
            use p3_field::{BasedVectorSpace, Field};
            type EF = p3_field::extension::BinomialExtensionField<F, 8>;
            let log_n = s.h.trailing_zeros() as usize;
            let gn = EF::from(from_word(req.g).exp_power_of_2(log_n));
            for (p, chunk) in out.chunks_exact_mut(w * 8).enumerate() {
                let z = EF::from_basis_coefficients_fn(|i| from_word(zs[p * 8 + i]));
                let zn = z.exp_power_of_2(log_n);
                let k = gn * (zn - EF::ONE) * (zn - gn).inverse();
                for v in chunk.chunks_exact_mut(8) {
                    let y = EF::from_basis_coefficients_fn(|i| from_word(v[i])) * k;
                    for (o, c) in v.iter_mut().zip(y.as_basis_coefficients_slice()) {
                        *o = word(*c);
                    }
                }
            }
        }
        let second = out.split_off(w * 8);
        BARY_NEXT.lock().unwrap().push((req.handle, req.mat, z2, second));
        return Some(out);
    }
    if let Some(hm) = mat_host(req.handle, req.mat) {
        // The first rows of an LDE in host memory, streamed through the card (p3g_host_dot) with the weights for
        // this point and the next row's, which the prover asks for next.
        {
            let mut next = BARY_NEXT.lock().unwrap();
            if let Some(i) = next.iter().position(|e| e.0 == req.handle && e.1 == req.mat && e.2 == req.z) {
                return Some(next.swap_remove(i).3);
            }
        }
        let n = req.rows;
        let om = from_word(req.omega);
        let z2: Vec<u32> = req.z.iter().map(|&x| word(from_word(x) * om)).collect();
        let zs: Vec<u32> = req.z.iter().chain(&z2).copied().collect();
        let mut wts = vec![0u32; 2 * n * 8];
        let rc = {
            let g = SlotGuard::take();
            unsafe {
                p3g_bary_weights(
                    g.0, n as u64, req.g, req.omega, zs.as_ptr(), 2, fr.as_ptr(), word(F::from_u32(3)), word(F::ONE),
                    wts.as_mut_ptr(),
                )
            }
        };
        if rc != 0 {
            return None;
        }
        let (w0, w1) = wts.split_at(n * 8);
        let mut out = open_dot(&hm[..n * w], w, &[w0, w1])?;
        let second = out.split_off(w * 8);
        BARY_NEXT.lock().unwrap().push((req.handle, req.mat, z2, second));
        return Some(out);
    }
    let g = SlotGuard::take();
    let mut out = vec![0u32; w * 8];
    let rc = unsafe {
        p3g_bary(
            g.0, ptr as *const u32, w as u64, req.rows as u64, req.g, req.omega, req.z.as_ptr(), fr.as_ptr(),
            word(F::from_u32(3)), word(F::ONE), out.as_mut_ptr(),
        )
    };
    (rc == 0).then_some(out)
}

fn dev_reduce(req: &p3_fri::gpu_hook::ReduceRequest<'_>) -> Option<Vec<u32>> {
    if req.ext_degree != 8 || req.points.len() > 8 {
        return None;
    }
    // Terms over matrices on the device go to one reduction. A rebuilt table's terms share one pass that makes
    // sum_i alpha^i f_i(x_j) for every row j (acc, 8 words a row); acc then goes through the same reduction as a
    // matrix of width 8 with the extension's basis for alpha's powers, which gives exactly the table's terms.
    // An LDE in host memory gets the same treatment, its acc streamed through the card (p3g_host_compress).
    let mut dev_terms = Vec::new();
    let mut rebuilt: Vec<(B2Src, Vec<Term>)> = Vec::new();
    let mut hosted: Vec<(std::sync::Arc<Vec<u32>>, usize, Vec<Term>)> = Vec::new();
    for t in &req.terms {
        let (ptr, h, w) = mat_ptr(t.handle, t.mat)?;
        if w != t.width || h != req.height || t.width * 8 > req.alpha_pows.len() {
            return None;
        }
        let term = Term {
            m: ptr as *const u32,
            width: w as u64,
            point: t.point as u64,
            coeff: t.coeff.try_into().ok()?,
            y: t.y.try_into().ok()?,
        };
        if let Some(hm) = mat_host(t.handle, t.mat) {
            match hosted.iter_mut().find(|e| std::sync::Arc::ptr_eq(&e.0, &hm)) {
                Some(e) => e.2.push(term),
                None => hosted.push((hm, w, vec![term])),
            }
            continue;
        }
        match mat_src(t.handle, t.mat) {
            Some(s) => match rebuilt.iter_mut().find(|e| e.0.din == s.din) {
                Some(e) => e.1.push(term),
                None => rebuilt.push((s, vec![term])),
            },
            None => dev_terms.push(term),
        }
    }
    // (made before a slot is taken here, as open_compress takes one)
    let mut host_accs = Vec::with_capacity(hosted.len());
    for (hm, w, _) in &hosted {
        host_accs.push(open_compress(hm, *w, &req.alpha_pows[..w * 8])?);
    }
    let points: Vec<u32> = req.points.iter().flatten().copied().collect();
    let g = SlotGuard::take();
    let fr = frob();
    let one = word(F::ONE);
    let reduce = |terms: &[Term], alpha_pows: &[u32], out: &mut [u32]| -> bool {
        let mut buf: *const u32 = std::ptr::null();
        let rc = unsafe {
            p3g_reduce(
                g.0, req.height as u64, req.g, req.omega, points.as_ptr(), req.points.len() as u64,
                alpha_pows.as_ptr(), (alpha_pows.len() / 8) as u64, terms.as_ptr(), terms.len() as u64, fr.as_ptr(),
                word(F::from_u32(3)), one, &mut buf,
            )
        };
        if rc != 0 || buf.is_null() {
            return false;
        }
        copy_out(buf, out);
        true
    };
    let mut out = Vec::<u32>::with_capacity(req.height * 8);
    if dev_terms.is_empty() {
        out.resize(req.height * 8, 0);
    } else {
        // Every word is written by the reduction (or the vector is dropped).
        unsafe { out.set_len(req.height * 8) };
        if !reduce(&dev_terms, req.alpha_pows, &mut out) {
            return None;
        }
    }
    if !rebuilt.is_empty() || !hosted.is_empty() {
        let basis: Vec<u32> = (0..64).map(|i| if i % 9 == 0 { one } else { 0 }).collect();
        let mut part = vec![0u32; req.height * 8];
        let sources = rebuilt
            .iter()
            .map(|(s, terms)| (Some(s), None, terms))
            .chain(hosted.iter().zip(&host_accs).map(|((_, _, terms), a)| (None, Some(a), terms)));
        for (s, host_acc, terms) in sources {
            let mut acc: *mut u32 = std::ptr::null_mut();
            let ok = match (s, host_acc) {
                (Some(s), _) => with_cols(pass_cols(s, req.height * 32), |c| unsafe {
                    p3g_b2_acc(g.0, s, c, req.alpha_pows.as_ptr(), &mut acc, b2_on_lde() as u32 ^ 1)
                } == 0),
                (None, Some(a)) => {
                    acc = unsafe { p3g_upload(g.0, a.as_ptr(), a.len() as u64) };
                    a.len() == req.height * 8
                }
                (None, None) => false,
            };
            if !ok || acc.is_null() {
                if !acc.is_null() {
                    unsafe { p3g_free(g.0, acc) };
                }
                return None;
            }
            let terms: Vec<Term> =
                terms.iter().map(|t| Term { m: acc, width: 8, point: t.point, coeff: t.coeff, y: t.y }).collect();
            let ok = reduce(&terms, &basis, &mut part);
            unsafe { p3g_free(g.0, acc) };
            if !ok {
                return None;
            }
            // extension values add word by word, mod p (Montgomery form keeps sums)
            const P: u32 = 0x7f00_0001;
            for (a, &b) in out.iter_mut().zip(&part) {
                let x = *a + b;
                *a = if x >= P { x - P } else { x };
            }
        }
    }
    DEV_REDUCES.fetch_add(1, Ordering::Relaxed);
    Some(out)
}

/// A matrix a quotient reads, as the registry holds it.
struct QSrc {
    ptr: usize,
    height: usize,
    width: usize,
    host: Option<std::sync::Arc<Vec<u32>>>,
    rebuilt: Option<B2Src>,
}

fn qsrc(s: (u64, usize)) -> Option<QSrc> {
    with_reg(|r| {
        let m = r.get(&s.0)?.mats.get(s.1)?;
        Some(QSrc { ptr: m.ptr, height: m.height, width: m.width, host: m.host.clone(), rebuilt: m.rebuilt })
    })
}

fn quotient_from_device(req: &QuotientRequest<'_>, dev: &p3_batch_stark::gpu_hook::DeviceSources) -> Option<Vec<u32>> {
    let main = qsrc(dev.main)?;
    let prep = match dev.prep {
        Some(p) => Some(qsrc(p)?),
        None => None,
    };
    let perm = match dev.perm {
        Some(p) => Some(qsrc(p)?),
        None => None,
    };
    if main.width != req.main_width || prep.as_ref().is_some_and(|p| p.width != req.prep_width) {
        return None;
    }
    let all = || [Some(&main), prep.as_ref(), perm.as_ref()].into_iter().flatten();
    if all().any(|s| s.height < req.rows) || prep.iter().chain(&perm).any(|s| s.rebuilt.is_some()) {
        return None;
    }
    if let Some(s) = main.rebuilt {
        return quotient_rebuilt(req, &s, prep.as_ref(), perm.as_ref());
    }
    if all().any(|s| s.host.is_some()) {
        return quotient_hosted(req, &main, prep.as_ref(), perm.as_ref());
    }
    let (prep, pw) = prep.map_or((0, 0), |s| (s.ptr, s.width));
    let (perm, permw) = perm.map_or((0, 0), |s| (s.ptr, s.width));
    let d = 8;
    let t0 = std::time::Instant::now();
    let g = SlotGuard::take();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let mut out = vec![0u32; req.rows * d];
    let sel: [*const u32; 4] = req.selectors.map(|s| s.as_ptr());
    let rc = unsafe {
        p3g_quotient_dev(
            g.0, req.code.as_ptr(), (req.code.len() / 4) as u64, req.base_consts.as_ptr(),
            req.base_consts.len() as u64, req.ext_consts.as_ptr(), (req.ext_consts.len() / d) as u64,
            req.rows as u64, req.next_step as u64, main.ptr as *const u32, main.width as u64, prep as *const u32,
            pw as u64, perm as *const u32, permw as u64, sel.as_ptr(), word(F::from_u32(3)), out.as_mut_ptr(),
        )
    };
    drop(g);
    if rc != 0 {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    add(&T_Q, t0);
    Q_CALLS.fetch_add(1, Ordering::SeqCst);
    Some(out)
}

/// A quotient program's constraints in groups that each read at most s_max main columns, for a quotient computed a
/// group at a time (docs/rebuild-on-card.md): every group's columns, one group after another, with offsets, and
/// every group's own program, the instructions its constraints need with the main columns renumbered as the
/// group's (offsets in instructions). Constraints that read no main column go with the first group.
fn quotient_groups(code: &[u32], mw: usize, s_max: usize) -> Option<(Vec<u32>, Vec<u64>, Vec<u32>, Vec<u64>)> {
    use p3_batch_stark::gpu_hook::op;
    const NB: usize = 256;
    const NE: usize = 48;
    let n = code.len() / 4;
    let words = mw.div_ceil(64).max(1);
    let ins = |i: usize| (code[4 * i], code[4 * i + 1] as usize, code[4 * i + 2] as usize, code[4 * i + 3] as usize);
    // which register file an instruction writes (0 none, 1 base, 2 extension) and which registers it reads
    let shape = |o: u32, a: usize, b: usize| -> Option<(u8, [Option<(u8, usize)>; 2])> {
        Some(match o {
            op::B_MAIN | op::B_PREP | op::B_CONST | op::B_FIRST | op::B_LAST | op::B_TRANS => (1, [None, None]),
            op::B_ADD | op::B_SUB | op::B_MUL => (1, [Some((1, a)), Some((1, b))]),
            op::B_NEG => (1, [Some((1, a)), None]),
            op::E_PERM | op::E_CONST => (2, [None, None]),
            op::E_FROM_B => (2, [Some((1, a)), None]),
            op::E_ADD | op::E_SUB | op::E_MUL => (2, [Some((2, a)), Some((2, b))]),
            op::E_NEG => (2, [Some((2, a)), None]),
            op::B_ACC => (0, [Some((1, a)), None]),
            op::E_ACC => (0, [Some((2, a)), None]),
            _ => return None,
        })
    };
    let fits = |file: u8, r: usize| (file == 1 && r < NB) || (file == 2 && r < NE);
    // Forward: the main columns behind every register, and each constraint's.
    let zero = vec![0u64; words];
    let (mut bset, mut eset) = (vec![zero.clone(); NB], vec![zero.clone(); NE]);
    let mut accs: Vec<(usize, Vec<u64>)> = Vec::new();
    for i in 0..n {
        let (o, d, a, b) = ins(i);
        let (wr, rd) = shape(o, a, b)?;
        let mut set = zero.clone();
        if o == op::B_MAIN {
            if a >= mw {
                return None;
            }
            set[a / 64] |= 1 << (a % 64);
        }
        for &(file, r) in rd.iter().flatten() {
            if !fits(file, r) {
                return None;
            }
            let src = if file == 1 { &bset[r] } else { &eset[r] };
            set.iter_mut().zip(src).for_each(|(x, y)| *x |= *y);
        }
        match wr {
            0 => accs.push((i, set)),
            1 if d < NB => bset[d] = set,
            2 if d < NE => eset[d] = set,
            _ => return None,
        }
    }
    // Merging: the constraints that read three columns or more start as groups (those reading the same columns as
    // one), and the two groups that share the most columns merge while their union fits in s_max. The others then
    // go to a group that holds their columns, else to the one they widen least, else to a new one.
    let count = |s: &[u64]| s.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let union_count = |a: &[u64], b: &[u64]| a.iter().zip(b).map(|(x, y)| (x | y).count_ones() as usize).sum::<usize>();
    let sizes: Vec<usize> = accs.iter().map(|(_, s)| count(s)).collect();
    let mut groups: Vec<(Vec<u64>, usize, Vec<usize>)> = Vec::new();
    {
        let mut by_set: std::collections::HashMap<&[u64], usize> = std::collections::HashMap::new();
        for (k, (_, set)) in accs.iter().enumerate() {
            if sizes[k] < 3 {
                continue;
            }
            match by_set.get(&set[..]) {
                Some(&gi) => groups[gi].2.push(k),
                None => {
                    by_set.insert(&set[..], groups.len());
                    groups.push((set.clone(), sizes[k], vec![k]));
                }
            }
        }
    }
    let mut alive = vec![true; groups.len()];
    let pair = |groups: &[(Vec<u64>, usize, Vec<usize>)], i: usize, j: usize| {
        let n = union_count(&groups[i].0, &groups[j].0);
        let saved = groups[i].1 + groups[j].1 - n;
        (n <= s_max && saved > 0).then_some((saved, std::cmp::Reverse(n), std::cmp::Reverse(i), std::cmp::Reverse(j)))
    };
    let mut heap = std::collections::BinaryHeap::new();
    for i in 0..groups.len() {
        for j in i + 1..groups.len() {
            heap.extend(pair(&groups, i, j));
        }
    }
    while let Some((_, _, std::cmp::Reverse(i), std::cmp::Reverse(j))) = heap.pop() {
        if !alive[i] || !alive[j] {
            continue;
        }
        let set: Vec<u64> = groups[i].0.iter().zip(&groups[j].0).map(|(x, y)| x | y).collect();
        let n = count(&set);
        let mut members = std::mem::take(&mut groups[i].2);
        members.append(&mut groups[j].2);
        alive[i] = false;
        alive[j] = false;
        groups.push((set, n, members));
        alive.push(true);
        let new = groups.len() - 1;
        for x in 0..new {
            if alive[x] {
                heap.extend(pair(&groups, x, new));
            }
        }
    }
    let mut groups: Vec<_> = groups.into_iter().zip(alive).filter(|(_, a)| *a).map(|(g, _)| g).collect();
    let mut rest: Vec<usize> = (0..accs.len()).filter(|&k| sizes[k] < 3).collect();
    rest.sort_by_key(|&k| std::cmp::Reverse(sizes[k]));
    let mut colless = Vec::new();
    for k in rest {
        let c = &accs[k].1;
        if sizes[k] == 0 {
            colless.push(k);
            continue;
        }
        let mut best: Option<(usize, usize)> = None;
        for (gi, (gs, gn, _)) in groups.iter().enumerate() {
            let added = c.iter().zip(gs).map(|(x, y)| (x & !y).count_ones() as usize).sum::<usize>();
            if gn + added <= s_max.max(sizes[k]) && best.is_none_or(|(_, b)| added < b) {
                best = Some((gi, added));
                if added == 0 {
                    break;
                }
            }
        }
        match best {
            Some((gi, added)) => {
                let g = &mut groups[gi];
                g.0.iter_mut().zip(c).for_each(|(x, y)| *x |= *y);
                g.1 += added;
                g.2.push(k);
            }
            None => groups.push((c.clone(), sizes[k], vec![k])),
        }
    }
    if groups.is_empty() {
        groups.push((zero.clone(), 0, Vec::new()));
    }
    groups[0].2.extend(colless);
    // Backward, for each group: the instructions its constraints need, in order.
    let (mut gcols, mut gcol_off, mut gcode, mut code_off) = (Vec::new(), vec![0u64], Vec::new(), vec![0u64]);
    let mut local = vec![u32::MAX; mw];
    for (gs, _, members) in &groups {
        let cols: Vec<u32> = (0..mw).filter(|&c| gs[c / 64] >> (c % 64) & 1 == 1).map(|c| c as u32).collect();
        for (k, &c) in cols.iter().enumerate() {
            local[c as usize] = k as u32;
        }
        let mut want = vec![false; n];
        for &k in members {
            want[accs[k].0] = true;
        }
        let (mut nb, mut ne) = ([false; NB], [false; NE]);
        let mut keep = Vec::new();
        for i in (0..n).rev() {
            let (o, d, a, b) = ins(i);
            let (wr, rd) = shape(o, a, b)?;
            let need = match wr {
                0 => want[i],
                1 => std::mem::take(&mut nb[d]),
                _ => std::mem::take(&mut ne[d]),
            };
            if need {
                for &(file, r) in rd.iter().flatten() {
                    if file == 1 { nb[r] = true } else { ne[r] = true }
                }
                keep.push(i);
            }
        }
        for &i in keep.iter().rev() {
            let mut w = [code[4 * i], code[4 * i + 1], code[4 * i + 2], code[4 * i + 3]];
            if w[0] == op::B_MAIN {
                w[2] = local[w[2] as usize];
                if w[2] == u32::MAX {
                    return None;
                }
            }
            gcode.extend_from_slice(&w);
        }
        for &c in &cols {
            local[c as usize] = u32::MAX;
        }
        gcols.extend_from_slice(&cols);
        gcol_off.push(gcols.len() as u64);
        code_off.push((gcode.len() / 4) as u64);
    }
    Some((gcols, gcol_off, gcode, code_off))
}

/// The quotient of an AIR whose main trace is a rebuilt BLAKE2s table: a group of constraints at a time, each
/// rebuilding only the columns it reads (p3g_b2_quotient). Its prep and perm are on the device, or have their first
/// rows uploaded for the call. Groups of P3GPU_QUOTIENT_GROUP columns (default 128), narrower if the card runs out.
fn quotient_rebuilt(req: &QuotientRequest<'_>, s: &B2Src, prep: Option<&QSrc>, perm: Option<&QSrc>) -> Option<Vec<u32>> {
    let d = 8;
    let t0 = std::time::Instant::now();
    let g = SlotGuard::take();
    add(&T_WAIT, t0);
    let t0 = std::time::Instant::now();
    let mut uploaded: Vec<*mut u32> = Vec::new();
    let mut on_device = |m: Option<&QSrc>| -> Option<(usize, usize)> {
        let Some(m) = m else { return Some((0, 0)) };
        match &m.host {
            None => Some((m.ptr, m.width)),
            Some(hm) => {
                let p = unsafe { p3g_upload(g.0, hm.as_ptr(), (req.rows * m.width) as u64) };
                (!p.is_null()).then(|| {
                    uploaded.push(p);
                    (p as usize, m.width)
                })
            }
        }
    };
    let srcs = on_device(prep).zip(on_device(perm));
    let free = |uploaded: &[*mut u32]| {
        for &p in uploaded {
            unsafe { p3g_free(g.0, p) };
        }
    };
    let Some(((pp, pw), (qp, qw))) = srcs else {
        free(&uploaded);
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    dump_quotient(req, s, pw, qw);
    let sel: [*const u32; 4] = req.selectors.map(|s| s.as_ptr());
    let mut out = vec![0u32; req.rows * d];
    let mut s_max = std::env::var("P3GPU_QUOTIENT_GROUP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(128);
    let ok = loop {
        let Some((gcols, gcol_off, code, code_off)) = quotient_groups(req.code, req.main_width, s_max) else {
            break false;
        };
        let jit = jit_kernels(&code, &code_off);
        let rc = unsafe {
            p3g_b2_quotient(
                g.0, s, (gcol_off.len() - 1) as u32, gcols.as_ptr(), gcol_off.as_ptr(), code.as_ptr(),
                code_off.as_ptr(), req.base_consts.as_ptr(), req.base_consts.len() as u64, req.ext_consts.as_ptr(),
                (req.ext_consts.len() / d) as u64, req.rows as u64, req.next_step as u64, pp as *const u32,
                pw as u64, qp as *const u32, qw as u64, sel.as_ptr(), word(F::from_u32(3)), out.as_mut_ptr(),
                jit.as_ref().map_or(std::ptr::null(), |j| j.as_ptr() as *const *mut core::ffi::c_void),
            )
        };
        if std::env::var_os("P3GPU_STATS").is_some() {
            eprintln!(
                "quotient by groups of at most {s_max} columns: {} groups, {} instructions (one program: {}){}",
                gcol_off.len() - 1, code.len() / 4, req.code.len() / 4, if rc != 0 { ", failed" } else { "" }
            );
        }
        if rc == 0 {
            break true;
        }
        if s_max <= 16 {
            break false;
        }
        s_max = if s_max > 64 { s_max - 32 } else { s_max / 2 };
    };
    free(&uploaded);
    drop(g);
    if !ok {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    add(&T_Q, t0);
    Q_CALLS.fetch_add(1, Ordering::SeqCst);
    Some(out)
}

// Field helpers for compiled quotient programs: the same arithmetic as csrc/p3gpu.cu's on a GPU (mmul, madd, msub,
// bitrev, ext_mul with x^8 = w), and the extension steps of its quotient interpreter.
const JIT_PRELUDE: &str = r#"typedef unsigned int u32;
typedef unsigned long long u64;
#define P 0x7f000001u
#define MU 0x81000001u
__device__ __forceinline__ u32 mmul(u32 a, u32 b) {
    u32 lo = a * b, hi = __umulhi(a, b);
    u32 m = __umulhi(lo * MU, P);
    u32 r = hi - m;
    return min(r, r + P);
}
__device__ __forceinline__ u32 madd(u32 a, u32 b) { u32 s = a + b; return min(s, s - P); }
__device__ __forceinline__ u32 msub(u32 a, u32 b) { u32 d = a - b; return min(d, d + P); }
__device__ __forceinline__ u64 bitrev(u64 x, unsigned bits) { return bits ? __brevll(x) >> (64 - bits) : 0; }
__device__ __forceinline__ void emul(u32* c, const u32* a, const u32* b, u32 w) {
    u32 t[8];
    for (int k = 0; k < 8; k++) t[k] = 0;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) {
            u32 p = mmul(a[i], b[j]);
            if (i + j < 8) t[i + j] = madd(t[i + j], p);
            else t[i + j - 8] = madd(t[i + j - 8], mmul(p, w));
        }
    for (int k = 0; k < 8; k++) c[k] = t[k];
}
__device__ __forceinline__ void eload(u32* e, const u32* p) { for (int j = 0; j < 8; j++) e[j] = p[j]; }
__device__ __forceinline__ void efromb(u32* e, u32 v) { e[0] = v; for (int j = 1; j < 8; j++) e[j] = 0; }
__device__ __forceinline__ void eadd(u32* d, const u32* a, const u32* b) { for (int j = 0; j < 8; j++) d[j] = madd(a[j], b[j]); }
__device__ __forceinline__ void esub(u32* d, const u32* a, const u32* b) { for (int j = 0; j < 8; j++) d[j] = msub(a[j], b[j]); }
__device__ __forceinline__ void eneg(u32* d, const u32* a) { for (int j = 0; j < 8; j++) d[j] = msub(0u, a[j]); }
__device__ __forceinline__ void bacc(u32* acc, const u32* c, u32 v) { for (int j = 0; j < 8; j++) acc[j] = madd(acc[j], mmul(c[j], v)); }
__device__ __forceinline__ void eacc(u32* acc, const u32* c, const u32* e, u32 w) {
    u32 t[8];
    emul(t, c, e, w);
    for (int j = 0; j < 8; j++) acc[j] = madd(acc[j], t[j]);
}
"#;

/// The quotient's group programs (quotient_groups) as CUDA C, one source a group with its kernel q0, for
/// p3g_jit_build: the interpreter's arithmetic with main laid out column by column in a chunk of rows, registers as
/// variables.
fn jit_sources(code: &[u32], code_off: &[u64]) -> Option<Vec<String>> {
    use p3_batch_stark::gpu_hook::op;
    use std::fmt::Write;
    let mut all = Vec::new();
    for g in 0..code_off.len() - 1 {
        let mut s = String::from(JIT_PRELUDE);
        let ins = &code[code_off[g] as usize * 4..code_off[g + 1] as usize * 4];
        let (mut nb, mut ne) = (0usize, 0usize);
        let mut body = String::new();
        for c in ins.chunks_exact(4) {
            let (o, d, x, y) = (c[0], c[1] as usize, c[2] as usize, c[3] as usize);
            let row = if y != 0 { "rn" } else { "rc" };
            let (bregs, eregs): (&[usize], &[usize]) = match o {
                op::B_MAIN | op::B_PREP | op::B_CONST | op::B_FIRST | op::B_LAST | op::B_TRANS => (&[d], &[]),
                op::B_ADD | op::B_SUB | op::B_MUL => (&[d, x, y], &[]),
                op::B_NEG => (&[d, x], &[]),
                op::E_PERM | op::E_CONST => (&[], &[d]),
                op::E_FROM_B => (&[x], &[d]),
                op::E_ADD | op::E_SUB | op::E_MUL => (&[], &[d, x, y]),
                op::E_NEG => (&[], &[d, x]),
                op::B_ACC => (&[x], &[]),
                op::E_ACC => (&[], &[x]),
                _ => return None,
            };
            nb = bregs.iter().fold(nb, |m, &r| m.max(r + 1));
            ne = eregs.iter().fold(ne, |m, &r| m.max(r + 1));
            let _ = match o {
                op::B_MAIN => writeln!(body, "b{d} = m[{x}ull * mp + t{}];", if y != 0 { " + nx" } else { "" }),
                op::B_PREP => writeln!(body, "b{d} = prep[{row} * pw + {x}ull];"),
                op::B_CONST => writeln!(body, "b{d} = bc[{x}];"),
                op::B_FIRST => writeln!(body, "b{d} = s0[q];"),
                op::B_LAST => writeln!(body, "b{d} = s1[q];"),
                op::B_TRANS => writeln!(body, "b{d} = s2[q];"),
                op::B_ADD => writeln!(body, "b{d} = madd(b{x}, b{y});"),
                op::B_SUB => writeln!(body, "b{d} = msub(b{x}, b{y});"),
                op::B_MUL => writeln!(body, "b{d} = mmul(b{x}, b{y});"),
                op::B_NEG => writeln!(body, "b{d} = msub(0u, b{x});"),
                op::E_PERM => writeln!(body, "eload(e{d}, perm + {row} * permw + {}ull);", x * 8),
                op::E_CONST => writeln!(body, "eload(e{d}, ec + {}ull);", x * 8),
                op::E_FROM_B => writeln!(body, "efromb(e{d}, b{x});"),
                op::E_ADD => writeln!(body, "eadd(e{d}, e{x}, e{y});"),
                op::E_SUB => writeln!(body, "esub(e{d}, e{x}, e{y});"),
                op::E_MUL => writeln!(body, "emul(e{d}, e{x}, e{y}, w);"),
                op::E_NEG => writeln!(body, "eneg(e{d}, e{x});"),
                op::B_ACC => writeln!(body, "bacc(acc, ec + {}ull, b{x});", y * 8),
                _ => writeln!(body, "eacc(acc, ec + {}ull, e{x}, w);", y * 8),
            };
        }
        let _ = writeln!(
            s,
            "extern \"C\" __global__ void __launch_bounds__(128) q0(const u32* __restrict__ m, u64 mp, \
             const u32* __restrict__ prep, u64 pw, const u32* __restrict__ perm, u64 permw, \
             const u32* __restrict__ s0, const u32* __restrict__ s1, const u32* __restrict__ s2, \
             const u32* __restrict__ s3, const u32* __restrict__ bc, const u32* __restrict__ ec, u32 w, \
             u32* __restrict__ out, u64 r0, u64 n, u64 nx, u64 rows, unsigned lr) {{\n\
             u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;\nif (t >= n) return;\nu64 q = t + r0;\n\
             u64 rc = bitrev(q, lr), rn = bitrev((q + nx) & (rows - 1), lr);\n(void)rc; (void)rn;\n\
             u32 acc[8] = {{0, 0, 0, 0, 0, 0, 0, 0}};"
        );
        for r in 0..nb {
            let _ = writeln!(s, "u32 b{r} = 0;");
        }
        for r in 0..ne {
            let _ = writeln!(s, "u32 e{r}[8];");
        }
        s.push_str(&body);
        s.push_str("u32 inv = s3[q];\nfor (int j = 0; j < 8; j++) out[q * 8 + j] = madd(out[q * 8 + j], mmul(acc[j], inv));\n}\n");
        all.push(s);
    }
    Some(all)
}

/// The kernels for a quotient's group programs: compiled once, on every core (P3GPU_QUOTIENT_JIT=0 turns this off),
/// and kept, in this process and as cubins under P3GPU_JIT_CACHE (default: a folder in the temp directory). None: use
/// the interpreter.
fn jit_kernels(code: &[u32], code_off: &[u64]) -> Option<Vec<usize>> {
    static KEPT: Mutex<Option<std::collections::HashMap<u64, Vec<usize>>>> = Mutex::new(None);
    if std::env::var("P3GPU_QUOTIENT_JIT").is_ok_and(|v| v == "0") {
        return None;
    }
    let srcs = jit_sources(code, code_off)?;
    let fnv = |s: &str| s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    let keys: Vec<u64> = srcs.iter().map(|s| fnv(s)).collect();
    let key = keys.iter().fold(0u64, |h, &k| h.rotate_left(7) ^ k);
    let mut kept = KEPT.lock().unwrap();
    let kept = kept.get_or_insert_with(Default::default);
    if let Some(k) = kept.get(&key) {
        return Some(k.clone());
    }
    let dir = std::env::var_os("P3GPU_JIT_CACHE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("pq-gpu-prover-jit"));
    let _ = std::fs::create_dir_all(&dir);
    init();
    let n = srcs.len();
    let fns: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
    let (failed, compiled, next) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let t = std::time::Instant::now();
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(n);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= n {
                    break;
                }
                let cache = std::ffi::CString::new(dir.join(format!("{:016x}.cubin", keys[g])).to_string_lossy().as_bytes());
                let (Ok(cache), Ok(src)) = (cache, std::ffi::CString::new(srcs[g].as_str())) else {
                    failed.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let (mut f, mut secs) = (std::ptr::null_mut(), 0.0);
                if unsafe { p3g_jit_build(src.as_ptr(), 1, cache.as_ptr(), &mut f, &mut secs) } != 0 {
                    failed.fetch_add(1, Ordering::Relaxed);
                } else {
                    fns[g].store(f as usize, Ordering::Relaxed);
                    if secs > 0.0 {
                        compiled.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let (failed, compiled) = (failed.into_inner(), compiled.into_inner());
    if std::env::var_os("P3GPU_STATS").is_some() {
        if failed != 0 {
            eprintln!("pq-gpu-prover: {failed} of the quotient's {n} programs did not compile; the interpreter runs them");
        } else {
            eprintln!(
                "pq-gpu-prover: the quotient's {n} programs: {compiled} compiled, {} loaded, in {:.1} s on {threads} threads",
                n - compiled,
                t.elapsed().as_secs_f64()
            );
        }
    }
    if failed != 0 {
        return None;
    }
    let fns: Vec<usize> = fns.into_iter().map(|f| f.into_inner()).collect();
    kept.insert(key, fns.clone());
    Some(fns)
}

/// With P3GPU_DUMP_QUOTIENT=<file>, the first quotient over a rebuilt table is saved there for replay_b2_quotient:
/// the shapes, the program and its constants, with no trace data.
fn dump_quotient(req: &QuotientRequest<'_>, s: &B2Src, pw: usize, qw: usize) {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(path) = std::env::var_os("P3GPU_DUMP_QUOTIENT") else { return };
    if DONE.swap(true, Ordering::SeqCst) {
        return;
    }
    let head = [
        req.rows, req.next_step, req.main_width, pw, qw, s.n_ops as usize, s.h as usize, s.added_bits as usize,
        req.code.len(), req.base_consts.len(), req.ext_consts.len(),
    ];
    let mut w: Vec<u32> = head.iter().flat_map(|&x| [x as u32, (x as u64 >> 32) as u32]).collect();
    w.extend_from_slice(req.code);
    w.extend_from_slice(req.base_consts);
    w.extend_from_slice(req.ext_consts);
    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    match std::fs::write(&path, bytes) {
        Ok(()) => eprintln!("pq-gpu-prover: quotient saved to {}", path.to_string_lossy()),
        Err(e) => eprintln!("pq-gpu-prover: could not save the quotient: {e}"),
    }
}

/// Replays a quotient saved with P3GPU_DUMP_QUOTIENT on random data of the same shapes (the BLAKE2s table of random
/// compressions, random prep, perm and selectors), in column groups of at most `s_max` columns. Returns its seconds,
/// None if it failed; under P3GPU_STATS the C side prints how they split. Data values do not change the work.
pub fn replay_b2_quotient(path: &str, s_max: usize) -> Option<f64> {
    init();
    let b = std::fs::read(path).ok()?;
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let u = |i: usize| w[2 * i] as usize | (w[2 * i + 1] as usize) << 32;
    let (rows, next, mw, pw, qw, n_ops, h, added) = (u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7));
    let (nc, nb, ne) = (u(8), u(9), u(10));
    let code = &w[22..22 + nc];
    let bconst = &w[22 + nc..22 + nc + nb];
    let econst = &w[22 + nc + nb..22 + nc + nb + ne];
    let random = |n: usize, seed: u64, field: bool| -> Vec<u32> {
        let mut v = vec![0u32; n];
        v.par_chunks_mut(1 << 16).enumerate().for_each(|(k, c)| {
            let mut x = seed ^ (k as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for y in c {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *y = if field { (x % 0x7f00_0001) as u32 } else { x as u32 };
            }
        });
        v
    };
    let inputs = random(n_ops * 28, 1, false);
    let prep = random(rows * pw, 2, true);
    let perm = random(rows * qw, 3, true);
    let sels: Vec<Vec<u32>> = (0..4).map(|i| random(rows, 4 + i, true)).collect();
    let (gcols, gcol_off, gcode, code_off) = quotient_groups(code, mw, s_max)?;
    let g = SlotGuard::take();
    let din = unsafe { p3g_upload(g.0, inputs.as_ptr(), inputs.len() as u64) };
    let dp = unsafe { p3g_upload(g.0, prep.as_ptr(), prep.len() as u64) };
    let dq = unsafe { p3g_upload(g.0, perm.as_ptr(), perm.len() as u64) };
    let log_h = h.trailing_zeros() as usize;
    let src = B2Src {
        din,
        n_ops: n_ops as u64,
        h: h as u64,
        added_bits: added as u32,
        shift: word(<F as p3_field::Field>::GENERATOR),
        g_small: word(<F as p3_field::TwoAdicField>::two_adic_generator(log_h)),
        g_big: word(<F as p3_field::TwoAdicField>::two_adic_generator(log_h + added)),
        one: word(F::ONE),
        r2: mont_r2(),
    };
    let sel: Vec<*const u32> = sels.iter().map(|s| s.as_ptr()).collect();
    let mut out = vec![0u32; rows * 8];
    let jit = jit_kernels(&gcode, &code_off);
    let t = std::time::Instant::now();
    let rc = if din.is_null() || dp.is_null() || dq.is_null() {
        1
    } else {
        unsafe {
            p3g_b2_quotient(
                g.0, &src, (gcol_off.len() - 1) as u32, gcols.as_ptr(), gcol_off.as_ptr(), gcode.as_ptr(),
                code_off.as_ptr(), bconst.as_ptr(), nb as u64, econst.as_ptr(), (ne / 8) as u64, rows as u64,
                next as u64, dp, pw as u64, dq, qw as u64, sel.as_ptr(), word(F::from_u32(3)), out.as_mut_ptr(),
                jit.as_ref().map_or(std::ptr::null(), |j| j.as_ptr() as *const *mut core::ffi::c_void),
            )
        }
    };
    let secs = t.elapsed().as_secs_f64();
    for p in [din, dp, dq] {
        if !p.is_null() {
            unsafe { p3g_free(g.0, p) };
        }
    }
    // the same for any grouping, compiled or not
    let digest = out.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x0100_0000_01b3));
    eprintln!(
        "replayed quotient: 2^{} rows, groups of at most {s_max} columns: {} groups, {} instructions (one program: {}), \
         result {digest:016x}",
        rows.trailing_zeros(), gcol_off.len() - 1, gcode.len() / 4, nc / 4
    );
    (rc == 0).then_some(secs)
}

/// The quotient of an AIR with a matrix kept in host memory: rows streamed through the card (quotient_streamed),
/// from host memory; a matrix on the device has its first rows copied back for the call.
fn quotient_hosted(req: &QuotientRequest<'_>, main: &QSrc, prep: Option<&QSrc>, perm: Option<&QSrc>) -> Option<Vec<u32>> {
    let host_of = |m: &QSrc| -> Option<std::sync::Arc<Vec<u32>>> {
        if let Some(hm) = &m.host {
            return Some(hm.clone());
        }
        let n = req.rows * m.width;
        let mut v = Vec::<u32>::with_capacity(n);
        // Every word is written by copy_out (or the vector is dropped).
        unsafe { v.set_len(n) };
        let g = SlotGuard::take();
        let mut buf: *const u32 = std::ptr::null();
        let rc = unsafe { p3g_download(g.0, m.ptr as *const u32, n as u64, &mut buf) };
        if rc != 0 || buf.is_null() {
            return None;
        }
        copy_out(buf, &mut v);
        Some(std::sync::Arc::new(v))
    };
    struct Rows {
        parts: [Option<(std::sync::Arc<Vec<u32>>, usize)>; 3],
        rows: usize,
    }
    impl p3_batch_stark::gpu_hook::RowSource for Rows {
        fn rows(&self, part: usize, r0: usize, n: usize, out: &mut [u32]) {
            let Some((m, w)) = &self.parts[part] else { return };
            let bits = self.rows.trailing_zeros();
            for k in 0..n {
                // row r of the quotient domain is row bitrev(r) of the LDE
                let r = (r0 + k) % self.rows;
                let src = if bits == 0 { 0 } else { r.reverse_bits() >> (usize::BITS - bits) };
                out[k * w..(k + 1) * w].copy_from_slice(&m[src * w..(src + 1) * w]);
            }
        }
    }
    let part = |m: Option<&QSrc>| -> Option<Option<(std::sync::Arc<Vec<u32>>, usize)>> {
        match m {
            None => Some(None),
            Some(m) => Some(Some((host_of(m)?, m.width))),
        }
    };
    let src = Rows { parts: [part(Some(main))?, part(prep)?, part(perm)?], rows: req.rows };
    let req2 = QuotientRequest {
        prep_width: prep.map_or(0, |m| m.width),
        perm_width: perm.map_or(0, |m| m.width),
        perm_height: req.rows,
        data_rows: 0,
        main: &[],
        prep: &[],
        perm: &[],
        device: None,
        stream: Some(&src),
        ..*req
    };
    quotient_streamed(&req2, &src)
}

static DEVICE_HOOKS: p3_merkle_tree::device::DeviceHooks = p3_merkle_tree::device::DeviceHooks {
    commit: dev_commit,
    rows: dev_rows,
    siblings: dev_siblings,
    download: dev_download,
    lend: mat_host,
    free: dev_free,
};

static OPEN_HOOKS: p3_fri::gpu_hook::OpenHooks =
    p3_fri::gpu_hook::OpenHooks { dims: dev_dims, bary: dev_bary, reduce: dev_reduce };

/// Keep each proof's LDEs on the device from commit to opening: committed there, the quotient computed from
/// them there, opened there; only digests, opened rows and the reduced openings come back. Commits that do not
/// fit (P3GPU_RESIDENT_GB) run on the CPU, which gives the same proof.
/// Frees what a device commit handed back on another thread, off the prover's path.
fn release_later(what: Box<dyn std::any::Any + Send>) {
    std::thread::spawn(move || drop(what));
}

pub fn enable_resident() {
    init();
    limit_registers();
    if let Some(gb) = std::env::var("P3GPU_RESIDENT_GB").ok().and_then(|v| v.parse::<usize>().ok()) {
        RESIDENT_MAX.store(gb << 30, Ordering::SeqCst);
    }
    set_lde_hook(None);
    // Trees built on the host (FRI's commit phase) through the kernels too, for proofs on the device.
    set_tree_hook(Some(tree_hook));
    set_quotient_hook(Some(quotient_hook));
    p3_merkle_tree::device::set_device_hooks(Some(&DEVICE_HOOKS));
    p3_fri::gpu_hook::set_open_hooks(Some(&OPEN_HOOKS));
    p3_fri::gpu_hook::set_release_hook(Some(release_later));
    p3_batch_stark::gpu_hook::set_commit_quotient_evals(true);
    if let Some(n) = std::env::var("P3GPU_PROOFS").ok().and_then(|v| v.parse::<usize>().ok()) {
        PROOFS_MAX.store(n, Ordering::SeqCst);
    }
    RESIDENT_ON.store(true, Ordering::SeqCst);
}

// ---- whole proofs on the device or on the CPU, never half of each ----

static RESIDENT_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PROOFS_ON_DEVICE: AtomicUsize = AtomicUsize::new(0);
static PROOFS_MAX: AtomicUsize = AtomicUsize::new(6);
static PROOFS_GPU: AtomicUsize = AtomicUsize::new(0);
static PROOFS_CPU: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static NO_DEVICE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run one proof: its commits kept on the device if fewer than P3GPU_PROOFS (default 6) proofs are there now,
/// all on the CPU otherwise. A proof that starts on the CPU stays there, so none is split.
pub fn proof_scope<R>(f: impl FnOnce() -> R) -> R {
    if !RESIDENT_ON.load(Ordering::Relaxed) {
        return f();
    }
    let max = PROOFS_MAX.load(Ordering::Relaxed);
    let got = PROOFS_ON_DEVICE
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| (n < max).then_some(n + 1))
        .is_ok();
    let before = NO_DEVICE.with(|c| c.replace(!got));
    if got {
        PROOFS_GPU.fetch_add(1, Ordering::Relaxed);
    } else {
        PROOFS_CPU.fetch_add(1, Ordering::Relaxed);
    }
    struct Restore(bool, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_DEVICE.with(|c| c.set(self.0));
            if self.1 {
                PROOFS_ON_DEVICE.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
    let _r = Restore(before, got);
    f()
}

/// Proofs run on the device and on the CPU (proof_scope).
pub fn proof_counts() -> (usize, usize) {
    (PROOFS_GPU.load(Ordering::Relaxed), PROOFS_CPU.load(Ordering::Relaxed))
}

static CPU_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// With `on`, nothing new goes to the device (matrices already there can still be read back): to time the
/// CPU against the GPU in one process.
pub fn set_cpu_only(on: bool) {
    CPU_ONLY.store(on, Ordering::SeqCst);
}

fn device_allowed() -> bool {
    !CPU_ONLY.load(Ordering::Relaxed) && !NO_DEVICE.with(|c| c.get())
}

/// Width of the block circuit's BLAKE2s table (p3-circuit-prover's Blake2sCompressAir): 1952 round-row columns
/// and 16 bus columns.
pub const BLAKE2S_TABLE_WIDTH: usize = 1968;
/// Rows one compression takes in that table.
pub const BLAKE2S_TABLE_ROWS: usize = 10;

fn mont_r2() -> u32 {
    ((1u128 << 64) % 0x7f00_0001u128) as u32
}

/// The block circuit's BLAKE2s table for these compressions (28 input words each: block, chaining value, t0, t1,
/// f0, f1) at `height` rows, made on the device and copied back: what Blake2sCompressAir::trace_to_matrix gives.
pub fn blake2s_table(inputs: &[[u32; 28]], height: usize) -> Option<Vec<F>> {
    init();
    let g = SlotGuard::take();
    let mut out = vec![F::ZERO; height * BLAKE2S_TABLE_WIDTH];
    let rc = unsafe {
        p3g_blake2s_table(
            g.0, inputs.as_flattened().as_ptr(), inputs.len() as u64, height as u64, 0, word(F::ONE), mont_r2(),
            out.as_mut_ptr().cast::<u32>(),
        )
    };
    (rc == 0).then_some(out)
}

/// The Merkle root a prover commits to for the block circuit's BLAKE2s table of these compressions at `height`
/// rows (TwoAdicFriPcs::commit with the BLAKE2s MMCS at this blowup), with the table built on the device: only
/// the 112-byte inputs cross PCIe, then the extension and the tree run there.
pub fn blake2s_table_commit(inputs: &[[u32; 28]], height: usize, log_blowup: usize) -> Option<[u8; 32]> {
    init();
    let prof = std::env::var_os("P3GPU_PROFILE").is_some();
    let t_start = std::time::Instant::now();
    assert!(height.is_power_of_two());
    let g = SlotGuard::take();
    let one = word(F::ONE);
    let w = BLAKE2S_TABLE_WIDTH;
    let log_h = height.trailing_zeros() as usize;
    let shift = word(<F as p3_field::Field>::GENERATOR);
    let g_small = word(<F as p3_field::TwoAdicField>::two_adic_generator(log_h));
    let g_big = word(<F as p3_field::TwoAdicField>::two_adic_generator(log_h + log_blowup));
    let mut dev: *mut u32 = std::ptr::null_mut();
    // Out of place in column slices (P3GPU_SLICE_COLS, default half the table) where the kernels take this shape;
    // else the table and its LDE in one buffer.
    let slice = std::env::var("P3GPU_SLICE_COLS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(984);
    let sliced = std::env::var_os("P3GPU_TABLE_INPLACE").is_none()
        && unsafe {
            p3g_blake2s_lde(
                g.0, inputs.as_flattened().as_ptr(), inputs.len() as u64, height as u64, log_blowup as u32, shift,
                g_small, g_big, one, mont_r2(), slice, &mut dev,
            )
        } == 0;
    if !sliced {
        let rc = unsafe {
            p3g_blake2s_table(
                g.0, inputs.as_flattened().as_ptr(), inputs.len() as u64, height as u64, log_blowup as u32, one,
                mont_r2(), std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            eprintln!("pq-gpu-prover: building the BLAKE2s table on the device failed");
            return None;
        }
        let rc = unsafe {
            p3g_lde(
                g.0, std::ptr::null(), height as u64, w as u64, log_blowup as u32, shift, g_small, g_big, one,
                std::ptr::null_mut(), 1, &mut dev,
            )
        };
        if rc != 0 || dev.is_null() {
            eprintln!("pq-gpu-prover: the extension of the BLAKE2s table on the device failed");
            return None;
        }
    }
    let big = (height << log_blowup) as u64;
    let n_layers = big.trailing_zeros() + 1;
    let parts = [PartRef { ptr: dev, width: w as u64 }];
    let first: Vec<u32> = (0..n_layers).map(|l| if l == 0 { 0 } else { 1 }).collect();
    let count: Vec<u32> = (0..n_layers).map(|l| u32::from(l == 0)).collect();
    let computed: Vec<u64> = (0..n_layers).map(|l| big >> l).collect();
    let inj: Vec<u64> = (0..n_layers).map(|l| if l == 0 { big } else { 0 }).collect();
    let mut buf: *const u32 = std::ptr::null();
    let mut dev_layers = vec![std::ptr::null_mut::<u32>(); n_layers as usize];
    let rc = unsafe {
        p3g_tree(
            g.0, parts.as_ptr(), first.as_ptr(), count.as_ptr(), computed.as_ptr(), computed.as_ptr(), inj.as_ptr(),
            n_layers, &mut buf, 1, 1, dev_layers.as_mut_ptr(),
        )
    };
    let root = (rc == 0 && !buf.is_null()).then(|| {
        let words = unsafe { std::slice::from_raw_parts(buf, TD) };
        let mut r = [0u8; 32];
        for (k, wd) in words.iter().enumerate() {
            r[4 * k..4 * k + 4].copy_from_slice(&wd.to_le_bytes());
        }
        r
    });
    for d in dev_layers {
        if !d.is_null() {
            unsafe { p3g_free(g.0, d) };
        }
    }
    unsafe { p3g_free(g.0, dev) };
    if prof {
        eprintln!("p3gpu table commit: {:.3} s in all", t_start.elapsed().as_secs_f64());
    }
    root
}

/// The same root as [`blake2s_table_commit`], for tables of any height the card can hold the leaves of: the
/// extension is rebuilt from the inputs in column slices of `slice_cols` (a multiple of 16) and never kept whole,
/// on the card or in host memory (docs/rebuild-on-card.md).
pub fn blake2s_table_rebuild_commit(
    inputs: &[[u32; 28]], height: usize, log_blowup: usize, slice_cols: u32,
) -> Option<[u8; 32]> {
    init();
    assert!(height.is_power_of_two());
    let g = SlotGuard::take();
    let one = word(F::ONE);
    let log_h = height.trailing_zeros() as usize;
    let shift = word(<F as p3_field::Field>::GENERATOR);
    let g_small = word(<F as p3_field::TwoAdicField>::two_adic_generator(log_h));
    let g_big = word(<F as p3_field::TwoAdicField>::two_adic_generator(log_h + log_blowup));
    let din = unsafe { p3g_upload(g.0, inputs.as_flattened().as_ptr(), (inputs.len() * 28) as u64) };
    if din.is_null() {
        eprintln!("pq-gpu-prover: the BLAKE2s table's inputs did not fit on the device");
        return None;
    }
    let src = B2Src {
        din,
        n_ops: inputs.len() as u64,
        h: height as u64,
        added_bits: log_blowup as u32,
        shift,
        g_small,
        g_big,
        one,
        r2: mont_r2(),
    };
    let rc = unsafe { p3g_b2_leaves(g.0, &src, slice_cols) };
    unsafe { p3g_free(g.0, din) };
    if rc != 0 {
        eprintln!("pq-gpu-prover: rebuilding the BLAKE2s table's leaves on the device failed");
        return None;
    }
    // The tree over the leaves just made (layer 0 is taken as given, so no matrix is read).
    let big = (height << log_blowup) as u64;
    let n_layers = big.trailing_zeros() + 1;
    let parts = [PartRef { ptr: std::ptr::null(), width: BLAKE2S_TABLE_WIDTH as u64 }];
    let first: Vec<u32> = (0..n_layers).map(|l| if l == 0 { 0 } else { 1 }).collect();
    let count: Vec<u32> = (0..n_layers).map(|l| u32::from(l == 0)).collect();
    let computed: Vec<u64> = (0..n_layers).map(|l| big >> l).collect();
    let inj: Vec<u64> = (0..n_layers).map(|l| if l == 0 { big } else { 0 }).collect();
    let mut buf: *const u32 = std::ptr::null();
    let mut dev_layers = vec![std::ptr::null_mut::<u32>(); n_layers as usize];
    let rc = unsafe {
        p3g_tree(
            g.0, parts.as_ptr(), first.as_ptr(), count.as_ptr(), computed.as_ptr(), computed.as_ptr(), inj.as_ptr(),
            n_layers, &mut buf, 1, 1, dev_layers.as_mut_ptr(),
        )
    };
    let root = (rc == 0 && !buf.is_null()).then(|| {
        let words = unsafe { std::slice::from_raw_parts(buf, TD) };
        let mut r = [0u8; 32];
        for (k, wd) in words.iter().enumerate() {
            r[4 * k..4 * k + 4].copy_from_slice(&wd.to_le_bytes());
        }
        r
    });
    for d in dev_layers {
        if !d.is_null() {
            unsafe { p3g_free(g.0, d) };
        }
    }
    root
}
