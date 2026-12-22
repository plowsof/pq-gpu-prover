//! A hook for the quotient: another crate (pq-zk/p3-gpu) may compute it, on a GPU, from the constraints
//! compiled here into a small register program. Its result must equal [`crate::prover::quotient_values`]'s
//! exactly; field arithmetic is exact, so the order of evaluation does not matter.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use hashbrown::HashMap;
use p3_air::symbolic::{
    BaseEntry, BaseLeaf, ExtEntry, ExtLeaf, SymbolicExpr, SymbolicExpression, SymbolicExpressionExt, SymbolicVariable,
};
use p3_field::{ExtensionField, Field};
use p3_lookup::Lookup;

/// Instructions, four words each: op, destination register, two operands.
pub mod op {
    /// base register = main trace column a, row (b = 0: this row, 1: next row)
    pub const B_MAIN: u32 = 0;
    /// base register = preprocessed column a, row b as for B_MAIN
    pub const B_PREP: u32 = 1;
    /// base register = base constant a
    pub const B_CONST: u32 = 2;
    pub const B_FIRST: u32 = 3;
    pub const B_LAST: u32 = 4;
    pub const B_TRANS: u32 = 5;
    pub const B_ADD: u32 = 6;
    pub const B_SUB: u32 = 7;
    pub const B_MUL: u32 = 8;
    pub const B_NEG: u32 = 9;
    /// extension register = permutation column a (base columns a*D .. a*D+D), row b
    pub const E_PERM: u32 = 10;
    /// extension register = extension constant a
    pub const E_CONST: u32 = 11;
    /// extension register = base register a
    pub const E_FROM_B: u32 = 12;
    pub const E_ADD: u32 = 13;
    pub const E_SUB: u32 = 14;
    pub const E_MUL: u32 = 15;
    pub const E_NEG: u32 = 16;
    /// accumulator += extension constant b * base register a
    pub const B_ACC: u32 = 17;
    /// accumulator += extension constant b * extension register a
    pub const E_ACC: u32 = 18;
}

/// The quotient of one AIR, compiled: `code` and constants, everything else as 32-bit words.
pub struct QuotientRequest<'a> {
    /// `core::any::type_name` of the base field and of the challenge field
    pub field: &'static str,
    pub challenge: &'static str,
    /// extension degree D: extension values are D words, basis coefficients in order
    pub ext_degree: usize,
    pub code: &'a [u32],
    pub base_regs: u32,
    pub ext_regs: u32,
    pub base_consts: &'a [u32],
    pub ext_consts: &'a [u32],
    /// points of the quotient domain; the next row of row i is row (i + next_step) % rows
    pub rows: usize,
    pub next_step: usize,
    /// rows held in `main` and `prep` (and in `perm` when it is chunked with them); 0 means `rows`. With more, the
    /// request is a piece of the quotient domain followed by the next rows of its last rows, and the next row of
    /// row i is row i + next_step.
    pub data_rows: usize,
    /// row-major, `rows` rows (`data_rows` when set)
    pub main: &'a [u32],
    pub main_width: usize,
    pub prep: &'a [u32],
    pub prep_width: usize,
    /// row-major, `perm_height` rows of `perm_width` base columns; row index taken modulo the height
    pub perm: &'a [u32],
    pub perm_width: usize,
    pub perm_height: usize,
    /// is_first_row, is_last_row, is_transition, inv_vanishing: at least `rows` values each
    pub selectors: [&'a [u32]; 4],
    /// Added: the traces as matrices kept on a device, `(handle, matrix)` each, in place of `main`, `prep` and
    /// `perm` (left empty). Each is a bit-reversed LDE on the coset the quotient domain is a prefix of: row r
    /// of the quotient domain is row bitrev(r) of its first `rows` rows. Widths come from the device.
    pub device: Option<DeviceSources>,
    /// Added: the traces too big to copy out whole, as a source of rows in place of `main`, `prep` and `perm`
    /// (left empty): the hook takes the rows it needs, piece by piece, and returns the whole quotient. Set only
    /// with set_quotient_rows.
    pub stream: Option<&'a dyn RowSource>,
}

/// Rows of the traces on the quotient domain, for a hook that copies them out itself (QuotientRequest::stream).
pub trait RowSource: Sync {
    /// Rows r0 .. r0 + n of `part` (0: main, 1: preprocessed, 2: permutation), row-major, into `out`; row indices
    /// wrap around the matrix's height.
    fn rows(&self, part: usize, r0: usize, n: usize, out: &mut [u32]);
}

#[derive(Clone, Copy, Debug)]
pub struct DeviceSources {
    pub main: (u64, usize),
    pub prep: Option<(u64, usize)>,
    pub perm: Option<(u64, usize)>,
}

static QUOTIENT_EVALS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// With `on`, a non-hiding PCS commits the quotient chunks with `commit`, which computes their LDEs (on a
/// device when it can), in place of `get_quotient_ldes` then `commit_ldes`: the same commitment.
pub fn set_commit_quotient_evals(on: bool) {
    QUOTIENT_EVALS.store(on, Ordering::SeqCst);
}

pub(crate) fn commit_quotient_evals() -> bool {
    QUOTIENT_EVALS.load(Ordering::SeqCst)
}

static MAX_WORDS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The most words of traces (main, preprocessed and permutation, on the quotient domain) the hook takes: bigger
/// quotients stay on the CPU without first being copied out for the hook.
pub fn set_max_words(words: usize) {
    MAX_WORDS.store(words, Ordering::SeqCst);
}

pub(crate) fn max_words() -> usize {
    MAX_WORDS.load(Ordering::SeqCst)
}

static ROWS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// With `on`, quotients bigger than set_max_words allows go to the hook in pieces of rows; otherwise they stay on
/// the CPU.
pub fn set_quotient_rows(on: bool) {
    ROWS.store(on, Ordering::SeqCst);
}

pub(crate) fn quotient_rows() -> bool {
    ROWS.load(Ordering::SeqCst)
}

static SPLIT: AtomicUsize = AtomicUsize::new(0);

/// A streamed quotient's rows the hook takes, the last ones; the CPU computes the others at the same time. Unset
/// (the default): all of them.
pub type QuotientSplit = fn(usize) -> usize;

pub fn set_quotient_split(f: Option<QuotientSplit>) {
    SPLIT.store(f.map_or(0, |f| f as usize), Ordering::SeqCst);
}

pub(crate) fn quotient_split(rows: usize) -> usize {
    match SPLIT.load(Ordering::SeqCst) {
        0 => rows,
        // Only ever stored from a QuotientSplit.
        p => (unsafe { core::mem::transmute::<usize, QuotientSplit>(p) })(rows),
    }
}

/// Returns the quotient, `rows` extension values of D words, or None to leave it to the CPU.
pub type QuotientHook = fn(&QuotientRequest<'_>) -> Option<Vec<u32>>;

static HOOK: AtomicUsize = AtomicUsize::new(0);
static CHECK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static CHECKED: AtomicUsize = AtomicUsize::new(0);

/// With `on`, the CPU computes every quotient too and a difference panics: for tests.
pub fn set_check(on: bool) {
    CHECK.store(on, Ordering::SeqCst);
}

pub fn check() -> bool {
    CHECK.load(Ordering::SeqCst)
}

static CHECK_DEVICE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// With `on`, every quotient computed from traces kept on a device is computed by the CPU too, from the same traces
/// copied back, and a difference panics: for tests.
pub fn set_check_device(on: bool) {
    CHECK_DEVICE.store(on, Ordering::SeqCst);
}

pub fn check_device() -> bool {
    CHECK_DEVICE.load(Ordering::SeqCst)
}

/// How many hook results were compared with the CPU's and found equal.
pub fn checked() -> usize {
    CHECKED.load(Ordering::SeqCst)
}

/// A clock in microseconds, set by the hook's crate (this crate has no std): to time the gathering below.
pub type Clock = fn() -> u64;
static CLOCK: AtomicUsize = AtomicUsize::new(0);
static GATHER_US: AtomicUsize = AtomicUsize::new(0);

pub fn set_clock(c: Option<Clock>) {
    CLOCK.store(c.map_or(0, |f| f as usize), Ordering::SeqCst);
}

pub(crate) fn now() -> u64 {
    match CLOCK.load(Ordering::SeqCst) {
        0 => 0,
        // Only ever stored from a Clock.
        p => {
            let f = unsafe { core::mem::transmute::<usize, Clock>(p) };
            f()
        }
    }
}

pub(crate) fn add_gather(since: u64) {
    GATHER_US.fetch_add((now().saturating_sub(since)) as usize, Ordering::Relaxed);
}

/// Seconds spent copying the traces on the quotient domain into plain rows for the hook (summed over threads).
pub fn gather_seconds() -> f64 {
    GATHER_US.load(Ordering::Relaxed) as f64 / 1e6
}

pub(crate) fn count_checked() {
    CHECKED.fetch_add(1, Ordering::SeqCst);
}

pub fn set_quotient_hook(h: Option<QuotientHook>) {
    HOOK.store(h.map_or(0, |f| f as usize), Ordering::SeqCst);
}

pub fn hook() -> Option<QuotientHook> {
    match HOOK.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a QuotientHook.
        p => Some(unsafe { core::mem::transmute::<usize, QuotientHook>(p) }),
    }
}

static MAX_BASE_REGS: AtomicUsize = AtomicUsize::new(usize::MAX);
static MAX_EXT_REGS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The most registers a quotient program may have for the hook to take it: a bigger one stays on the CPU, and its
/// traces are not copied out for the hook.
pub fn set_max_registers(base: usize, ext: usize) {
    MAX_BASE_REGS.store(base, Ordering::SeqCst);
    MAX_EXT_REGS.store(ext, Ordering::SeqCst);
}

pub(crate) fn registers_fit<F, EF>(prog: &Program<F, EF>) -> bool {
    prog.base_regs as usize <= MAX_BASE_REGS.load(Ordering::SeqCst)
        && prog.ext_regs as usize <= MAX_EXT_REGS.load(Ordering::SeqCst)
}

/// A trace about to be committed. It may be narrower than its table, and then holds the table's last columns, from
/// which a hook can make the others.
pub struct TraceSource<'a> {
    pub values: &'a [u32],
    pub width: usize,
    pub height: usize,
    pub table_width: usize,
    /// No other table of the batch is as tall or taller: its rows alone are the leaves of the commitment's tree.
    pub alone: bool,
}

/// Says whether the device keeps a trace as something smaller and reads none of it from host memory again, given the
/// address of the zeros the prover would copy it into: if so, those zeros are committed as its stand-in, and no copy
/// is made.
pub type TraceStandIn = fn(&TraceSource<'_>, usize) -> bool;
/// Writes the whole table of a trace that holds only its last columns; false if it cannot.
pub type TraceExpand = fn(&TraceSource<'_>, &mut [u32]) -> bool;

static STAND_IN: AtomicUsize = AtomicUsize::new(0);
static EXPAND: AtomicUsize = AtomicUsize::new(0);

pub fn set_trace_expand(f: Option<TraceExpand>) {
    EXPAND.store(f.map_or(0, |f| f as usize), Ordering::SeqCst);
}

pub fn trace_expand() -> Option<TraceExpand> {
    match EXPAND.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a TraceExpand.
        p => Some(unsafe { core::mem::transmute::<usize, TraceExpand>(p) }),
    }
}

/// A table's lookups for a trace without the table's first `skipped` columns.
pub(crate) fn lookups_without_first<F: Field>(lookups: &[Lookup<F>], skipped: usize) -> Vec<Lookup<F>> {
    fn shift<F: Field>(e: &SymbolicExpression<F>, by: usize) -> SymbolicExpression<F> {
        let arc = |x: &SymbolicExpression<F>| Arc::new(shift(x, by));
        match e {
            SymbolicExpr::Leaf(BaseLeaf::Variable(v)) if matches!(v.entry, BaseEntry::Main { .. }) => {
                let index = v.index.checked_sub(by).expect("a lookup reads a column the trace does not hold");
                SymbolicExpr::Leaf(BaseLeaf::Variable(SymbolicVariable::new(v.entry, index)))
            }
            SymbolicExpr::Leaf(_) => e.clone(),
            SymbolicExpr::Add { x, y, degree_multiple } => {
                SymbolicExpr::Add { x: arc(x), y: arc(y), degree_multiple: *degree_multiple }
            }
            SymbolicExpr::Sub { x, y, degree_multiple } => {
                SymbolicExpr::Sub { x: arc(x), y: arc(y), degree_multiple: *degree_multiple }
            }
            SymbolicExpr::Mul { x, y, degree_multiple } => {
                SymbolicExpr::Mul { x: arc(x), y: arc(y), degree_multiple: *degree_multiple }
            }
            SymbolicExpr::Neg { x, degree_multiple } => {
                SymbolicExpr::Neg { x: arc(x), degree_multiple: *degree_multiple }
            }
        }
    }
    let all = |es: &[SymbolicExpression<F>]| es.iter().map(|e| shift(e, skipped)).collect::<Vec<_>>();
    lookups
        .iter()
        .map(|l| {
            let mut l = l.clone();
            l.elements = l.elements.iter().map(|t| all(t)).collect();
            l.multiplicities = all(&l.multiplicities);
            l.flags = l.flags.as_ref().map(|f| all(f));
            l
        })
        .collect()
}

pub fn set_trace_stand_in(f: Option<TraceStandIn>) {
    STAND_IN.store(f.map_or(0, |f| f as usize), Ordering::SeqCst);
}

pub fn trace_stand_in() -> Option<TraceStandIn> {
    match STAND_IN.load(Ordering::SeqCst) {
        0 => None,
        // Only ever stored from a TraceStandIn.
        p => Some(unsafe { core::mem::transmute::<usize, TraceStandIn>(p) }),
    }
}

/// Field elements as their 32-bit words (KoalaBear and BabyBear are one u32 in Montgomery form).
pub fn words<F: Field>(v: &[F]) -> Option<&[u32]> {
    (core::mem::size_of::<F>() == 4 && core::mem::align_of::<F>() == 4)
        // Same size and alignment, and every bit pattern stored is a valid u32.
        .then(|| unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u32>(), v.len()) })
}

/// As `words`, to write to.
pub fn words_mut<F: Field>(v: &mut [F]) -> Option<&mut [u32]> {
    (core::mem::size_of::<F>() == 4 && core::mem::align_of::<F>() == 4)
        // As above; the writer puts field elements' words there.
        .then(|| unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u32>(), v.len()) })
}

pub fn word<F: Field>(v: F) -> u32 {
    words(core::slice::from_ref(&v)).map_or(0, |w| w[0])
}

/// A compiled set of constraints. Registers are reused once their last reader has run.
pub struct Program<F, EF> {
    pub code: Vec<u32>,
    pub base_regs: u32,
    pub ext_regs: u32,
    pub base_consts: Vec<F>,
    pub ext_consts: Vec<EF>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    B,
    E,
}

struct Builder<'a, F, EF> {
    // virtual-register code: (op, dst, a, b), dst a fresh virtual register
    ins: Vec<[u32; 4]>,
    kinds: Vec<Kind>,
    base_memo: HashMap<*const SymbolicExpression<F>, u32>,
    ext_memo: HashMap<*const SymbolicExpressionExt<F, EF>, u32>,
    base_consts: Vec<F>,
    ext_consts: Vec<EF>,
    public_values: &'a [F],
    challenges: &'a [EF],
    permutation_values: &'a [EF],
    unsupported: bool,
}

impl<'a, F: Field, EF: ExtensionField<F>> Builder<'a, F, EF> {
    fn emit(&mut self, kind: Kind, op: u32, a: u32, b: u32) -> u32 {
        let dst = self.kinds.len() as u32;
        self.kinds.push(kind);
        self.ins.push([op, dst, a, b]);
        dst
    }

    fn base_const(&mut self, c: F) -> u32 {
        self.base_consts.push(c);
        let i = self.base_consts.len() as u32 - 1;
        self.emit(Kind::B, op::B_CONST, i, 0)
    }

    fn ext_const(&mut self, c: EF) -> u32 {
        self.ext_consts.push(c);
        let i = self.ext_consts.len() as u32 - 1;
        self.emit(Kind::E, op::E_CONST, i, 0)
    }

    fn base(&mut self, root: &SymbolicExpression<F>) -> u32 {
        // Post-order without recursion: deep chains of sums would overflow a thread's stack.
        let mut stack: Vec<(&SymbolicExpression<F>, bool)> = alloc::vec![(root, false)];
        while let Some((e, ready)) = stack.pop() {
            let key = e as *const _;
            if self.base_memo.contains_key(&key) {
                continue;
            }
            let kids: Vec<&SymbolicExpression<F>> = match e {
                SymbolicExpr::Leaf(_) => Vec::new(),
                SymbolicExpr::Add { x, y, .. } | SymbolicExpr::Sub { x, y, .. } | SymbolicExpr::Mul { x, y, .. } => {
                    alloc::vec![&**x, &**y]
                }
                SymbolicExpr::Neg { x, .. } => alloc::vec![&**x],
            };
            if !ready && !kids.is_empty() {
                stack.push((e, true));
                for k in kids {
                    stack.push((k, false));
                }
                continue;
            }
            let r = |s: &Self, k: &SymbolicExpression<F>| s.base_memo[&(k as *const _)];
            let reg = match e {
                SymbolicExpr::Leaf(l) => match l {
                    BaseLeaf::Variable(v) => match v.entry {
                        BaseEntry::Main { offset } => self.emit(Kind::B, op::B_MAIN, v.index as u32, offset as u32),
                        BaseEntry::Preprocessed { offset } => {
                            self.emit(Kind::B, op::B_PREP, v.index as u32, offset as u32)
                        }
                        BaseEntry::Public => match self.public_values.get(v.index) {
                            Some(&p) => self.base_const(p),
                            None => {
                                self.unsupported = true;
                                self.base_const(F::ZERO)
                            }
                        },
                        BaseEntry::Periodic => {
                            self.unsupported = true;
                            self.base_const(F::ZERO)
                        }
                    },
                    BaseLeaf::IsFirstRow => self.emit(Kind::B, op::B_FIRST, 0, 0),
                    BaseLeaf::IsLastRow => self.emit(Kind::B, op::B_LAST, 0, 0),
                    BaseLeaf::IsTransition => self.emit(Kind::B, op::B_TRANS, 0, 0),
                    BaseLeaf::Constant(c) => self.base_const(*c),
                },
                SymbolicExpr::Add { x, y, .. } => {
                    let (a, b) = (r(self, x), r(self, y));
                    self.emit(Kind::B, op::B_ADD, a, b)
                }
                SymbolicExpr::Sub { x, y, .. } => {
                    let (a, b) = (r(self, x), r(self, y));
                    self.emit(Kind::B, op::B_SUB, a, b)
                }
                SymbolicExpr::Mul { x, y, .. } => {
                    let (a, b) = (r(self, x), r(self, y));
                    self.emit(Kind::B, op::B_MUL, a, b)
                }
                SymbolicExpr::Neg { x, .. } => {
                    let a = r(self, x);
                    self.emit(Kind::B, op::B_NEG, a, 0)
                }
            };
            self.base_memo.insert(key, reg);
        }
        self.base_memo[&(root as *const _)]
    }

    fn ext(&mut self, root: &SymbolicExpressionExt<F, EF>) -> u32 {
        let mut stack: Vec<(&SymbolicExpressionExt<F, EF>, bool)> = alloc::vec![(root, false)];
        while let Some((e, ready)) = stack.pop() {
            let key = e as *const _;
            if self.ext_memo.contains_key(&key) {
                continue;
            }
            let kids: Vec<&SymbolicExpressionExt<F, EF>> = match e {
                SymbolicExpr::Leaf(_) => Vec::new(),
                SymbolicExpr::Add { x, y, .. } | SymbolicExpr::Sub { x, y, .. } | SymbolicExpr::Mul { x, y, .. } => {
                    alloc::vec![&**x, &**y]
                }
                SymbolicExpr::Neg { x, .. } => alloc::vec![&**x],
            };
            if !ready && !kids.is_empty() {
                stack.push((e, true));
                for k in kids {
                    stack.push((k, false));
                }
                continue;
            }
            let r = |s: &Self, k: &SymbolicExpressionExt<F, EF>| s.ext_memo[&(k as *const _)];
            let reg = match e {
                SymbolicExpr::Leaf(l) => match l {
                    ExtLeaf::Base(b) => {
                        let br = self.base(b);
                        self.emit(Kind::E, op::E_FROM_B, br, 0)
                    }
                    ExtLeaf::ExtConstant(c) => self.ext_const(*c),
                    ExtLeaf::ExtVariable(v) => match v.entry {
                        ExtEntry::Permutation { offset } => {
                            self.emit(Kind::E, op::E_PERM, v.index as u32, offset as u32)
                        }
                        ExtEntry::Challenge => {
                            let c = self.challenges.get(v.index).copied();
                            self.unsupported |= c.is_none();
                            self.ext_const(c.unwrap_or(EF::ZERO))
                        }
                        ExtEntry::PermutationValue => {
                            let c = self.permutation_values.get(v.index).copied();
                            self.unsupported |= c.is_none();
                            self.ext_const(c.unwrap_or(EF::ZERO))
                        }
                    },
                },
                SymbolicExpr::Add { x, y, .. } => {
                    let (a, b) = (r(self, x), r(self, y));
                    self.emit(Kind::E, op::E_ADD, a, b)
                }
                SymbolicExpr::Sub { x, y, .. } => {
                    let (a, b) = (r(self, x), r(self, y));
                    self.emit(Kind::E, op::E_SUB, a, b)
                }
                SymbolicExpr::Mul { x, y, .. } => {
                    let (a, b) = (r(self, x), r(self, y));
                    self.emit(Kind::E, op::E_MUL, a, b)
                }
                SymbolicExpr::Neg { x, .. } => {
                    let a = r(self, x);
                    self.emit(Kind::E, op::E_NEG, a, 0)
                }
            };
            self.ext_memo.insert(key, reg);
        }
        self.ext_memo[&(root as *const _)]
    }
}

/// Which operands of an instruction are registers (and of which kind).
fn reads(op_: u32) -> [Option<Kind>; 2] {
    use op::*;
    match op_ {
        B_ADD | B_SUB | B_MUL => [Some(Kind::B), Some(Kind::B)],
        B_NEG => [Some(Kind::B), None],
        E_ADD | E_SUB | E_MUL => [Some(Kind::E), Some(Kind::E)],
        E_NEG => [Some(Kind::E), None],
        E_FROM_B | B_ACC => [Some(Kind::B), None],
        E_ACC => [Some(Kind::E), None],
        _ => [None, None],
    }
}

/// Compiles the constraints: each base constraint k weighted by `base_alpha[k]`, each extension constraint k by
/// `ext_alpha[k]`. None if a constraint uses something the program cannot express (periodic columns).
pub fn compile<F: Field, EF: ExtensionField<F>>(
    base: &[SymbolicExpression<F>],
    ext: &[SymbolicExpressionExt<F, EF>],
    base_alpha: &[EF],
    ext_alpha: &[EF],
    public_values: &[F],
    challenges: &[EF],
    permutation_values: &[EF],
) -> Option<Program<F, EF>> {
    let mut b = Builder {
        ins: Vec::new(),
        kinds: Vec::new(),
        base_memo: HashMap::new(),
        ext_memo: HashMap::new(),
        base_consts: Vec::new(),
        ext_consts: Vec::new(),
        public_values,
        challenges,
        permutation_values,
        unsupported: false,
    };
    if base.len() != base_alpha.len() || ext.len() != ext_alpha.len() {
        return None;
    }
    for (c, &a) in base.iter().zip(base_alpha) {
        let r = b.base(c);
        b.ext_consts.push(a);
        let k = b.ext_consts.len() as u32 - 1;
        b.ins.push([op::B_ACC, u32::MAX, r, k]);
    }
    for (c, &a) in ext.iter().zip(ext_alpha) {
        let r = b.ext(c);
        b.ext_consts.push(a);
        let k = b.ext_consts.len() as u32 - 1;
        b.ins.push([op::E_ACC, u32::MAX, r, k]);
    }
    if b.unsupported {
        return None;
    }

    // Register allocation: a virtual register's physical one is free again after its last reader.
    let n = b.kinds.len();
    let mut last = alloc::vec![usize::MAX; n];
    for (i, ins) in b.ins.iter().enumerate() {
        for (slot, k) in reads(ins[0]).iter().enumerate() {
            if k.is_some() {
                last[ins[2 + slot] as usize] = i;
            }
        }
    }
    let mut phys = alloc::vec![u32::MAX; n];
    let (mut free_b, mut free_e): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let (mut nb, mut ne) = (0u32, 0u32);
    let mut code = Vec::with_capacity(b.ins.len() * 4);
    for (i, ins) in b.ins.iter().enumerate() {
        let mut out = *ins;
        let r = reads(ins[0]);
        for slot in 0..2 {
            if r[slot].is_some() {
                out[2 + slot] = phys[ins[2 + slot] as usize];
            }
        }
        // Free operands read for the last time, so the destination may reuse one.
        for slot in 0..2 {
            if let Some(k) = r[slot] {
                let v = ins[2 + slot] as usize;
                if last[v] == i && !(slot == 1 && ins[2] == ins[3]) {
                    match k {
                        Kind::B => free_b.push(phys[v]),
                        Kind::E => free_e.push(phys[v]),
                    }
                }
            }
        }
        if ins[1] != u32::MAX {
            let v = ins[1] as usize;
            if last[v] == usize::MAX {
                // never read: no instruction needed
                continue;
            }
            let p = match b.kinds[v] {
                Kind::B => free_b.pop().unwrap_or_else(|| {
                    nb += 1;
                    nb - 1
                }),
                Kind::E => free_e.pop().unwrap_or_else(|| {
                    ne += 1;
                    ne - 1
                }),
            };
            phys[v] = p;
            out[1] = p;
        } else {
            out[1] = 0;
        }
        code.extend_from_slice(&out);
    }
    Some(Program { code, base_regs: nb, ext_regs: ne, base_consts: b.base_consts, ext_consts: b.ext_consts })
}

/// An extension element's basis coefficients as words.
pub fn ext_words<F: Field, EF: ExtensionField<F>>(v: &[EF]) -> Vec<u32> {
    v.iter().flat_map(|e| e.as_basis_coefficients_slice().iter().map(|&c| word(c))).collect()
}
