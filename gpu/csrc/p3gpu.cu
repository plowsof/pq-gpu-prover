// KoalaBear LDEs, BLAKE2s Merkle trees, the quotient and the openings, for Plonky3's hooks (vendor/).
//
// Built by nvcc for a GPU, or by a C++ compiler for the CPU (build.rs), where each "thread" runs in a
// loop: the CPU build checks the arithmetic against Plonky3 on a machine without a GPU.
//
// Field elements are KoalaBear (p = 2^31 - 2^24 + 1) in Plonky3's Montgomery form, as 32-bit words.

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <thread>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

typedef uint32_t u32;
typedef uint64_t u64;

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda.h>
#include <nvrtc.h>
#include <string>
#include <vector>
#define FN __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
#define CONSTMEM __constant__
#else
#define FN inline
#define DEV inline
#define CONSTMEM static
#endif

// ---- field ----

#define P 0x7f000001u
#define MU 0x81000001u  // P^-1 mod 2^32

FN u32 mred(u64 x) {
    u32 t = (u32)x * MU;
    u64 u = (u64)t * P;
    u32 hi = (u32)((x - u) >> 32);
    return x < u ? hi + P : hi;
}
FN u32 mmul(u32 a, u32 b) {
#if defined(__CUDA_ARCH__) && !defined(MMUL64)
    // The low halves of a b and t P are equal by the choice of t, so only the high halves are needed.
    u32 lo = a * b, hi = __umulhi(a, b);
    u32 m = __umulhi(lo * MU, P);
    u32 r = hi - m;
    return min(r, r + P);  // r wrapped below zero exactly when hi < m
#else
    return mred((u64)a * b);
#endif
}
FN u32 madd(u32 a, u32 b) {
    u32 s = a + b;
#ifdef __CUDA_ARCH__
    return min(s, s - P);  // s - P wraps above s exactly when s < P
#else
    return s >= P ? s - P : s;
#endif
}
FN u32 msub(u32 a, u32 b) {
#ifdef __CUDA_ARCH__
    u32 d = a - b;
    return min(d, d + P);
#else
    return a >= b ? a - b : a + P - b;
#endif
}
#ifdef __CUDACC__
// a w for a fixed w given with wm = w MU mod 2^32: the low half of a w MU is then a wm, one multiply fewer.
__device__ __forceinline__ u32 mmul_pre(u32 a, u32 w, u32 wm) {
    u32 hi = __umulhi(a, w);
    u32 m = __umulhi(a * wm, P);
    u32 r = hi - m;
    return min(r, r + P);
}
#endif
FN u32 mpow(u32 x, u64 e, u32 one) {
    u32 r = one;
    while (e) {
        if (e & 1) r = mmul(r, x);
        x = mmul(x, x);
        e >>= 1;
    }
    return r;
}
FN u64 bitrev(u64 x, unsigned bits) {
#ifdef __CUDA_ARCH__
    return bits ? __brevll(x) >> (64 - bits) : 0;
#endif
    u64 r = 0;
    for (unsigned i = 0; i < bits; i++) r |= ((x >> i) & 1) << (bits - 1 - i);
    return r;
}

// ---- slots: each caller holds one, so calls in different slots run at once ----
//
// A slot has its own stream, error flag, page-locked buffer and timings. The Rust side hands slots out, one
// caller each; nothing here is shared between slots but the device.

#define MAX_SLOTS 32
struct Slot {
#ifdef __CUDACC__
    cudaStream_t s;
    void* stage[2];     // page-locked buffers that big copies to the device go through
    cudaEvent_t staged[2];  // each buffer's last copy, done when this fires
#endif
    int err;
    u32* dev_in;   // set by p3g_blake2s_table: the next p3g_lde reads (and frees) this device input
    u32* dev_big;  // with dev_in: the LDE's buffer, dev_in being its last block (the LDE is then made in place)
    u32* leaves;   // set by p3g_blake2s_lde: the leaf digests of its LDE, which the next p3g_tree takes as layer 0
    u32* pin;
    size_t pin_words;
    u32* qpin;  // page-locked input buffer the caller fills (p3g_qpin): copies from it go straight to the device
    size_t qpin_words;
    double t[16];  // seconds: LDE copy in, kernels, copy out; tree copy in, kernels, copy out; quotient the same;
                   // then column copies: gathering, waiting for a stage buffer to be free, scattering, waiting for a
                   // piece to come back, and the LDE kernels as the device timed them
};
static Slot g_slot[MAX_SLOTS];

#ifdef __CUDACC__
template <class K>
__global__ void run_kernel(K k, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) k(i);
}
template <class K>
static void launch(Slot* c, const K& k, u64 n) {
    if (n == 0) return;
    unsigned threads = 256;
    run_kernel<<<(unsigned)((n + threads - 1) / threads), threads, 0, c->s>>>(k, n);
    if (cudaGetLastError() != cudaSuccess) c->err = 1;
}
// Stream-ordered: cudaMalloc and cudaFree would wait for the whole device, every slot's work included.
static void* dalloc(Slot* c, size_t bytes) {
    void* p = 0;
    if (cudaMallocAsync(&p, bytes ? bytes : 4, c->s) != cudaSuccess) {
        cudaGetLastError();
        c->err = 1;
        return 0;
    }
    return p;
}
static void dfree(Slot* c, void* p) {
    if (p) cudaFreeAsync(p, c->s);
}
static void h2d_direct(Slot* c, void* d, const void* h, size_t b) {
    if (!d || cudaMemcpyAsync(d, h, b, cudaMemcpyHostToDevice, c->s) != cudaSuccess) c->err = 1;
}
// Copies from ordinary (pageable) memory make CUDA bounce through its own small buffer, at about 10 GB/s. Big
// copies here go through two page-locked buffers instead: host threads fill one while the other crosses PCIe.
#define STAGE_BYTES ((size_t)64 << 20)
#define STAGE_THREADS 8
static void par_memcpy(char* dst, const char* src, size_t n) {
    size_t per = (n + STAGE_THREADS - 1) / STAGE_THREADS;
    std::thread th[STAGE_THREADS];
    int k = 0;
    for (size_t off = 0; off < n; off += per, k++) {
        size_t m = n - off < per ? n - off : per;
        th[k] = std::thread([=] { memcpy(dst + off, src + off, m); });
    }
    for (int i = 0; i < k; i++) th[i].join();
}
static void h2d(Slot* c, void* d, const void* h, size_t b) {
    if (!d) { c->err = 1; return; }
    bool locked = c->qpin && (const char*)h >= (const char*)c->qpin && (const char*)h + b <= (const char*)(c->qpin + c->qpin_words);
    if (locked || b < 2 * STAGE_BYTES || getenv("P3GPU_NO_STAGE")) { h2d_direct(c, d, h, b); return; }
    for (int k = 0; k < 2; k++) {
        if (!c->stage[k]) {
            if (cudaMallocHost(&c->stage[k], STAGE_BYTES) != cudaSuccess ||
                cudaEventCreateWithFlags(&c->staged[k], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                c->stage[k] = 0;
                h2d_direct(c, d, h, b);
                return;
            }
            cudaEventRecord(c->staged[k], c->s);
        }
    }
    int k = 0;
    for (size_t off = 0; off < b && !c->err; off += STAGE_BYTES, k ^= 1) {
        size_t n = b - off < STAGE_BYTES ? b - off : STAGE_BYTES;
        if (cudaEventSynchronize(c->staged[k]) != cudaSuccess) { c->err = 1; break; }
        par_memcpy((char*)c->stage[k], (const char*)h + off, n);
        if (cudaMemcpyAsync((char*)d + off, c->stage[k], n, cudaMemcpyHostToDevice, c->s) != cudaSuccess) c->err = 1;
        cudaEventRecord(c->staged[k], c->s);
    }
}
static void d2h(Slot* c, void* h, const void* d, size_t b) {
    if (!d || cudaMemcpyAsync(h, d, b, cudaMemcpyDeviceToHost, c->s) != cudaSuccess) c->err = 1;
}
static void dsync(Slot* c);
// Host threads that gather into (or scatter out of) a stage buffer.
#define COL_THREADS 16
extern "C++" {
template <class Fn>
static void par_for(u64 n, Fn f) {
    u64 per = (n + COL_THREADS - 1) / COL_THREADS;
    std::thread th[COL_THREADS];
    int k = 0;
    for (u64 a = 0; a < n; a += per, k++) {
        u64 b = a + per < n ? a + per : n;
        th[k] = std::thread([=] { f(a, b); });
    }
    for (int i = 0; i < k; i++) th[i].join();
}
}
static bool stages(Slot* c) {
    for (int k = 0; k < 2; k++) {
        if (!c->stage[k]) {
            if (cudaMallocHost(&c->stage[k], STAGE_BYTES) != cudaSuccess ||
                cudaEventCreateWithFlags(&c->staged[k], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                c->stage[k] = 0;
                return false;
            }
            cudaEventRecord(c->staged[k], c->s);
        }
    }
    return true;
}
// Columns c0 .. c0 + cw of a host matrix (pitch words a row) to a device matrix of rows x cw, through the slot's
// two stage buffers: host threads gather rows into one while the other crosses PCIe.
static void h2d_cols(Slot* c, u32* d, const u32* src, u64 rows, u64 pitch, u64 c0, u64 cw) {
    if (!d) { c->err = 1; return; }
    if (!rows || !cw) return;
    if (!stages(c)) {
        if (cudaMemcpy2DAsync(d, cw * 4, src + c0, pitch * 4, cw * 4, rows, cudaMemcpyHostToDevice, c->s) != cudaSuccess)
            c->err = 1;
        return;
    }
    u64 per = STAGE_BYTES / (cw * 4);
    if (!per) per = 1;
    int k = 0;
    for (u64 r0 = 0; r0 < rows && !c->err; r0 += per, k ^= 1) {
        u64 n = rows - r0 < per ? rows - r0 : per;
        double w0 = now_s();
        if (cudaEventSynchronize(c->staged[k]) != cudaSuccess) { c->err = 1; break; }
        double w1 = now_s();
        u32* st = (u32*)c->stage[k];
        if (cw == pitch)
            par_for(n, [=](u64 a, u64 b) { memcpy(st + a * cw, src + (r0 + a) * pitch, (b - a) * cw * 4); });
        else
            par_for(n, [=](u64 a, u64 b) {
                for (u64 r = a; r < b; r++) memcpy(st + r * cw, src + (r0 + r) * pitch + c0, cw * 4);
            });
        c->t[10] += w1 - w0;
        c->t[9] += now_s() - w1;
        if (cudaMemcpyAsync(d + r0 * cw, st, n * cw * 4, cudaMemcpyHostToDevice, c->s) != cudaSuccess) c->err = 1;
        cudaEventRecord(c->staged[k], c->s);
    }
}
#include <immintrin.h>
// One row piece out of a stage buffer with streaming stores, which write whole cache lines without first reading
// them; for pieces of a multiple of 32 bytes, 32-byte aligned (P3GPU_NT=1 picks this, to compare).
__attribute__((target("avx2"))) static void copy_nt(u32* dst, const u32* src, u64 words) {
    for (u64 i = 0; i < words; i += 8)
        _mm256_stream_si256((__m256i*)(dst + i), _mm256_loadu_si256((const __m256i*)(src + i)));
}
static int use_nt() {
    static int v = -1;
    if (v < 0) v = getenv("P3GPU_NT") != 0;
    return v;
}
// A device matrix of rows x cw into columns c0 .. c0 + cw of a host matrix (pitch words a row): the card copies a
// piece into one stage buffer while host threads scatter the piece before out of the other.
static void d2h_cols(Slot* c, u32* dst, u64 pitch, u64 c0, const u32* d, u64 rows, u64 cw) {
    if (!d) { c->err = 1; return; }
    if (!rows || !cw) return;
    if (!stages(c)) {
        if (cudaMemcpy2DAsync(dst + c0, pitch * 4, d, cw * 4, cw * 4, rows, cudaMemcpyDeviceToHost, c->s) != cudaSuccess)
            c->err = 1;
        dsync(c);
        return;
    }
    u64 per = STAGE_BYTES / (cw * 4);
    if (!per) per = 1;
    u64 pieces = (rows + per - 1) / per;
    auto issue = [&](u64 i) {
        u64 r0 = i * per, n = rows - r0 < per ? rows - r0 : per;
        int k = i & 1;
        if (cudaMemcpyAsync(c->stage[k], d + r0 * cw, n * cw * 4, cudaMemcpyDeviceToHost, c->s) != cudaSuccess) c->err = 1;
        cudaEventRecord(c->staged[k], c->s);
    };
    issue(0);
    for (u64 i = 0; i < pieces && !c->err; i++) {
        // the other buffer was scattered in the step before
        if (i + 1 < pieces) issue(i + 1);
        int k = i & 1;
        double w0 = now_s();
        if (cudaEventSynchronize(c->staged[k]) != cudaSuccess) { c->err = 1; break; }
        double w1 = now_s();
        u64 r0 = i * per, n = rows - r0 < per ? rows - r0 : per;
        const u32* st = (const u32*)c->stage[k];
        bool nt = use_nt() && cw % 8 == 0 && pitch % 8 == 0 && c0 % 8 == 0 && ((uintptr_t)dst & 31) == 0;
        if (cw == pitch && !nt)
            par_for(n, [=](u64 a, u64 b) { memcpy(dst + (r0 + a) * pitch, st + a * cw, (b - a) * cw * 4); });
        else if (nt)
            par_for(n, [=](u64 a, u64 b) {
                for (u64 r = a; r < b; r++) copy_nt(dst + (r0 + r) * pitch + c0, st + r * cw, cw);
                _mm_sfence();
            });
        else
            par_for(n, [=](u64 a, u64 b) {
                for (u64 r = a; r < b; r++) memcpy(dst + (r0 + r) * pitch + c0, st + r * cw, cw * 4);
            });
        c->t[12] += w1 - w0;
        c->t[11] += now_s() - w1;
    }
    dsync(c);
}
static void dzero(Slot* c, void* d, size_t b) {
    if (!d || cudaMemsetAsync(d, 0, b, c->s) != cudaSuccess) c->err = 1;
}
static void dsync(Slot* c) {
    if (cudaStreamSynchronize(c->s) != cudaSuccess) c->err = 1;
}
static void* halloc_pinned(size_t b) { void* p = 0; if (cudaMallocHost(&p, b) != cudaSuccess) { cudaGetLastError(); return 0; } return p; }
static void hfree_pinned(void* p) { cudaFreeHost(p); }
static int setup(void) {
    int e = 0;
    // Keep freed memory in the pool for the next allocation instead of handing it back at each sync.
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess) {
        u64 keep = ~0ull;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
    }
    for (int i = 0; i < MAX_SLOTS; i++) e |= cudaStreamCreateWithFlags(&g_slot[i].s, cudaStreamNonBlocking) != cudaSuccess;
    return e;
}
#else
template <class K>
static void launch(Slot*, const K& k, u64 n) {
    for (u64 i = 0; i < n; i++) k(i);
}
static void* dalloc(Slot*, size_t bytes) { return malloc(bytes ? bytes : 4); }
static void dfree(Slot*, void* p) { free(p); }
static void h2d(Slot*, void* d, const void* h, size_t b) { memcpy(d, h, b); }
static void d2h(Slot*, void* h, const void* d, size_t b) { memcpy(h, d, b); }
static void h2d_cols(Slot*, u32* d, const u32* src, u64 rows, u64 pitch, u64 c0, u64 cw) {
    for (u64 r = 0; r < rows; r++) memcpy(d + r * cw, src + r * pitch + c0, cw * 4);
}
static void d2h_cols(Slot*, u32* dst, u64 pitch, u64 c0, const u32* d, u64 rows, u64 cw) {
    for (u64 r = 0; r < rows; r++) memcpy(dst + r * pitch + c0, d + r * cw, cw * 4);
}
static void dzero(Slot*, void* d, size_t b) { memset(d, 0, b); }
static void dsync(Slot*) {}
static void* halloc_pinned(size_t b) { return malloc(b); }
static void hfree_pinned(void* p) { free(p); }
static int setup(void) { return 0; }
#endif

static Slot* slot(u32 i) { return &g_slot[i % MAX_SLOTS]; }

// Results come back into the slot's page-locked buffer (fast to copy into); the caller copies them out of it,
// on many threads, before its next call.
static u32* pinned(Slot* c, size_t words) {
    if (words > c->pin_words) {
        // Locking pages is slow: take 256 MB at least rather than growing a step at a time.
        const size_t first = (size_t)64 << 20;
        if (words < first) words = first;
        if (c->pin) hfree_pinned(c->pin);
        c->pin = (u32*)halloc_pinned(words * 4);
        c->pin_words = c->pin ? words : 0;
        if (!c->pin) c->err = 1;
    }
    return c->pin;
}

// ---- kernels ----

// One DIF butterfly stage of a column-batched NTT: natural order in, bit-reversed out after all stages.
// x is n rows of w columns; m is the half-size of this stage; tw[j] = omega_n^j for j < n/2.
struct DifStageK {
    u32* x;
    const u32* tw;
    u64 w, m, stride;  // stride = n / (2m)
    DEV void operator()(u64 t) const {
        u64 c = t % w, b = t / w;
        u64 k = b % m, i0 = (b / m) * 2 * m + k, i1 = i0 + m;
        u32 a = x[i0 * w + c], bb = x[i1 * w + c];
        x[i0 * w + c] = madd(a, bb);
        x[i1 * w + c] = mmul(msub(a, bb), tw[k * stride]);
    }
};

// Three DIF stages at once (half-sizes m, m/2, m/4): each thread takes the 8 rows b + k*m/4 (k = 0..7) of one
// column, b in a block of 2m rows at offset r < m/4, and does the 12 butterflies of those stages among them.
struct DifStage3K {
    u32* x;
    const u32* tw;
    u64 w, m, n;
    DEV void operator()(u64 t) const {
        u64 c = t % w, g = t / w;
        u64 q = m / 4;
        u64 r = g % q, blk = g / q;
        u64 base = blk * 2 * m + r;
        u32 v[8];
        for (int k = 0; k < 8; k++) v[k] = x[(base + k * q) * w + c];
        u64 s1 = n / (2 * m), s2 = n / m, s3 = 2 * n / m;
        for (int k = 0; k < 4; k++) {
            u32 a = v[k], b = v[k + 4];
            v[k] = madd(a, b);
            v[k + 4] = mmul(msub(a, b), tw[(r + k * q) * s1]);
        }
        for (int h = 0; h < 8; h += 4)
            for (int k = 0; k < 2; k++) {
                u32 a = v[h + k], b = v[h + k + 2];
                v[h + k] = madd(a, b);
                v[h + k + 2] = mmul(msub(a, b), tw[(r + k * q) * s2]);
            }
        for (int k = 0; k < 8; k += 2) {
            u32 a = v[k], b = v[k + 1];
            v[k] = madd(a, b);
            v[k + 1] = mmul(msub(a, b), tw[r * s3]);
        }
        for (int k = 0; k < 8; k++) x[(base + k * q) * w + c] = v[k];
    }
};

// After the inverse NTT (bit-reversed): coefficient i = bitrev(p) times shift^i / h, to natural order.
struct ScaleK {
    const u32* x;
    u32* out;
    const u32* scale;  // scale[i] = shift^i / h
    u64 w;
    unsigned log_h;
    DEV void operator()(u64 t) const {
        u64 c = t % w, p = t / w;
        u64 i = bitrev(p, log_h);
        out[i * w + c] = mmul(x[p * w + c], scale[i]);
    }
};

// BLAKE2s-256 (RFC 7693; unkeyed, no salt or personalization), as Plonky3's SerializingHasher<Blake2sHash> and
// CompressionFunctionFromHasher<Blake2sHash, 2, 32> use it: a row is the little-endian bytes of its words (Montgomery
// form), its matrices' rows side by side; a node is the hash of its two children's 64 bytes. Digests are 32 bytes,
// eight little-endian words.
#define TD 8  // words in a tree digest

#define B2_IV_INIT                                                                                                \
    {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u}
#define B2_SIGMA_INIT                                                                                             \
    {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}, \
     {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8}, \
     {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9}, \
     {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10}, \
     {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}}
CONSTMEM u32 B2_IV[8] = B2_IV_INIT;
CONSTMEM unsigned char B2_SIGMA[10][16] = B2_SIGMA_INIT;
#ifdef __CUDACC__
// Host code cannot read constant memory: copies for it (b2_image on the host, p3g_b2_table_rows).
static const u32 B2_IV_HOST[8] = B2_IV_INIT;
static const unsigned char B2_SIGMA_HOST[10][16] = B2_SIGMA_INIT;
#endif

FN u32 rotr32(u32 x, int n) { return (x >> n) | (x << (32 - n)); }

#define B2G(a, b, c, d, x, y)          \
    v[a] = v[a] + v[b] + (x);          \
    v[d] = rotr32(v[d] ^ v[a], 16);    \
    v[c] = v[c] + v[d];                \
    v[b] = rotr32(v[b] ^ v[c], 12);    \
    v[a] = v[a] + v[b] + (y);          \
    v[d] = rotr32(v[d] ^ v[a], 8);     \
    v[c] = v[c] + v[d];                \
    v[b] = rotr32(v[b] ^ v[c], 7);

// One compression of the 16-word block m; t is the byte count so far including this block.
DEV void b2_compress(u32* h, const u32* m, u64 t, bool last) {
    u32 v[16];
    for (int i = 0; i < 8; i++) {
        v[i] = h[i];
        v[i + 8] = B2_IV[i];
    }
    v[12] ^= (u32)t;
    v[13] ^= (u32)(t >> 32);
    if (last) v[14] = ~v[14];
    // The schedule as compile-time constants: with the loop unrolled the block stays in registers.
    constexpr unsigned char S[10][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int r = 0; r < 10; r++) {
        const unsigned char* s = S[r];
        B2G(0, 4, 8, 12, m[s[0]], m[s[1]]);
        B2G(1, 5, 9, 13, m[s[2]], m[s[3]]);
        B2G(2, 6, 10, 14, m[s[4]], m[s[5]]);
        B2G(3, 7, 11, 15, m[s[6]], m[s[7]]);
        B2G(0, 5, 10, 15, m[s[8]], m[s[9]]);
        B2G(1, 6, 11, 12, m[s[10]], m[s[11]]);
        B2G(2, 7, 8, 13, m[s[12]], m[s[13]]);
        B2G(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

DEV void b2_init(u32* h) {
    for (int i = 0; i < 8; i++) h[i] = B2_IV[i];
    h[0] ^= 0x01010020u;  // digest 32 bytes, no key, fanout 1, depth 1
}

// A matrix row is its parts' rows side by side, so a layer is just a list of parts, each `width` words a row,
// all of one height.
struct PartRef {
    const u32* ptr;  // device memory, row-major
    u64 width;
};
// A part of this width is the digests of its matrix's rows, made already (TD words a row), the only part of its layer.
#define PART_GIVEN (~0ull)

// BLAKE2s of one row of a layer's matrices: 4 * (sum of widths) bytes, a whole number of words.
DEV void hash_row(const PartRef* parts, u32 n_parts, u64 r, u32* digest) {
    u64 total = 0;
    for (u32 m = 0; m < n_parts; m++) total += parts[m].width;
    u32 h[8], blk[16];
    b2_init(h);
    u64 done = 0;  // words absorbed into compressed blocks
    int pos = 0;
    for (u32 m = 0; m < n_parts; m++) {
        const u32* row = parts[m].ptr + r * parts[m].width;
        for (u64 j = 0; j < parts[m].width; j++) {
            if (pos == 16) {  // a full block with more to come
                done += 16;
                b2_compress(h, blk, done * 4, false);
                pos = 0;
            }
            blk[pos++] = row[j];
        }
    }
    for (int k = pos; k < 16; k++) blk[k] = 0;
    b2_compress(h, blk, total * 4, true);  // the last block, or the only one (empty input: all zero, t = 0)
    for (int j = 0; j < TD; j++) digest[j] = h[j];
}

DEV void compress2(const u32* a, const u32* b, u32* out) {
    u32 h[8], blk[16];
    b2_init(h);
    for (int j = 0; j < TD; j++) {
        blk[j] = a[j];
        blk[TD + j] = b[j];
    }
    b2_compress(h, blk, 64, true);
    for (int j = 0; j < TD; j++) out[j] = h[j];
}

// hash_row for a row in one part whose width is a multiple of 4 words, 16-byte aligned: the row read 64 bytes
// at a time with vector loads into registers.
DEV void hash_row_one(const u32* row, u64 width, u32* digest) {
    u32 h[8], blk[16];
    b2_init(h);
    u64 full = width / 16, rest = width % 16;
    for (u64 b = 0; b < full; b++) {
#ifdef __CUDACC__
        const uint4* p = (const uint4*)(row + 16 * b);
        uint4 q0 = p[0], q1 = p[1], q2 = p[2], q3 = p[3];
        blk[0] = q0.x; blk[1] = q0.y; blk[2] = q0.z; blk[3] = q0.w;
        blk[4] = q1.x; blk[5] = q1.y; blk[6] = q1.z; blk[7] = q1.w;
        blk[8] = q2.x; blk[9] = q2.y; blk[10] = q2.z; blk[11] = q2.w;
        blk[12] = q3.x; blk[13] = q3.y; blk[14] = q3.z; blk[15] = q3.w;
#else
        for (int k = 0; k < 16; k++) blk[k] = row[16 * b + k];
#endif
        bool last = rest == 0 && b + 1 == full;
        b2_compress(h, blk, (16 * b + 16) * 4, last);
    }
    if (rest || full == 0) {
        for (int k = 0; k < 16; k++) blk[k] = (u64)k < rest ? row[16 * full + k] : 0;
        b2_compress(h, blk, width * 4, true);
    }
    for (int j = 0; j < TD; j++) digest[j] = h[j];
}

#ifdef __CUDACC__
// Leaves of one part (width a multiple of 4 words, 16-byte aligned), LEAF_ROWS rows a block: the block copies
// LEAF_CHUNK words of each of its rows into shared memory with coalesced 16-byte loads (a whole warp on one row's
// contiguous bytes), then each thread absorbs its row's piece. Rows read one by one scatter small reads all over
// device memory instead.
#define LEAF_ROWS 128
#define LEAF_CHUNK 64
__global__ void leaf_staged_kernel(const u32* m, u64 width, u64 rows, u32* out) {
    __shared__ u32 tile[LEAF_ROWS][LEAF_CHUNK + 1];
    u64 r0 = (u64)blockIdx.x * LEAF_ROWS;
    u64 r = r0 + threadIdx.x;
    u32 h[8], blk[16];
    b2_init(h);
    const u32 per_row = LEAF_CHUNK / 4;  // 16-byte pieces of a row's chunk
    for (u64 off = 0; off < width; off += LEAF_CHUNK) {
        u64 cw = width - off < LEAF_CHUNK ? width - off : LEAF_CHUNK;  // a multiple of 4
        u32 pieces = (u32)(cw / 4);
        __syncthreads();
        for (u32 e = threadIdx.x; e < LEAF_ROWS * per_row; e += LEAF_ROWS) {
            u32 lr = e / per_row, pc = e % per_row;
            if (pc < pieces && r0 + lr < rows) {
                uint4 q = *(const uint4*)(m + (r0 + lr) * width + off + 4 * pc);
                u32* t = &tile[lr][4 * pc];
                t[0] = q.x; t[1] = q.y; t[2] = q.z; t[3] = q.w;
            }
        }
        __syncthreads();
        if (r < rows) {
            for (u64 b = 0; b < cw; b += 16) {
                u64 n = cw - b < 16 ? cw - b : 16;
#pragma unroll
                for (int k = 0; k < 16; k++) blk[k] = (u64)k < n ? tile[threadIdx.x][b + k] : 0;
                u64 done = off + b + n;
                b2_compress(h, blk, done * 4, done == width);
            }
        }
    }
    if (r < rows) {
        if (width == 0) {
            for (int k = 0; k < 16; k++) blk[k] = 0;
            b2_compress(h, blk, 0, true);
        }
        for (int j = 0; j < TD; j++) out[r * TD + j] = h[j];
    }
}
#endif

// Leaves of a matrix too big for the device, made a column slice at a time: columns c0 .. c0 + cw of every row
// (the slice, row-major, cw words a row) absorbed into that row's BLAKE2s state (8 words), as hash_row would over
// rows W words wide. The state starts at c0 = 0; the last block gets the final flag when c0 + cw = W. Every slice
// but the last must be a whole number of blocks (cw a multiple of 16).
DEV void absorb_row(const u32* row, u64 cw, u64 c0, u64 W, u32* st) {
    u32 h[8], blk[16];
    if (c0 == 0) {
        b2_init(h);
    } else {
        for (int j = 0; j < 8; j++) h[j] = st[j];
    }
    for (u64 b = 0; b < cw; b += 16) {
        u64 n = cw - b < 16 ? cw - b : 16;
        for (int k = 0; k < 16; k++) blk[k] = (u64)k < n ? row[b + k] : 0;
        u64 t = c0 + b + n;
        b2_compress(h, blk, t * 4, t == W);
    }
    if (W == 0) {
        for (int k = 0; k < 16; k++) blk[k] = 0;
        b2_compress(h, blk, 0, true);
    }
    for (int j = 0; j < 8; j++) st[j] = h[j];
}
struct AbsorbK {
    const u32* m;
    u64 cw, c0, W;
    u32* st;
    DEV void operator()(u64 r) const { absorb_row(m + r * cw, cw, c0, W, st + r * 8); }
};
#ifdef __CUDACC__
// AbsorbK with the rows staged through shared memory as leaf_staged_kernel does (cw a multiple of 4, 16-byte
// aligned rows).
__global__ void absorb_staged_kernel(const u32* m, u64 cw, u64 rows, u64 c0, u64 W, u32* st) {
    __shared__ u32 tile[LEAF_ROWS][LEAF_CHUNK + 1];
    u64 r0 = (u64)blockIdx.x * LEAF_ROWS;
    u64 r = r0 + threadIdx.x;
    u32 h[8], blk[16];
    if (r < rows) {
        if (c0 == 0) {
            b2_init(h);
        } else {
            for (int j = 0; j < 8; j++) h[j] = st[r * 8 + j];
        }
    }
    const u32 per_row = LEAF_CHUNK / 4;
    for (u64 off = 0; off < cw; off += LEAF_CHUNK) {
        u64 n_here = cw - off < LEAF_CHUNK ? cw - off : LEAF_CHUNK;
        u32 pieces = (u32)(n_here / 4);
        __syncthreads();
        for (u32 e = threadIdx.x; e < LEAF_ROWS * per_row; e += LEAF_ROWS) {
            u32 lr = e / per_row, pc = e % per_row;
            if (pc < pieces && r0 + lr < rows) {
                uint4 q = *(const uint4*)(m + (r0 + lr) * cw + off + 4 * pc);
                u32* t = &tile[lr][4 * pc];
                t[0] = q.x; t[1] = q.y; t[2] = q.z; t[3] = q.w;
            }
        }
        __syncthreads();
        if (r < rows) {
            for (u64 b = 0; b < n_here; b += 16) {
                u64 n = n_here - b < 16 ? n_here - b : 16;
#pragma unroll
                for (int k = 0; k < 16; k++) blk[k] = (u64)k < n ? tile[threadIdx.x][b + k] : 0;
                u64 t = c0 + off + b + n;
                b2_compress(h, blk, t * 4, t == W);
            }
        }
    }
    if (r < rows) {
        if (W == 0) {
            for (int k = 0; k < 16; k++) blk[k] = 0;
            b2_compress(h, blk, 0, true);
        }
        for (int j = 0; j < 8; j++) st[r * 8 + j] = h[j];
    }
}
#endif

struct LeafK {
    const PartRef* parts;
    u32 n_parts;
    u32* out;
    int one;  // a single part fit for hash_row_one
    DEV void operator()(u64 r) const {
        if (one) hash_row_one(parts[0].ptr + r * parts[0].width, parts[0].width, out + r * TD);
        else hash_row(parts, n_parts, r, out + r * TD);
    }
};

// A layer above the leaves, arity 2: compress two children, then any injected row.
struct NodeK {
    const u32* below;
    u32* out;
    const PartRef* parts;
    u32 n_parts;
    u64 inj_height;
    DEV void operator()(u64 i) const {
        u32 folded[TD];
        compress2(below + (2 * i) * TD, below + (2 * i + 1) * TD, folded);
        // inj_height is 0 when no matrix joins this layer (a layer of empty-width matrices still joins).
        if (inj_height == 0) {
            for (int j = 0; j < TD; j++) out[i * TD + j] = folded[j];
            return;
        }
        u32 row[TD];
        if (i < inj_height && n_parts == 1 && parts[0].width == PART_GIVEN) {
            for (int j = 0; j < TD; j++) row[j] = parts[0].ptr[i * TD + j];
        } else if (i < inj_height) {
            hash_row(parts, n_parts, i, row);
        } else {
            for (int j = 0; j < TD; j++) row[j] = 0;
        }
        compress2(folded, row, out + i * TD);
    }
};

// ---- entry points ----

extern "C" {

int p3g_init(void) { return setup(); }

int p3g_is_gpu(void) {
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

u32 p3g_max_slots(void) { return MAX_SLOTS; }

// Device buffers that live across calls (LDE outputs kept for the Merkle tree that follows). 0 on failure.
u32* p3g_upload(u32 si, const u32* host, u64 words) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    u32* d = (u32*)dalloc(c, words * 4);
    h2d(c, d, host, words * 4);
    // host memory is the caller's: done with it before returning
    dsync(c);
    c->t[3] += now_s() - t0;
    if (c->err && d) {
        dfree(c, d);
        return 0;
    }
    return d;
}
void p3g_free(u32 si, u32* d) { dfree(slot(si), d); }

// Device memory, uninitialised; null on failure.
u32* p3g_alloc(u32 si, u64 words) {
    Slot* c = slot(si);
    c->err = 0;
    u32* d = (u32*)dalloc(c, (words ? words : 1) * 4);
    dsync(c);  // usable on any slot's stream from here
    if (c->err && d) {
        dfree(c, d);
        return 0;
    }
    return d;
}

// Free device memory in bytes (the CPU build: as much as the machine has, here taken as unlimited).
u64 p3g_mem_free(void) {
#ifdef __CUDACC__
    // memory freed back to the pool counts as free: hand what is unused back to the device first
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess) cudaMemPoolTrimTo(pool, 0);
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { cudaGetLastError(); return 0; }
    return f;
#else
    return ~0ull;
#endif
}

// The next p3g_tree in this slot takes `leaves` (device, its layer 0's digests) as that layer and frees it.
void p3g_give_leaves(u32 si, u32* leaves) { slot(si)->leaves = leaves; }

// Absorb columns c0 .. c0 + cw (the device slice m, rows by cw) into the per-row BLAKE2s states st (device,
// rows by 8 words) of rows W words wide: see absorb_row. Non-zero on failure.
int p3g_absorb(u32 si, const u32* m, u64 rows, u64 cw, u64 c0, u64 W, u32* st) {
    Slot* c = slot(si);
    c->err = 0;
#ifdef __CUDACC__
    if (cw % 4 == 0 && ((uintptr_t)m & 15) == 0) {
        absorb_staged_kernel<<<(unsigned)((rows + LEAF_ROWS - 1) / LEAF_ROWS), LEAF_ROWS, 0, c->s>>>(m, cw, rows, c0,
                                                                                                    W, st);
        if (cudaGetLastError() != cudaSuccess) c->err = 1;
    } else
#endif
    {
        AbsorbK k = {m, cw, c0, W, st};
        launch(c, k, rows);
    }
    dsync(c);
    return c->err;
}

// The last stages of a DIF NTT (half-sizes 2^(k-1) .. 1) touch only blocks of 2^k consecutive rows, so one
// launch does them all, a tile of 2^k rows by TILE_COLS columns at a time (in shared memory on a GPU).
#define TAIL_LOG 10
#define TILE_COLS 8
#ifdef __CUDACC__
__global__ void dif_tail_kernel(u32* x, const u32* tw, u64 n, u64 w, unsigned k) {
    __shared__ u32 t[(1 << TAIL_LOG) * TILE_COLS];
    u64 rows = 1ull << k;
    u64 col_groups = (w + TILE_COLS - 1) / TILE_COLS;
    u64 blk = blockIdx.x / col_groups, c0 = (blockIdx.x % col_groups) * TILE_COLS;
    u64 cols = w - c0 < TILE_COLS ? w - c0 : TILE_COLS;
    u64 base = blk * rows;
    for (u64 e = threadIdx.x; e < rows * TILE_COLS; e += blockDim.x) {
        u64 r = e / TILE_COLS, c = e % TILE_COLS;
        if (c < cols) t[e] = x[(base + r) * w + c0 + c];
    }
    __syncthreads();
    for (u64 m = rows / 2; m >= 1; m /= 2) {
        u64 stride = n / (2 * m);
        for (u64 e = threadIdx.x; e < (rows / 2) * TILE_COLS; e += blockDim.x) {
            u64 b = e / TILE_COLS, c = e % TILE_COLS;
            if (c < cols) {
                u64 kk = b % m, i0 = (b / m) * 2 * m + kk, i1 = i0 + m;
                u32 a = t[i0 * TILE_COLS + c], bb = t[i1 * TILE_COLS + c];
                t[i0 * TILE_COLS + c] = madd(a, bb);
                t[i1 * TILE_COLS + c] = mmul(msub(a, bb), tw[kk * stride]);
            }
        }
        __syncthreads();
    }
    for (u64 e = threadIdx.x; e < rows * TILE_COLS; e += blockDim.x) {
        u64 r = e / TILE_COLS, c = e % TILE_COLS;
        if (c < cols) x[(base + r) * w + c0 + c] = t[e];
    }
}
static void dif_tail(Slot* c, u32* x, const u32* tw, u64 n, u64 w, unsigned k) {
    u64 blocks = (n >> k) * ((w + TILE_COLS - 1) / TILE_COLS);
    if (blocks == 0) return;
    dif_tail_kernel<<<(unsigned)blocks, 256, 0, c->s>>>(x, tw, n, w, k);
    if (cudaGetLastError() != cudaSuccess) c->err = 1;
}
#else
// The same stages and order, one block of rows at a time, in place.
static void dif_tail(Slot*, u32* x, const u32* tw, u64 n, u64 w, unsigned k) {
    u64 rows = 1ull << k;
    for (u64 base = 0; base < n; base += rows)
        for (u64 m = rows / 2; m >= 1; m /= 2)
            for (u64 b = 0; b < rows / 2; b++)
                for (u64 c = 0; c < w; c++) {
                    u64 kk = b % m, i0 = base + (b / m) * 2 * m + kk, i1 = i0 + m;
                    u32 a = x[i0 * w + c], bb = x[i1 * w + c];
                    x[i0 * w + c] = madd(a, bb);
                    x[i1 * w + c] = mmul(msub(a, bb), tw[kk * (n / (2 * m))]);
                }
}
#endif

// Powers of a base, tbl[j] = base^j for j < n, made on the device once and kept (they are few: one per NTT size
// and root, and per coset shift).
struct PowK {
    u32* out;
    u32 base, one;
    DEV void operator()(u64 j) const { out[j] = mpow(base, j, one); }
};
#define MAX_POW_TABLES 64
static struct {
    u64 n;
    u32 base;
    u32* ptr;
} g_pow[MAX_POW_TABLES];
static int g_npow = 0;
static std::mutex g_pow_mu;
static const u32* powers(Slot* c, u64 n, u32 base, u32 one) {
    std::lock_guard<std::mutex> g(g_pow_mu);
    for (int i = 0; i < g_npow; i++)
        if (g_pow[i].n >= n && g_pow[i].base == base) return g_pow[i].ptr;
    if (g_npow == MAX_POW_TABLES) {
        c->err = 1;
        return 0;
    }
    u32* p = 0;
#ifdef __CUDACC__
    if (cudaMalloc(&p, (n ? n : 1) * 4) != cudaSuccess) {
        cudaGetLastError();
        c->err = 1;
        return 0;
    }
#else
    p = (u32*)malloc((n ? n : 1) * 4);
#endif
    PowK k = {p, base, one};
    launch(c, k, n);
    // other slots may read the table as soon as it is listed
    dsync(c);
    if (c->err) return 0;
    g_pow[g_npow++] = {n, base, p};
    return p;
}

// DIF butterfly stages with half-sizes m_start, m_start/2, .., 1 of an NTT of size n (natural order in,
// bit-reversed out after all log n stages). tw[j] = omega_n^j for j < n/2 at least. With m_start = n/2 this is the
// whole NTT; with less, the same last stages run on each block of 2 m_start rows on its own.
#ifdef __CUDACC__
// Up to NTT_LOG consecutive DIF stages in one pass, in shared memory: half-sizes m_top, m_top/2, .., s with
// s = m_top / 2^(k-1). Those stages join only rows that differ in bits log s .. log m_top, so each group of 2^k
// rows (at stride s) is done on its own, NTT_TILE columns at a time. Each NTT then reads and writes its data
// ceil(log n / NTT_LOG) times instead of once per three stages.
#ifndef NTT_LOG
#define NTT_LOG 10
#endif
#ifndef NTT_TILE
#define NTT_TILE 16
#endif
#ifndef NTT_REGS
#define NTT_REGS 1
#endif
#ifndef NTT_THREADS
#define NTT_THREADS 512
#endif


#ifdef __CUDACC__
extern "C++" {
// DIF stages llm = k-1 .. 0 on a shared tile of 2^k rows by NTT_TILE columns, up to three stages per trip through
// shared memory: a thread takes 2^r rows (spacing 2^(llm_low)) of one column into registers and does r stages there.
// The twiddle of stage llm at local index kl is tw[((kl << log_s) + lo) << (log_n - 1 - llm - log_s)].
// Shared tile position of (row, column): row * S + column; with SW = 1, 4-word groups of a row swapped by bit 2 of
// the row, so that 8 threads reading 16 bytes of 8 consecutive rows (S = 8) hit 32 different banks.
// SW = 2 (S = 16): 4-word groups swapped by bits 1, 2 of the row, the same for 16-byte reads of 16-word rows.
template <int S, int SW>
__device__ __forceinline__ u32 tpos(u32 row, u32 cc) {
    return row * S + (SW == 1   ? ((((cc >> 2) ^ ((row >> 2) & 1)) << 2) | (cc & 3))
                      : SW == 2 ? ((((cc >> 2) ^ ((row >> 1) & 3)) << 2) | (cc & 3))
                                : cc);
}
template <int R, int C = NTT_TILE, int S = NTT_TILE, int SW = 0, int TS = 0>
__device__ __forceinline__ void tile_round(u32* t, u32 rows, unsigned top, const u32* tw, unsigned log_n,
                                           unsigned log_s, u64 lo) {
    unsigned llo = top - R;
    u32 step = 1u << llo;
    for (u32 gi = threadIdx.x; gi < (rows >> R) * C; gi += blockDim.x) {
        u32 cc = gi % C, gg = gi / C;
        u32 base = ((gg >> llo) << top) | (gg & (step - 1));
        u32 v[1 << R];
#pragma unroll
        for (int q = 0; q < (1 << R); q++) v[q] = t[tpos<S, SW>(base + q * step, cc)];
#pragma unroll
        for (int st = R - 1; st >= 0; st--) {
            unsigned llm = llo + st;
            unsigned log_stride = log_n - 1 - llm - log_s;
#pragma unroll
            for (int q = 0; q < (1 << R); q++) {
                if (q & (1 << st)) continue;
                u32 i0 = base + q * step;
                u32 kl = i0 & ((1u << llm) - 1);
                u32 a = v[q], b = v[q | (1 << st)];
                v[q] = madd(a, b);
                if (TS) {
                    uint2 f = ((const uint2*)tw)[(1u << llm) - 1 + kl];
                    v[q | (1 << st)] = mmul_pre(msub(a, b), f.x, f.y);
                } else {
                    u32 f = tw[(((u64)kl << log_s) + lo) << log_stride];
                    v[q | (1 << st)] = mmul(msub(a, b), f);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < (1 << R); q++) t[tpos<S, SW>(base + q * step, cc)] = v[q];
    }
}
template <int C = NTT_TILE, int S = NTT_TILE, int SW = 0, int TS = 0>
__device__ __forceinline__ void tile_stages(u32* t, unsigned k, const u32* tw, unsigned log_n, unsigned log_s, u64 lo) {
    u32 rows = 1u << k;
    unsigned top = k;
    while (top > 0) {
        if (top >= 3) { tile_round<3, C, S, SW, TS>(t, rows, top, tw, log_n, log_s, lo); top -= 3; }
        else if (top == 2) { tile_round<2, C, S, SW, TS>(t, rows, top, tw, log_n, log_s, lo); top = 0; }
        else { tile_round<1, C, S, SW, TS>(t, rows, top, tw, log_n, log_s, lo); top = 0; }
        __syncthreads();
    }
}
// The 2^k - 1 twiddles of a tile's stages into shared memory, stage llm's at twl[2^llm - 1 + kl], each as
// {w, w MU} for mmul_pre: 2^(k+1) words.
__device__ __forceinline__ void tile_twiddles(u32* twl, unsigned k, const u32* tw, unsigned log_n, unsigned log_s,
                                              u64 lo) {
    for (u32 e = threadIdx.x; e + 1 < (1u << k); e += blockDim.x) {
        unsigned llm = 31 - __clz(e + 1);
        u32 kl = e + 1 - (1u << llm);
        u32 w = tw[(((u64)kl << log_s) + lo) << (log_n - 1 - llm - log_s)];
        ((uint2*)twl)[e] = make_uint2(w, w * MU);
    }
}
}  // extern "C++"
#endif
#ifndef TWS
#define TWS 1  // twiddles from shared tables in the fused kernels
#endif

// With tw_src set, the first pass also does the twist (TwistK below) as it loads: row r of the output, in block
// j = r >> log_h at i = r mod h, is src row bitrev(i) times shift^i g_big^(bitrev(j) i) / h.
struct TwistSrc {
    const u32* x;
    const u32* sp;
    const u32* gp;
    unsigned log_h, added;
    u32 inv_h;
};
__global__ void dif_pass_kernel(u32* x, const u32* tw, unsigned log_n, u64 w, unsigned log_top, unsigned k,
                                unsigned col_groups, TwistSrc src, u64 g0) {
    extern __shared__ u32 t[];
    unsigned log_s = log_top - (k - 1);
    u32* twl = t + (NTT_TILE << k);  // the tile's twiddles (tile_twiddles)
    u32 rows = 1u << k;
    u32 gl = blockIdx.x / col_groups;
    u64 c0 = (u64)(blockIdx.x - gl * col_groups) * NTT_TILE;
    u64 g = g0 + gl;
    u32 cols = w - c0 < NTT_TILE ? (u32)(w - c0) : NTT_TILE;
    u64 lo = g & ((1u << log_s) - 1);
    u64 base = ((u64)(g >> log_s) << (log_top + 1)) + lo;
    if (TWS) tile_twiddles(twl, k, tw, log_n, log_s, lo);
    for (u32 e = threadIdx.x; e < rows * NTT_TILE; e += blockDim.x) {
        u32 l = e / NTT_TILE, cc = e % NTT_TILE;
        if (cc >= cols) continue;
        u64 r = base + ((u64)l << log_s);
        if (src.x) {
            u64 h = 1ull << src.log_h, N = 1ull << log_n;
            u64 j = r >> src.log_h, i = r & (h - 1);
            u64 ex = (bitrev(j, src.added) * i) & (N - 1);
            u32 f = mmul(mmul(src.sp[i], src.gp[ex]), src.inv_h);
            t[e] = mmul(src.x[bitrev(i, src.log_h) * w + c0 + cc], f);
        } else {
            t[e] = x[r * w + c0 + cc];
        }
    }
    __syncthreads();
#if NTT_REGS
    if (TWS) tile_stages<NTT_TILE, NTT_TILE, 0, 1>(t, k, twl, log_n, log_s, lo);
    else tile_stages(t, k, tw, log_n, log_s, lo);
#else
    for (unsigned llm = k; llm-- > 0;) {
        u32 lm = 1u << llm;
        const u32* tws = twl + (lm - 1);
        for (u32 e = threadIdx.x; e < (rows / 2) * NTT_TILE; e += blockDim.x) {
            u32 b = e / NTT_TILE, cc = e % NTT_TILE;
            u32 kl = b & (lm - 1), i0 = ((b >> llm) << (llm + 1)) + kl, i1 = i0 + lm;
            u32 f = tws[kl];
            u32 a = t[i0 * NTT_TILE + cc], bb = t[i1 * NTT_TILE + cc];
            t[i0 * NTT_TILE + cc] = madd(a, bb);
            t[i1 * NTT_TILE + cc] = mmul(msub(a, bb), f);
        }
        __syncthreads();
    }
#endif
    for (u32 e = threadIdx.x; e < rows * NTT_TILE; e += blockDim.x) {
        u32 l = e / NTT_TILE, cc = e % NTT_TILE;
        if (cc < cols) x[(base + ((u64)l << log_s)) * w + c0 + cc] = t[e];
    }
}
#endif

#ifdef __CUDACC__
static unsigned ilog2(u64 x) { unsigned r = 0; while ((1ull << r) < x) r++; return r; }
// The passes of ntt_dif_from; with srcp (a TwistSrc) the first pass loads through the twist.
static void ntt_dif_from_src(Slot* c, u32* d, u64 n, u64 w, const u32* dtw, u64 m_start, const void* srcp,
                             u64 block = ~0ull) {
    unsigned stages = ilog2(m_start) + 1, log_n = ilog2(n);
    unsigned passes = (stages + NTT_LOG - 1) / NTT_LOG;
    unsigned log_top = stages - 1;
    unsigned col_groups = (unsigned)((w + NTT_TILE - 1) / NTT_TILE);
    TwistSrc src = srcp ? *(const TwistSrc*)srcp : TwistSrc{0, 0, 0, 0, 0, 0};
    while (stages > 0 && !c->err) {
        unsigned k = (stages + passes - 1) / passes;
        // With block set, only the groups of rows block * 2 m_start .. (block + 1) * 2 m_start (all stages here stay
        // inside such a block).
        u64 groups = block == ~0ull ? n >> k : (2 * m_start) >> k;
        u64 g0 = block == ~0ull ? 0 : block * groups;
        u64 blocks = groups * col_groups;
        unsigned threads = (1u << k) * NTT_TILE / 2 < NTT_THREADS ? (1u << k) * NTT_TILE / 2 : NTT_THREADS;
        static bool attr = false;
        if (!attr) {
            cudaFuncSetAttribute(dif_pass_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (4 << NTT_LOG) * (NTT_TILE + 2));
            attr = true;
        }
        dif_pass_kernel<<<(unsigned)blocks, threads, (size_t)(4u << k) * (NTT_TILE + 2), c->s>>>(d, dtw, log_n, w, log_top,
                                                                                             k, col_groups, src, g0);
        if (cudaGetLastError() != cudaSuccess) c->err = 1;
        static const int prof = getenv("P3GPU_PROFILE_PASSES") != 0;
        if (prof) {
            double t0 = now_s();
            dsync(c);
            fprintf(stderr, "  pass: %u stages, stride 2^%u rows, %s, %llu rows x %llu: %.4f s\n", k, log_top - (k - 1),
                    src.x ? "loading through the twist" : "in place", (unsigned long long)(blocks / col_groups) << k,
                    (unsigned long long)w, now_s() - t0);
        }
        src.x = 0;
        log_top -= k;
        stages -= k;
        passes--;
    }
}
#endif
static void ntt_dif_from(Slot* c, u32* d, u64 n, u64 w, const u32* dtw, u64 m_start) {
    if (c->err || m_start == 0) return;
#ifdef __CUDACC__
    if (!getenv("P3GPU_OLD_NTT")) {
        ntt_dif_from_src(c, d, n, w, dtw, m_start, 0);
        return;
    }
#endif
    unsigned log_b = 0;  // log of the block size 2 m_start
    while ((1ull << log_b) < 2 * m_start) log_b++;
    unsigned k = log_b < TAIL_LOG ? log_b : TAIL_LOG;
    u64 m = m_start;
    u64 stop = (1ull << k) / 2;  // the tail does half-sizes up to this
    while (m >= 1 && m > stop) {
        if (m / 4 > stop && m >= 4) {
            DifStage3K st = {d, dtw, w, m, n};
            launch(c, st, (n / 8) * w);
            m /= 8;
        } else {
            DifStageK st = {d, dtw, w, m, n / (2 * m)};
            launch(c, st, (n / 2) * w);
            m /= 2;
        }
    }
    if (k > 0) dif_tail(c, d, dtw, n, w, k);
}

static void ntt_dif(Slot* c, u32* d, u64 n, u64 w, u32 omega, u32 one) {
    const u32* dtw = powers(c, n / 2 ? n / 2 : 1, omega, one);
    if (!c->err) ntt_dif_from(c, d, n, w, dtw, n / 2);
}

// After the inverse NTT (coefficients, bit-reversed): block j of the output (rows j*h .. j*h + h - 1) gets
// coefficient i times (shift * g_big^bitrev(j))^i / h. A size-h NTT of each block then gives the LDE in
// bit-reversed order: output row j*h + t is the point shift * g_big^bitrev(j) * g_small^bitrev(t), which is
// shift * g_big^bitrev_N(j*h + t). The zero padding and the first log(N/h) stages of a size-N NTT are not needed.
struct TwistK {
    const u32* x;     // h rows, bit-reversed coefficients (times h)
    u32* out;         // N rows
    const u32* sp;    // shift^i, i < h
    const u32* gp;    // g_big^k, k < N
    u64 w, h, N;
    unsigned log_h, added;
    u32 inv_h;
    DEV void operator()(u64 t) const {
        u64 c = t % w, r = t / w;
        u64 j = r >> log_h, i = r & (h - 1);
        u64 e = (bitrev(j, added) * i) & (N - 1);
        u32 f = mmul(mmul(sp[i], gp[e]), inv_h);
        out[r * w + c] = mmul(x[bitrev(i, log_h) * w + c], f);
    }
};

// The twist of TwistK done in place on the last block of the output, which holds the coefficients: rows i and
// bitrev(i) swap and take their factors.
struct TwistInPlaceK {
    u32* x;  // the block: h rows, coefficients in, twisted out
    const u32* sp;
    const u32* gp;
    u64 w, h, N, j;
    unsigned log_h, added;
    u32 inv_h;
    DEV u32 factor(u64 i) const { return mmul(mmul(sp[i], gp[(bitrev(j, added) * i) & (N - 1)]), inv_h); }
    DEV void operator()(u64 t) const {
        u64 c = t % w, i = t / w, b = bitrev(i, log_h);
        if (b < i) return;
        u32 xi = x[i * w + c], xb = x[b * w + c];
        x[i * w + c] = mmul(xb, factor(i));
        if (b != i) x[b * w + c] = mmul(xi, factor(b));
    }
};

// The LDE kernels of p3g_lde on a device input d (h x w, freed here), the output (big x w) allocated here, or the
// last block of inplace when that is given (c->err set on failure; the caller frees what is returned).
static u32* lde_kernels(Slot* c, u32* d, u32* inplace, u64 h, u64 w, unsigned log_h, unsigned added_bits, u32 shift,
                        u32 g_small, u32 g_big, u32 one) {
    u64 big = h << added_bits;
    // inverse NTT: twiddles of g_small^-1 = g_small^(h-1)
    static const int prof = getenv("P3GPU_PROFILE") != 0;
    double pa = 0, pb = 0, pc = 0;
    if (prof) { dsync(c); pa = now_s(); }
    if (!c->err) ntt_dif(c, d, h, w, mpow(g_small, h - 1, one), one);
    if (prof) { dsync(c); pb = now_s(); }

    // h in Montgomery form, by doubling one (h is a power of two), then 1/h = h^(p-2).
    u32 hm = one;
    for (unsigned i = 0; i < log_h; i++) hm = madd(hm, hm);
    u32 inv_h = mpow(hm, (u64)P - 2, one);
    const u32* sp = c->err ? 0 : powers(c, h, shift, one);
    const u32* gp = c->err ? 0 : powers(c, big, g_big, one);
    u32* dbig = inplace ? inplace : (u32*)dalloc(c, big * w * 4);
    bool fused = false;
#ifdef __CUDACC__
    if (inplace && !c->err) {
        // blocks 0 .. B-2 from the coefficients in block B-1, then block B-1 in place
        u64 nb = 1ull << added_bits;
        TwistSrc ts = {d, sp, gp, log_h, added_bits, inv_h};
        for (u64 j = 0; j + 1 < nb && !c->err; j++) ntt_dif_from_src(c, dbig, big, w, gp, h / 2, &ts, j);
        TwistInPlaceK tk = {d, sp, gp, w, h, big, nb - 1, log_h, added_bits, inv_h};
        if (!c->err) launch(c, tk, h * w);
        if (!c->err) ntt_dif_from_src(c, dbig, big, w, gp, h / 2, 0, nb - 1);
        d = 0;
        fused = true;
    }
#endif
#ifdef __CUDACC__
    if (!fused && !getenv("P3GPU_OLD_NTT") && h >= 2) {
        // the twist done by the forward NTT's first pass as it loads
        TwistSrc ts = {d, sp, gp, log_h, added_bits, inv_h};
        if (!c->err) ntt_dif_from_src(c, dbig, big, w, gp, h / 2, &ts);
        fused = true;
    }
#endif
    if (!fused && !c->err) {
        TwistK tk = {d, dbig, sp, gp, w, h, big, log_h, added_bits, inv_h};
        launch(c, tk, big * w);
    }
    if (prof) { dsync(c); pc = now_s(); }
    dfree(c, d);
    if (!fused && !c->err) ntt_dif_from(c, dbig, big, w, gp, h / 2);
    dsync(c);
    if (prof)
        fprintf(stderr, "p3gpu lde 2^%u x %llu: inverse NTT %.3f s, twist %.3f s, forward NTT %.3f s\n", log_h,
                (unsigned long long)w, pb - pa, pc - pb, now_s() - pc);
    return dbig;
}

// Coset LDE of h rows by w columns (evaluations on the subgroup of size h) onto shift * K, |K| = h << added.
// Output: (h << added) rows in bit-reversed order, as Plonky3's Radix2DitParallel stores them.
// The result is left in the slot's page-locked buffer; *out points to it until the slot's next call.
// With keep set, the output also stays on the device: *dev_out, freed by the caller with p3g_free. With out_buf
// null nothing is copied back.
// Non-zero on failure (out of device memory, say): nothing is left allocated, and the caller uses the CPU.
int p3g_lde(u32 si, const u32* in, u64 h, u64 w, unsigned added_bits, u32 shift, u32 g_small, u32 g_big, u32 one,
            u32** out_buf, int keep, u32** dev_out) {
    Slot* c = slot(si);
    c->err = 0;
    unsigned log_h = 0;
    while ((1ull << log_h) < h) log_h++;
    u64 big = h << added_bits;

    double t0 = now_s();
    u32* d;
    u32* inplace = 0;  // the LDE's buffer when the input is already its last block
    if (c->dev_in) {
        d = c->dev_in;
        inplace = c->dev_big;
        c->dev_in = 0;
        c->dev_big = 0;
    } else {
        d = (u32*)dalloc(c, h * w * 4);
        h2d(c, d, in, h * w * 4);
    }
    double t1 = now_s();
    c->t[0] += t1 - t0;
    u32* dbig = lde_kernels(c, d, inplace, h, w, log_h, added_bits, shift, g_small, g_big, one);
    double t2 = now_s();
    c->t[1] += t2 - t1;
    if (out_buf) {
        u32* out = c->err ? 0 : pinned(c, big * w);
        *out_buf = out;
        if (out) d2h(c, out, dbig, big * w * 4);
        dsync(c);
    }
    if (keep && !c->err) {
        *dev_out = dbig;
    } else {
        dfree(c, dbig);
        if (keep) *dev_out = 0;
    }
    c->t[2] += now_s() - t2;
    return c->err;
}

// p3g_lde of columns c0 .. c0 + w of a host matrix of h rows (in_pitch words a row), the LDE written straight into
// the same columns of out (big rows, out_pitch words a row): no page-locked copy of the whole output, the copies
// both ways going through the slot's stage buffers. keep and dev_out as for p3g_lde. Non-zero on failure.
int p3g_lde_cols(u32 si, const u32* in, u64 h, u64 in_pitch, u64 c0, u64 w, unsigned added_bits, u32 shift,
                 u32 g_small, u32 g_big, u32 one, u32* out, u64 out_pitch, int keep, u32** dev_out) {
    Slot* c = slot(si);
    c->err = 0;
    unsigned log_h = 0;
    while ((1ull << log_h) < h) log_h++;
    u64 big = h << added_bits;
    double t0 = now_s();
    u32* d = (u32*)dalloc(c, h * w * 4);
    h2d_cols(c, d, in, h, in_pitch, c0, w);
    double t1 = now_s();
    c->t[0] += t1 - t0;
#ifdef __CUDACC__
    cudaEvent_t ev[2];
    int timed = cudaEventCreate(&ev[0]) == cudaSuccess && cudaEventCreate(&ev[1]) == cudaSuccess;
    if (timed) cudaEventRecord(ev[0], c->s);
#endif
    u32* dbig = lde_kernels(c, d, 0, h, w, log_h, added_bits, shift, g_small, g_big, one);
#ifdef __CUDACC__
    if (timed) cudaEventRecord(ev[1], c->s);
#endif
    double t2 = now_s();
    c->t[1] += t2 - t1;
    if (out && !c->err) d2h_cols(c, out, out_pitch, c0, dbig, big, w);
    dsync(c);
#ifdef __CUDACC__
    if (timed) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev[0], ev[1]) == cudaSuccess) c->t[13] += ms / 1e3;
        cudaEventDestroy(ev[0]);
        cudaEventDestroy(ev[1]);
    }
#endif
    if (keep && !c->err) {
        *dev_out = dbig;
    } else {
        dfree(c, dbig);
        if (keep) *dev_out = 0;
    }
    c->t[2] += now_s() - t2;
    return c->err;
}

// One Merkle tree, arity 2, layer by layer. parts[] are device pieces of the matrices, grouped by layer: layer l
// uses parts[first[l] .. first[l] + count[l]], with inj_height[l] rows (layer 0: computed[0]). Layer l has
// computed[l] nodes and is padded with zero digests to padded[l]. Every layer, padded[l] * 12 words each, one
// after another, is left in the slot's page-locked buffer *out_buf. Non-zero on failure.
// With keep set, the layers stay on the device (their addresses into dev_layers, freed by the caller) and only
// those of at most top digests are copied back, one after another.
int p3g_tree(u32 si, const PartRef* parts, const u32* first, const u32* count, const u64* computed,
             const u64* padded, const u64* inj_height, u32 n_layers, u32** out_buf, int keep, u64 top,
             u32** dev_layers) {
    Slot* c = slot(si);
    c->err = 0;
    double t1 = now_s();
    u32 n_parts = 0;
    for (u32 l = 0; l < n_layers; l++) n_parts = first[l] + count[l] > n_parts ? first[l] + count[l] : n_parts;
    PartRef* dparts = (PartRef*)dalloc(c, n_parts * sizeof(PartRef));
    h2d(c, dparts, parts, n_parts * sizeof(PartRef));

    u32** layers = (u32**)calloc(n_layers, sizeof(u32*));
    u32* given = c->leaves;  // layer 0 already made (p3g_blake2s_lde, p3g_give_leaves)
    c->leaves = 0;
    for (u32 l = 0; l < n_layers && !c->err; l++) {
        if (l == 0 && given) {
            layers[0] = given;
            continue;
        }
        layers[l] = (u32*)dalloc(c, padded[l] * TD * 4);
        dzero(c, layers[l], padded[l] * TD * 4);
        if (c->err) break;
        if (l == 0) {
            int one = count[0] == 1 && parts[first[0]].width % 4 == 0 && ((uintptr_t)parts[first[0]].ptr & 15) == 0 &&
                      !getenv("P3GPU_OLD_LEAF");
            LeafK k = {dparts + first[0], count[0], layers[0], one};
#ifdef __CUDACC__
            if (one && !getenv("P3GPU_UNSTAGED_LEAF")) {
                leaf_staged_kernel<<<(unsigned)((computed[0] + LEAF_ROWS - 1) / LEAF_ROWS), LEAF_ROWS, 0, c->s>>>(
                    parts[first[0]].ptr, parts[first[0]].width, computed[0], layers[0]);
                if (cudaGetLastError() != cudaSuccess) c->err = 1;
            } else
#endif
                launch(c, k, computed[0]);
        } else {
            NodeK k = {layers[l - 1], layers[l], dparts + first[l], count[l], inj_height[l]};
            launch(c, k, computed[l]);
        }
    }
    dsync(c);
    double t2 = now_s();
    c->t[4] += t2 - t1;
    if (getenv("P3GPU_PROFILE")) fprintf(stderr, "p3gpu tree: %u layers, %.3f s\n", n_layers, t2 - t1);
    u64 total = 0;
    for (u32 l = 0; l < n_layers; l++)
        if (!keep || padded[l] <= top) total += padded[l] * TD;
    u32* out = c->err ? 0 : pinned(c, total ? total : 1);
    *out_buf = out;
    u64 off = 0;
    for (u32 l = 0; l < n_layers; l++) {
        if (keep && padded[l] > top) continue;
        if (out && layers[l]) d2h(c, out + off, layers[l], padded[l] * TD * 4);
        off += padded[l] * TD;
    }
    dsync(c);
    for (u32 l = 0; l < n_layers; l++) {
        if (keep && !c->err) {
            dev_layers[l] = layers[l];
        } else {
            dfree(c, layers[l]);
        }
    }
    free(layers);
    dfree(c, dparts);
    c->t[5] += now_s() - t2;
    return c->err;
}

// ---- the quotient: a compiled constraint program run once per row (vendor/p3-batch-stark/src/gpu_hook.rs) ----

#define QD 8          // extension degree: KoalaBear's degree-8 binomial extension, x^8 = 3
#define Q_BASE_REGS 256
#define Q_EXT_REGS 48

enum {
    B_MAIN, B_PREP, B_CONST, B_FIRST, B_LAST, B_TRANS, B_ADD, B_SUB, B_MUL, B_NEG,
    E_PERM, E_CONST, E_FROM_B, E_ADD, E_SUB, E_MUL, E_NEG, B_ACC, E_ACC
};

FN void ext_mul(const u32* a, const u32* b, u32* c, u32 w) {
    u32 t[QD];
    for (int k = 0; k < QD; k++) t[k] = 0;
    for (int i = 0; i < QD; i++)
        for (int j = 0; j < QD; j++) {
            u32 p = mmul(a[i], b[j]);
            if (i + j < QD) t[i + j] = madd(t[i + j], p);
            else t[i + j - QD] = madd(t[i + j - QD], mmul(p, w));
        }
    for (int k = 0; k < QD; k++) c[k] = t[k];
}

extern "C++" {
struct QuotientK;
template <int NB, int NE> DEV void quotient_row(const QuotientK& k, u64 t);

struct QuotientK {
    const u32* code;
    u64 n_ins;
    const u32* bconst;
    const u32* econst;
    u64 rows, next;
    const u32* main;
    u64 mw;
    const u32* prep;
    u64 pw;
    const u32* perm;
    u64 permw, permh;
    const u32* sel[4];
    u32 w;  // x^8 = w, in Montgomery form
    u32* out;
    unsigned brev;  // non-zero: sources are bit-reversed LDEs, row r at row bitrev(r, log_rows)
    unsigned log_rows;
    u64 wrap;  // rows held in main and prep: the next row of row r is row (r + next) % wrap
    int add_out;  // non-zero: add into out instead of writing it
    // non-zero: thread t does row bitrev(t, log_rows), so that it reads row t of each bit-reversed source (reads of
    // neighbouring threads are neighbours); the selectors are given, and out is left, in that order too
    unsigned tbr;
    // non-zero: main is column by column in natural order, a chunk of rows: column x of row r0 + j at x * mpitch + j
    // (its rows run on past the chunk by next, wrapping round); thread t does row r0 + t
    unsigned mcol;
    u64 r0, mpitch;
    DEV u64 src(u64 r) const { return brev ? bitrev(r, log_rows) : r; }
    DEV void operator()(u64 t) const { quotient_row<Q_BASE_REGS, Q_EXT_REGS>(*this, t); }
};

// One row of the quotient with NB base and NE extension registers (the program must use no more).
template <int NB, int NE> DEV void quotient_row(const QuotientK& k, u64 t) {
    u32 b[NB];
    u32 e[NE][QD];
    u32 acc[QD];
    for (int j = 0; j < QD; j++) acc[j] = 0;
    t += k.r0;  // the row's place in the selectors and the result
    u64 r = k.tbr ? bitrev(t, k.log_rows) : t;
    u64 rn = k.src((r + k.next) % k.wrap);
    u64 rc = k.src(r);
    const u32* const* sel = k.sel;
    for (u64 i = 0; i < k.n_ins; i++) {
        const u32* in = k.code + 4 * i;
        u32 o = in[0], d = in[1], x = in[2], y = in[3];
        switch (o) {
        case B_MAIN:
            b[d] = k.mcol ? k.main[(u64)x * k.mpitch + (t - k.r0) + (y ? k.next : 0)] : k.main[(y ? rn : rc) * k.mw + x];
            break;
        case B_PREP: b[d] = k.prep[(y ? rn : rc) * k.pw + x]; break;
        case B_CONST: b[d] = k.bconst[x]; break;
        case B_FIRST: b[d] = sel[0][t]; break;
        case B_LAST: b[d] = sel[1][t]; break;
        case B_TRANS: b[d] = sel[2][t]; break;
        case B_ADD: b[d] = madd(b[x], b[y]); break;
        case B_SUB: b[d] = msub(b[x], b[y]); break;
        case B_MUL: b[d] = mmul(b[x], b[y]); break;
        case B_NEG: b[d] = msub(0, b[x]); break;
        case E_PERM: {
            u64 row = k.src((y ? r + k.next : r) % k.permh) * k.permw + (u64)x * QD;
            for (int j = 0; j < QD; j++) e[d][j] = k.perm[row + j];
            break;
        }
        case E_CONST: for (int j = 0; j < QD; j++) e[d][j] = k.econst[(u64)x * QD + j]; break;
        case E_FROM_B: {
            u32 v = b[x];
            e[d][0] = v;
            for (int j = 1; j < QD; j++) e[d][j] = 0;
            break;
        }
        case E_ADD: for (int j = 0; j < QD; j++) e[d][j] = madd(e[x][j], e[y][j]); break;
        case E_SUB: for (int j = 0; j < QD; j++) e[d][j] = msub(e[x][j], e[y][j]); break;
        case E_MUL: ext_mul(e[x], e[y], e[d], k.w); break;
        case E_NEG: for (int j = 0; j < QD; j++) e[d][j] = msub(0, e[x][j]); break;
        case B_ACC: {
            u32 v = b[x];
            for (int j = 0; j < QD; j++) acc[j] = madd(acc[j], mmul(k.econst[(u64)y * QD + j], v));
            break;
        }
        case E_ACC: {
            u32 tmp[QD];
            ext_mul(k.econst + (u64)y * QD, e[x], tmp, k.w);
            for (int j = 0; j < QD; j++) acc[j] = madd(acc[j], tmp[j]);
            break;
        }
        }
    }
    u32 inv = sel[3][t];
    if (k.add_out) {
        for (int j = 0; j < QD; j++) k.out[t * QD + j] = madd(k.out[t * QD + j], mmul(acc[j], inv));
    } else {
        for (int j = 0; j < QD; j++) k.out[t * QD + j] = mmul(acc[j], inv);
    }
}

template <int NB, int NE> struct QuotientRun {
    QuotientK k;
    DEV void operator()(u64 t) const { quotient_row<NB, NE>(k, t); }
};

// The registers a program uses: one more than the highest index of each file.
static void q_regs(const u32* code, u64 n_ins, unsigned* nb, unsigned* ne) {
    unsigned b = 0, e = 0;
    auto B = [&](u32 r) { if (r + 1 > b) b = r + 1; };
    auto E = [&](u32 r) { if (r + 1 > e) e = r + 1; };
    for (u64 i = 0; i < n_ins; i++) {
        const u32* in = code + 4 * i;
        u32 o = in[0], d = in[1], x = in[2], y = in[3];
        switch (o) {
        case B_MAIN: case B_PREP: case B_CONST: case B_FIRST: case B_LAST: case B_TRANS: B(d); break;
        case B_ADD: case B_SUB: case B_MUL: B(d); B(x); B(y); break;
        case B_NEG: B(d); B(x); break;
        case E_PERM: case E_CONST: E(d); break;
        case E_FROM_B: E(d); B(x); break;
        case E_ADD: case E_SUB: case E_MUL: E(d); E(x); E(y); break;
        case E_NEG: E(d); E(x); break;
        case B_ACC: B(x); break;
        case E_ACC: E(x); break;
        default: b = Q_BASE_REGS + 1; break;
        }
    }
    *nb = b;
    *ne = e;
}

// The quotient kernel over n rows with the fewest registers the program (host copy: code) fits in: they live in
// local memory, so fewer of them means fewer cache misses.
static void launch_quotient(Slot* c, const QuotientK& k, u64 n, const u32* code) {
    unsigned nb, ne;
    q_regs(code, k.n_ins, &nb, &ne);
    if (nb <= 32 && ne <= 16) {
        QuotientRun<32, 16> q = {k};
        launch(c, q, n);
    } else if (nb <= 64 && ne <= 32) {
        QuotientRun<64, 32> q = {k};
        launch(c, q, n);
    } else {
        launch(c, k, n);
    }
}

}  // extern "C++"

// dst[t] = src[bitrev(t, log)], words words a row (bitrev is its own inverse, so this also undoes itself).
struct BitrevRowsK {
    const u32* src;
    u32* dst;
    unsigned log;
    u64 words;
    DEV void operator()(u64 i) const {
        u64 t = i / words, j = i - t * words;
        dst[i] = src[bitrev(t, log) * words + j];
    }
};

u32 p3g_quotient_limits(u32* base_regs, u32* ext_regs) {
    *base_regs = Q_BASE_REGS;
    *ext_regs = Q_EXT_REGS;
    return QD;
}

// The quotient of one AIR on the quotient domain: rows extension values of QD words into out (host memory).
// sel[0..4]: is_first_row, is_last_row, is_transition, inv_vanishing, rows values each. main and prep hold
// data_rows rows (0: rows), and the next row of row r is row (r + next) % data_rows: a piece of the quotient
// domain is given with the next rows of its last rows after it.
int p3g_quotient(u32 si, const u32* code, u64 n_ins, const u32* bconst, u64 n_bconst, const u32* econst,
                 u64 n_econst, u64 rows, u64 next, u64 data_rows, const u32* main, u64 mw, const u32* prep, u64 pw,
                 const u32* perm, u64 permw, u64 permh, const u32* const* sel, u32 w, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    if (!data_rows) data_rows = rows;
    struct Up { const void* h; u64 bytes; void* d; } up[9] = {
        {code, n_ins * 16}, {bconst, n_bconst * 4}, {econst, n_econst * QD * 4}, {main, data_rows * mw * 4},
        {prep, pw ? data_rows * pw * 4 : 0}, {perm, permh * permw * 4},
        {sel[0], rows * 4}, {sel[1], rows * 4}, {sel[2], rows * 4},
    };
    for (int i = 0; i < 9; i++) {
        up[i].d = dalloc(c, up[i].bytes);
        if (up[i].bytes) h2d(c, up[i].d, up[i].h, up[i].bytes);
    }
    u32* dinv = (u32*)dalloc(c, rows * 4);
    h2d(c, dinv, sel[3], rows * 4);
    u32* dout = (u32*)dalloc(c, rows * QD * 4);
    dsync(c);
    double t1 = now_s();
    c->t[6] += t1 - t0;
    QuotientK k = {(const u32*)up[0].d, n_ins, (const u32*)up[1].d, (const u32*)up[2].d, rows, next,
                   (const u32*)up[3].d, mw, (const u32*)up[4].d, pw, (const u32*)up[5].d, permw, permh,
                   {(const u32*)up[6].d, (const u32*)up[7].d, (const u32*)up[8].d, dinv}, w, dout, 0, 0, data_rows};
    if (!c->err) launch(c, k, rows);
    dsync(c);
    double t2 = now_s();
    c->t[7] += t2 - t1;
    d2h(c, out, dout, rows * QD * 4);
    dsync(c);
    for (int i = 0; i < 9; i++) dfree(c, up[i].d);
    dfree(c, dinv);
    dfree(c, dout);
    c->t[8] += now_s() - t2;
    return c->err;
}

// The quotient from bit-reversed LDEs already on the device (main, prep, perm: device pointers); the selectors
// come from the host. Row r of the quotient domain is row bitrev(r, log2(rows)) of each LDE.
int p3g_quotient_dev(u32 si, const u32* code, u64 n_ins, const u32* bconst, u64 n_bconst, const u32* econst,
                     u64 n_econst, u64 rows, u64 next, const u32* main, u64 mw, const u32* prep, u64 pw,
                     const u32* perm, u64 permw, const u32* const* sel, u32 w, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    struct Up { const void* h; u64 bytes; void* d; } up[7] = {
        {code, n_ins * 16}, {bconst, n_bconst * 4}, {econst, n_econst * QD * 4},
        {sel[0], rows * 4}, {sel[1], rows * 4}, {sel[2], rows * 4}, {sel[3], rows * 4},
    };
    for (int i = 0; i < 7; i++) {
        up[i].d = dalloc(c, up[i].bytes);
        if (up[i].bytes) h2d(c, up[i].d, up[i].h, up[i].bytes);
    }
    u32* dout = (u32*)dalloc(c, rows * QD * 4);
    unsigned log_rows = 0;
    while ((1ull << log_rows) < rows) log_rows++;
    double t1 = now_s();
    c->t[6] += t1 - t0;
    QuotientK k = {(const u32*)up[0].d, n_ins, (const u32*)up[1].d, (const u32*)up[2].d, rows, next,
                   main, mw, prep, pw, perm, permw, rows,
                   {(const u32*)up[3].d, (const u32*)up[4].d, (const u32*)up[5].d, (const u32*)up[6].d}, w, dout,
                   1, log_rows, rows};
    if (!c->err) launch_quotient(c, k, rows, code);
    dsync(c);
    double t2 = now_s();
    c->t[7] += t2 - t1;
    d2h(c, out, dout, rows * QD * 4);
    dsync(c);
    for (int i = 0; i < 7; i++) dfree(c, up[i].d);
    dfree(c, dout);
    c->t[8] += now_s() - t2;
    return c->err;
}

// n pieces of device memory, lens[i] words from address addrs[i], one after another into the slot's
// page-locked buffer *out_buf (total words).
struct GatherK {
    const u64* addrs;
    const u64* lens;
    const u64* offs;
    u32* out;
    DEV void operator()(u64 i) const {
        const u32* src = (const u32*)addrs[i];
        for (u64 k = 0; k < lens[i]; k++) out[offs[i] + k] = src[k];
    }
};

int p3g_gather(u32 si, const u64* addrs, const u64* lens, u64 n, u32** out_buf) {
    Slot* c = slot(si);
    c->err = 0;
    u64* offs = (u64*)malloc((n ? n : 1) * 8);
    u64 total = 0;
    for (u64 i = 0; i < n; i++) {
        offs[i] = total;
        total += lens[i];
    }
    u64* d = (u64*)dalloc(c, n * 24);
    h2d(c, d, addrs, n * 8);
    h2d(c, d + n, lens, n * 8);
    h2d(c, d + 2 * n, offs, n * 8);
    u32* dout = (u32*)dalloc(c, total * 4);
    GatherK k = {d, d + n, d + 2 * n, dout};
    if (!c->err) launch(c, k, n);
    u32* out = c->err ? 0 : pinned(c, total);
    *out_buf = out;
    if (out) d2h(c, out, dout, total * 4);
    dsync(c);
    free(offs);
    dfree(c, d);
    dfree(c, dout);
    return c->err;
}

// words of device memory into the slot's page-locked buffer *out_buf.
int p3g_download(u32 si, const u32* dev, u64 words, u32** out_buf) {
    Slot* c = slot(si);
    c->err = 0;
    u32* out = pinned(c, words);
    *out_buf = out;
    if (out) d2h(c, out, dev, words * 4);
    dsync(c);
    return c->err;
}

// ---- extension arithmetic for opening: x^8 = w; frob[k] = (w^((p-1)/8))^k, the Frobenius map's factors ----

struct Ext {
    u32 w, one;
    u32 frob[QD];
    DEV void mul(const u32* a, const u32* b, u32* c) const { ext_mul(a, b, c, w); }
    // a^-1 = a^(r-1) / N(a), r = 1 + p + ... + p^7, a^(r-1) = product of frob^k(a), k = 1..7.
    DEV void inv(const u32* a, u32* out) const {
        u32 prod[QD], t[QD];
        for (int k = 1; k < QD; k++) {
            for (int i = 0; i < QD; i++) t[i] = mmul(a[i], frob[(k * i) % QD]);
            if (k == 1) {
                for (int i = 0; i < QD; i++) prod[i] = t[i];
            } else {
                mul(prod, t, prod);
            }
        }
        u32 n[QD];
        mul(a, prod, n);
        u32 ni = mpow(n[0], (u64)P - 2, one);
        for (int i = 0; i < QD; i++) out[i] = mmul(prod[i], ni);
    }
};

// x_j = g * omega^bitrev(j, log_n)
DEV u32 coset_point(u64 j, unsigned log_n, u32 g, u32 omega, u32 one) { return mmul(g, mpow(omega, bitrev(j, log_n), one)); }

// weights[j] = x_j / (z - x_j), j < n; x_j as coset_point, or g * omega^j with nat set
struct BaryWeightsK {
    Ext E;
    u32 z[QD];
    u32 g, omega;
    unsigned log_n;
    u32* weights;
    unsigned nat;
    DEV void operator()(u64 j) const {
        u32 x = nat ? mmul(g, mpow(omega, j, E.one)) : coset_point(j, log_n, g, omega, E.one);
        u32 d[QD], di[QD];
        for (int i = 0; i < QD; i++) d[i] = z[i];
        d[0] = msub(d[0], x);
        E.inv(d, di);
        for (int i = 0; i < QD; i++) weights[j * QD + i] = mmul(di[i], x);
    }
};

#define BARY_CHUNK 1024
// partial[c][i] = sum over rows j of chunk c of weights[j] * m[j][i]
struct BaryPartialK {
    const u32* m;
    u64 width, n;
    const u32* weights;
    u32* partial;
    DEV void operator()(u64 t) const {
        u64 i = t % width, ch = t / width;
        u64 j0 = ch * BARY_CHUNK, j1 = j0 + BARY_CHUNK < n ? j0 + BARY_CHUNK : n;
        u32 acc[QD];
        for (int k = 0; k < QD; k++) acc[k] = 0;
        for (u64 j = j0; j < j1; j++) {
            u32 f = m[j * width + i];
            for (int k = 0; k < QD; k++) acc[k] = madd(acc[k], mmul(weights[j * QD + k], f));
        }
        for (int k = 0; k < QD; k++) partial[t * QD + k] = acc[k];
    }
};

struct BarySumK {
    const u32* partial;
    u64 width, chunks;
    u32* out;
    DEV void operator()(u64 i) const {
        u32 acc[QD];
        for (int k = 0; k < QD; k++) acc[k] = 0;
        for (u64 ch = 0; ch < chunks; ch++)
            for (int k = 0; k < QD; k++) acc[k] = madd(acc[k], partial[(ch * width + i) * QD + k]);
        for (int k = 0; k < QD; k++) out[i * QD + k] = acc[k];
    }
};

// For the first n rows of a device matrix (width words a row): every column's sum_j m[j][i] * x_j / (z - x_j),
// width extension values into out (host).
int p3g_bary(u32 si, const u32* m, u64 width, u64 n, u32 g, u32 omega, const u32* z, const u32* frob, u32 w,
             u32 one, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    unsigned log_n = 0;
    while ((1ull << log_n) < n) log_n++;
    u64 chunks = (n + BARY_CHUNK - 1) / BARY_CHUNK;
    u32* weights = (u32*)dalloc(c, n * QD * 4);
    u32* partial = (u32*)dalloc(c, chunks * width * QD * 4);
    u32* dout = (u32*)dalloc(c, width * QD * 4);
    Ext E;
    E.w = w;
    E.one = one;
    for (int i = 0; i < QD; i++) E.frob[i] = frob[i];
    BaryWeightsK wk;
    wk.E = E;
    for (int i = 0; i < QD; i++) wk.z[i] = z[i];
    wk.g = g;
    wk.nat = 0;
    wk.omega = omega;
    wk.log_n = log_n;
    wk.weights = weights;
    if (!c->err) launch(c, wk, n);
    BaryPartialK pk = {m, width, n, weights, partial};
    if (!c->err) launch(c, pk, chunks * width);
    BarySumK sk = {partial, width, chunks, dout};
    if (!c->err) launch(c, sk, width);
    d2h(c, out, dout, width * QD * 4);
    dsync(c);
    dfree(c, weights);
    dfree(c, partial);
    dfree(c, dout);
    return c->err;
}

// ---- opening sums over rows of matrices left in host memory (p3-fri's gpu_hook::HostOpenHooks) ----
//
// The PCS gives the device the last rows of a big matrix and sums the rest on the CPU at the same time; these
// stream the rows through the card in pieces (contiguous, through the stage buffers) and return the device's share.

// acc[i] += src[i], n extension values
struct ExtAddK {
    const u32* src;
    u32* acc;
    DEV void operator()(u64 t) const { acc[t] = madd(acc[t], src[t]); }
};

// s[j] = sum_i alpha[i] * m[j][i]
struct CompressK {
    const u32* m;
    u64 width;
    const u32* alpha;
    u32* s;
    DEV void operator()(u64 j) const {
        const u32* row = m + j * width;
        u32 acc[QD];
        for (int k = 0; k < QD; k++) acc[k] = 0;
        for (u64 i = 0; i < width; i++) {
            u32 f = row[i];
            for (int k = 0; k < QD; k++) acc[k] = madd(acc[k], mmul(alpha[i * QD + k], f));
        }
        for (int k = 0; k < QD; k++) s[j * QD + k] = acc[k];
    }
};

static u64 host_piece_rows(u64 rows, u64 width) {
    u64 r = ((u64)256 << 20) / (width * 4);
    if (r < BARY_CHUNK) r = BARY_CHUNK;
    r = r / BARY_CHUNK * BARY_CHUNK;
    return r < rows ? r : rows;
}

// For np points: out[p][i] = sum over the rows j of a host matrix (row-major, width words) of weights[p][j] * m[j][i],
// weights[p] being rows extension values in host memory. np * width extension values into out (host).
int p3g_host_dot(u32 si, const u32* m, u64 rows, u64 width, const u32* const* weights, u32 np, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    u64 pr = host_piece_rows(rows, width);
    u64 chunks = (pr + BARY_CHUNK - 1) / BARY_CHUNK;
    u32* dw = (u32*)dalloc(c, (u64)np * rows * QD * 4);
    for (u32 p = 0; p < np && !c->err; p++) h2d(c, dw + (u64)p * rows * QD, weights[p], rows * QD * 4);
    u32* dm[2] = {(u32*)dalloc(c, pr * width * 4), (u32*)dalloc(c, pr * width * 4)};
    u32* partial = (u32*)dalloc(c, chunks * width * QD * 4);
    u32* sums = (u32*)dalloc(c, width * QD * 4);
    u32* acc = (u32*)dalloc(c, (u64)np * width * QD * 4);
    dzero(c, acc, (u64)np * width * QD * 4);
    int k = 0;
    for (u64 r0 = 0; r0 < rows && !c->err; r0 += pr, k ^= 1) {
        u64 n = rows - r0 < pr ? rows - r0 : pr;
        h2d(c, dm[k], m + r0 * width, n * width * 4);
        u64 ch = (n + BARY_CHUNK - 1) / BARY_CHUNK;
        for (u32 p = 0; p < np && !c->err; p++) {
            BaryPartialK pk = {dm[k], width, n, dw + ((u64)p * rows + r0) * QD, partial};
            launch(c, pk, ch * width);
            BarySumK sk = {partial, width, ch, sums};
            launch(c, sk, width);
            ExtAddK ak = {sums, acc + (u64)p * width * QD};
            launch(c, ak, width * QD);
        }
    }
    d2h(c, out, acc, (u64)np * width * QD * 4);
    dsync(c);
    dfree(c, dw);
    dfree(c, dm[0]);
    dfree(c, dm[1]);
    dfree(c, partial);
    dfree(c, sums);
    dfree(c, acc);
    c->t[14] += now_s() - t0;
    return c->err;
}

// out[j] = sum_i alpha[i] * m[j][i] for every row j of a host matrix (row-major, width words); alpha: width extension
// values. rows extension values into out (host).
int p3g_host_compress(u32 si, const u32* m, u64 rows, u64 width, const u32* alpha, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    u64 pr = host_piece_rows(rows, width);
    u32* da = (u32*)dalloc(c, width * QD * 4);
    h2d(c, da, alpha, width * QD * 4);
    u32* dm[2] = {(u32*)dalloc(c, pr * width * 4), (u32*)dalloc(c, pr * width * 4)};
    u32* ds = (u32*)dalloc(c, rows * QD * 4);
    int k = 0;
    for (u64 r0 = 0; r0 < rows && !c->err; r0 += pr, k ^= 1) {
        u64 n = rows - r0 < pr ? rows - r0 : pr;
        h2d(c, dm[k], m + r0 * width, n * width * 4);
        CompressK ck = {dm[k], width, da, ds + r0 * QD};
        launch(c, ck, n);
    }
    d2h(c, out, ds, rows * QD * 4);
    dsync(c);
    dfree(c, da);
    dfree(c, dm[0]);
    dfree(c, dm[1]);
    dfree(c, ds);
    c->t[15] += now_s() - t0;
    return c->err;
}

// One term of a reduced opening (p3-fri's gpu_hook::ReduceTerm).
struct Term {
    const u32* m;
    u64 width;
    u64 point;
    u32 coeff[QD];
    u32 y[QD];
};

#define MAX_POINTS 8
// reduced[j] = sum over terms of coeff * (y - sum_i alpha^i m[j][i]) / (z_point - x_j)
struct ReduceK {
    Ext E;
    const Term* terms;
    u64 n_terms;
    const u32* points;
    u64 n_points;
    const u32* alpha_pows;
    u32 g, omega;
    unsigned log_h;
    u32* out;
    DEV void operator()(u64 j) const {
        u32 x = coset_point(j, log_h, g, omega, E.one);
        u32 inv[MAX_POINTS][QD];
        for (u64 p = 0; p < n_points; p++) {
            u32 d[QD];
            for (int i = 0; i < QD; i++) d[i] = points[p * QD + i];
            d[0] = msub(d[0], x);
            E.inv(d, inv[p]);
        }
        u32 acc[QD];
        for (int k = 0; k < QD; k++) acc[k] = 0;
        for (u64 t = 0; t < n_terms; t++) {
            const Term& tm = terms[t];
            const u32* row = tm.m + j * tm.width;
            u32 s[QD];
            for (int k = 0; k < QD; k++) s[k] = 0;
            for (u64 i = 0; i < tm.width; i++) {
                u32 f = row[i];
                for (int k = 0; k < QD; k++) s[k] = madd(s[k], mmul(alpha_pows[i * QD + k], f));
            }
            u32 v[QD], u[QD];
            for (int k = 0; k < QD; k++) v[k] = msub(tm.y[k], s[k]);
            E.mul(tm.coeff, v, u);
            E.mul(u, inv[tm.point], v);
            for (int k = 0; k < QD; k++) acc[k] = madd(acc[k], v[k]);
        }
        for (int k = 0; k < QD; k++) out[j * QD + k] = acc[k];
    }
};

int p3g_reduce(u32 si, u64 h, u32 g, u32 omega, const u32* points, u64 n_points, const u32* alpha_pows,
               u64 n_alpha, const Term* terms, u64 n_terms, const u32* frob, u32 w, u32 one, u32** out_buf) {
    Slot* c = slot(si);
    c->err = 0;
    if (n_points > MAX_POINTS) return 1;
    unsigned log_h = 0;
    while ((1ull << log_h) < h) log_h++;
    u32* dpoints = (u32*)dalloc(c, n_points * QD * 4);
    h2d(c, dpoints, points, n_points * QD * 4);
    u32* dalpha = (u32*)dalloc(c, n_alpha * QD * 4);
    h2d(c, dalpha, alpha_pows, n_alpha * QD * 4);
    Term* dterms = (Term*)dalloc(c, n_terms * sizeof(Term));
    h2d(c, dterms, terms, n_terms * sizeof(Term));
    u32* dout = (u32*)dalloc(c, h * QD * 4);
    ReduceK k;
    k.E.w = w;
    k.E.one = one;
    for (int i = 0; i < QD; i++) k.E.frob[i] = frob[i];
    k.terms = dterms;
    k.n_terms = n_terms;
    k.points = dpoints;
    k.n_points = n_points;
    k.alpha_pows = dalpha;
    k.g = g;
    k.omega = omega;
    k.log_h = log_h;
    k.out = dout;
    if (!c->err) launch(c, k, h);
    u32* out = c->err ? 0 : pinned(c, h * QD);
    *out_buf = out;
    if (out) d2h(c, out, dout, h * QD * 4);
    dsync(c);
    dfree(c, dpoints);
    dfree(c, dalpha);
    dfree(c, dterms);
    dfree(c, dout);
    return c->err;
}

// The slot's page-locked input buffer, at least `words` long (kept for the next call), or null.
u32* p3g_qpin(u32 si, u64 words) {
    Slot* c = slot(si);
    if (words > c->qpin_words) {
        if (c->qpin) hfree_pinned(c->qpin);
        c->qpin = (u32*)halloc_pinned(words * 4);
        c->qpin_words = c->qpin ? words : 0;
    }
    return c->qpin;
}

void p3g_times(double* out) {
    for (int i = 0; i < 16; i++) {
        out[i] = 0;
        for (int k = 0; k < MAX_SLOTS; k++) out[i] += g_slot[k].t[i];
    }
}

}  // extern "C"
// ---- the block circuit's BLAKE2s table, built on the device ----
//
// p3-circuit-prover's Blake2sCompressAir::trace_to_matrix: per compression (28 input words: block, chaining value,
// t0, t1, f0, f1) B2_ROWS rows of p3-blake2s-circuit-air's Blake2sRoundRowCols (one round a row), then 16 bus
// columns; rows past the compressions are zero. A warp makes one row: lane 0 runs the compression up to the row's
// round into a word image of the row in shared memory, then the lanes write its columns, each a bit or a 16-bit
// half of one image word (cmap), so the writes are coalesced.
#define B2_ROWS 10
#define B2_STATE 272
#define B2_MAIN 1952
#define B2_WIDTH (B2_MAIN + 16)
#define B2_IMG 164
enum { IMG_IN = 0, IMG_ROUND = 16, IMG_M = 80, IMG_MV = 96, IMG_H = 112, IMG_SCR = 120, IMG_OUT = 128, IMG_INP = 136 };
// B2_SIGMA and B2_IV: the tables above (constant memory on a GPU, which only device code can read).
#if defined(__CUDACC__) && !defined(__CUDA_ARCH__)
#define SIGMA_AT(r, i) B2_SIGMA_HOST[r][i]
#define IV_AT(i) B2_IV_HOST[i]
#else
#define SIGMA_AT(r, i) B2_SIGMA[r][i]
#define IV_AT(i) B2_IV[i]
#endif
// Half a quarter round on state words (a, b, c, d) = st[ia], st[ib], st[ic], st[id]; st is [row][col] flattened.
FN void b2_half(u32* st, int ia, int ib, int ic, int id, u32 m, bool second) {
    unsigned r1 = second ? 8 : 16, r2 = second ? 7 : 12;
    u32 a = st[ia] + st[ib] + m;
    u32 d = rotr32(st[id] ^ a, r1);
    u32 c = st[ic] + d;
    u32 b = rotr32(st[ib] ^ c, r2);
    st[ia] = a; st[ib] = b; st[ic] = c; st[id] = d;
}
// One round; with save set, the state after each of its four steps goes to save[0..64], word k at save[k * S].
template <int S = 1> FN void b2_round(u32* st, const u32* mv, u32* save) {
    for (int i = 0; i < 4; i++) b2_half(st, i, 4 + i, 8 + i, 12 + i, mv[2 * i], false);
    if (save) for (int k = 0; k < 16; k++) save[k * S] = st[k];
    for (int i = 0; i < 4; i++) b2_half(st, i, 4 + i, 8 + i, 12 + i, mv[2 * i + 1], true);
    if (save) for (int k = 0; k < 16; k++) save[(16 + k) * S] = st[k];
    for (int i = 0; i < 4; i++)
        b2_half(st, i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4, mv[8 + 2 * i], false);
    if (save) for (int k = 0; k < 16; k++) save[(32 + k) * S] = st[k];
    for (int i = 0; i < 4; i++)
        b2_half(st, i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4, mv[9 + 2 * i], true);
    if (save) for (int k = 0; k < 16; k++) save[(48 + k) * S] = st[k];
}
// The word image of row p of the compression with input inp[28].
template <int S = 1> FN void b2_image(const u32* inp, unsigned p, u32* W) {
    u32 st[16];
    for (int i = 0; i < 8; i++) st[i] = inp[16 + i];
    for (int i = 0; i < 4; i++) { st[8 + i] = IV_AT(i); st[12 + i] = IV_AT(4 + i) ^ inp[24 + i]; }
    u32 mv[16];
    for (unsigned r = 0; r < p; r++) {
        for (int i = 0; i < 16; i++) mv[i] = inp[SIGMA_AT(r, i)];
        b2_round<S>(st, mv, 0);
    }
    for (int k = 0; k < 16; k++) W[(IMG_IN + k) * S] = st[k];
    for (int i = 0; i < 16; i++) mv[i] = inp[SIGMA_AT(p, i)];
    b2_round<S>(st, mv, W + IMG_ROUND * S);
    for (int i = 0; i < 16; i++) { W[(IMG_M + i) * S] = inp[i]; W[(IMG_MV + i) * S] = mv[i]; }
    for (int i = 0; i < 8; i++) W[(IMG_H + i) * S] = inp[16 + i];
    u32 scr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (p == 0) {
        for (int w = 0; w < 4; w++) { scr[w] = inp[24 + w]; scr[4 + w] = inp[w]; }
    } else if (p == 1) {
        for (int k = 0; k < 8; k++) scr[k] = inp[4 + k];
    } else if (p == 2) {
        for (int k = 0; k < 4; k++) scr[k] = inp[12 + k];
    }
    if (p == B2_ROWS - 1)
        for (int i = 0; i < 4; i++) { scr[i] = st[8 + i]; scr[4 + i] = st[i] ^ st[8 + i]; }
    for (int k = 0; k < 8; k++) W[(IMG_SCR + k) * S] = scr[k];
    for (int w = 0; w < 8; w++) {
        u32 x = w < 4 ? scr[4 + w] : st[4 + (w - 4)] ^ st[12 + (w - 4)];
        W[(IMG_OUT + w) * S] = inp[16 + w] ^ x;
    }
    for (int i = 0; i < 28; i++) W[(IMG_INP + i) * S] = inp[i];
}
// Column codes: image word << 6 | kind, kind 0..31 a bit, 32 the low half, 33 the high half, 34 zero.
static unsigned short g_cmap[B2_ROWS][B2_WIDTH];
static void b2_cmap_build(void) {
    for (unsigned p = 0; p < B2_ROWS; p++) {
        unsigned short* m = g_cmap[p];
        unsigned c = 0;
        auto limbs = [&](unsigned word) { m[c++] = (unsigned short)(word << 6 | 32); m[c++] = (unsigned short)(word << 6 | 33); };
        auto bits = [&](unsigned word) { for (unsigned b = 0; b < 32; b++) m[c++] = (unsigned short)(word << 6 | b); };
        auto state = [&](unsigned base) {
            for (int i = 0; i < 4; i++) limbs(base + i);
            for (int i = 0; i < 4; i++) bits(base + 4 + i);
            for (int i = 0; i < 4; i++) limbs(base + 8 + i);
            for (int i = 0; i < 4; i++) bits(base + 12 + i);
        };
        state(IMG_IN);
        for (int k = 0; k < 4; k++) state(IMG_ROUND + 16 * k);
        for (int i = 0; i < 16; i++) limbs(IMG_M + i);
        for (int i = 0; i < 16; i++) limbs(IMG_MV + i);
        for (int i = 0; i < 8; i++) bits(IMG_H + i);
        for (int i = 0; i < 8; i++) bits(IMG_SCR + i);
        for (int i = 0; i < 8; i++) limbs(IMG_OUT + i);
        for (unsigned s2 = 0; s2 < 16; s2++) {
            int in = -1, out = -1;
            if (p == B2_ROWS - 1) out = (int)s2;
            else if (p == 0) in = s2 < 8 ? 48 + s2 : s2 - 8;
            else if (p == 1) in = 8 + s2;
            else if (p == 2) in = s2 < 8 ? 24 + s2 : 32 + s2 - 8;
            else if (p == 3 && s2 < 8) in = 40 + s2;
            if (in >= 0) m[c++] = (unsigned short)((IMG_INP + in / 2) << 6 | (32 + in % 2));
            else if (out >= 0) m[c++] = (unsigned short)((IMG_OUT + out / 2) << 6 | (32 + out % 2));
            else m[c++] = 34;
        }
    }
}
FN u32 b2_cell(unsigned short code, const u32* W, u32 one, u32 r2, unsigned stride = 1) {
    unsigned kind = code & 63;
    u32 v = W[(code >> 6) * stride];
    if (kind < 32) return (v >> kind) & 1 ? one : 0;
    if (kind == 32) return mmul(v & 0xffff, r2);
    if (kind == 33) return mmul(v >> 16, r2);
    return 0;
}
#ifdef __CUDACC__
// Each warp makes 32 rows: every lane builds one row's image in shared memory (word k of lane l's at
// k * B2_WS + l), then the warp writes the rows' cells, neighbouring lanes on neighbouring columns.
#define B2_WS 33
#define B2_WARPS 2
__global__ void __launch_bounds__(32 * B2_WARPS) b2_trace_kernel(const u32* in, u64 rows, u32* out,
                                                                const unsigned short* cmap, u32 one, u32 r2,
                                                                unsigned c0 = 0, unsigned cw = B2_WIDTH) {
    __shared__ u32 sh[B2_WARPS][B2_IMG * B2_WS];
    unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    u32* img = sh[warp];
    u64 r0 = ((u64)blockIdx.x * B2_WARPS + warp) * 32;
    if (r0 >= rows) return;
    u64 r = r0 + lane;
    if (r < rows) {
        u64 op = r / B2_ROWS;
        b2_image<B2_WS>(in + op * 28, (unsigned)(r - op * B2_ROWS), img + lane);
    }
    __syncwarp();
    unsigned nr = rows - r0 < 32 ? (unsigned)(rows - r0) : 32;
    for (unsigned k = 0; k < nr; k++) {
        u64 rk = r0 + k;
        const unsigned short* m = cmap + (unsigned)(rk % B2_ROWS) * B2_WIDTH + c0;
        u32* o = out + rk * cw;
        for (unsigned c = lane; c < cw; c += 32) o[c] = b2_cell(m[c], img + k, one, r2, B2_WS);
    }
}
static void b2_trace(cudaStream_t st, const u32* in, u64 rows, u32* out, const unsigned short* cmap, u32 one, u32 r2,
                     unsigned c0 = 0, unsigned cw = B2_WIDTH) {
    b2_trace_kernel<<<(unsigned)((rows + 32 * B2_WARPS - 1) / (32 * B2_WARPS)), 32 * B2_WARPS, 0, st>>>(
        in, rows, out, cmap, one, r2, c0, cw);
}
#endif

extern "C" {
// The BLAKE2s table of n_ops compressions (28 words each, host memory) at height rows, made on the device and
// left there for the next p3g_lde of this slot (with blowup 2^added_bits; on a GPU it is made in the LDE's buffer). With out set, copied to out (height * B2_WIDTH words) instead, to
// check it. Non-zero on failure.
int p3g_blake2s_table(u32 si, const u32* inputs, u64 n_ops, u64 height, unsigned added_bits, u32 one, u32 r2,
                      u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    static std::once_flag once;
    std::call_once(once, b2_cmap_build);
    u64 rows = n_ops * B2_ROWS;
    if (rows > height) return 1;
    u32* base = 0;
    u32* d;
#ifdef __CUDACC__
    if (!out) {
        // made in the last block of the LDE's buffer, which p3g_lde then fills in place
        base = (u32*)dalloc(c, (height << added_bits) * B2_WIDTH * 4);
        d = base ? base + ((height << added_bits) - height) * B2_WIDTH : 0;
    } else
#endif
        d = (u32*)dalloc(c, height * B2_WIDTH * 4);
#ifdef __CUDACC__
    static unsigned short* dmap = 0;
    static std::mutex mu;
    {
        std::lock_guard<std::mutex> g(mu);
        if (!dmap) {
            if (cudaMalloc(&dmap, sizeof(g_cmap)) != cudaSuccess) { cudaGetLastError(); dmap = 0; c->err = 1; }
            else cudaMemcpy(dmap, g_cmap, sizeof(g_cmap), cudaMemcpyHostToDevice);
        }
    }
    u32* din = (u32*)dalloc(c, n_ops * 28 * 4);
    h2d_direct(c, din, inputs, n_ops * 28 * 4);
    if (!c->err && height > rows) dzero(c, d + rows * B2_WIDTH, (height - rows) * B2_WIDTH * 4);
    if (!c->err && rows) {
        b2_trace(c->s, din, rows, d, dmap, one, r2);
        if (cudaGetLastError() != cudaSuccess) c->err = 1;
    }
    dfree(c, din);
#else
    if (d) {
        memset(d, 0, height * B2_WIDTH * 4);
        u32 img[B2_IMG];
        for (u64 r = 0; r < rows; r++) {
            u64 op = r / B2_ROWS;
            unsigned p = (unsigned)(r % B2_ROWS);
            b2_image(inputs + op * 28, p, img);
            for (unsigned col = 0; col < B2_WIDTH; col++) d[r * B2_WIDTH + col] = b2_cell(g_cmap[p][col], img, one, r2);
        }
    }
#endif
    if (getenv("P3GPU_PROFILE")) {
        double t0 = now_s();
        dsync(c);
        fprintf(stderr, "p3gpu blake2s table: %llu rows, waited %.3f s at the end\n", (unsigned long long)rows, now_s() - t0);
    }
    if (out && !c->err) d2h(c, out, d, height * B2_WIDTH * 4);
    dsync(c);
    if (c->err || out) {
        dfree(c, base ? base : d);
        return c->err;
    }
    c->dev_in = d;
    c->dev_big = base;
    return 0;
}
}

// ---- the BLAKE2s table's LDE, out of place, a few columns at a time ----
//
// The table is made and extended in column slices: each slice's table (h rows) goes to a scratch buffer, gets all
// but the last pass of its inverse NTT there, and then one kernel (lde_emit_kernel) does the last inverse pass, the
// twist and the first forward pass of every block, writing the slice's columns of the LDE. A tile of that last
// inverse pass (2^k consecutive rows) holds exactly the coefficients the first forward pass of a block needs for
// one group: position t holds coefficient l * S + lo, l = bitrev_k(t), lo = bitrev(chunk), S = h / 2^k. The other
// forward passes then run over the whole LDE. Nothing is permuted in device memory, and the table never shares
// the card with a whole copy of itself.
#ifdef __CUDACC__
#ifndef EMIT_THREADS
#define EMIT_THREADS 512  // two blocks an SM, so one block's loads overlap the other's arithmetic
#endif
#define EMIT_PER (NTT_TILE * (1 << NTT_LOG) / EMIT_THREADS)
#define EMIT_MINB (EMIT_THREADS <= 512 ? 2 : 1)  // blocks an SM should hold
// The twist factor of coefficient i = l S + lo in block j is c^i, c = shift g_big^bitrev(j): c^lo (one a tile)
// times (c^S)^l, which depends on j and l only: tl[j << k | l].
struct TwistRowsK {
    u32* tl;
    const u32* sp;
    const u32* gp;
    u64 S, big;
    unsigned k, added;
    DEV void operator()(u64 t) const {
        u64 j = t >> k, l = t & ((1ull << k) - 1), i = l * S;
        tl[t] = mmul(sp[i], gp[(bitrev(j, added) * i) & (big - 1)]);
    }
};

__global__ void __launch_bounds__(EMIT_THREADS, EMIT_MINB) lde_emit_kernel(const u32* tmp, unsigned cw, u32* out, unsigned W, unsigned c0, unsigned log_h,
                                unsigned k, const u32* itw, const u32* ftw, const u32* sp, const u32* gp,
                                unsigned added, u32 inv_h, unsigned col_groups, const u32* tl) {
    extern __shared__ u32 t[];
    u32* itl = t + (NTT_TILE << k);  // the inverse pass's twiddles, then the forward pass's
    u32* ftl = itl + (2u << k);
    u32* twl = itl;  // the twist factors, once the inverse pass is done with its twiddles
    u32 rows = 1u << k;
    u32 chunk = blockIdx.x / col_groups;
    unsigned cg = blockIdx.x - chunk * col_groups;
    unsigned cc0 = cg * NTT_TILE;
    unsigned cols = cw - cc0 < NTT_TILE ? cw - cc0 : NTT_TILE;
    unsigned log_S = log_h - k, log_big = log_h + added;
    u64 h = 1ull << log_h, big = h << added;
    // load the chunk (rows chunk * 2^k ..), then the last inverse pass: half-sizes 2^(k-1) .. 1, stride 1
    u64 base = (u64)chunk << k;
    for (u32 e = threadIdx.x; e < rows * NTT_TILE; e += blockDim.x) {
        u32 l = e / NTT_TILE, cc = e % NTT_TILE;
        t[e] = cc < cols ? tmp[(base + l) * cw + cc0 + cc] : 0;
    }
    __syncthreads();
    if (TWS) {
        tile_twiddles(itl, k, itw, log_h, 0, 0);
        tile_twiddles(ftl, k, ftw, log_big, log_S, bitrev(chunk, log_S));
    }
    __syncthreads();
    if (TWS) tile_stages<NTT_TILE, NTT_TILE, 0, 1>(t, k, itl, log_h, 0, 0);
    else tile_stages(t, k, itw, log_h, 0, 0);
    // the coefficients, by natural local index l, in registers (EMIT_PER a thread)
    u64 lo = bitrev(chunk, log_S);
    u32 coef[EMIT_PER];
#pragma unroll
    for (int q = 0; q < EMIT_PER; q++) {
        u32 e = threadIdx.x + q * EMIT_THREADS;
        coef[q] = t[(u32)bitrev(e / NTT_TILE, k) * NTT_TILE + e % NTT_TILE];
    }
    for (u64 j = 0; j < (1ull << added); j++) {
        __syncthreads();
        u64 jr = bitrev(j, added);
        u32 a = mmul(mmul(sp[lo], gp[(jr * lo) & (big - 1)]), inv_h);
        const u32* tlj = tl + (j << k);
        for (u32 l = threadIdx.x; l < rows; l += blockDim.x) twl[l] = mmul(a, tlj[l]);
        __syncthreads();
#pragma unroll
        for (int q = 0; q < EMIT_PER; q++) {
            u32 e = threadIdx.x + q * EMIT_THREADS;
            t[e] = mmul(coef[q], twl[e / NTT_TILE]);
        }
        __syncthreads();
        // the first forward pass of block j: half-sizes 2^(k-1) S .. S
        if (TWS) tile_stages<NTT_TILE, NTT_TILE, 0, 1>(t, k, ftl, log_big, log_S, lo);
        else tile_stages(t, k, ftw, log_big, log_S, lo);
        for (u32 e = threadIdx.x; e < rows * NTT_TILE; e += blockDim.x) {
            u32 l = e / NTT_TILE, cc = e % NTT_TILE;
            if (cc < cols) out[(j * h + ((u64)l << log_S) + lo) * W + c0 + cc0 + cc] = t[e];
        }
    }
}

// DIF passes of an NTT of size n with half-sizes from 2^log_top down, `stages` of them, in place.
static void dif_passes(Slot* c, u32* d, u64 n, u64 w, const u32* dtw, unsigned log_top, unsigned stages) {
    unsigned log_n = ilog2(n);
    unsigned passes = (stages + NTT_LOG - 1) / NTT_LOG;
    unsigned col_groups = (unsigned)((w + NTT_TILE - 1) / NTT_TILE);
    TwistSrc src = {0, 0, 0, 0, 0, 0};
    while (stages > 0 && !c->err) {
        unsigned k = (stages + passes - 1) / passes;
        u64 blocks = (n >> k) * col_groups;
        unsigned threads = (1u << k) * NTT_TILE / 2 < NTT_THREADS ? (1u << k) * NTT_TILE / 2 : NTT_THREADS;
        dif_pass_kernel<<<(unsigned)blocks, threads, (size_t)(4u << k) * (NTT_TILE + 2), c->s>>>(d, dtw, log_n, w,
                                                                                                 log_top, k, col_groups,
                                                                                                 src, 0);
        if (cudaGetLastError() != cudaSuccess) c->err = 1;
        log_top -= k;
        stages -= k;
        passes--;
    }
}

// The last forward pass (2^NTT_LOG consecutive rows a block, stride 1) fused with the leaf hashes: the block takes
// its rows FL_C columns (64 bytes) at a time, does the pass's stages on them in shared memory, writes them back,
// and each thread absorbs its row's piece into that row's BLAKE2s state. The leaves then cost no second read of
// the LDE. Needs a width that is a multiple of FL_C and 16-byte aligned rows.
#define FL_C 16
#define FL_S 17  // row stride in shared memory: odd, so threads reading their own rows hit different banks
#define FL_THREADS (1 << NTT_LOG)
__global__ void __launch_bounds__(FL_THREADS, 1) last_pass_leaf_kernel(u32* x, const u32* tw, unsigned log_n,
                                                                       unsigned W, u32* leaves) {
    extern __shared__ u32 t[];
    const u32 rows = 1u << NTT_LOG;
    u32* twl = t + rows * FL_S;
    u64 base = (u64)blockIdx.x << NTT_LOG;
    u32 h[8], blk[16];
    b2_init(h);
    unsigned chunks = W / FL_C;
    if (TWS) tile_twiddles(twl, NTT_LOG, tw, log_n, 0, 0);
    for (unsigned ch = 0; ch < chunks; ch++) {
        unsigned c0 = ch * FL_C;
        for (u32 e = threadIdx.x; e < rows * (FL_C / 4); e += FL_THREADS) {
            u32 l = e / (FL_C / 4), p = e % (FL_C / 4);
            uint4 q = *(const uint4*)(x + (base + l) * W + c0 + 4 * p);
            u32* d = t + l * FL_S + 4 * p;
            d[0] = q.x; d[1] = q.y; d[2] = q.z; d[3] = q.w;
        }
        __syncthreads();
        if (TWS) tile_stages<FL_C, FL_S, 0, 1>(t, NTT_LOG, twl, log_n, 0, 0);
        else tile_stages<FL_C, FL_S>(t, NTT_LOG, tw, log_n, 0, 0);
        for (u32 e = threadIdx.x; e < rows * (FL_C / 4); e += FL_THREADS) {
            u32 l = e / (FL_C / 4), p = e % (FL_C / 4);
            const u32* d = t + l * FL_S + 4 * p;
            *(uint4*)(x + (base + l) * W + c0 + 4 * p) = make_uint4(d[0], d[1], d[2], d[3]);
        }
#pragma unroll
        for (int k = 0; k < 16; k++) blk[k] = t[threadIdx.x * FL_S + k];
        b2_compress(h, blk, (u64)(c0 + FL_C) * 4, ch + 1 == chunks);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TD; j++) leaves[(base + threadIdx.x) * TD + j] = h[j];
}

// The same, but once each thread has its row's 16 words in registers the next chunk is copied into the tile
// (cp.async) while the rows are hashed. The tile rows are 16 words, swizzled (SW = 2) so the copies stay 16-byte
// aligned and 16-byte reads of whole rows stay free of bank conflicts.
__device__ __forceinline__ void fl_fetch(u32* t, const u32* x, u64 base, unsigned W, unsigned c0) {
    for (u32 e = threadIdx.x; e < (1u << NTT_LOG) * (FL_C / 4); e += FL_THREADS) {
        u32 l = e / (FL_C / 4), p = e % (FL_C / 4);
        unsigned sa = (unsigned)__cvta_generic_to_shared(t + tpos<FL_C, 2>(l, 4 * p));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(x + (base + l) * W + c0 + 4 * p));
    }
    asm volatile("cp.async.commit_group;\n" ::);
}
__global__ void __launch_bounds__(FL_THREADS, 1) last_pass_leaf_pf_kernel(u32* x, const u32* tw, unsigned log_n,
                                                                          unsigned W, u32* leaves) {
    extern __shared__ u32 t[];
    const u32 rows = 1u << NTT_LOG;
    u32* twl = t + rows * FL_C;
    u64 base = (u64)blockIdx.x << NTT_LOG;
    u32 h[8], blk[16];
    b2_init(h);
    unsigned chunks = W / FL_C;
    tile_twiddles(twl, NTT_LOG, tw, log_n, 0, 0);
    fl_fetch(t, x, base, W, 0);
    for (unsigned ch = 0; ch < chunks; ch++) {
        unsigned c0 = ch * FL_C;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        tile_stages<FL_C, FL_C, 2, 1>(t, NTT_LOG, twl, log_n, 0, 0);
        for (u32 e = threadIdx.x; e < rows * (FL_C / 4); e += FL_THREADS) {
            u32 l = e / (FL_C / 4), p = e % (FL_C / 4);
            *(uint4*)(x + (base + l) * W + c0 + 4 * p) = *(const uint4*)(t + tpos<FL_C, 2>(l, 4 * p));
        }
#pragma unroll
        for (int p = 0; p < 4; p++) {
            uint4 q = *(const uint4*)(t + tpos<FL_C, 2>(threadIdx.x, 4 * p));
            blk[4 * p] = q.x; blk[4 * p + 1] = q.y; blk[4 * p + 2] = q.z; blk[4 * p + 3] = q.w;
        }
        __syncthreads();
        if (ch + 1 < chunks) fl_fetch(t, x, base, W, c0 + FL_C);
        b2_compress(h, blk, (u64)(c0 + FL_C) * 4, ch + 1 == chunks);
    }
#pragma unroll
    for (int j = 0; j < TD; j++) leaves[(base + threadIdx.x) * TD + j] = h[j];
}
#endif

extern "C" {
// The LDE of the BLAKE2s table of n_ops compressions (as p3g_blake2s_table), made out of place in column slices
// of at most slice_cols columns, left on the device: *dev_out, (h << added_bits) rows by B2_WIDTH, bit-reversed
// row order, as p3g_lde with keep. Non-zero on failure.
int p3g_blake2s_lde(u32 si, const u32* inputs, u64 n_ops, u64 h, unsigned added_bits, u32 shift, u32 g_small,
                    u32 g_big, u32 one, u32 r2, unsigned slice_cols, u32** dev_out) {
    Slot* c = slot(si);
    c->err = 0;
    *dev_out = 0;
#ifdef __CUDACC__
    static std::once_flag once;
    std::call_once(once, b2_cmap_build);
    static unsigned short* dmap = 0;
    static std::mutex mu;
    {
        std::lock_guard<std::mutex> g(mu);
        if (!dmap) {
            if (cudaMalloc(&dmap, sizeof(g_cmap)) != cudaSuccess) { cudaGetLastError(); return 1; }
            cudaMemcpy(dmap, g_cmap, sizeof(g_cmap), cudaMemcpyHostToDevice);
        }
    }
    static const int prof = getenv("P3GPU_PROFILE") != 0;
    double p0 = prof ? now_s() : 0;
    unsigned log_h = ilog2(h);
    u64 rows = n_ops * B2_ROWS, big = h << added_bits;
    if (rows > h || log_h < 1) return 1;
    const unsigned W = B2_WIDTH;
    slice_cols = (slice_cols + NTT_TILE - 1) / NTT_TILE * NTT_TILE;
    if (slice_cols == 0 || slice_cols > W) slice_cols = W;
    // passes: the first forward pass and the last inverse pass have k stages
    unsigned passes = (log_h + NTT_LOG - 1) / NTT_LOG;
    unsigned k = (log_h + passes - 1) / passes;
    u32 hm = one;
    for (unsigned i = 0; i < log_h; i++) hm = madd(hm, hm);
    u32 inv_h = mpow(hm, (u64)P - 2, one);
    const u32* itw = powers(c, h / 2, mpow(g_small, h - 1, one), one);
    const u32* sp = c->err ? 0 : powers(c, h, shift, one);
    const u32* gp = c->err ? 0 : powers(c, big, g_big, one);
    u32* out = (u32*)dalloc(c, big * W * 4);
    u32* tmp = (u32*)dalloc(c, h * slice_cols * 4);
    static const int prof2 = getenv("P3GPU_PROFILE_STEPS") != 0;
    double q0 = 0;
    auto step = [&](const char* what) {
        if (!prof2) return;
        dsync(c);
        double q1 = now_s();
        if (q0) fprintf(stderr, "    %s: %.4f s\n", what, q1 - q0);
        q0 = q1;
    };
    step("");
    u32* din = (u32*)dalloc(c, (n_ops ? n_ops : 1) * 28 * 4);
    h2d_direct(c, din, inputs, n_ops * 28 * 4);
    step("inputs to the card");
    u32* tl = (u32*)dalloc(c, ((u64)1 << (added_bits + k)) * 4);
    if (!c->err) {
        TwistRowsK trk = {tl, sp, gp, h >> k, big, k, added_bits};
        launch(c, trk, (u64)1 << (added_bits + k));
    }
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(lde_emit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (4 << NTT_LOG) * (NTT_TILE + 4));
        attr = true;
    }
    for (unsigned c0 = 0; c0 < W && !c->err; c0 += slice_cols) {
        unsigned cw = W - c0 < slice_cols ? W - c0 : slice_cols;
        if (h > rows) dzero(c, tmp + rows * cw, (h - rows) * cw * 4);
        if (rows) {
            b2_trace(c->s, din, rows, tmp, dmap, one, r2, c0, cw);
            if (cudaGetLastError() != cudaSuccess) c->err = 1;
        }
        step("table slice");
        // the inverse NTT's passes but the last
        if (log_h > k) dif_passes(c, tmp, h, cw, itw, log_h - 1, log_h - k);
        step("inverse passes but the last");
        unsigned col_groups = (cw + NTT_TILE - 1) / NTT_TILE;
        u64 blocks = (h >> k) * col_groups;
        if (k != NTT_LOG) {  // the kernel's registers assume full tiles; smaller tables take the in-place path
            c->err = 1;
            break;
        }
        unsigned threads = EMIT_THREADS;
        lde_emit_kernel<<<(unsigned)blocks, threads, (size_t)(4u << k) * (NTT_TILE + 4), c->s>>>(
            tmp, cw, out, W, c0, log_h, k, itw, gp, sp, gp, added_bits, inv_h, col_groups, tl);
        step("fused pass");
        // Waiting for each slice keeps runs steady: queued back to back, about half the processes ran this phase at
        // half speed (0.20 s instead of 0.11 s), for reasons not found yet.
        dsync(c);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            if (prof) fprintf(stderr, "p3gpu blake2s lde: %s\n", cudaGetErrorString(e));
            c->err = 1;
        }
    }
    dfree(c, din);
    dfree(c, tmp);
    dfree(c, tl);
    dsync(c);
    double p1 = prof ? now_s() : 0;
    // the other forward passes, over every block; when that is one pass of NTT_LOG stages it also makes the leaves
    static const int fuse = getenv("P3GPU_NO_FUSED_LEAF") == 0;
    if (!c->err && fuse && log_h - k == NTT_LOG && W % FL_C == 0) {
        u32* lv = (u32*)dalloc(c, big * TD * 4);
        static bool fattr = false;
        if (!fattr) {
            cudaFuncSetAttribute(last_pass_leaf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (4 << NTT_LOG) * (FL_S + 2));
            cudaFuncSetAttribute(last_pass_leaf_pf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (4 << NTT_LOG) * (FL_C + 2));
            fattr = true;
        }
        static const int pf = getenv("P3GPU_FL_NOPF") == 0;
        if (!c->err && pf) {
            last_pass_leaf_pf_kernel<<<(unsigned)(big >> NTT_LOG), FL_THREADS, (size_t)(4 << NTT_LOG) * (FL_C + 2),
                                       c->s>>>(out, gp, ilog2(big), W, lv);
        } else if (!c->err) {
            last_pass_leaf_kernel<<<(unsigned)(big >> NTT_LOG), FL_THREADS, (size_t)(4 << NTT_LOG) * (FL_S + 2), c->s>>>(
                out, gp, ilog2(big), W, lv);
        }
        if (!c->err) {
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                if (prof) fprintf(stderr, "p3gpu blake2s lde, last pass: %s\n", cudaGetErrorString(e));
                c->err = 1;
                dfree(c, lv);
            } else {
                c->leaves = lv;
            }
        }
    } else if (!c->err && log_h > k) {
        dif_passes(c, out, big, W, gp, log_h - 1 - k, log_h - k);
    }
    dsync(c);
    if (prof)
        fprintf(stderr, "p3gpu blake2s lde 2^%u x %u, %u-column slices: table + inverse + first forward %.3f s, "
                        "other forward passes %.3f s\n", log_h, W, slice_cols, p1 - p0, now_s() - p1);
    if (c->err) {
        dfree(c, out);
        if (c->leaves) { dfree(c, c->leaves); c->leaves = 0; }
        return 1;
    }
    *dev_out = out;
    return 0;
#else
    (void)inputs; (void)n_ops; (void)h; (void)added_bits; (void)shift; (void)g_small; (void)g_big; (void)one;
    (void)r2; (void)slice_cols;
    return 1;  // the CPU build uses p3g_blake2s_table and p3g_lde
#endif
}
}

// ---- the BLAKE2s table rebuilt from its inputs, a column slice at a time (docs/rebuild-on-card.md) ----
//
// A prover's table that is never stored: every pass below builds column slices of it from the compression inputs
// (on the device), extends each slice, uses it, and drops it. The card holds the inputs, one slice and its
// extension, and what the pass produces.

// The table's source: din, the n_ops compressions' inputs (28 words each, device), at h rows, extended to
// h << added_bits rows with the coset shift and the generators of the subgroups of size h and h << added_bits.
struct B2Src {
    const u32* din;
    u64 n_ops, h;
    u32 added_bits, shift, g_small, g_big, one, r2;
};

static unsigned b2_log2(u64 x) {
    unsigned r = 0;
    while ((1ull << r) < x) r++;
    return r;
}

static unsigned short* b2_dmap(Slot* c) {
    static std::once_flag once;
    std::call_once(once, b2_cmap_build);
#ifdef __CUDACC__
    static unsigned short* dmap = 0;
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    if (!dmap) {
        if (cudaMalloc(&dmap, sizeof(g_cmap)) != cudaSuccess) {
            cudaGetLastError();
            dmap = 0;
            c->err = 1;
        } else {
            cudaMemcpy(dmap, g_cmap, sizeof(g_cmap), cudaMemcpyHostToDevice);
        }
    }
    return dmap;
#else
    (void)c;
    return &g_cmap[0][0];
#endif
}

// Columns c0 .. c0 + cw of the table's LDE with blowup 2^added (added is 0 or s->added_bits): (h << added) rows by
// cw, rows in bit-reversed order as p3g_lde makes them, on the device. The caller frees it. Null on failure. With
// map set, the columns are those of map (laid out as g_cmap, on the device on a GPU) instead of the table's.
// With in_place set the slice is made in the last block of the LDE's buffer, so that the LDE needs no second one.
// With raw set it is the table itself, h rows in natural order (the trace domain), no LDE.
static u32* b2_slice_lde(Slot* c, const B2Src* s, unsigned added, unsigned c0, unsigned cw,
                         const unsigned short* map = 0, bool in_place = false, bool raw = false) {
    const unsigned short* dmap = map ? map : b2_dmap(c);
    if (c->err) return 0;
    unsigned log_h = b2_log2(s->h);
    u64 rows = s->n_ops * B2_ROWS;
    u64 big = s->h << added;
    u32* base = 0;
    u32* d;
#ifdef __CUDACC__
    if (in_place && added) {
        base = (u32*)dalloc(c, big * cw * 4);
        d = base ? base + (big - s->h) * cw : 0;
    } else
#endif
        d = (u32*)dalloc(c, s->h * cw * 4);
    if (!d) return 0;
    if (s->h > rows) dzero(c, d + rows * cw, (s->h - rows) * cw * 4);
#ifdef __CUDACC__
    if (rows && !c->err) {
        b2_trace(c->s, s->din, rows, d, dmap, s->one, s->r2, c0, cw);
        if (cudaGetLastError() != cudaSuccess) c->err = 1;
    }
#else
    {
        u32 img[B2_IMG];
        for (u64 r = 0; r < rows; r++) {
            u64 op = r / B2_ROWS;
            unsigned p = (unsigned)(r % B2_ROWS);
            b2_image(s->din + op * 28, p, img);
            for (unsigned col = 0; col < cw; col++) d[r * cw + col] = b2_cell(dmap[p * B2_WIDTH + c0 + col], img, s->one, s->r2);
        }
    }
#endif
    if (c->err) {
        dfree(c, base ? base : d);
        return 0;
    }
    if (raw) return d;
    u32 gb = added ? s->g_big : s->g_small;
    u32* out = lde_kernels(c, d, base, s->h, cw, log_h, added, s->shift, s->g_small, gb, s->one);  // frees d
    if (c->err) {
        dfree(c, out);
        return 0;
    }
    return out;
}

static unsigned b2_slice_width(unsigned slice_cols) {
    slice_cols = slice_cols / 16 * 16;
    return slice_cols == 0 || slice_cols > B2_WIDTH ? B2_WIDTH : slice_cols;
}

static double g_b2_seconds = 0;
static u64 g_b2_passes = 0;
static std::mutex g_b2_mu;
static void b2_note(const char* what, const B2Src* s, unsigned cw, double t0) {
    double t = now_s() - t0;
    {
        std::lock_guard<std::mutex> g(g_b2_mu);
        g_b2_seconds += t;
        g_b2_passes++;
    }
    if (getenv("P3GPU_PROFILE") || getenv("P3GPU_STATS"))
        fprintf(stderr, "rebuilt BLAKE2s table 2^%u x %u, %u-column slices, %s: %.3f s\n", b2_log2(s->h << s->added_bits),
                B2_WIDTH, cw, what, t);
}

struct GatherRowsK {
    const u32* m;
    u64 cw;
    const u64* rows;
    u32* out;
    u64 W, c0;
    DEV void operator()(u64 i) const {
        u64 r = i / cw, col = i - r * cw;
        out[r * W + c0 + col] = m[rows[r] * cw + col];
    }
};

// acc[j] += sum over the slice's columns c of ap[c] * m[j][c], ap: cw extension values (QD words each). One
// thread a word of acc: the QD threads of a row read the same words, so a warp reads QD times fewer rows.
struct AccRowsK {
    const u32* m;
    u64 cw;
    const u32* ap;
    u32* acc;
    DEV void operator()(u64 i) const {
        u64 j = i / QD;
        unsigned k = (unsigned)(i % QD);
        u32 a = acc[i];
        const u32* row = m + j * cw;
        for (u64 c = 0; c < cw; c++) a = madd(a, mmul(ap[c * QD + k], row[c]));
        acc[i] = a;
    }
};

extern "C" {
// Rows `rows` (n of them) of the table itself, not extended, made on the CPU from the inputs (host): n * B2_WIDTH
// words into out. To check a prover's table against its inputs.
void p3g_b2_table_rows(const u32* inputs, u64 n_ops, const u64* rows, u64 n, u32 one, u32 r2, u32* out) {
    static std::once_flag once;
    std::call_once(once, b2_cmap_build);
    u32 img[B2_IMG];
    for (u64 i = 0; i < n; i++) {
        u64 r = rows[i];
        u32* o = out + i * B2_WIDTH;
        if (r >= n_ops * B2_ROWS) {
            memset(o, 0, B2_WIDTH * 4);
            continue;
        }
        u64 op = r / B2_ROWS;
        unsigned p = (unsigned)(r % B2_ROWS);
        b2_image(inputs + op * 28, p, img);
        for (unsigned col = 0; col < B2_WIDTH; col++) o[col] = b2_cell(g_cmap[p][col], img, one, r2);
    }
}

// The leaf digests of the LDE: every slice absorbed into each row's BLAKE2s state, left for the slot's next
// p3g_tree as p3g_give_leaves does. Non-zero on failure.
int p3g_b2_leaves(u32 si, const B2Src* s, unsigned slice_cols) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    unsigned W = B2_WIDTH, sw = b2_slice_width(slice_cols);
    u64 big = s->h << s->added_bits;
    u32* st = (u32*)dalloc(c, big * TD * 4);
    for (unsigned c0 = 0; c0 < W && !c->err; c0 += sw) {
        unsigned cw = W - c0 < sw ? W - c0 : sw;
        u32* m = b2_slice_lde(c, s, s->added_bits, c0, cw);
        if (!m) break;
#ifdef __CUDACC__
        if (cw % 4 == 0 && ((uintptr_t)m & 15) == 0) {
            absorb_staged_kernel<<<(unsigned)((big + LEAF_ROWS - 1) / LEAF_ROWS), LEAF_ROWS, 0, c->s>>>(m, cw, big, c0,
                                                                                                       W, st);
            if (cudaGetLastError() != cudaSuccess) c->err = 1;
        } else
#endif
        {
            AbsorbK k = {m, cw, c0, W, st};
            launch(c, k, big);
        }
        dfree(c, m);
    }
    dsync(c);
    if (c->err) {
        dfree(c, st);
        dsync(c);
        return 1;
    }
    c->leaves = st;
    b2_note("leaves", s, sw, t0);
    return 0;
}

// Rows `rows` (n of them, host) of the LDE, all B2_WIDTH columns: n * B2_WIDTH words into out (host).
int p3g_b2_rows(u32 si, const B2Src* s, unsigned slice_cols, const u64* rows, u64 n, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    unsigned W = B2_WIDTH, sw = b2_slice_width(slice_cols);
    u64* drows = (u64*)dalloc(c, (n ? n : 1) * 8);
    h2d(c, drows, rows, n * 8);
    u32* dout = (u32*)dalloc(c, (n ? n : 1) * W * 4);
    for (unsigned c0 = 0; c0 < W && !c->err && n; c0 += sw) {
        unsigned cw = W - c0 < sw ? W - c0 : sw;
        u32* m = b2_slice_lde(c, s, s->added_bits, c0, cw);
        if (!m) break;
        GatherRowsK k = {m, cw, drows, dout, W, c0};
        launch(c, k, n * cw);
        dfree(c, m);
    }
    if (!c->err) d2h(c, out, dout, n * W * 4);
    dsync(c);
    dfree(c, drows);
    dfree(c, dout);
    if (!c->err) b2_note("rows", s, sw, t0);
    return c->err;
}

// For the first h rows of the LDE (the table on the coset, bit-reversed), p3g_bary of every column at each of the
// n_z points zs (QD words each): n_z * B2_WIDTH extension values into out (host), point by point. The weights
// x_j / (z - x_j) are made once for each point, not again for each slice. With raw set the sums are over the table
// itself, on the trace domain (x_j = omega^j, no LDE), which the caller scales to the coset's.
int p3g_b2_bary(u32 si, const B2Src* s, unsigned slice_cols, u32 g, u32 omega, const u32* zs, u64 n_z,
                const u32* frob, u32 w, u32* out, u32 raw) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    unsigned W = B2_WIDTH, sw = b2_slice_width(slice_cols);
    u64 n = s->h;
    unsigned log_n = b2_log2(n);
    u64 chunks = (n + BARY_CHUNK - 1) / BARY_CHUNK;
    Ext E;
    E.w = w;
    E.one = s->one;
    for (int i = 0; i < QD; i++) E.frob[i] = frob[i];
    u32* weights = (u32*)dalloc(c, (n_z ? n_z : 1) * n * QD * 4);
    for (u64 p = 0; p < n_z && !c->err; p++) {
        BaryWeightsK wk;
        wk.E = E;
        for (int i = 0; i < QD; i++) wk.z[i] = zs[p * QD + i];
        wk.g = raw ? s->one : g;
        wk.nat = raw ? 1 : 0;
        wk.omega = omega;
        wk.log_n = log_n;
        wk.weights = weights + p * n * QD;
        launch(c, wk, n);
    }
    u32* partial = (u32*)dalloc(c, chunks * sw * QD * 4);
    u32* dout = (u32*)dalloc(c, (n_z ? n_z : 1) * W * QD * 4);
    for (unsigned c0 = 0; c0 < W && !c->err; c0 += sw) {
        unsigned cw = W - c0 < sw ? W - c0 : sw;
        u32* m = b2_slice_lde(c, s, 0, c0, cw, 0, false, raw != 0);
        if (!m) break;
        for (u64 p = 0; p < n_z && !c->err; p++) {
            BaryPartialK pk = {m, cw, n, weights + p * n * QD, partial};
            launch(c, pk, chunks * cw);
            BarySumK sk = {partial, cw, chunks, dout + (p * W + c0) * QD};
            launch(c, sk, cw);
        }
        dfree(c, m);
    }
    if (!c->err) d2h(c, out, dout, n_z * W * QD * 4);
    dsync(c);
    dfree(c, weights);
    dfree(c, partial);
    dfree(c, dout);
    dsync(c);
    if (!c->err) b2_note("opening sums", s, sw, t0);
    return c->err;
}

// For every row j of the LDE, sum over all B2_WIDTH columns i of alpha_pows[i] * row_j[i] (alpha_pows: host,
// B2_WIDTH extension values): (h << added_bits) extension values, left on the device in *acc (freed by the caller
// with p3g_free). Non-zero on failure. With raw set the sums are made over the table itself (the trace domain) and
// then extended, eight columns in place of the table's: the same values, as the sums are linear.
int p3g_b2_acc(u32 si, const B2Src* s, unsigned slice_cols, const u32* alpha_pows, u32** acc, u32 raw) {
    Slot* c = slot(si);
    c->err = 0;
    *acc = 0;
    double t0 = now_s();
    unsigned W = B2_WIDTH, sw = b2_slice_width(slice_cols);
    u64 big = s->h << s->added_bits, n = raw ? s->h : big;
    u32* dap = (u32*)dalloc(c, (u64)W * QD * 4);
    h2d(c, dap, alpha_pows, (u64)W * QD * 4);
    u32* a = (u32*)dalloc(c, n * QD * 4);
    if (a) dzero(c, a, n * QD * 4);
    for (unsigned c0 = 0; c0 < W && !c->err; c0 += sw) {
        unsigned cw = W - c0 < sw ? W - c0 : sw;
        u32* m = b2_slice_lde(c, s, raw ? 0 : s->added_bits, c0, cw, 0, false, raw != 0);
        if (!m) break;
        AccRowsK k = {m, cw, dap + (u64)c0 * QD, a};
        launch(c, k, n * QD);
        dfree(c, m);
    }
    if (raw && !c->err && a) {
        // the sums' eight columns extended as the table's are (lde_kernels frees a)
        a = lde_kernels(c, a, 0, s->h, QD, b2_log2(s->h), s->added_bits, s->shift, s->g_small,
                        s->added_bits ? s->g_big : s->g_small, s->one);
    }
    dsync(c);
    dfree(c, dap);
    if (c->err) {
        dfree(c, a);
        dsync(c);
        return 1;
    }
    *acc = a;
    b2_note("row sums for the reduction", s, sw, t0);
    return 0;
}

// The whole LDE, (h << added_bits) * B2_WIDTH words, into out (host). Only for small tables (tests).
int p3g_b2_download(u32 si, const B2Src* s, unsigned slice_cols, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    unsigned W = B2_WIDTH, sw = b2_slice_width(slice_cols);
    u64 big = s->h << s->added_bits;
    u32* tmp = (u32*)malloc(big * sw * 4);
    if (!tmp) return 1;
    for (unsigned c0 = 0; c0 < W && !c->err; c0 += sw) {
        unsigned cw = W - c0 < sw ? W - c0 : sw;
        u32* m = b2_slice_lde(c, s, s->added_bits, c0, cw);
        if (!m) break;
        d2h(c, tmp, m, big * cw * 4);
        dsync(c);
        dfree(c, m);
        if (c->err) break;
        for (u64 r = 0; r < big; r++) memcpy(out + r * W + c0, tmp + r * cw, (size_t)cw * 4);
    }
    dsync(c);
    free(tmp);
    if (!c->err) b2_note("download", s, sw, t0);
    return c->err;
}

// The quotient of a rebuilt table's AIR, a group of its constraints at a time (docs/rebuild-on-card.md). Group g
// reads the table's columns gcols[gcol_off[g] .. gcol_off[g + 1]], which its program (instructions
// code_off[g] .. code_off[g + 1] of code, 4 words each) reads as columns 0, 1, ...: those columns are rebuilt and
// extended, the program runs over every row of the quotient domain and adds its share into the quotient, and the
// columns are dropped. The constants, the selectors (host) and prep and perm (device, bit-reversed LDEs as in
// p3g_quotient_dev, or null) are shared by every group. rows extension values into out (host).
#ifdef __CUDACC__
// Driver calls for compiled programs, looked up through the runtime so that nothing links libcuda.
struct Drv {
    CUresult (*load)(CUmodule*, const void*);
    CUresult (*get)(CUfunction*, CUmodule, const char*);
    CUresult (*run)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**,
                    void**);
};
static const Drv* drv() {
    static Drv d;
    static bool ok = false;
    static std::once_flag once;
    std::call_once(once, [] {
        void *a = 0, *b = 0, *c = 0;
        cudaGetDriverEntryPoint("cuModuleLoadData", &a, cudaEnableDefault);
        cudaGetDriverEntryPoint("cuModuleGetFunction", &b, cudaEnableDefault);
        cudaGetDriverEntryPoint("cuLaunchKernel", &c, cudaEnableDefault);
        d.load = (CUresult(*)(CUmodule*, const void*))a;
        d.get = (CUresult(*)(CUfunction*, CUmodule, const char*))b;
        d.run = (CUresult(*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                             void**, void**))c;
        ok = a && b && c;
    });
    return ok ? &d : 0;
}
#endif
// Compiles src (CUDA C whose kernels are q0 .. q{n-1}) for this device with NVRTC, or loads the cubin from cache (a
// file path, may be null; written after a compile), and puts the n kernels in fns. Non-zero on failure.
int p3g_jit_build(const char* src, u32 n, const char* cache, void** fns, double* compile_seconds) {
    *compile_seconds = 0;
#ifdef __CUDACC__
    std::vector<char> bin;
    if (cache) {
        if (FILE* f = fopen(cache, "rb")) {
            fseek(f, 0, SEEK_END);
            long len = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (len > 0) {
                bin.resize((size_t)len);
                if (fread(bin.data(), 1, bin.size(), f) != bin.size()) bin.clear();
            }
            fclose(f);
        }
    }
    if (bin.empty()) {
        double t0 = now_s();
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp pr;
        if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) return 1;
        char arch[48];
        snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", pr.major, pr.minor);
        nvrtcProgram prog;
        if (nvrtcCreateProgram(&prog, src, "quotient.cu", 0, 0, 0) != NVRTC_SUCCESS) return 1;
        const char* opts[] = {arch, "--std=c++14"};
        nvrtcResult r = nvrtcCompileProgram(prog, 2, opts);
        if (r != NVRTC_SUCCESS) {
            size_t ls = 0;
            nvrtcGetProgramLogSize(prog, &ls);
            std::string log(ls, '\0');
            nvrtcGetProgramLog(prog, &log[0]);
            fprintf(stderr, "pq-gpu-prover: compiling the quotient failed: %.2000s\n", log.c_str());
            nvrtcDestroyProgram(&prog);
            return 1;
        }
        size_t bs = 0;
        nvrtcGetCUBINSize(prog, &bs);
        bin.resize(bs);
        nvrtcGetCUBIN(prog, bin.data());
        nvrtcDestroyProgram(&prog);
        *compile_seconds = now_s() - t0;
        if (cache && bs) {
            std::string tmp = std::string(cache) + ".tmp";
            if (FILE* f = fopen(tmp.c_str(), "wb")) {
                bool ok = fwrite(bin.data(), 1, bin.size(), f) == bin.size();
                if (fclose(f) == 0 && ok) rename(tmp.c_str(), cache);
            }
        }
    }
    cudaFree(0);  // the runtime's context, current on this thread
    const Drv* d = drv();
    CUmodule mod;
    if (!d || d->load(&mod, bin.data()) != CUDA_SUCCESS) return 1;
    for (u32 i = 0; i < n; i++) {
        char name[24];
        snprintf(name, sizeof name, "q%u", i);
        CUfunction f;
        if (d->get(&f, mod, name) != CUDA_SUCCESS) return 1;
        fns[i] = (void*)f;
    }
    return 0;
#else
    (void)src; (void)n; (void)cache; (void)fns;
    return 1;
#endif
}

#ifdef __CUDACC__
__global__ void colnat_kernel(const u32* src, u32* dst, unsigned log, unsigned w, u64 r0, u64 n, u64 pitch) {
    __shared__ u32 tile[32][33];
    u64 j0 = (u64)blockIdx.x * 32, mask = (1ull << log) - 1;
    unsigned c0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
    for (unsigned j = ty; j < 32; j += 8)
        if (j0 + j < n && c0 + tx < w) tile[j][tx] = src[bitrev((r0 + j0 + j) & mask, log) * w + c0 + tx];
    __syncthreads();
    for (unsigned j = ty; j < 32; j += 8)
        if (c0 + j < w && j0 + tx < n) dst[(u64)(c0 + j) * pitch + j0 + tx] = tile[tx][j];
}
#endif
// dst[k * pitch + j] = src[bitrev((r0 + j) mod 2^log, log) * w + k] for j < n: rows r0 .. r0 + n of a bit-reversed
// matrix of 2^log rows and w columns, as columns in natural order.
static void colnat(Slot* c, const u32* src, u32* dst, unsigned log, unsigned w, u64 r0, u64 n, u64 pitch) {
    if (c->err) return;
#ifdef __CUDACC__
    dim3 grid((unsigned)((n + 31) / 32), (w + 31) / 32), block(32, 8);
    colnat_kernel<<<grid, block, 0, c->s>>>(src, dst, log, w, r0, n, pitch);
    if (cudaGetLastError() != cudaSuccess) c->err = 1;
#else
    u64 mask = (1ull << log) - 1;
    for (u64 j = 0; j < n; j++)
        for (unsigned k = 0; k < w; k++) dst[(u64)k * pitch + j] = src[bitrev((r0 + j) & mask, log) * w + k];
#endif
}

// jit, if not null: each group's program compiled (p3g_jit_build), used in place of the interpreter.
int p3g_b2_quotient(u32 si, const B2Src* s, u32 n_groups, const u32* gcols, const u64* gcol_off, const u32* code,
                    const u64* code_off, const u32* bconst, u64 n_bconst, const u32* econst, u64 n_econst, u64 rows,
                    u64 next, const u32* prep, u64 pw, const u32* perm, u64 permw, const u32* const* sel, u32 w,
                    u32* out, void* const* jit) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    b2_dmap(c);  // makes g_cmap
    if (c->err || rows > (s->h << s->added_bits)) return 1;
    u64 n_ins = code_off[n_groups];
    struct Up { const void* h; u64 bytes; void* d; } up[7] = {
        {code, n_ins * 16}, {bconst, n_bconst * 4}, {econst, n_econst * QD * 4},
        {sel[0], rows * 4}, {sel[1], rows * 4}, {sel[2], rows * 4}, {sel[3], rows * 4},
    };
    for (int i = 0; i < 7; i++) {
        up[i].d = dalloc(c, up[i].bytes);
        if (up[i].bytes) h2d(c, up[i].d, up[i].h, up[i].bytes);
    }
    unsigned log_rows = b2_log2(rows);
    // Each group's columns are laid out one after another in natural order, so that neighbouring threads (rows) read
    // neighbouring words. With P3GPU_QUOTIENT_ROWMAJOR set they stay as the LDE leaves them, and threads take rows
    // in bit-reversed order instead, with the selectors and the result in that order too.
    static const bool rowmajor = getenv("P3GPU_QUOTIENT_ROWMAJOR") != 0;
    for (int i = 3; i < 7 && !c->err && rowmajor; i++) {
        u32* t = (u32*)dalloc(c, rows * 4);
        BitrevRowsK pk = {(const u32*)up[i].d, t, log_rows, 1};
        if (!c->err) launch(c, pk, rows);
        dfree(c, up[i].d);
        up[i].d = t;
    }
    u32* dout = (u32*)dalloc(c, rows * QD * 4);
    if (dout) dzero(c, dout, rows * QD * 4);
    unsigned short* hmap = (unsigned short*)calloc(B2_ROWS * B2_WIDTH, sizeof(unsigned short));
#ifdef __CUDACC__
    unsigned short* map = (unsigned short*)dalloc(c, B2_ROWS * B2_WIDTH * sizeof(unsigned short));
#else
    unsigned short* map = hmap;
#endif
    double t_lde = 0, t_lay = 0;
    u64 cols = 0;
    // rows a chunk (P3GPU_QUOTIENT_CHUNK, default 2^20); laying out is timed only under P3GPU_PROFILE
    static const u64 chunk = getenv("P3GPU_QUOTIENT_CHUNK") ? strtoull(getenv("P3GPU_QUOTIENT_CHUNK"), 0, 10) : 1ull << 20;
    static const bool prof_lay = getenv("P3GPU_PROFILE") != 0;
    for (u32 g = 0; g < n_groups && !c->err && hmap; g++) {
        u64 k0 = gcol_off[g], gw = gcol_off[g + 1] - k0;
        u32* m = 0;
        if (gw) {
            for (unsigned p = 0; p < B2_ROWS; p++)
                for (u64 k = 0; k < gw; k++) hmap[p * B2_WIDTH + k] = g_cmap[p][gcols[k0 + k]];
#ifdef __CUDACC__
            dsync(c);  // the last group's map is no longer read
            h2d_direct(c, map, hmap, B2_ROWS * B2_WIDTH * sizeof(unsigned short));
#endif
            double t1 = now_s();
            m = b2_slice_lde(c, s, s->added_bits, 0, (unsigned)gw, map, !rowmajor);
            dsync(c);
            t_lde += now_s() - t1;
            if (!m) break;
            cols += gw;
        }
        QuotientK k = {(const u32*)up[0].d + code_off[g] * 4, code_off[g + 1] - code_off[g], (const u32*)up[1].d,
                       (const u32*)up[2].d, rows, next, m, gw, prep, pw, perm, permw, rows,
                       {(const u32*)up[3].d, (const u32*)up[4].d, (const u32*)up[5].d, (const u32*)up[6].d}, w, dout,
                       1, log_rows, rows, 1, rowmajor ? 1u : 0u, rowmajor ? 0u : 1u, 0, 0};
        if (rowmajor || !gw) {
            if (!c->err) launch_quotient(c, k, rows, code + code_off[g] * 4);
        } else {
            // in chunks of rows, each laid out column by column first
            u64 ch = rows < chunk ? rows : chunk;
            k.mpitch = ch + next;
            u32* mt = (u32*)dalloc(c, k.mpitch * gw * 4);
            k.main = mt;
            for (u64 r0 = 0; r0 < rows && !c->err && mt; r0 += ch) {
                double t1 = now_s();
                colnat(c, m, mt, log_rows, (unsigned)gw, r0, ch + next, k.mpitch);
                if (prof_lay) {
                    dsync(c);
                    t_lay += now_s() - t1;
                }
                k.r0 = r0;
#ifdef __CUDACC__
                if (jit && !c->err) {
                    const u32* mp = mt;
                    const u32 *s0 = (const u32*)up[3].d, *s1 = (const u32*)up[4].d, *s2 = (const u32*)up[5].d,
                              *s3 = (const u32*)up[6].d, *bc = (const u32*)up[1].d, *ec = (const u32*)up[2].d;
                    u64 pitch = k.mpitch, rr = r0, nn = ch, nx = next, nr = rows;
                    unsigned lr = log_rows;
                    void* args[] = {&mp, &pitch, &prep, &pw, &perm, &permw, &s0, &s1, &s2, &s3, &bc, &ec, &w, &dout,
                                    &rr, &nn, &nx, &nr, &lr};
                    const Drv* d = drv();
                    if (!d || d->run((CUfunction)jit[g], (unsigned)((ch + 127) / 128), 1, 1, 128, 1, 1, 0,
                                     (CUstream)c->s, args, 0) != CUDA_SUCCESS)
                        c->err = 1;
                    continue;
                }
#endif
                if (!c->err) launch_quotient(c, k, ch, code + code_off[g] * 4);
            }
            if (!mt) c->err = 1;
            dsync(c);
            dfree(c, mt);
        }
        dsync(c);
        dfree(c, m);
    }
    if (!hmap) c->err = 1;
    // back to the quotient domain's order
    u32* dnat = rowmajor ? (u32*)dalloc(c, rows * QD * 4) : dout;
    BitrevRowsK uk = {dout, dnat, log_rows, QD};
    if (!c->err && rowmajor) launch(c, uk, rows * QD);
    if (!c->err) d2h(c, out, dnat, rows * QD * 4);
    dsync(c);
    for (int i = 0; i < 7; i++) dfree(c, up[i].d);
    dfree(c, dout);
    if (rowmajor) dfree(c, dnat);
#ifdef __CUDACC__
    dfree(c, map);
#endif
    dsync(c);
    free(hmap);
    if (!c->err) {
        double t = now_s() - t0;
        {
            std::lock_guard<std::mutex> gl(g_b2_mu);
            g_b2_seconds += t;
            g_b2_passes++;
        }
        if (getenv("P3GPU_PROFILE") || getenv("P3GPU_STATS"))
            fprintf(stderr, "rebuilt BLAKE2s table 2^%u x %u, quotient over 2^%u rows by %u groups (%llu columns rebuilt): "
                    "%.3f s, of which rebuilding %.3f s, laying out %.3f s\n", b2_log2(s->h), B2_WIDTH, log_rows, n_groups,
                    (unsigned long long)cols, t, t_lde, t_lay);
    }
    return c->err;
}

// weights[p][j] = x_j / (z_p - x_j) for the first n points x_j = g omega^bitrev(j) of a coset, n_z points z (QD words
// each): n_z * n extension values into out (host), for p3g_host_dot.
int p3g_bary_weights(u32 si, u64 n, u32 g, u32 omega, const u32* zs, u64 n_z, const u32* frob, u32 w, u32 one,
                     u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    Ext E;
    E.w = w;
    E.one = one;
    for (int i = 0; i < QD; i++) E.frob[i] = frob[i];
    u32* d = (u32*)dalloc(c, n * QD * 4);
    for (u64 p = 0; p < n_z && !c->err; p++) {
        BaryWeightsK wk;
        wk.E = E;
        for (int i = 0; i < QD; i++) wk.z[i] = zs[p * QD + i];
        wk.g = g;
        wk.nat = 0;
        wk.omega = omega;
        wk.log_n = b2_log2(n);
        wk.weights = d;
        launch(c, wk, n);
        d2h(c, out + p * n * QD, d, n * QD * 4);
        dsync(c);
    }
    dfree(c, d);
    dsync(c);
    return c->err;
}

// Seconds spent in the passes above and how many ran, since the start.
void p3g_b2_stats(double* seconds, u64* passes) {
    std::lock_guard<std::mutex> g(g_b2_mu);
    *seconds = g_b2_seconds;
    *passes = g_b2_passes;
}
}
