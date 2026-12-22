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
#include <thread>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

typedef uint32_t u32;
typedef uint64_t u64;

#ifdef __CUDACC__
#include <cuda_runtime.h>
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
FN u32 mmul(u32 a, u32 b) { return mred((u64)a * b); }
FN u32 madd(u32 a, u32 b) {
    u32 s = a + b;
    return s >= P ? s - P : s;
}
FN u32 msub(u32 a, u32 b) { return a >= b ? a - b : a + P - b; }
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
    u32* pin;
    size_t pin_words;
    double t[9];  // seconds: LDE copy in, kernels, copy out; tree copy in, kernels, copy out; quotient the same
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
    if (b < 2 * STAGE_BYTES || getenv("P3GPU_NO_STAGE")) { h2d_direct(c, d, h, b); return; }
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

CONSTMEM u32 B2_IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                         0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
CONSTMEM unsigned char B2_SIGMA[10][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};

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
    for (int r = 0; r < 10; r++) {
        const unsigned char* s = B2_SIGMA[r];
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

struct LeafK {
    const PartRef* parts;
    u32 n_parts;
    u32* out;
    DEV void operator()(u64 r) const { hash_row(parts, n_parts, r, out + r * TD); }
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
        if (i < inj_height) {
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
static void ntt_dif_from(Slot* c, u32* d, u64 n, u64 w, const u32* dtw, u64 m_start) {
    if (c->err || m_start == 0) return;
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
    u32* d = (u32*)dalloc(c, h * w * 4);
    h2d(c, d, in, h * w * 4);
    double t1 = now_s();
    c->t[0] += t1 - t0;
    // inverse NTT: twiddles of g_small^-1 = g_small^(h-1)
    if (!c->err) ntt_dif(c, d, h, w, mpow(g_small, h - 1, one), one);

    // h in Montgomery form, by doubling one (h is a power of two), then 1/h = h^(p-2).
    u32 hm = one;
    for (unsigned i = 0; i < log_h; i++) hm = madd(hm, hm);
    u32 inv_h = mpow(hm, (u64)P - 2, one);
    const u32* sp = c->err ? 0 : powers(c, h, shift, one);
    const u32* gp = c->err ? 0 : powers(c, big, g_big, one);
    u32* dbig = (u32*)dalloc(c, big * w * 4);
    if (!c->err) {
        TwistK tk = {d, dbig, sp, gp, w, h, big, log_h, added_bits, inv_h};
        launch(c, tk, big * w);
    }
    dfree(c, d);
    if (!c->err) ntt_dif_from(c, dbig, big, w, gp, h / 2);
    dsync(c);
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
    for (u32 l = 0; l < n_layers && !c->err; l++) {
        layers[l] = (u32*)dalloc(c, padded[l] * TD * 4);
        dzero(c, layers[l], padded[l] * TD * 4);
        if (c->err) break;
        if (l == 0) {
            LeafK k = {dparts + first[0], count[0], layers[0]};
            launch(c, k, computed[0]);
        } else {
            NodeK k = {layers[l - 1], layers[l], dparts + first[l], count[l], inj_height[l]};
            launch(c, k, computed[l]);
        }
    }
    dsync(c);
    double t2 = now_s();
    c->t[4] += t2 - t1;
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
    DEV u64 src(u64 r) const { return brev ? bitrev(r, log_rows) : r; }
    DEV void operator()(u64 r) const {
        u32 b[Q_BASE_REGS];
        u32 e[Q_EXT_REGS][QD];
        u32 acc[QD];
        for (int k = 0; k < QD; k++) acc[k] = 0;
        u64 rn = src((r + next) % rows);
        u64 rc = src(r);
        for (u64 i = 0; i < n_ins; i++) {
            const u32* in = code + 4 * i;
            u32 o = in[0], d = in[1], x = in[2], y = in[3];
            switch (o) {
            case B_MAIN: b[d] = main[(y ? rn : rc) * mw + x]; break;
            case B_PREP: b[d] = prep[(y ? rn : rc) * pw + x]; break;
            case B_CONST: b[d] = bconst[x]; break;
            case B_FIRST: b[d] = sel[0][r]; break;
            case B_LAST: b[d] = sel[1][r]; break;
            case B_TRANS: b[d] = sel[2][r]; break;
            case B_ADD: b[d] = madd(b[x], b[y]); break;
            case B_SUB: b[d] = msub(b[x], b[y]); break;
            case B_MUL: b[d] = mmul(b[x], b[y]); break;
            case B_NEG: b[d] = msub(0, b[x]); break;
            case E_PERM: {
                u64 row = src((y ? r + next : r) % permh) * permw + (u64)x * QD;
                for (int k = 0; k < QD; k++) e[d][k] = perm[row + k];
                break;
            }
            case E_CONST: for (int k = 0; k < QD; k++) e[d][k] = econst[(u64)x * QD + k]; break;
            case E_FROM_B: {
                u32 v = b[x];
                e[d][0] = v;
                for (int k = 1; k < QD; k++) e[d][k] = 0;
                break;
            }
            case E_ADD: for (int k = 0; k < QD; k++) e[d][k] = madd(e[x][k], e[y][k]); break;
            case E_SUB: for (int k = 0; k < QD; k++) e[d][k] = msub(e[x][k], e[y][k]); break;
            case E_MUL: ext_mul(e[x], e[y], e[d], w); break;
            case E_NEG: for (int k = 0; k < QD; k++) e[d][k] = msub(0, e[x][k]); break;
            case B_ACC: {
                u32 v = b[x];
                for (int k = 0; k < QD; k++) acc[k] = madd(acc[k], mmul(econst[(u64)y * QD + k], v));
                break;
            }
            case E_ACC: {
                u32 t[QD];
                ext_mul(econst + (u64)y * QD, e[x], t, w);
                for (int k = 0; k < QD; k++) acc[k] = madd(acc[k], t[k]);
                break;
            }
            }
        }
        u32 inv = sel[3][r];
        for (int k = 0; k < QD; k++) out[r * QD + k] = mmul(acc[k], inv);
    }
};

u32 p3g_quotient_limits(u32* base_regs, u32* ext_regs) {
    *base_regs = Q_BASE_REGS;
    *ext_regs = Q_EXT_REGS;
    return QD;
}

// The quotient of one AIR on the quotient domain: rows extension values of QD words into out (host memory).
// sel[0..4]: is_first_row, is_last_row, is_transition, inv_vanishing, rows values each.
int p3g_quotient(u32 si, const u32* code, u64 n_ins, const u32* bconst, u64 n_bconst, const u32* econst,
                 u64 n_econst, u64 rows, u64 next, const u32* main, u64 mw, const u32* prep, u64 pw,
                 const u32* perm, u64 permw, u64 permh, const u32* const* sel, u32 w, u32* out) {
    Slot* c = slot(si);
    c->err = 0;
    double t0 = now_s();
    struct Up { const void* h; u64 bytes; void* d; } up[9] = {
        {code, n_ins * 16}, {bconst, n_bconst * 4}, {econst, n_econst * QD * 4}, {main, rows * mw * 4},
        {prep, pw ? rows * pw * 4 : 0}, {perm, permh * permw * 4},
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
                   {(const u32*)up[6].d, (const u32*)up[7].d, (const u32*)up[8].d, dinv}, w, dout, 0, 0};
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
                   1, log_rows};
    if (!c->err) launch(c, k, rows);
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

// weights[j] = x_j / (z - x_j), j < n
struct BaryWeightsK {
    Ext E;
    u32 z[QD];
    u32 g, omega;
    unsigned log_n;
    u32* weights;
    DEV void operator()(u64 j) const {
        u32 x = coset_point(j, log_n, g, omega, E.one);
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

void p3g_times(double* out) {
    for (int i = 0; i < 9; i++) {
        out[i] = 0;
        for (int k = 0; k < MAX_SLOTS; k++) out[i] += g_slot[k].t[i];
    }
}

}  // extern "C"
