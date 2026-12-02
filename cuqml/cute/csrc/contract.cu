// One pairwise contraction of a tensor network, as one kernel's work.
//
// Area key: `contract`.  This translation unit is self-contained; it is exposed through
// `register_contract`.
//
// cuqml-tensornet contracts each term's network a pair of tensors at a time, and every
// pair has the same shape: each mode is a qubit index of extent 2, plus at most one batch
// mode of extent `rows`.  A GEMM library sees that as a tiny, skinny product, and
// torch.einsum spent 1.3 to 2.2 kernels on each -- transposes into GEMM order,
// dot-then-reduce, memset-scale-GEMM -- where cuTensorNet spends one.  This spends one:
// a thread walks the summed modes in Gray-code order, so reaching the next pair of
// operands is one add per operand, at any strides, either operand conjugated.  Most steps
// have outputs enough to give every thread one element; a step that reduces a large
// tensor to a small one -- a gate's gradient, most often -- gives each element a group of
// threads instead, each summing its own share, and then adds the shares.
//
// That kernel fetches an operand element once for every output it feeds.  A step that is
// a matrix product -- C[l, m, n] = sum_k X[l, m, k] Y[l, k, n], each of M, N and K at least
// 8 -- is bound by those fetches once it is large, so it is tiled instead: a block stages a
// tile of each operand in shared memory, through CuTe layouts, and each thread keeps a
// patch of outputs in registers, so a fetched element feeds a whole row or column of the
// patch.  Every mode is still extent 2 at any stride, so a tile is not a rectangle in
// memory: an index's offset is the sum of its set bits' strides, a tile's base is computed
// once and each element's offset within it once per thread.
//
// An unrecorded call -- network.py says which those are -- pays the host for every launch,
// and most steps are small.  So the steps of one wave, which wait on nothing but earlier
// waves, go to the GPU together: a tiled step on its own, and the rest up to 64 to a launch,
// each block finding its step and running it exactly as a launch of it alone would.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <cute/layout.hpp>
#include <cute/tensor.hpp>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "cuqml_device.cuh"

// Launch on the current stream: a kernel launched elsewhere would race the work queued
// before it there, and be missing from a CUDA graph capture.
#define CUQML_STREAM at::cuda::getCurrentCUDAStream()

namespace cuqml_contract {

constexpr int kMaxModes = 30;
constexpr int kBlock = 256;
// A sum is split at most 2^8 ways, a whole block: its shares meet in one block's shared
// memory.
constexpr int kMaxSplit = 8;
static_assert((1 << kMaxSplit) <= kBlock, "a split sum's shares must meet in one block");

// Each output bit's and each summed mode's stride in x and in y, in elements, 0 where
// the operand does not hold that mode; output bit 0 is the last, fastest-running mode.
struct Modes {
    int64_t x_out[kMaxModes], y_out[kMaxModes];
    int64_t x_sum[kMaxModes], y_sum[kMaxModes];
    int64_t x_row, y_row;
    int out_bits, sum_bits;
    int conj_x, conj_y;
};

// One step as `thread`'s share of it: the whole of the original kernel, written once for a
// step launched alone and for one launched among others, so the two compute the same sums
// in the same order.  `M` is `Modes`, or the narrower `GroupModes` a grouped launch carries.
template <typename R, typename V, typename M>
__device__ __forceinline__ void contract_one(const V* __restrict__ x, const V* __restrict__ y,
                                             V* __restrict__ out, int64_t n_out, const M& m,
                                             int split, int64_t thread) {
    // 2^split threads share an output; the top `split` summed modes are fixed by each
    // one's place in the group, and it walks the rest.
    const int64_t idx = thread >> split;
    const int part = int(thread & ((int64_t(1) << split) - 1));
    const bool valid = idx < n_out;
    const int low = m.sum_bits - split;
    R re = 0, im = 0;
    if (valid) {
        const int64_t row = idx >> m.out_bits;
        int64_t ox = row * m.x_row, oy = row * m.y_row;
        for (int i = 0; i < m.out_bits; ++i)
            if ((idx >> i) & 1) { ox += m.x_out[i]; oy += m.y_out[i]; }
        for (int k = 0; k < split; ++k)
            if ((part >> k) & 1) { ox += m.x_sum[low + k]; oy += m.y_sum[low + k]; }
        const int64_t n_sum = int64_t(1) << low;
        for (int64_t c = 0;;) {
            const V a = x[ox], b = y[oy];
            const R ai = m.conj_x ? -a.y : a.y, bi = m.conj_y ? -b.y : b.y;
            re += a.x * b.x - ai * bi;
            im += a.x * bi + ai * b.x;
            if (++c == n_sum) break;
            // Gray code: step c flips summed mode j = ctz(c), to 1 unless bit j + 1 is set.
            const int j = __ffsll(c) - 1;
            if ((c >> (j + 1)) & 1) { ox -= m.x_sum[j]; oy -= m.y_sum[j]; }
            else { ox += m.x_sum[j]; oy += m.y_sum[j]; }
        }
    }
    // The group's shares added: within a warp by shuffles, across warps through shared
    // memory.  Every thread takes part, so each shuffle sees a full warp.
    for (int k = (1 << (split < 5 ? split : 5)) >> 1; k > 0; k >>= 1) {
        re += __shfl_xor_sync(0xffffffffu, re, k);
        im += __shfl_xor_sync(0xffffffffu, im, k);
    }
    if (split > 5) {
        __shared__ R share_re[kBlock / 32], share_im[kBlock / 32];
        const int warp = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
            share_re[warp] = re;
            share_im[warp] = im;
        }
        __syncthreads();
        if (part == 0) {
            re = im = 0;
            for (int w = 0; w < 1 << (split - 5); ++w) {
                re += share_re[warp + w];
                im += share_im[warp + w];
            }
        }
    }
    if (part == 0 && valid) {
        V r;
        r.x = re;
        r.y = im;
        out[idx] = r;
    }
}

template <typename R, typename V>
__global__ void contract_kernel(const V* __restrict__ x, const V* __restrict__ y,
                                V* __restrict__ out, int64_t n_out, Modes m, int split) {
    contract_one<R, V>(x, y, out, n_out, m, split, blockIdx.x * int64_t(blockDim.x) + threadIdx.x);
}

// -- grouped launches ----------------------------------------------------------------

// A step among others in one launch carries its modes narrower: at most kGroupModes of
// each kind, every stride within 32 bits, so that kGroupSteps of them fit in the launch's
// own parameters -- no copy to the GPU first, and nothing a CUDA graph cannot capture.
constexpr int kGroupModes = 16;
constexpr int kGroupSteps = 64;

struct GroupModes {
    int32_t x_out[kGroupModes], y_out[kGroupModes];
    int32_t x_sum[kGroupModes], y_sum[kGroupModes];
    int32_t x_row, y_row;
    int8_t out_bits, sum_bits, conj_x, conj_y;
};

struct Job {
    const void* x;
    const void* y;
    void* out;
    int64_t n_out;
    int64_t first;  // the step's first block in the launch
    int32_t split;
    GroupModes m;
};

struct Group {
    int count;
    Job jobs[kGroupSteps];
};

// Several independent steps in one launch, each over blocks of its own: a block finds its
// step by the steps' first blocks, and runs it exactly as a launch of it alone would.
template <typename R, typename V>
__global__ void group_kernel(const __grid_constant__ Group g) {
    int lo = 0, hi = g.count - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (g.jobs[mid].first <= int64_t(blockIdx.x)) lo = mid;
        else hi = mid - 1;
    }
    const Job& j = g.jobs[lo];
    contract_one<R, V>(static_cast<const V*>(j.x), static_cast<const V*>(j.y),
                       static_cast<V*>(j.out), j.n_out, j.m, j.split,
                       (int64_t(blockIdx.x) - j.first) * kBlock + threadIdx.x);
}

// -- the tiled path ------------------------------------------------------------------

// The summed modes a tile steps through at once: 2^3.
constexpr int kTileK = 8;

// One dimension of the product -- M, N, K or L -- as its extent-2 modes, lowest first,
// and the batch where the dimension holds it.  An index d is the batch row d >> bits and
// one bit per mode, so its offset in x is (d >> bits) * row_x plus the strides of its set
// bits; the same in y and in the output.
struct Dim {
    int bits;
    int64_t rows;  // the batch's extent, 1 where the dimension does not hold it
    int64_t x[kMaxModes], y[kMaxModes], o[kMaxModes];
    int64_t row_x, row_y, row_o;
};

// The step as a batched matrix product, and how its tiles are filled.
struct Gemm {
    Dim m, n, k, l;
    int64_t M, N, L, tiles_m, tiles_n, tiles;
    int conj_x, conj_y;
    // Bit i of a thread's fill index drives tile bit fill[i]: below 32 a bit of the tile's
    // m (or n) index, from 32 one of its k index.  Ordered by stride, so consecutive
    // threads read neighbouring elements.
    unsigned char x_fill[16], y_fill[16];
};

__device__ __forceinline__ int64_t offset(const int64_t* s, int bits, int64_t row,
                                          int64_t d) {
    int64_t off = (d >> bits) * row;
    for (int i = 0; i < bits; ++i)
        if ((d >> i) & 1) off += s[i];
    return off;
}

template <typename R, typename V>
__device__ __forceinline__ V load(const V* p, int conj) {
    V v = *p;
    if (conj) v.y = -v.y;
    return v;
}

// Each block holds 256 threads; a tile of BM x BN outputs takes (BM / TM) * (BN / TN) of
// them, so small tiles share a block, several to it, all stepping through K together.
template <typename R, typename V, int BM, int BN>
__global__ void __launch_bounds__(kBlock)
tiled_kernel(const V* __restrict__ x, const V* __restrict__ y, V* __restrict__ out,
             const __grid_constant__ Gemm g) {
    using namespace cute;
    constexpr int TM = BM >= 64 ? 4 : 2, TN = BN >= 64 ? 4 : 2;
    constexpr int TX = BM / TM, TY = BN / TN;          // threads along m and along n
    constexpr int T = TX * TY;                          // threads a tile takes
    constexpr int TILES = kBlock / T;                   // tiles a block takes
    constexpr int XL = BM * kTileK / T, YL = kTileK * BN / T;
    static_assert(T <= kBlock && kBlock % T == 0 && XL >= 1 && YL >= 1, "tile shape");
    // One column of padding, so a fill running along k does not land in one bank.
    __shared__ V xs[TILES * kTileK * (BM + 1)];
    __shared__ V ys[TILES * kTileK * (BN + 1)];

    const int slot = threadIdx.x / T, t = threadIdx.x % T;
    const auto sx = make_tensor(make_smem_ptr(xs + slot * kTileK * (BM + 1)),
                                make_layout(make_shape(Int<kTileK>{}, Int<BM>{}),
                                            make_stride(Int<BM + 1>{}, Int<1>{})));
    const auto sy = make_tensor(make_smem_ptr(ys + slot * kTileK * (BN + 1)),
                                make_layout(make_shape(Int<kTileK>{}, Int<BN>{}),
                                            make_stride(Int<BN + 1>{}, Int<1>{})));

    const int64_t tile = int64_t(blockIdx.x) * TILES + slot;
    const bool live = tile < g.tiles;
    const int64_t nt = tile % g.tiles_n, rest = tile / g.tiles_n;
    const int64_t m0 = (rest % g.tiles_m) * BM, n0 = nt * BN, l = rest / g.tiles_m;
    const int64_t x0 = offset(g.l.x, g.l.bits, g.l.row_x, l) + offset(g.m.x, g.m.bits, g.m.row_x, m0);
    const int64_t y0 = offset(g.l.y, g.l.bits, g.l.row_y, l) + offset(g.n.y, g.n.bits, g.n.row_y, n0);

    // What this thread fills, the same in every step through K: tile positions and their
    // offsets from the tile's base.
    int xm[XL], xk[XL], yn[YL], yk[YL];
    int64_t xo[XL], yo[YL];
    bool xv[XL], yv[YL];
#pragma unroll
    for (int e = 0; e < XL; ++e) {
        const int f = t + e * T;
        int a = 0, b = 0;
        for (int i = 0; (1 << i) < BM * kTileK; ++i)
            if ((f >> i) & 1) {
                if (g.x_fill[i] < 32) a |= 1 << g.x_fill[i];
                else b |= 1 << (g.x_fill[i] - 32);
            }
        xm[e] = a;
        xk[e] = b;
        xo[e] = offset(g.m.x, g.m.bits, g.m.row_x, a) + offset(g.k.x, g.k.bits, 0, b);
        xv[e] = live && m0 + a < g.M;
    }
#pragma unroll
    for (int e = 0; e < YL; ++e) {
        const int f = t + e * T;
        int a = 0, b = 0;
        for (int i = 0; (1 << i) < BN * kTileK; ++i)
            if ((f >> i) & 1) {
                if (g.y_fill[i] < 32) a |= 1 << g.y_fill[i];
                else b |= 1 << (g.y_fill[i] - 32);
            }
        yn[e] = a;
        yk[e] = b;
        yo[e] = offset(g.n.y, g.n.bits, g.n.row_y, a) + offset(g.k.y, g.k.bits, 0, b);
        yv[e] = live && n0 + a < g.N;
    }

    const int tm = t / TY, tn = t % TY;
    R re[TM][TN], im[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) re[i][j] = im[i][j] = 0;

    const int64_t K = int64_t(1) << g.k.bits;
    for (int64_t k0 = 0; k0 < K; k0 += kTileK) {
        const int64_t kx = offset(g.k.x, g.k.bits, 0, k0), ky = offset(g.k.y, g.k.bits, 0, k0);
#pragma unroll
        for (int e = 0; e < XL; ++e) {
            V v;
            v.x = v.y = 0;
            if (xv[e]) v = load<R>(x + x0 + kx + xo[e], g.conj_x);
            sx(xk[e], xm[e]) = v;
        }
#pragma unroll
        for (int e = 0; e < YL; ++e) {
            V v;
            v.x = v.y = 0;
            if (yv[e]) v = load<R>(y + y0 + ky + yo[e], g.conj_y);
            sy(yk[e], yn[e]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTileK; ++kk) {
            V a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = sx(kk, tm + i * TX);
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = sy(kk, tn + j * TY);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    re[i][j] += a[i].x * b[j].x - a[i].y * b[j].y;
                    im[i][j] += a[i].x * b[j].y + a[i].y * b[j].x;
                }
        }
        __syncthreads();
    }

    if (!live) return;
    const int64_t o0 = offset(g.l.o, g.l.bits, g.l.row_o, l) +
                       offset(g.m.o, g.m.bits, g.m.row_o, m0) +
                       offset(g.n.o, g.n.bits, g.n.row_o, n0);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int a = tm + i * TX;
        if (m0 + a >= g.M) continue;
        const int64_t om = o0 + offset(g.m.o, g.m.bits, g.m.row_o, a);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int b = tn + j * TY;
            if (n0 + b >= g.N) continue;
            V r;
            r.x = re[i][j];
            r.y = im[i][j];
            out[om + offset(g.n.o, g.n.bits, g.n.row_o, b)] = r;
        }
    }
}

// The largest power of two at most `d`, capped at 64.
inline int tile_edge(int64_t d) {
    int e = 8;
    while (e < 64 && 2 * e <= d) e *= 2;
    return e;
}

template <typename R, typename V, int BM, int BN>
void launch_tiled(const void* x, const void* y, void* out, const Gemm& g) {
    constexpr int T = (BM / (BM >= 64 ? 4 : 2)) * (BN / (BN >= 64 ? 4 : 2));
    constexpr int TILES = kBlock / T;
    const int64_t blocks = (g.tiles + TILES - 1) / TILES;
    tiled_kernel<R, V, BM, BN><<<blocks, kBlock, 0, CUQML_STREAM>>>(
        static_cast<const V*>(x), static_cast<const V*>(y), static_cast<V*>(out), g);
}

template <typename R, typename V>
void dispatch_tiled(int bm, int bn, const void* x, const void* y, void* out, const Gemm& g) {
#define CUQML_TILE(M_, N_) \
    if (bm == M_ && bn == N_) return launch_tiled<R, V, M_, N_>(x, y, out, g);
#define CUQML_TILE_ROW(M_) CUQML_TILE(M_, 8) CUQML_TILE(M_, 16) CUQML_TILE(M_, 32) CUQML_TILE(M_, 64)
    CUQML_TILE_ROW(8) CUQML_TILE_ROW(16) CUQML_TILE_ROW(32) CUQML_TILE_ROW(64)
#undef CUQML_TILE_ROW
#undef CUQML_TILE
    TORCH_CHECK(false, "contract_pair: no tiled kernel for a ", bm, " x ", bn, " tile");
}

// One mode's place in the product: its strides in x, y and the output.
struct Mode {
    int64_t x, y, o;
};

// `x` and `y` as a batched matrix product into `out`, launched and true -- or false,
// launching nothing, where the step is not one the tiled kernel is measured to win: M, N or
// K under 8, or too few blocks for the GPU at hand.  A block walks K alone, where the
// original kernel splits a sum across threads, so the tiled kernel wants a block for every
// multiprocessor -- or a quarter of that where the sum is long, K at least 256, which gives
// each block work enough.  Measured on an RTX 5090, every step of 18 calls through both
// kernels -- 1 to 6 layers, 20 to 100 qubits, 32 to 4,096 rows, both precisions: 0.7% over
// choosing each step's faster kernel, and in no call slower than the block-per-
// multiprocessor rule alone, which is 2.8% over.  On 8 calls held out from that choice --
// other widths, depths and batches, another gate pattern, fp64 -- 4.3% over against that
// rule's 5.4%, though two of them ran up to 0.5% slower than under it.
bool try_tiled(const torch::Tensor& xb, const torch::Tensor& yb, const torch::Tensor& out,
               const std::vector<int64_t>& out_x, const std::vector<int64_t>& out_y,
               const std::vector<int64_t>& sum_x, const std::vector<int64_t>& sum_y,
               int64_t row_x, int64_t row_y, int64_t rows, bool conj_x, bool conj_y) {
    const auto stride = [](const torch::Tensor& t, int64_t dim) {
        return dim < 0 ? int64_t(0) : t.stride(dim);
    };
    const int out_bits = int(out_x.size());
    // An output's fastest mode should land in N, which threads write along; where only x
    // holds it, the product is taken transposed, x and y trading places.
    const bool swap = out_bits > 0 && out_x[0] >= 0 && out_y[0] < 0;
    const torch::Tensor& a = swap ? yb : xb;
    const torch::Tensor& b = swap ? xb : yb;
    const auto& oa = swap ? out_y : out_x;
    const auto& ob = swap ? out_x : out_y;
    const auto& sa = swap ? sum_y : sum_x;
    const auto& sb = swap ? sum_x : sum_y;
    const int64_t ra = swap ? row_y : row_x, rb = swap ? row_x : row_y;

    std::vector<Mode> ms, ns, ls, ks;
    for (int i = 0; i < out_bits; ++i) {
        const Mode md{stride(a, oa[i]), stride(b, ob[i]), int64_t(1) << i};
        if (oa[i] >= 0 && ob[i] >= 0) ls.push_back(md);
        else if (oa[i] >= 0) ms.push_back(md);
        else ns.push_back(md);
    }
    for (size_t j = 0; j < sa.size(); ++j) ks.push_back({stride(a, sa[j]), stride(b, sb[j]), 0});
    // Lowest stride first, so a tile's own bits are the operand's nearest elements.
    std::stable_sort(ms.begin(), ms.end(), [](const Mode& p, const Mode& q) { return p.x < q.x; });
    std::stable_sort(ns.begin(), ns.end(), [](const Mode& p, const Mode& q) { return p.y < q.y; });
    std::stable_sort(ks.begin(), ks.end(),
                     [](const Mode& p, const Mode& q) { return p.x + p.y < q.x + q.y; });

    Gemm g{};
    const auto fill_dim = [](Dim& d, const std::vector<Mode>& modes) {
        d.bits = int(modes.size());
        d.rows = 1;
        for (int i = 0; i < d.bits; ++i) {
            d.x[i] = modes[i].x;
            d.y[i] = modes[i].y;
            d.o[i] = modes[i].o;
        }
    };
    fill_dim(g.m, ms);
    fill_dim(g.n, ns);
    fill_dim(g.k, ks);
    fill_dim(g.l, ls);
    if (rows > 1 || ra >= 0 || rb >= 0) {
        // The batch, which the output holds here: a dimension of its own.
        Dim& d = (ra >= 0 && rb >= 0) ? g.l : (ra >= 0 ? g.m : g.n);
        d.rows = rows;
        d.row_x = stride(a, ra);
        d.row_y = stride(b, rb);
        d.row_o = int64_t(1) << out_bits;
    }
    g.M = (int64_t(1) << g.m.bits) * g.m.rows;
    g.N = (int64_t(1) << g.n.bits) * g.n.rows;
    g.L = (int64_t(1) << g.l.bits) * g.l.rows;
    const int64_t K = int64_t(1) << g.k.bits;
    if (g.M < 8 || g.N < 8 || K < 8) return false;

    const int bm = tile_edge(g.M), bn = tile_edge(g.N);
    g.tiles_m = (g.M + bm - 1) / bm;
    g.tiles_n = (g.N + bn - 1) / bn;
    g.tiles = g.L * g.tiles_m * g.tiles_n;
    const int threads = (bm / (bm >= 64 ? 4 : 2)) * (bn / (bn >= 64 ? 4 : 2));
    const int64_t blocks = (g.tiles + kBlock / threads - 1) / (kBlock / threads);
    const cudaDeviceProp* gpu = at::cuda::getCurrentDeviceProperties();
    const int64_t sms = gpu->multiProcessorCount;
    if (blocks < (K >= 256 ? sms / 4 : sms)) return false;

    g.conj_x = swap ? conj_y : conj_x;
    g.conj_y = swap ? conj_x : conj_y;
    // A tile's own bits in each operand, ordered by stride: what consecutive fill indices
    // run along.
    const auto fill_order = [](unsigned char* fill, const Dim& d, int edge, bool is_x,
                               const Dim& k) {
        std::vector<std::pair<int64_t, int>> bits;
        for (int i = 0; (1 << i) < edge; ++i) {
            const int64_t s = i < d.bits ? (is_x ? d.x[i] : d.y[i])
                                         : (int64_t(1) << (i - d.bits)) * (is_x ? d.row_x : d.row_y);
            bits.push_back({s, i});
        }
        for (int i = 0; (1 << i) < kTileK; ++i) bits.push_back({is_x ? k.x[i] : k.y[i], 32 + i});
        std::stable_sort(bits.begin(), bits.end(),
                         [](const auto& p, const auto& q) { return p.first < q.first; });
        for (size_t i = 0; i < bits.size(); ++i) fill[i] = static_cast<unsigned char>(bits[i].second);
    };
    fill_order(g.x_fill, g.m, bm, true, g.k);
    fill_order(g.y_fill, g.n, bn, false, g.k);

    if (a.scalar_type() == at::kComplexFloat) {
        dispatch_tiled<float, float2>(bm, bn, a.const_data_ptr(), b.const_data_ptr(),
                                      out.data_ptr(), g);
    } else {
        dispatch_tiled<double, double2>(bm, bn, a.const_data_ptr(), b.const_data_ptr(),
                                        out.data_ptr(), g);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

// One step ready to launch: its operands as the tensors they view -- the kernel conjugates
// as it reads -- each mode's stride in them, its output, and how far its sums split.
struct Step {
    torch::Tensor xb, yb, out;
    Modes m;
    int64_t n_out;
    int split;
};

// `x` and `y` as a step of `rows` rows into `into`, or into a new contiguous tensor shaped
// `shape`.  Each mode is named by its dimension in x and in y, -1 where that operand does not
// hold it: `out_*` are the output's modes, the last first; `sum_*` the summed ones; `row_*`
// the batch.
Step prepare(const torch::Tensor& x, const torch::Tensor& y, int64_t rows,
             const std::vector<int64_t>& out_x, const std::vector<int64_t>& out_y,
             const std::vector<int64_t>& sum_x, const std::vector<int64_t>& sum_y,
             int64_t row_x, int64_t row_y, const std::optional<torch::Tensor>& into,
             at::IntArrayRef shape) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "contract_pair: both tensors must be on the GPU");
    TORCH_CHECK(x.scalar_type() == y.scalar_type(),
                "contract_pair: the tensors' dtypes differ, ", x.scalar_type(), " and ",
                y.scalar_type());
    TORCH_CHECK(x.scalar_type() == at::kComplexFloat || x.scalar_type() == at::kComplexDouble,
                "contract_pair: complex64 or complex128 only, got ", x.scalar_type());
    TORCH_CHECK(out_x.size() == out_y.size() && sum_x.size() == sum_y.size(),
                "contract_pair: each mode needs a dimension in both tensors");
    TORCH_CHECK(out_x.size() <= kMaxModes && sum_x.size() <= kMaxModes,
                "contract_pair: ", out_x.size(), " output and ", sum_x.size(),
                " summed modes; at most ", kMaxModes, " of each");
    Step st;
    // A conjugate view holds its base's data; the kernel conjugates as it reads.
    st.xb = x.is_conj() ? x.conj() : x;
    st.yb = y.is_conj() ? y.conj() : y;
    const auto stride = [](const torch::Tensor& t, int64_t dim) {
        return dim < 0 ? int64_t(0) : t.stride(dim);
    };
    Modes& m = st.m;
    m.out_bits = int(out_x.size());
    m.sum_bits = int(sum_x.size());
    for (int i = 0; i < m.out_bits; ++i) {
        m.x_out[i] = stride(st.xb, out_x[i]);
        m.y_out[i] = stride(st.yb, out_y[i]);
    }
    for (int j = 0; j < m.sum_bits; ++j) {
        m.x_sum[j] = stride(st.xb, sum_x[j]);
        m.y_sum[j] = stride(st.yb, sum_y[j]);
    }
    m.x_row = stride(st.xb, row_x);
    m.y_row = stride(st.yb, row_y);
    m.conj_x = x.is_conj();
    m.conj_y = y.is_conj();

    st.n_out = rows << m.out_bits;
    st.out = into ? *into : torch::empty(shape, st.xb.options());
    TORCH_CHECK(st.out.is_contiguous() && st.out.numel() == st.n_out &&
                    st.out.scalar_type() == x.scalar_type() && st.out.device() == x.device(),
                "contract_pair: the output given is not a contiguous ", st.n_out, "-element ",
                x.scalar_type(), " tensor on ", x.device());
    // An output's sum is split until a quarter of the threads the GPU at hand holds at once
    // are in flight; filling all of them measured up to 23% slower, on an RTX 5090.
    const cudaDeviceProp* gpu = at::cuda::getCurrentDeviceProperties();
    const int64_t threads =
        int64_t(gpu->multiProcessorCount) * gpu->maxThreadsPerMultiProcessor / 4;
    st.split = 0;
    while (st.split < std::min(m.sum_bits, kMaxSplit) && (st.n_out << st.split) < threads)
        ++st.split;
    return st;
}

int64_t blocks_of(const Step& st) { return ((st.n_out << st.split) + kBlock - 1) / kBlock; }

void launch_single(const Step& st) {
    if (st.xb.scalar_type() == at::kComplexFloat) {
        contract_kernel<float, float2><<<blocks_of(st), kBlock, 0, CUQML_STREAM>>>(
            static_cast<const float2*>(st.xb.const_data_ptr()),
            static_cast<const float2*>(st.yb.const_data_ptr()),
            static_cast<float2*>(st.out.data_ptr()), st.n_out, st.m, st.split);
    } else {
        contract_kernel<double, double2><<<blocks_of(st), kBlock, 0, CUQML_STREAM>>>(
            static_cast<const double2*>(st.xb.const_data_ptr()),
            static_cast<const double2*>(st.yb.const_data_ptr()),
            static_cast<double2*>(st.out.data_ptr()), st.n_out, st.m, st.split);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor contract_pair(torch::Tensor x, torch::Tensor y, int64_t rows,
                            std::vector<int64_t> out_x, std::vector<int64_t> out_y,
                            std::vector<int64_t> sum_x, std::vector<int64_t> sum_y,
                            int64_t row_x, int64_t row_y, std::optional<torch::Tensor> into) {
    CUQML_DEVICE_GUARD(x);
    const Step st = prepare(x, y, rows, out_x, out_y, sum_x, sum_y, row_x, row_y, into,
                            {rows << int64_t(out_x.size())});
    if (st.n_out == 0) return st.out;
    if (!try_tiled(st.xb, st.yb, st.out, out_x, out_y, sum_x, sum_y, row_x, row_y, rows,
                   st.m.conj_x, st.m.conj_y))
        launch_single(st);
    return st.out;
}

// A step's modes in the narrower form a grouped launch carries -- false where one does not
// fit it, and the step launches alone.
bool narrow(const Modes& m, GroupModes& g) {
    if (m.out_bits > kGroupModes || m.sum_bits > kGroupModes) return false;
    const auto fits = [](int64_t v) { return v >= INT32_MIN && v <= INT32_MAX; };
    for (int i = 0; i < m.out_bits; ++i) {
        if (!fits(m.x_out[i]) || !fits(m.y_out[i])) return false;
        g.x_out[i] = int32_t(m.x_out[i]);
        g.y_out[i] = int32_t(m.y_out[i]);
    }
    for (int j = 0; j < m.sum_bits; ++j) {
        if (!fits(m.x_sum[j]) || !fits(m.y_sum[j])) return false;
        g.x_sum[j] = int32_t(m.x_sum[j]);
        g.y_sum[j] = int32_t(m.y_sum[j]);
    }
    if (!fits(m.x_row) || !fits(m.y_row)) return false;
    g.x_row = int32_t(m.x_row);
    g.y_row = int32_t(m.y_row);
    g.out_bits = int8_t(m.out_bits);
    g.sum_bits = int8_t(m.sum_bits);
    g.conj_x = int8_t(m.conj_x);
    g.conj_y = int8_t(m.conj_y);
    return true;
}

// The steps of one wave -- independent of each other, their modes fixed when the schedule
// was made -- launched together: a step the tiled kernel takes on its own, and the rest
// up to kGroupSteps to a launch, so that a wave of small steps costs the host one call and
// the GPU a few launches rather than one each.
class ContractWave {
  public:
    using SpecTuple = std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>,
                                 std::vector<int64_t>, int64_t, int64_t, int64_t, bool>;

    explicit ContractWave(std::vector<SpecTuple> specs) : specs_(std::move(specs)) {}

    // The wave's outputs, a step not batched at one row: (rows, 2, ...) or (2, ...).
    std::vector<torch::Tensor> run(const std::vector<torch::Tensor>& xs,
                                   const std::vector<torch::Tensor>& ys, int64_t rows,
                                   const std::vector<std::optional<torch::Tensor>>& intos) {
        const size_t n = specs_.size();
        TORCH_CHECK(xs.size() == n && ys.size() == n && intos.size() == n,
                    "ContractWave: ", n, " steps, but ", xs.size(), ", ", ys.size(), " and ",
                    intos.size(), " operands and outputs");
        std::vector<torch::Tensor> outs;
        outs.reserve(n);
        if (n == 0) return outs;
        CUQML_DEVICE_GUARD(xs[0]);
        Group group;
        group.count = 0;
        int64_t blocks = 0;
        at::ScalarType type = at::kComplexFloat;
        const auto flush = [&]() {
            if (!group.count) return;
            TORCH_CHECK(blocks < (int64_t(1) << 31), "ContractWave: ", blocks, " blocks");
            if (type == at::kComplexFloat)
                group_kernel<float, float2><<<blocks, kBlock, 0, CUQML_STREAM>>>(group);
            else
                group_kernel<double, double2><<<blocks, kBlock, 0, CUQML_STREAM>>>(group);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            group.count = 0;
            blocks = 0;
        };
        std::vector<int64_t> shape;
        for (size_t i = 0; i < n; ++i) {
            const auto& [out_x, out_y, sum_x, sum_y, row_x, row_y, bits, batched] = specs_[i];
            const int64_t r = batched ? rows : 1;
            shape.assign(size_t(bits), 2);
            if (batched) shape.insert(shape.begin(), r);
            const Step st = prepare(xs[i], ys[i], r, out_x, out_y, sum_x, sum_y, row_x, row_y,
                                    intos[i], shape);
            outs.push_back(st.out);
            if (st.n_out == 0 || try_tiled(st.xb, st.yb, st.out, out_x, out_y, sum_x, sum_y,
                                           row_x, row_y, r, st.m.conj_x, st.m.conj_y))
                continue;
            GroupModes modes;
            if (!narrow(st.m, modes)) {
                launch_single(st);
                continue;
            }
            // A wave is one precision in practice; should two meet, each has launches of its own.
            if (group.count && st.xb.scalar_type() != type) flush();
            Job& j = group.jobs[group.count];
            j.m = modes;
            j.x = st.xb.const_data_ptr();
            j.y = st.yb.const_data_ptr();
            j.out = st.out.data_ptr();
            j.n_out = st.n_out;
            j.first = blocks;
            j.split = st.split;
            type = st.xb.scalar_type();
            blocks += blocks_of(st);
            if (++group.count == kGroupSteps) flush();
        }
        flush();
        return outs;
    }

  private:
    std::vector<SpecTuple> specs_;
};

}  // namespace cuqml_contract

void register_contract(pybind11::module &m) {
    m.def("contract_pair", &cuqml_contract::contract_pair,
          "One pairwise tensor-network contraction, extent-2 modes plus a batch, one kernel",
          pybind11::arg("x"), pybind11::arg("y"), pybind11::arg("rows"), pybind11::arg("out_x"),
          pybind11::arg("out_y"), pybind11::arg("sum_x"), pybind11::arg("sum_y"),
          pybind11::arg("row_x"), pybind11::arg("row_y"), pybind11::arg("into") = pybind11::none());
    pybind11::class_<cuqml_contract::ContractWave>(
        m, "ContractWave",
        "The independent steps of one wave, their modes fixed: tiled steps launched alone, "
        "the rest grouped")
        .def(pybind11::init<std::vector<cuqml_contract::ContractWave::SpecTuple>>(),
             pybind11::arg("specs"))
        .def("run", &cuqml_contract::ContractWave::run, pybind11::arg("xs"), pybind11::arg("ys"),
             pybind11::arg("rows"), pybind11::arg("intos"));
}
