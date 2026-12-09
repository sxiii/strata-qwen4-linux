// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
void rdna_q80_wmma_init();

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 8 ? 2 : 1)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// Per-device deterministic split-K partial buffer (4 MiB = 1M floats, allocated outside graph capture by rdna_q80_wmma_init).
constexpr size_t kWmmaPartFloats = 1024u * 1024u;
float* g_wmma_part[64] = {};

struct __attribute__((aligned(2))) U32x4A2 {
    int v[4];
};

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns, with 96-CU split-K over K-blocks.
// Stages BK=4 Q8_1 blocks (128 elements) per barrier, splits Q8_0 weight loads across wave halves (0 redundant HBM loads,
// 1-cycle permlanex16 swap), and emits deterministic split-K partials when SPLIT_K is true.
template <bool SPLIT_K>
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ out, int n_in, int n_out, int ncols,
                                                               int split_k) {
#if STRATA_RDNA_WMMA_I8
    constexpr int BK = 4;
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int row = row0 + r16;
    const int nb = n_in / 32;
    const int sk = SPLIT_K ? (int) blockIdx.y : 0;
    const int blk_start = SPLIT_K ? (sk * nb) / split_k : 0;
    const int blk_end = SPLIT_K ? ((sk + 1) * nb) / split_k : nb;

    __shared__ int s_x[BK][16][8];      // [bi 0..3][col 0..15][8 int32 = 32 int8] = 2048 B
    __shared__ float s_xd[BK][16];      // [bi 0..3][col 0..15] q8_1 scale = 256 B

    const int sc = tid >> 3;            // 0..15
    const int si = tid & 7;             // 0..7
    if (sc >= ncols) {
#pragma unroll
        for (int bi = 0; bi < BK; ++bi) {
            s_x[bi][sc][si] = 0;
            if (si == 0) s_xd[bi][sc] = 0.0f;
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int b0 = blk_start; b0 < blk_end; b0 += BK) {
        const int bcnt = (b0 + BK <= blk_end) ? BK : (blk_end - b0);
        if (sc < ncols) {
            const Q81* xbase = x + (size_t) sc * nb + b0;
#pragma unroll
            for (int bi = 0; bi < BK; ++bi) {
                if (bi < bcnt) {
                    const Q81* xb = xbase + bi;
                    s_x[bi][sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
                    if (si == 0) s_xd[bi][sc] = __low2float(xb->ds);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int bi = 0; bi < BK; ++bi) {
            if (bi >= bcnt) break;
            const int blk = b0 + bi;
            // Half-split weight loads: half=0 (lanes 0..15) loads d + qs[0..15]; half=1 (lanes 16..31) loads qs[16..31].
            // Eliminates 2x redundant weight HBM traffic and replaces 16 uint16 loads with one 16-byte aligned(2) load.
            float wd = 0.0f;
            U32x4A2 mine = {{0, 0, 0, 0}};
            if (row < n_out) {
                const Q80* wb = w + (size_t) row * nb + blk;
                if (half == 0) wd = __half2float(wb->d);
                mine = *reinterpret_cast<const U32x4A2*>(wb->qs + half * 16);
            }
            v4i a0, a1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int other = __builtin_amdgcn_permlanex16(0, mine.v[i], 0x76543210, 0xfedcba98, false, false);
                a0[i] = half ? other : mine.v[i];
                a1[i] = half ? mine.v[i] : other;
            }
            const v4i b0v = {s_x[bi][r16][0], s_x[bi][r16][1], s_x[bi][r16][2], s_x[bi][r16][3]};
            const v4i b1v = {s_x[bi][r16][4], s_x[bi][r16][5], s_x[bi][r16][6], s_x[bi][r16][7]};
            v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0v, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1v, ci, false);
            const float xd = s_xd[bi][r16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                // 2*k + half is always in [0..15] (half==0 lanes), which hold wd for rows (row0 + 0..15).
                const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
                acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
            }
        }
        if (b0 + BK < blk_end) __syncthreads();
    }

    if (r16 < ncols) {
        const size_t base = SPLIT_K ? ((size_t) sk * ncols + r16) * (size_t) n_out : (size_t) r16 * (size_t) n_out;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) out[base + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) out; (void) n_in; (void) n_out; (void) ncols; (void) split_k;
#endif
}

__global__ void __launch_bounds__(256) rdna_q80_wmma_reduce_kernel(const float* __restrict__ part,
                                                                   float* __restrict__ y,
                                                                   int n_out, int ncols, int split_k) {
    const int row = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int col = (int) blockIdx.y;
    if (row >= n_out || col >= ncols) return;
    const size_t stride = (size_t) ncols * (size_t) n_out;
    const float* p = part + (size_t) col * (size_t) n_out + row;
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) s += p[(size_t) sk * stride];
    y[(size_t) col * (size_t) n_out + row] = s;
}

// Iter 13b-2 Stage 2 (2B-Q6K): Opt-In Wave32 INT8 WMMA 16x16x16 for Q6_K x Q8_1 (strictly default OFF!).
// Maps 1-to-1 onto Q6_K's 16-element sub-blocks (each with its own int8 scale), zero split-K buffers, 4.5 KB LDS.
__global__ void __launch_bounds__(128) rdna_q6k_wmma_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                            float* __restrict__ y, int n_in, int n_out, int ncols,
                                                            const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                            int n_out2) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    int row0 = ((int) blockIdx.x * 4 + wv) * 16;
    if (w2 != nullptr && row0 >= n_out) {
        row0 -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    const int row = row0 + r16;
    const int nsb = n_in / QK;
    const int xs = n_in / 32;

    __shared__ int s_x[8][16][8];      // 8 Q8_1 blocks/superblock x 16 cols x 8 int32 = 4096 B
    __shared__ float s_xd[8][16];      // 512 B

    const int sc = tid >> 3;           // 0..15
    const int si = tid & 7;            // 0..7
    if (sc >= ncols) {
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            s_x[bi][sc][si] = 0;
            if (si == 0) s_xd[bi][sc] = 0.0f;
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint8_t* wr = (row < n_out) ? (w + (size_t) row * nsb * BB_Q6K) : nullptr;

    for (int sb = 0; sb < nsb; ++sb) {
        if (sc < ncols) {
            const Q81* xbase = x + (size_t) sc * xs + sb * 8;
#pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const Q81* xb = xbase + bi;
                s_x[bi][sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
                if (si == 0) s_xd[bi][sc] = __low2float(xb->ds);
            }
        }
        __syncthreads();

        const uint8_t* b = wr ? (wr + (size_t) sb * BB_Q6K) : nullptr;
        const float d = b ? __half2float(*reinterpret_cast<const __half*>(b + 208)) : 0.0f;

#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            U32x4A2 l_even = {{0, 0, 0, 0}};
            U32x4A2 l_odd  = {{0, 0, 0, 0}};
            U32x4A2 h_val  = {{0, 0, 0, 0}};
            if (b != nullptr) {
                l_even = *reinterpret_cast<const U32x4A2*>(b + n * 64 + half * 16);
                l_odd  = *reinterpret_cast<const U32x4A2*>(b + n * 64 + 32 + half * 16);
                h_val  = *reinterpret_cast<const U32x4A2*>(b + 128 + n * 32 + half * 16);
            }
#pragma unroll 1
            for (int qd = 0; qd < 4; ++qd) {
                const int xb = n * 4 + qd;
                const int ns = (qd >= 2) ? 4 : 0;
                const int hs = 2 * qd;
                const U32x4A2 lsrc = (qd & 1) ? l_odd : l_even;
                int mine_w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = ((uint32_t) lsrc.v[i] >> ns) & 0x0f0f0f0fu;
                    const uint32_t hi = (((uint32_t) h_val.v[i] >> hs) & 0x03030303u) << 4;
                    mine_w[i] = (int) ((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                }
                v4i a0, a1;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int other = __builtin_amdgcn_permlanex16(0, mine_w[i], 0x76543210, 0xfedcba98, false, false);
                    a0[i] = half ? other : mine_w[i];
                    a1[i] = half ? mine_w[i] : other;
                }
                const float ds_mine = b ? (d * (float) (int8_t) b[192 + n * 8 + 2 * qd + half]) : 0.0f;
                const float xd = s_xd[xb][r16];
                {
                    const v4i b0v = {s_x[xb][r16][0], s_x[xb][r16][1], s_x[xb][r16][2], s_x[xb][r16][3]};
                    v8i c0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0v, c0, false);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float ds0k = __shfl_sync(0xffffffffu, ds_mine, 2 * k + half);
                        acc[k] = fmaf(ds0k * xd, (float) c0[k], acc[k]);
                    }
                }
                {
                    const v4i b1v = {s_x[xb][r16][4], s_x[xb][r16][5], s_x[xb][r16][6], s_x[xb][r16][7]};
                    v8i c1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1v, c1, false);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float ds1k = __shfl_sync(0xffffffffu, ds_mine, 16 + 2 * k + half);
                        acc[k] = fmaf(ds1k * xd, (float) c1[k], acc[k]);
                    }
                }
            }
        }
        if (sb + 1 < nsb) __syncthreads();
    }

    if (r16 < ncols) {
        const size_t base = (size_t) r16 * (size_t) n_out;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[base + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) w2; (void) y2; (void) n_out2;
#endif
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

}  // namespace

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K")) return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC")) return f[0] == '1' ? 2 : 0;
        return 0;
    }();
    if (env == 0) return false;
    return env == 1 ? true : arch_is_rdna3_or_4();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    static const bool q6k_wmma_on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_WMMA");
        return v != nullptr && v[0] == '1';   // STRICTLY DEFAULT OFF (opt-in Stage 2 kernel)
    }();
    static const int q6k_wmma_min_t = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_WMMA_MIN_T");
        const int x = v ? std::atoi(v) : 10;
        return (x >= 1 && x <= 16) ? x : 10;
    }();
    static const int q6k_wmma_min_out = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_WMMA_MIN_OUT");
        const int x = v ? std::atoi(v) : 32768;   // Default: LM Head (n_out=248320) only -> zero MoE router KL amplification!
        return x > 0 ? x : 32768;
    }();
    if (q6k_wmma_on && ncols >= q6k_wmma_min_t && ncols <= 16 && n_out >= q6k_wmma_min_out && arch_is_gfx11_wmma() &&
        (w2 == nullptr || (n_out % 64) == 0)) {
        const unsigned wblocks = (unsigned) ((n_out + 63) / 64 + (w2 ? (n_out2 + 63) / 64 : 0));
        rdna_q6k_wmma_kernel<<<wblocks, 128, 0, s>>>(wb, x, y, n_in, n_out, ncols, w2, y2, n_out2);
        return true;
    }
    static const bool q6k_wide16 = [] {
        const char* v = std::getenv("STRATA_Q6K_WIDE16");
        return !v || v[0] != '0';
    }();
    if (q6k_wide16 && ncols > 8 && ncols <= 16) {
        switch (ncols) {
            case 9:  rdna_q6k_kernel<9><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 10: rdna_q6k_kernel<10><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 11: rdna_q6k_kernel<11><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 12: rdna_q6k_kernel<12><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 13: rdna_q6k_kernel<13><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 14: rdna_q6k_kernel<14><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            case 15: rdna_q6k_kernel<15><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
            default: rdna_q6k_kernel<16><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        }
        return true;
    }
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

static inline bool rdna_q80_wmma_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '1';   // STRICTLY DEFAULT OFF (matches STRATA_RDNA_Q6K_WMMA; fails KL<=0.005 & slower than Q80_WIDE16 at T=9..12)
    }();
    return on;
}

void rdna_q80_wmma_init() {
    if (!rdna_q80_wmma_enabled()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_wmma_part[dev] != nullptr) return;
    float* p = nullptr;
    if (cudaMalloc((void**) &p, kWmmaPartFloats * sizeof(float)) == cudaSuccess) g_wmma_part[dev] = p;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    if (!rdna_q80_wmma_enabled()) return false;
    static const int min_t = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA_MIN_T");
        // Strictly opt-in (STRATA_RDNA_Q80_WMMA=1). At ncols <= 8, coalesced 1-pass small_mmvq<Q80Block, 8>
        // is HBM-bound and bit-exact; at ncols 9..16, 13b-1's bit-exact STRATA_Q80_WIDE16 is default.
        const int x = v ? std::atoi(v) : 9;
        return (x >= 4 && x <= 16) ? x : 9;
    }();
    static const int target_wgs = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA_TARGET");
        const int x = v ? std::atoi(v) : 192;
        return (x >= 64 && x <= 512) ? x : 192;
    }();
    if (ncols < min_t || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        if (ncols < 8) return false;
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const int nb = n_in / 32;
    const int row_blocks = (n_out + 63) / 64;
    int dev = 0;
    float* part = nullptr;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        part = g_wmma_part[dev];
        if (part == nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing((cudaStream_t) stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                rdna_q80_wmma_init();
                part = g_wmma_part[dev];
            }
        }
    }
    int split_k = 1;
    if (part != nullptr && row_blocks < target_wgs && nb >= 8) {
        const int want = (target_wgs + row_blocks - 1) / row_blocks;
        const int max_by_k = nb / 4;
        // Iter 11a: use max ncols (16) instead of runtime ncols so split_k (and FP32 reduction order)
        // is bitwise invariant across all ncols in [min_t..16].
        const int max_by_buf = (int) (kWmmaPartFloats / ((size_t) 16 * (size_t) n_out));
        int sk = want;
        if (sk > 16) sk = 16;
        if (sk > max_by_k) sk = max_by_k;
        if (sk > max_by_buf) sk = max_by_buf;
        if (sk >= 2) split_k = sk;
    }
    cudaStream_t s = (cudaStream_t) stream;
    if (split_k > 1) {
        rdna_q80_wmma_t8_kernel<true><<<dim3((unsigned) row_blocks, (unsigned) split_k), 128, 0, s>>>(
            static_cast<const Q80*>(w), static_cast<const Q81*>(xq), part, n_in, n_out, ncols, split_k);
        rdna_q80_wmma_reduce_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) ncols), 256, 0, s>>>(
            part, y, n_out, ncols, split_k);
    } else {
        rdna_q80_wmma_t8_kernel<false><<<(unsigned) row_blocks, 128, 0, s>>>(
            static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols, 1);
    }
    return true;
}

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
void rdna_q80_wmma_init() {}

#endif

}  // namespace strata::kernels
