// tests/cuda/iter8_parity_test.cpp - Standalone <50 ms HIP parity tests for Iter 8 kernels:
//   1. native_qsa_rms_norm_rope (STRATA_NORM_ROPE=1, fuse_nr) vs native_qsa_rms_norm_weighted + native_rope_apply
//   2. bf16_gemv_fp32_mmvf_multi_pair (STRATA_QSA_PAIR_FUSE=1, idx_k 128 + idx_q 512) vs 2x bf16_gemv_fp32_mmvf_multi
//   3. native_mmvq_pair2 (Q8_0 wk 512 + wv 512, T=2,4,8,9,12,16 incl. chunked 9..16) vs 2x native_mmvq
//   4. route_and_plan_256x8 (m8 & new m16 kernel, n_tok=8,9,12,16) vs native_router_topk_logits + resident_hits_plan
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "iter8_parity_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + rounding) >> 16);
}

std::vector<uint8_t> make_q8_0_weights(int n_in, int n_out, uint32_t seed) {
    const size_t bytes = strata::kernels::native_mmvq_weight_bytes(8, n_in, n_out);
    std::vector<uint8_t> w(bytes);
    std::mt19937 rng(seed);
    const int nb = n_in / 32;
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + ((size_t) r * nb + b) * 34u;
            const uint16_t db = f32_to_f16_bits(0.005f + 0.015f * ((float) (rng() & 255) / 255.0f));
            blk[0] = (uint8_t) (db & 0xffu);
            blk[1] = (uint8_t) (db >> 8);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
    }
    return w;
}

void test_norm_rope(int head_dim, int in_stride, int rows, cudaStream_t s) {
    std::mt19937 rng(4200u + (uint32_t) head_dim * 13u + (uint32_t) in_stride + (uint32_t) rows);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) rows * in_stride);
    std::vector<float> h_x_tight((size_t) rows * head_dim);
    std::vector<float> h_gamma((size_t) head_dim);
    std::vector<int> h_pos((size_t) rows);
    for (float& v : h_x) v = nd(rng);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(h_x_tight.data() + (size_t) r * head_dim, h_x.data() + (size_t) r * in_stride,
                    (size_t) head_dim * sizeof(float));
        h_pos[(size_t) r] = 17 + (r % 5) * 313;
    }
    for (float& g : h_gamma) g = 0.5f + 0.5f * nd(rng);

    float *d_x = nullptr, *d_xt = nullptr, *d_gamma = nullptr, *d_norm = nullptr, *d_ref = nullptr, *d_fused = nullptr;
    int* d_pos = nullptr;
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc nr x");
    ck(cudaMalloc(&d_xt, h_x_tight.size() * sizeof(float)), "malloc nr xt");
    ck(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)), "malloc nr gamma");
    ck(cudaMalloc(&d_norm, h_x_tight.size() * sizeof(float)), "malloc nr norm");
    ck(cudaMalloc(&d_ref, h_x_tight.size() * sizeof(float)), "malloc nr ref");
    ck(cudaMalloc(&d_fused, h_x_tight.size() * sizeof(float)), "malloc nr fused");
    ck(cudaMalloc(&d_pos, h_pos.size() * sizeof(int)), "malloc nr pos");

    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D nr x");
    ck(cudaMemcpy(d_xt, h_x_tight.data(), h_x_tight.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D nr xt");
    ck(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D nr gamma");
    ck(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D nr pos");

    const float eps = 1e-6f;
    const strata::kernels::RopeScaling scaling{};
    strata::kernels::native_rope_set_enabled(true);

    strata::kernels::native_qsa_rms_norm_weighted(d_xt, d_gamma, d_norm, head_dim, rows, eps, s);
    strata::kernels::native_rope_apply(d_norm, d_ref, rows, head_dim, 64, scaling, d_pos, s);
    strata::kernels::native_qsa_rms_norm_rope(d_x, in_stride, d_gamma, d_fused, rows, head_dim, 64, eps, scaling, d_pos, s);
    ck(cudaStreamSynchronize(s), "sync nr");

    std::vector<float> ref(h_x_tight.size()), fused(h_x_tight.size());
    ck(cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H nr ref");
    ck(cudaMemcpy(fused.data(), d_fused, fused.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H nr fused");

    size_t bit_diff = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &fused[i], sizeof(float)) != 0) ++bit_diff;
        max_abs = std::max(max_abs, std::fabs(ref[i] - fused[i]));
    }
    std::printf("[PASS-CHECK] norm_rope hd=%d stride=%d rows=%d: bit_diff=%zu max_abs=%.3e\n",
                head_dim, in_stride, rows, bit_diff, max_abs);
    if (bit_diff != 0) {
        std::fprintf(stderr, "FAIL norm_rope hd=%d stride=%d rows=%d: bit_diff=%zu max_abs=%.3e\n",
                     head_dim, in_stride, rows, bit_diff, max_abs);
        std::exit(1);
    }

    cudaFree(d_x); cudaFree(d_xt); cudaFree(d_gamma); cudaFree(d_norm); cudaFree(d_ref); cudaFree(d_fused); cudaFree(d_pos);
}

void test_bf16_pair(int n_in, int n_out1, int n_out2, const std::vector<int>& ts, cudaStream_t s) {
    std::mt19937 rng(5100u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int max_t = *std::max_element(ts.begin(), ts.end());
    std::vector<float> h_x((size_t) max_t * n_in);
    std::vector<uint16_t> h_w1((size_t) n_out1 * n_in);
    std::vector<uint16_t> h_w2((size_t) n_out2 * n_in);
    for (float& v : h_x) v = nd(rng);
    for (uint16_t& b : h_w1) b = f32_to_bf16_bits(0.1f * nd(rng));
    for (uint16_t& b : h_w2) b = f32_to_bf16_bits(0.1f * nd(rng));

    float *d_x = nullptr, *d_y1_ref = nullptr, *d_y2_ref = nullptr, *d_y1_f = nullptr, *d_y2_f = nullptr;
    uint16_t *d_w1 = nullptr, *d_w2 = nullptr;
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc bf16 x");
    ck(cudaMalloc(&d_w1, h_w1.size() * sizeof(uint16_t)), "malloc bf16 w1");
    ck(cudaMalloc(&d_w2, h_w2.size() * sizeof(uint16_t)), "malloc bf16 w2");
    ck(cudaMalloc(&d_y1_ref, (size_t) max_t * n_out1 * sizeof(float)), "malloc bf16 y1_ref");
    ck(cudaMalloc(&d_y2_ref, (size_t) max_t * n_out2 * sizeof(float)), "malloc bf16 y2_ref");
    ck(cudaMalloc(&d_y1_f, (size_t) max_t * n_out1 * sizeof(float)), "malloc bf16 y1_f");
    ck(cudaMalloc(&d_y2_f, (size_t) max_t * n_out2 * sizeof(float)), "malloc bf16 y2_f");

    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D bf16 x");
    ck(cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D bf16 w1");
    ck(cudaMemcpy(d_w2, h_w2.data(), h_w2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D bf16 w2");

    for (int t : ts) {
        ck(cudaMemsetAsync(d_y1_ref, 0, (size_t) t * n_out1 * sizeof(float), s), "zero y1_ref");
        ck(cudaMemsetAsync(d_y2_ref, 0, (size_t) t * n_out2 * sizeof(float), s), "zero y2_ref");
        ck(cudaMemsetAsync(d_y1_f, 0, (size_t) t * n_out1 * sizeof(float), s), "zero y1_f");
        ck(cudaMemsetAsync(d_y2_f, 0, (size_t) t * n_out2 * sizeof(float), s), "zero y2_f");

        strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, n_in, d_w1, d_y1_ref, n_out1, n_in, n_out1, t, s);
        strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, n_in, d_w2, d_y2_ref, n_out2, n_in, n_out2, t, s);
        const bool ok = strata::kernels::bf16_gemv_fp32_mmvf_multi_pair(
            d_x, n_in, d_w1, d_y1_f, n_out1, n_out1, d_w2, d_y2_f, n_out2, n_out2, n_in, t, s);
        if (!ok) {
            std::fprintf(stderr, "FAIL bf16_pair T=%d returned false (is STRATA_MMVF_ROWS=1 set?)\n", t);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "sync bf16_pair");

        std::vector<float> y1r((size_t) t * n_out1), y1f((size_t) t * n_out1);
        std::vector<float> y2r((size_t) t * n_out2), y2f((size_t) t * n_out2);
        ck(cudaMemcpy(y1r.data(), d_y1_ref, y1r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y1r");
        ck(cudaMemcpy(y1f.data(), d_y1_f, y1f.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y1f");
        ck(cudaMemcpy(y2r.data(), d_y2_ref, y2r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y2r");
        ck(cudaMemcpy(y2f.data(), d_y2_f, y2f.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y2f");

        size_t diff1 = 0, diff2 = 0;
        for (size_t i = 0; i < y1r.size(); ++i)
            if (std::memcmp(&y1r[i], &y1f[i], sizeof(float)) != 0) ++diff1;
        for (size_t i = 0; i < y2r.size(); ++i)
            if (std::memcmp(&y2r[i], &y2f[i], sizeof(float)) != 0) ++diff2;
        std::printf("[PASS-CHECK] bf16_pair (%d+%d)x%d T=%d: bit_diff1=%zu bit_diff2=%zu\n",
                    n_out1, n_out2, n_in, t, diff1, diff2);
        if (diff1 != 0 || diff2 != 0) {
            std::fprintf(stderr, "FAIL bf16_pair T=%d: diff1=%zu diff2=%zu\n", t, diff1, diff2);
            std::exit(1);
        }
    }

    cudaFree(d_x); cudaFree(d_w1); cudaFree(d_w2);
    cudaFree(d_y1_ref); cudaFree(d_y2_ref); cudaFree(d_y1_f); cudaFree(d_y2_f);
}

void test_q8_0_pair2_wide(int n_in, int n_out1, int n_out2, const std::vector<int>& ts, cudaStream_t s) {
    auto h_w1 = make_q8_0_weights(n_in, n_out1, 6101u);
    auto h_w2 = make_q8_0_weights(n_in, n_out2, 6202u);
    const int max_t = *std::max_element(ts.begin(), ts.end());
    std::mt19937 rng(6303u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) max_t * n_in);
    for (float& v : h_x) v = nd(rng);

    void *d_w1 = nullptr, *d_w2 = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y1_ref = nullptr, *d_y2_ref = nullptr, *d_y1_f = nullptr, *d_y2_f = nullptr;
    ck(cudaMalloc(&d_w1, h_w1.size()), "malloc q8 w1");
    ck(cudaMalloc(&d_w2, h_w2.size()), "malloc q8 w2");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc q8 x");
    ck(cudaMalloc(&d_xq, (size_t) max_t * strata::kernels::native_q8_1_bytes(n_in, 1)), "malloc q8 xq");
    ck(cudaMalloc(&d_y1_ref, (size_t) max_t * n_out1 * sizeof(float)), "malloc q8 y1_ref");
    ck(cudaMalloc(&d_y2_ref, (size_t) max_t * n_out2 * sizeof(float)), "malloc q8 y2_ref");
    ck(cudaMalloc(&d_y1_f, (size_t) max_t * n_out1 * sizeof(float)), "malloc q8 y1_f");
    ck(cudaMalloc(&d_y2_f, (size_t) max_t * n_out2 * sizeof(float)), "malloc q8 y2_f");

    ck(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "H2D q8 w1");
    ck(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "H2D q8 w2");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q8 x");

    for (int t : ts) {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, t, s);
        ck(cudaMemsetAsync(d_y1_ref, 0, (size_t) t * n_out1 * sizeof(float), s), "zero q8 y1r");
        ck(cudaMemsetAsync(d_y2_ref, 0, (size_t) t * n_out2 * sizeof(float), s), "zero q8 y2r");
        ck(cudaMemsetAsync(d_y1_f, 0, (size_t) t * n_out1 * sizeof(float), s), "zero q8 y1f");
        ck(cudaMemsetAsync(d_y2_f, 0, (size_t) t * n_out2 * sizeof(float), s), "zero q8 y2f");

        strata::kernels::native_mmvq(8, d_w1, d_xq, d_y1_ref, n_in, n_out1, t, s);
        strata::kernels::native_mmvq(8, d_w2, d_xq, d_y2_ref, n_in, n_out2, t, s);
        const bool ok = strata::kernels::native_mmvq_pair2(8, d_w1, d_w2, d_xq, d_y1_f, d_y2_f, n_in, n_out1, n_out2, t, s);
        if (!ok) {
            std::fprintf(stderr, "FAIL q8_0_pair2 T=%d returned false\n", t);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "sync q8_0_pair2");

        std::vector<float> y1r((size_t) t * n_out1), y1f((size_t) t * n_out1);
        std::vector<float> y2r((size_t) t * n_out2), y2f((size_t) t * n_out2);
        ck(cudaMemcpy(y1r.data(), d_y1_ref, y1r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H q8 y1r");
        ck(cudaMemcpy(y1f.data(), d_y1_f, y1f.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H q8 y1f");
        ck(cudaMemcpy(y2r.data(), d_y2_ref, y2r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H q8 y2r");
        ck(cudaMemcpy(y2f.data(), d_y2_f, y2f.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H q8 y2f");

        size_t diff1 = 0, diff2 = 0;
        for (size_t i = 0; i < y1r.size(); ++i)
            if (std::memcmp(&y1r[i], &y1f[i], sizeof(float)) != 0) ++diff1;
        for (size_t i = 0; i < y2r.size(); ++i)
            if (std::memcmp(&y2r[i], &y2f[i], sizeof(float)) != 0) ++diff2;
        std::printf("[PASS-CHECK] q8_0_pair2 (%d+%d)x%d T=%d: bit_diff1=%zu bit_diff2=%zu\n",
                    n_out1, n_out2, n_in, t, diff1, diff2);
        if (diff1 != 0 || diff2 != 0) {
            std::fprintf(stderr, "FAIL q8_0_pair2 T=%d: diff1=%zu diff2=%zu\n", t, diff1, diff2);
            std::exit(1);
        }
    }

    cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_y1_ref); cudaFree(d_y2_ref); cudaFree(d_y1_f); cudaFree(d_y2_f);
}

void test_route_and_plan_wide(const std::vector<int>& ts, cudaStream_t s) {
    if (!strata::kernels::route_and_plan_256x8_supported()) {
        std::fprintf(stderr, "FAIL route_and_plan_256x8_supported() == false\n");
        std::exit(1);
    }
    const int K = 8;
    const int NE = 256;
    const int max_t = 16;
    const long long capx = (long long) max_t * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const long long plan_i32 = ptr_off + 4 * capx + (capx + 1) + 16;

    std::mt19937 rng(7100u);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<int32_t> h_res(NE);
    for (int e = 0; e < NE; ++e) h_res[(size_t) e] = (e * 37 + 11) % NE;

    float *d_logits = nullptr, *d_w_ref = nullptr, *d_w_f = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_f = nullptr, *d_res = nullptr, *d_pl_ref = nullptr, *d_pl_f = nullptr;
    uint32_t* d_err = nullptr;
    ck(cudaMalloc(&d_logits, (size_t) max_t * NE * sizeof(float)), "malloc rp logits");
    ck(cudaMalloc(&d_ids_ref, (size_t) capx * sizeof(int32_t)), "malloc rp ids_ref");
    ck(cudaMalloc(&d_ids_f, (size_t) capx * sizeof(int32_t)), "malloc rp ids_f");
    ck(cudaMalloc(&d_w_ref, (size_t) capx * sizeof(float)), "malloc rp w_ref");
    ck(cudaMalloc(&d_w_f, (size_t) capx * sizeof(float)), "malloc rp w_f");
    ck(cudaMalloc(&d_res, (size_t) NE * sizeof(int32_t)), "malloc rp res");
    ck(cudaMalloc(&d_pl_ref, (size_t) plan_i32 * sizeof(int32_t)), "malloc rp pl_ref");
    ck(cudaMalloc(&d_pl_f, (size_t) plan_i32 * sizeof(int32_t)), "malloc rp pl_f");
    ck(cudaMalloc(&d_err, sizeof(uint32_t)), "malloc rp err");
    ck(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D rp res");

    const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x10000000ULL);
    const long long fake_blob = 4096LL;

    for (int n_tok : ts) {
        // Generate logits with shared hot experts across tokens to stress duplicate grouping!
        std::vector<float> h_logits((size_t) n_tok * NE);
        for (int t = 0; t < n_tok; ++t) {
            for (int e = 0; e < NE; ++e) {
                float bias = (e < 16) ? 4.0f : 0.0f;
                h_logits[(size_t) t * NE + e] = bias + nd(rng);
            }
        }
        ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D logits");
        ck(cudaMemsetAsync(d_pl_ref, 0, (size_t) plan_i32 * sizeof(int32_t), s), "zero pl_ref");
        ck(cudaMemsetAsync(d_pl_f, 0, (size_t) plan_i32 * sizeof(int32_t), s), "zero pl_f");
        ck(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), s), "zero err");

        strata::kernels::native_router_topk_logits(d_logits, d_ids_ref, d_w_ref, n_tok, s);
        strata::kernels::resident_hits_plan(d_ids_ref, n_tok * K, K, d_res, NE, fake_base, nullptr, fake_blob, d_pl_ref, capx, s);
        strata::kernels::route_and_plan_256x8(d_logits, d_ids_f, d_w_f, n_tok, d_res, fake_base, nullptr, fake_blob, d_pl_f, capx, s, d_err);
        ck(cudaStreamSynchronize(s), "sync rp");

        std::vector<int32_t> idr((size_t) n_tok * K), idf((size_t) n_tok * K);
        std::vector<float> wr((size_t) n_tok * K), wf((size_t) n_tok * K);
        std::vector<int32_t> plr((size_t) plan_i32), plf((size_t) plan_i32);
        uint32_t err_val = 0;
        ck(cudaMemcpy(idr.data(), d_ids_ref, idr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H idr");
        ck(cudaMemcpy(idf.data(), d_ids_f, idf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H idf");
        ck(cudaMemcpy(wr.data(), d_w_ref, wr.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H wr");
        ck(cudaMemcpy(wf.data(), d_w_f, wf.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H wf");
        ck(cudaMemcpy(plr.data(), d_pl_ref, plr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H plr");
        ck(cudaMemcpy(plf.data(), d_pl_f, plf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H plf");
        ck(cudaMemcpy(&err_val, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H err");

        if (err_val != 0) {
            std::fprintf(stderr, "FAIL route_and_plan n_tok=%d: plan_err=%u\n", n_tok, err_val);
            std::exit(1);
        }
        for (size_t i = 0; i < idr.size(); ++i) {
            if (idr[i] != idf[i] || std::memcmp(&wr[i], &wf[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL route_and_plan n_tok=%d: routing mismatch at %zu\n", n_tok, i);
                std::exit(1);
            }
        }
        const int n_grp_r = plr[0], n_ent_r = plr[1], n_grp_f = plf[0], n_ent_f = plf[1];
        if (n_grp_r != n_grp_f || n_ent_r != n_ent_f || n_ent_f != n_tok * K || plf[2] != 0) {
            std::fprintf(stderr, "FAIL route_and_plan n_tok=%d: counts ref=(%d,%d) fused=(%d,%d,%d)\n",
                         n_tok, n_grp_r, n_ent_r, n_grp_f, n_ent_f, plf[2]);
            std::exit(1);
        }
        const int32_t* st_r = plr.data() + 4;
        const int32_t* dst_r = st_r + capx + 1;
        const int32_t* tok_r = dst_r + capx;
        const unsigned long long* ptr_r = reinterpret_cast<const unsigned long long*>(plr.data() + ptr_off);

        const int32_t* st_f = plf.data() + 4;
        const int32_t* dst_f = st_f + capx + 1;
        const int32_t* tok_f = dst_f + capx;
        const unsigned long long* ptr_f = reinterpret_cast<const unsigned long long*>(plf.data() + ptr_off);

        for (int g = 0; g <= n_grp_r; ++g) {
            if (st_r[g] != st_f[g]) {
                std::fprintf(stderr, "FAIL route_and_plan n_tok=%d: start[%d] ref=%d fused=%d\n", n_tok, g, st_r[g], st_f[g]);
                std::exit(1);
            }
        }
        for (int g = 0; g < n_grp_r; ++g) {
            if (ptr_r[g] != ptr_f[g]) {
                std::fprintf(stderr, "FAIL route_and_plan n_tok=%d: ptr[%d] mismatch\n", n_tok, g);
                std::exit(1);
            }
            std::vector<std::pair<int32_t, int32_t>> gr, gf;
            for (int j = st_r[g]; j < st_r[g + 1]; ++j) {
                gr.push_back({dst_r[j], tok_r[j]});
                gf.push_back({dst_f[j], tok_f[j]});
            }
            std::sort(gr.begin(), gr.end());
            std::sort(gf.begin(), gf.end());
            if (gr != gf) {
                std::fprintf(stderr, "FAIL route_and_plan n_tok=%d: group %d entries mismatch\n", n_tok, g);
                std::exit(1);
            }
        }
        std::printf("[PASS-CHECK] route_and_plan_256x8 n_tok=%d: n_grp=%d n_ent=%d EXACT\n", n_tok, n_grp_f, n_ent_f);
    }

    cudaFree(d_logits); cudaFree(d_ids_ref); cudaFree(d_ids_f); cudaFree(d_w_ref); cudaFree(d_w_f);
    cudaFree(d_res); cudaFree(d_pl_ref); cudaFree(d_pl_f); cudaFree(d_err);
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream create");

    // 1. fuse_nr (STRATA_NORM_ROPE=1): QSA K (hd=256, stride=256) and Q (hd=256, stride=512) + hd=128
    test_norm_rope(128, 128, 8, s);
    test_norm_rope(128, 256, 8, s);
    test_norm_rope(256, 256, 16, s);
    test_norm_rope(256, 512, 16, s);

    // 2. STRATA_QSA_PAIR_FUSE: BF16 idx_k (128) + idx_q (512), K=2048
    test_bf16_pair(2048, 128, 512, {2, 4, 8}, s);

    // 3. Q8_0 pair2 (wk 512 + wv 512, K=2048) across solo <=8 and wide batch 9..16
    test_q8_0_pair2_wide(2048, 512, 512, {2, 4, 8, 9, 12, 16}, s);

    // 4. route_and_plan_256x8 (m8 + new m16 kernel for n_tok=9..16)
    test_route_and_plan_wide({8, 9, 12, 16}, s);

    cudaStreamDestroy(s);
    std::printf("ALL ITER 8 PARITY TESTS PASSED\n");
    return 0;
}
