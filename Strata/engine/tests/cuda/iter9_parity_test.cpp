// tests/cuda/iter9_parity_test.cpp - Standalone <50 ms STRICT BITWISE-EXACT (bit_diff == 0) HIP parity tests
// for Iter 9 Track 2 Item 3 (STRATA_OUT_QUANT_FUSE=1: 30x GDN out_norm/groups+q8_1 & 10x QSA gate_apply+q8_1):
//   1. gdn_step_norm_groups(..., xq_out) vs gdn_step_norm_groups(..., nullptr) + native_quantize_q8_1
//      (1..3 slot groups, T=1..16, commit=false/true, xq_base=0 and >0) -> bit_diff == 0!
//   2. gdn_step_norm_multi(..., xq_out) vs gdn_step_norm_multi(..., nullptr) + native_quantize_q8_1
//      (solo split & non-split paths, T=1,2,4,8) -> bit_diff == 0!
//   3. native_qsa_gate_apply_quantize_q8_1 vs native_qsa_gate_apply + native_quantize_q8_1
//      (head_dim=256, n_head=16*T, T=1,2,4,8,12,16, output!=nullptr & output==nullptr) -> bit_diff == 0!
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "iter9_parity_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

void test_gdn_groups_quant(const std::vector<int>& group_lens, int xq_base, bool commit, cudaStream_t s) {
    // Qwen4-35B-A3B GDN geometry: S=128, h_k=16, h_v=32 -> value_dim=4096, conv_channels=128*(16+16+32)=8192
    const int S = 128;
    const int h_k = 16;
    const int h_v = 32;
    const int C = S * (2 * h_k + h_v);
    const int ZV = S * h_v;
    const int n_grp = (int) group_lens.size();
    int total_t = xq_base;
    for (int l : group_lens) total_t += l;
    const int active_t = total_t - xq_base;
    const size_t state_floats = (size_t) S * h_v * S;
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(ZV, active_t);

    std::mt19937 rng(9100u + (uint32_t) total_t * 17u + (uint32_t) xq_base * 31u + (commit ? 1u : 0u));
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_state((size_t) n_grp * state_floats);
    std::vector<float> h_h((size_t) total_t * C);
    std::vector<float> h_gate((size_t) total_t * h_v);
    std::vector<float> h_beta((size_t) total_t * h_v);
    std::vector<float> h_z((size_t) total_t * ZV);
    std::vector<float> h_gamma((size_t) S);
    for (float& v : h_state) v = 0.05f * nd(rng);
    for (float& v : h_h) v = nd(rng);
    for (float& v : h_gate) v = -0.3f - std::fabs(nd(rng));
    for (float& v : h_beta) v = 0.1f + 0.4f * std::min(1.0f, std::fabs(nd(rng)));
    for (float& v : h_z) v = nd(rng);
    for (float& v : h_gamma) v = 0.5f + 0.5f * nd(rng);

    float *d_st_ref = nullptr, *d_st_f = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr;
    float *d_z = nullptr, *d_gamma = nullptr, *d_y_ref = nullptr, *d_y_f = nullptr;
    int32_t* d_keep = nullptr;
    uint8_t *d_xq_ref = nullptr, *d_xq_f = nullptr;
    ck(cudaMalloc(&d_st_ref, h_state.size() * sizeof(float)), "malloc st_ref");
    ck(cudaMalloc(&d_st_f, h_state.size() * sizeof(float)), "malloc st_f");
    ck(cudaMalloc(&d_h, h_h.size() * sizeof(float)), "malloc h");
    ck(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)), "malloc gate");
    ck(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)), "malloc beta");
    ck(cudaMalloc(&d_z, h_z.size() * sizeof(float)), "malloc z");
    ck(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)), "malloc gamma");
    ck(cudaMalloc(&d_y_ref, (size_t) total_t * ZV * sizeof(float)), "malloc y_ref");
    ck(cudaMalloc(&d_y_f, (size_t) total_t * ZV * sizeof(float)), "malloc y_f");
    ck(cudaMalloc(&d_keep, (size_t) n_grp * sizeof(int32_t)), "malloc keep");
    ck(cudaMalloc(&d_xq_ref, xq_bytes), "malloc xq_ref");
    ck(cudaMalloc(&d_xq_f, xq_bytes), "malloc xq_f");

    ck(cudaMemcpy(d_st_ref, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D st_ref");
    ck(cudaMemcpy(d_st_f, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D st_f");
    ck(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D h");
    ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gate");
    ck(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D beta");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D z");
    ck(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gamma");
    std::vector<int32_t> h_keep(n_grp, 1);
    ck(cudaMemcpy(d_keep, h_keep.data(), h_keep.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D keep");
    ck(cudaMemsetAsync(d_y_ref, 0, (size_t) total_t * ZV * sizeof(float), s), "zero y_ref");
    ck(cudaMemsetAsync(d_y_f, 0, (size_t) total_t * ZV * sizeof(float), s), "zero y_f");
    ck(cudaMemsetAsync(d_xq_ref, 0x5a, xq_bytes, s), "fill xq_ref");
    ck(cudaMemsetAsync(d_xq_f, 0xa5, xq_bytes, s), "fill xq_f");

    strata::kernels::GdnGroups gg_ref{}, gg_f{};
    gg_ref.xq_base = xq_base;
    gg_f.xq_base = xq_base;
    int pos = xq_base;
    for (int i = 0; i < n_grp; ++i) {
        gg_ref.state[i] = d_st_ref + (size_t) i * state_floats;
        gg_f.state[i] = d_st_f + (size_t) i * state_floats;
        gg_ref.first[i] = gg_f.first[i] = pos;
        gg_ref.ntok[i] = gg_f.ntok[i] = group_lens[i];
        gg_ref.keep[i] = gg_f.keep[i] = commit ? (d_keep + i) : nullptr;
        pos += group_lens[i];
    }
    gg_ref.n = gg_f.n = n_grp;

    const float eps = 1e-6f;
    strata::kernels::gdn_step_norm_groups(gg_ref, d_h, C, d_gate, d_beta, d_z, d_gamma, eps, d_y_ref, h_k, h_v, commit, s, nullptr);
    strata::kernels::native_quantize_q8_1(d_y_ref + (size_t) xq_base * ZV, d_xq_ref, ZV, active_t, s);
    strata::kernels::gdn_step_norm_groups(gg_f, d_h, C, d_gate, d_beta, d_z, d_gamma, eps, d_y_f, h_k, h_v, commit, s, d_xq_f);
    ck(cudaStreamSynchronize(s), "sync gdn_groups");

    std::vector<uint8_t> xr(xq_bytes), xf(xq_bytes);
    ck(cudaMemcpy(xr.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost), "D2H xr");
    ck(cudaMemcpy(xf.data(), d_xq_f, xq_bytes, cudaMemcpyDeviceToHost), "D2H xf");

    size_t byte_diff = 0;
    for (size_t i = 0; i < xq_bytes; ++i)
        if (xr[i] != xf[i]) ++byte_diff;
    std::printf("[PASS-CHECK] gdn_step_norm_groups n_grp=%d active_t=%d xq_base=%d commit=%d: byte_diff=%zu/%zu\n",
                n_grp, active_t, xq_base, (int) commit, byte_diff, xq_bytes);
    if (byte_diff != 0) {
        std::fprintf(stderr, "FAIL gdn_step_norm_groups: byte_diff=%zu\n", byte_diff);
        std::exit(1);
    }

    cudaFree(d_st_ref); cudaFree(d_st_f); cudaFree(d_h); cudaFree(d_gate); cudaFree(d_beta);
    cudaFree(d_z); cudaFree(d_gamma); cudaFree(d_y_ref); cudaFree(d_y_f); cudaFree(d_keep);
    cudaFree(d_xq_ref); cudaFree(d_xq_f);
}

void test_gdn_solo_multi_quant(int n_tok, cudaStream_t s) {
    const int S = 128, h_k = 16, h_v = 32;
    const int C = S * (2 * h_k + h_v), ZV = S * h_v;
    const size_t state_floats = (size_t) S * h_v * S;
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(ZV, n_tok);

    std::mt19937 rng(9300u + (uint32_t) n_tok);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_state(state_floats), h_h((size_t) n_tok * C), h_gate((size_t) n_tok * h_v),
        h_beta((size_t) n_tok * h_v), h_z((size_t) n_tok * ZV), h_gamma((size_t) S);
    for (float& v : h_state) v = 0.05f * nd(rng);
    for (float& v : h_h) v = nd(rng);
    for (float& v : h_gate) v = -0.3f - std::fabs(nd(rng));
    for (float& v : h_beta) v = 0.1f + 0.4f * std::min(1.0f, std::fabs(nd(rng)));
    for (float& v : h_z) v = nd(rng);
    for (float& v : h_gamma) v = 0.5f + 0.5f * nd(rng);

    float *d_st = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr,
          *d_gamma = nullptr, *d_y_ref = nullptr, *d_y_f = nullptr;
    uint8_t *d_xq_ref = nullptr, *d_xq_f = nullptr;
    ck(cudaMalloc(&d_st, state_floats * sizeof(float)), "malloc solo st");
    ck(cudaMalloc(&d_h, h_h.size() * sizeof(float)), "malloc solo h");
    ck(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)), "malloc solo gate");
    ck(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)), "malloc solo beta");
    ck(cudaMalloc(&d_z, h_z.size() * sizeof(float)), "malloc solo z");
    ck(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)), "malloc solo gamma");
    ck(cudaMalloc(&d_y_ref, (size_t) n_tok * ZV * sizeof(float)), "malloc solo y_ref");
    ck(cudaMalloc(&d_y_f, (size_t) n_tok * ZV * sizeof(float)), "malloc solo y_f");
    ck(cudaMalloc(&d_xq_ref, xq_bytes), "malloc solo xq_ref");
    ck(cudaMalloc(&d_xq_f, xq_bytes), "malloc solo xq_f");

    ck(cudaMemcpy(d_st, h_state.data(), state_floats * sizeof(float), cudaMemcpyHostToDevice), "H2D solo st");
    ck(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D solo h");
    ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D solo gate");
    ck(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D solo beta");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D solo z");
    ck(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D solo gamma");
    ck(cudaMemsetAsync(d_xq_ref, 0x5a, xq_bytes, s), "fill solo xr");
    ck(cudaMemsetAsync(d_xq_f, 0xa5, xq_bytes, s), "fill solo xf");

    const float eps = 1e-6f;
    strata::kernels::gdn_step_norm_multi(d_st, d_h, C, d_gate, d_beta, d_z, d_gamma, eps, d_y_ref, h_k, h_v, n_tok, nullptr, s, 0, nullptr);
    strata::kernels::native_quantize_q8_1(d_y_ref, d_xq_ref, ZV, n_tok, s);
    strata::kernels::gdn_step_norm_multi(d_st, d_h, C, d_gate, d_beta, d_z, d_gamma, eps, d_y_f, h_k, h_v, n_tok, nullptr, s, 0, d_xq_f);
    ck(cudaStreamSynchronize(s), "sync gdn_solo");

    std::vector<uint8_t> xr(xq_bytes), xf(xq_bytes);
    ck(cudaMemcpy(xr.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost), "D2H solo xr");
    ck(cudaMemcpy(xf.data(), d_xq_f, xq_bytes, cudaMemcpyDeviceToHost), "D2H solo xf");

    size_t byte_diff = 0;
    for (size_t i = 0; i < xq_bytes; ++i)
        if (xr[i] != xf[i]) ++byte_diff;
    std::printf("[PASS-CHECK] gdn_step_norm_multi T=%d: byte_diff=%zu/%zu\n", n_tok, byte_diff, xq_bytes);
    if (byte_diff != 0) {
        std::fprintf(stderr, "FAIL gdn_step_norm_multi T=%d: byte_diff=%zu\n", n_tok, byte_diff);
        std::exit(1);
    }

    cudaFree(d_st); cudaFree(d_h); cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_z);
    cudaFree(d_gamma); cudaFree(d_y_ref); cudaFree(d_y_f); cudaFree(d_xq_ref); cudaFree(d_xq_f);
}

void test_qsa_gate_quant(int n_tok, bool write_fp32, cudaStream_t s) {
    const int n_heads_per_tok = 16;
    const int head_dim = 256;
    const int n_head = n_tok * n_heads_per_tok;
    const int row_dim = n_heads_per_tok * head_dim;
    const size_t count = (size_t) n_head * head_dim;
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(row_dim, n_tok);

    std::mt19937 rng(9500u + (uint32_t) n_tok * 29u + (write_fp32 ? 1u : 0u));
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_attn(count), h_qfull(count * 2u);
    for (float& v : h_attn) v = nd(rng);
    for (float& v : h_qfull) v = nd(rng);

    float *d_attn = nullptr, *d_qfull = nullptr, *d_out_ref = nullptr, *d_out_f = nullptr;
    uint8_t *d_xq_ref = nullptr, *d_xq_f = nullptr;
    ck(cudaMalloc(&d_attn, count * sizeof(float)), "malloc qsa attn");
    ck(cudaMalloc(&d_qfull, count * 2u * sizeof(float)), "malloc qsa qfull");
    ck(cudaMalloc(&d_out_ref, count * sizeof(float)), "malloc qsa out_ref");
    ck(cudaMalloc(&d_out_f, count * sizeof(float)), "malloc qsa out_f");
    ck(cudaMalloc(&d_xq_ref, xq_bytes), "malloc qsa xq_ref");
    ck(cudaMalloc(&d_xq_f, xq_bytes), "malloc qsa xq_f");

    ck(cudaMemcpy(d_attn, h_attn.data(), count * sizeof(float), cudaMemcpyHostToDevice), "H2D qsa attn");
    ck(cudaMemcpy(d_qfull, h_qfull.data(), count * 2u * sizeof(float), cudaMemcpyHostToDevice), "H2D qsa qfull");
    ck(cudaMemsetAsync(d_xq_ref, 0x5a, xq_bytes, s), "fill qsa xr");
    ck(cudaMemsetAsync(d_xq_f, 0xa5, xq_bytes, s), "fill qsa xf");

    strata::kernels::native_qsa_gate_apply(d_attn, d_qfull, d_out_ref, n_head, head_dim, s);
    strata::kernels::native_quantize_q8_1(d_out_ref, d_xq_ref, row_dim, n_tok, s);
    strata::kernels::native_qsa_gate_apply_quantize_q8_1(
        d_attn, d_qfull, write_fp32 ? d_out_f : nullptr, d_xq_f, n_head, head_dim, s);
    ck(cudaStreamSynchronize(s), "sync qsa_gate_quant");

    std::vector<uint8_t> xr(xq_bytes), xf(xq_bytes);
    ck(cudaMemcpy(xr.data(), d_xq_ref, xq_bytes, cudaMemcpyDeviceToHost), "D2H qsa xr");
    ck(cudaMemcpy(xf.data(), d_xq_f, xq_bytes, cudaMemcpyDeviceToHost), "D2H qsa xf");

    size_t byte_diff = 0;
    for (size_t i = 0; i < xq_bytes; ++i)
        if (xr[i] != xf[i]) ++byte_diff;
    size_t fp32_diff = 0;
    if (write_fp32) {
        std::vector<float> or_h(count), of_h(count);
        ck(cudaMemcpy(or_h.data(), d_out_ref, count * sizeof(float), cudaMemcpyDeviceToHost), "D2H out_ref");
        ck(cudaMemcpy(of_h.data(), d_out_f, count * sizeof(float), cudaMemcpyDeviceToHost), "D2H out_f");
        for (size_t i = 0; i < count; ++i)
            if (std::memcmp(&or_h[i], &of_h[i], sizeof(float)) != 0) ++fp32_diff;
    }
    std::printf("[PASS-CHECK] qsa_gate_apply_quantize_q8_1 T=%d write_fp32=%d: byte_diff=%zu/%zu fp32_diff=%zu\n",
                n_tok, (int) write_fp32, byte_diff, xq_bytes, fp32_diff);
    if (byte_diff != 0 || fp32_diff != 0) {
        std::fprintf(stderr, "FAIL qsa_gate_apply_quantize_q8_1 T=%d: byte_diff=%zu fp32_diff=%zu\n",
                     n_tok, byte_diff, fp32_diff);
        std::exit(1);
    }

    cudaFree(d_attn); cudaFree(d_qfull); cudaFree(d_out_ref); cudaFree(d_out_f);
    cudaFree(d_xq_ref); cudaFree(d_xq_f);
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream create");

    // 1. 30x GDN batch groups + q8_1 (strict bit_diff == 0)
    test_gdn_groups_quant({1, 1, 1}, 0, true, s);
    test_gdn_groups_quant({5, 5, 5}, 0, false, s);
    test_gdn_groups_quant({6, 5, 5}, 0, false, s);
    test_gdn_groups_quant({4, 4, 4, 4}, 0, false, s);
    test_gdn_groups_quant({2, 3}, 4, false, s);

    // 2. 30x GDN solo multi + q8_1 (strict bit_diff == 0)
    for (int t : {1, 2, 4, 8}) test_gdn_solo_multi_quant(t, s);

    // 3. 10x QSA gate_apply + q8_1 (strict bit_diff == 0, both nullptr & fp32 out)
    for (int t : {1, 2, 4, 8, 12, 16}) {
        test_qsa_gate_quant(t, false, s);
        test_qsa_gate_quant(t, true, s);
    }

    cudaStreamDestroy(s);
    std::printf("ALL ITER 9 PARITY TESTS PASSED\n");
    return 0;
}
