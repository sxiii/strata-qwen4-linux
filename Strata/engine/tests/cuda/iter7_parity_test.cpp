// tests/cuda/iter7_parity_test.cpp - Standalone <50 ms HIP parity tests for Iter 7 kernels:
//   1. native_mmvq_pair2 (GDN qkv+z unequal n_out1/n_out2 fusion: Q6_K & Q8_0) vs separate native_mmvq (BITWISE EXACT)
//   2. vhead_bitplane_argmax (RDNA3 Wave32 Stage 1 + Stage 2 exact argmax: Q6_K & Q8_0) vs brute-force native_mmvq (100% EXACT)
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/vhead_bitplane.hpp"

#include <cuda_fp16.h>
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
        std::fprintf(stderr, "iter7_parity_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

std::vector<uint8_t> make_weights(int ggml_type, int n_in, int n_out, uint32_t seed) {
    const size_t bytes = strata::kernels::native_mmvq_weight_bytes(ggml_type, n_in, n_out);
    std::vector<uint8_t> w(bytes);
    std::mt19937 rng(seed);
    if (ggml_type == 8) {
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
    } else {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = w.data() + ((size_t) r * nsb + sb) * 210u;
                for (int j = 0; j < 192; ++j) blk[j] = (uint8_t) (rng() & 0xffu);
                for (int s = 0; s < 16; ++s) blk[192 + s] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                const uint16_t db = f32_to_f16_bits(0.004f + 0.008f * ((float) (rng() & 255) / 255.0f));
                blk[208] = (uint8_t) (db & 0xffu);
                blk[209] = (uint8_t) (db >> 8);
            }
        }
    }
    return w;
}

void test_pair2(int ggml_type, const char* name, int n_in, int n_out1, int n_out2,
                const std::vector<int>& ts, cudaStream_t s) {
    auto h_w1 = make_weights(ggml_type, n_in, n_out1, 1001u + (uint32_t) ggml_type);
    auto h_w2 = make_weights(ggml_type, n_in, n_out2, 2002u + (uint32_t) ggml_type);
    const int max_t = *std::max_element(ts.begin(), ts.end());
    std::mt19937 rng(3003u + (uint32_t) ggml_type);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) max_t * n_in);
    for (float& v : h_x) v = nd(rng);

    void *d_w1 = nullptr, *d_w2 = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y1_ref = nullptr, *d_y2_ref = nullptr, *d_y1_f = nullptr, *d_y2_f = nullptr;
    ck(cudaMalloc(&d_w1, h_w1.size()), "malloc w1");
    ck(cudaMalloc(&d_w2, h_w2.size()), "malloc w2");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, (size_t) max_t * strata::kernels::native_q8_1_bytes(n_in, 1)), "malloc xq");
    ck(cudaMalloc(&d_y1_ref, (size_t) max_t * n_out1 * sizeof(float)), "malloc y1_ref");
    ck(cudaMalloc(&d_y2_ref, (size_t) max_t * n_out2 * sizeof(float)), "malloc y2_ref");
    ck(cudaMalloc(&d_y1_f, (size_t) max_t * n_out1 * sizeof(float)), "malloc y1_f");
    ck(cudaMalloc(&d_y2_f, (size_t) max_t * n_out2 * sizeof(float)), "malloc y2_f");

    ck(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "H2D w1");
    ck(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "H2D w2");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    for (int T : ts) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            strata::kernels::native_quantize_q8_1(
                d_x + (size_t) t0 * n_in,
                reinterpret_cast<uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                n_in, nt, s);
        }
        ck(cudaMemsetAsync(d_y1_ref, 0, (size_t) T * n_out1 * sizeof(float), s), "zero y1_ref");
        ck(cudaMemsetAsync(d_y2_ref, 0, (size_t) T * n_out2 * sizeof(float), s), "zero y2_ref");
        ck(cudaMemsetAsync(d_y1_f, 0, (size_t) T * n_out1 * sizeof(float), s), "zero y1_f");
        ck(cudaMemsetAsync(d_y2_f, 0, (size_t) T * n_out2 * sizeof(float), s), "zero y2_f");

        strata::kernels::native_mmvq(ggml_type, d_w1, d_xq, d_y1_ref, n_in, n_out1, T, s);
        strata::kernels::native_mmvq(ggml_type, d_w2, d_xq, d_y2_ref, n_in, n_out2, T, s);
        const bool ok = strata::kernels::native_mmvq_pair2(ggml_type, d_w1, d_w2, d_xq, d_y1_f, d_y2_f,
                                                           n_in, n_out1, n_out2, T, s);
        if (!ok) {
            std::fprintf(stderr, "FAIL pair2 %s T=%d returned false\n", name, T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "sync pair2");

        std::vector<float> hy1_r((size_t) T * n_out1), hy1_f((size_t) T * n_out1);
        std::vector<float> hy2_r((size_t) T * n_out2), hy2_f((size_t) T * n_out2);
        ck(cudaMemcpy(hy1_r.data(), d_y1_ref, hy1_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y1_r");
        ck(cudaMemcpy(hy1_f.data(), d_y1_f, hy1_f.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y1_f");
        ck(cudaMemcpy(hy2_r.data(), d_y2_ref, hy2_r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y2_r");
        ck(cudaMemcpy(hy2_f.data(), d_y2_f, hy2_f.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y2_f");

        if (std::memcmp(hy1_r.data(), hy1_f.data(), hy1_r.size() * sizeof(float)) != 0 ||
            std::memcmp(hy2_r.data(), hy2_f.data(), hy2_r.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL pair2 %s T=%d BITWISE MISMATCH\n", name, T);
            std::exit(1);
        }
    }
    std::printf("[PASS] native_mmvq_pair2 %s (%dx%d + %dx%d) BITWISE EXACT across %zu T values\n",
                name, n_in, n_out1, n_in, n_out2, ts.size());

    cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_y1_ref); cudaFree(d_y2_ref); cudaFree(d_y1_f); cudaFree(d_y2_f);
}

void test_vhead(int ggml_type, const char* name, int n_in, int n_out, cudaStream_t s) {
    if (!strata::kernels::vhead_bitplane_supported()) {
        std::fprintf(stderr, "FAIL vhead_bitplane_supported() returned false on HIP Wave32!\n");
        std::exit(1);
    }
    auto h_w = make_weights(ggml_type, n_in, n_out, 5005u + (uint32_t) ggml_type);
    std::mt19937 rng(6006u + (uint32_t) ggml_type);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) 16 * n_in);
    for (float& v : h_x) v = nd(rng);

    // Plant realistic softmax peaks on 12/16 tokens and leave 4/16 unplanted (noise floor)
    for (int t = 0; t < 16; ++t) {
        if (t % 4 == 3) continue;
        const int target = (t * 313 + 17) % n_out;
        if (ggml_type == 8) {
            const int nb = n_in / 32;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = h_w.data() + ((size_t) target * nb + b) * 34u;
                const uint16_t db = f32_to_f16_bits(0.02f);
                blk[0] = (uint8_t) (db & 0xffu);
                blk[1] = (uint8_t) (db >> 8);
                for (int j = 0; j < 32; ++j) {
                    const float xv = h_x[(size_t) t * n_in + b * 32 + j];
                    blk[2 + j] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lrintf(xv * 40.0f)));
                }
            }
        } else {
            const int nsb = n_in / 256;
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = h_w.data() + ((size_t) target * nsb + sb) * 210u;
                std::memset(blk, 0, 192);
                for (int sc = 0; sc < 16; ++sc) blk[192 + sc] = (uint8_t) (int8_t) 16;
                const uint16_t db = f32_to_f16_bits(0.01f);
                blk[208] = (uint8_t) (db & 0xffu);
                blk[209] = (uint8_t) (db >> 8);
                for (int n = 0; n < 2; ++n) {
                    for (int l = 0; l < 32; ++l) {
                        for (int qid = 0; qid < 4; ++qid) {
                            const int elem = sb * 256 + n * 128 + qid * 32 + l;
                            const float xv = h_x[(size_t) t * n_in + elem];
                            const int q = std::max(0, std::min(63, 32 + (int) std::lrintf(xv * 10.0f)));
                            uint8_t& ql_b = blk[64 * n + ((qid & 1) ? 32 : 0) + l];
                            if (qid < 2) ql_b |= (uint8_t) (q & 0xF);
                            else ql_b |= (uint8_t) ((q & 0xF) << 4);
                            blk[128 + 32 * n + l] |= (uint8_t) (((q >> 4) & 3) << (2 * qid));
                        }
                    }
                }
            }
        }
    }

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_logits = nullptr;
    int32_t* d_out = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "malloc w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, 16u * strata::kernels::native_q8_1_bytes(n_in, 1)), "malloc xq");
    ck(cudaMalloc(&d_logits, (size_t) 16 * n_out * sizeof(float)), "malloc logits");
    ck(cudaMalloc(&d_out, 16 * sizeof(int32_t)), "malloc out");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    auto* bh = strata::kernels::vhead_bitplane_create(ggml_type, d_w, n_in, n_out);
    if (!bh) {
        std::fprintf(stderr, "FAIL vhead_bitplane_create %s returned nullptr\n", name);
        std::exit(1);
    }

    for (int T : {1, 4, 8, 16}) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            strata::kernels::native_quantize_q8_1(
                d_x + (size_t) t0 * n_in,
                reinterpret_cast<uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                n_in, nt, s);
        }
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int nt = std::min(4, T - t0);
            strata::kernels::native_mmvq(
                ggml_type, d_w,
                reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                d_logits + (size_t) t0 * n_out, n_in, n_out, nt, s);
        }
        const bool ok = strata::kernels::vhead_bitplane_argmax(bh, d_xq, T, d_out, s);
        if (!ok) {
            std::fprintf(stderr, "FAIL vhead_bitplane_argmax %s T=%d returned false\n", name, T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "sync vhead");

        std::vector<float> h_logits((size_t) T * n_out);
        std::vector<int32_t> h_out((size_t) T);
        ck(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H logits");
        ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H out");

        for (int t = 0; t < T; ++t) {
            const float* row = h_logits.data() + (size_t) t * n_out;
            int best_r = 0;
            float best_v = row[0];
            for (int r = 1; r < n_out; ++r) {
                if (row[r] > best_v) { best_v = row[r]; best_r = r; }
            }
            if (h_out[t] != best_r) {
                std::fprintf(stderr, "FAIL vhead %s T=%d tok=%d got=%d (%.6f) expected=%d (%.6f)\n",
                             name, T, t, h_out[t], row[h_out[t]], best_r, best_v);
                std::exit(1);
            }
        }
    }
    std::printf("[PASS] vhead_bitplane_argmax %s (%dx%d, %.2f MiB) 100%% EXACT across T={1,4,8,16}\n",
                name, n_in, n_out, (double) strata::kernels::vhead_bitplane_bytes(bh) / 1048576.0);

    strata::kernels::vhead_bitplane_destroy(bh);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_logits); cudaFree(d_out);
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    test_pair2(14, "Q6_K", 2048, 8192, 4096, {1, 2, 4, 8, 12}, s);
    test_pair2(8, "Q8_0", 2048, 1024, 512, {2, 4, 8}, s);
    test_vhead(14, "Q6_K", 2048, 4096, s);
    test_vhead(8, "Q8_0", 2048, 4096, s);
    ck(cudaStreamDestroy(s), "destroy");
    std::printf("ALL ITER 7 STANDALONE HIP PARITY TESTS PASSED!\n");
    return 0;
}
