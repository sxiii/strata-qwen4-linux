// Standalone <50 ms HIP parity test for Iter 11a Track 2 kernels:
// 1. native_h11p_kernel<T_Q4_K> down projection (STRATA_PF_FUSED=1 STRATA_PF_F16=2 STRATA_PF_H11P_Q4KD=1)
// 2. rdna_q80_wmma_mmvq deterministic split_k across T=9..16 (STRATA_RDNA_Q80_WMMA=1 STRATA_RDNA_Q6K=1)

#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// Minimal IEEE-754 half <-> float conversion (host oracle)
uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_sym(uint32_t& s, float amp) {
    return ((float)(lcg(s) & 0xffffu) / 32768.0f - 1.0f) * amp;
}

// GGML Q4_K block (144 bytes per 256 elements):
// uint16 d, uint16 dmin, uint8 scales[12], uint8 qs[128]
constexpr int kQ4KBlockBytes = 144;
constexpr int kQ4KBlockElems = 256;

void get_q4k_scale_min(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void fill_random_q4k_block(uint8_t* blk, uint32_t& rng, float scale_amp) {
    uint16_t d = f32_to_f16(scale_amp * (0.25f + 0.75f * (float)(lcg(rng) & 0xffu) / 255.0f));
    uint16_t dmin = f32_to_f16(scale_amp * (0.10f + 0.40f * (float)(lcg(rng) & 0xffu) / 255.0f));
    std::memcpy(blk + 0, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    for (int i = 0; i < 12; ++i) blk[4 + i] = (uint8_t)(lcg(rng) & 0x3fu);
    for (int i = 0; i < 128; ++i) blk[16 + i] = (uint8_t)(lcg(rng) & 0xffu);
}

void dequant_q4k_row(const uint8_t* row, int cols, std::vector<double>& out) {
    out.resize((size_t)cols);
    const int nb = cols / kQ4KBlockElems;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + b * kQ4KBlockBytes;
        uint16_t dh, dmh;
        std::memcpy(&dh, p + 0, 2);
        std::memcpy(&dmh, p + 2, 2);
        const double d = (double)f16_to_f32(dh);
        const double dmin = (double)f16_to_f32(dmh);
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            get_q4k_scale_min(is + 0, sc, s1, m1);
            get_q4k_scale_min(is + 1, sc, s2, m2);
            const double d1 = d * s1, mn1 = dmin * m1;
            const double d2 = d * s2, mn2 = dmin * m2;
            for (int l = 0; l < 32; ++l) {
                out[b * 256 + j + l] = d1 * (qs[l] & 0xF) - mn1;
                out[b * 256 + j + 32 + l] = d2 * (qs[l] >> 4) - mn2;
            }
            qs += 32;
            is += 2;
        }
    }
}

// GGML Q8_0 block (34 bytes per 32 elements): uint16 d, int8 qs[32]
constexpr int kQ80BlockBytes = 34;

void fill_random_q80_matrix(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t& rng) {
    const int nb = n_in / 32;
    buf.resize((size_t)n_out * (size_t)nb * kQ80BlockBytes);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + ((size_t)r * nb + b) * kQ80BlockBytes;
            uint16_t d = f32_to_f16(0.005f + 0.015f * (float)(lcg(rng) & 0xffu) / 255.0f);
            std::memcpy(p, &d, 2);
            int8_t* qs = reinterpret_cast<int8_t*>(p + 2);
            for (int i = 0; i < 32; ++i) {
                int v = (int)(lcg(rng) % 255u) - 127;
                qs[i] = (int8_t)v;
            }
        }
    }
}

void ref_q80_matvec(const uint8_t* w, const float* x, int n_in, int n_out, int ncols, std::vector<double>& y) {
    const int nb = n_in / 32;
    y.assign((size_t)ncols * (size_t)n_out, 0.0);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x + (size_t)c * n_in;
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* p = w + ((size_t)r * nb + b) * kQ80BlockBytes;
                uint16_t dh;
                std::memcpy(&dh, p, 2);
                const double d = (double)f16_to_f32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
                double dot = 0.0;
                for (int i = 0; i < 32; ++i) dot += (double)qs[i] * (double)xc[b * 32 + i];
                acc += d * dot;
            }
            y[(size_t)c * n_out + r] = acc;
        }
    }
}

struct Metrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 0.0;
    double kl = 0.0;
};

Metrics compare_vectors(const float* got, const double* ref, size_t n) {
    Metrics m;
    double diff2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    double max_r = -1e30, max_g = -1e30;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)got[i], r = ref[i];
        double d = std::fabs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        diff2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
        if (r > max_r) max_r = r;
        if (g > max_g) max_g = g;
    }
    m.rel_l2 = std::sqrt(diff2) / (std::sqrt(ref2) + 1e-12);
    m.cosine = dot / (std::sqrt(ref2 * got2) + 1e-12);
    double sr = 0.0, sg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sr += std::exp(ref[i] - max_r);
        sg += std::exp((double)got[i] - max_g);
    }
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double pr = std::exp(ref[i] - max_r) / sr;
        double pg = std::exp((double)got[i] - max_g) / sg;
        if (pr > 1e-15 && pg > 1e-15) kl += pr * std::log(pr / pg);
    }
    m.kl = kl;
    return m;
}

bool test_h11p_q4kd() {
    using namespace strata::prefill::fused;
    constexpr int T_Q4_K = 12;
    const int n_embd = kMoeEmbd;
    const int n_ff = kMoeFF;
    std::printf("[TEST 1] native_h11p_kernel<T_Q4_K> (n_embd=%d, n_ff=%d)\n", n_embd, n_ff);
    if (!native_supported(T_Q4_K, T_Q4_K) || !h11p_takes_pair(T_Q4_K, T_Q4_K)) {
        std::fprintf(stderr, "FAIL: native_supported(12,12)=%d h11p_takes_pair(12,12)=%d (set STRATA_PF_FUSED=1 STRATA_PF_F16=2 STRATA_PF_H11P_Q4KD=1)\n",
                     (int)native_supported(T_Q4_K, T_Q4_K), (int)h11p_takes_pair(T_Q4_K, T_Q4_K));
        return false;
    }

    constexpr int n_tokens = 16;
    constexpr int k_top = 2;
    constexpr int n_expert = 4;
    const int64_t n_rows = (int64_t)n_tokens * k_top;

    const size_t gu_row = (size_t)(n_embd / kQ4KBlockElems) * kQ4KBlockBytes;
    const size_t d_row = (size_t)(n_ff / kQ4KBlockElems) * kQ4KBlockBytes;
    const size_t gate_bytes = (size_t)n_ff * gu_row;
    const size_t up_bytes = (size_t)n_ff * gu_row;
    const size_t down_bytes = (size_t)n_embd * d_row;
    const size_t blob_bytes = gate_bytes + up_bytes + down_bytes;

    uint32_t rng = 0x11a01234u;
    std::vector<std::vector<uint8_t>> h_blobs(n_expert, std::vector<uint8_t>(blob_bytes));
    for (int e = 0; e < n_expert; ++e) {
        for (int r = 0; r < n_ff; ++r) {
            for (int b = 0; b < n_embd / 256; ++b) {
                fill_random_q4k_block(h_blobs[e].data() + r * gu_row + b * kQ4KBlockBytes, rng, 0.008f);
                fill_random_q4k_block(h_blobs[e].data() + gate_bytes + r * gu_row + b * kQ4KBlockBytes, rng, 0.008f);
            }
        }
        for (int r = 0; r < n_embd; ++r) {
            for (int b = 0; b < n_ff / 256; ++b) {
                fill_random_q4k_block(h_blobs[e].data() + gate_bytes + up_bytes + r * d_row + b * kQ4KBlockBytes, rng, 0.012f);
            }
        }
    }

    std::vector<float> h_x((size_t)n_tokens * n_embd);
    std::vector<uint16_t> h_x16((size_t)n_tokens * n_embd);
    for (size_t i = 0; i < h_x.size(); ++i) {
        float v = rand_sym(rng, 0.35f);
        h_x16[i] = f32_to_f16(v);
        h_x[i] = f16_to_f32(h_x16[i]);
    }
    std::vector<int32_t> h_ids(n_rows);
    for (int t = 0; t < n_tokens; ++t) {
        h_ids[t * k_top + 0] = (t % n_expert);
        h_ids[t * k_top + 1] = ((t + 1) % n_expert);
    }

    // Upload to GPU
    uint8_t* d_blobs[n_expert] = {};
    for (int e = 0; e < n_expert; ++e) {
        cudaMalloc(&d_blobs[e], blob_bytes);
        cudaMemcpy(d_blobs[e], h_blobs[e].data(), blob_bytes, cudaMemcpyHostToDevice);
    }
    uint16_t* d_x16 = nullptr;
    int32_t *d_ids = nullptr, *d_slot = nullptr, *d_src = nullptr;
    void *d_scratch = nullptr, *d_ha = nullptr;
    float* d_dm = nullptr;
    const size_t h_bytes = (size_t)n_rows * n_ff * 2;
    cudaMalloc(&d_x16, h_x16.size() * 2);
    cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_ids, n_rows * 4);
    cudaMemcpy(d_ids, h_ids.data(), n_rows * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_slot, n_rows * 4);
    cudaMalloc(&d_src, n_rows * 4);
    cudaMalloc(&d_scratch, group_bytes(n_rows, n_expert));
    cudaMalloc(&d_ha, std::max(h_bytes, act_bytes(n_rows, n_ff)));
    cudaMalloc(&d_dm, (size_t)n_rows * n_embd * sizeof(float));
    cudaMemset(d_dm, 0, (size_t)n_rows * n_embd * sizeof(float));

    group(d_ids, n_rows, k_top, n_expert, d_scratch, d_slot, d_src, nullptr);
    Batch batch{};
    batch.e0 = 0;
    batch.e1 = n_expert;
    for (int e = 0; e < n_expert; ++e) batch.blob[e] = d_blobs[e];
    NativeGeom geom{};
    geom.gu_type = T_Q4_K;
    geom.d_type = T_Q4_K;
    geom.gu_row = gu_row;
    geom.d_row = d_row;
    geom.up_off = gate_bytes;
    geom.down_off = gate_bytes + up_bytes;

    want_dm_f16(false);
    p1a_input(d_x16, h_bytes);
    experts_native(batch, geom, n_expert, n_rows, d_scratch, nullptr, d_src, d_ha, d_dm, nullptr);
    p1a_input(nullptr, 0);
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "FAIL: experts_native sync error: %s\n", cudaGetErrorString(ce));
        return false;
    }

    std::vector<int32_t> h_slot(n_rows), h_src(n_rows);
    std::vector<float> h_dm((size_t)n_rows * n_embd);
    cudaMemcpy(h_slot.data(), d_slot, n_rows * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_src.data(), d_src, n_rows * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Build CPU FP64 oracle for every routed row
    std::vector<double> ref_dm((size_t)n_rows * n_embd, 0.0);
    std::vector<double> w_row;
    std::vector<double> gate_v(n_ff), up_v(n_ff), act_h(n_ff);
    for (int64_t pair = 0; pair < n_rows; ++pair) {
        const int e = h_ids[pair];
        const int tok = (int)(pair / k_top);
        const int row_idx = h_slot[pair];
        const float* x = h_x.data() + (size_t)tok * n_embd;
        for (int f = 0; f < n_ff; ++f) {
            dequant_q4k_row(h_blobs[e].data() + f * gu_row, n_embd, w_row);
            double gsum = 0.0;
            for (int k = 0; k < n_embd; ++k) gsum += w_row[k] * (double)x[k];
            dequant_q4k_row(h_blobs[e].data() + gate_bytes + f * gu_row, n_embd, w_row);
            double usum = 0.0;
            for (int k = 0; k < n_embd; ++k) usum += w_row[k] * (double)x[k];
            double silu = gsum / (1.0 + std::exp(-gsum));
            // Match h11p's FP16 intermediate H storage
            act_h[f] = (double)f16_to_f32(f32_to_f16((float)(silu * usum)));
        }
        for (int o = 0; o < n_embd; ++o) {
            dequant_q4k_row(h_blobs[e].data() + gate_bytes + up_bytes + o * d_row, n_ff, w_row);
            double dsum = 0.0;
            for (int f = 0; f < n_ff; ++f) dsum += w_row[f] * act_h[f];
            ref_dm[(size_t)row_idx * n_embd + o] = dsum;
        }
    }

    Metrics m = compare_vectors(h_dm.data(), ref_dm.data(), h_dm.size());
    std::printf("  native_h11p_kernel<T_Q4_K> vs FP64 oracle: max_abs=%.6f rel_l2=%.6f cos=%.7f KL=%.3e\n",
                m.max_abs, m.rel_l2, m.cosine, m.kl);

    for (int e = 0; e < n_expert; ++e) cudaFree(d_blobs[e]);
    cudaFree(d_x16); cudaFree(d_ids); cudaFree(d_slot); cudaFree(d_src);
    cudaFree(d_scratch); cudaFree(d_ha); cudaFree(d_dm);

    const bool ok = (m.rel_l2 < 1e-2 && m.cosine > 0.9999 && m.kl < 1e-3);
    std::printf("  RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_rdna_q80_wmma() {
    using namespace strata::kernels;
    std::printf("[TEST 2] rdna_q80_wmma_mmvq T=9..16 accuracy + cross-ncols determinism\n");
    rdna_q80_wmma_init();

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    const int shapes[2][2] = {{2048, 2048}, {2048, 4096}};
    const int test_ncols[] = {9, 10, 12, 16};
    uint32_t rng = 0x11a05678u;
    bool all_ok = true;

    for (int s = 0; s < 2; ++s) {
        const int n_in = shapes[s][0], n_out = shapes[s][1];
        std::vector<uint8_t> h_w;
        fill_random_q80_matrix(h_w, n_in, n_out, rng);
        std::vector<float> h_x((size_t)16 * n_in);
        for (float& v : h_x) v = rand_sym(rng, 0.5f);

        std::vector<double> ref_y;
        ref_q80_matvec(h_w.data(), h_x.data(), n_in, n_out, 16, ref_y);

        void *d_w = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMalloc(&d_xq, native_q8_1_bytes(n_in, 16));
        cudaMalloc(&d_y, (size_t)16 * n_out * sizeof(float));

        std::vector<float> y_t9;
        for (int nc : test_ncols) {
            cudaMemset(d_y, 0, (size_t)16 * n_out * sizeof(float));
            native_quantize_q8_1(d_x, d_xq, n_in, nc, st);
            native_q8_0_mmvq(d_w, d_xq, d_y, n_in, n_out, nc, st);
            cudaError_t ce = cudaStreamSynchronize(st);
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "FAIL: sync err at shape %dx%d nc=%d: %s\n", n_in, n_out, nc, cudaGetErrorString(ce));
                return false;
            }
            std::vector<float> got((size_t)nc * n_out);
            cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

            Metrics m = compare_vectors(got.data(), ref_y.data(), got.size());
            size_t bit_diffs = 0;
            if (nc == 9) {
                y_t9 = got;
            } else {
                for (size_t i = 0; i < y_t9.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &y_t9[i], 4);
                    std::memcpy(&b, &got[i], 4);
                    if (a != b) ++bit_diffs;
                }
            }
            std::printf("  shape=%dx%d T=%2d: max_abs=%.6f rel_l2=%.6f cos=%.7f bit_diff_vs_T9=%zu\n",
                        n_in, n_out, nc, m.max_abs, m.rel_l2, m.cosine, bit_diffs);
            if (m.rel_l2 >= 2e-2 || m.cosine <= 0.9998 || bit_diffs != 0) all_ok = false;
        }
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y);
    }
    cudaStreamDestroy(st);
    std::printf("  RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::fprintf(stderr, "No HIP device found\n");
        return 1;
    }
    bool ok1 = test_h11p_q4kd();
    bool ok2 = test_rdna_q80_wmma();
    std::printf("OVERALL: %s\n", (ok1 && ok2) ? "ALL PASS" : "FAILED");
    return (ok1 && ok2) ? 0 : 1;
}
