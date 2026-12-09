// Copyright (c) 2023-2026 The ggml authors
// Copyright (c) 2026 llamAmpere & Strata Iter4 contributors
// Ported from llamAmpere (https://github.com/JakeATX/llamAmpere, v0.8.1, commit 56cec26e):
//   common/speculative-copy-json.h & common/speculative-lookconf.h
// SPDX-License-Identifier: MIT
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// include/strata/spec/json_copy_drafter.hpp - Token-ID JSON-escape-aware copy drafter,
// adaptive lookup confidence depth controller (LookConf), and defer_mtp runtime toggles.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::spec {

inline bool json_copy_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_JSON_COPY");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool lookconf_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_LOOKCONF");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

inline bool defer_mtp_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DEFER_MTP");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline int defer_mtp_min_k() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DEFER_MTP_MIN_K");
        const int x = e ? std::atoi(e) : 4;
        return std::max(2, std::min(x, 15));
    }();
    return v;
}

inline bool copy_resume_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_COPY_RESUME");
        return v != nullptr && v[0] != '0';
    }();
    return on;
}

// Qwen4 (n_vocab == 248320) strictly disjoint 1-to-1 (raw_tid <-> json_escaped_tid) token pairs
// extracted directly from Qwen4 vocab.json (40 disjoint pairs) + multi-token newline expansion (271 '\n\n' -> [1639, 1639]).
struct JsonEscapePair {
    int32_t raw_id;
    int32_t esc_id;
};

inline constexpr JsonEscapePair kQwen4JsonEscapePairs[] = {
    {1, 2037},      // '"' -> '\"'
    {59, 3312},     // '\' -> '\\'
    {197, 4795},    // '\t' -> '\t'
    {198, 1639},    // '\n' -> '\n'
    {328, 7018},    // ' "' -> ' \"'
    {420, 3934},    // '="' -> '=\"'
    {437, 34821},   // '("' -> '(\"'
    {487, 15738},   // '",' -> '\",'
    {731, 11075},   // '">' -> '\">'
    {763, 11356},   // '":' -> '\":'
    {871, 60592},   // '")' -> '\")'
    {1088, 24193},  // ' \' -> ' \\'
    {1149, 83866},  // '."' -> '.\"'
    {1288, 50562},  // ',"' -> ',\"'
    {1293, 72547},  // '"]' -> '\"]'
    {1933, 39159},  // '"></' -> '\"></'
    {2129, 33193},  // '","' -> '\",\"'
    {2879, 72481},  // ':"' -> ':\"'
    {2988, 33533},  // '"><' -> '\"><'
    {3147, 22754},  // '":"' -> '\":\"'
    {4498, 65624},  // '="#' -> '=\"#'
    {4586, 91285},  // '\/' -> '\\/'
    {4754, 62070},  // '{"' -> '{\"'
    {5031, 27168},  // " '\\" -> " '\\\\"
    {5036, 63277},  // ' "$' -> ' \"$ '
    {5730, 94800},  // '="/' -> '=\"/'
    {5775, 31261},  // ' "%' -> ' \"%'
    {6905, 81924},  // ' \'"' -> ' \'\"'
    {6964, 23072},  // ':\' -> ':\\'
    {9571, 45304},  // '}"' -> '}\"'
    {10702, 52278}, // "('\\" -> "('\\\\"
    {10713, 82585}, // '}\\' -> '}\\\\'
    {11997, 89955}, // ';">' -> ';\">'
    {13470, 75123}, // ' "{' -> ' \"{'
    {17424, 83920}, // ']\\' -> ']\\\\'
    {18261, 64889}, // '\.' -> '\\.'
    {19612, 54228}, // '="$' -> '=\"$'
    {21624, 89533}, // '":{"' -> '\":{\"'
    {34053, 72980}, // '="%' -> '=\"%'
    {56392, 89897}, // " '\\'" -> " '\\\\'"
};
inline constexpr int32_t kQwen4RawDoubleNl = 271;   // '\n\n' -> [1639, 1639]
inline constexpr int32_t kQwen4EscNl = 1639;        // '\n'
inline constexpr int32_t kQwen4RawNl = 198;         // '\n'

class JsonCopyDrafter {
public:
    static constexpr int WAYS = 4;

    explicit JsonCopyDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 135168,
                             int64_t vocab_size = 248320)
        : min_match_(std::max(3, min_match)),
          max_match_(std::max(min_match, max_match)),
          active_(vocab_size == 248320) {
        size_t cap = 1;
        while (cap < capacity_tokens * 2) cap <<= 1;
        table_.assign(cap, Slot{});
        mask_ = cap - 1;
        norm_hist_.reserve(capacity_tokens);
        raw_hist_.reserve(capacity_tokens);
    }

    void reset() {
        norm_hist_.clear();
        raw_hist_.clear();
        std::fill(table_.begin(), table_.end(), Slot{});
        last_match_ = 0;
        last_end_ = 0;
        gen_start_ = 0;
        esc_seen_recent_ = 0;
    }

    void mark_prompt_end() {
        gen_start_ = raw_hist_.size();
        esc_seen_recent_ = 0;
    }

    void append(const int32_t* tokens, size_t n) {
        if (!active_) return;
        for (size_t i = 0; i < n; ++i) {
            const int32_t raw = tokens[i];
            const int32_t norm = esc_to_raw(raw);
            if (raw_hist_.size() >= gen_start_) {
                if (raw != norm) {
                    esc_seen_recent_ = 64;
                } else if (raw == 1 || raw == 487 || raw == 1293 || raw == 9571) {
                    // Unescaped closing quote ('"', '",', '"]', '}"'): exited JSON string value.
                    esc_seen_recent_ = 0;
                } else if (esc_seen_recent_ > 0) {
                    --esc_seen_recent_;
                }
            }
            // Expand '\n\n' (271) in normalized stream into two '\n' (198, 198) so multi-line JSON '\n\n' matches!
            if (raw == kQwen4RawDoubleNl) {
                push_one(kQwen4RawNl, kQwen4RawNl);
                push_one(kQwen4RawNl, kQwen4RawNl);
            } else {
                push_one(raw, norm);
            }
        }
    }

    void append(int32_t token) { append(&token, 1); }

    bool active_esc_string() const { return active_ && esc_seen_recent_ > 0; }

    // True when we are likely inside a JSON document where escapes (\n, \", \\, \t) may occur.
    bool in_json_escape_context() const {
        if (!active_ || raw_hist_.size() <= gen_start_) return false;
        if (esc_seen_recent_ > 0) return true;
        // Scan last 96 generated tokens for JSON key-value delimiters (`":` 763, `{"` 4754, `:"` 2879, `":"` 3147)
        const size_t lo = raw_hist_.size() > gen_start_ + 96 ? raw_hist_.size() - 96 : gen_start_;
        for (size_t i = raw_hist_.size(); i > lo; --i) {
            const int32_t t = raw_hist_[i - 1];
            if (t == 763 || t == 4754 || t == 2879 || t == 3147 || t == 1639 || t == 2037) return true;
        }
        return false;
    }

    // Propose up to `max_k` JSON-escaped continuation tokens from the normalized-history trigram index.
    // Copies `raw_hist_[q]` verbatim for `q >= gen_start_` (earlier generated JSON is already properly escaped),
    // and applies `raw_to_esc()` only for `q < gen_start_` (prompt text) when inside an active escaped JSON string
    // or when `hint_draft0` is itself a JSON escape token.
    int propose(int max_k, int32_t* out, bool* translated_any = nullptr, int32_t hint_draft0 = -1) {
        last_match_ = 0;
        last_end_ = 0;
        if (translated_any) *translated_any = false;
        if (!active_ || !in_json_escape_context()) return 0;
        const size_t n = norm_hist_.size();
        if (n < 4 || max_k <= 0) return 0;
        const size_t cur = n - 1;
        const Slot* s = find_slot(key_at(cur), false);
        if (s == nullptr) return 0;
        size_t best_end = 0;
        int best_len = 0;
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && norm_hist_[p - len] == norm_hist_[cur - len]) ++len;
            if (len > best_len || (len == best_len && best_len > 0 && p < gen_start_ && best_end >= gen_start_)) {
                best_len = len;
                best_end = p;
            }
        }
        if (best_len < min_match_) return 0;
        last_match_ = best_len;
        last_end_ = best_end;
        const bool allow_prompt_esc = active_esc_string() ||
                                      (hint_draft0 >= 0 && esc_to_raw(hint_draft0) != hint_draft0);
        int k = 0;
        bool any_esc = false;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) {
            if (q >= gen_start_) {
                out[k++] = raw_hist_[q];
            } else {
                const int32_t nt = norm_hist_[q];
                const int32_t et = allow_prompt_esc ? raw_to_esc(nt) : raw_hist_[q];
                if (et != nt) any_esc = true;
                out[k++] = et;
            }
        }
        if (translated_any) *translated_any = any_esc;
        return k;
    }

    int last_match() const { return last_match_; }
    size_t last_match_end() const { return last_end_; }

    static int32_t esc_to_raw(int32_t tok) {
        for (const auto& p : kQwen4JsonEscapePairs) {
            if (p.esc_id == tok) return p.raw_id;
        }
        return tok;
    }

    static int32_t raw_to_esc(int32_t tok) {
        for (const auto& p : kQwen4JsonEscapePairs) {
            if (p.raw_id == tok) return p.esc_id;
        }
        return tok;
    }

private:
    struct Slot {
        uint64_t key = 0;
        uint32_t pos[WAYS] = {};
        uint8_t n = 0;
    };

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    uint64_t key_at(size_t end) const {
        const uint64_t a = (uint32_t) norm_hist_[end - 2];
        const uint64_t b = (uint32_t) norm_hist_[end - 1];
        const uint64_t c = (uint32_t) norm_hist_[end];
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }

    Slot* find_slot(uint64_t key, bool insert) {
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            Slot& s = table_[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                if (!insert) return nullptr;
                s.key = key;
                return &s;
            }
        }
        return nullptr;
    }

    void push_one(int32_t raw, int32_t norm) {
        raw_hist_.push_back(raw);
        norm_hist_.push_back(norm);
        const size_t end = norm_hist_.size() - 1;
        if (end < 2) return;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) return;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }

    int min_match_, max_match_;
    bool active_ = false;
    std::vector<int32_t> norm_hist_;
    std::vector<int32_t> raw_hist_;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    int last_match_ = 0;
    size_t last_end_ = 0;
    size_t gen_start_ = 0;
    int esc_seen_recent_ = 0;
};

// Adaptive lookup confidence depth controller (MIT port of llamAmpere common/speculative-lookconf.h):
// Widens lookup cap toward wide_cap (e.g. 12..16) ONLY on strong copy matches & high EWMA acceptance,
// clamping back to <= 8 on weak matches to avoid paying T=12..16 MoE fan-out / 2-slice HC penalty on misses.
class LookConf {
public:
    void reset() {
        ewma_accept_ = 0.72;
        streak_ = 0;
    }

    int max_drafts_for(int base_draft_cap, int wide_draft_cap, int match_len) const {
        if (!lookconf_enabled() || wide_draft_cap <= base_draft_cap) return wide_draft_cap;
        const int clamp_cap = std::min(base_draft_cap, 7);   // T <= 8 on weak matches
        if (match_len >= 6 && (ewma_accept_ >= 0.55 || streak_ >= 2)) return wide_draft_cap;
        if (match_len >= 4 && ewma_accept_ >= 0.68) return std::min(wide_draft_cap, clamp_cap + 2);
        return clamp_cap;
    }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        const double rate = (double) std::max(0, std::min(accepted, proposed)) / (double) proposed;
        ewma_accept_ = 0.75 * ewma_accept_ + 0.25 * rate;
        if (accepted >= proposed && proposed >= 4) ++streak_;
        else if (rate < 0.5) streak_ = 0;
    }

    double ewma() const { return ewma_accept_; }

private:
    double ewma_accept_ = 0.72;
    int streak_ = 0;
};

struct CopySpecStats {
    int64_t jcopy_windows = 0, jcopy_drafts = 0, jcopy_ok = 0;
    int64_t defer_mtp_rounds = 0, defer_mtp_used = 0;
    int64_t copy_resume_windows = 0, copy_resume_drafts = 0, copy_resume_ok = 0;
    void reset() {
        jcopy_windows = jcopy_drafts = jcopy_ok = 0;
        defer_mtp_rounds = defer_mtp_used = 0;
        copy_resume_windows = copy_resume_drafts = copy_resume_ok = 0;
    }
};

// Pure-policy 3/48 edit-break Copy-Resume cursor (Commit #6, STRATA_COPY_RESUME=0/1):
// Tracks the last confirmed copy source position and scans [broke-4 .. min(broke+48, dst_limit-1)]
// for a 3-token anchor match when a 1..48 token edit/rename/deletion/insertion breaks a copy streak
// and standard lookup-chain finds nothing. Zero GPU cost, zero extra VRAM, bounds-safe.
struct CopyCursor {
    bool valid = false;
    size_t src_pos = 0;
    size_t dst_pos = 0;
    static constexpr size_t kMaxGapTokens = 64;
    static constexpr size_t kScanWindow = 48;
    static constexpr int kAnchorLen = 3;

    void reset() { valid = false; src_pos = 0; dst_pos = 0; }

    void update(size_t src_end, size_t hist_len) {
        if (hist_len == 0 || src_end >= hist_len) { valid = false; return; }
        valid = true;
        src_pos = src_end;
        dst_pos = hist_len;
    }

    bool active(size_t cur_hist_len) const {
        return valid && cur_hist_len >= dst_pos && (cur_hist_len - dst_pos) <= kMaxGapTokens;
    }

    int resume(const std::vector<int32_t>& hist,
               const int32_t* tail, int nt,
               int max_k, int out_capacity,
               int32_t* out, int& out_match, size_t& out_match_end) const {
        out_match = 0;
        out_match_end = 0;
        const int cap = std::min(max_k, out_capacity);
        if (!valid || cap <= 0 || nt < kAnchorLen || hist.size() < 4) return 0;
        if (!active(hist.size())) return 0;
        const size_t broke = src_pos;
        const size_t dst_limit = std::min(dst_pos, hist.size() - 1);
        if (broke >= dst_limit) return 0;
        const size_t lo = std::max<size_t>((size_t) (kAnchorLen - 1), broke > 4 ? broke - 4 : (size_t) (kAnchorLen - 1));
        const size_t hi = std::min(dst_limit - 1, broke + kScanWindow);
        const int32_t a0 = tail[nt - 3];
        const int32_t a1 = tail[nt - 2];
        const int32_t a2 = tail[nt - 1];
        size_t best_q = 0;
        int best_m = 0;
        for (size_t q = lo; q <= hi; ++q) {
            if (hist[q] == a2 && hist[q - 1] == a1 && hist[q - 2] == a0) {
                int m = 3;
                while (m < 8 && m < nt && q >= (size_t) m && hist[q - (size_t) m] == tail[nt - 1 - m]) ++m;
                if (m > best_m) { best_m = m; best_q = q; }
            }
        }
        if (best_m < kAnchorLen) return 0;
        int k = 0;
        for (size_t r = best_q + 1; r < hist.size() && k < cap; ++r) {
            out[k++] = hist[r];
        }
        if (k > 0) {
            out_match = best_m;
            out_match_end = best_q;
        }
        return k;
    }

    // Main-lookup cursor resume: recovers WAYS=4 trigram evictions and 1..48-token edit breaks
    // right at [broke-4 .. broke+48]. When MTP `draft0 >= 0` is available, a 2-token history anchor
    // plus exact agreement `hist[q+1] == draft0` already forms a 3-token localized match.
    int resume_main(const std::vector<int32_t>& hist, int32_t draft0,
                    int max_k, int out_capacity,
                    int32_t* out, int& out_match, size_t& out_match_end) const {
        out_match = 0;
        out_match_end = 0;
        const int cap = std::min(max_k, out_capacity);
        const size_t n = hist.size();
        if (!valid || cap <= 0 || n < 4 || !active(n)) return 0;
        const size_t cur = n - 1;
        const size_t broke = src_pos;
        const size_t dst_limit = std::min(dst_pos, cur);
        if (broke >= dst_limit) return 0;
        const size_t min_q = (draft0 >= 0) ? 1u : 2u;
        const size_t lo = std::max<size_t>(min_q, broke > 4 ? broke - 4 : min_q);
        const size_t hi = std::min(dst_limit - 1, broke + kScanWindow);
        const int32_t t1 = hist[cur - 1];
        const int32_t t2 = hist[cur];
        size_t best_q = 0;
        int best_m = 0;
        for (size_t q = lo; q <= hi; ++q) {
            if (q + 1 >= cur) break;
            if (hist[q] != t2 || hist[q - 1] != t1) continue;
            if (draft0 >= 0) {
                if (hist[q + 1] != draft0) continue;
            } else {
                if (q < 2 || hist[q - 2] != hist[cur - 2]) continue;
            }
            int m = 2;
            while (m < 8 && (size_t) m <= q && (size_t) m <= cur && hist[q - (size_t) m] == hist[cur - (size_t) m]) ++m;
            if (draft0 >= 0 && m < 3) m = 3;   // 2 history tokens + confirmed draft0 == 3-token match
            if (m > best_m) { best_m = m; best_q = q; }
        }
        if (best_m < 3) return 0;
        int k = 0;
        for (size_t r = best_q + 1; r <= cur && k < cap; ++r) {
            out[k++] = hist[r];
        }
        if (k > 0) {
            out_match = best_m;
            out_match_end = best_q;
        }
        return k;
    }
};

// Arbitrate between raw SuffixDrafter proposal (rbuf, rk, rm) and JsonCopyDrafter proposal
// (jbuf, jk, jm, any_esc), then apply LookConf depth cap and explicit `out_capacity` memory bound.
// Writes winning tokens into `out` and returns winning draft count (0 if none).
inline int merge_copy_proposal(const int32_t* rbuf, int rk, int rm,
                               const int32_t* jbuf, int jk, int jm, bool any_esc,
                               bool active_esc_str,
                               bool check_draft0, int32_t draft0,
                               int base_draft_cap, int wide_draft_cap,
                               const LookConf& lookconf,
                               int out_capacity,
                               int32_t* out, int& out_match, bool& out_from_jcopy) {
    const bool r_ok = rk > 0 && (!check_draft0 || rbuf[0] == draft0);
    const bool j_ok = jk > 0 && (!check_draft0 || jbuf[0] == draft0);
    // Prefer JsonCopyDrafter ONLY when:
    //  (1) Raw suffix failed (missed or disagreed with draft0) while jcopy succeeded (covers post-escape & at-escape!), OR
    //  (2) jcopy achieved a strictly longer match across an earlier escape boundary, OR
    //  (3) jcopy translated an upcoming escape inside an actively escaped JSON string (not between JSON keys!).
    const bool use_jcopy = j_ok && (
        !r_ok ||
        jm > rm ||
        (any_esc && active_esc_str && jm >= rm)
    );
    const int32_t* src = use_jcopy ? jbuf : rbuf;
    int k = use_jcopy ? jk : rk;
    int m = use_jcopy ? jm : rm;
    out_from_jcopy = use_jcopy;
    out_match = m;
    if (k <= 0 || out_capacity <= 0) return 0;
    const int cap = lookconf.max_drafts_for(base_draft_cap, wide_draft_cap, m);
    k = std::min(k, std::min(cap, out_capacity));
    for (int i = 0; i < k; ++i) out[i] = src[i];
    return k;
}

}  // namespace strata::spec
