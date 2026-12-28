// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    float max_l = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
    const float inv_t = 1.0f / sp.temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over the 262k vocab
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    std::vector<std::pair<float, int>> cands;
    cands.reserve(4096);
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
    }
    if (cands.empty()) { set_greedy(); return; }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { keep = i + 1; break; }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_logits(i) returns the target model's
// logits (V floats) for the position that follows drafts[0..i), for i = 0..drafts.size(), or nullptr on failure.
// Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every draft
// was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        const float* lg = target_logits((int)i);
        if (!lg) return -1;
        nc_sampling_dist(lg, V, sp, d);
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    const float* lg = target_logits((int)drafts.size());
    if (!lg) return -1;
    nc_sampling_dist(lg, V, sp, d);
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

// One speculative-sampling decision for a stochastic draft drawn from a sparse draft distribution `q`
// over `n_cand` candidate IDs `cand[0..n_cand)` with probabilities `q_probs[0..n_cand)` (summing to 1).
// Accepts `draft` with probability min(1, p(draft) / q(draft)), and on rejection samples from
// normalize(max(0, p - q)). Returns the emitted token and sets `accepted`.
inline int nc_spec_accept_or_resample_q(const NcSamplingDist& d, int draft,
                                        const int32_t* cand, const float* q_probs, int n_cand,
                                        std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    const double inv_total = (d.total > 0.0) ? (1.0 / d.total) : 0.0;
    double p_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { p_draft = d.w[i] * inv_total; break; }
    }
    double q_draft = 0.0;
    for (int c = 0; c < n_cand; ++c) {
        if (cand[c] == draft && q_probs[c] > 0.0f) q_draft += (double)q_probs[c];
    }
    if (p_draft > 0.0) {
        const double alpha = (q_draft > 0.0) ? std::min(1.0, p_draft / q_draft) : 1.0;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (u(rng) < alpha) { accepted = true; return draft; }
    }

    // Residual distribution: normalize(max(0, p(x) - q(x))) over support of p (d.ids).
    std::vector<double> rem(d.ids.size(), 0.0);
    double rem_sum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        const int id = d.ids[i];
        double qx = 0.0;
        for (int c = 0; c < n_cand; ++c) {
            if (cand[c] == id && q_probs[c] > 0.0f) qx += (double)q_probs[c];
        }
        const double diff = d.w[i] * inv_total - qx;
        if (diff > 0.0) {
            rem[i] = diff;
            rem_sum += diff;
        }
    }
    if (!(rem_sum > 0.0)) return nc_sample_dist(d, rng);
    std::uniform_real_distribution<double> dist(0.0, rem_sum);
    const double r = dist(rng);
    double acc = 0.0;
    int last = d.ids.back();
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (rem[i] <= 0.0) continue;
        acc += rem[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a DFlash2 proposal (n_slots drafted tokens with per-slot sparse distributions q over n_cand
// candidates) via exact lossless speculative sampling against target_logits(i).
template <class TargetLogitsFn>
inline int nc_spec_verify_dflash2(const int32_t* draft_tokens, const int32_t* cand, const float* q_probs,
                                  int n_slots, int n_cand, int V, const NcSamplingParams& sp,
                                  TargetLogitsFn&& target_logits, std::mt19937_64& rng,
                                  std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (int e = 0; e < n_slots; ++e) {
        const float* lg = target_logits(e);
        if (!lg) return -1;
        nc_sampling_dist(lg, V, sp, d);
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample_q(
            d, (int)draft_tokens[e],
            cand + (size_t)e * (size_t)n_cand,
            q_probs + (size_t)e * (size_t)n_cand,
            n_cand, rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    const float* lg = target_logits(n_slots);
    if (!lg) return -1;
    nc_sampling_dist(lg, V, sp, d);
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

}  // namespace strata::nemochonk
