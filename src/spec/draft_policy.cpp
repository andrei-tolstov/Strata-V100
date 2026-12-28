// src/spec/draft_policy.cpp - see include/strata/spec/draft_policy.hpp.
#include "strata/spec/draft_policy.hpp"

#include <algorithm>

namespace strata::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only for sizes not measured yet (the
// measured round times replace it). Between the RTX 5070's measured curves: +10 ms per token with every missed expert
// on the CPU (bench/results/2026-09-27-spec/window-cost), flatter with the default CPU/DMA split.
constexpr double kShape[DraftPolicy::kMaxT + 1] = {
    0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
    3.95, 4.3, 4.65, 5.0, 5.35, 5.7, 6.05, 6.4
};
constexpr double kCostAlpha = 0.1;    // EMA weight of a new round time
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// A size not measured for this many rounds is tried again when a confident lookup could use it: its cost was set in
// one stretch (a prompt's cache refill, say) and, priced high, it would never be measured again (#1252)
constexpr double kStaleRounds = 300.0;
constexpr int kDrafterProbes = 4;           // each primary drafter is tried this often before arbitration decides
constexpr double kDrafterStaleRounds = 64.0; // re-probe the inactive primary drafter after this many rounds

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin) {}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

double DraftPolicy::scaled_cost(const std::array<double, kMaxT + 1>& c,
                                const std::array<double, kMaxT + 1>& n, int t) {
    t = std::clamp(t, 1, kMaxT);
    if (n[t] > 0) return c[t];
    // scale from the measured sizes, weighting each by how often it was seen
    double num = 0.0, den = 0.0;
    for (int u = 1; u <= kMaxT; ++u)
        if (n[u] > 0) {
            const double w = std::min(n[u], 20.0);
            num += w * c[u] * kShape[t] / kShape[u];
            den += w;
        }
    return den > 0 ? num / den : -1.0;
}

double DraftPolicy::cost_ms(int t) const {
    const double s = scaled_cost(cost_, cost_n_, t);
    return s > 0.0 ? s : kShape[std::clamp(t, 1, kMaxT)];
}

double DraftPolicy::cost_ms(Drafter src, int t) const {
    if (src == Drafter::DFlash2) {
        const double s = scaled_cost(d2_cost_, d2_cost_n_, t);
        if (s > 0.0) return s;
    } else if (src == Drafter::Mtp) {
        const double s = scaled_cost(mtp_cost_, mtp_cost_n_, t);
        if (s > 0.0) return s;
    }
    return cost_ms(t);
}

bool DraftPolicy::stale(int t) const { return cost_n_[t] > 0 && rounds_ - last_[t] > kStaleRounds; }

bool DraftPolicy::stale_for(Drafter src, int t) const {
    if (src == Drafter::DFlash2) return d2_cost_n_[t] > 0 && rounds_ - d2_last_[t] > kStaleRounds;
    if (src == Drafter::Mtp) return mtp_cost_n_[t] > 0 && rounds_ - mtp_last_[t] > kStaleRounds;
    return stale(t);
}

double DraftPolicy::cost_n_for(Drafter src, int t) const {
    if (src == Drafter::DFlash2) return d2_cost_n_[t];
    if (src == Drafter::Mtp) return mtp_cost_n_[t];
    return cost_n_[t];
}

double DraftPolicy::mtp_tokens(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

double DraftPolicy::dflash2_tokens(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (d2_n_[t] > 0) return d2_tok_[t];
    return 1.0 + 0.7 * (t - 1);
}

double DraftPolicy::primary_tokens(Drafter primary, int t) const {
    return primary == Drafter::DFlash2 ? dflash2_tokens(t) : mtp_tokens(t);
}

double DraftPolicy::primary_full_pass_rate(Drafter primary, int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (t <= 1) return 1.0;
    const auto& fp = (primary == Drafter::DFlash2) ? d2_full_ : mtp_full_;
    const auto& fn = (primary == Drafter::DFlash2) ? d2_full_n_ : mtp_full_n_;
    if (fn[t] > 0.0) return std::clamp(fp[t], 0.0, 1.0);
    return 0.5;
}

void DraftPolicy::update_leader_primary() {
    if (d2_rounds_ < kDrafterProbes || mtp_rounds_ < kDrafterProbes) return;
    if (d2_avg_ms_n_ <= 0.0 || d2_avg_ms_ <= 0.0 || mtp_avg_ms_n_ <= 0.0 || mtp_avg_ms_ <= 0.0) return;
    const double rate_d2 = d2_avg_tok_ / d2_avg_ms_;
    const double rate_mtp = mtp_avg_tok_ / mtp_avg_ms_;
    if (last_primary_ == Drafter::DFlash2) {
        if (rate_mtp > rate_d2 * (1.0 + margin_)) last_primary_ = Drafter::Mtp;
    } else {
        if (rate_d2 > rate_mtp * (1.0 + margin_)) last_primary_ = Drafter::DFlash2;
    }
}

Drafter DraftPolicy::choose_primary(int t_d2, int t_mtp, bool d2_avail, bool mtp_avail) const {
    if (d2_avail && !mtp_avail) return Drafter::DFlash2;
    if (!d2_avail && mtp_avail) return Drafter::Mtp;
    if (!d2_avail && !mtp_avail) return Drafter::Mtp;

    if (d2_rounds_ < kDrafterProbes) return Drafter::DFlash2;
    if (mtp_rounds_ < kDrafterProbes) return Drafter::Mtp;

    const bool d2_stale = (rounds_ - d2_last_used_) >= kDrafterStaleRounds;
    const bool mtp_stale = (rounds_ - mtp_last_used_) >= kDrafterStaleRounds;
    if (d2_stale && mtp_stale) return d2_last_used_ <= mtp_last_used_ ? Drafter::DFlash2 : Drafter::Mtp;
    if (d2_stale) return Drafter::DFlash2;
    if (mtp_stale) return Drafter::Mtp;

    t_d2 = std::clamp(t_d2, 1, max_t_);
    t_mtp = std::clamp(t_mtp, 1, max_t_);
    const double rate_d2 = (d2_avg_ms_n_ > 0 && d2_avg_ms_ > 0.0)
                               ? (d2_avg_tok_ / d2_avg_ms_)
                               : (dflash2_tokens(t_d2) / cost_ms(Drafter::DFlash2, t_d2));
    const double rate_mtp = (mtp_avg_ms_n_ > 0 && mtp_avg_ms_ > 0.0)
                                ? (mtp_avg_tok_ / mtp_avg_ms_)
                                : (mtp_tokens(t_mtp) / cost_ms(Drafter::Mtp, t_mtp));
    if (last_primary_ == Drafter::DFlash2)
        return rate_mtp > rate_d2 * (1.0 + margin_) ? Drafter::Mtp : Drafter::DFlash2;
    return rate_d2 > rate_mtp * (1.0 + margin_) ? Drafter::DFlash2 : Drafter::Mtp;
}

DraftPolicy::Pick DraftPolicy::choose_with(Drafter primary, int t_primary, int lookup_k, int match) const {
    Pick p;
    p.t = std::clamp(t_primary, 1, max_t_);
    if (lookup_k <= 0) return p;
    const double base = primary_tokens(primary, p.t) / cost_ms(primary, p.t);
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(Drafter::Lookup, k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    const bool need_probe = t_full > 1 && (cost_n_[t_full] < kProbes || stale(t_full));
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        // a wider size that is unmeasured or whose cost has gone stale is measured, so a guessed prior or one slow stretch cannot price it out for good
        if (best_t < t_full && q >= 0.85 && need_probe) p.t = t_full;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet, it is tried (verification keeps the output; only the one round's speed is at stake)
    if (t_full > p.t && need_probe && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    return choose_with(Drafter::Mtp, t_mtp, lookup_k, match);
}

void DraftPolicy::observe(Drafter src, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    if (round_ms > 0) {
        cost_[t] = cost_n_[t] > 0 ? (1.0 - kCostAlpha) * cost_[t] + kCostAlpha * round_ms : round_ms;
        cost_n_[t] += 1.0;
        last_[t] = rounds_;
        if (src == Drafter::DFlash2) {
            d2_cost_[t] = d2_cost_n_[t] > 0 ? (1.0 - kCostAlpha) * d2_cost_[t] + kCostAlpha * round_ms : round_ms;
            d2_cost_n_[t] += 1.0;
            d2_last_[t] = rounds_;
        } else if (src == Drafter::Mtp) {
            mtp_cost_[t] = mtp_cost_n_[t] > 0 ? (1.0 - kCostAlpha) * mtp_cost_[t] + kCostAlpha * round_ms : round_ms;
            mtp_cost_n_[t] += 1.0;
            mtp_last_[t] = rounds_;
        }
    }
    rounds_ += 1.0;
    if (src == Drafter::Lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else if (src == Drafter::DFlash2) {
        const double got = accepted + 1.0;
        const double at_t = std::max(kTokAlpha, 1.0 / (d2_n_[t] + 1.0));
        d2_tok_[t] = d2_n_[t] > 0 ? (1.0 - at_t) * d2_tok_[t] + at_t * got : got;
        d2_n_[t] += 1.0;
        if (t > 1) {
            const double fp = accepted >= t - 1 ? 1.0 : 0.0;
            const double af = std::max(kTokAlpha, 1.0 / (d2_full_n_[t] + 1.0));
            d2_full_[t] = d2_full_n_[t] > 0 ? (1.0 - af) * d2_full_[t] + af * fp : fp;
            d2_full_n_[t] += 1.0;
        }
        const double at = std::max(kTokAlpha, 1.0 / (d2_rounds_ + 1.0));
        d2_avg_tok_ = d2_rounds_ > 0 ? (1.0 - at) * d2_avg_tok_ + at * got : got;
        if (round_ms > 0) {
            const double am = std::max(kCostAlpha, 1.0 / (d2_avg_ms_n_ + 1.0));
            d2_avg_ms_ = d2_avg_ms_n_ > 0 ? (1.0 - am) * d2_avg_ms_ + am * round_ms : round_ms;
            d2_avg_ms_n_ += 1.0;
        }
        d2_rounds_ += 1.0;
        d2_last_used_ = rounds_;
        update_leader_primary();
    } else {
        const double got = accepted + 1.0;
        const double at_t = std::max(kTokAlpha, 1.0 / (mtp_n_[t] + 1.0));
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - at_t) * mtp_tok_[t] + at_t * got : got;
        mtp_n_[t] += 1.0;
        if (t > 1) {
            const double fp = accepted >= t - 1 ? 1.0 : 0.0;
            const double af = std::max(kTokAlpha, 1.0 / (mtp_full_n_[t] + 1.0));
            mtp_full_[t] = mtp_full_n_[t] > 0 ? (1.0 - af) * mtp_full_[t] + af * fp : fp;
            mtp_full_n_[t] += 1.0;
        }
        const double at = std::max(kTokAlpha, 1.0 / (mtp_rounds_ + 1.0));
        mtp_avg_tok_ = mtp_rounds_ > 0 ? (1.0 - at) * mtp_avg_tok_ + at * got : got;
        if (round_ms > 0) {
            const double am = std::max(kCostAlpha, 1.0 / (mtp_avg_ms_n_ + 1.0));
            mtp_avg_ms_ = mtp_avg_ms_n_ > 0 ? (1.0 - am) * mtp_avg_ms_ + am * round_ms : round_ms;
            mtp_avg_ms_n_ += 1.0;
        }
        mtp_rounds_ += 1.0;
        mtp_last_used_ = rounds_;
        update_leader_primary();
    }
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    observe(lookup ? Drafter::Lookup : Drafter::Mtp, t, accepted, match, round_ms);
}

double DraftPolicy::chain_rate(int match) const {
    // prior: a chained draft is a lookup continuing the primary drafter's drafts - weaker evidence than a plain match of that length
    constexpr double kChainPrior[kBuckets] = {0.45, 0.65, 0.8, 0.9};
    const int b = bucket(match);
    return (cok_[b] + kPriorN * kChainPrior[b]) / (cok_[b] + cbad_[b] + kPriorN);
}

int DraftPolicy::chain_with(Drafter primary, int t_primary, double p_primary, int k_avail, int match) const {
    t_primary = std::clamp(t_primary, 1, max_t_);
    const int kmax = std::min(k_avail, max_t_ - t_primary);
    if (kmax <= 0) return 0;
    const double e0 = primary_tokens(primary, t_primary);
    const double base = e0 / cost_ms(primary, t_primary);
    const double c = chain_rate(match);
    p_primary = std::clamp(p_primary, 0.0, 1.0);
    double gain = 0.0, ci = 1.0, best = 0.0;
    int best_k = 0;
    for (int k = 1; k <= kmax; ++k) {
        ci *= c;
        gain += ci;
        const double r = (e0 + p_primary * gain) / cost_ms(primary, t_primary + k);
        if (r > best) { best = r; best_k = k; }
    }
    const int t_full = t_primary + kmax;
    const bool need_probe = cost_n_for(primary, t_full) < kProbes || stale_for(primary, t_full);
    if (best_k > 0 && best > base * (1.0 + margin_)) {
        // As choose(): a profitable shorter chain must not keep an unmeasured or stale full size from being measured.
        if (best_k < kmax && p_primary * c >= 0.6 && need_probe) return kmax;
        return best_k;
    }
    // as choose(): a size whose cost is only guessed is tried a few times when the continuation looks likely
    if (need_probe && p_primary * c >= 0.6) return kmax;
    return 0;
}

int DraftPolicy::chain(int t_mtp, double p_mtp, int k_avail, int match) const {
    return chain_with(Drafter::Mtp, t_mtp, p_mtp, k_avail, match);
}

void DraftPolicy::observe_chain(Drafter primary, int t_primary, int k, int accepted, int match, double round_ms) {
    t_primary = std::clamp(t_primary, 1, kMaxT);
    const int t = std::clamp(t_primary + k, 1, kMaxT);
    if (round_ms > 0) {
        cost_[t] = cost_n_[t] > 0 ? (1.0 - kCostAlpha) * cost_[t] + kCostAlpha * round_ms : round_ms;
        cost_n_[t] += 1.0;
        last_[t] = rounds_;
        if (primary == Drafter::DFlash2) {
            d2_cost_[t] = d2_cost_n_[t] > 0 ? (1.0 - kCostAlpha) * d2_cost_[t] + kCostAlpha * round_ms : round_ms;
            d2_cost_n_[t] += 1.0;
            d2_last_[t] = rounds_;
        } else {
            mtp_cost_[t] = mtp_cost_n_[t] > 0 ? (1.0 - kCostAlpha) * mtp_cost_[t] + kCostAlpha * round_ms : round_ms;
            mtp_cost_n_[t] += 1.0;
            mtp_last_[t] = rounds_;
        }
    }
    rounds_ += 1.0;
    // the primary part is an ordinary primary window as far as its own drafts go
    const int prim_acc = std::min(accepted, t_primary - 1);
    const double got = prim_acc + 1.0;
    const double full_got = accepted + 1.0;
    if (primary == Drafter::DFlash2) {
        const double at_t = std::max(kTokAlpha, 1.0 / (d2_n_[t_primary] + 1.0));
        d2_tok_[t_primary] = d2_n_[t_primary] > 0 ? (1.0 - at_t) * d2_tok_[t_primary] + at_t * got : got;
        d2_n_[t_primary] += 1.0;
        if (t_primary > 1) {
            const double fp = accepted >= t_primary - 1 ? 1.0 : 0.0;
            const double af = std::max(kTokAlpha, 1.0 / (d2_full_n_[t_primary] + 1.0));
            d2_full_[t_primary] = d2_full_n_[t_primary] > 0 ? (1.0 - af) * d2_full_[t_primary] + af * fp : fp;
            d2_full_n_[t_primary] += 1.0;
        }
        const double at = std::max(kTokAlpha, 1.0 / (d2_rounds_ + 1.0));
        d2_avg_tok_ = d2_rounds_ > 0 ? (1.0 - at) * d2_avg_tok_ + at * full_got : full_got;
        if (round_ms > 0) {
            const double am = std::max(kCostAlpha, 1.0 / (d2_avg_ms_n_ + 1.0));
            d2_avg_ms_ = d2_avg_ms_n_ > 0 ? (1.0 - am) * d2_avg_ms_ + am * round_ms : round_ms;
            d2_avg_ms_n_ += 1.0;
        }
        d2_rounds_ += 1.0;
        d2_last_used_ = rounds_;
        update_leader_primary();
    } else {
        const double at_t = std::max(kTokAlpha, 1.0 / (mtp_n_[t_primary] + 1.0));
        mtp_tok_[t_primary] = mtp_n_[t_primary] > 0 ? (1.0 - at_t) * mtp_tok_[t_primary] + at_t * got : got;
        mtp_n_[t_primary] += 1.0;
        if (t_primary > 1) {
            const double fp = accepted >= t_primary - 1 ? 1.0 : 0.0;
            const double af = std::max(kTokAlpha, 1.0 / (mtp_full_n_[t_primary] + 1.0));
            mtp_full_[t_primary] = mtp_full_n_[t_primary] > 0 ? (1.0 - af) * mtp_full_[t_primary] + af * fp : fp;
            mtp_full_n_[t_primary] += 1.0;
        }
        const double at = std::max(kTokAlpha, 1.0 / (mtp_rounds_ + 1.0));
        mtp_avg_tok_ = mtp_rounds_ > 0 ? (1.0 - at) * mtp_avg_tok_ + at * full_got : full_got;
        if (round_ms > 0) {
            const double am = std::max(kCostAlpha, 1.0 / (mtp_avg_ms_n_ + 1.0));
            mtp_avg_ms_ = mtp_avg_ms_n_ > 0 ? (1.0 - am) * mtp_avg_ms_ + am * round_ms : round_ms;
            mtp_avg_ms_n_ += 1.0;
        }
        mtp_rounds_ += 1.0;
        mtp_last_used_ = rounds_;
        update_leader_primary();
    }
    if (accepted < t_primary - 1) return;   // the chain was never reached: it says nothing about the lookup
    const int b = bucket(match), ok = accepted - (t_primary - 1);
    cok_[b] = kDecay * cok_[b] + ok;
    cbad_[b] = kDecay * cbad_[b] + (ok < k ? 1.0 : 0.0);
}

void DraftPolicy::observe_chain(int t_mtp, int k, int accepted, int match, double round_ms) {
    observe_chain(Drafter::Mtp, t_mtp, k, accepted, match, round_ms);
}

}  // namespace strata::spec
