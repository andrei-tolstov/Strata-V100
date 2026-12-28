// include/strata/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times per window size (EMA; sizes not seen yet are scaled from seen ones by a prior shape), so the policy adapts
// to the machine and the context length. It only chooses which drafts to verify: the output is unchanged.
#pragma once

#include <array>
#include <cstdint>

namespace strata::spec {

enum class Drafter : uint8_t { Mtp = 0, DFlash2 = 1, Lookup = 2 };

class DraftPolicy {
public:
    static constexpr int kMaxT = 16;
    static constexpr int kBuckets = 4;

    explicit DraftPolicy(int max_t, double margin = 0.03);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// Hybrid primary arbitration: choose between DFlash2 and MTP based on measured expected tokens/ms, with initial
    /// probing and periodic re-probing when the inactive drafter goes stale.
    Drafter choose_primary(int t_d2, int t_mtp, bool d2_avail, bool mtp_avail) const;
    /// Compare the chosen primary drafter's window against a lookup (suffix) proposal.
    Pick choose_with(Drafter primary, int t_primary, int lookup_k, int match) const;
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the drafter used, its window size, drafts accepted, match length, and round time (ms).
    void observe(Drafter src, int t, int accepted, int match, double round_ms);
    /// Legacy overload: `lookup == true` -> Drafter::Lookup, `false` -> Drafter::Mtp.
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    /// --lookup-chain: how many of `k_avail` lookup tokens to append after a primary drafter's window of `t_primary`
    /// tokens whose drafts all hold with probability `p_primary`.
    int chain_with(Drafter primary, int t_primary, double p_primary, int k_avail, int match) const;
    /// Legacy overload for MTP.
    int chain(int t_mtp, double p_mtp, int k_avail, int match) const;
    /// After a chained round: the primary drafter, its window size, chained tokens, accepted drafts, match, round time.
    void observe_chain(Drafter primary, int t_primary, int k, int accepted, int match, double round_ms);
    /// Legacy overload for MTP.
    void observe_chain(int t_mtp, int k, int accepted, int match, double round_ms);
    double chain_rate(int match) const;
    double lookup_rate(int match) const;   // current q for a match length
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens
    double cost_ms(Drafter src, int t) const;
    double primary_tokens(Drafter primary, int t) const;
    /// Measured EMA probability that all (t - 1) drafts of `primary` at window size `t` are accepted.
    double primary_full_pass_rate(Drafter primary, int t) const;

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;
    double dflash2_tokens(int t) const;
    void update_leader_primary();
    bool stale(int t) const;               // a size not measured for a long stretch of rounds
    bool stale_for(Drafter src, int t) const;
    double cost_n_for(Drafter src, int t) const;
    static double scaled_cost(const std::array<double, kMaxT + 1>& c,
                              const std::array<double, kMaxT + 1>& n, int t);

    int max_t_;
    double margin_;
    std::array<double, kMaxT + 1> cost_{}, cost_n_{};            // shared / lookup round ms by window size
    std::array<double, kMaxT + 1> mtp_cost_{}, mtp_cost_n_{};    // MTP round ms by window size
    std::array<double, kMaxT + 1> d2_cost_{}, d2_cost_n_{};      // DFlash2 round ms by window size
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};          // tokens committed by MTP windows of that size
    std::array<double, kMaxT + 1> d2_tok_{}, d2_n_{};            // tokens committed by DFlash2 windows of that size
    std::array<double, kMaxT + 1> d2_full_{}, d2_full_n_{};      // full-block pass rate EMA for DFlash2 windows
    std::array<double, kMaxT + 1> mtp_full_{}, mtp_full_n_{};    // full-block pass rate EMA for MTP windows
    std::array<double, kBuckets> ok_{}, bad_{};                  // lookup drafts accepted / windows cut short, decayed
    std::array<double, kBuckets> cok_{}, cbad_{};                // chained lookup drafts, the same (reached rounds only)
    double rounds_ = 0;                                          // rounds observed so far
    double mtp_rounds_ = 0, d2_rounds_ = 0;                      // rounds observed per primary drafter
    double mtp_last_used_ = 0, d2_last_used_ = 0;                // round at which each primary drafter was last used
    double mtp_avg_tok_ = 0, mtp_avg_ms_ = 0, mtp_avg_ms_n_ = 0; // aggregate EMA across all window sizes (for --spec-min-p)
    double d2_avg_tok_ = 0, d2_avg_ms_ = 0, d2_avg_ms_n_ = 0;    // aggregate EMA across all window sizes (for --spec-min-p)
    Drafter last_primary_ = Drafter::DFlash2;                    // current hysteresis leader (not overwritten by stale re-probe)
    std::array<double, kMaxT + 1> last_{};                       // round at which each size was last measured (shared)
    std::array<double, kMaxT + 1> mtp_last_{};                   // round at which each MTP size was last measured
    std::array<double, kMaxT + 1> d2_last_{};                    // round at which each DFlash2 size was last measured
};

}  // namespace strata::spec
