// src/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's?
//
// Simulated rounds with the costs measured on the RTX 5070 (window-cost: ~10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap.
#include "strata/spec/draft_policy.hpp"

#include <cstdio>

using strata::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
    }
    {
        // #1252: a wide size priced high in one slow stretch is measured again after a while
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a strong MTP
        for (int t = 2; t <= 6; ++t) for (int i = 0; i < 4; ++i) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 6; ++i) p.observe(true, 6, 5, 40, 4.0 * cost(6));  // the wide size, in a slow stretch
        for (int i = 0; i < 30; ++i) p.observe(true, 4, 3, 40, cost(4));       // and the short window's rate is fine
        bool saw6 = false;
        for (int i = 0; i < 400 && !saw6; ++i) {
            const DraftPolicy::Pick k = p.choose(4, 5, 40);
            if (k.lookup && k.t == 6) { saw6 = true; p.observe(true, 6, 5, 40, cost(6)); }
            else p.observe(k.lookup, k.t, k.t - 1, 40, cost(k.t));
        }
        check(saw6, "a stale wide size is tried again within a few hundred rounds");
    }
    {
        // --lookup-chain: rows cheap (UMA-like) and the chain always accepted -> chained; rows dear or the chain
        // always rejected -> not
        auto cheap = [](int t) { return 40.0 + 2.0 * (t - 1); };
        DraftPolicy p(8);
        for (int t = 2; t <= 8; ++t)
            for (int i = 0; i < 5; ++i) p.observe(false, t, 1, 0, cheap(t));
        for (int i = 0; i < 30; ++i) p.observe(false, 4, 2, 0, cheap(4));
        for (int i = 0; i < 30; ++i) p.observe_chain(4, 3, 6, 12, cheap(7));    // every chained token accepted
        check(p.chain(4, 0.9, 3, 12) == 3, "chain: cheap rows, always accepted -> all 3 chained");
        DraftPolicy q(8);
        for (int t = 2; t <= 8; ++t)
            for (int i = 0; i < 5; ++i) q.observe(false, t, 1, 0, cost(t));
        for (int i = 0; i < 30; ++i) q.observe_chain(4, 3, 3, 4, cost(7));       // reached, never accepted
        check(q.chain(4, 0.9, 3, 4) == 0, "chain: dear rows, never accepted -> none");
        check(q.chain(4, 0.9, 0, 4) == 0 && q.chain(8, 1.0, 3, 40) == 0, "chain: nothing proposed / no room -> none");
    }
    {
        // The stale-size check must also run when a shorter chain already pays. Synthetic costs isolate the
        // selection policy: even a size that stays expensive is retried, but only once per stale interval.
        DraftPolicy p(6);
        for (int i = 0; i < 3; ++i) p.observe(false, 4, 3, 0, 40.0);
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 1, 4, 40, 42.0);
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 2, 5, 40, 1000.0);
        check(p.chain(4, 1.0, 2, 40) == 1, "chain: the profitable shorter chain initially wins");
        int probes = 0, last_probe = -1;
        bool spaced = true, confident = true;
        for (int i = 0; i < 1000; ++i) {
            const int k = p.chain(4, 1.0, 2, 40);
            if (k == 2) {
                ++probes;
                spaced &= last_probe < 0 ? i >= 300 : i - last_probe > 300;
                last_probe = i;
                confident &= p.chain(4, 0.5, 2, 40) < 2;
            }
            p.observe_chain(4, k, 3 + k, 40, k == 2 ? 1000.0 : 42.0);
        }
        check(probes > 0 && probes <= 3 && spaced,
              "chain: stale full size is re-probed despite a profitable shorter chain");
        check(probes > 0 && confident, "chain: stale re-probes retain the MTP confidence gate");
    }
    {
        // Regression: when a shorter lookup size (e.g. T=5) already beats the MTP baseline, an
        // unmeasured wider size (e.g. T=8) whose pessimistic prior loses to T=5 must still be probed
        // instead of returning best_t=5 forever.
        DraftPolicy p(8);
        for (int i = 0; i < 40; ++i) p.observe(false, 4, 1, 0, 18.0);            // MTP T=4: ~2 tok / 18 ms
        for (int i = 0; i < 16; ++i) p.observe(true, 5, (i % 3 == 0) ? 2 : 4, 40, 18.0);
        const DraftPolicy::Pick pick = p.choose(4, 7, 40);
        check(pick.lookup && pick.t == 8,
              "probe: unmeasured wider lookup size is probed even when a shorter lookup size beats MTP");
        for (int i = 0; i < 3; ++i) p.observe(true, 8, 7, 40, 22.0);
        check(p.choose(4, 7, 40).lookup && p.choose(4, 7, 40).t == 8,
              "probe: after probing, measured fast wider size is selected on merit");
    }
    {
        // Regression for chain(): when a shorter chain (k=1, T=5) already beats the MTP baseline, an
        // unmeasured wider chain (k=3, T=7) whose pessimistic prior loses to k=1 must still be probed.
        DraftPolicy p(8);
        for (int i = 0; i < 20; ++i) p.observe(false, 4, 2, 0, 18.0);
        for (int i = 0; i < 12; ++i) p.observe_chain(4, 1, 4, 40, 18.5);
        check(p.chain(4, 0.9, 3, 40) == 3,
              "chain probe: unmeasured wider chain is probed even when a shorter chain beats MTP");
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 3, 6, 40, 20.0);
        check(p.chain(4, 0.9, 3, 40) == 3,
              "chain probe: after probing, measured fast wider chain is selected on merit");
    }
    {
        // Hybrid DFlash2 vs MTP arbitration: availability, initial probing, tok/ms selection, and stale re-probing.
        using strata::spec::Drafter;
        DraftPolicy p(8);
        check(p.choose_primary(8, 4, true, false) == Drafter::DFlash2,
              "hybrid: only DFlash2 available -> DFlash2");
        check(p.choose_primary(8, 4, false, true) == Drafter::Mtp,
              "hybrid: only MTP available -> MTP");

        // Initial probing: 4 rounds of DFlash2, then 4 rounds of MTP.
        bool probe_d2_ok = true, probe_mtp_ok = true;
        for (int i = 0; i < 4; ++i) {
            probe_d2_ok &= (p.choose_primary(8, 4, true, true) == Drafter::DFlash2);
            p.observe(Drafter::DFlash2, 8, 5, 0, 25.0);   // 6 tok / 25 ms = 0.24 tok/ms
        }
        for (int i = 0; i < 4; ++i) {
            probe_mtp_ok &= (p.choose_primary(8, 4, true, true) == Drafter::Mtp);
            p.observe(Drafter::Mtp, 4, 2, 0, 20.0);       // 3 tok / 20 ms = 0.15 tok/ms
        }
        check(probe_d2_ok && probe_mtp_ok, "hybrid: initial probing tries DFlash2 then MTP (4 rounds each)");
        check(p.choose_primary(8, 4, true, true) == Drafter::DFlash2,
              "hybrid: faster DFlash2 wins on tok/ms after probing");

        // Periodic re-probing: after 64 rounds of DFlash2, MTP gets re-probed once.
        bool reprobed_mtp = false;
        for (int i = 0; i < 70; ++i) {
            const Drafter d = p.choose_primary(8, 4, true, true);
            if (d == Drafter::Mtp) {
                reprobed_mtp = true;
                p.observe(Drafter::Mtp, 4, 2, 0, 20.0);
                break;
            }
            p.observe(Drafter::DFlash2, 8, 5, 0, 25.0);
        }
        check(reprobed_mtp, "hybrid: stale MTP is re-probed after kDrafterStaleRounds");

        // Regime shift: DFlash2 acceptance collapses (e.g. long context), MTP becomes faster -> switches to MTP.
        for (int i = 0; i < 60; ++i) p.observe(Drafter::DFlash2, 8, 0, 0, 25.0);  // -> ~1 tok / 25 ms = 0.04
        check(p.choose_primary(8, 4, true, true) == Drafter::Mtp,
              "hybrid: switches to MTP when DFlash2 tok/ms drops below MTP");
    }
    {
        // Suffix override (choose_with) and lookup-chain (chain_with) over DFlash2.
        using strata::spec::Drafter;
        DraftPolicy p(8);
        for (int i = 0; i < 30; ++i) p.observe(Drafter::DFlash2, 4, 2, 0, 24.0);  // 3 tok / 24 ms = 0.125
        for (int t = 2; t <= 8; ++t) p.observe(Drafter::Lookup, t, t - 1, 30, 18.0 + 3.0 * (t - 1));
        for (int i = 0; i < 30; ++i) p.observe(Drafter::Lookup, 8, 7, 30, 39.0);  // 8 tok / 39 ms = 0.205
        const DraftPolicy::Pick pk = p.choose_with(Drafter::DFlash2, 4, 7, 30);
        check(pk.lookup && pk.t == 8, "hybrid: suffix override beats DFlash2 when lookup tok/ms is higher");

        auto cheap = [](int t) { return 20.0 + 1.5 * (t - 1); };
        DraftPolicy pc(8);
        for (int i = 0; i < 30; ++i) pc.observe(Drafter::DFlash2, 5, 3, 0, cheap(5));
        for (int i = 0; i < 30; ++i) pc.observe_chain(Drafter::DFlash2, 5, 3, 7, 30, cheap(8));
        check(pc.chain_with(Drafter::DFlash2, 5, 0.85, 3, 30) == 3,
              "hybrid: lookup-chain extends DFlash2 when chained drafts pay");
    }
    {
        // Regression (P1-2): --spec-min-p shortens MTP windows to T=2..3 while S_mtp=8; choose_primary must use
        // aggregate measured tok/ms instead of falling back to the unmeasured T=8 prior.
        using strata::spec::Drafter;
        DraftPolicy p(8);
        for (int i = 0; i < 4; ++i) p.observe(Drafter::DFlash2, 8, 4, 0, 25.0);  // 5 tok / 25 ms = 0.20 tok/ms
        for (int i = 0; i < 4; ++i) p.observe(Drafter::Mtp, 2, 0, 0, 15.0);      // 1 tok / 15 ms = 0.067 tok/ms (never T=8!)
        check(p.choose_primary(8, 8, true, true) == Drafter::DFlash2,
              "hybrid: variable T < S_mtp (--spec-min-p) uses aggregate EMA, not T=8 prior");
    }
    {
        // Regression (P3-2): choose_primary interacts properly with observe_chain (updates rounds/last_used/aggregate EMA).
        using strata::spec::Drafter;
        DraftPolicy p(8);
        for (int i = 0; i < 4; ++i) p.observe_chain(Drafter::DFlash2, 5, 3, 7, 30, 25.0);  // 8 tok / 25 ms = 0.32
        for (int i = 0; i < 4; ++i) p.observe_chain(Drafter::Mtp, 4, 2, 2, 10, 25.0);      // 3 tok / 25 ms = 0.12
        check(p.choose_primary(5, 4, true, true) == Drafter::DFlash2,
              "hybrid: observe_chain satisfies initial probing and picks faster primary");
    }
    {
        // Regression: stale re-probe must NOT flip the hysteresis leader to a slower drafter.
        using strata::spec::Drafter;
        DraftPolicy p(8, 0.03);
        for (int i = 0; i < 4; ++i) p.observe(Drafter::DFlash2, 8, 4, 0, 25.0);  // 5 / 25 = 0.200 tok/ms
        for (int i = 0; i < 4; ++i) p.observe(Drafter::Mtp, 4, 3, 0, 20.2);      // 4 / 20.2 = 0.198 tok/ms (within 3%)
        check(p.choose_primary(8, 4, true, true) == Drafter::DFlash2,
              "hybrid hysteresis: faster DFlash2 leads after probing");
        bool reprobed = false;
        for (int i = 0; i < 70; ++i) {
            const Drafter d = p.choose_primary(8, 4, true, true);
            if (d == Drafter::Mtp) {
                reprobed = true;
                p.observe(Drafter::Mtp, 4, 3, 0, 20.2);  // still slower than DFlash2
                break;
            }
            p.observe(Drafter::DFlash2, 8, 4, 0, 25.0);
        }
        check(reprobed, "hybrid hysteresis: stale MTP is re-probed");
        check(p.choose_primary(8, 4, true, true) == Drafter::DFlash2,
              "hybrid hysteresis: single stale re-probe does not hand hysteresis to slower MTP");
    }
    {
        // Regression: warmup EMA prevents a single round-0 graph-capture spike from dominating after 4 probes.
        using strata::spec::Drafter;
        DraftPolicy p(8, 0.03);
        for (int i = 0; i < 4; ++i) p.observe(Drafter::DFlash2, 8, 4, 0, 25.0);  // 5 / 25 = 0.20 tok/ms
        p.observe(Drafter::Mtp, 4, 3, 0, 40.0);                                  // 1st probe: graph-capture spike
        for (int i = 0; i < 3; ++i) p.observe(Drafter::Mtp, 4, 3, 0, 10.0);      // steady: 4 / 10 = 0.40 -> avg ms = 17.5 -> 0.228 > 0.20*1.03
        check(p.choose_primary(8, 4, true, true) == Drafter::Mtp,
              "hybrid warmup EMA: faster steady MTP beats DFlash2 despite 1st-round capture spike");
    }
    {
        // Edge cases: both unavailable, both stale after Lookup stretch, symmetric DFlash2 re-probe, reverse shift,
        // round_ms <= 0 safety, and primary_full_pass_rate.
        using strata::spec::Drafter;
        DraftPolicy p(8);
        check(p.choose_primary(8, 4, false, false) == Drafter::Mtp,
              "hybrid edge: both unavailable falls back to MTP");
        for (int i = 0; i < 4; ++i) p.observe(Drafter::DFlash2, 8, 1, 0, 25.0);  // 2 / 25 = 0.08
        for (int i = 0; i < 4; ++i) p.observe(Drafter::Mtp, 4, 3, 0, 20.0);      // 4 / 20 = 0.20
        check(p.choose_primary(8, 4, true, true) == Drafter::Mtp,
              "hybrid edge: faster MTP wins after probing");
        // Both go stale during a long Lookup stretch -> picks least recently used (DFlash2).
        for (int i = 0; i < 70; ++i) p.observe(Drafter::Lookup, 6, 5, 30, 22.0);
        check(p.choose_primary(8, 4, true, true) == Drafter::DFlash2,
              "hybrid edge: when both stale, picks least recently used drafter");
        p.observe(Drafter::DFlash2, 8, 1, 0, 0.0);  // round_ms <= 0 must not corrupt EMA
        check(p.choose_primary(8, 4, true, true) == Drafter::Mtp,
              "hybrid edge: stale MTP picked next and round_ms <= 0 does not break arbitration");
        p.observe(Drafter::Mtp, 4, 3, 0, 20.0);     // satisfy the stale MTP re-probe
        // Reverse shift MTP -> DFlash2
        for (int i = 0; i < 40; ++i) p.observe(Drafter::DFlash2, 8, 7, 0, 20.0);  // 8 / 20 = 0.40
        check(p.choose_primary(8, 4, true, true) == Drafter::DFlash2,
              "hybrid edge: reverse regime shift switches back to DFlash2");
        check(p.primary_full_pass_rate(Drafter::DFlash2, 8) > 0.7,
              "hybrid edge: primary_full_pass_rate tracks full-block acceptance directly");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
