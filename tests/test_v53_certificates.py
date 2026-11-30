"""Implementation checks for the proof in appendix_v53_valid_certificates.md.

Finite enumeration checks bookkeeping; it is not used as a substitute for the
martingale proof or as evidence that a nominal coverage target was attained.
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from honestslate_v53_certificates import (
    certify_group_coverage, certify_run_coverage, freedman_count_radius,
)


def observed(n=10, a_hat=8., cal=6, served=7, p=.1):
    return {"M": n, "dr_update_count": n, "sum_Ahat": a_hat,
            "sum_Hcal": cal, "sum_Hserved": served,
            "min_p": p if n else None, "max_p": p if n else None}


class CertificateTests(unittest.TestCase):
    def certify(self, stats, p=.1, cap=100, groups=8, confidence=.95):
        return certify_group_coverage(
            stats, probability_floor=p, horizon_cap=cap,
            number_of_groups=groups, confidence=confidence,
        )

    def test_radius_is_exact_positive_freedman_root(self):
        for p in (.01, .1, .6, .99):
            out = freedman_count_radius(500, p, horizon_cap=1000, number_of_groups=8)
            r, b, v, x = (out[k] for k in
                          ("radius", "increment_bound", "variance_budget", "log_union_factor"))
            self.assertAlmostEqual(r*r/(2*(v+b*r/3)), x, places=12)

    def test_full_pool_observation_is_exact_and_two_slates_stay_distinct(self):
        out = self.certify(observed(p=1.), p=1.)
        self.assertEqual(out["concentration"]["radius"], 0.)
        self.assertEqual(out["actionable_count_interval"], [8, 8])
        self.assertEqual(out["calibrated_coverage_interval"], [.75, .75])
        self.assertEqual(out["served_coverage_interval"], [.875, .875])
        self.assertFalse(out["is_nominal_target_attainment_guarantee"])

    def test_empty_and_zero_actionability_are_not_coverage_one(self):
        empty = self.certify(observed(0, 0., 0, 0))
        self.assertEqual(empty["status"], "no_group_visits")
        self.assertIsNone(empty["served_coverage_interval"])
        zero = self.certify(observed(10, 0., 0, 0, 1.), p=1.)
        self.assertEqual(zero["status"], "no_actionable_rounds_on_confidence_event")
        self.assertIsNone(zero["calibrated_coverage_interval"])
        uncertain = self.certify(observed(10, 0., 0, 0))
        self.assertTrue(uncertain["intervals_conditional_on_positive_actionability"])
        self.assertEqual(uncertain["served_coverage_interval"], [0., 0.])

    def test_sparse_feedback_is_allowed_to_give_wide_intervals(self):
        out = self.certify(observed(100, 90., 70, 80, .001), p=.001)
        self.assertGreater(out["concentration"]["radius"], 100.)
        self.assertEqual(out["actionable_count_interval"], [80, 100])
        self.assertEqual(out["served_coverage_interval"], [.8, 1.])

    def test_no_clipping_of_dr_sum_and_visible_inconsistency_fallback(self):
        # An extreme but possible DR total at p=.5: many probes of A=0
        # when the predictable prior is close to one.  Do not clip it to zero.
        out = self.certify(observed(1000, -900., 4, 5, .5), p=.5, cap=1000)
        self.assertEqual(out["unclipped_dr_actionability_sum"], -900.)
        self.assertEqual(out["status"], "inconsistent_interval_fallback")
        self.assertEqual(out["actionable_count_interval"], [5, 1000])
        self.assertIsNotNone(out["warning"])

    def test_invalid_and_incomplete_logs_fail_closed(self):
        malformed = [
            {"dr_update_count": 9}, {"sum_Hserved": 11}, {"sum_Hcal": 9},
            {"sum_Ahat": math.nan}, {"M": 2.5}, {"min_p": .01},
            {"max_p": 1.2}, {"min_p": 0.},
        ]
        for changes in malformed:
            stats = observed()
            stats.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.certify(stats)
        with self.assertRaises(ValueError):
            self.certify(observed(), cap=9)
        with self.assertRaises(ValueError):
            self.certify(observed(), p=0.)
        with self.assertRaises(ValueError):
            self.certify(observed(), confidence=1.)

    def test_radius_respects_precision_and_multiplicity(self):
        def radius(p=.1, cap=1000, groups=8, confidence=.95):
            return freedman_count_radius(
                100, p, horizon_cap=cap, number_of_groups=groups,
                confidence=confidence,
            )["radius"]
        base = radius()
        self.assertGreater(radius(p=.05), base)
        self.assertGreater(radius(cap=2000), base)
        self.assertGreater(radius(groups=16), base)
        self.assertGreater(radius(confidence=.99), base)

    def fixture_run(self):
        return {
            "feedback_mode": "bandit_dr",
            "evaluation_window": {"evaluation_rounds": 10},
            "p_eval_group": {str(g): .1 for g in range(8)},
            "per_group_observed_stats": {
                str(g): {"eval": observed() if g == 0 else observed(0, 0., 0, 0)}
                for g in range(8)
            },
            "evaluation_oracle": {"per_group": {0: {"eval": {"N_act_truth": 8}}}},
            "metrics": {"worst_group_pct": 99.},
        }

    def test_certificate_cannot_read_evaluator_only_truth_or_reported_metrics(self):
        run = self.fixture_run()
        original = certify_run_coverage(run, horizon_cap=10)
        mutated = deepcopy(run)
        mutated["evaluation_oracle"] = {"arbitrary_future_labels": "changed"}
        mutated["metrics"] = {"worst_group_pct": -1000., "per_group_cov": None}
        self.assertEqual(original, certify_run_coverage(mutated, horizon_cap=10))
        self.assertIsNone(original["worst_group_served_interval"])

    def test_wrapper_rejects_probability_mismatch_session_and_short_cap(self):
        run = self.fixture_run()
        run["per_group_observed_stats"]["0"]["eval"]["min_p"] = .08
        with self.assertRaises(ValueError):
            certify_run_coverage(run, horizon_cap=10)
        run = self.fixture_run()
        run["feedback_mode"] = "session_act"
        with self.assertRaises(ValueError):
            certify_run_coverage(run, horizon_cap=10)
        with self.assertRaises(ValueError):
            certify_run_coverage(self.fixture_run(), horizon_cap=9)

    def test_exact_adaptive_probe_enumeration_simultaneous_visits(self):
        # Enumerate every path, not Monte Carlo.  Predictor, slate and probe p
        # depend on past probes; all latent outcomes remain probe-invariant.
        cap, confidence = 8, .8
        bad_probability = total_probability = 0.
        for path in product((0, 1), repeat=cap):
            mass, a_sum, h_cal_sum, h_served_sum, truth_sum = 1., 0., 0, 0, 0
            probes, last_probe, good = 0, 0, True
            for t, probe in enumerate(path):
                p = .8 if probes % 2 == 0 else .95
                mass *= p if probe else 1-p
                a = int(t % 4 != 0)
                h_cal = int(a and last_probe and t % 3 == 0)
                pi = (1+probes)/(2+t)
                a_hat = 1. if h_cal else pi + probe/p*(a-pi)
                h_served = int(h_cal or (probe and a))
                a_sum += a_hat
                truth_sum += a
                h_cal_sum += h_cal
                h_served_sum += h_served
                stats = observed(t+1, a_sum, h_cal_sum, h_served_sum, .8)
                stats["max_p"] = .95
                cert = self.certify(stats, p=.8, cap=cap, groups=1, confidence=confidence)
                lo, hi = cert["actionable_count_interval"]
                good = good and lo <= truth_sum <= hi
                if truth_sum:
                    for key, h in (("calibrated_coverage_interval", h_cal_sum),
                                   ("served_coverage_interval", h_served_sum)):
                        interval = cert[key]
                        good = good and interval is not None and interval[0] <= h/truth_sum <= interval[1]
                probes += probe
                last_probe = probe
            total_probability += mass
            if not good:
                bad_probability += mass
        self.assertAlmostEqual(total_probability, 1., places=12)
        self.assertLessEqual(bad_probability, 1-confidence+1e-12)


if __name__ == "__main__":
    unittest.main()
