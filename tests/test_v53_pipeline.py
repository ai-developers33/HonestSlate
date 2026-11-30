"""Self-contained regression tests for audit corrections; no benchmark data."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import honestslate_v5_jksu as v5


class FixedBackbone:
    def logits(self, user, items):
        return np.array([10.0, 0.0, -100.0])[items]

    def update(self, *args, **kwargs):
        pass


def tiny_prep(n=40):
    st = v5.v2.AuditStep(
        0, 0, 0, np.arange(3), np.ones(3), np.ones(3),
        np.array([0.0, 0.0, 1.0]), True,
    )
    return v5.PreparedDatasetV5(
        "audit-fixture", "holdout", [st] * n, 1, 3, 3, None, None,
        np.zeros(3), np.zeros(3), {0: "G0"}, False,
    )


class PipelineRegressionTests(unittest.TestCase):
    def setUp(self):
        v5._LR_TUNE_CACHE.clear()

    def test_lr_selection_rebuilds_warmstart_without_validation_pairs(self):
        prep = tiny_prep()
        prep.n_items = 300
        prep.burn_pairs_click = [(0, i) for i in range(200)]
        final_full_burn_warm = object()
        training_only_warm = object()
        prep.warm_click = final_full_burn_warm
        seen = []

        class FlatBackbone:
            def logits(self, user, items):
                return np.zeros(len(items))
            def update(self, *args, **kwargs):
                pass

        def fake_warm(pairs, *args, **kwargs):
            seen.extend(pairs)
            return training_only_warm

        def fake_backbone(*args, **kwargs):
            self.assertIs(kwargs["warm"], training_only_warm)
            return FlatBackbone()

        with patch.object(v5.v2, "compute_warmstart_and_graph", side_effect=fake_warm), \
             patch.object(v5._hq_bb, "make_backbone", side_effect=fake_backbone):
            v5.select_prestream_burnin_lr(prep, "mf", 42)
        self.assertEqual(seen, prep.burn_pairs_click[:160])
        self.assertFalse(set(seen) & set(prep.burn_pairs_click[160:]))
        self.assertIs(prep.warm_click, final_full_burn_warm)

    def run_fixed(self, mode="bandit_dr", **kwargs):
        with patch.object(v5._hq_bb, "make_backbone", return_value=FixedBackbone()):
            return v5.run_v5_method(
                "Group-Direct-Watch-ACI", tiny_prep(), seed=42,
                feedback_mode=mode, bar_eps_explore=.06,
                collect_user_clusters=False, **kwargs,
            )

    def test_probe_statistics_use_actual_independent_draws(self):
        result = self.run_fixed()
        draws = np.random.default_rng(42 + 5555).random(40)
        expected = np.concatenate([draws[:8] < .35, draws[8:] < .06])
        stats = result["per_group_observed_stats"][0]
        for phase, mask in (("warm", expected[:8]), ("eval", expected[8:])):
            s = stats[phase]
            self.assertEqual(s["M"], len(mask))
            self.assertEqual(s["probe_count"], int(mask.sum()))
            self.assertEqual(s["probe_actionable_count"], int(mask.sum()))
            self.assertEqual(s["probe_cal_hit_count"], 0)
            self.assertEqual(s["partial_miss_count"], len(mask))
            self.assertEqual(s["partial_miss_probe_count"], int(mask.sum()))
            self.assertEqual(s["sum_Hcal"], 0)
            self.assertEqual(s["sum_Hserved"], int(mask.sum()))
            self.assertEqual(s["dr_update_count"], len(mask))
        self.assertNotIn("N_act_truth", stats["eval"])

    def test_raw_update_sum_telescopes_without_oracle_labels(self):
        stats = self.run_fixed()["per_group_observed_stats"][0]
        self.assertAlmostEqual(
            stats["theta_end"] - stats["theta_start"],
            stats["eta_eval"] * stats["eval"]["sum_update"], places=12,
        )
        self.assertAlmostEqual(
            stats["eval"]["sum_update"],
            stats["gamma_eval"] * stats["eval"]["sum_Ahat"] - stats["eval"]["sum_Hcal"],
            places=12,
        )

    def test_startup_probe_and_exposure_costs_are_retained(self):
        result = self.run_fixed()
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["expected_probe_rate_warmup_pct"], 35.)
        self.assertAlmostEqual(metrics["expected_probe_rate_postwarm_pct"], 6.)
        self.assertAlmostEqual(metrics["expected_probe_rate_whole_stream_pct"], 11.8)
        self.assertAlmostEqual(
            metrics["exposure_whole_stream_all_rounds"],
            .2 * metrics["warmup_mean_exposure"] + .8 * metrics["exposure_postwarm_all_rounds"],
        )
        self.assertEqual(result["evaluation_window"]["evaluation_rounds"], 32)

    def test_session_initial_and_final_verified_coverage_are_distinct(self):
        metrics = self.run_fixed("session_act")["metrics"]
        self.assertEqual(metrics["initial_calibrated_coverage_pct"], 0.)
        self.assertEqual(metrics["final_served_coverage_pct"], 100.)
        self.assertEqual(metrics["coverage_pct"], 0.)  # documented legacy alias
        self.assertEqual(metrics["total_exposure_all_rounds"], 3.)
        self.assertEqual(metrics["initial_slate_size"], 2.)

    def test_hidden_label_mutation_does_not_change_observable_statistics(self):
        base = self.run_fixed()
        mutator = lambda c, w, exposed: (np.where(exposed, c, 1-c), np.where(exposed, w, 1-w))
        changed = self.run_fixed(unexposed_mutator=mutator)
        self.assertEqual(base["per_group_observed_stats"], changed["per_group_observed_stats"])

    def test_monte_carlo_tail_estimates_never_report_zero(self):
        a = {"user_clusters": {0: [(1., 1., 1., 1., 0)]}, "user_clusters_all_exp": {0: [1.]}}
        b = {"user_clusters": {0: [(0., 2., 2., 0., 0)]}, "user_clusters_all_exp": {0: [2.]}}
        res = v5.compute_paired_bootstrap_v5({"HonestSlate-V5": [a], "other": [b]}, n_boot=20)
        pair = res["paired_diff_vs_ref"]["other"]
        for metric in ("wg", "exp_act", "exp_all", "ndcg10"):
            self.assertEqual(pair[f"p_boot_{metric}_raw"], 0.)
            self.assertAlmostEqual(pair[f"p_boot_{metric}_mc"], 2/21)


if __name__ == "__main__":
    unittest.main()
