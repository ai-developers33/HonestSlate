"""Regression checks for the two V5.2 reporting errors and cache provenance."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from run_v53_evaluation import atomic_json, canonical_hash, file_hash, read_json
from summarize_v53_results import holm_adjust, legacy_reporting_corrections, matched_coverage_rows, mc_pvalue, resolve_checkpoint, study_provenance, summarize


class ReportingRegressions(unittest.TestCase):
    def test_mind_raw_p_is_not_holm_significant(self):
        correction = legacy_reporting_corrections()
        self.assertEqual(correction["raw_bootstrap_p"]["mind_holdout"], 0.026)
        self.assertAlmostEqual(correction["holm_original_five_family"]["mind_holdout"], 0.078)
        self.assertAlmostEqual(correction["holm_seven_holdout_family"]["mind_holdout"], 0.130)
        self.assertEqual(sum(p < 0.05 for p in correction["holm_seven_holdout_family"].values()), 2)

    def test_matched_exposure_denominators_change_inference(self):
        correction = legacy_reporting_corrections()
        table = {(r["task_id"], r["target"]): r for r in correction["table8_denominator_corrections"]}
        for key in (("mind_holdout", "85pct"), ("jester_dev", "90pct")):
            row = table[key]
            self.assertLess(row["actionable"]["historically_reported_interval_not_validated"][1], 0)
            self.assertGreater(row["all_round"]["historically_reported_interval_not_validated"][1], 0)
            self.assertEqual(row["all_round"]["exposure_denominator"], "all_rounds")
        self.assertEqual(table[("mind_holdout", "85pct")]["all_round"]["point_cost"]["HonestSlate-V5"], 13.12)

    def test_missing_family_members_are_not_silently_dropped(self):
        self.assertAlmostEqual(holm_adjust({"observed": 0.026}, ["observed", "b", "c", "d", "e"])["observed"], 0.130)

    def test_configuration_data_and_source_changes_invalidate_identity(self):
        original = {"source_sha256": "s1", "data_sha256": "d1", "configuration": {"alpha": 0.10}}
        for replacement in ({"source_sha256": "s2"}, {"data_sha256": "d2"}, {"configuration": {"alpha": 0.05}}):
            self.assertNotEqual(canonical_hash(original), canonical_hash(original | replacement))

    def test_zero_monte_carlo_tail_is_not_reported_as_exact_zero(self):
        p, method = mc_pvalue({"p_boot_wg_raw": 0.0}, "wg", 1000)
        self.assertGreater(p, 0)
        self.assertIn("resolution_floor", method)
        p, method = mc_pvalue({"p_boot_wg_raw": 0.0, "p_boot_wg_mc": 2 / 1001}, "wg", 1000)
        self.assertAlmostEqual(p, 2 / 1001)

    def test_study_protocol_mismatched_seeds_are_rejected_before_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            atomic_json(path, {"learner_seeds": [30042, 30043], "planning_status": "Declared after pilot"})
            plan = {"cohort": "fresh_synthetic_confirmation", "interpretation": "separate follow-up",
                    "plan_sha256": "p", "seeds": [20042, 20043], "alphas": [0.1], "jobs": []}
            with self.assertRaisesRegex(ValueError, "learner_seeds"):
                study_provenance(plan, path, "followup20")

    def test_study_protocol_hash_and_distinct_label_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            protocol = {"learner_seeds": [30042, 30043], "generator_seeds": [31042, 31043],
                        "planning_status": "Declared after pilot and before follow-up generation"}
            atomic_json(path, protocol)
            plan = {"cohort": "fresh_synthetic_confirmation", "interpretation": "separate follow-up",
                    "plan_sha256": "p", "seeds": [30043, 30042], "alphas": [0.1], "jobs": []}
            provenance = study_provenance(plan, path, "followup20")
            self.assertEqual(provenance["study_label"], "followup20")
            self.assertEqual(provenance["study_protocol_sha256"], file_hash(path))
            self.assertEqual(provenance["planning_status"], protocol["planning_status"])
            self.assertEqual(provenance["study_protocol"], protocol)

    def test_fixed_size_followup_blocks_interim_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol_path = root / "protocol.json"
            atomic_json(protocol_path, {"learner_seeds": [30042], "total_method_runs": 1,
                                       "analysis_rule": "Do not inspect aggregate comparisons until all runs complete."})
            plan = {"cohort": "fresh_synthetic_confirmation", "interpretation": "separate follow-up",
                    "plan_sha256": "p", "seeds": [30042], "alphas": [0.1],
                    "jobs": [{"status": "pending", "checkpoint_path": str(root / "not_read.json.gz")}]}
            with self.assertRaisesRegex(ValueError, "forbids interim"):
                study_provenance(plan, protocol_path, "followup20")

    def test_missing_and_mismatched_checkpoints_remain_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = {"task_id": "mind_holdout", "dataset": "mind", "split": "holdout", "drift_mode": "sudden",
                    "backbone": "mf", "feedback_mode": "bandit_dr", "alpha": 0.10, "method": "HonestSlate-V5", "seed": 42}
            invalid = root / "invalid.json.gz"
            atomic_json(invalid, {"identity_sha256": "old", "status": "completed"})
            jobs = [{"identity": {"run": spec}, "identity_sha256": "new", "checkpoint_path": str(p)}
                    for p in (root / "missing.json.gz", invalid)]
            manifest = root / "manifest.json"
            atomic_json(manifest, {"jobs": jobs, "seeds": [42], "cohort": "audit_rerun", "interpretation": "audit rerun",
                                   "plan_sha256": "test", "alphas": [0.10]})
            output = summarize(manifest, root / "out", n_boot=100)
            self.assertEqual(output["status"], {"completed_runs": 0, "pending_runs": 2})
            self.assertEqual(output["paired_comparisons"], [])
            self.assertEqual(read_json(root / "out/legacy_reporting_corrections.json")["evidence"], "saved_historical_not_rerun")

    def test_relocated_archive_summarizes_without_original_host_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            original, relocated = base / "original_host/results", base / "reviewer_extraction/results"
            spec = {"task_id": "synthetic_sudden_holdout", "dataset": "synthetic", "split": "holdout", "drift_mode": "sudden",
                    "backbone": "mf", "feedback_mode": "bandit_dr", "alpha": 0.10, "method": "HonestSlate-V5", "seed": 42}
            checkpoint = original / "runs/example.json.gz"
            record = {"identity_sha256": "fixture", "status": "completed", "identity": {"run": spec},
                      "result": {"metrics": {"coverage_pct": 90.0, "worst_group_pct": 80.0,
                                             "total_exposure_actionable": 6.0, "total_exposure_all_rounds": 6.5, "ndcg10": 0.6}}}
            atomic_json(checkpoint, record)
            job = {"identity": {"run": spec}, "identity_sha256": "fixture", "checkpoint_path": str(checkpoint), "status": "completed"}
            plan = {"jobs": [job], "out_dir": str(original), "seeds": [42], "cohort": "audit_rerun",
                    "interpretation": "audit rerun", "plan_sha256": "fixture-plan", "alphas": [0.1]}
            atomic_json(original / "manifest.json", plan)
            atomic_json(original / "plans/fixture-plan.json", plan)
            protocol = original / "protocol.json"
            atomic_json(protocol, {"learner_seeds": [42], "total_method_runs": 1,
                                   "analysis_rule": "Do not inspect aggregate comparisons until all runs complete."})
            shutil.copytree(original, relocated)
            shutil.rmtree(original)
            self.assertFalse(checkpoint.exists())
            for manifest in (relocated / "manifest.json", relocated / "plans/fixture-plan.json"):
                self.assertEqual(resolve_checkpoint(job, plan, manifest).resolve(), (relocated / "runs/example.json.gz").resolve())
            output = summarize(relocated / "manifest.json", relocated / "regenerated", n_boot=100,
                               study_protocol=relocated / "protocol.json", study_label="relocation_fixture")
            self.assertEqual(output["status"], {"completed_runs": 1, "pending_runs": 0})
            self.assertEqual(output["provenance"]["original_manifest_out_dir"], str(original))
            self.assertEqual(output["point_estimates"][0]["metrics"]["worst_group_pct"]["mean"], 80.0)
            self.assertEqual(read_json(relocated / "manifest.json")["jobs"][0]["checkpoint_path"], str(checkpoint))

    def test_matched_grid_separates_metrics_and_denominators_without_extrapolation(self):
        sys.path.insert(0, str(REPO / "src"))
        import honestslate_v5_jksu as core

        def run(hits, exposure):
            return {"user_clusters": {u: [(int(t < hits), exposure, exposure, 0.5, u) for t in range(10)] for u in range(8)},
                    "user_clusters_all_exp": {u: [exposure] * 10 + [exposure + 2] * 10 for u in range(8)}}

        curves = {("fixture_holdout", "mf", "bandit_dr"): {
            "HonestSlate-V5": {0.05: [run(9, 10.0)], 0.10: [run(8, 6.0)]},
            "Group-Direct-Watch-ACI": {0.05: [run(8, 9.0)], 0.10: [run(7, 5.0)]},
        }}
        rows = matched_coverage_rows(curves, [0.05, 0.10], 100, core, "fixture_grid")
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["metric"] for r in rows}, {"worst_group_pct", "coverage_pct"})
        for row in rows:
            self.assertIsNone(row["interpolated_exposure"]["Group-Direct-Watch-ACI"])
            self.assertEqual(row["unattainable_bootstrap_replicates_pct"]["Group-Direct-Watch-ACI"], 100.0)
            self.assertFalse(any("ci95" in key or "manski" in key for key in row))
            self.assertEqual(row["evaluation_window"], "postwarm")
            if row["target_cov"] == 85:
                expected = 8.0 if row["exposure_denominator"] == "actionable_rounds" else 9.0
                self.assertAlmostEqual(row["interpolated_exposure"]["HonestSlate-V5"], expected)


if __name__ == "__main__":
    unittest.main()
