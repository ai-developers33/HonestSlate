#!/usr/bin/env python3
"""Summarize fresh checkpoints, with explicit denominators and declared families.

Bootstrap intervals are marginal, fixed-trajectory user-cluster intervals. They
are not simultaneous coverage guarantees or exact finite-sample certificates.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

from run_v53_evaluation import REPO, PRIMARY_TASKS, atomic_json, file_hash, read_json

COMPARATORS = ("Group-Direct-Watch-ACI", "DualHead-Group-ACI")


def holm_adjust(p_values, family_members=None):
    """Missing predeclared tests remain in the family with conservative p=1."""
    members = list(family_members if family_members is not None else p_values)
    ordered = sorted(((k, float(p_values.get(k, 1.0))) for k in members), key=lambda x: x[1])
    result, running = {}, 0.0
    for i, (key, p) in enumerate(ordered):
        if not 0 <= p <= 1 or not math.isfinite(p):
            raise ValueError(f"Invalid p-value for {key}: {p}")
        running = max(running, min(1.0, (len(ordered)-i) * p))
        result[key] = running
    return result


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def legacy_reporting_corrections(repo=REPO):
    """Read historical outputs; correct labels/families without rerunning them."""
    main = read_json(Path(repo) / "results_v5_jksu/main_eval/v5_main_evaluation_summary.json")
    raw = {t: main["tasks"][t]["regimes"]["bandit_dr"]["bootstrap"]["paired_diff_vs_ref"]["Group-Direct-Watch-ACI"]["p_boot_wg_raw"]
           for t in PRIMARY_TASKS}
    five = list(main["holm_bonferroni_families"]["F1_Confirmatory_Holdout_5_vs_GroupDirect_WG"]["raw_p"])
    matched = read_json(Path(repo) / "results_v5_jksu/main_eval/v5_pareto_backbones_rerun_summary.json")["pareto_matched_coverage"]
    table = []
    for task, target in (("kuairec_holdout", "90pct"), ("kuairec_holdout", "85pct"),
                         ("mind_holdout", "85pct"), ("ml-1m_holdout", "85pct"), ("jester_dev", "90pct")):
        entry = {"task_id": task, "target": target, "evidence": "saved_historical_not_rerun"}
        for denominator in ("actionable", "all_round"):
            item = matched[f"pareto_{task}"][f"worst_group_matched_{denominator}_exp"][target]
            entry[denominator] = {
                "exposure_denominator": item["exposure_denominator"],
                "point_cost": item["interpolated_exposure"],
                "outside_measured_grid_bootstrap_pct": item["unattainable_bootstrap_replicates_pct"],
                "historically_reported_interval_not_validated": item["unconditional_manski_delta_v5_minus_gd_ci95"],
                "interval_status": "Historical bootstrap sensitivity output; exact/assumption-free confidence claim withdrawn.",
            }
        table.append(entry)
    return {"evidence": "saved_historical_not_rerun", "raw_bootstrap_p": raw,
            "holm_original_five_family": holm_adjust(raw, five),
            "holm_seven_holdout_family": holm_adjust(raw, PRIMARY_TASKS),
            "table8_denominator_corrections": table,
            "interpretation": "Original main means are unchanged. Raw p-values were mislabeled Holm-adjusted; Table 8 used actionable exposure under an all-round header."}


def mc_pvalue(boot, metric, n_boot):
    key = f"p_boot_{metric}_mc"
    if key in boot:
        return float(boot[key]), "finite_Monte_Carlo_corrected_two_sided_tail"
    # Legacy core compatibility: preserve its rounded tail estimate, but never
    # report zero as an exact p-value. The lower floor is explicitly disclosed.
    raw = float(boot[f"p_boot_{metric}_raw"])
    return max(raw, min(1.0, 2.0 / (n_boot + 1))), "legacy_rounded_tail_with_Monte_Carlo_resolution_floor"


def resolve_checkpoint(job, plan, manifest_path=None):
    """Prefer packaged checkpoints beside a relocated manifest, preserving it.

    Both results/manifest.json and results/plans/<hash>.json are supported.
    Absolute original paths remain a fallback for a separately copied manifest.
    Checkpoint identity verification still occurs after reading the selected file.
    """
    original = Path(job["checkpoint_path"])
    if manifest_path is not None:
        parent = Path(manifest_path).resolve().parent
        roots = [parent.parent, parent] if parent.name == "plans" else [parent]
        relative = None
        original_root = plan.get("out_dir")
        if original_root:
            try:
                relative = original.relative_to(Path(original_root))
            except ValueError:
                pass
        if relative is None and not original.is_absolute() and ".." not in original.parts:
            relative = original
        for root in roots:
            candidates = ([root / relative] if relative is not None else []) + [root / "runs" / original.name]
            for candidate in candidates:
                if candidate.is_file():
                    return candidate
    return original


def study_provenance(plan, study_protocol=None, study_label=None, manifest_path=None):
    """Validate prospective cohort identity before opening outcome checkpoints."""
    provenance = {
        "cohort": plan["cohort"], "interpretation": plan["interpretation"],
        "plan_sha256": plan["plan_sha256"], "learner_seeds": list(plan["seeds"]),
        "alphas": list(plan["alphas"]),
        "study_label": study_label or plan["cohort"], "study_protocol_sha256": None,
        "planning_status": "No separate study protocol supplied; see evaluation-plan interpretation.",
    }
    if study_protocol is None:
        return provenance
    path = Path(study_protocol)
    protocol = read_json(path)
    declared = protocol.get("learner_seeds")
    if not isinstance(declared, list) or not declared or any(not isinstance(s, int) or isinstance(s, bool) for s in declared):
        raise ValueError("Study protocol must declare a nonempty integer learner_seeds list")
    if len(set(declared)) != len(declared) or sorted(declared) != sorted(plan["seeds"]):
        raise ValueError("Study protocol learner_seeds do not exactly match the evaluation plan")
    if "generator_seeds" in protocol and plan["cohort"] == "fresh_synthetic_confirmation":
        if sorted(protocol["generator_seeds"]) != sorted(s + 1000 for s in declared):
            raise ValueError("Study protocol generator_seeds do not match the declared holdout seed offset")
    total = protocol.get("total_method_runs")
    if total is not None and total != len(plan["jobs"]):
        raise ValueError("Study protocol total_method_runs does not match the evaluation plan")
    # A fixed-size follow-up explicitly forbids interim aggregate inspection.
    # Check status and file existence before reading any result values.
    rule = str(protocol.get("analysis_rule", "")).lower()
    if "until all" in rule and any(j.get("status") != "completed" or not resolve_checkpoint(j, plan, manifest_path).is_file() for j in plan["jobs"]):
        raise ValueError("Study protocol forbids interim summaries: all declared runs must complete first")
    provenance.update({
        "study_label": study_label or str(protocol.get("study", plan["cohort"])),
        "study_protocol_sha256": file_hash(path), "study_protocol_path": str(path.resolve()),
        "study_protocol": protocol,
        "planning_status": str(protocol.get("planning_status", "Not specified in the supplied protocol.")),
    })
    return provenance


def matched_coverage_rows(curve_groups, declared_alphas, n_boot, core, study_label):
    """Export descriptive measured-grid matching for both coverage estimands.

    Historical extrapolation/identification intervals from the helper are
    deliberately excluded. All-round exposure here means post-warmup rounds.
    """
    matched = []
    if len(declared_alphas) <= 1:
        return matched
    for (task, backbone, fb), method_curves in curve_groups.items():
        curves = {m: vals for m, vals in method_curves.items() if set(vals) == set(declared_alphas)}
        if not curves:
            continue
        for use_worst_group in (True, False):
            for target in (85.0, 90.0):
                for all_rounds in (False, True):
                    res = core.compute_matched_coverage_curve_v5(
                        curves, target, use_worst_group=use_worst_group,
                        use_all_round_exposure=all_rounds, n_boot=n_boot,
                    )
                    keep = ("target_cov", "metric", "exposure_denominator", "achieved_range", "curve_monotone_in_alpha",
                            "curve_points", "interpolated_exposure", "unattainable_bootstrap_replicates_pct", "delta_v5_minus_gd")
                    matched.append({"task_id": task, "backbone": backbone, "feedback_mode": fb,
                                    "study_label": study_label, "evaluation_window": "postwarm",
                                    **{k: res[k] for k in keep}, "evidence": "fresh_execution",
                                    "interpretation": "Descriptive interpolation only within measured grid. Outside-grid frequency is reported; no extrapolated exposure bounds or exact confidence claim."})
    return matched


def summarize(manifest_path, out_dir=None, n_boot=1000, study_protocol=None, study_label=None):
    plan = read_json(manifest_path)
    provenance = study_provenance(plan, study_protocol, study_label, manifest_path)
    provenance["manifest_path"] = str(Path(manifest_path).resolve())
    provenance["original_manifest_out_dir"] = plan.get("out_dir")
    provenance["checkpoint_resolution_policy"] = "Prefer runs beside the current manifest (or its plans parent), then original recorded paths; verify checkpoint identity. Original manifest paths are preserved."
    out = Path(out_dir or Path(manifest_path).parent)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO / "src"))
    import honestslate_v5_jksu as core
    per_seed, pending, grouped, records = [], [], defaultdict(dict), []
    for job in plan["jobs"]:
        path = resolve_checkpoint(job, plan, manifest_path)
        if not path.exists():
            pending.append({"run": job["identity"]["run"], "reason": job.get("error", job.get("missing_inputs", "not executed"))})
            continue
        record = read_json(path)
        if record.get("identity_sha256") != job["identity_sha256"] or record.get("status") != "completed":
            pending.append({"run": job["identity"]["run"], "reason": "checkpoint identity or completion mismatch"})
            continue
        spec = record["identity"]["run"]
        result = record["result"]
        records.append(record)
        metrics = {k: v for k, v in result["metrics"].items() if isinstance(v, (int, float)) and math.isfinite(v)}
        per_seed.append({**spec, "cohort": plan["cohort"], "study_label": provenance["study_label"], "evidence": "fresh_execution",
                         "checkpoint_sha256_identity": record["identity_sha256"],
                         "checkpoint_path_original": job["checkpoint_path"], "checkpoint_path_resolved": str(path.resolve()), **metrics})
        key = (spec["task_id"], spec["backbone"], spec["feedback_mode"], spec["alpha"])
        grouped[key].setdefault(spec["method"], {})[spec["seed"]] = result
    point_estimates, point_flat, comparisons, bootstrap_detail = [], [], [], []
    expected_seeds = set(plan["seeds"])
    point_by_group = {}
    for key, method_runs in sorted(grouped.items()):
        task, backbone, fb, alpha = key
        common = {"task_id": task, "backbone": backbone, "feedback_mode": fb, "alpha": alpha, "study_label": provenance["study_label"]}
        point_by_group[key] = {}
        for method, by_seed in method_runs.items():
            metrics = {}
            numeric_keys = set.intersection(*(set(r["metrics"]) for r in by_seed.values()))
            for metric in sorted(numeric_keys):
                vals = [r["metrics"][metric] for r in by_seed.values()]
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
                    continue
                metrics[metric] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else None}
            point_by_group[key][method] = metrics
            row = {**common, "method": method, "n_seeds": len(by_seed), "seeds": sorted(by_seed),
                   "complete_seed_cohort": set(by_seed) == expected_seeds, "evidence": "fresh_execution", "metrics": metrics}
            point_estimates.append(row)
            point_flat.append({**common, "method": method, "n_seeds": len(by_seed), "complete_seed_cohort": row["complete_seed_cohort"],
                               "evidence": "fresh_execution", **{f"{k}_{suffix}": val[suffix] for k, val in metrics.items() for suffix in ("mean", "sd")}})
        complete = {m: [by_seed[s] for s in sorted(expected_seeds)] for m, by_seed in method_runs.items() if set(by_seed) == expected_seeds}
        if "HonestSlate-V5" not in complete or len(complete) < 2:
            continue
        boot = core.compute_paired_bootstrap_v5(complete, is_synthetic=task.startswith("synthetic_"),
                                               ref_method="HonestSlate-V5", n_boot=n_boot, seed=202611)
        bootstrap_detail.append({**common, "uncertainty_scope": "Fixed-trajectory paired user-cluster bootstrap; synthetic additionally resamples seeds. Marginal intervals, not simultaneous bounds.", **boot})
        for comparator, pair in boot["paired_diff_vs_ref"].items():
            point_diff = {metric: point_by_group[key]["HonestSlate-V5"][metric]["mean"] - point_by_group[key][comparator][metric]["mean"]
                          for metric in point_by_group[key]["HonestSlate-V5"].keys() & point_by_group[key][comparator].keys()}
            row = {**common, "reference": "HonestSlate-V5", "comparator": comparator,
                   "point_differences": point_diff, "bootstrap": pair, "evidence": "fresh_execution",
                   "n_boot": n_boot, "interval_scope": "marginal_95_percent_fixed_trajectory_bootstrap"}
            for metric in ("wg", "exp_act", "exp_all", "ndcg10"):
                row[f"p_{metric}_raw_empirical_tail"] = pair[f"p_boot_{metric}_raw"]
                row[f"p_{metric}_raw"], row["p_value_method"] = mc_pvalue(pair, metric, n_boot)
            comparisons.append(row)
    families = []
    members = tuple(t for t in PRIMARY_TASKS if t.startswith("synthetic_")) if plan["cohort"] == "fresh_synthetic_confirmation" else PRIMARY_TASKS
    # Families are separate by comparator, outcome, feedback regime, and backbone.
    # Only nominal-alpha MF Bandit-DR WG is primary; other families are secondary.
    family_groups = defaultdict(list)
    for row in comparisons:
        if abs(row["alpha"] - 0.10) < 1e-12 and row["comparator"] in COMPARATORS and row["task_id"] in members:
            family_groups[(row["backbone"], row["feedback_mode"], row["comparator"])].append(row)
    for (backbone, fb, comparator), rows in family_groups.items():
        for metric in ("wg", "exp_act", "exp_all", "ndcg10"):
            pvals = {r["task_id"]: r[f"p_{metric}_raw"] for r in rows}
            adjusted = holm_adjust(pvals, members)
            complete = set(pvals) == set(members)
            family_id = f"{provenance['study_label']}:{backbone}:{fb}:{comparator}:{metric}"
            families.append({"family_id": family_id, "family_size": len(members), "members": list(members),
                             "complete": complete, "scope": "primary" if backbone == "mf" and fb == "bandit_dr" and metric == "wg" else "secondary",
                             "observed_raw_p": pvals, "holm_p": adjusted,
                             "missing_policy": "Unobserved predeclared family members count with p=1; no complete-family claim until all finish."})
            for row in rows:
                row[f"p_{metric}_holm"] = adjusted[row["task_id"]]
                row[f"{metric}_family_id"] = family_id
                row["family_complete"] = complete
                row[f"{metric}_holm_significant"] = bool(complete and adjusted[row["task_id"]] < 0.05)
    flat_comparisons = []
    for r in comparisons:
        flat_comparisons.append({**{k: v for k, v in r.items() if not isinstance(v, dict)},
                                 **{f"delta_{k}": v for k, v in r["point_differences"].items()},
                                 **{k: json.dumps(v) if isinstance(v, list) else v for k, v in r["bootstrap"].items()}})
    historical_path = REPO / "results_v5_jksu/main_eval/v5_all_per_seed_metrics.csv"
    with historical_path.open() as stream:
        historical = {(r["task_id"], r["feedback_mode"], r["method"], int(r["seed"])): r for r in csv.DictReader(stream)}
    before_after = []
    for row in per_seed:
        old = historical.get((row["task_id"], row["feedback_mode"], row["method"], row["seed"]))
        if row["backbone"] != "mf" or row["alpha"] != 0.10 or not old:
            continue
        for metric in ("coverage_pct", "worst_group_pct", "total_exposure_actionable", "total_exposure_all_rounds", "ndcg10"):
            before_after.append({"task_id": row["task_id"], "feedback_mode": row["feedback_mode"], "method": row["method"],
                                 "seed": row["seed"], "metric": metric, "historical_saved": float(old[metric]),
                                 "fresh_recomputed": row[metric], "difference": row[metric] - float(old[metric]),
                                 "before_evidence": "saved_historical_not_rerun", "after_evidence": "fresh_execution"})
    curve_groups = defaultdict(lambda: defaultdict(dict))
    for (task, backbone, fb, alpha), method_runs in grouped.items():
        for method, by_seed in method_runs.items():
            if set(by_seed) == expected_seeds:
                curve_groups[(task, backbone, fb)][method][alpha] = [by_seed[s] for s in sorted(expected_seeds)]
    matched = matched_coverage_rows(curve_groups, plan["alphas"], n_boot, core, provenance["study_label"])
    certificates = [{**record["identity"]["run"], "study_label": provenance["study_label"], "evidence": "fresh_execution", **record.get("coverage_certificate", {"status": "not_recorded"})} for record in records]
    summary = {"schema_version": 1,
               "provenance": provenance,
               "status": {"completed_runs": len(records), "pending_runs": len(pending)}, "pending": pending,
               "metric_definitions": {"coverage_pct": "Legacy alias; consult core metric_metadata. Initial calibrated and final served coverage are exported separately.",
                                      "total_exposure_all_rounds": "Post-warmup mean exposure including non-actionable rounds; whole-stream exposure is separate.",
                                      "total_exposure_actionable": "Post-warmup mean exposure conditional on actionable rounds.",
                                      "ndcg10": "Post-warmup ranking metric conditional on actionable rounds."},
               "point_estimates": point_estimates, "paired_comparisons": comparisons, "holm_families": families,
               "matched_coverage": matched,
               "coverage_certificates_artifact": str(out / "coverage_certificates.json"),
               "limitations": ["Previously evaluated real-data holdouts remain audit reruns, not newly untouched confirmation.",
                               "Bootstrap intervals condition on recorded adaptive trajectories; they do not rerun learning under every resampled user sequence.",
                               "Intervals are marginal. Holm corrections apply to the explicitly listed separate test families."]}
    atomic_json(out / "summary.json", summary)
    atomic_json(out / "bootstrap_detail.json", bootstrap_detail)
    atomic_json(out / "coverage_certificates.json", certificates)
    atomic_json(out / "legacy_reporting_corrections.json", legacy_reporting_corrections())
    write_csv(out / "per_seed_metrics.csv", per_seed)
    write_csv(out / "point_estimates.csv", point_flat)
    write_csv(out / "paired_comparisons.csv", flat_comparisons)
    write_csv(out / "before_after.csv", before_after)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--study-protocol", type=Path, help="Optional fixed-size study protocol; learner seeds must match the evaluation plan.")
    parser.add_argument("--study-label", help="Distinct study label for separate cohorts; does not pool their results.")
    args = parser.parse_args(argv)
    if args.n_boot < 100:
        parser.error("Use at least 100 replicates; production default is 1000.")
    result = summarize(args.manifest, args.out_dir, args.n_boot, args.study_protocol, args.study_label)
    print(json.dumps(result["status"]))


if __name__ == "__main__":
    main()
