#!/usr/bin/env python3
"""Run fixed-configuration audit evaluations with content-addressed checkpoints.

This runner never selects a configuration using evaluation results. Previously
inspected holdouts and prospective synthetic confirmation are separate cohorts.
Run summarize_v53_results.py after this command to produce comparisons.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
METHODS = ("HonestSlate-V5", "Group-Direct-Watch-ACI", "DualHead-Group-ACI", "Group-Watch-ACI")
ALLOWED_METHODS = METHODS + ("Top-5", "Thompson-Top-5", "Serve-All-24", "Click-ACI", "Watch-ACI",
                            "Direct-Watch-ACI", "AgACI", "Group-MVP", "HonestSlate-V4-Repaired")
PRIMARY_TASKS = ("kuairec_holdout", "mind_holdout", "ml-1m_holdout", "jester_holdout",
                 "synthetic_sudden_holdout", "synthetic_gradual_holdout", "synthetic_recurring_holdout")
SPECS = {
    "kuairec": ("kuairec", "holdout", "sudden"),
    "mind": ("mind", "holdout", "sudden"),
    "ml-1m": ("ml-1m", "holdout", "sudden"),
    "jester": ("jester", "holdout", "sudden"),
    **{f"synthetic-{m}": ("synthetic", "holdout", m) for m in ("sudden", "gradual", "recurring")},
    **{d: (d, "dev", "sudden") for d in ("lastfm", "amazon-games", "amazon-music")},
}
INPUTS = {
    "kuairec": ("kuairec/small_matrix.csv",),
    "mind": ("MINDsmall_train/news.tsv", "MINDsmall_train/behaviors.tsv"),
    "ml-1m": ("ml-1m/ratings.dat", "ml-1m/users.dat"),
    "jester": ("jester/jester-data-1.xls",),
    "lastfm": ("lastfm/user_artists.dat", "lastfm/user_taggedartists-timestamps.dat"),
    "amazon-games": ("amazon/Video_Games.csv.gz",),
    "amazon-music": ("amazon/Musical_Instruments.csv.gz",),
    "synthetic": (),
}
FROZEN_CONFIG = {
    "use_eb_pooling": True, "use_stratified_probes": True, "use_dual_head": True,
    "n_prior_eb": 36.0, "c_lcb_eb": 0.22, "bar_eps_explore": 0.06,
    "equalize_lr_tuning": True, "collect_user_clusters": True,
}


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    return value


def canonical_hash(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    paths = sorted((REPO / "src").glob("*.py")) + [Path(__file__).resolve()]
    return {str(p.relative_to(REPO)): file_hash(p) for p in paths}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    payload = json.dumps(jsonable(value), sort_keys=True, indent=2, allow_nan=False).encode()
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    tmp.write_bytes(payload)
    tmp.replace(path)


def read_json(path):
    path = Path(path)
    content = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return json.loads(content)


def task_id(dataset, split, drift_mode):
    if dataset == "synthetic":
        return f"synthetic_{drift_mode}_{split}"
    return f"{dataset}_{'exploratory' if split == 'dev' else split}"


def normalize_list(values):
    return [v for part in values for v in part.split(",") if v]


def execute_run(job):
    """A cache hit requires matching source, data, runtime, and run configuration."""
    path = Path(job["checkpoint_path"])
    if path.exists():
        cached = read_json(path)
        if cached.get("identity_sha256") == job["identity_sha256"] and cached.get("status") == "completed":
            return {"run_key": job["run_key"], "status": "completed", "cached": True}
    sys.path.insert(0, str(REPO / "src"))
    import honestslate_v5_jksu as core
    started = time.perf_counter()
    try:
        if source_hashes() != job["identity"]["source_sha256"]:
            raise RuntimeError("Source changed after the evaluation plan was frozen; restart to create a new plan.")
        spec = job["identity"]["run"]
        prep = core.prepare_dataset_v5(spec["dataset"], Path(job["data_dir"]), seed=spec["seed"],
                                       split=spec["split"], drift_mode=spec["drift_mode"])
        internal_method = "HonestSlate-V4" if spec["method"] == "HonestSlate-V4-Repaired" else spec["method"]
        result = core.run_v5_method(internal_method, prep, backbone_name=spec["backbone"], seed=spec["seed"],
                                    target_alpha=spec["alpha"], feedback_mode=spec["feedback_mode"],
                                    **job["identity"]["configuration"])
        certificate = {"status": "not_applicable", "reason": "Observable DR certificate applies only to eligible Bandit-DR methods."}
        if spec["feedback_mode"] == "bandit_dr" and internal_method in core.ADAPTIVE_BANDIT_METHODS:
            from honestslate_v53_certificates import certify_run_coverage
            certificate = certify_run_coverage(
                result, horizon_cap=len(prep.steps) - int(0.20 * len(prep.steps)),
                audited_groups=tuple(range(8)), confidence=0.95,
            )
        if source_hashes() != job["identity"]["source_sha256"]:
            raise RuntimeError("Source changed during execution; this result was not cached as valid.")
        record = {
            "status": "completed", "identity_sha256": job["identity_sha256"], "identity": job["identity"],
            "provenance": "fresh_execution", "elapsed_seconds": time.perf_counter() - started,
            "dataset_metadata": {"n_steps": len(prep.steps), "n_users": prep.n_users, "n_items": prep.n_items,
                                 "temporal_bounds": prep.temporal_bounds,
                                 "split": prep.split, "underlying_generator_seed": spec["seed"] + 1000 if spec["dataset"] == "synthetic" and spec["split"] == "holdout" else None},
            "result": result, "coverage_certificate": certificate,
        }
        atomic_json(path, record)
        return {"run_key": job["run_key"], "status": "completed", "cached": False,
                "elapsed_seconds": record["elapsed_seconds"]}
    except Exception as exc:
        return {"run_key": job["run_key"], "status": "pending", "error": repr(exc),
                "traceback": traceback.format_exc()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=list(SPECS)[:7])
    parser.add_argument("--seeds", nargs="+", default=[str(s) for s in range(42, 47)])
    parser.add_argument("--backbones", nargs="+", default=["mf"])
    parser.add_argument("--feedback-modes", nargs="+", default=["bandit_dr", "session_act"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--alphas", nargs="+", default=["0.10"], help="A fixed, declared grid; never used for configuration selection.")
    parser.add_argument("--cohort", choices=["audit_rerun", "fresh_synthetic_confirmation"], default="audit_rerun")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    datasets = normalize_list(args.datasets)
    if "synthetic" in datasets:
        datasets = [d for d in datasets if d != "synthetic"] + [f"synthetic-{m}" for m in ("sudden", "gradual", "recurring")]
    datasets = list(dict.fromkeys(datasets))
    unknown = set(datasets) - SPECS.keys()
    if unknown:
        parser.error(f"Unknown datasets: {sorted(unknown)}")
    seeds = sorted(set(map(int, normalize_list(args.seeds))))
    backbones = normalize_list(args.backbones)
    feedbacks = normalize_list(args.feedback_modes)
    methods = normalize_list(args.methods)
    alphas = sorted(set(map(float, normalize_list(args.alphas))))
    if not set(backbones) <= {"mf", "seq_attn", "lightgcn"} or not set(feedbacks) <= {"bandit_dr", "session_act"}:
        parser.error("Unsupported backbone or feedback mode")
    if methods == ["all"]:
        methods = list(ALLOWED_METHODS)
    if not set(methods) <= set(ALLOWED_METHODS) or any(not 0 < a < 1 for a in alphas):
        parser.error("Unsupported method or alpha")
    if args.cohort == "fresh_synthetic_confirmation" and (any(not d.startswith("synthetic-") for d in datasets) or set(seeds) & set(range(42, 47))):
        parser.error("Fresh confirmation requires synthetic tasks and a disjoint declared seed cohort.")
    args.out_dir = args.out_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    sources = source_hashes()
    runtime = {"python": platform.python_version(), **{p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas")}}
    data_hashes = {}
    missing = {}
    for d in datasets:
        ds = SPECS[d][0]
        data_hashes[ds] = {}
        for rel in INPUTS[ds]:
            path = args.data_dir / rel
            if not path.is_file():
                missing.setdefault(ds, []).append(rel)
            else:
                data_hashes[ds][rel] = file_hash(path)
    jobs = []
    for d in datasets:
        ds, split, drift = SPECS[d]
        for backbone in backbones:
            for fb in feedbacks:
                for alpha in alphas:
                    for seed in seeds:
                        for method in methods:
                            spec = {"task_id": task_id(ds, split, drift), "dataset": ds, "split": split,
                                    "drift_mode": drift, "backbone": backbone, "feedback_mode": fb,
                                    "alpha": alpha, "seed": seed, "method": method}
                            config = dict(FROZEN_CONFIG)
                            if method in {"Top-5", "Thompson-Top-5", "Serve-All-24", "Click-ACI"}:
                                config["bar_eps_explore"] = 0.0
                            if method == "HonestSlate-V4-Repaired":
                                config.update(use_eb_pooling=False, use_stratified_probes=False, use_dual_head=False)
                            identity = {"run": spec, "configuration": config, "source_sha256": sources,
                                        "data_sha256": data_hashes[ds], "runtime": runtime, "cohort": args.cohort}
                            digest = canonical_hash(identity)
                            jobs.append({"run_key": digest, "identity_sha256": digest, "identity": identity,
                                         "data_dir": str(args.data_dir),
                                         "checkpoint_path": str(args.out_dir / "runs" / f"{digest}.json.gz"),
                                         "status": "pending", **({"missing_inputs": missing[ds]} if ds in missing else {})})
    plan = {"schema_version": 1, "cohort": args.cohort,
            "interpretation": "Re-evaluation of previously inspected holdouts; not new untouched confirmation." if args.cohort == "audit_rerun" else "Prospectively declared synthetic seed cohort; independent simulated realizations, not new real-world data.",
            "out_dir": str(args.out_dir), "data_dir": str(args.data_dir), "seeds": seeds,
            "datasets": datasets, "backbones": backbones, "feedback_modes": feedbacks, "methods": methods,
            "alphas": alphas, "selection": "Fixed prior configuration; no tuning on evaluation outcomes.",
            "primary_tasks": list(PRIMARY_TASKS), "jobs": jobs}
    plan_digest = canonical_hash({k: v for k, v in plan.items() if k != "jobs"} | {"job_keys": [j["run_key"] for j in jobs]})
    plan["plan_sha256"] = plan_digest
    plan_path = args.out_dir / "plans" / f"{plan_digest}.json"
    atomic_json(plan_path, plan)
    atomic_json(args.out_dir / "manifest.json", plan)
    runnable = [j for j in jobs if "missing_inputs" not in j]
    by_key = {j["run_key"]: j for j in jobs}
    print(f"Frozen plan {plan_digest[:12]}: {len(runnable)}/{len(jobs)} runnable; cohort={args.cohort}", flush=True)
    if args.workers == 1:
        iterator = map(execute_run, runnable)
        executor = None
    else:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers))
        iterator = (f.result() for f in concurrent.futures.as_completed([executor.submit(execute_run, j) for j in runnable]))
    try:
        for status in iterator:
            by_key[status["run_key"]].update(status)
            spec = by_key[status["run_key"]]["identity"]["run"]
            print(json.dumps({**spec, **status}), flush=True)
            atomic_json(plan_path, plan)
            atomic_json(args.out_dir / "manifest.json", plan)
    finally:
        if executor:
            executor.shutdown()
    completed = sum(j["status"] == "completed" for j in jobs)
    print(f"Completed {completed}/{len(jobs)}; pending {len(jobs)-completed}. Manifest: {plan_path}", flush=True)
    return 0 if completed == len(jobs) else 2


if __name__ == "__main__":
    raise SystemExit(main())
