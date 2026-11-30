"""Observable, conservative finite-stream coverage intervals for Bandit-DR.

These intervals estimate the coverage that occurred in the logged evaluation
window.  They do not establish attainment of the nominal coverage target, make
a future-population guarantee, or validate slate-dependent response models.
See paper/appendix_v53_valid_certificates.md for assumptions and proof.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


CERTIFICATE_VERSION = "v5.3-observable-freedman-v1"


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if not math.isfinite(number) or number < 0 or number != int(number):
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(number)


def _finite(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def freedman_count_radius(
    n: int,
    probability_floor: float,
    *,
    horizon_cap: int,
    number_of_groups: int,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Two-sided radius simultaneous over declared groups and visits <= cap.

    The cap, group family and probability floor must be declared before the
    evaluation window, possibly conditional on completed warm-up information.
    A lower bound inferred retrospectively from the observed minimum p is not
    sufficient.  The exact quadratic root in this function inverts Freedman;
    sqrt(2*v*x) + b*x/3 would not be a valid substitute.
    """
    n = _count(n, "n")
    cap = _count(horizon_cap, "horizon_cap")
    groups = _count(number_of_groups, "number_of_groups")
    p = _finite(probability_floor, "probability_floor")
    level = _finite(confidence, "confidence")
    if cap < 1 or groups < 1 or n > cap:
        raise ValueError("Require positive cap and group count, and n <= cap")
    if not 0.0 < p <= 1.0 or not 0.0 < level < 1.0:
        raise ValueError("Require 0 < probability_floor <= 1 and 0 < confidence < 1")
    x = math.log(2.0 * groups * cap / (1.0 - level))
    variance_per_visit = (1.0 - p) / p
    increment_bound = max(1.0, variance_per_visit) if p < 1.0 else 0.0
    budget = n * variance_per_visit
    if n == 0 or p == 1.0:
        radius = 0.0
    else:
        linear = increment_bound * x / 3.0
        radius = linear + math.sqrt(2.0 * budget * x + linear * linear)
    return {
        "radius": radius,
        "log_union_factor": x,
        "increment_bound": increment_bound,
        "variance_budget": budget,
        "variance_per_visit": variance_per_visit,
        "number_of_groups": groups,
        "horizon_cap": cap,
        "confidence": level,
    }


def certify_group_coverage(
    observed: Mapping[str, Any],
    *,
    probability_floor: float,
    horizon_cap: int,
    number_of_groups: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Certify one group's realized coverage using only observable quantities.

    Required keys: M, dr_update_count, sum_Ahat, sum_Hcal, sum_Hserved.
    Optional min_p/max_p validate recorded probes against the predeclared
    floor.  All M rounds must contribute an UNCLIPPED unbiased DR estimate.
    sum_Hserved includes full-pool exploration; sum_Hcal excludes it.
    """
    n = _count(observed["M"], "M")
    updates = _count(observed["dr_update_count"], "dr_update_count")
    h_cal = _count(observed["sum_Hcal"], "sum_Hcal")
    h_served = _count(observed["sum_Hserved"], "sum_Hserved")
    a_hat = _finite(observed["sum_Ahat"], "sum_Ahat")
    if updates != n:
        raise ValueError("Every evaluation round requires a logged unbiased DR estimate")
    if not 0 <= h_cal <= h_served <= n:
        raise ValueError("Require 0 <= sum_Hcal <= sum_Hserved <= M")
    if n == 0 and a_hat != 0.0:
        raise ValueError("An empty group must have a zero DR actionability sum")
    bounds = freedman_count_radius(
        n, probability_floor, horizon_cap=horizon_cap,
        number_of_groups=number_of_groups, confidence=confidence,
    )
    if n:
        low_p = observed.get("min_p")
        high_p = observed.get("max_p")
        if (low_p is None) != (high_p is None):
            raise ValueError("Provide both min_p and max_p, or neither")
        if low_p is not None:
            low_p = _finite(low_p, "min_p")
            high_p = _finite(high_p, "max_p")
            if not 0.0 < low_p <= high_p <= 1.0 or low_p < probability_floor - 1e-12:
                raise ValueError("Logged probabilities violate the declared floor or [0,1]")

    radius = float(bounds["radius"])
    # Round outwards, protecting integer endpoints against float summation.
    tolerance = 1e-9 * max(1.0, abs(a_hat), n)
    lower = max(h_served, math.ceil(a_hat - radius - tolerance))
    upper = min(n, math.floor(a_hat + radius + tolerance))
    fallback = lower > upper
    if fallback:
        # On the concentration event this cannot occur.  Keep a physical,
        # universally valid interval and expose the inconsistency explicitly.
        lower, upper = h_served, n

    if n == 0:
        status = "no_group_visits"
    elif fallback:
        status = "inconsistent_interval_fallback"
    elif upper == 0:
        status = "no_actionable_rounds_on_confidence_event"
    elif lower == 0:
        status = "actionability_may_be_zero"
    else:
        status = "ok"

    def coverage_interval(hits: int) -> list[float] | None:
        if upper == 0:
            return None
        return [hits / upper, min(1.0, hits / max(1, lower))]

    return {
        "certificate_version": CERTIFICATE_VERSION,
        "status": status,
        "estimand": "realized_postwarm_actionable_round_coverage",
        "is_nominal_target_attainment_guarantee": False,
        "intervals_conditional_on_positive_actionability": lower == 0 < upper,
        "M": n,
        "observed_calibrated_hits": h_cal,
        "observed_served_hits": h_served,
        "unclipped_dr_actionability_sum": a_hat,
        "guaranteed_probability_floor": float(probability_floor),
        "actionable_count_interval": [lower, upper],
        "calibrated_coverage_interval": coverage_interval(h_cal),
        "served_coverage_interval": coverage_interval(h_served),
        "concentration": bounds,
        "warning": (
            "DR concentration interval and physical count constraints disagree; "
            "returned universal physical interval. Check assumptions and logs."
            if fallback else None
        ),
    }


def _lookup(mapping: Mapping[Any, Any], key: int | str) -> Any:
    if key in mapping:
        return mapping[key]
    alternate = str(key) if isinstance(key, int) else int(key)
    return mapping[alternate]


def certify_run_coverage(
    run: Mapping[str, Any],
    *,
    horizon_cap: int,
    audited_groups: Sequence[int] = tuple(range(8)),
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Wrap fixed-evaluation-p V5.3 logs; deliberately ignore all oracle fields.

    Caller must supply the PREDECLARED global evaluation cap.  The current
    core fixes group p at warm-up end.  This wrapper checks that the recorded
    min and max p equal that fixed value; use certify_group_coverage directly
    for other predictable policies with an independently guaranteed floor.

    Simultaneity covers the declared groups and their evaluation visit times
    within ONE run.  It does not additionally cover multiple methods, seeds,
    datasets, or subsequently selected algorithm configurations.
    """
    if run.get("feedback_mode") != "bandit_dr":
        raise ValueError("This certificate implements the Bandit-DR feedback contract only")
    groups = tuple(audited_groups)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("audited_groups must be a nonempty predeclared unique group list")
    cap = _count(horizon_cap, "horizon_cap")
    eval_rounds = _count(run["evaluation_window"]["evaluation_rounds"], "evaluation_rounds")
    if eval_rounds > cap:
        raise ValueError("Evaluation exceeds its predeclared horizon cap")
    observed = run["per_group_observed_stats"]
    probabilities = run["p_eval_group"]
    per_group: dict[str, Any] = {}
    for group in groups:
        stats = _lookup(observed, group)["eval"]
        n = _count(stats["M"], "M")
        fixed_p = _finite(_lookup(probabilities, group), "p_eval_group")
        if n:
            for name in ("min_p", "max_p"):
                actual = _finite(stats[name], name)
                if not math.isclose(actual, fixed_p, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError("Evaluation p was not fixed at the declared p_eval_group")
        per_group[str(group)] = certify_group_coverage(
            stats, probability_floor=fixed_p, horizon_cap=cap,
            number_of_groups=len(groups), confidence=confidence,
        )
    if sum(group["M"] for group in per_group.values()) > eval_rounds:
        raise ValueError("Group visit counts exceed evaluation rounds")
    definitely_positive = all(
        row["actionable_count_interval"][0] > 0 for row in per_group.values()
    )
    worst_cal = worst_served = None
    if definitely_positive:
        worst_cal = [min(row["calibrated_coverage_interval"][j] for row in per_group.values())
                     for j in (0, 1)]
        worst_served = [min(row["served_coverage_interval"][j] for row in per_group.values())
                        for j in (0, 1)]
    return {
        "certificate_version": CERTIFICATE_VERSION,
        "confidence": confidence,
        "confidence_scope": "declared_groups_and_visit_times_within_this_run_only",
        "horizon_cap_predeclared": cap,
        "audited_groups_predeclared": list(groups),
        "estimand": "realized_postwarm_actionable_round_coverage",
        "is_nominal_target_attainment_guarantee": False,
        "requires": [
            "Set-invariant per-round potential satisfaction outcomes (SUTVA).",
            "A pre-probe slate and a predictable predictor in [0,1].",
            "An independent Bernoulli full-pool probe with correctly logged probability.",
            "An unclipped unbiased DR actionability estimate on every evaluation round.",
            "Group family, evaluation cap and probability floors fixed before evaluation.",
        ],
        "per_group": per_group,
        "worst_group_calibrated_interval": worst_cal,
        "worst_group_served_interval": worst_served,
        "worst_group_interval_status": (
            "all_audited_groups_have_positive_actionability_on_confidence_event"
            if definitely_positive else
            "not_reported_some_audited_groups_may_have_zero_actionability"
        ),
    }
