#!/usr/bin/env python3
"""HonestSlate audit-corrected evaluation engine (5.3.0-auditfix).

Preserves the existing algorithm and feedback contracts while correcting
learning-rate validation leakage and adding explicit evaluation accounting.
Exact observable probe/DR logs are separated from evaluator-only ground truth.
Session-Act initial coverage is distinguished from final verified-scroll
coverage; startup and whole-stream costs are reported alongside post-warm-up
metrics. Historical bound/Pareto functions remain for compatibility, not as
validated certificates. See the V5.3 theory and reporting modules for current
inferential assumptions and results.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import honestslate_q1 as _hq_bb
import honestslate_v2_audit as v2

CODE_VERSION = "5.3.0-auditfix"

ADAPTIVE_BANDIT_METHODS = {
    "Watch-ACI",
    "Direct-Watch-ACI",
    "AgACI",
    "Group-MVP",
    "Group-Watch-ACI",
    "Group-Direct-Watch-ACI",
    "DualHead-Group-ACI",
    "HonestSlate-V4",
    "HonestSlate-V5",
}

THRESHOLD_METHODS = {
    "Click-ACI",
    "Watch-ACI",
    "Direct-Watch-ACI",
    "AgACI",
    "Group-Watch-ACI",
    "Group-Direct-Watch-ACI",
    "DualHead-Group-ACI",
    "HonestSlate-V4",
    "HonestSlate-V5",
}

LR_CANDIDATE_GRID: Tuple[float, ...] = (0.035, 0.065, 0.095)

_DISCOUNTS_64 = 1.0 / np.log2(np.arange(2, 66, dtype=np.float64))
_CUM_IDCG_64 = np.concatenate([[0.0], np.cumsum(_DISCOUNTS_64)])


@dataclass
class PreparedDatasetV5:
    name: str
    split: str  # "dev", "holdout", or "exploratory"
    steps: List[v2.AuditStep]
    n_users: int
    n_items: int
    catalog_size_raw: int
    warm_click: Any
    warm_sat: Any
    dis0: np.ndarray
    clk0: np.ndarray
    orth_group_names: Dict[int, str]
    untouched_holdout_available: bool
    burn_pairs_click: List[Tuple[int, int]] = field(default_factory=list)
    burn_pairs_sat: List[Tuple[int, int]] = field(default_factory=list)
    temporal_bounds: Dict[str, float] = field(default_factory=dict)


_V51_BASE_CACHE: Dict[str, Any] = {}
_V51_PREP_CACHE: Dict[Tuple[str, str, int, str], PreparedDatasetV5] = {}
_LR_TUNE_CACHE: Dict[Tuple[str, str, int, str], float] = {}


# ============================================================================
# 1. Sealed Physical-Masking Bandit Environment (Eliminating V4 False Negatives)
# ============================================================================

class PhysicalMaskingSlateEnv:
    """
    Sealed bandit interaction environment that:
      1. Exposes ONLY `(user_id, user_group, orth_group, cands, propensities)` to the learner (no `AuditStep` reference).
      2. Holds working copies `work_clicks` and `work_watch` that are PHYSICALLY OVERWRITTEN on unexposed
         indices `~exposed_mask` as soon as `observe_served_slate(served_idx)` is called (so even buggy code
         attempting to inspect the step backing buffer sees mutated hidden outcomes and fails invariance!).
      3. Enforces single-call causality (`observe_served_slate` can be called at most once per round).
    """

    __slots__ = ("user_id", "user_group", "orth_group", "cands", "propensities", "_work_clicks", "_work_watch", "_mutator", "_observed")

    def __init__(
        self,
        user_id: int,
        user_group: int,
        orth_group: int,
        cands: np.ndarray,
        propensities: np.ndarray,
        work_clicks: np.ndarray,
        work_watch: np.ndarray,
        unexposed_mutator: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.user_id = int(user_id)
        self.user_group = int(user_group)
        self.orth_group = int(orth_group)
        self.cands = cands
        self.propensities = propensities
        self._work_clicks = work_clicks
        self._work_watch = work_watch
        self._mutator = unexposed_mutator
        self._observed = False

    def observe_served_slate(self, served_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._observed:
            raise RuntimeError("Causal violation: observe_served_slate called more than once in the same round!")
        self._observed = True
        s_idx = np.asarray(served_idx, dtype=int)
        n_pool = len(self._work_clicks)
        if len(s_idx) > 0 and (s_idx.min() < 0 or s_idx.max() >= n_pool):
            raise IndexError("served_idx out of candidate pool bounds")
        if self._mutator is not None:
            exposed_mask = np.zeros(n_pool, dtype=bool)
            exposed_mask[s_idx] = True
            mc, mw = self._mutator(self._work_clicks.copy(), self._work_watch.copy(), exposed_mask)
            # Physically overwrite backing arrays in place so any direct backing-array read is caught!
            self._work_clicks[:] = mc
            self._work_watch[:] = mw
        obs_c = self._work_clicks[s_idx].copy()
        obs_w = (obs_c * self._work_watch[s_idx]).copy()
        return obs_c, obs_w


# ============================================================================
# 2. Comparable Pre-Stream Burn-In Learning-Rate Tuning (Equal Baseline Parity)
# ============================================================================

def select_prestream_burnin_lr(
    prep: PreparedDatasetV5,
    backbone_name: str,
    seed: int,
    signal_type: str = "click",  # "click" or "sat"
    lr_grid: Sequence[float] = LR_CANDIDATE_GRID,
) -> float:
    """
    Causal pre-stream SGD learning-rate selection strictly on `prep.burn_pairs_click` / `prep.burn_pairs_sat`
    (all recorded BEFORE step 0 of the online stream; zero online exposures consumed!).
    Splits pre-stream interactions 80% train / 20% validation in loader order, takes online SGD updates
    with negative sampling over the 80% prefix, and picks `lr` minimizing held-out 20% Brier loss.
    Loader order is chronological only where event timestamps exist and are
    sorted (e.g. causal MovieLens and KuaiRec); MIND histories and rating-matrix
    burn-in use their deterministic supplied order, not a claimed chronology.
    For `synthetic` (where pre-stream burn_pairs are empty), returns default `0.065` identically for all methods.
    """
    ckey = (prep.name, backbone_name, seed, signal_type)
    if ckey in _LR_TUNE_CACHE:
        return _LR_TUNE_CACHE[ckey]

    pairs = prep.burn_pairs_sat if signal_type == "sat" else prep.burn_pairs_click
    if len(pairs) < 200:
        _LR_TUNE_CACHE[ckey] = 0.065
        return 0.065

    # Subsample at most 4,000 ordered pre-stream pairs for deterministic validation.
    if len(pairs) > 4000:
        stride = max(1, len(pairs) // 4000)
        pairs_sub = pairs[::stride][:4000]
    else:
        pairs_sub = list(pairs)

    cut = int(0.80 * len(pairs_sub))
    tr_pairs = pairs_sub[:cut]
    va_pairs = pairs_sub[cut:]
    # Validation labels must not enter the SVD/graph used to select the learning
    # rate.  The caller's prep.warm_* contains ALL burn-in pairs and is retained
    # solely for the final online learner after selection.
    warm_use = v2.compute_warmstart_and_graph(
        tr_pairs, prep.n_users, prep.n_items, dim=8, seed=seed
    )

    best_lr = 0.065
    best_loss = float("inf")
    for cand_lr in lr_grid:
        bb = _hq_bb.make_backbone(backbone_name, prep.n_users, prep.n_items, seed=seed + 303, warm=warm_use)
        rng = np.random.default_rng(seed + 404)
        # Group into mini-slates of 1 pos + 3 random negatives strictly from pre-stream catalog
        for idx_p in range(0, len(tr_pairs), 4):
            u, pos_i = tr_pairs[idx_p]
            negs = rng.integers(0, prep.n_items, size=3)
            items = np.array([pos_i, int(negs[0]), int(negs[1]), int(negs[2])], dtype=int)
            lbls = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            bb.update(int(u), items, lbls, lr=float(cand_lr))
        losses = []
        for u, pos_i in va_pairs[:400]:
            negs = rng.integers(0, prep.n_items, size=3)
            items = np.array([pos_i, int(negs[0]), int(negs[1]), int(negs[2])], dtype=int)
            lbls = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            preds = 1.0 / (1.0 + np.exp(-bb.logits(int(u), items)))
            losses.append(float(np.mean((preds - lbls) ** 2)))
        m_loss = float(np.mean(losses)) if losses else 1.0
        if m_loss < best_loss - 1e-9:
            best_loss = m_loss
            best_lr = float(cand_lr)

    _LR_TUNE_CACHE[ckey] = best_lr
    return best_lr


# ============================================================================
# 3. Fixed-Cutoff Ranking, Scroll Exposure, Bounds & Vacuity
# ============================================================================

def compute_fixed_cutoff_ndcg(outcomes: np.ndarray, full_ranking_idx: np.ndarray, k: int) -> float:
    k_eff = min(int(k), len(outcomes), len(full_ranking_idx))
    if k_eff <= 0:
        return 0.0
    n_pos = int(np.sum(outcomes > 0.5))
    if n_pos > 0 and k_eff <= 64 and np.all((outcomes == 0.0) | (outcomes == 1.0)):
        idcg = float(_CUM_IDCG_64[min(n_pos, k_eff)])
        dcg = float(np.dot(outcomes[full_ranking_idx[:k_eff]], _DISCOUNTS_64[:k_eff]))
        return dcg / idcg
    ideal_sorted = np.sort(outcomes)[::-1][:k_eff]
    if ideal_sorted[0] <= 0.0:
        return 0.0
    discounts = _DISCOUNTS_64[:k_eff] if k_eff <= 64 else (1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64)))
    dcg = float(np.dot(outcomes[full_ranking_idx[:k_eff]], discounts))
    idcg = float(np.dot(ideal_sorted, discounts))
    return dcg / idcg if idcg > 0.0 else 0.0


def build_induced_full_ranking(displayed_ordered: np.ndarray, candidate_scores: np.ndarray) -> np.ndarray:
    n_pool = len(candidate_scores)
    if len(displayed_ordered) == 0:
        return np.argsort(-candidate_scores)
    if len(displayed_ordered) >= n_pool:
        return np.asarray(displayed_ordered, dtype=int)
    seen = np.zeros(n_pool, dtype=bool)
    seen[displayed_ordered] = True
    rem_order = np.argsort(-candidate_scores)
    tail = rem_order[~seen[rem_order]]
    return np.concatenate([np.asarray(displayed_ordered, dtype=int), tail])


def compute_scroll_verified_exposure(
    cal_idx: np.ndarray,
    full_ranking_idx: np.ndarray,
    watch_sat_priv: np.ndarray,
) -> Tuple[float, bool]:
    k_init = len(cal_idx)
    if k_init > 0 and np.max(watch_sat_priv[cal_idx]) > 0.5:
        return float(k_init), True
    ordered_sat = watch_sat_priv[full_ranking_idx] > 0.5
    pos_locs = np.where(ordered_sat)[0]
    if len(pos_locs) > 0:
        return float(int(pos_locs[0]) + 1), True
    return float(len(watch_sat_priv)), False


def universal_jump_bound(p_t: float) -> float:
    if p_t <= 0.0 or p_t > 1.0:
        raise ValueError(f"Probe probability p_t must lie in (0, 1], got {p_t}")
    return max(1.0, (1.0 - p_t) / p_t)


def classify_bound_vacuity(bound_frac: Optional[float], alpha: float = 0.10) -> str:
    if bound_frac is None or math.isnan(bound_frac):
        return "Undefined (N_g=0)"
    two_sided_vac = max(alpha, 1.0 - alpha)
    both_inside = min(alpha, 1.0 - alpha)
    if bound_frac >= two_sided_vac - 1e-12:
        return "Two-Sided Vacuous"
    if bound_frac >= both_inside - 1e-12:
        return "One-Sided Lower Only (Upper Vacuous)"
    return "Two-Sided Informative"


def compute_group_coverage_bounds_v5(
    M_warm: int,
    M_eval: int,
    N_act: int,
    B_score: float,
    eta0: float,
    alpha: float = 0.10,
    p_eval_g: float = 0.06,
    p_warm: float = 0.35,
    delta: float = 0.05,
    n_groups_simultaneous: int = 8,
    pooling_shift_cap: float = 0.0,
    realized_theta_disp: float = 0.0,
) -> Dict[str, Any]:
    """Historical heuristic only; NOT a validated coverage certificate.

    Retained for old-script compatibility and clearly flagged in every result.
    Use the V5.3 certificate module with exact observable logs instead.
    """
    B_eff = float(B_score + pooling_shift_cap)
    if N_act <= 0:
        return {
            "validity_status": "legacy_unvalidated_not_a_certificate",
            "M_warm": int(M_warm),
            "M_eval": int(M_eval),
            "N_act": 0,
            "B_eff": round(B_eff, 3),
            "p_eval_g": round(float(p_eval_g), 4),
            "undefined_zero_N": True,
            "realized_disp_over_etaN_pct": None,
            "session_act_bound_pct": None,
            "session_act_simultaneous_pct": None,
            "session_vacuity": "Undefined (N_g=0)",
            "bandit_cal_freedman_per_group_pct": None,
            "bandit_served_freedman_per_group_pct": None,
            "bandit_served_freedman_simultaneous_pct": None,
            "bandit_served_hoeffding_per_group_pct": None,
            "bandit_vacuity_per_group": "Undefined (N_g=0)",
            "bandit_vacuity_simultaneous": "Undefined (N_g=0)",
        }

    sess_bound = (2.0 * B_eff + eta0) / (eta0 * N_act)
    realized_term = realized_theta_disp / (eta0 * N_act)
    gamma_cal_g = ((1.0 - alpha) - p_eval_g) / (1.0 - p_eval_g)
    p_min = min(p_warm, p_eval_g)

    def _bandit_for_delta(delta_eff: float) -> Tuple[float, float, float, float, float, float]:
        ln_term = math.log(6.0 / delta_eff)
        W_hoeff = math.sqrt(0.5 * ln_term * ((M_warm / (p_warm ** 2)) + (M_eval / (p_eval_g ** 2))))
        U_hoeff = (1.0 / p_eval_g) * math.sqrt(0.5 * M_eval * ln_term)
        disp_hoeff = (2.0 * B_eff) / (eta0 * N_act) + (1.0 - alpha + gamma_cal_g) / (p_min * N_act) + (2.0 * gamma_cal_g * W_hoeff) / N_act
        cal_hoeff = disp_hoeff + (gamma_cal_g * U_hoeff) / N_act
        P_coupling = math.sqrt(ln_term / (2.0 * N_act))
        served_hoeff = (1.0 - p_eval_g) * cal_hoeff + P_coupling

        V_tot = ((1.0 - p_warm) / p_warm) * M_warm + ((1.0 - p_eval_g) / p_eval_g) * M_eval
        K_tot = max(universal_jump_bound(p_warm), universal_jump_bound(p_eval_g))
        W_freed = math.sqrt(2.0 * V_tot * ln_term) + (2.0 * K_tot * ln_term) / 3.0

        V_eval = ((1.0 - p_eval_g) / p_eval_g) * M_eval
        K_eval = universal_jump_bound(p_eval_g)
        U_freed = math.sqrt(2.0 * V_eval * ln_term) + (2.0 * K_eval * ln_term) / 3.0

        disp_freed = (2.0 * B_eff) / (eta0 * N_act) + (1.0 - alpha + gamma_cal_g) / (p_min * N_act) + (2.0 * gamma_cal_g * W_freed) / N_act
        cal_freed = disp_freed + (gamma_cal_g * U_freed) / N_act
        served_freed = (1.0 - p_eval_g) * cal_freed + P_coupling
        return cal_hoeff, served_hoeff, cal_freed, served_freed, W_freed, U_freed

    cal_h_pg, srv_h_pg, cal_f_pg, srv_f_pg, W_f_pg, U_f_pg = _bandit_for_delta(delta)
    _, _, cal_f_sim, srv_f_sim, _, _ = _bandit_for_delta(delta / max(1, n_groups_simultaneous))

    return {
        "validity_status": "legacy_unvalidated_not_a_certificate",
        "M_warm": int(M_warm),
        "M_eval": int(M_eval),
        "N_act": int(N_act),
        "B_eff": round(B_eff, 3),
        "p_eval_g": round(float(p_eval_g), 4),
        "gamma_cal_g": round(float(gamma_cal_g), 4),
        "undefined_zero_N": False,
        "W_g_delta_freedman": round(float(W_f_pg), 3),
        "U_g_delta_freedman": round(float(U_f_pg), 3),
        "realized_disp_over_etaN_pct": round(100.0 * realized_term, 2),
        "session_act_bound_pct": round(100.0 * sess_bound, 2),
        "session_act_simultaneous_pct": round(100.0 * sess_bound, 2),
        "session_vacuity": classify_bound_vacuity(sess_bound, alpha=alpha),
        "bandit_cal_hoeffding_per_group_pct": round(100.0 * cal_h_pg, 2),
        "bandit_served_hoeffding_per_group_pct": round(100.0 * srv_h_pg, 2),
        "bandit_cal_freedman_per_group_pct": round(100.0 * cal_f_pg, 2),
        "bandit_served_freedman_per_group_pct": round(100.0 * srv_f_pg, 2),
        "bandit_cal_freedman_simultaneous_pct": round(100.0 * cal_f_sim, 2),
        "bandit_served_freedman_simultaneous_pct": round(100.0 * srv_f_sim, 2),
        "bandit_vacuity_per_group": classify_bound_vacuity(srv_f_pg, alpha=alpha),
        "bandit_vacuity_simultaneous": classify_bound_vacuity(srv_f_sim, alpha=alpha),
    }


# ============================================================================
# 4. Globally Causal Dataset Preparation (Strict Wall-Clock Cutoff on ML-1M!)
# ============================================================================

def prepare_dataset_v5(
    dataset: str,
    data_dir: Path,
    seed: int,
    split: str = "dev",
    drift_mode: str = "sudden",
) -> PreparedDatasetV5:
    ckey = (dataset, split, seed, drift_mode)
    if ckey in _V51_PREP_CACHE:
        return _V51_PREP_CACHE[ckey]

    if dataset == "synthetic":
        eff_seed = (seed + 1000) if split == "holdout" else seed
        p2 = v2.build_synthetic_drift_stream(seed=eff_seed, drift_mode=drift_mode)
        res = PreparedDatasetV5(
            name=f"synthetic-{drift_mode}" + ("-holdout" if split == "holdout" else ""),
            split=split,
            steps=p2.steps,
            n_users=p2.n_users,
            n_items=p2.n_items,
            catalog_size_raw=p2.catalog_size_raw,
            warm_click=None,
            warm_sat=None,
            dis0=p2.dis0.copy(),
            clk0=p2.clk0.copy(),
            orth_group_names=p2.orth_group_names,
            untouched_holdout_available=True,
        )
        _V51_PREP_CACHE[ckey] = res
        return res

    # REPAIRED MOVIELENS-1M: Strict Global Wall-Clock Timestamp Cutoff `ts <= quantile(ts, 0.40)`!
    # (`ml-1m-legacy-peruser` retained solely to quantify the exact effect of removing per-user burn-in leakage)
    if dataset in ("ml-1m", "ml-1m-legacy-peruser"):
        is_legacy = (dataset == "ml-1m-legacy-peruser")
        bkey = "ml-1m_legacy_v51" if is_legacy else "ml-1m_causal_global_v51"
        if bkey not in _V51_BASE_CACHE:
            with open(data_dir / "ml-1m" / "ratings.dat", "r", encoding="latin1") as f:
                ml = pd.DataFrame([ln.strip().split("::") for ln in f], columns=["u_raw", "i_raw", "r", "ts"]).astype(int)
            raw_cat = int(ml["i_raw"].nunique())
            u_orth_raw: Dict[int, int] = {}
            with open(data_dir / "ml-1m" / "users.dat", "r", encoding="latin1") as uf:
                for ln in uf:
                    parts = ln.strip().split("::")
                    uid, gen, age = int(parts[0]), parts[1], int(parts[2])
                    if gen == "F":
                        og = 0 if age < 35 else 1
                    else:
                        og = 2 if age < 25 else (3 if age < 35 else (4 if age < 50 else 5))
                    u_orth_raw[uid] = og

            if not is_legacy:
                # STRICT GLOBAL WALL-CLOCK CUTOFF: 100% of burn-in ratings occur at `ts <= t_cut`,
                # and 100% of online stream ratings occur at `ts > t_cut`! Zero cross-user future leakage!
                t_cut = int(ml["ts"].quantile(0.40))
                burn_raw = ml[ml["ts"] <= t_cut].sort_values("ts")
                ucnt = burn_raw["u_raw"].value_counts()
                eligible_u = sorted(ucnt[ucnt >= 15].index)
                burn = burn_raw[burn_raw["u_raw"].isin(eligible_u)].copy()
                burn_items = sorted(burn["i_raw"].unique())
                i_map = {i: idx for idx, i in enumerate(burn_items)}
                u_map = {u: idx for idx, u in enumerate(eligible_u)}
                burn["u"] = burn["u_raw"].map(u_map)
                burn["i"] = burn["i_raw"].map(i_map)

                stream = ml[(ml["ts"] > t_cut) & (ml["u_raw"].isin(u_map)) & (ml["i_raw"].isin(i_map))].copy()
                stream["u"] = stream["u_raw"].map(u_map)
                stream["i"] = stream["i_raw"].map(i_map)
                stream = stream.sort_values("ts")
                max_burn_ts = float(burn["ts"].max())
            else:
                ml = ml.sort_values(["u_raw", "ts"])
                ml["u_seq"] = ml.groupby("u_raw").cumcount()
                eligible_u = sorted(ml.loc[ml["u_seq"] == 74, "u_raw"].unique())
                ml = ml[ml["u_raw"].isin(eligible_u)].copy()
                burn = ml[ml["u_seq"] < 75].copy()
                burn_items = sorted(burn["i_raw"].unique())
                i_map = {i: idx for idx, i in enumerate(burn_items)}
                u_map = {u: idx for idx, u in enumerate(eligible_u)}
                burn["u"] = burn["u_raw"].map(u_map)
                burn["i"] = burn["i_raw"].map(i_map)
                stream = ml[(ml["u_seq"] >= 75) & (ml["i_raw"].isin(i_map))].copy()
                stream["u"] = stream["u_raw"].map(u_map)
                stream["i"] = stream["i_raw"].map(i_map)
                stream = stream.sort_values("ts")
                max_burn_ts = float(burn["ts"].max())

            n_u, n_i = len(u_map), len(i_map)
            burn_pos = burn.groupby("u")["r"].apply(lambda s: float((s >= 4).mean()))
            u_grp = pd.qcut(burn_pos.rank(method="first"), q=8, labels=False).to_dict()
            u_orth = {u_map[ur]: u_orth_raw.get(ur, 0) for ur in eligible_u}

            item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
            cand_w = np.power(item_cnt, 0.75)
            cdf = np.cumsum(cand_w / np.sum(cand_w))
            cdf[-1] = 1.0
            props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)
            burn_seen = burn.groupby("u")["i"].apply(set).to_dict()
            burn_pairs_click = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))
            burn_sat_df = burn[burn["r"] >= 4]
            burn_pairs_sat = list(zip(burn_sat_df["u"].values.astype(int), burn_sat_df["i"].values.astype(int)))

            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            for ii, rv in zip(burn["i"].values, burn["r"].values):
                clk0[ii] += 1.0
                if rv < 4:
                    dis0[ii] += 1.0
            dis0, clk0 = v2.cap_burn_priors(dis0, clk0)
            stream_tuples = list(zip(
                stream["u"].values.astype(int),
                stream["i"].values.astype(int),
                stream["r"].values.astype(float),
                stream["ts"].values.astype(float),
            ))
            _V51_BASE_CACHE[bkey] = (
                stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all,
                burn_seen, burn_pairs_click, burn_pairs_sat, dis0, clk0, max_burn_ts
            )

        (
            stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all,
            burn_seen, burn_pairs_click, burn_pairs_sat, dis0, clk0, max_burn_ts
        ) = _V51_BASE_CACHE[bkey]
        warm_click = v2.compute_warmstart_and_graph(burn_pairs_click, n_u, n_i, dim=8, seed=seed)
        warm_sat = v2.compute_warmstart_and_graph(burn_pairs_sat, n_u, n_i, dim=8, seed=seed)

        rng = np.random.default_rng(seed)
        causal_seen = {u: set(s) for u, s in burn_seen.items()}
        all_steps: List[v2.AuditStep] = []
        step_completion_ts: List[float] = []
        dev_cut = 12000 if is_legacy else 4500
        target_end = (24000 if is_legacy else 9100) if split == "holdout" else dev_cut

        bufs: Dict[int, List[Tuple[int, float, float]]] = {}
        for u, item_id, rating, ts_val in stream_tuples:
            b = bufs.setdefault(u, [])
            b.append((item_id, rating, ts_val))
            if len(b) == 5:
                rated_i = np.array([x[0] for x in b], dtype=int)
                ratings = np.array([x[1] for x in b], dtype=np.float64)
                seen_u = causal_seen.setdefault(u, set())
                unrated: List[int] = []
                used = set(rated_i.tolist())
                for d in np.searchsorted(cdf, rng.random(50)):
                    di = int(d)
                    if di not in seen_u and di not in used:
                        unrated.append(di)
                        used.add(di)
                        if len(unrated) == 19:
                            break
                while len(unrated) < 19:
                    di = int(rng.integers(0, n_i))
                    if di not in seen_u and di not in used:
                        unrated.append(di)
                        used.add(di)
                seen_u.update(rated_i.tolist())
                cands = np.concatenate([rated_i, np.array(unrated, dtype=int)])
                clicks = np.concatenate([np.ones(5), np.zeros(19)])
                watch_sat = np.concatenate([(ratings >= 4.0).astype(np.float64), np.zeros(19)])
                perm = rng.permutation(24)
                cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
                all_steps.append(v2.AuditStep(u, int(u_grp[u]), int(u_orth[u]), cands, props_all[cands], clicks, watch_sat, True))
                # Record min & max timestamp of ratings inside this 5-rating step (note: b[0][2] is earliest rating in step, b[-1][2] is completion ts!)
                step_completion_ts.append(float(b[-1][2]))
                bufs[u] = []
                if len(all_steps) >= target_end:
                    break

        if split == "holdout":
            steps_out = all_steps[dev_cut:]
            ts_slice = step_completion_ts[dev_cut:]
            t_bounds = {
                "max_burn_ts": max_burn_ts,
                "max_dev_completion_ts": float(max(step_completion_ts[:dev_cut])),
                "min_split_completion_ts": float(min(ts_slice)),
                "max_split_completion_ts": float(max(ts_slice)),
            }
        else:
            steps_out = all_steps[:dev_cut]
            ts_slice = step_completion_ts[:dev_cut]
            t_bounds = {
                "max_burn_ts": max_burn_ts,
                "min_split_completion_ts": float(min(ts_slice)),
                "max_split_completion_ts": float(max(ts_slice)),
            }

        orth_names = {0: "Female <35", 1: "Female 35+", 2: "Male <25", 3: "Male 25-34", 4: "Male 35-49", 5: "Male 50+"}
        res = PreparedDatasetV5(
            name=dataset + ("-holdout" if split == "holdout" else ""),
            split=split,
            steps=steps_out,
            n_users=n_u,
            n_items=n_i,
            catalog_size_raw=raw_cat,
            warm_click=warm_click,
            warm_sat=warm_sat,
            dis0=dis0.copy(),
            clk0=clk0.copy(),
            orth_group_names=orth_names,
            untouched_holdout_available=True,
            burn_pairs_click=burn_pairs_click,
            burn_pairs_sat=burn_pairs_sat,
            temporal_bounds=t_bounds,
        )
        _V51_PREP_CACHE[ckey] = res
        return res

    if dataset == "mind":
        bkey = "mind_v51"
        if bkey not in _V51_BASE_CACHE:
            news_df = pd.read_csv(
                data_dir / "MINDsmall_train" / "news.tsv",
                sep="\t",
                names=["nid", "cat", "subcat", "title", "abs", "url", "tent", "aent"],
                quoting=3,
            )
            raw_cat = len(news_df)
            news_cat = dict(zip(news_df["nid"], news_df["cat"].fillna("")))
            abs_len = news_df["abs"].fillna("").str.len()
            bait_title = news_df["title"].fillna("").str.contains(
                r"^\d+\s|\?|!|Worst|Best|Secret|Shock|Royals|Kardashian|Horoscope|Quiz|Deals|Shop\s",
                case=False,
                regex=True,
            )
            light_cat = news_df["cat"].isin(["lifestyle", "entertainment", "tv", "video", "movies", "music", "foodanddrink"])
            is_sub = dict(zip(news_df["nid"], (abs_len >= 130) & (~bait_title) & (~(light_cat & (abs_len < 250)))))

            beh_df = pd.read_csv(
                data_dir / "MINDsmall_train" / "behaviors.tsv",
                sep="\t",
                names=["imp_id", "uid", "time", "hist", "imps"],
            )
            beh_df["ptime"] = pd.to_datetime(beh_df["time"], errors="coerce")
            beh_df = beh_df.sort_values("ptime")
            hist_lens = beh_df["hist"].fillna("").str.split().str.len()
            beh_sub = beh_df[hist_lens >= 15].copy()

            u_map: Dict[str, int] = {}
            i_map: Dict[str, int] = {}
            burn_pairs_click: List[Tuple[int, int]] = []
            burn_pairs_sat: List[Tuple[int, int]] = []
            user_hist_sub_rate: Dict[int, float] = {}
            user_hist_len: Dict[int, int] = {}
            user_top_cats: Dict[int, set] = {}
            item_hist_cnt: Dict[int, int] = {}

            for uid, grp in beh_sub.groupby("uid", sort=False):
                u_idx = u_map.setdefault(str(uid), len(u_map))
                htoks = str(grp["hist"].dropna().iloc[0]).split()
                sub_r = float(np.mean([1.0 if is_sub.get(h, False) else 0.0 for h in htoks]))
                cats = pd.Series([news_cat.get(h, "") for h in htoks if h in news_cat]).value_counts()
                top_c = set(cats.head(4).index)
                user_hist_sub_rate[u_idx] = sub_r
                user_hist_len[u_idx] = len(htoks)
                user_top_cats[u_idx] = top_c
                for h in htoks[-40:]:
                    ii = i_map.setdefault(h, len(i_map))
                    burn_pairs_click.append((u_idx, ii))
                    item_hist_cnt[ii] = item_hist_cnt.get(ii, 0) + 1
                    if is_sub.get(h, False) and ((news_cat.get(h, "") in top_c) if top_c else True):
                        burn_pairs_sat.append((u_idx, ii))

            u_grp = pd.qcut(pd.Series(user_hist_sub_rate).rank(method="first"), q=8, labels=False).to_dict()
            u_orth = pd.qcut(pd.Series(user_hist_len).rank(method="first"), q=4, labels=False).to_dict()

            raw_rows_24k = []
            row_ts_24k = []
            for row in beh_sub.itertuples(index=False):
                if not isinstance(row.imps, str):
                    continue
                toks = row.imps.split()
                if len(toks) < 10:
                    continue
                u_idx = u_map[str(row.uid)]
                pos_toks = [t for t in toks if t.endswith("-1")]
                neg_toks = [t for t in toks if t.endswith("-0")]
                if not pos_toks:
                    continue
                raw_rows_24k.append((u_idx, user_top_cats[u_idx], pos_toks, neg_toks))
                row_ts_24k.append(float(row.ptime.timestamp()))
                if len(raw_rows_24k) >= 24000:
                    break

            i_map_dev = dict(i_map)
            for _, _, pos_toks, neg_toks in raw_rows_24k[:12000]:
                for tok in pos_toks + neg_toks:
                    i_map_dev.setdefault(tok.rsplit("-", 1)[0], len(i_map_dev))
            i_map_hold = dict(i_map_dev)
            for _, _, pos_toks, neg_toks in raw_rows_24k[12000:24000]:
                for tok in pos_toks + neg_toks:
                    i_map_hold.setdefault(tok.rsplit("-", 1)[0], len(i_map_hold))

            _V51_BASE_CACHE[bkey] = (
                raw_rows_24k, row_ts_24k, i_map_dev, i_map_hold, is_sub, news_cat, len(u_map), raw_cat,
                u_grp, u_orth, item_hist_cnt, burn_pairs_click, burn_pairs_sat
            )

        (
            raw_rows_24k, row_ts_24k, i_map_dev, i_map_hold, is_sub, news_cat, n_u, raw_cat,
            u_grp, u_orth, item_hist_cnt, burn_pairs_click, burn_pairs_sat
        ) = _V51_BASE_CACHE[bkey]

        use_hold = (split == "holdout")
        i_map_use = i_map_hold if use_hold else i_map_dev
        rows_use = raw_rows_24k[12000:24000] if use_hold else raw_rows_24k[:12000]
        ts_use = row_ts_24k[12000:24000] if use_hold else row_ts_24k[:12000]
        n_i = len(i_map_use)
        cnt_arr = np.array([item_hist_cnt.get(i, 1) for i in range(n_i)], dtype=np.float64)
        props_all = np.clip(np.sqrt(cnt_arr / max(1.0, float(np.mean(cnt_arr)))) * 0.28, 0.03, 1.0)

        warm_click = v2.compute_warmstart_and_graph(burn_pairs_click, n_u, n_i, dim=8, seed=seed)
        warm_sat = v2.compute_warmstart_and_graph(burn_pairs_sat, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        steps = []
        for u_idx, top_c, pos_toks, neg_toks in rows_use:
            p_keep = pos_toks[:8]
            n_need = max(0, 24 - len(p_keep))
            n_keep = [neg_toks[int(j)] for j in rng.choice(len(neg_toks), size=n_need, replace=False)] if len(neg_toks) > n_need else neg_toks
            cands, clicks, sats = [], [], []
            for tok in p_keep + n_keep:
                nid, lbl = tok.rsplit("-", 1)
                ii = i_map_use[nid]
                clk = float(lbl)
                in_prof = (news_cat.get(nid, "") in top_c) if top_c else True
                sat = clk if (is_sub.get(nid, False) and in_prof) else 0.0
                cands.append(ii)
                clicks.append(clk)
                sats.append(sat)
            perm = rng.permutation(len(cands))
            ca = np.array(cands, dtype=int)[perm]
            steps.append(v2.AuditStep(u_idx, int(u_grp[u_idx]), int(u_orth[u_idx]), ca, props_all[ca], np.array(clicks, dtype=np.float64)[perm], np.array(sats, dtype=np.float64)[perm], True))

        t_bounds = {
            "max_dev_ts": float(max(row_ts_24k[:12000])),
            "min_split_ts": float(min(ts_use)),
            "max_split_ts": float(max(ts_use)),
        }
        orth_names = {0: "Hist-Q1 (15-24)", 1: "Hist-Q2 (25-38)", 2: "Hist-Q3 (39-62)", 3: "Hist-Q4 (63+)"}
        res = PreparedDatasetV5(
            name="mind" + ("-holdout" if use_hold else ""),
            split=split,
            steps=steps,
            n_users=n_u,
            n_items=n_i,
            catalog_size_raw=raw_cat,
            warm_click=warm_click,
            warm_sat=warm_sat,
            dis0=np.zeros(n_i, dtype=np.float64),
            clk0=np.zeros(n_i, dtype=np.float64),
            orth_group_names=orth_names,
            untouched_holdout_available=True,
            burn_pairs_click=burn_pairs_click,
            burn_pairs_sat=burn_pairs_sat,
            temporal_bounds=t_bounds,
        )
        _V51_PREP_CACHE[ckey] = res
        return res

    if dataset == "jester":
        bkey = f"jester_v51_{split}"
        if bkey not in _V51_BASE_CACHE:
            jes = pd.read_excel(data_dir / "jester" / "jester-data-1.xls", header=None)
            mat = jes.iloc[:, 1:].values.astype(np.float64)
            all_full = np.where(np.sum(mat < 90.0, axis=1) == 100)[0]
            sel_users = np.concatenate([all_full[:400], all_full[2400:4400]]) if split == "holdout" else all_full[:2400]
            sub_mat = mat[sel_users]
            n_u, n_i = sub_mat.shape
            burn_mat = sub_mat[:, :28]
            burn_sat_rate = np.mean(burn_mat >= 3.5, axis=1)
            burn_disp_std = np.std(burn_mat, axis=1)
            u_grp = pd.qcut(pd.Series(burn_sat_rate).rank(method="first"), q=8, labels=False).to_dict()
            u_orth = pd.qcut(pd.Series(burn_disp_std).rank(method="first"), q=4, labels=False).to_dict()

            cal_mat = sub_mat[:400, :]
            item_mean_cal = np.mean(cal_mat, axis=0)
            item_std_cal = np.std(cal_mat, axis=0)
            exp_logits = 0.25 * item_mean_cal + 0.45 * item_std_cal
            exp_probs_pool = np.exp(exp_logits[28:] - np.max(exp_logits[28:]))
            exp_probs_pool /= np.sum(exp_probs_pool)
            props_pool = np.clip(exp_probs_pool * 24.0, 0.03, 1.0)

            burn_pairs_click = []
            burn_pairs_sat = []
            for u in range(n_u):
                lim = 100 if u < 400 else 28
                for j in range(lim):
                    if sub_mat[u, j] >= 0.0:
                        burn_pairs_click.append((u, j))
                    if sub_mat[u, j] >= 3.8:
                        burn_pairs_sat.append((u, j))

            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            m_std = float(np.mean(item_std_cal))
            for j in range(n_i):
                rc = cal_mat[:, j]
                cs = rc + 0.95 * (item_std_cal[j] - m_std)
                cl = cs >= 0.5
                sa = cl & (rc >= 3.8)
                clk0[j] = float(np.sum(cl))
                dis0[j] = float(np.sum(cl & (~sa)))
            dis0, clk0 = v2.cap_burn_priors(dis0, clk0)
            _V51_BASE_CACHE[bkey] = (
                sub_mat, n_u, n_i, u_grp, u_orth, item_std_cal, exp_probs_pool, props_pool,
                burn_pairs_click, burn_pairs_sat, dis0, clk0
            )

        (
            sub_mat, n_u, n_i, u_grp, u_orth, item_std_cal, exp_probs_pool, props_pool,
            burn_pairs_click, burn_pairs_sat, dis0, clk0
        ) = _V51_BASE_CACHE[bkey]
        warm_click = v2.compute_warmstart_and_graph(burn_pairs_click, n_u, n_i, dim=8, seed=seed)
        warm_sat = v2.compute_warmstart_and_graph(burn_pairs_sat, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        steps = []
        eval_users = np.arange(400, n_u)
        m_std = float(np.mean(item_std_cal))
        for _ in range(12000):
            u = int(rng.choice(eval_users))
            loc_idx = rng.choice(72, size=24, replace=False, p=exp_probs_pool)
            cands = loc_idx + 28
            r_true = sub_mat[u, cands]
            clicks = ((r_true + 0.95 * (item_std_cal[cands] - m_std)) >= 0.5).astype(np.float64)
            watch_sat = clicks * (r_true >= 3.8).astype(np.float64)
            steps.append(v2.AuditStep(u, int(u_grp[u]), int(u_orth[u]), cands, props_pool[loc_idx], clicks, watch_sat, True))
        orth_names = {0: "Low-Var Raters", 1: "Mod-Low Var", 2: "Mod-High Var", 3: "Polarized Raters"}
        res = PreparedDatasetV5(
            name="jester" + ("-holdout" if split == "holdout" else ""),
            split=split,
            steps=steps,
            n_users=n_u,
            n_items=n_i,
            catalog_size_raw=100,
            warm_click=warm_click,
            warm_sat=warm_sat,
            dis0=dis0.copy(),
            clk0=clk0.copy(),
            orth_group_names=orth_names,
            untouched_holdout_available=True,
            burn_pairs_click=burn_pairs_click,
            burn_pairs_sat=burn_pairs_sat,
        )
        _V51_PREP_CACHE[ckey] = res
        return res

    if dataset.startswith("kuairec"):
        wr_thr = 1.2
        if "-" in dataset:
            wr_thr = float(dataset.split("-", 1)[1])
        bkey = f"kuairec_v51_{wr_thr:.2f}"
        if bkey not in _V51_BASE_CACHE:
            csv_path = data_dir / "kuairec" / "small_matrix.csv"
            df = pd.read_csv(
                csv_path,
                usecols=["user_id", "video_id", "play_duration", "video_duration", "timestamp", "watch_ratio"],
                dtype={
                    "user_id": np.int32, "video_id": np.int32,
                    "play_duration": np.float32, "video_duration": np.float32,
                    "timestamp": np.float64, "watch_ratio": np.float32,
                },
            )
            raw_cat = int(df["video_id"].nunique())
            df = df.dropna(subset=["timestamp"]).copy()
            t_cut = float(df["timestamp"].quantile(0.25))
            burn = df[df["timestamp"] <= t_cut].sort_values("timestamp", kind="stable").copy()
            u_list = sorted(burn["user_id"].unique())
            i_list = sorted(burn["video_id"].unique())
            u_map = {u: idx for idx, u in enumerate(u_list)}
            i_map = {i: idx for idx, i in enumerate(i_list)}

            burn["u"] = burn["user_id"].map(u_map)
            burn["i"] = burn["video_id"].map(i_map)
            b_clk = np.where(burn["video_duration"] <= 7000.0, burn["play_duration"] >= burn["video_duration"], burn["play_duration"] > 7000.0)
            b_sat = b_clk & (burn["watch_ratio"] >= wr_thr)
            burn["clk"] = b_clk.astype(np.float32)
            burn["sat"] = b_sat.astype(np.float32)

            u_sat_rate = burn.groupby("u")["sat"].mean()
            u_vol = burn.groupby("u")["play_duration"].sum()
            u_grp = pd.qcut(u_sat_rate.rank(method="first"), q=8, labels=False).to_dict()
            u_orth = pd.qcut(u_vol.rank(method="first"), q=4, labels=False).to_dict()

            n_u, n_i = len(u_map), len(i_map)
            item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
            props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)

            pos_burn = burn[burn["clk"] > 0.5]
            sat_burn = burn[burn["sat"] > 0.5]
            burn_pairs_click = list(zip(pos_burn["u"].values.astype(int), pos_burn["i"].values.astype(int)))
            burn_pairs_sat = list(zip(sat_burn["u"].values.astype(int), sat_burn["i"].values.astype(int)))

            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            ic_grp = pos_burn.groupby("i").agg(c=("clk", "count"), s=("sat", "sum"))
            clk0[ic_grp.index.values] = ic_grp["c"].values
            dis0[ic_grp.index.values] = (ic_grp["c"] - ic_grp["s"]).values
            dis0, clk0 = v2.cap_burn_priors(dis0, clk0)

            stream = df[(df["timestamp"] > t_cut) & (df["user_id"].isin(u_map)) & (df["video_id"].isin(i_map))].sort_values("timestamp")
            u_arr = stream["user_id"].map(u_map).values.astype(int)
            i_arr = stream["video_id"].map(i_map).values.astype(int)
            ts_arr = stream["timestamp"].values.astype(float)
            s_clk = np.where(stream["video_duration"].values <= 7000.0, stream["play_duration"].values >= stream["video_duration"].values, stream["play_duration"].values > 7000.0).astype(np.float64)
            s_sat = (s_clk * (stream["watch_ratio"].values >= wr_thr)).astype(np.float64)

            raw_slates_all = []
            slate_ts_all = []
            bufs = {}
            for u, ii, cl, sa, tv in zip(u_arr, i_arr, s_clk, s_sat, ts_arr):
                b = bufs.setdefault(u, [])
                b.append((ii, cl, sa, tv))
                if len(b) == 24:
                    raw_slates_all.append((
                        u,
                        np.array([x[0] for x in b], dtype=int),
                        np.array([x[1] for x in b], dtype=np.float64),
                        np.array([x[2] for x in b], dtype=np.float64),
                    ))
                    slate_ts_all.append(float(b[-1][3]))
                    bufs[u] = []
            _V51_BASE_CACHE[bkey] = (
                raw_slates_all, slate_ts_all, float(burn["timestamp"].max()), n_u, n_i, raw_cat,
                u_grp, u_orth, props_all, burn_pairs_click, burn_pairs_sat, dis0, clk0
            )

        (
            raw_slates_all, slate_ts_all, max_burn_ts, n_u, n_i, raw_cat,
            u_grp, u_orth, props_all, burn_pairs_click, burn_pairs_sat, dis0, clk0
        ) = _V51_BASE_CACHE[bkey]
        warm_click = v2.compute_warmstart_and_graph(burn_pairs_click, n_u, n_i, dim=8, seed=seed)
        warm_sat = v2.compute_warmstart_and_graph(burn_pairs_sat, n_u, n_i, dim=8, seed=seed)

        if split == "holdout":
            slates_slice = raw_slates_all[12000:]
            ts_slice = slate_ts_all[12000:]
            rng = np.random.default_rng(seed + 20000)
            t_bounds = {"max_burn_ts": max_burn_ts, "max_dev_ts": float(max(slate_ts_all[:12000])), "min_split_ts": float(min(ts_slice))}
        else:
            slates_slice = raw_slates_all[:12000]
            ts_slice = slate_ts_all[:12000]
            rng = np.random.default_rng(seed)
            t_bounds = {"max_burn_ts": max_burn_ts, "min_split_ts": float(min(ts_slice))}

        steps = []
        for u, ca, cla, saa in slates_slice:
            perm = rng.permutation(24)
            cp = ca[perm]
            steps.append(v2.AuditStep(u, int(u_grp[u]), int(u_orth[u]), cp, props_all[cp], cla[perm], saa[perm], False))
        orth_names = {0: "WatchVol-Q1", 1: "WatchVol-Q2", 2: "WatchVol-Q3", 3: "WatchVol-Q4"}
        res = PreparedDatasetV5(
            name=dataset + ("-holdout" if split == "holdout" else ""),
            split=split,
            steps=steps,
            n_users=n_u,
            n_items=n_i,
            catalog_size_raw=raw_cat,
            warm_click=warm_click,
            warm_sat=warm_sat,
            dis0=dis0.copy(),
            clk0=clk0.copy(),
            orth_group_names=orth_names,
            untouched_holdout_available=True,
            burn_pairs_click=burn_pairs_click,
            burn_pairs_sat=burn_pairs_sat,
            temporal_bounds=t_bounds,
        )
        _V51_PREP_CACHE[ckey] = res
        return res

    if dataset in ("lastfm", "amazon-games", "amazon-music"):
        if split == "holdout":
            raise ValueError(f"Dataset '{dataset}' has no untouched post-window records; evaluate as exploratory only.")
        p2 = v2.prepare_dataset(dataset, data_dir, seed=seed)
        b_tup = v2._BASE_CACHE[dataset]
        burn_pairs_click = list(b_tup[9])
        sat_item_keep = {ii for ii in range(p2.n_items) if p2.clk0[ii] > 0 and (p2.dis0[ii] / max(1.0, p2.clk0[ii])) <= 0.55}
        burn_pairs_sat = [(u, ii) for (u, ii) in burn_pairs_click if ii in sat_item_keep]
        if len(burn_pairs_sat) < 120:
            burn_pairs_sat = burn_pairs_click
        warm_sat = v2.compute_warmstart_and_graph(burn_pairs_sat, p2.n_users, p2.n_items, dim=8, seed=seed)
        res = PreparedDatasetV5(
            name=p2.name,
            split="exploratory",
            steps=p2.steps,
            n_users=p2.n_users,
            n_items=p2.n_items,
            catalog_size_raw=p2.catalog_size_raw,
            warm_click=p2.warm,
            warm_sat=warm_sat,
            dis0=p2.dis0.copy(),
            clk0=p2.clk0.copy(),
            orth_group_names=p2.orth_group_names,
            untouched_holdout_available=False,
            burn_pairs_click=burn_pairs_click,
            burn_pairs_sat=burn_pairs_sat,
        )
        _V51_PREP_CACHE[ckey] = res
        return res

    raise ValueError(f"Unknown dataset: {dataset}")


# ============================================================================
# 5. V5.1 Online Runner (Equalized Backbone Updates, Sealed Env, Small Groups Retained)
# ============================================================================

def run_v5_method(
    method: str,
    prep: PreparedDatasetV5,
    backbone_name: str = "mf",
    seed: int = 42,
    target_alpha: float = 0.10,
    feedback_mode: str = "bandit_dr",
    use_eb_pooling: bool = True,
    use_stratified_probes: bool = True,
    use_dual_head: bool = True,
    n_prior_eb: float = 36.0,
    c_lcb_eb: float = 0.22,
    d_max_eb: float = 1.50,
    bar_eps_explore: float = 0.08,
    p_warm_probe: float = 0.35,
    eta0: Optional[float] = None,
    lambda_cb: float = 2.1,
    equalize_lr_tuning: bool = True,
    freeze_sgd_on_adjacent_clone: bool = False,
    deliberate_leak_mode: str = "none",  # STRICTLY FOR NEGATIVE-CONTROL REGRESSION TESTS ("none", "leak_actionability", "leak_warmup", "leak_counter")
    collect_user_clusters: bool = True,
    unexposed_mutator: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    record_isolation_trace: bool = False,
) -> Dict[str, Any]:
    steps = prep.steps
    n_steps = len(steps)
    warmup = int(0.20 * n_steps)
    train_cut = int(0.10 * n_steps)

    is_bandit = (feedback_mode == "bandit_dr")
    is_scroll_session = (feedback_mode == "session_act")
    is_priv_session = (feedback_mode == "privileged_act")
    if not (is_bandit or is_scroll_session or is_priv_session):
        raise ValueError(f"Unsupported feedback_mode: {feedback_mode}")

    if eta0 is None:
        eta0 = 0.08 if is_bandit else 0.15

    # Equalized pre-stream burn-in LR tuning across ALL methods!
    if equalize_lr_tuning:
        lr_click = select_prestream_burnin_lr(prep, backbone_name, seed, signal_type="click")
        lr_sat = select_prestream_burnin_lr(prep, backbone_name, seed, signal_type="sat")
    else:
        lr_click = 0.065
        lr_sat = 0.065

    uses_sat_primary = method in ("Watch-Split-CP", "Direct-Watch-ACI", "Group-Direct-Watch-ACI")
    has_dual_head = (method == "DualHead-Group-ACI") or (method == "HonestSlate-V5" and use_dual_head)

    bb_primary = _hq_bb.make_backbone(
        backbone_name, prep.n_users, prep.n_items, seed=seed,
        warm=(prep.warm_sat if uses_sat_primary else prep.warm_click),
    )
    bb_sat_aux = (
        _hq_bb.make_backbone(backbone_name, prep.n_users, prep.n_items, seed=seed + 17, warm=prep.warm_sat)
        if has_dual_head
        else None
    )

    rng = np.random.default_rng(seed + 999)
    exp_rng = np.random.default_rng(seed + 5555)

    alpha_ts = np.ones(prep.n_items, dtype=np.float64)
    beta_ts = np.ones(prep.n_items, dtype=np.float64)

    tau_init_start = 0.95 if is_bandit else 1.15
    tau_global = float(tau_init_start)
    theta_group = np.full(8, float(tau_init_start), dtype=np.float64)
    q_split = float(tau_init_start)
    cal_buffer: List[float] = []
    burn_sstar_global: List[float] = []
    burn_sstar_group: Dict[int, List[float]] = {g: [] for g in range(8)}

    theta_start_at_eval: Optional[np.ndarray] = None
    group_warm_M = np.zeros(8, dtype=int)
    group_eval_M = np.zeros(8, dtype=int)
    group_eval_N_gt = np.zeros(8, dtype=int)
    obs_act_group = np.zeros(8, dtype=np.float64)

    pi_miss_global_v4 = 0.75
    pi_miss_group_v4 = np.full(8, 0.75, dtype=np.float64)
    miss_probe_cnt_glob = 0.0
    miss_probe_pos_glob = 0.0
    miss_probe_cnt_grp = np.zeros(8, dtype=np.float64)
    miss_probe_pos_grp = np.zeros(8, dtype=np.float64)
    warm_probe_cnt_grp = np.zeros(8, dtype=np.float64)
    warm_probe_pos_grp = np.zeros(8, dtype=np.float64)

    p_eval_group = np.full(8, float(bar_eps_explore), dtype=np.float64)

    ag_gammas = np.array([0.02, 0.05, 0.10, 0.20, 0.35])
    ag_taus = np.full(len(ag_gammas), float(tau_init_start))
    ag_weights = np.ones(len(ag_gammas)) / len(ag_gammas)
    mvp_grid = np.linspace(-5.0, 7.0, 49)
    mvp_cum_err = np.zeros((8, len(mvp_grid)), dtype=np.float64)
    mvp_counts = np.ones(8, dtype=np.float64)

    cb_dis = prep.dis0.copy()
    cb_clk = prep.clk0.copy()
    g_dis = 2.0 + float(np.sum(prep.dis0))
    g_clk = 5.0 + float(np.sum(prep.clk0))
    m0_shrink = 3.5

    expert_log_w = np.array([-0.35, 0.0, -0.10], dtype=np.float64)
    expert_weights = np.exp(expert_log_w - np.max(expert_log_w))
    expert_weights /= np.sum(expert_weights)

    B_score_bound = 12.0 if has_dual_head else (
        12.0 + (lambda_cb if method in ("HonestSlate-V4", "HonestSlate-V5") else 0.0)
    )
    pooling_cap = d_max_eb if (method == "HonestSlate-V5" and use_eb_pooling) else 0.0

    # Seal ground-truth evaluation labels in a separate vault; prepare mutable working buffers for the learner!
    eval_gt_watch = [st.watch_sat.copy() for st in steps]
    work_clicks_list = [st.clicks.copy() for st in steps]
    work_watch_list = [st.watch_sat.copy() for st in steps]

    hits_served_eval: List[float] = []
    hits_cal_eval: List[float] = []
    uncond_hits_eval: List[float] = []
    empty_eval: List[float] = []
    init_slate_eval: List[float] = []
    exp_actionable_eval: List[float] = []
    exp_all_rounds_eval: List[float] = []
    exp_warmup_all: List[float] = []
    ndcg10_eval: List[float] = []
    ndcg24_eval: List[float] = []
    ndcg_disp_v4_eval: List[float] = []
    probe_ndcg10_eval: List[float] = []
    probe_monotone_checks: List[bool] = []
    prec_eval: List[float] = []
    util_eval: List[float] = []
    latencies_us: List[float] = []

    group_hits: Dict[int, List[float]] = {g: [] for g in range(8)}
    group_cal_hits: Dict[int, List[float]] = {g: [] for g in range(8)}
    orth_hits: Dict[int, List[float]] = {og: [] for og in prep.orth_group_names}

    # User-cluster records for BOTH actionable-round metrics AND all-round exposure!
    # Actionable tuple: (h_served, exp_actionable, init_slate_size, ndcg10, g)
    user_cluster_act: Dict[int, List[Tuple[float, float, float, float, int]]] = {}
    # All-round exposure tuple: (round_total_exposure,)
    user_cluster_all_exp: Dict[int, List[float]] = {}

    iso_logits_trace: List[np.ndarray] = []
    iso_served_trace: List[np.ndarray] = []
    iso_tau_trace: List[np.ndarray] = []
    iso_expert_w_trace: List[np.ndarray] = []

    # Exact OBSERVABLE sufficient statistics.  These are never reconstructed
    # from evaluator-only labels, rounded coverage rates, or expected counts.
    def _empty_observed_phase() -> Dict[str, Any]:
        return {
            "M": 0, "dr_update_count": 0, "sum_Ahat": 0.0,
            "sum_Hcal": 0, "sum_Hserved": 0,
            "sum_Hfinal_served": 0, "probe_count": 0,
            "probe_actionable_count": 0, "probe_cal_hit_count": 0,
            "partial_miss_count": 0, "partial_miss_probe_count": 0,
            "partial_miss_probe_actionable_count": 0,
            "expected_probe_count": 0.0, "min_p": None, "max_p": None,
            "sum_update": 0.0, "exposure_sum": 0.0,
        }

    observed_stats = {
        g: {"warm": _empty_observed_phase(), "eval": _empty_observed_phase()}
        for g in range(8)
    }
    # Oracle truth is separated explicitly and must never be used as an input
    # to an observable certificate or learner update.
    oracle_stats = {
        g: {
            phase: {"N_act_truth": 0, "sum_Hcal_truth": 0,
                    "sum_Hserved_truth": 0, "sum_Hfinal_served_truth": 0}
            for phase in ("warm", "eval")
        } for g in range(8)
    }
    final_served_hits_eval: List[float] = []

    active_mut = unexposed_mutator if is_bandit else None
    prev_uid: Optional[int] = None
    prev_cands: Optional[np.ndarray] = None

    for idx in range(n_steps):
        st_meta = steps[idx]
        w_clk_buf = work_clicks_list[idx]
        w_wat_buf = work_watch_list[idx]

        if idx == train_cut and method in THRESHOLD_METHODS:
            if len(burn_sstar_global) >= 12:
                q_anc = float(np.clip(np.quantile(burn_sstar_global, min(0.97, 1.0 - target_alpha)), -2.5, 2.5))
                tau_global = 0.50 * tau_global + 0.50 * q_anc
                for gg in range(8):
                    if len(burn_sstar_group[gg]) >= 8:
                        qg = float(np.clip(np.quantile(burn_sstar_group[gg], min(0.97, 1.0 - target_alpha)), -2.5, 2.5))
                        theta_group[gg] = 0.45 * theta_group[gg] + 0.55 * qg
                    else:
                        theta_group[gg] = 0.50 * theta_group[gg] + 0.50 * q_anc

        if idx == warmup:
            theta_start_at_eval = theta_group.copy()
            if is_bandit and method == "HonestSlate-V5" and use_stratified_probes and bar_eps_explore > 0.0:
                q_hat = np.maximum(0.01, group_warm_M.astype(np.float64) / max(1.0, float(warmup)))
                q_hat /= np.sum(q_hat)
                r_glob_w = (1.5 + float(np.sum(warm_probe_pos_grp))) / (3.0 + float(np.sum(warm_probe_cnt_grp)))
                r_hat = (2.0 * r_glob_w + warm_probe_pos_grp) / (2.0 + warm_probe_cnt_grp)
                raw_w = np.power(np.maximum(0.004, q_hat * r_hat), -1.0 / 3.0)
                p_raw = bar_eps_explore * raw_w / float(np.sum(q_hat * raw_w))
                p_min_g = max(0.02, 0.45 * bar_eps_explore)
                p_max_g = min(0.30, 3.00 * bar_eps_explore)
                p_clipped = np.clip(p_raw, p_min_g, p_max_g)
                cur_mean = float(np.sum(q_hat * p_clipped))
                if cur_mean > 1e-9:
                    p_clipped = np.clip(p_clipped * (bar_eps_explore / cur_mean), p_min_g, p_max_g)
                p_eval_group = p_clipped

        env = PhysicalMaskingSlateEnv(
            st_meta.user_id, st_meta.user_group, st_meta.orth_group,
            st_meta.cands, st_meta.propensities,
            w_clk_buf, w_wat_buf,
            unexposed_mutator=active_mut,
        )
        t_step0 = time.perf_counter()
        g = env.user_group
        if idx < warmup:
            group_warm_M[g] += 1
        else:
            group_eval_M[g] += 1

        # Step A: Predict strictly BEFORE observing outcomes
        raw_logits = bb_primary.logits(env.user_id, env.cands)
        raw_probs = 1.0 / (1.0 + np.exp(-raw_logits))

        expert_preds_cands: Optional[np.ndarray] = None
        if method in ("HonestSlate-V4", "HonestSlate-V5", "DualHead-Group-ACI"):
            bar_delta = g_dis / g_clk
            cent_delta = (cb_dis[env.cands] - cb_clk[env.cands] * bar_delta) / (cb_clk[env.cands] + m0_shrink)
            shrunk_logits = raw_logits - lambda_cb * cent_delta

            if has_dual_head and bb_sat_aux is not None:
                sat_logits = bb_sat_aux.logits(env.user_id, env.cands)
                post_ret = np.clip(1.0 - (cb_dis[env.cands] + m0_shrink * bar_delta) / (cb_clk[env.cands] + m0_shrink), 0.02, 0.99)
                s_exp0 = np.clip(raw_probs * (1.0 - bar_delta), 1e-5, 1.0 - 1e-5)
                s_exp1 = np.clip(0.55 * (raw_probs * post_ret) + 0.45 * (1.0 / (1.0 + np.exp(-shrunk_logits))) * (1.0 - bar_delta), 1e-5, 1.0 - 1e-5)
                s_exp2 = np.clip(1.0 / (1.0 + np.exp(-sat_logits)), 1e-5, 1.0 - 1e-5)
                expert_preds_cands = np.vstack([s_exp0, s_exp1, s_exp2])
                s_comb = np.clip(expert_weights @ expert_preds_cands, 1e-5, 1.0 - 1e-5)
                eff_logits = np.clip(np.log(s_comb / (1.0 - s_comb)), -12.0, 12.0)
            else:
                eff_logits = shrunk_logits
        else:
            eff_logits = raw_logits

        if method == "HonestSlate-V5" and use_eb_pooling:
            w_prec = obs_act_group + 1.0
            bar_theta = float(np.sum(w_prec * theta_group) / np.sum(w_prec))
            lam_g = (obs_act_group[g] + 12.0) / (obs_act_group[g] + 12.0 + n_prior_eb)
            lcb_g = c_lcb_eb / math.sqrt(max(10.0, obs_act_group[g]))
            shift_g = float(np.clip((1.0 - lam_g) * (bar_theta - theta_group[g]) + lcb_g, -d_max_eb, d_max_eb))
            tau_served_g = float(theta_group[g] + shift_g)
        else:
            tau_served_g = float(theta_group[g])

        rank_scores = eff_logits
        if method == "Serve-All-24":
            cal_idx = np.argsort(-raw_logits)
        elif method == "Top-5":
            cal_idx = np.argsort(-raw_logits)[:5]
        elif method == "Thompson-Top-5":
            ts_draw = rng.beta(alpha_ts[env.cands], beta_ts[env.cands])
            rank_scores = 0.65 * raw_probs + 0.35 * ts_draw
            cal_idx = np.argsort(-rank_scores)[:5]
        elif method in ("Click-Split-CP", "Watch-Split-CP"):
            if idx < warmup:
                cal_idx = np.argsort(-raw_logits)[: (10 if method == "Watch-Split-CP" else 6)]
            else:
                cal_idx = np.where(-raw_logits <= q_split)[0]
                cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method in ("Click-ACI", "Watch-ACI", "Direct-Watch-ACI"):
            cal_idx = np.where(-raw_logits <= tau_global)[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method == "AgACI":
            thr_ag = float(ag_weights @ ag_taus)
            cal_idx = np.where(-raw_logits <= thr_ag)[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method == "Group-MVP":
            avg_err = np.abs(mvp_cum_err[g] / mvp_counts[g])
            thr_mvp = float(mvp_grid[int(np.argmin(avg_err))])
            cal_idx = np.where(-raw_logits <= thr_mvp)[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method in ("Group-Watch-ACI", "Group-Direct-Watch-ACI"):
            cal_idx = np.where(-raw_logits <= theta_group[g])[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method in ("DualHead-Group-ACI", "HonestSlate-V4", "HonestSlate-V5"):
            cal_idx = np.where(-eff_logits <= tau_served_g)[0]
            cal_idx = cal_idx[np.argsort(-eff_logits[cal_idx])]
        else:
            raise ValueError(f"Unknown method: {method}")

        induced_full_rank = build_induced_full_ranking(cal_idx, rank_scores)

        p_probe = 0.0
        if is_bandit and method in ADAPTIVE_BANDIT_METHODS and bar_eps_explore > 0.0:
            p_probe = p_warm_probe if idx < warmup else float(p_eval_group[g] if (method == "HonestSlate-V5" and use_stratified_probes) else bar_eps_explore)

        z_probe = bool(p_probe > 0.0 and exp_rng.random() < p_probe)
        a_hat_for_log: Optional[float] = None
        # Full-pool probes strictly preserve ranking (`induced_full_rank` = descending `rank_scores` with `cal_idx` exact prefix!)
        served_idx = induced_full_rank if z_probe else cal_idx

        obs_clicks, obs_watch = env.observe_served_slate(served_idx)
        h_served = 1.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 0.0

        if z_probe:
            k_cal = len(cal_idx)
            cal_watch = obs_watch[:k_cal] if k_cal > 0 else np.array([])
            h_cal = 1.0 if (len(cal_watch) > 0 and np.max(cal_watch) > 0.5) else 0.0
            a_full_obs: Optional[float] = h_served
        else:
            h_cal = h_served
            a_full_obs = h_served if len(cal_idx) == len(env.cands) else None

        # NEGATIVE-CONTROL DELIBERATE LEAK INJECTIONS (USED SOLELY BY `test_v5_regressions.py` TO PROVE TEST SENSITIVITY!)
        if deliberate_leak_mode == "leak_warmup" and idx < train_cut:
            # Deliberately peek at mutated/backing working buffer `w_wat_buf` on unexposed items during warmup!
            if np.any(w_wat_buf > 0.5):
                s_lk = float(np.min(-eff_logits[w_wat_buf > 0.5]))
                burn_sstar_global.append(s_lk)
                burn_sstar_group[g].append(s_lk)
        elif idx < train_cut and len(obs_watch) > 0 and np.any(obs_watch > 0.5):
            pos_pool_idx = served_idx[obs_watch > 0.5]
            s_obs_min = float(np.min(-eff_logits[pos_pool_idx]))
            burn_sstar_global.append(s_obs_min)
            burn_sstar_group[g].append(s_obs_min)

        if deliberate_leak_mode == "leak_counter":
            # Deliberate micro-leak reading unexposed backing buffer `w_clk_buf` / `w_wat_buf`!
            cb_dis[env.cands] += 1e-3 * w_clk_buf * (1.0 - w_wat_buf)

        session_act_bit: Optional[bool] = None
        if is_bandit:
            round_total_exposure = float(len(served_idx))
        elif is_scroll_session:
            if method in ADAPTIVE_BANDIT_METHODS:
                round_total_exposure, session_act_bit = compute_scroll_verified_exposure(
                    cal_idx, induced_full_rank, eval_gt_watch[idx]
                )
            else:
                round_total_exposure = float(len(served_idx))
                session_act_bit = False
        else:
            round_total_exposure = float(len(served_idx))
            session_act_bit = bool(np.sum(eval_gt_watch[idx]) > 0.5)

        if idx < warmup:
            exp_warmup_all.append(round_total_exposure)

        # Session-Act may inspect a longer prefix to verify actionability.
        # Keep its initial-slate hit and final verified-prefix hit distinct.
        h_final_served = (
            float(bool(session_act_bit))
            if is_scroll_session and method in ADAPTIVE_BANDIT_METHODS
            else h_served
        )

        def get_bandit_a_hat(use_grp: bool, use_beta_hier: bool) -> float:
            nonlocal pi_miss_global_v4, miss_probe_cnt_glob, miss_probe_pos_glob
            nonlocal a_hat_for_log
            if deliberate_leak_mode == "leak_actionability":
                # Exact leak pattern that bypassed V4's BanditSlateEnv: reading the step's backing watch array directly!
                # Because V5.1's `PhysicalMaskingSlateEnv` overwrote `w_wat_buf` in place on unexposed items, V5.1 catches this!
                a_hat_for_log = 1.0 if np.sum(w_wat_buf) > 0.5 else 0.0
                return a_hat_for_log

            if z_probe and idx < warmup and a_full_obs is not None:
                warm_probe_cnt_grp[g] += 1.0
                warm_probe_pos_grp[g] += float(a_full_obs)

            if h_cal > 0.5:
                a_hat_for_log = 1.0
                return a_hat_for_log
            if len(cal_idx) == len(env.cands):
                assert a_full_obs is not None
                a_hat_for_log = float(a_full_obs)
                return a_hat_for_log

            if use_beta_hier:
                pi_glob_prior = (1.5 + miss_probe_pos_glob) / (3.0 + miss_probe_cnt_glob)
                prior_pi = float((4.0 * pi_glob_prior + miss_probe_pos_grp[g]) / (4.0 + miss_probe_cnt_grp[g])) if use_grp else float(pi_glob_prior)
            else:
                prior_pi = float(pi_miss_group_v4[g] if use_grp else pi_miss_global_v4)

            a_est = (prior_pi + (float(a_full_obs) - prior_pi) / p_probe) if z_probe else prior_pi
            if z_probe:
                assert a_full_obs is not None
                if use_beta_hier:
                    miss_probe_cnt_glob += 1.0
                    miss_probe_pos_glob += float(a_full_obs)
                    miss_probe_cnt_grp[g] += 1.0
                    miss_probe_pos_grp[g] += float(a_full_obs)
                else:
                    if use_grp:
                        pi_miss_group_v4[g] = 0.92 * pi_miss_group_v4[g] + 0.08 * float(a_full_obs)
                    else:
                        pi_miss_global_v4 = 0.95 * pi_miss_global_v4 + 0.05 * float(a_full_obs)
            a_hat_for_log = float(a_est)
            return a_hat_for_log

        eta_step = (1.35 * eta0) if idx < warmup else eta0
        p_target_g = p_probe if (is_bandit and p_probe > 0.0) else bar_eps_explore
        gamma_cal_step = max(0.0, ((1.0 - target_alpha) - p_target_g) / max(1e-6, 1.0 - p_target_g)) if is_bandit else (1.0 - target_alpha)

        obs_items = env.cands[served_idx]
        use_beta_flag = (method == "HonestSlate-V5" and use_stratified_probes)

        # Controlled diagnostic switch: skip SGD/EMA updates on immediate back-to-back identical cloned impressions
        is_adj_clone = bool(
            freeze_sgd_on_adjacent_clone
            and prev_uid is not None
            and prev_cands is not None
            and env.user_id == prev_uid
            and np.array_equal(env.cands, prev_cands)
        )
        prev_uid = env.user_id
        prev_cands = env.cands

        # EQUALIZED BACKBONE UPDATES: ALL adaptive baselines update on 100% of `obs_items` (no `:5` handicap!)
        if method in ("Serve-All-24", "Top-5"):
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Thompson-Top-5":
            if not is_adj_clone:
                alpha_ts[obs_items] += obs_clicks
                beta_ts[obs_items] += 1.0 - obs_clicks
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Click-Split-CP":
            if idx < train_cut and not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
            elif idx < warmup:
                pos = np.where(obs_clicks > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[served_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(np.quantile(cal_buffer, min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer)))))
            elif not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Watch-Split-CP":
            if idx < train_cut and not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_watch, lr=lr_sat)
            elif idx < warmup:
                pos = np.where(obs_watch > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[served_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(np.quantile(cal_buffer, min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer)))))
            elif not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_watch, lr=lr_sat)
        elif method == "Click-ACI":
            c_miss = 0.0 if (len(obs_clicks) > 0 and np.max(obs_clicks) > 0.5) else 1.0
            tau_global = tau_global + eta_step * (c_miss - target_alpha)
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Watch-ACI":
            if is_bandit:
                a_hat = get_bandit_a_hat(use_grp=False, use_beta_hier=False)
                tau_global = tau_global + eta_step * (gamma_cal_step * a_hat - h_cal)
            elif session_act_bit:
                tau_global = tau_global + eta_step * ((1.0 - h_cal) - target_alpha)
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Direct-Watch-ACI":
            if is_bandit:
                a_hat = get_bandit_a_hat(use_grp=False, use_beta_hier=False)
                tau_global = tau_global + eta_step * (gamma_cal_step * a_hat - h_cal)
            elif session_act_bit:
                tau_global = tau_global + eta_step * ((1.0 - h_cal) - target_alpha)
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_watch, lr=lr_sat)
        elif method == "AgACI":
            if is_bandit:
                _ = get_bandit_a_hat(use_grp=False, use_beta_hier=False)
                if h_cal > 0.5 or (z_probe and a_full_obs is not None and a_full_obs > 0.5):
                    pos_in_served = served_idx[obs_watch > 0.5]
                    s_star = float(np.min(-raw_logits[pos_in_served])) if len(pos_in_served) > 0 else float(np.max(-raw_logits) + 0.5)
                    w_step = 1.0 if h_cal > 0.5 else (1.0 / p_probe)
                    losses = np.where(s_star > ag_taus, (1.0 - target_alpha) * (s_star - ag_taus), target_alpha * (ag_taus - s_star))
                    ag_weights *= np.exp(-0.08 * losses)
                    ag_weights /= np.sum(ag_weights)
                    ag_taus = ag_taus + ag_gammas * w_step * ((s_star > ag_taus).astype(np.float64) - target_alpha)
            elif session_act_bit:
                s_star = float(np.min(-raw_logits[served_idx[obs_watch > 0.5]])) if (len(served_idx) > 0 and np.any(obs_watch > 0.5)) else float(np.max(-raw_logits) + 0.5)
                losses = np.where(s_star > ag_taus, (1.0 - target_alpha) * (s_star - ag_taus), target_alpha * (ag_taus - s_star))
                ag_weights *= np.exp(-0.15 * losses)
                ag_weights /= np.sum(ag_weights)
                ag_taus = ag_taus + ag_gammas * ((s_star > ag_taus).astype(np.float64) - target_alpha)
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Group-MVP":
            if is_bandit:
                _ = get_bandit_a_hat(use_grp=True, use_beta_hier=False)
                if h_cal > 0.5 or (z_probe and a_full_obs is not None and a_full_obs > 0.5):
                    pos_in_served = served_idx[obs_watch > 0.5]
                    s_star = float(np.min(-raw_logits[pos_in_served])) if len(pos_in_served) > 0 else float(np.max(-raw_logits) + 0.5)
                    w_step = 1.0 if h_cal > 0.5 else (1.0 / p_probe)
                    mvp_cum_err[g] += w_step * ((s_star > mvp_grid).astype(np.float64) - target_alpha)
                    mvp_counts[g] += w_step
            elif session_act_bit:
                s_star = float(np.min(-raw_logits[served_idx[obs_watch > 0.5]])) if (len(served_idx) > 0 and np.any(obs_watch > 0.5)) else float(np.max(-raw_logits) + 0.5)
                mvp_cum_err[g] += ((s_star > mvp_grid).astype(np.float64) - target_alpha)
                mvp_counts[g] += 1.0
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Group-Watch-ACI":
            if is_bandit:
                a_hat = get_bandit_a_hat(use_grp=True, use_beta_hier=False)
                theta_group[g] = theta_group[g] + eta_step * (gamma_cal_step * a_hat - h_cal)
                obs_act_group[g] += float(np.clip(a_hat, 0.0, 1.0))
            elif session_act_bit:
                theta_group[g] = theta_group[g] + eta_step * ((1.0 - h_cal) - target_alpha)
                obs_act_group[g] += 1.0
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
        elif method == "Group-Direct-Watch-ACI":
            if is_bandit:
                a_hat = get_bandit_a_hat(use_grp=True, use_beta_hier=False)
                theta_group[g] = theta_group[g] + eta_step * (gamma_cal_step * a_hat - h_cal)
                obs_act_group[g] += float(np.clip(a_hat, 0.0, 1.0))
            elif session_act_bit:
                theta_group[g] = theta_group[g] + eta_step * ((1.0 - h_cal) - target_alpha)
                obs_act_group[g] += 1.0
            if not is_adj_clone:
                bb_primary.update(env.user_id, obs_items, obs_watch, lr=lr_sat)
        elif method in ("DualHead-Group-ACI", "HonestSlate-V4", "HonestSlate-V5"):
            if is_bandit:
                a_hat = get_bandit_a_hat(use_grp=True, use_beta_hier=use_beta_flag)
                theta_group[g] = theta_group[g] + eta_step * (gamma_cal_step * a_hat - h_cal)
                obs_act_group[g] += math.sqrt(max(1e-4, p_target_g)) * float(np.clip(a_hat, 0.0, 1.0))
            elif session_act_bit:
                theta_group[g] = theta_group[g] + eta_step * ((1.0 - h_cal) - target_alpha)
                obs_act_group[g] += 1.0

            if not is_adj_clone:
                if has_dual_head and expert_preds_cands is not None and len(served_idx) > 0:
                    exp_s_served = expert_preds_cands[:, served_idx]
                    brier_losses = np.mean((exp_s_served - obs_watch[None, :]) ** 2, axis=1)
                    expert_log_w = 0.999 * expert_log_w - 1.25 * brier_losses
                    expert_log_w -= np.max(expert_log_w)
                    raw_ew = np.exp(expert_log_w)
                    raw_ew /= np.sum(raw_ew)
                    expert_weights = 0.02 + 0.94 * raw_ew
                    expert_log_w = np.log(expert_weights)

                cm = obs_clicks > 0.5
                if np.any(cm):
                    ci = obs_items[cm]
                    dis = 1.0 - obs_watch[cm]
                    cb_dis[ci] = 0.995 * cb_dis[ci] + dis
                    cb_clk[ci] = 0.995 * cb_clk[ci] + 1.0
                    g_dis = 0.999 * g_dis + float(np.sum(dis))
                    g_clk = 0.999 * g_clk + float(np.sum(cm))

                bb_primary.update(env.user_id, obs_items, obs_clicks, lr=lr_click)
                if bb_sat_aux is not None:
                    bb_sat_aux.update(env.user_id, obs_items, obs_watch, lr=lr_sat)

        if record_isolation_trace:
            iso_logits_trace.append(eff_logits.copy())
            iso_served_trace.append(served_idx.copy())
            iso_tau_trace.append(theta_group.copy())
            iso_expert_w_trace.append(expert_weights.copy())

        phase = "warm" if idx < warmup else "eval"
        log_g = observed_stats[g][phase]
        log_g["M"] += 1
        log_g["sum_Hcal"] += int(h_cal)
        log_g["sum_Hserved"] += int(h_served)
        log_g["sum_Hfinal_served"] += int(h_final_served)
        log_g["expected_probe_count"] += float(p_probe)
        log_g["min_p"] = float(p_probe) if log_g["min_p"] is None else min(log_g["min_p"], float(p_probe))
        log_g["max_p"] = float(p_probe) if log_g["max_p"] is None else max(log_g["max_p"], float(p_probe))
        log_g["exposure_sum"] += round_total_exposure
        partial_miss = bool(h_cal == 0.0 and len(cal_idx) < len(env.cands))
        log_g["partial_miss_count"] += int(partial_miss)
        if z_probe:
            # a_full_obs is observed from the genuinely served full pool.
            assert a_full_obs is not None
            log_g["probe_count"] += 1
            log_g["probe_actionable_count"] += int(a_full_obs)
            log_g["probe_cal_hit_count"] += int(h_cal)
            log_g["partial_miss_probe_count"] += int(partial_miss)
            log_g["partial_miss_probe_actionable_count"] += int(partial_miss and a_full_obs > 0.5)
        if a_hat_for_log is not None:
            log_g["dr_update_count"] += 1
            log_g["sum_Ahat"] += a_hat_for_log
            log_g["sum_update"] += gamma_cal_step * a_hat_for_log - h_cal

        # Evaluation truth is read only AFTER prediction, observation and the
        # learner update.  It is not part of observed_stats above.
        gt_wat = eval_gt_watch[idx]
        gt_actionable = bool(np.sum(gt_wat) > 0.5)
        oracle_g = oracle_stats[g][phase]
        oracle_g["N_act_truth"] += int(gt_actionable)
        oracle_g["sum_Hcal_truth"] += int(len(cal_idx) > 0 and np.any(gt_wat[cal_idx] > 0.5))
        oracle_g["sum_Hserved_truth"] += int(len(served_idx) > 0 and np.any(gt_wat[served_idx] > 0.5))
        oracle_g["sum_Hfinal_served_truth"] += int(h_final_served)

        # Post-update Oracle Evaluation (strictly after learner step finishes, reading sealed `eval_gt_watch[idx]`)
        if idx >= warmup:
            latencies_us.append((time.perf_counter() - t_step0) * 1e6)
            gt_wat = eval_gt_watch[idx]
            gt_actionable = bool(np.sum(gt_wat) > 0.5)
            uncond_hits_eval.append(h_served)
            exp_all_rounds_eval.append(round_total_exposure)
            if collect_user_clusters:
                user_cluster_all_exp.setdefault(st_meta.user_id, []).append(round_total_exposure)

            if z_probe:
                # Verify that full-pool probe `served_idx` strictly preserves descending `rank_scores` and `cal_idx` prefix!
                k_c = len(cal_idx)
                prefix_ok = bool(np.array_equal(served_idx[:k_c], cal_idx))
                # Check monotonicity within `cal_idx` and within `tail` (which together equal full descending `rank_scores` for threshold sets)
                mono_ok = bool(np.all(np.diff(rank_scores[served_idx]) <= 1e-12))
                probe_monotone_checks.append(prefix_ok and mono_ok)
                if gt_actionable:
                    probe_ndcg10_eval.append(compute_fixed_cutoff_ndcg(gt_wat, served_idx, 10))

            if gt_actionable:
                final_served_hits_eval.append(h_final_served)
                hits_served_eval.append(h_served)
                hits_cal_eval.append(h_cal)
                empty_eval.append(1.0 if len(cal_idx) == 0 else 0.0)
                init_slate_eval.append(float(len(cal_idx)))
                exp_actionable_eval.append(round_total_exposure)

                n10 = compute_fixed_cutoff_ndcg(gt_wat, induced_full_rank, 10)
                n24 = compute_fixed_cutoff_ndcg(gt_wat, induced_full_rank, 24)
                ndcg10_eval.append(n10)
                ndcg24_eval.append(n24)
                ndcg_disp_v4_eval.append(_hq_bb.compute_ndcg(gt_wat, served_idx) if len(served_idx) > 0 else 0.0)
                prec_eval.append(100.0 * float(np.mean(gt_wat[served_idx])) if len(served_idx) > 0 else 0.0)
                util_eval.append(float(np.sum(gt_wat[served_idx]) - 0.05 * round_total_exposure))

                group_hits[g].append(h_served)
                group_cal_hits[g].append(h_cal)
                group_eval_N_gt[g] += 1
                if st_meta.orth_group in orth_hits:
                    orth_hits[st_meta.orth_group].append(h_served)
                if collect_user_clusters:
                    user_cluster_act.setdefault(st_meta.user_id, []).append(
                        (h_served, round_total_exposure, float(len(cal_idx)), n10, g)
                    )

    cov_pct = 100.0 * float(np.mean(hits_served_eval))
    cal_cov_pct = 100.0 * float(np.mean(hits_cal_eval))
    final_served_cov_pct = 100.0 * float(np.mean(final_served_hits_eval))

    def _phase_total(field: str, phase: str) -> float:
        return float(sum(observed_stats[g][phase][field] for g in range(8)))

    eval_rounds = n_steps - warmup
    total_exposure_sum = _phase_total("exposure_sum", "warm") + _phase_total("exposure_sum", "eval")
    warm_probe_count = int(_phase_total("probe_count", "warm"))
    eval_probe_count = int(_phase_total("probe_count", "eval"))
    expected_warm_probes = _phase_total("expected_probe_count", "warm")
    expected_eval_probes = _phase_total("expected_probe_count", "eval")
    for gg in range(8):
        observed_stats[gg].update({
            "theta_start": float(theta_start_at_eval[gg]) if theta_start_at_eval is not None else None,
            "theta_end": float(theta_group[gg]),
            "eta_eval": float(eta0),
            "gamma_eval": float(max(0.0, ((1.0-target_alpha)-p_eval_group[gg])/max(1e-6, 1.0-p_eval_group[gg])))
                if is_bandit else float(1.0-target_alpha),
        })

    # RETAIN ALL NON-EMPTY GROUPS (`N_g >= 1`, ZERO `len >= 10` FILTERING!)
    per_group_cov_nonempty: Dict[int, float] = {
        g: 100.0 * float(np.mean(v)) for g, v in group_hits.items() if len(v) >= 1
    }
    per_group_cov_all: Dict[int, Optional[float]] = {
        g: (per_group_cov_nonempty[g] if g in per_group_cov_nonempty else None) for g in range(8)
    }
    worst_g_pct = float(min(per_group_cov_nonempty.values())) if per_group_cov_nonempty else cov_pct
    per_group_ge10 = {g: val for g, val in per_group_cov_nonempty.items() if len(group_hits[g]) >= 10}
    worst_g_ge10_pct = float(min(per_group_ge10.values())) if per_group_ge10 else worst_g_pct

    per_group_cal_cov = {g: 100.0 * float(np.mean(v)) for g, v in group_cal_hits.items() if len(v) >= 1}
    orth_cov = {prep.orth_group_names[og]: round(100.0 * float(np.mean(v)), 2) for og, v in orth_hits.items() if len(v) >= 1}

    max_telescoping_err = 0.0
    per_group_theta_disp: Dict[int, float] = {}
    if theta_start_at_eval is not None:
        for g in range(8):
            disp = abs(float(theta_group[g] - theta_start_at_eval[g]))
            per_group_theta_disp[g] = disp
            if (
                (is_scroll_session or is_priv_session)
                and method in ("Group-Watch-ACI", "Group-Direct-Watch-ACI", "DualHead-Group-ACI", "HonestSlate-V4", "HonestSlate-V5")
                and group_eval_N_gt[g] > 0
                and g in per_group_cal_cov
            ):
                lhs = abs(per_group_cal_cov[g] / 100.0 - (1.0 - target_alpha))
                rhs = disp / (eta0 * group_eval_N_gt[g])
                max_telescoping_err = max(max_telescoping_err, abs(lhs - rhs))

    out: Dict[str, Any] = {
        "code_version": CODE_VERSION,
        "method": method,
        "dataset": prep.name,
        "split": prep.split,
        "feedback_mode": feedback_mode,
        "lr_click_used": float(lr_click),
        "lr_sat_used": float(lr_sat),
        "p_eval_group": {int(g): float(p_eval_group[g]) for g in range(8)},
        "evaluation_window": {
            "total_rounds": n_steps, "warmup_rounds": warmup,
            "evaluation_rounds": eval_rounds, "evaluation_start_index": warmup,
            "warmup_probe_probability": float(p_warm_probe) if is_bandit else 0.0,
            "nominal_evaluation_probe_budget": float(bar_eps_explore) if is_bandit else 0.0,
        },
        "metric_aliases": {
            "coverage_pct": "Initial calibrated-slate coverage for Session-Act; probe-augmented served-slate coverage for Bandit-DR. Post-warm-up actionable rounds only.",
            "cal_only_coverage_pct": "initial_calibrated_coverage_pct",
            "total_exposure_all_rounds": "exposure_postwarm_all_rounds",
            "total_exposure_actionable": "Post-warm-up exposure conditional on actionable sessions; includes Session-Act verification scrolls.",
            "ndcg10": "Full candidate ranking NDCG@10 on post-warm-up actionable rounds; may include items outside the initial slate.",
        },
        "per_group_observed_stats": observed_stats,
        "evaluation_oracle": {"per_group": oracle_stats},
        "expert_final_weights": [round(float(x), 4) for x in expert_weights],
        "B_score_bound": float(B_score_bound),
        "pooling_cap": float(pooling_cap),
        "eta0_used": float(eta0),
        "metrics": {
            "coverage_pct": cov_pct,
            "cal_only_coverage_pct": cal_cov_pct,
            "initial_calibrated_coverage_pct": cal_cov_pct,
            "final_served_coverage_pct": final_served_cov_pct,
            "uncond_hit_pct": 100.0 * float(np.mean(uncond_hits_eval)),
            "cal_err_pct": abs(cov_pct - 100.0 * (1.0 - target_alpha)),
            "worst_group_pct": worst_g_pct,  # Strict min over ALL groups with N_g >= 1!
            "worst_group_ge10_pct": worst_g_ge10_pct,
            "empty_slate_pct": 100.0 * float(np.mean(empty_eval)),
            "initial_slate_size": float(np.mean(init_slate_eval)),
            "total_exposure_actionable": float(np.mean(exp_actionable_eval)),
            "total_exposure_all_rounds": float(np.mean(exp_all_rounds_eval)),
            "exposure_postwarm_all_rounds": float(np.mean(exp_all_rounds_eval)),
            "exposure_whole_stream_all_rounds": total_exposure_sum / max(1, n_steps),
            "probe_count_warmup": warm_probe_count,
            "probe_count_postwarm": eval_probe_count,
            "probe_count_whole_stream": warm_probe_count + eval_probe_count,
            "actual_probe_rate_warmup_pct": 100.0 * warm_probe_count / max(1, warmup),
            "actual_probe_rate_postwarm_pct": 100.0 * eval_probe_count / max(1, eval_rounds),
            "actual_probe_rate_whole_stream_pct": 100.0 * (warm_probe_count + eval_probe_count) / max(1, n_steps),
            "expected_probe_rate_warmup_pct": 100.0 * expected_warm_probes / max(1, warmup),
            "expected_probe_rate_postwarm_pct": 100.0 * expected_eval_probes / max(1, eval_rounds),
            "expected_probe_rate_whole_stream_pct": 100.0 * (expected_warm_probes + expected_eval_probes) / max(1, n_steps),
            "warmup_mean_exposure": float(np.mean(exp_warmup_all)) if exp_warmup_all else 0.0,
            "slate_size": float(np.mean(exp_actionable_eval)),
            "ndcg10": float(np.mean(ndcg10_eval)),
            "ndcg24": float(np.mean(ndcg24_eval)),
            "ndcg_displayed_v4": float(np.mean(ndcg_disp_v4_eval)),
            "probe_only_ndcg10": float(np.mean(probe_ndcg10_eval)) if probe_ndcg10_eval else float(np.mean(ndcg10_eval)),
            "probe_ranking_monotone_rate": 100.0 * float(np.mean(probe_monotone_checks)) if probe_monotone_checks else 100.0,
            "slate_precision_pct": float(np.mean(prec_eval)),
            "net_utility": float(np.mean(util_eval)),
            "latency_median_us": float(np.median(latencies_us)),
            "latency_p95_us": float(np.percentile(latencies_us, 95)),
            "min_group_N": int(np.min(group_eval_N_gt)),
            "telescoping_identity_err": max_telescoping_err,
        },
        "per_group_cov": per_group_cov_nonempty,
        "per_group_cov_all_including_zero": per_group_cov_all,
        "per_group_cal_cov": per_group_cal_cov,
        "per_group_warm_M": {int(g): int(group_warm_M[g]) for g in range(8)},
        "per_group_eval_M": {int(g): int(group_eval_M[g]) for g in range(8)},
        "per_group_N": {int(g): int(group_eval_N_gt[g]) for g in range(8)},
        "per_group_theta_disp": {int(g): float(per_group_theta_disp.get(g, 0.0)) for g in range(8)},
        "orth_cov": orth_cov,
        "user_clusters": user_cluster_act,
        "user_clusters_all_exp": user_cluster_all_exp,
    }

    if record_isolation_trace:
        bb_state: Dict[str, np.ndarray] = {}
        for attr in ("U", "V", "b_i", "E", "W_q", "W_k", "U_res", "E_u0", "E_i0"):
            if hasattr(bb_primary, attr):
                bb_state[f"prim_{attr}"] = getattr(bb_primary, attr).copy()
            if bb_sat_aux is not None and hasattr(bb_sat_aux, attr):
                bb_state[f"sat_{attr}"] = getattr(bb_sat_aux, attr).copy()
        out["isolation_state"] = {
            "logits_trace": iso_logits_trace,
            "served_trace": iso_served_trace,
            "tau_trace": iso_tau_trace,
            "expert_w_trace": iso_expert_w_trace,
            "miss_probe_cnt_grp": miss_probe_cnt_grp.copy(),
            "miss_probe_pos_grp": miss_probe_pos_grp.copy(),
            "p_eval_group": p_eval_group.copy(),
            "cb_dis": cb_dis.copy(),
            "cb_clk": cb_clk.copy(),
            "bb_state": bb_state,
        }
    return out


# ============================================================================
# 6. Dual-Denominator Bootstrap (`gc >= 1.0` Retained) & Manski Pareto Bounds
# ============================================================================

def compute_paired_bootstrap_v5(
    method_seed_runs: Dict[str, List[Dict[str, Any]]],
    is_synthetic: bool = False,
    ref_method: str = "HonestSlate-V5",
    n_boot: int = 1000,
    seed: int = 202611,
) -> Dict[str, Any]:
    """
    Paired cross-seed shared-user cluster bootstrap:
      - Retains ALL non-empty groups (`gc >= 1.0`) in `min_g` inside every bootstrap replicate!
      - Computes paired 95% CIs for BOTH `Actionable Exposure` AND `All-Round Exposure`, plus `WG%` and `NDCG@10`.
    """
    rng = np.random.default_rng(seed)
    methods = list(method_seed_runs.keys())
    n_m = len(methods)
    n_seeds = len(method_seed_runs[methods[0]])

    if not is_synthetic:
        all_u = sorted({
            u for m in methods for sr in method_seed_runs[m]
            for u in (set(sr["user_clusters"].keys()) | set(sr["user_clusters_all_exp"].keys()))
        })
        u_to_pos = {u: i for i, u in enumerate(all_u)}
        n_c = len(all_u)
        u_grp = np.full(n_c, -1, dtype=int)
        for sr in method_seed_runs[methods[0]]:
            for u, recs in sr["user_clusters"].items():
                u_grp[u_to_pos[u]] = int(recs[0][4])

        H = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)
        E_act = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)
        S_init = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)
        N10 = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)
        C_act = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)
        E_all = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)
        C_all = np.zeros((n_m, n_seeds, n_c), dtype=np.float64)

        for mi, m in enumerate(methods):
            for si, sr in enumerate(method_seed_runs[m]):
                for u, recs in sr["user_clusters"].items():
                    p = u_to_pos[u]
                    H[mi, si, p] = sum(x[0] for x in recs)
                    E_act[mi, si, p] = sum(x[1] for x in recs)
                    S_init[mi, si, p] = sum(x[2] for x in recs)
                    N10[mi, si, p] = sum(x[3] for x in recs)
                    C_act[mi, si, p] = float(len(recs))
                for u, arecs in sr["user_clusters_all_exp"].items():
                    p = u_to_pos[u]
                    E_all[mi, si, p] = float(sum(arecs))
                    C_all[mi, si, p] = float(len(arecs))

        W_u = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_boot).T.astype(np.float64)
        nf = n_m * n_seeds
        tc_act = np.maximum(1.0, (np.ascontiguousarray(C_act.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot))
        tc_all = np.maximum(1.0, (np.ascontiguousarray(C_all.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot))
        th = (np.ascontiguousarray(H.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot)
        te_act = (np.ascontiguousarray(E_act.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot)
        te_all = (np.ascontiguousarray(E_all.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot)
        tsi = (np.ascontiguousarray(S_init.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot)
        tn10 = (np.ascontiguousarray(N10.reshape(nf, n_c)) @ W_u).reshape(n_m, n_seeds, n_boot)

        sc_cov = 100.0 * (th / tc_act)
        sc_exp_act = te_act / tc_act
        sc_exp_all = te_all / tc_all
        sc_ini = tsi / tc_act
        sc_n10 = tn10 / tc_act

        # Retain ALL non-empty groups (`gc >= 1.0`, zero `gc >= 10` threshold exclusion!)
        sc_wg = np.full((n_m, n_seeds, n_boot), np.inf, dtype=np.float64)
        for g in range(8):
            gm = u_grp == g
            if not np.any(gm):
                continue
            Wg = np.ascontiguousarray(W_u[gm, :])
            gc = (np.ascontiguousarray(C_act[:, :, gm].reshape(nf, -1)) @ Wg).reshape(n_m, n_seeds, n_boot)
            gh = (np.ascontiguousarray(H[:, :, gm].reshape(nf, -1)) @ Wg).reshape(n_m, n_seeds, n_boot)
            sc_wg = np.minimum(sc_wg, np.where(gc >= 1.0, 100.0 * (gh / np.maximum(1.0, gc)), np.inf))
        sc_wg = np.where(np.isinf(sc_wg), sc_cov, sc_wg)

        cov_b = np.mean(sc_cov, axis=1).T
        wg_b = np.mean(sc_wg, axis=1).T
        exp_act_b = np.mean(sc_exp_act, axis=1).T
        exp_all_b = np.mean(sc_exp_all, axis=1).T
        ini_b = np.mean(sc_ini, axis=1).T
        n10_b = np.mean(sc_n10, axis=1).T
    else:
        sb_cov = np.zeros((n_seeds, n_m, n_boot))
        sb_wg = np.full((n_seeds, n_m, n_boot), np.inf)
        sb_exp_act = np.zeros((n_seeds, n_m, n_boot))
        sb_exp_all = np.zeros((n_seeds, n_m, n_boot))
        sb_ini = np.zeros((n_seeds, n_m, n_boot))
        sb_n10 = np.zeros((n_seeds, n_m, n_boot))
        for si in range(n_seeds):
            u_list = sorted({
                u for m in methods
                for u in (set(method_seed_runs[m][si]["user_clusters"].keys()) | set(method_seed_runs[m][si]["user_clusters_all_exp"].keys()))
            })
            u_pos = {u: i for i, u in enumerate(u_list)}
            nu = len(u_list)
            g_arr = np.full(nu, -1, dtype=int)
            for u, recs in method_seed_runs[methods[0]][si]["user_clusters"].items():
                g_arr[u_pos[u]] = int(recs[0][4])
            Hm = np.zeros((n_m, nu))
            Em = np.zeros((n_m, nu))
            Eallm = np.zeros((n_m, nu))
            Im = np.zeros((n_m, nu))
            Nm = np.zeros((n_m, nu))
            Cm = np.zeros((n_m, nu))
            Callm = np.zeros((n_m, nu))
            for mi, m in enumerate(methods):
                for u, recs in method_seed_runs[m][si]["user_clusters"].items():
                    p = u_pos[u]
                    Hm[mi, p] = sum(x[0] for x in recs)
                    Em[mi, p] = sum(x[1] for x in recs)
                    Im[mi, p] = sum(x[2] for x in recs)
                    Nm[mi, p] = sum(x[3] for x in recs)
                    Cm[mi, p] = float(len(recs))
                for u, arecs in method_seed_runs[m][si]["user_clusters_all_exp"].items():
                    p = u_pos[u]
                    Eallm[mi, p] = float(sum(arecs))
                    Callm[mi, p] = float(len(arecs))
            Wu = rng.multinomial(nu, np.full(nu, 1.0 / nu), size=n_boot).T.astype(np.float64)
            tc = np.maximum(1.0, Cm @ Wu)
            tcall = np.maximum(1.0, Callm @ Wu)
            sb_cov[si] = 100.0 * ((Hm @ Wu) / tc)
            sb_exp_act[si] = (Em @ Wu) / tc
            sb_exp_all[si] = (Eallm @ Wu) / tcall
            sb_ini[si] = (Im @ Wu) / tc
            sb_n10[si] = (Nm @ Wu) / tc
            for g in range(8):
                gm = g_arr == g
                if not np.any(gm):
                    continue
                gc = Cm[:, gm] @ Wu[gm, :]
                gh = Hm[:, gm] @ Wu[gm, :]
                sb_wg[si] = np.minimum(sb_wg[si], np.where(gc >= 1.0, 100.0 * (gh / np.maximum(1.0, gc)), np.inf))
            sb_wg[si] = np.where(np.isinf(sb_wg[si]), sb_cov[si], sb_wg[si])
        s_ch = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        bi = np.arange(n_boot)[:, None]
        cov_b = np.mean(sb_cov[s_ch, :, bi], axis=1)
        wg_b = np.mean(sb_wg[s_ch, :, bi], axis=1)
        exp_act_b = np.mean(sb_exp_act[s_ch, :, bi], axis=1)
        exp_all_b = np.mean(sb_exp_all[s_ch, :, bi], axis=1)
        ini_b = np.mean(sb_ini[s_ch, :, bi], axis=1)
        n10_b = np.mean(sb_n10[s_ch, :, bi], axis=1)

    per_method: Dict[str, Any] = {}
    for mi, m in enumerate(methods):
        per_method[m] = {
            "cov_ci95": [round(float(np.percentile(cov_b[:, mi], 2.5)), 2), round(float(np.percentile(cov_b[:, mi], 97.5)), 2)],
            "wg_ci95": [round(float(np.percentile(wg_b[:, mi], 2.5)), 2), round(float(np.percentile(wg_b[:, mi], 97.5)), 2)],
            "wg_boot_mean": round(float(np.mean(wg_b[:, mi])), 2),
            "exp_act_ci95": [round(float(np.percentile(exp_act_b[:, mi], 2.5)), 2), round(float(np.percentile(exp_act_b[:, mi], 97.5)), 2)],
            "exp_all_ci95": [round(float(np.percentile(exp_all_b[:, mi], 2.5)), 2), round(float(np.percentile(exp_all_b[:, mi], 97.5)), 2)],
            "init_slate_ci95": [round(float(np.percentile(ini_b[:, mi], 2.5)), 2), round(float(np.percentile(ini_b[:, mi], 97.5)), 2)],
            "ndcg10_ci95": [round(float(np.percentile(n10_b[:, mi], 2.5)), 4), round(float(np.percentile(n10_b[:, mi], 97.5)), 4)],
        }

    paired_diff: Dict[str, Any] = {}
    if ref_method in methods:
        ri = methods.index(ref_method)
        for mi, m in enumerate(methods):
            if m == ref_method:
                continue
            d_exp_act = exp_act_b[:, ri] - exp_act_b[:, mi]
            d_exp_all = exp_all_b[:, ri] - exp_all_b[:, mi]
            d_ini = ini_b[:, ri] - ini_b[:, mi]
            d_wg = wg_b[:, ri] - wg_b[:, mi]
            d_n10 = n10_b[:, ri] - n10_b[:, mi]
            p_exp_act_2s = float(2.0 * min(np.mean(d_exp_act >= 0.0), np.mean(d_exp_act <= 0.0)))
            p_exp_all_2s = float(2.0 * min(np.mean(d_exp_all >= 0.0), np.mean(d_exp_all <= 0.0)))
            p_wg_2s = float(2.0 * min(np.mean(d_wg >= 0.0), np.mean(d_wg <= 0.0)))
            p_n10_2s = float(2.0 * min(np.mean(d_n10 >= 0.0), np.mean(d_n10 <= 0.0)))
            def _mc_tail_probability(diffs: np.ndarray) -> float:
                # Finite Monte Carlo resolution: zero observed tail draws do
                # not imply a zero tail probability. This remains a bootstrap
                # tail estimate, not an exact randomization-test p-value.
                tail = min(int(np.sum(diffs >= 0.0)), int(np.sum(diffs <= 0.0)))
                return min(1.0, 2.0 * (tail + 1.0) / (len(diffs) + 1.0))
            paired_diff[m] = {
                "delta_exp_act_mean": round(float(np.mean(d_exp_act)), 3),
                "delta_exp_act_ci95": [round(float(np.percentile(d_exp_act, 2.5)), 3), round(float(np.percentile(d_exp_act, 97.5)), 3)],
                "delta_exp_all_mean": round(float(np.mean(d_exp_all)), 3),
                "delta_exp_all_ci95": [round(float(np.percentile(d_exp_all, 2.5)), 3), round(float(np.percentile(d_exp_all, 97.5)), 3)],
                "delta_init_slate_ci95": [round(float(np.percentile(d_ini, 2.5)), 3), round(float(np.percentile(d_ini, 97.5)), 3)],
                "delta_wg_mean": round(float(np.mean(d_wg)), 2),
                "delta_wg_ci95": [round(float(np.percentile(d_wg, 2.5)), 2), round(float(np.percentile(d_wg, 97.5)), 2)],
                "delta_ndcg10_mean": round(float(np.mean(d_n10)), 4),
                "delta_ndcg10_ci95": [round(float(np.percentile(d_n10, 2.5)), 4), round(float(np.percentile(d_n10, 97.5)), 4)],
                "p_boot_exp_act_raw": round(min(1.0, p_exp_act_2s), 4),
                "p_boot_exp_all_raw": round(min(1.0, p_exp_all_2s), 4),
                "p_boot_wg_raw": round(min(1.0, p_wg_2s), 4),
                "p_boot_ndcg10_raw": round(min(1.0, p_n10_2s), 4),
                "p_boot_exp_act_mc": _mc_tail_probability(d_exp_act),
                "p_boot_exp_all_mc": _mc_tail_probability(d_exp_all),
                "p_boot_wg_mc": _mc_tail_probability(d_wg),
                "p_boot_ndcg10_mc": _mc_tail_probability(d_n10),
            }

    return {
        "cluster_unit": "two_stage_seed_x_user" if is_synthetic else "unique_real_user_across_all_5_seeds",
        "small_group_retention": "ALL non-empty groups (N_g >= 1, gc >= 1.0) retained in min_g",
        "n_boot": n_boot,
        "p_value_method": "Two-sided bootstrap tail proportions; *_mc adds one tail draw and uses B+1. These are not exact randomization p-values.",
        "per_method": per_method,
        "paired_diff_vs_ref": paired_diff,
    }


def build_temporal_boundary_preserving_resample(
    steps: Sequence[v2.AuditStep],
    rng: np.random.Generator,
    n_eval_eras: int = 4,
) -> List[v2.AuditStep]:
    """
    Strict Temporal-Boundary-Preserving User-Cluster Resampling:
      - Draws shared user multiplicities `M_u ~ Multinomial` across the entire stream.
      - Resamples STRICTLY WITHIN each isolated chronological era:
          Era 0: `[0, train_cut)` (burn-in quantile anchor prefix)
          Era 1: `[train_cut, warmup)` (probe allocation prefix)
          Eras 2..5: 4 contiguous chronological quartiles of `[warmup, T)`
      - Within each era, emits Pass 0 in chronological order, then Pass 1 in chronological order, etc.,
        matching the exact era length (`len(era)`), with a tail swap guard so adjacent identical impressions == 0.
      - Guarantees 0 cross-boundary leakage between `train_cut`, `warmup`, and `eval` sub-eras!
    """
    n_tot = len(steps)
    train_cut = int(0.10 * n_tot)
    warmup = int(0.20 * n_tot)
    eval_len = n_tot - warmup

    bounds = [0, train_cut, warmup]
    for k in range(1, n_eval_eras + 1):
        bounds.append(warmup + int(round(k * eval_len / n_eval_eras)))

    users = sorted({st.user_id for st in steps})
    u_to_i = {u: i for i, u in enumerate(users)}
    mults = rng.multinomial(len(users), np.full(len(users), 1.0 / len(users)))
    max_m = max(1, int(np.max(mults)))

    out_all: List[v2.AuditStep] = []
    for b_idx in range(len(bounds) - 1):
        s_lo, s_hi = bounds[b_idx], bounds[b_idx + 1]
        seg = steps[s_lo:s_hi]
        seg_len = len(seg)
        if seg_len == 0:
            continue
        passes: List[List[v2.AuditStep]] = [[] for _ in range(max_m)]
        for st in seg:
            m_u = int(mults[u_to_i[st.user_id]])
            for r in range(m_u):
                passes[r].append(st)
        flat_seg = [st for plist in passes for st in plist]
        # Match exact segment length (cyclic pad from Pass 0 if stochastic sum < seg_len, or slice to seg_len)
        while len(flat_seg) < seg_len:
            flat_seg.extend(seg[: (seg_len - len(flat_seg))])
        flat_seg = flat_seg[:seg_len]
        for i in range(len(flat_seg) - 1):
            if flat_seg[i].user_id == flat_seg[i + 1].user_id and np.array_equal(flat_seg[i].cands, flat_seg[i + 1].cands):
                swap_j = max(0, i - 11) if i >= 11 else min(seg_len - 1, i + 11)
                flat_seg[i + 1], flat_seg[swap_j] = flat_seg[swap_j], flat_seg[i + 1]
        out_all.extend(flat_seg)
    return out_all


def holm_bonferroni_adjust(raw_pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(raw_pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 4)
    return adj


def compute_matched_coverage_curve_v5(
    alpha_runs_by_method: Dict[str, Dict[float, List[Dict[str, Any]]]],
    target_cov: float,
    use_worst_group: bool = True,
    use_all_round_exposure: bool = False,
    n_boot: int = 600,
    seed: int = 202615,
) -> Dict[str, Any]:
    """Historical matched-coverage approximation, retained for compatibility.

    Its interpolation, assumed exposure endpoints and percentile bootstrap
    envelopes have NOT been established as exact or assumption-free 95%
    confidence bounds. In particular, a lower bound E(alpha_min) need not
    hold for an adaptive policy when its achieved-coverage curve is
    nonmonotone. The old `*_manski_*_ci95` names are legacy output keys only.
    V5.3 reporting must identify these as unvalidated historical quantities,
    not use them as confirmatory evidence or silently discard failed targets.
    """
    rng = np.random.default_rng(seed)
    methods = list(alpha_runs_by_method.keys())
    n_m = len(methods)
    alphas = sorted(alpha_runs_by_method[methods[0]].keys())  # ascending alpha: alphas[0] = 0.03 (highest coverage)
    n_a = len(alphas)
    n_seeds = len(alpha_runs_by_method[methods[0]][alphas[0]])

    all_u = sorted({
        u for m in methods for al in alphas for sr in alpha_runs_by_method[m][al]
        for u in (set(sr["user_clusters"].keys()) | set(sr["user_clusters_all_exp"].keys()))
    })
    u_pos = {u: i for i, u in enumerate(all_u)}
    n_u = len(all_u)
    u_grp = np.full(n_u, -1, dtype=int)
    for sr in alpha_runs_by_method[methods[0]][alphas[0]]:
        for u, recs in sr["user_clusters"].items():
            u_grp[u_pos[u]] = int(recs[0][4])

    H = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)
    E = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)
    C_act = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)
    C_exp = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)

    for mi, m in enumerate(methods):
        for ai, al in enumerate(alphas):
            for si, sr in enumerate(alpha_runs_by_method[m][al]):
                for u, recs in sr["user_clusters"].items():
                    p = u_pos[u]
                    H[mi, ai, si, p] = sum(x[0] for x in recs)
                    C_act[mi, ai, si, p] = float(len(recs))
                    if not use_all_round_exposure:
                        E[mi, ai, si, p] = sum(x[1] for x in recs)
                        C_exp[mi, ai, si, p] = float(len(recs))
                if use_all_round_exposure:
                    for u, arecs in sr["user_clusters_all_exp"].items():
                        p = u_pos[u]
                        E[mi, ai, si, p] = float(sum(arecs))
                        C_exp[mi, ai, si, p] = float(len(arecs))

    W_all = np.column_stack([
        np.ones(n_u, dtype=np.float64),
        rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=n_boot).T.astype(np.float64),
    ])
    n_cols = n_boot + 1
    nf = n_m * n_a * n_seeds
    tc_act = np.maximum(1.0, (np.ascontiguousarray(C_act.reshape(nf, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols))
    tc_exp = np.maximum(1.0, (np.ascontiguousarray(C_exp.reshape(nf, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols))
    th = (np.ascontiguousarray(H.reshape(nf, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols)
    te = (np.ascontiguousarray(E.reshape(nf, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols)

    sc_cov = 100.0 * (th / tc_act)
    sc_exp = te / tc_exp
    ys_all = np.mean(sc_exp, axis=2)

    if use_worst_group:
        sc_wg = np.full((n_m, n_a, n_seeds, n_cols), np.inf, dtype=np.float64)
        for g in range(8):
            gm = u_grp == g
            if not np.any(gm):
                continue
            Wg = np.ascontiguousarray(W_all[gm, :])
            gc = (np.ascontiguousarray(C_act[:, :, :, gm].reshape(nf, -1)) @ Wg).reshape(n_m, n_a, n_seeds, n_cols)
            gh = (np.ascontiguousarray(H[:, :, :, gm].reshape(nf, -1)) @ Wg).reshape(n_m, n_a, n_seeds, n_cols)
            sc_wg = np.minimum(sc_wg, np.where(gc >= 1.0, 100.0 * (gh / np.maximum(1.0, gc)), np.inf))
        sc_wg = np.where(np.isinf(sc_wg), sc_cov, sc_wg)
        xs_all = np.mean(sc_wg, axis=2)
    else:
        xs_all = np.mean(sc_cov, axis=2)

    def _strict_bracket_interp(x_arr: np.ndarray, y_arr: np.ndarray, targ: float) -> Optional[float]:
        if float(np.min(x_arr)) > targ or float(np.max(x_arr)) < targ:
            return None
        for j in range(len(x_arr) - 1, 0, -1):
            x_lo, x_hi = x_arr[j], x_arr[j - 1]
            if (x_lo <= targ <= x_hi) or (x_hi <= targ <= x_lo):
                if abs(x_hi - x_lo) < 1e-9:
                    return float(0.5 * (y_arr[j] + y_arr[j - 1]))
                w = (targ - x_lo) / (x_hi - x_lo)
                return float(y_arr[j] + w * (y_arr[j - 1] - y_arr[j]))
        return None

    point_interp: Dict[str, Optional[float]] = {}
    achieved_ranges: Dict[str, List[float]] = {}
    curve_points: Dict[str, List[Dict[str, float]]] = {}
    is_monotone: Dict[str, bool] = {}
    unattainable_boot_pct: Dict[str, float] = {}
    boot_lo: Dict[str, np.ndarray] = {}
    boot_hi: Dict[str, np.ndarray] = {}
    boot_raw: Dict[str, np.ndarray] = {}
    manski_method_ci95: Dict[str, List[float]] = {}

    for mi, m in enumerate(methods):
        xs_pt = xs_all[mi, :, 0]
        ys_pt = ys_all[mi, :, 0]
        achieved_ranges[m] = [round(float(np.min(xs_pt)), 2), round(float(np.max(xs_pt)), 2)]
        curve_points[m] = [
            {"alpha": float(alphas[ai]), "achieved_cov_pct": round(float(xs_pt[ai]), 2), "exposure": round(float(ys_pt[ai]), 2)}
            for ai in range(n_a)
        ]
        is_monotone[m] = bool(np.all(np.diff(xs_pt) <= 0.15))

        pt_val = _strict_bracket_interp(xs_pt, ys_pt, target_cov)
        point_interp[m] = round(pt_val, 2) if pt_val is not None else None

        b_raw = np.full(n_boot, np.nan)
        b_lo = np.zeros(n_boot)
        b_hi = np.zeros(n_boot)
        for b in range(1, n_cols):
            xb = xs_all[mi, :, b]
            yb = ys_all[mi, :, b]
            bv = _strict_bracket_interp(xb, yb, target_cov)
            if bv is not None:
                b_raw[b - 1] = bv
                b_lo[b - 1] = bv
                b_hi[b - 1] = bv
            elif float(np.max(xb)) < target_cov:
                # Target exceeds max achieved coverage on grid: required exposure lies in [max_grid_exp, 24.0]!
                b_lo[b - 1] = float(np.max(yb))
                b_hi[b - 1] = 24.0
            else:
                # Target lies below min achieved coverage on grid: required exposure lies in [1.0, min_grid_exp]
                b_lo[b - 1] = 1.0
                b_hi[b - 1] = float(np.min(yb))

        unattainable_boot_pct[m] = round(100.0 * float(np.mean(np.isnan(b_raw))), 2)
        boot_raw[m] = b_raw
        boot_lo[m] = b_lo
        boot_hi[m] = b_hi
        manski_method_ci95[m] = [round(float(np.percentile(b_lo, 2.5)), 2), round(float(np.percentile(b_hi, 97.5)), 2)]

    manski_diff_gd_ci95 = None
    cond_subset_diff_gd = None
    both_att_pct = None
    if "HonestSlate-V5" in boot_raw and "Group-Direct-Watch-ACI" in boot_raw:
        # Historical percentile envelope; inferential coverage is unvalidated.
        d_lower = boot_lo["HonestSlate-V5"] - boot_hi["Group-Direct-Watch-ACI"]
        d_upper = boot_hi["HonestSlate-V5"] - boot_lo["Group-Direct-Watch-ACI"]
        manski_diff_gd_ci95 = [round(float(np.percentile(d_lower, 2.5)), 3), round(float(np.percentile(d_upper, 97.5)), 3)]

        r_hs = boot_raw["HonestSlate-V5"]
        r_gd = boot_raw["Group-Direct-Watch-ACI"]
        both_ok = (~np.isnan(r_hs)) & (~np.isnan(r_gd))
        both_att_pct = round(100.0 * float(np.mean(both_ok)), 2)
        if np.sum(both_ok) >= 30:
            d_sub = r_hs[both_ok] - r_gd[both_ok]
            cond_subset_diff_gd = [round(float(np.percentile(d_sub, 2.5)), 3), round(float(np.percentile(d_sub, 97.5)), 3)]

    return {
        "validity_status": "legacy_unvalidated_matched_coverage_approximation",
        "target_cov": target_cov,
        "metric": "worst_group_pct" if use_worst_group else "coverage_pct",
        "exposure_denominator": "all_rounds" if use_all_round_exposure else "actionable_rounds",
        "achieved_range": achieved_ranges,
        "curve_monotone_in_alpha": is_monotone,
        "curve_points": curve_points,
        "interpolated_exposure": point_interp,
        "unconditional_manski_ci95": manski_method_ci95,
        "unattainable_bootstrap_replicates_pct": unattainable_boot_pct,
        "delta_v5_minus_gd": round(point_interp["HonestSlate-V5"] - point_interp["Group-Direct-Watch-ACI"], 2)
        if (point_interp.get("HonestSlate-V5") is not None and point_interp.get("Group-Direct-Watch-ACI") is not None)
        else None,
        "unconditional_manski_delta_v5_minus_gd_ci95": manski_diff_gd_ci95,
        "conditional_mutually_attainable_subset_range": cond_subset_diff_gd,
        "paired_both_attainable_boot_pct": both_att_pct,
    }
