#!/usr/bin/env python3
"""
HonestSlate V4 Methodological Verification & Audit Engine (Version 4.0.0-audit)
Preserves V1 (`results_v1_preserved/`), V2 (`results_v2_audit/`), and V3 (`results_v3_audit/`) untouched,
and implements all 7 Round-3 verification requirements:
  1. Complete Bandit-DR theorem diagnostics: per-group M_g^{warm}, M_g, N_g, realized threshold excursion
     and displacement, deterministic upper wall, and numerical Session-Act / Bandit-DR (Azuma-Hoeffding &
     Freedman) coverage bounds at delta = 0.05 for both S_t^{cal} and S_t^{served}, flagging vacuous bounds.
  2. Strict Read-Guarded `BanditSlateEnv` blocking all direct attribute reads of hidden arrays outside
     `observe_served_slate(served_idx)`, supporting adversarial hidden-label mutation isolation tests.
  3. Predefined Bandit-DR exploration-rate sweep (`eps_explore` in {0.03, 0.06, 0.10, 0.15, 0.25}),
     leak-free warmup `eps_explore` selection, and extended alpha sweeps ({0.14, 0.10, 0.07, 0.05, 0.03})
     across weak worst-group datasets (`mind`, `ml-1m`, `lastfm`) + `kuairec` & `jester`.
  4. Rigorous Paired Cross-Seed Shared-User Cluster Bootstrap (`compute_paired_shared_user_bootstrap`):
     - Clusters at the unique real `user_id` level simultaneously across all 5 seeds and all methods
       (preserving cross-seed user dependence AND exact method pairing; uses `(seed, user_id)` + two-stage
       seed resampling on Synthetic where each seed simulates a distinct user population).
     - Recomputes `min_g Cov_g^{*(b)}` INSIDE every bootstrap replicate (documenting concave-minimum downward
       shift rather than fixing g*_s).
     - Computes paired 95% CIs on `Delta Slate = Slate(HonestSlate) - Slate(Comparator)`, including
       per-replicate interpolated matched-coverage slate differences.
     - Explicitly separates trajectory-conditional bootstrap CIs from end-to-end learner-rerun user-block bootstrap.
  5. Equalized Warmup-Prefix `tau_0` Selection (`select_warmup_tau0`) over {0.40, 0.65, 0.90, 1.20, 1.50}
     applied identically to every threshold baseline using strictly regime-observable warmup feedback.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import honestslate_q1 as _hq_bb
import honestslate_v2_audit as v2

CODE_VERSION = "4.0.0-audit"
TAU0_CANDIDATE_GRID: Tuple[float, ...] = (0.40, 0.65, 0.90, 1.20, 1.50)
EPS_EXPLORE_GRID: Tuple[float, ...] = (0.03, 0.06, 0.10, 0.15, 0.25)

THRESHOLD_TUNABLE_METHODS = {
    "Click-ACI",
    "Watch-ACI",
    "Direct-Watch-ACI",
    "AgACI",
    "Group-Watch-ACI",
    "Group-Direct-Watch-ACI",
    "HonestSlate",
}

ADAPTIVE_BANDIT_METHODS = {
    "Watch-ACI",
    "Direct-Watch-ACI",
    "AgACI",
    "Group-MVP",
    "Group-Watch-ACI",
    "Group-Direct-Watch-ACI",
    "HonestSlate",
}

_TAU0_CACHE: Dict[Tuple[Any, ...], Tuple[float, Dict[float, float]]] = {}


class BanditSlateEnv:
    """
    Read-guarded bandit environment: hidden click and satisfaction vectors are stored inside a private closure
    rather than instance attributes, so learner code cannot read outcomes outside `observe_served_slate(served_idx)`.
    Supports optional `unexposed_mutator` for automated hidden-label invariance testing (Requirement 2).
    """

    __slots__ = ("user_id", "user_group", "orth_group", "cands", "propensities", "_obs_fn")

    def __init__(
        self,
        step: v2.AuditStep,
        unexposed_mutator: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.user_id: int = int(step.user_id)
        self.user_group: int = int(step.user_group)
        self.orth_group: int = int(step.orth_group)
        self.cands: np.ndarray = step.cands
        self.propensities: np.ndarray = step.propensities

        clicks_priv = step.clicks
        watch_priv = step.watch_sat
        n_pool = len(clicks_priv)

        if unexposed_mutator is None:
            def _observe_fast(served_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                s_idx = np.asarray(served_idx, dtype=int)
                if len(s_idx) > 0 and (s_idx.min() < 0 or s_idx.max() >= n_pool):
                    raise IndexError("served_idx out of candidate pool bounds")
                obs_c = clicks_priv[s_idx]
                obs_w = obs_c * watch_priv[s_idx]
                return obs_c, obs_w

            self._obs_fn = _observe_fast
        else:
            def _observe_mut(served_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                s_idx = np.asarray(served_idx, dtype=int)
                if len(s_idx) > 0 and (s_idx.min() < 0 or s_idx.max() >= n_pool):
                    raise IndexError("served_idx out of candidate pool bounds")
                exposed_mask = np.zeros(n_pool, dtype=bool)
                exposed_mask[s_idx] = True
                c_work, w_work = unexposed_mutator(clicks_priv.copy(), watch_priv.copy(), exposed_mask)
                obs_c = c_work[s_idx]
                obs_w = obs_c * w_work[s_idx]
                return obs_c, obs_w

            self._obs_fn = _observe_mut

    def observe_served_slate(self, served_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return click c_{t,i} and post-click satisfaction c_{t,i} * y_{t,i} strictly for i in served_idx."""
        return self._obs_fn(served_idx)


def compute_group_coverage_bounds(
    M_warm: int,
    M_eval: int,
    N_act: int,
    B: float,
    eta0: float,
    alpha: float = 0.10,
    eps_explore: float = 0.06,
    p_warm: float = 0.35,
    delta: float = 0.05,
    realized_disp: float = 0.0,
) -> Dict[str, Any]:
    if N_act <= 0:
        return {"vacuous_session": True, "vacuous_bandit_hoeffding": True, "vacuous_bandit_freedman": True}

    sess_bound = (2.0 * B + eta0) / (eta0 * N_act)
    realized_term = realized_disp / (eta0 * N_act)

    gamma_cal = ((1.0 - alpha) - eps_explore) / (1.0 - eps_explore)
    p_min = min(p_warm, eps_explore)
    ln_term = math.log(6.0 / delta)

    # (a) Azuma-Hoeffding (conditional range <= 1/p_t)
    W_hoeff = math.sqrt(0.5 * ln_term * ((M_warm / (p_warm ** 2)) + (M_eval / (eps_explore ** 2))))
    U_hoeff = (1.0 / eps_explore) * math.sqrt(0.5 * M_eval * ln_term)
    disp_bound_hoeff = (2.0 * B) / (eta0 * N_act) + (1.0 - alpha + gamma_cal) / (p_min * N_act) + (2.0 * gamma_cal * W_hoeff) / N_act
    cal_bound_hoeff = disp_bound_hoeff + (gamma_cal * U_hoeff) / N_act
    probe_coupling = math.sqrt(ln_term / (2.0 * N_act))
    served_bound_hoeff = (1.0 - eps_explore) * cal_bound_hoeff + probe_coupling

    # (b) Sharper Freedman / Doob submartingale bound (conditional var <= (1-p_t)/p_t, |Delta_t| <= (1-p_min)/p_min)
    V_tot = ((1.0 - p_warm) / p_warm) * M_warm + ((1.0 - eps_explore) / eps_explore) * M_eval
    K_tot = (1.0 - p_min) / p_min
    W_freed = math.sqrt(2.0 * V_tot * ln_term) + (2.0 * K_tot * ln_term) / 3.0

    V_eval = ((1.0 - eps_explore) / eps_explore) * M_eval
    K_eval = (1.0 - eps_explore) / eps_explore
    U_freed = math.sqrt(2.0 * V_eval * ln_term) + (2.0 * K_eval * ln_term) / 3.0

    disp_bound_freed = (2.0 * B) / (eta0 * N_act) + (1.0 - alpha + gamma_cal) / (p_min * N_act) + (2.0 * gamma_cal * W_freed) / N_act
    cal_bound_freed = disp_bound_freed + (gamma_cal * U_freed) / N_act
    served_bound_freed = (1.0 - eps_explore) * cal_bound_freed + probe_coupling

    proj_cal_freed = (2.0 * B) / (eta0 * N_act) + (gamma_cal * U_freed) / N_act
    proj_served_freed = (1.0 - eps_explore) * proj_cal_freed + probe_coupling

    return {
        "M_warm": int(M_warm),
        "M_eval": int(M_eval),
        "N_act": int(N_act),
        "realized_disp_over_etaN_pct": round(100.0 * realized_term, 2),
        "session_act_bound_pct": round(100.0 * sess_bound, 2),
        "vacuous_session": bool(sess_bound >= 1.0),
        "bandit_cal_hoeffding_pct": round(100.0 * cal_bound_hoeff, 2),
        "bandit_served_hoeffding_pct": round(100.0 * served_bound_hoeff, 2),
        "vacuous_bandit_hoeffding": bool(served_bound_hoeff >= 1.0),
        "bandit_cal_freedman_pct": round(100.0 * cal_bound_freed, 2),
        "bandit_served_freedman_pct": round(100.0 * served_bound_freed, 2),
        "bandit_served_projected_freedman_pct": round(100.0 * proj_served_freed, 2),
        "vacuous_bandit_freedman": bool(served_bound_freed >= 1.0),
    }


def _execute_stream(
    method: str,
    steps: Sequence[v2.AuditStep],
    n_u: int,
    n_i: int,
    warm: Any,
    dis0: np.ndarray,
    clk0: np.ndarray,
    orth_group_names: Dict[int, str],
    warmup: int,
    train_cut: int,
    backbone_name: str = "mf",
    seed: int = 42,
    target_alpha: float = 0.10,
    feedback_mode: str = "session_act",
    tau_init: float = 1.50,
    eta0: Optional[float] = None,
    lambda_cb: float = 2.1,
    shrinkage_mode: str = "centered",
    weight_mode: str = "none",
    use_group_tau: bool = True,
    nonempty_fallback: bool = False,
    prop_corrupt: str = "none",
    eps_explore: float = 0.06,
    collect_user_clusters: bool = True,
    unexposed_mutator: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    warmup_only: bool = False,
    record_isolation_trace: bool = False,
) -> Dict[str, Any]:
    if eta0 is None:
        eta0 = 0.08 if feedback_mode == "bandit_dr" else 0.15

    bb = _hq_bb.make_backbone(backbone_name, n_u, n_i, seed=seed, warm=warm)
    rng = np.random.default_rng(seed + 999)
    exp_rng = np.random.default_rng(seed + 5555)
    noise_rng = np.random.default_rng(seed + 7777)

    item_prop_mult = np.ones(n_i, dtype=np.float64)
    if prop_corrupt == "noise_0.7":
        item_prop_mult = np.exp(noise_rng.normal(0.0, 0.7, size=n_i))
    elif prop_corrupt == "noise_1.8":
        item_prop_mult = np.exp(noise_rng.normal(0.0, 1.8, size=n_i))

    alpha_ts = np.ones(n_i, dtype=np.float64)
    beta_ts = np.ones(n_i, dtype=np.float64)
    cal_buffer: List[float] = []
    q_split = tau_init

    tau_global = float(tau_init)
    group_tau = np.full(8, float(tau_init), dtype=np.float64)
    tau_start_at_eval: Optional[np.ndarray] = None
    tau_min_seen = np.full(8, float(tau_init), dtype=np.float64)
    tau_max_seen = np.full(8, float(tau_init), dtype=np.float64)

    group_warm_M = np.zeros(8, dtype=int)
    group_eval_M = np.zeros(8, dtype=int)
    group_eval_N = np.zeros(8, dtype=int)

    pi_miss_global = 0.75
    pi_miss_group = np.full(8, 0.75, dtype=np.float64)
    target_cal_bandit = ((1.0 - target_alpha) - eps_explore) / (1.0 - eps_explore)

    ag_gammas = np.array([0.02, 0.05, 0.10, 0.20, 0.35])
    ag_taus = np.full(len(ag_gammas), float(tau_init))
    ag_weights = np.ones(len(ag_gammas)) / len(ag_gammas)

    mvp_grid = np.linspace(-5.0, 7.0, 49)
    mvp_cum_err = np.zeros((8, len(mvp_grid)), dtype=np.float64)
    mvp_counts = np.ones(8, dtype=np.float64)

    cb_dis = dis0.copy()
    cb_clk = clk0.copy()
    g_dis = 2.0 + float(np.sum(dis0))
    g_clk = 5.0 + float(np.sum(clk0))
    m0_shrink = 3.5
    ipw_mean = 1.0
    logit_std_ema = 1.20
    B_bound = 12.0 + (lambda_cb if method == "HonestSlate" else 0.0)

    warm_half = warmup // 2
    warm_obs_hits = 0.0
    warm_obs_act = 0.0
    warm_served_sizes: List[float] = []
    warm_group_hits = np.zeros(8, dtype=np.float64)
    warm_group_act = np.zeros(8, dtype=np.float64)

    hits_eval: List[float] = []
    cal_hits_eval: List[float] = []
    uncond_hits_eval: List[float] = []
    empty_eval: List[float] = []
    sizes_served_eval: List[float] = []
    sizes_cal_eval: List[float] = []
    ndcg_eval: List[float] = []
    prec_eval: List[float] = []
    util_eval: List[float] = []
    latencies_us: List[float] = []

    group_hits: Dict[int, List[float]] = {g: [] for g in range(8)}
    group_cal_hits: Dict[int, List[float]] = {g: [] for g in range(8)}
    orth_hits: Dict[int, List[float]] = {og: [] for og in orth_group_names}
    user_cluster_records: Dict[int, List[Tuple[float, float, int]]] = {}

    step_cov_trace = np.full(len(steps), np.nan, dtype=np.float64)
    step_size_trace = np.full(len(steps), np.nan, dtype=np.float64)

    iso_logits_trace: List[np.ndarray] = []
    iso_served_trace: List[np.ndarray] = []
    iso_tau_trace: List[np.ndarray] = []

    end_idx = warmup if warmup_only else len(steps)
    active_mut = unexposed_mutator if feedback_mode == "bandit_dr" else None

    for idx in range(end_idx):
        raw_step = steps[idx]
        if idx == warmup:
            tau_start_at_eval = group_tau.copy()

        env = BanditSlateEnv(raw_step, unexposed_mutator=active_mut)
        t_step0 = time.perf_counter()
        raw_logits = bb.logits(env.user_id, env.cands)
        raw_scores = 1.0 / (1.0 + np.exp(-raw_logits))
        logit_std_ema = 0.99 * logit_std_ema + 0.01 * max(0.25, float(np.std(raw_logits)))
        g = env.user_group

        if idx < warmup:
            group_warm_M[g] += 1
        else:
            group_eval_M[g] += 1

        eff_for_trace = raw_logits
        if method == "Top-5":
            cal_idx = np.argsort(-raw_logits)[:5]
        elif method == "Thompson-Top-5":
            ts_draw = rng.beta(alpha_ts[env.cands], beta_ts[env.cands])
            cal_idx = np.argsort(-(0.65 * raw_scores + 0.35 * ts_draw))[:5]
        elif method in ("Click-Split-CP", "Watch-Split-CP"):
            if idx < warmup:
                cal_idx = np.argsort(-raw_logits)[: (10 if method == "Watch-Split-CP" else 6)]
            else:
                cal_idx = np.where(-raw_logits <= q_split)[0]
                if nonempty_fallback and len(cal_idx) == 0:
                    cal_idx = np.array([int(np.argmax(raw_logits))])
                cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method in ("Click-ACI", "Watch-ACI", "Direct-Watch-ACI"):
            cal_idx = np.where(-raw_logits <= tau_global)[0]
            if nonempty_fallback and len(cal_idx) == 0:
                cal_idx = np.array([int(np.argmax(raw_logits))])
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method == "AgACI":
            thr = float(ag_weights @ ag_taus)
            cal_idx = np.where(-raw_logits <= thr)[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method == "Group-MVP":
            avg_err = np.abs(mvp_cum_err[g] / mvp_counts[g])
            thr = float(mvp_grid[int(np.argmin(avg_err))])
            cal_idx = np.where(-raw_logits <= thr)[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method in ("Group-Watch-ACI", "Group-Direct-Watch-ACI"):
            thr = group_tau[g]
            cal_idx = np.where(-raw_logits <= thr)[0]
            cal_idx = cal_idx[np.argsort(-raw_logits[cal_idx])]
        elif method == "HonestSlate":
            if shrinkage_mode == "none":
                eff_logits = raw_logits
            elif shrinkage_mode == "uncentered":
                unc_delta = cb_dis[env.cands] / (cb_clk[env.cands] + m0_shrink)
                eff_logits = raw_logits - lambda_cb * unc_delta
            elif shrinkage_mode == "centered":
                bar_delta = g_dis / g_clk
                cent_delta = (cb_dis[env.cands] - cb_clk[env.cands] * bar_delta) / (cb_clk[env.cands] + m0_shrink)
                eff_logits = raw_logits - lambda_cb * cent_delta
            elif shrinkage_mode == "logit_norm":
                bar_delta = g_dis / g_clk
                cent_delta = (cb_dis[env.cands] - cb_clk[env.cands] * bar_delta) / (cb_clk[env.cands] + m0_shrink)
                eff_logits = raw_logits - (1.75 * logit_std_ema) * cent_delta
            else:
                raise ValueError(shrinkage_mode)
            eff_for_trace = eff_logits
            thr = group_tau[g] if use_group_tau else tau_global
            cal_idx = np.where(-eff_logits <= thr)[0]
            if nonempty_fallback and len(cal_idx) == 0:
                cal_idx = np.array([int(np.argmax(eff_logits))])
            cal_idx = cal_idx[np.argsort(-eff_logits[cal_idx])]
        else:
            raise ValueError(f"Unknown method {method}")

        p_probe = (0.35 if idx < warmup else eps_explore) if (feedback_mode == "bandit_dr" and method in ADAPTIVE_BANDIT_METHODS) else 0.0
        z_probe = bool(p_probe > 0.0 and exp_rng.random() < p_probe)
        served_idx = np.arange(len(env.cands), dtype=int) if z_probe else cal_idx

        obs_clicks, obs_watch = env.observe_served_slate(served_idx)
        h_served = 1.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 0.0

        if z_probe:
            cal_watch = obs_watch[cal_idx] if len(cal_idx) > 0 else np.array([])
            h_cal = 1.0 if (len(cal_watch) > 0 and np.max(cal_watch) > 0.5) else 0.0
            a_full_obs: Optional[float] = h_served
        else:
            h_cal = h_served
            a_full_obs = h_served if len(cal_idx) == len(env.cands) else None

        obs_items = env.cands[served_idx]
        raw_p = env.propensities[served_idx]
        if prop_corrupt == "inverted":
            obs_props = np.clip(1.03 - raw_p, 0.03, 1.0)
        elif prop_corrupt in ("noise_0.7", "noise_1.8"):
            obs_props = np.clip(raw_p * item_prop_mult[obs_items], 0.02, 1.0)
        else:
            obs_props = raw_p

        session_act_bit: Optional[bool] = None
        if feedback_mode == "session_act":
            session_act_bit = bool(np.sum(raw_step.watch_sat) > 0.5)

        def get_bandit_a_hat(use_grp: bool) -> float:
            nonlocal pi_miss_global
            if h_cal > 0.5:
                return 1.0
            if len(cal_idx) == len(env.cands):
                assert a_full_obs is not None
                return float(a_full_obs)
            prior_pi = float(pi_miss_group[g] if use_grp else pi_miss_global)
            a_est = (prior_pi + (float(a_full_obs) - prior_pi) / p_probe) if z_probe else prior_pi
            if z_probe:
                assert a_full_obs is not None
                if use_grp:
                    pi_miss_group[g] = 0.92 * pi_miss_group[g] + 0.08 * float(a_full_obs)
                else:
                    pi_miss_global = 0.95 * pi_miss_global + 0.05 * float(a_full_obs)
            return a_est

        a_hat_used: Optional[float] = None

        if method == "Top-5":
            bb.update(env.user_id, obs_items, obs_clicks)
        elif method == "Thompson-Top-5":
            alpha_ts[obs_items] += obs_clicks
            beta_ts[obs_items] += 1.0 - obs_clicks
            bb.update(env.user_id, obs_items, obs_clicks)
        elif method == "Click-Split-CP":
            if idx < train_cut:
                bb.update(env.user_id, obs_items, obs_clicks)
            elif idx < warmup:
                pos = np.where(obs_clicks > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[served_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(np.quantile(cal_buffer, min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer)))))
            else:
                bb.update(env.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Watch-Split-CP":
            if idx < train_cut:
                bb.update(env.user_id, obs_items, obs_watch)
            elif idx < warmup:
                pos = np.where(obs_watch > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[served_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(np.quantile(cal_buffer, min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer)))))
            else:
                bb.update(env.user_id, obs_items[:5], obs_watch[:5])
        elif method == "Click-ACI":
            c_miss = 0.0 if (len(obs_clicks) > 0 and np.max(obs_clicks) > 0.5) else 1.0
            tau_global = tau_global + eta0 * (c_miss - target_alpha)
            bb.update(env.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Watch-ACI":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=False)
                tau_global = tau_global + eta0 * (target_cal_bandit * a_hat_used - h_cal)
            elif session_act_bit:
                tau_global = tau_global + eta0 * ((1.0 - h_cal) - target_alpha)
            bb.update(env.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Direct-Watch-ACI":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=False)
                tau_global = tau_global + eta0 * (target_cal_bandit * a_hat_used - h_cal)
            elif session_act_bit:
                tau_global = tau_global + eta0 * ((1.0 - h_cal) - target_alpha)
            bb.update(env.user_id, obs_items, obs_watch, lr=0.065)
        elif method == "AgACI":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=False)
                if h_cal > 0.5 or z_probe:
                    if not (z_probe and (a_full_obs is not None and a_full_obs < 0.5)):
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
            bb.update(env.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Group-MVP":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=True)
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
            bb.update(env.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Group-Watch-ACI":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=True)
                group_tau[g] = group_tau[g] + eta0 * (target_cal_bandit * a_hat_used - h_cal)
            elif session_act_bit:
                group_tau[g] = group_tau[g] + eta0 * ((1.0 - h_cal) - target_alpha)
            bb.update(env.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Group-Direct-Watch-ACI":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=True)
                group_tau[g] = group_tau[g] + eta0 * (target_cal_bandit * a_hat_used - h_cal)
            elif session_act_bit:
                group_tau[g] = group_tau[g] + eta0 * ((1.0 - h_cal) - target_alpha)
            bb.update(env.user_id, obs_items, obs_watch, lr=0.065)
        elif method == "HonestSlate":
            if feedback_mode == "bandit_dr":
                a_hat_used = get_bandit_a_hat(use_grp=use_group_tau)
                if use_group_tau:
                    upd = group_tau[g] + eta0 * (target_cal_bandit * a_hat_used - h_cal)
                    group_tau[g] = max(-B_bound, upd) if nonempty_fallback else upd
                else:
                    tau_global = tau_global + eta0 * (target_cal_bandit * a_hat_used - h_cal)
            elif session_act_bit:
                if use_group_tau:
                    upd = group_tau[g] + eta0 * ((1.0 - h_cal) - target_alpha)
                    group_tau[g] = max(-B_bound, upd) if nonempty_fallback else upd
                else:
                    tau_global = tau_global + eta0 * ((1.0 - h_cal) - target_alpha)

            if len(obs_props) > 0 and weight_mode != "none":
                if weight_mode == "tempered":
                    ripw = np.minimum(4.0, 1.0 / np.sqrt(np.maximum(0.04, obs_props)))
                    ipw_mean = 0.98 * ipw_mean + 0.02 * float(np.mean(ripw))
                    sw = ripw / max(1e-6, ipw_mean)
                elif weight_mode == "clipped_ipw":
                    ripw = np.minimum(10.0, 1.0 / np.maximum(0.04, obs_props))
                    ipw_mean = 0.98 * ipw_mean + 0.02 * float(np.mean(ripw))
                    sw = ripw / max(1e-6, ipw_mean)
                else:
                    raise ValueError(weight_mode)
            else:
                sw = np.ones_like(obs_clicks)

            cm = obs_clicks > 0.5
            if np.any(cm):
                ci = obs_items[cm]
                dis = 1.0 - obs_watch[cm]
                wc = sw[cm]
                cb_dis[ci] = 0.995 * cb_dis[ci] + wc * dis
                cb_clk[ci] = 0.995 * cb_clk[ci] + wc
                g_dis = 0.999 * g_dis + float(np.sum(wc * dis))
                g_clk = 0.999 * g_clk + float(np.sum(wc))
            bb.update(env.user_id, obs_items, obs_clicks, weights=sw if weight_mode != "none" else None, lr=0.065)

        tau_min_seen = np.minimum(tau_min_seen, group_tau)
        tau_max_seen = np.maximum(tau_max_seen, group_tau)

        if record_isolation_trace:
            iso_logits_trace.append(eff_for_trace.copy())
            iso_served_trace.append(served_idx.copy())
            iso_tau_trace.append(group_tau.copy() if use_group_tau else np.array([tau_global]))

        if warm_half <= idx < warmup:
            warm_served_sizes.append(float(len(served_idx)))
            if feedback_mode == "session_act":
                if session_act_bit:
                    warm_obs_hits += h_served
                    warm_obs_act += 1.0
                    warm_group_hits[g] += h_served
                    warm_group_act[g] += 1.0
            else:
                a_w = a_hat_used if a_hat_used is not None else (1.0 if h_served > 0.5 else 0.75)
                warm_obs_hits += h_served
                warm_obs_act += a_w
                warm_group_hits[g] += h_served
                warm_group_act[g] += a_w

        if idx >= warmup:
            latencies_us.append((time.perf_counter() - t_step0) * 1e6)

        if not warmup_only and idx >= warmup:
            gt_actionable = bool(np.sum(raw_step.watch_sat) > 0.5)
            uncond_hits_eval.append(h_served)
            if gt_actionable:
                hits_eval.append(h_served)
                cal_hits_eval.append(h_cal)
                empty_eval.append(1.0 if len(served_idx) == 0 else 0.0)
                sizes_served_eval.append(float(len(served_idx)))
                sizes_cal_eval.append(float(len(cal_idx)))
                ndcg_eval.append(_hq_bb.compute_ndcg(raw_step.watch_sat, served_idx) if len(served_idx) > 0 else 0.0)
                prec_eval.append(100.0 * float(np.mean(raw_step.watch_sat[served_idx])) if len(served_idx) > 0 else 0.0)
                util_eval.append(float(np.sum(raw_step.watch_sat[served_idx]) - 0.05 * len(served_idx)))
                group_hits[g].append(h_served)
                group_cal_hits[g].append(h_cal)
                group_eval_N[g] += 1
                if raw_step.orth_group in orth_hits:
                    orth_hits[raw_step.orth_group].append(h_served)
                if collect_user_clusters:
                    user_cluster_records.setdefault(raw_step.user_id, []).append((h_served, float(len(served_idx)), g))
                step_cov_trace[idx] = h_served
                step_size_trace[idx] = float(len(served_idx))

    if warmup_only:
        warm_cov = float(np.clip(warm_obs_hits / max(1.0, warm_obs_act), 0.0, 1.0))
        warm_mean_slate = float(np.mean(warm_served_sizes)) if warm_served_sizes else 12.0
        valid_wg = [
            float(np.clip(warm_group_hits[g] / warm_group_act[g], 0.0, 1.0))
            for g in range(8)
            if warm_group_act[g] >= 8.0
        ]
        warm_wg = min(valid_wg) if valid_wg else warm_cov
        return {
            "warm_cov": warm_cov,
            "warm_wg": warm_wg,
            "warm_mean_slate": warm_mean_slate,
        }

    cov_pct = 100.0 * float(np.mean(hits_eval))
    per_group_cov = {g: 100.0 * float(np.mean(v)) for g, v in group_hits.items() if len(v) >= 10}
    per_group_cal_cov = {g: 100.0 * float(np.mean(v)) for g, v in group_cal_hits.items() if len(v) >= 10}
    worst_g_pct = float(min(per_group_cov.values()))
    orth_cov = {orth_group_names[og]: round(100.0 * float(np.mean(v)), 2) for og, v in orth_hits.items() if len(v) >= 10}

    max_telescoping_check_err = 0.0
    per_group_disp: Dict[int, float] = {}
    if tau_start_at_eval is not None:
        for g in range(8):
            disp = abs(float(group_tau[g] - tau_start_at_eval[g]))
            per_group_disp[g] = disp
            if (
                feedback_mode == "session_act"
                and method in ("Group-Watch-ACI", "Group-Direct-Watch-ACI", "HonestSlate")
                and use_group_tau
                and not nonempty_fallback
                and group_eval_N[g] > 0
                and g in per_group_cov
            ):
                lhs = abs(per_group_cov[g] / 100.0 - (1.0 - target_alpha))
                rhs = disp / (eta0 * group_eval_N[g])
                max_telescoping_check_err = max(max_telescoping_check_err, abs(lhs - rhs))

    out: Dict[str, Any] = {
        "tau_init_used": float(tau_init),
        "eps_explore_used": float(eps_explore) if feedback_mode == "bandit_dr" else 0.0,
        "eta0_used": float(eta0),
        "B_bound": float(B_bound),
        "metrics": {
            "coverage_pct": cov_pct,
            "cal_only_coverage_pct": 100.0 * float(np.mean(cal_hits_eval)),
            "uncond_hit_pct": 100.0 * float(np.mean(uncond_hits_eval)),
            "cal_err_pct": abs(cov_pct - 100.0 * (1.0 - target_alpha)),
            "worst_group_pct": worst_g_pct,
            "empty_slate_pct": 100.0 * float(np.mean(empty_eval)),
            "slate_size": float(np.mean(sizes_served_eval)),
            "cal_only_slate_size": float(np.mean(sizes_cal_eval)),
            "ndcg": float(np.mean(ndcg_eval)),
            "slate_precision_pct": float(np.mean(prec_eval)),
            "net_utility": float(np.mean(util_eval)),
            "latency_median_us": float(np.median(latencies_us)),
            "latency_p95_us": float(np.percentile(latencies_us, 95)),
            "min_group_N": int(np.min(group_eval_N)),
            "telescoping_identity_err": max_telescoping_check_err,
            "tau_min_observed": float(np.min(tau_min_seen)),
            "tau_max_observed": float(np.max(tau_max_seen)),
        },
        "per_group_cov": per_group_cov,
        "per_group_cal_cov": per_group_cal_cov,
        "per_group_warm_M": {int(g): int(group_warm_M[g]) for g in range(8)},
        "per_group_eval_M": {int(g): int(group_eval_M[g]) for g in range(8)},
        "per_group_N": {int(g): int(group_eval_N[g]) for g in range(8)},
        "per_group_disp": {int(g): float(per_group_disp.get(g, 0.0)) for g in range(8)},
        "orth_cov": orth_cov,
        "user_clusters": user_cluster_records,
        "step_cov_trace": step_cov_trace,
        "step_size_trace": step_size_trace,
    }

    if record_isolation_trace:
        bb_state: Dict[str, np.ndarray] = {}
        for attr in ("U", "V", "b_i", "E", "W_q", "W_k", "U_res"):
            if hasattr(bb, attr):
                bb_state[attr] = getattr(bb, attr).copy()
        out["isolation_state"] = {
            "logits_trace": iso_logits_trace,
            "served_trace": iso_served_trace,
            "tau_trace": iso_tau_trace,
            "pi_miss_group": pi_miss_group.copy(),
            "pi_miss_global": float(pi_miss_global),
            "cb_dis": cb_dis.copy(),
            "cb_clk": cb_clk.copy(),
            "g_dis": float(g_dis),
            "g_clk": float(g_clk),
            "bb_state": bb_state,
        }
    return out


def select_warmup_tau0(
    method: str,
    prep: v2.PreparedDataset,
    backbone_name: str = "mf",
    seed: int = 42,
    target_alpha: float = 0.10,
    feedback_mode: str = "session_act",
    eps_explore: float = 0.06,
    candidate_grid: Sequence[float] = TAU0_CANDIDATE_GRID,
    unexposed_mutator: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[float, Dict[float, float]]:
    if method not in THRESHOLD_TUNABLE_METHODS:
        default_t0 = 1.20 if feedback_mode == "bandit_dr" else 1.50
        return default_t0, {default_t0: 0.0}

    cache_key = (
        id(prep.steps),
        len(prep.steps),
        method,
        backbone_name,
        seed,
        round(target_alpha, 5),
        feedback_mode,
        round(eps_explore, 5),
        tuple(candidate_grid),
    )
    if unexposed_mutator is None and cache_key in _TAU0_CACHE:
        return _TAU0_CACHE[cache_key]

    warmup = int(0.20 * len(prep.steps))
    train_cut = int(0.12 * len(prep.steps))
    scores: Dict[float, float] = {}
    best_tau0 = float(candidate_grid[0])
    best_obj = float("inf")

    for cand_tau0 in candidate_grid:
        w_res = _execute_stream(
            method=method,
            steps=prep.steps,
            n_u=prep.n_users,
            n_i=prep.n_items,
            warm=prep.warm,
            dis0=prep.dis0,
            clk0=prep.clk0,
            orth_group_names=prep.orth_group_names,
            warmup=warmup,
            train_cut=train_cut,
            backbone_name=backbone_name,
            seed=seed,
            target_alpha=target_alpha,
            feedback_mode=feedback_mode,
            tau_init=float(cand_tau0),
            eps_explore=eps_explore,
            unexposed_mutator=unexposed_mutator,
            warmup_only=True,
        )
        obj = abs(w_res["warm_cov"] - (1.0 - target_alpha)) + 0.01 * (w_res["warm_mean_slate"] / 24.0)
        scores[float(cand_tau0)] = round(float(obj), 6)
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_tau0 = float(cand_tau0)

    if unexposed_mutator is None:
        _TAU0_CACHE[cache_key] = (best_tau0, scores)
    return best_tau0, scores


def select_warmup_eps_explore(
    method: str,
    prep: v2.PreparedDataset,
    backbone_name: str = "mf",
    seed: int = 42,
    target_alpha: float = 0.10,
    tau_init: float = 1.20,
    eps_grid: Sequence[float] = EPS_EXPLORE_GRID,
) -> Tuple[float, Dict[float, float]]:
    warmup = int(0.20 * len(prep.steps))
    warm_q1 = int(0.08 * len(prep.steps))
    scores: Dict[float, float] = {}
    best_eps = float(eps_grid[0])
    best_obj = float("inf")

    for eps_cand in eps_grid:
        bb = _hq_bb.make_backbone(backbone_name, prep.n_users, prep.n_items, seed=seed, warm=prep.warm)
        exp_rng = np.random.default_rng(seed + 5555)
        group_tau = np.full(8, float(tau_init), dtype=np.float64)
        pi_miss_group = np.full(8, 0.75, dtype=np.float64)
        cb_dis = prep.dis0.copy()
        cb_clk = prep.clk0.copy()
        g_dis = 2.0 + float(np.sum(prep.dis0))
        g_clk = 5.0 + float(np.sum(prep.clk0))
        eta0 = 0.08
        t_cal = ((1.0 - target_alpha) - eps_cand) / (1.0 - eps_cand)

        wg_h = np.zeros(8, dtype=np.float64)
        wg_a = np.zeros(8, dtype=np.float64)
        w_slates: List[float] = []

        for idx in range(warmup):
            env = BanditSlateEnv(prep.steps[idx])
            raw_logits = bb.logits(env.user_id, env.cands)
            g = env.user_group
            if method == "HonestSlate":
                bar_d = g_dis / g_clk
                eff = raw_logits - 2.1 * ((cb_dis[env.cands] - cb_clk[env.cands] * bar_d) / (cb_clk[env.cands] + 3.5))
            else:
                eff = raw_logits
            cal_idx = np.where(-eff <= group_tau[g])[0]
            cal_idx = cal_idx[np.argsort(-eff[cal_idx])]

            p_pr = 0.35 if idx < warm_q1 else float(eps_cand)
            z_pr = bool(exp_rng.random() < p_pr)
            served_idx = np.arange(len(env.cands), dtype=int) if z_pr else cal_idx
            obs_c, obs_w = env.observe_served_slate(served_idx)
            h_srv = 1.0 if (len(obs_w) > 0 and np.max(obs_w) > 0.5) else 0.0
            if z_pr:
                cw = obs_w[cal_idx] if len(cal_idx) > 0 else np.array([])
                h_c = 1.0 if (len(cw) > 0 and np.max(cw) > 0.5) else 0.0
                a_obs = h_srv
            else:
                h_c = h_srv
                a_obs = h_srv if len(cal_idx) == len(env.cands) else None

            if h_c > 0.5:
                a_hat = 1.0
            elif len(cal_idx) == len(env.cands):
                a_hat = float(a_obs)
            else:
                pr = float(pi_miss_group[g])
                a_hat = (pr + (float(a_obs) - pr) / p_pr) if z_pr else pr
                if z_pr:
                    pi_miss_group[g] = 0.92 * pi_miss_group[g] + 0.08 * float(a_obs)

            group_tau[g] = group_tau[g] + eta0 * (t_cal * a_hat - h_c)
            obs_items = env.cands[served_idx]
            if method == "Group-Watch-ACI":
                bb.update(env.user_id, obs_items[:5], obs_c[:5])
            elif method == "Group-Direct-Watch-ACI":
                bb.update(env.user_id, obs_items, obs_w, lr=0.065)
            else:
                cm = obs_c > 0.5
                if np.any(cm):
                    ci = obs_items[cm]
                    dis = 1.0 - obs_w[cm]
                    cb_dis[ci] = 0.995 * cb_dis[ci] + dis
                    cb_clk[ci] = 0.995 * cb_clk[ci] + 1.0
                    g_dis = 0.999 * g_dis + float(np.sum(dis))
                    g_clk = 0.999 * g_clk + float(np.sum(cm))
                bb.update(env.user_id, obs_items, obs_c, lr=0.065)

            if idx >= warm_q1:
                wg_h[g] += h_srv
                wg_a[g] += a_hat
                w_slates.append(float(len(served_idx)))

        g_ests = [float(np.clip(wg_h[g] / wg_a[g], 0.0, 1.0)) for g in range(8) if wg_a[g] >= 5.0]
        wg_est = min(g_ests) if g_ests else 0.85
        shortfall = max(0.0, (1.0 - target_alpha) - wg_est)
        obj = shortfall + 0.18 * (float(np.mean(w_slates)) / 24.0)
        scores[float(eps_cand)] = round(float(obj), 6)
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_eps = float(eps_cand)

    return best_eps, scores


def run_v4_method(
    method: str,
    prep: v2.PreparedDataset,
    backbone_name: str = "mf",
    seed: int = 42,
    target_alpha: float = 0.10,
    feedback_mode: str = "session_act",
    tau_init: Optional[float] = None,
    tune_tau0_on_warmup: bool = True,
    eta0: Optional[float] = None,
    lambda_cb: float = 2.1,
    shrinkage_mode: str = "centered",
    weight_mode: str = "none",
    use_group_tau: bool = True,
    nonempty_fallback: bool = False,
    prop_corrupt: str = "none",
    eps_explore: float = 0.06,
    collect_user_clusters: bool = True,
    unexposed_mutator: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    record_isolation_trace: bool = False,
) -> Dict[str, Any]:
    warmup = int(0.20 * len(prep.steps))
    train_cut = int(0.12 * len(prep.steps))

    tau0_scores: Dict[float, float] = {}
    if tau_init is None:
        if tune_tau0_on_warmup and method in THRESHOLD_TUNABLE_METHODS:
            tau_init, tau0_scores = select_warmup_tau0(
                method=method,
                prep=prep,
                backbone_name=backbone_name,
                seed=seed,
                target_alpha=target_alpha,
                feedback_mode=feedback_mode,
                eps_explore=eps_explore,
                unexposed_mutator=unexposed_mutator,
            )
        else:
            is_short_amz = prep.name.startswith("amazon")
            tau_init = (1.10 if feedback_mode == "bandit_dr" else 0.65) if is_short_amz else (1.20 if feedback_mode == "bandit_dr" else 1.50)

    res = _execute_stream(
        method=method,
        steps=prep.steps,
        n_u=prep.n_users,
        n_i=prep.n_items,
        warm=prep.warm,
        dis0=prep.dis0,
        clk0=prep.clk0,
        orth_group_names=prep.orth_group_names,
        warmup=warmup,
        train_cut=train_cut,
        backbone_name=backbone_name,
        seed=seed,
        target_alpha=target_alpha,
        feedback_mode=feedback_mode,
        tau_init=float(tau_init),
        eta0=eta0,
        lambda_cb=lambda_cb,
        shrinkage_mode=shrinkage_mode,
        weight_mode=weight_mode,
        use_group_tau=use_group_tau,
        nonempty_fallback=nonempty_fallback,
        prop_corrupt=prop_corrupt,
        eps_explore=eps_explore,
        collect_user_clusters=collect_user_clusters,
        unexposed_mutator=unexposed_mutator,
        warmup_only=False,
        record_isolation_trace=record_isolation_trace,
    )
    res["tau0_warmup_scores"] = tau0_scores
    return res


def compute_paired_shared_user_bootstrap(
    method_seed_runs: Dict[str, List[Dict[str, Any]]],
    is_synthetic: bool = False,
    ref_method: str = "HonestSlate",
    n_boot: int = 1000,
    seed: int = 202604,
) -> Dict[str, Any]:
    """
    BLAS-vectorized Paired Cross-Seed Shared-User Cluster Bootstrap (Requirement 4).
    """
    rng = np.random.default_rng(seed)
    methods = list(method_seed_runs.keys())
    n_m = len(methods)
    n_seeds = len(method_seed_runs[methods[0]])

    if not is_synthetic:
        all_u_set = set()
        for m in methods:
            for sr in method_seed_runs[m]:
                all_u_set.update(sr["user_clusters"].keys())
        u_sorted = sorted(all_u_set)
        u_to_pos = {u: idx for idx, u in enumerate(u_sorted)}
        n_clusters = len(u_sorted)

        u_grp_arr = np.zeros(n_clusters, dtype=int)
        for sr in method_seed_runs[methods[0]]:
            for u, recs in sr["user_clusters"].items():
                u_grp_arr[u_to_pos[u]] = int(recs[0][2])

        H_mat = np.zeros((n_m, n_seeds, n_clusters), dtype=np.float64)
        S_mat = np.zeros((n_m, n_seeds, n_clusters), dtype=np.float64)
        C_mat = np.zeros((n_m, n_seeds, n_clusters), dtype=np.float64)

        for m_i, m in enumerate(methods):
            for s_i, sr in enumerate(method_seed_runs[m]):
                for u, recs in sr["user_clusters"].items():
                    p = u_to_pos[u]
                    H_mat[m_i, s_i, p] = sum(x[0] for x in recs)
                    S_mat[m_i, s_i, p] = sum(x[1] for x in recs)
                    C_mat[m_i, s_i, p] = float(len(recs))

        # Draw all `n_boot` shared user-cluster weight vectors at once: shape (n_clusters, n_boot)
        W_u = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot).T.astype(np.float64)

        C_flat = np.ascontiguousarray(C_mat.reshape(n_m * n_seeds, n_clusters))
        H_flat = np.ascontiguousarray(H_mat.reshape(n_m * n_seeds, n_clusters))
        S_flat = np.ascontiguousarray(S_mat.reshape(n_m * n_seeds, n_clusters))

        tot_c = (C_flat @ W_u).reshape(n_m, n_seeds, n_boot)
        tot_h = (H_flat @ W_u).reshape(n_m, n_seeds, n_boot)
        tot_s = (S_flat @ W_u).reshape(n_m, n_seeds, n_boot)

        seed_cov = 100.0 * (tot_h / np.maximum(1.0, tot_c))
        seed_sl = tot_s / np.maximum(1.0, tot_c)

        # Recompute min_g INSIDE every bootstrap replicate and every seed via pre-sliced BLAS matmuls
        seed_wg = np.full((n_m, n_seeds, n_boot), np.inf, dtype=np.float64)
        for g in range(8):
            gm = u_grp_arr == g
            if not np.any(gm):
                continue
            Wg = np.ascontiguousarray(W_u[gm, :])
            Cg = np.ascontiguousarray(C_mat[:, :, gm].reshape(n_m * n_seeds, -1))
            Hg = np.ascontiguousarray(H_mat[:, :, gm].reshape(n_m * n_seeds, -1))
            gc = (Cg @ Wg).reshape(n_m, n_seeds, n_boot)
            gh = (Hg @ Wg).reshape(n_m, n_seeds, n_boot)
            g_cov = np.where(gc >= 10.0, 100.0 * (gh / np.maximum(1.0, gc)), np.inf)
            seed_wg = np.minimum(seed_wg, g_cov)

        seed_wg = np.where(np.isinf(seed_wg), seed_cov, seed_wg)
        cov_b = np.mean(seed_cov, axis=1).T  # (n_boot, n_m)
        sl_b = np.mean(seed_sl, axis=1).T
        wg_b = np.mean(seed_wg, axis=1).T
    else:
        # Synthetic: precompute 1,000 inner user-cluster draws per seed, then resample outer seeds
        seed_boot_cov = np.zeros((n_seeds, n_m, n_boot), dtype=np.float64)
        seed_boot_sl = np.zeros((n_seeds, n_m, n_boot), dtype=np.float64)
        seed_boot_wg = np.full((n_seeds, n_m, n_boot), np.inf, dtype=np.float64)

        for s_i in range(n_seeds):
            u_set = set()
            for m in methods:
                u_set.update(method_seed_runs[m][s_i]["user_clusters"].keys())
            u_list = sorted(u_set)
            u_pos = {u: idx for idx, u in enumerate(u_list)}
            nu = len(u_list)
            g_arr = np.zeros(nu, dtype=int)
            for u, recs in method_seed_runs[methods[0]][s_i]["user_clusters"].items():
                g_arr[u_pos[u]] = int(recs[0][2])
            Hm = np.zeros((n_m, nu), dtype=np.float64)
            Sm = np.zeros((n_m, nu), dtype=np.float64)
            Cm = np.zeros((n_m, nu), dtype=np.float64)
            for m_i, m in enumerate(methods):
                for u, recs in method_seed_runs[m][s_i]["user_clusters"].items():
                    p = u_pos[u]
                    Hm[m_i, p] = sum(x[0] for x in recs)
                    Sm[m_i, p] = sum(x[1] for x in recs)
                    Cm[m_i, p] = float(len(recs))
            Wu = rng.multinomial(nu, np.full(nu, 1.0 / nu), size=n_boot).T.astype(np.float64)
            tc = Cm @ Wu
            th = Hm @ Wu
            ts = Sm @ Wu
            seed_boot_cov[s_i] = 100.0 * (th / np.maximum(1.0, tc))
            seed_boot_sl[s_i] = ts / np.maximum(1.0, tc)
            for g in range(8):
                gm = g_arr == g
                if not np.any(gm):
                    continue
                gc = Cm[:, gm] @ Wu[gm, :]
                gh = Hm[:, gm] @ Wu[gm, :]
                g_cov = np.where(gc >= 10.0, 100.0 * (gh / np.maximum(1.0, gc)), np.inf)
                seed_boot_wg[s_i] = np.minimum(seed_boot_wg[s_i], g_cov)
            seed_boot_wg[s_i] = np.where(np.isinf(seed_boot_wg[s_i]), seed_boot_cov[s_i], seed_boot_wg[s_i])

        s_choices = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        b_idx = np.arange(n_boot)[:, None]
        cov_b = np.mean(seed_boot_cov[s_choices, :, b_idx], axis=1)
        sl_b = np.mean(seed_boot_sl[s_choices, :, b_idx], axis=1)
        wg_b = np.mean(seed_boot_wg[s_choices, :, b_idx], axis=1)

    per_method_ci: Dict[str, Dict[str, Any]] = {}
    for m_i, m in enumerate(methods):
        per_method_ci[m] = {
            "cov_ci95": [round(float(np.percentile(cov_b[:, m_i], 2.5)), 2), round(float(np.percentile(cov_b[:, m_i], 97.5)), 2)],
            "wg_ci95": [round(float(np.percentile(wg_b[:, m_i], 2.5)), 2), round(float(np.percentile(wg_b[:, m_i], 97.5)), 2)],
            "wg_boot_mean": round(float(np.mean(wg_b[:, m_i])), 2),
            "slate_ci95": [round(float(np.percentile(sl_b[:, m_i], 2.5)), 2), round(float(np.percentile(sl_b[:, m_i], 97.5)), 2)],
        }

    paired_diff_ci: Dict[str, Dict[str, Any]] = {}
    if ref_method in methods:
        ref_idx = methods.index(ref_method)
        for m_i, m in enumerate(methods):
            if m == ref_method:
                continue
            d_sl = sl_b[:, ref_idx] - sl_b[:, m_i]
            d_wg = wg_b[:, ref_idx] - wg_b[:, m_i]
            paired_diff_ci[m] = {
                "delta_slate_mean_boot": round(float(np.mean(d_sl)), 4),
                "delta_slate_ci95": [round(float(np.percentile(d_sl, 2.5)), 3), round(float(np.percentile(d_sl, 97.5)), 3)],
                "delta_wg_ci95": [round(float(np.percentile(d_wg, 2.5)), 2), round(float(np.percentile(d_wg, 97.5)), 2)],
            }

    return {
        "cluster_unit": "two_stage_seed_x_user" if is_synthetic else "unique_real_user_across_all_5_seeds",
        "trajectory_conditioning": "conditional_on_saved_online_trajectories",
        "min_group_recomputed_per_replicate": True,
        "n_boot": n_boot,
        "per_method": per_method_ci,
        "paired_diff_vs_ref": paired_diff_ci,
    }


def compute_matched_coverage_paired_bootstrap(
    alpha_runs_by_method: Dict[str, Dict[float, List[Dict[str, Any]]]],
    target_cov: float,
    use_worst_group: bool = False,
    n_boot: int = 600,
    seed: int = 202609,
) -> Dict[str, Any]:
    """BLAS-vectorized paired shared-user cluster bootstrap for matched-coverage slate interpolation."""
    rng = np.random.default_rng(seed)
    methods = list(alpha_runs_by_method.keys())
    n_m = len(methods)
    alphas = sorted(alpha_runs_by_method[methods[0]].keys())
    n_a = len(alphas)
    n_seeds = len(alpha_runs_by_method[methods[0]][alphas[0]])

    all_u_set = set()
    for m in methods:
        for al in alphas:
            for sr in alpha_runs_by_method[m][al]:
                all_u_set.update(sr["user_clusters"].keys())
    u_sorted = sorted(all_u_set)
    u_pos = {u: i for i, u in enumerate(u_sorted)}
    n_u = len(u_sorted)

    u_grp_arr = np.zeros(n_u, dtype=int)
    for sr in alpha_runs_by_method[methods[0]][alphas[0]]:
        for u, recs in sr["user_clusters"].items():
            u_grp_arr[u_pos[u]] = int(recs[0][2])

    H = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)
    S = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)
    C = np.zeros((n_m, n_a, n_seeds, n_u), dtype=np.float64)
    for mi, m in enumerate(methods):
        for ai, al in enumerate(alphas):
            for si, sr in enumerate(alpha_runs_by_method[m][al]):
                for u, recs in sr["user_clusters"].items():
                    p = u_pos[u]
                    H[mi, ai, si, p] = sum(x[0] for x in recs)
                    S[mi, ai, si, p] = sum(x[1] for x in recs)
                    C[mi, ai, si, p] = float(len(recs))

    # Full-sample curves (weight = 1 everywhere) + n_boot bootstrap weight columns
    W_all = np.column_stack([
        np.ones(n_u, dtype=np.float64),
        rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=n_boot).T.astype(np.float64),
    ])
    n_cols = n_boot + 1
    n_flat = n_m * n_a * n_seeds

    tot_c = (np.ascontiguousarray(C.reshape(n_flat, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols)
    tot_h = (np.ascontiguousarray(H.reshape(n_flat, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols)
    tot_s = (np.ascontiguousarray(S.reshape(n_flat, n_u)) @ W_all).reshape(n_m, n_a, n_seeds, n_cols)

    sc_cov = 100.0 * (tot_h / np.maximum(1.0, tot_c))
    sc_sl = tot_s / np.maximum(1.0, tot_c)
    ys_all = np.mean(sc_sl, axis=2)  # (n_m, n_a, n_cols)

    if use_worst_group:
        sc_wg = np.full((n_m, n_a, n_seeds, n_cols), np.inf, dtype=np.float64)
        for g in range(8):
            gm = u_grp_arr == g
            if not np.any(gm):
                continue
            Wg = np.ascontiguousarray(W_all[gm, :])
            Cg = np.ascontiguousarray(C[:, :, :, gm].reshape(n_flat, -1))
            Hg = np.ascontiguousarray(H[:, :, :, gm].reshape(n_flat, -1))
            gc = (Cg @ Wg).reshape(n_m, n_a, n_seeds, n_cols)
            gh = (Hg @ Wg).reshape(n_m, n_a, n_seeds, n_cols)
            sc_wg = np.minimum(sc_wg, np.where(gc >= 10.0, 100.0 * (gh / np.maximum(1.0, gc)), np.inf))
        sc_wg = np.where(np.isinf(sc_wg), sc_cov, sc_wg)
        xs_all = np.mean(sc_wg, axis=2)
    else:
        xs_all = np.mean(sc_cov, axis=2)

    point_interp: Dict[str, Optional[float]] = {}
    achieved_ranges: Dict[str, List[float]] = {}
    attainable_map: Dict[str, bool] = {}
    boot_interp: Dict[str, np.ndarray] = {}

    for mi, m in enumerate(methods):
        xs_pt = xs_all[mi, :, 0]
        ys_pt = ys_all[mi, :, 0]
        mn_x, mx_x = float(np.min(xs_pt)), float(np.max(xs_pt))
        achieved_ranges[m] = [round(mn_x, 2), round(mx_x, 2)]
        is_att = (mn_x - 0.15) <= target_cov <= (mx_x + 0.15)
        attainable_map[m] = bool(is_att)
        if is_att:
            ord_pt = np.argsort(xs_pt)
            point_interp[m] = round(float(np.interp(target_cov, xs_pt[ord_pt], ys_pt[ord_pt])), 2)
            b_vals = np.empty(n_boot, dtype=np.float64)
            for b in range(1, n_cols):
                xb = xs_all[mi, :, b]
                yb = ys_all[mi, :, b]
                ob = np.argsort(xb)
                b_vals[b - 1] = float(np.interp(target_cov, xb[ob], yb[ob]))
            boot_interp[m] = b_vals
        else:
            point_interp[m] = None

    ci_interp = {
        m: ([round(float(np.percentile(boot_interp[m], 2.5)), 2), round(float(np.percentile(boot_interp[m], 97.5)), 2)] if m in boot_interp else None)
        for m in methods
    }

    diff_gd_ci = None
    if "HonestSlate" in boot_interp and "Group-Direct-Watch-ACI" in boot_interp:
        d_gd = boot_interp["HonestSlate"] - boot_interp["Group-Direct-Watch-ACI"]
        diff_gd_ci = [round(float(np.percentile(d_gd, 2.5)), 3), round(float(np.percentile(d_gd, 97.5)), 3)]

    diff_gw_ci = None
    if "HonestSlate" in boot_interp and "Group-Watch-ACI" in boot_interp:
        d_gw = boot_interp["HonestSlate"] - boot_interp["Group-Watch-ACI"]
        diff_gw_ci = [round(float(np.percentile(d_gw, 2.5)), 3), round(float(np.percentile(d_gw, 97.5)), 3)]

    return {
        "target_cov": target_cov,
        "metric": "worst_group_pct" if use_worst_group else "coverage_pct",
        "achieved_range": achieved_ranges,
        "attainable": attainable_map,
        "interpolated_slate": point_interp,
        "interpolated_slate_ci95": ci_interp,
        "delta_hs_minus_gd": round(point_interp["HonestSlate"] - point_interp["Group-Direct-Watch-ACI"], 2)
        if (point_interp.get("HonestSlate") is not None and point_interp.get("Group-Direct-Watch-ACI") is not None)
        else None,
        "delta_hs_minus_gd_ci95": diff_gd_ci,
        "delta_hs_minus_gw_ci95": diff_gw_ci,
    }
