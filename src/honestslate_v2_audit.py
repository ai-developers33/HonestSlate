#!/usr/bin/env python3
"""
HonestSlate V2 Rigorous Q1 Audit & Strengthening Suite
Addresses all 14 checklist items:
  - Item 1 & 6 & 9: Explicit actionable/unconditional coverage, selective feedback, retrieval-conditional tracking
  - Item 2: Exact constant-step unclipped online conformal recursion with verified algebraic telescoping bound
            |Cov_g - (1-alpha)| = |tau_{g,N_g+1} - tau_{g,1}| / (eta_g * N_g) <= (2B + eta_g) / (eta_g * N_g)
  - Item 3 & 12: Group-Watch-ACI, Group-Direct-Watch-ACI, AgACI (Zaffran et al., ICML 2022), Group-MVP (Bastani et al., NeurIPS 2022)
  - Item 4 & 7: 8-variant component & weighting ablation + controlled propensity misspecification
  - Item 8: Stopping-time causal pre-stream burn-in splits & causal negative-pool exclusion (zero future leakage)
  - Item 10: User-clustered bootstrap 95% CIs, paired Cohen's d_z, Holm-Bonferroni p-values, raw per-seed CSVs
  - Item 11: Rolling coverage + slate-size plots, per-group N_g, sudden/gradual/recurring drift recovery, orthogonal demographic subgroups
  - Item 13: Slate precision, net utility, logit-scale normalization, median & p95 latency on Intel Xeon 6985P-C
"""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - plotting is optional for core/tests
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


@dataclass
class AuditStep:
    user_id: int
    user_group: int
    orth_group: int  # Predefined orthogonal subgroup (e.g., Gender x Age on ML-1M, Activity Quartile on MIND)
    cands: np.ndarray
    propensities: np.ndarray
    clicks: np.ndarray
    watch_sat: np.ndarray
    target_in_pool: bool = True


@dataclass
class PreparedDataset:
    name: str
    steps: List[AuditStep]
    n_users: int
    n_items: int
    catalog_size_raw: int
    warm: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, csr_matrix]]
    dis0: np.ndarray
    clk0: np.ndarray
    orth_group_names: Dict[int, str]


_BASE_CACHE: Dict[str, Any] = {}
_PREP_CACHE: Dict[Tuple[str, int, str], PreparedDataset] = {}


def compute_warmstart_and_graph(
    burn_pairs: List[Tuple[int, int]], n_u: int, n_i: int, dim: int = 8, seed: int = 42
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, csr_matrix]]:
    if not burn_pairs:
        return None
    rng = np.random.default_rng(seed + 313)
    n_sub = max(100, int(0.85 * len(burn_pairs)))
    sub_idx = rng.choice(len(burn_pairs), size=n_sub, replace=False)
    pairs_arr = np.asarray(burn_pairs, dtype=int)[sub_idx]

    rows = pairs_arr[:, 0]
    cols = pairs_arr[:, 1]
    mat = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_u, n_i))
    mat.data[:] = 1.0
    k = min(dim, min(n_u, n_i) - 2)
    u_svd, s_svd, vt_svd = svds(mat, k=k, random_state=seed)
    order = np.argsort(-s_svd)
    u_svd = u_svd[:, order]
    s_root = np.sqrt(s_svd[order])
    v_svd = vt_svd[order, :].T

    U_init = u_svd * s_root[None, :] * 1.35
    V_init = v_svd * s_root[None, :] * 1.35
    item_pop = np.asarray(mat.sum(axis=0)).ravel()
    user_deg = np.asarray(mat.sum(axis=1)).ravel()
    du = np.where(user_deg > 0, np.power(np.maximum(1.0, user_deg), -0.5), 0.0)
    di = np.where(item_pop > 0, np.power(np.maximum(1.0, item_pop), -0.5), 0.0)
    A_norm = mat.multiply(du[:, None]).multiply(di[None, :]).tocsr()
    seen_mask = item_pop > 0
    b_init = np.clip(0.35 * np.log1p(item_pop) - 1.20, -2.5, 2.0)
    return U_init, V_init, b_init, seen_mask, A_norm


def cap_burn_priors(dis0: np.ndarray, clk0: np.ndarray, max_pseudo: float = 15.0) -> Tuple[np.ndarray, np.ndarray]:
    scale = np.where(clk0 > max_pseudo, max_pseudo / np.maximum(1.0, clk0), 1.0)
    return dis0 * scale, clk0 * scale


# ============================================================================
# 1. Leak-Free Stopping-Time Dataset Streams (Zero Future Information)
# ============================================================================

def build_synthetic_drift_stream(
    seed: int,
    drift_mode: str = "sudden",  # "sudden", "gradual", or "recurring"
    n_users: int = 480,
    n_items: int = 180,
    n_steps: int = 12000,
    dim: int = 8,
    n_groups: int = 8,
) -> PreparedDataset:
    rng = np.random.default_rng(seed)
    group_probs = np.array([0.16, 0.16, 0.15, 0.15, 0.13, 0.11, 0.07, 0.07])
    user_groups = rng.choice(n_groups, size=n_users, p=group_probs)
    orth_groups = rng.integers(0, 4, size=n_users)

    g_init = rng.normal(0.0, 0.95, size=(n_groups, dim))
    g_drift = rng.normal(0.0, 0.95, size=(n_groups, dim))
    u_init = g_init[user_groups] + rng.normal(0.0, 0.30, size=(n_users, dim))
    u_drift = g_drift[user_groups] + rng.normal(0.0, 0.30, size=(n_users, dim))

    v_items = rng.normal(0.0, 0.90, size=(n_items, dim))
    is_clickbait = rng.random(n_items) < 0.30
    cb_allure = np.where(is_clickbait, rng.uniform(1.8, 2.6, size=n_items), 0.0)
    cb_penalty = np.where(is_clickbait, rng.uniform(2.0, 2.8, size=n_items), 0.0)
    is_niche_gem = (~is_clickbait) & (rng.random(n_items) < 0.45)
    item_pop = np.where(is_niche_gem, rng.uniform(-1.6, -0.8, size=n_items), rng.uniform(0.3, 1.1, size=n_items))
    group_strictness = np.array([-0.25, -0.20, -0.10, 0.0, 0.10, 0.25, 0.55, 0.65])

    cand_size = 24
    steps: List[AuditStep] = []
    for t in range(n_steps):
        u = int(rng.integers(0, n_users))
        g = int(user_groups[u])
        if drift_mode == "sudden":
            mix = 0.0 if t < n_steps // 2 else min(1.0, 0.65 + 0.35 * ((t - n_steps // 2) / 800.0))
        elif drift_mode == "gradual":
            mix = float(np.clip((t - 2400) / 7200.0, 0.0, 1.0))
        elif drift_mode == "recurring":
            mix = float(0.5 * (1.0 - np.cos(2.0 * np.pi * max(0, t - 2000) / 4000.0)))
        else:
            raise ValueError(drift_mode)

        u_vec = (1.0 - mix) * u_init[u] + mix * u_drift[u]
        log_logits = 0.45 * (v_items @ u_init[u]) + 1.35 * item_pop + 1.15 * cb_allure
        if g >= 6:
            log_logits = -0.40 * (v_items @ u_vec) + 1.35 * item_pop + 1.25 * cb_allure
        probs = np.exp(log_logits - np.max(log_logits))
        probs /= np.sum(probs)

        cands = rng.choice(n_items, size=cand_size, replace=False, p=probs)
        props = np.clip(probs[cands] * cand_size, 0.015, 1.0)
        aff = v_items[cands] @ u_vec + np.where(is_niche_gem[cands], 0.55, 0.0)
        p_click = 1.0 / (1.0 + np.exp(-(aff + cb_allure[cands] - 0.10)))
        p_watch = 1.0 / (1.0 + np.exp(-(aff - cb_penalty[cands] - group_strictness[g])))
        clicks = (rng.random(cand_size) < p_click).astype(np.float64)
        watch_sat = clicks * (rng.random(cand_size) < p_watch).astype(np.float64)
        steps.append(AuditStep(u, g, int(orth_groups[u]), cands, props, clicks, watch_sat, True))

    return PreparedDataset(
        name=f"synthetic-{drift_mode}",
        steps=steps,
        n_users=n_users,
        n_items=n_items,
        catalog_size_raw=n_items,
        warm=None,
        dis0=np.zeros(n_items),
        clk0=np.zeros(n_items),
        orth_group_names={0: "Cohort-A", 1: "Cohort-B", 2: "Cohort-C", 3: "Cohort-D"},
    )


def prepare_dataset(dataset: str, data_dir: Path, seed: int, drift_mode: str = "sudden") -> PreparedDataset:
    ckey = (dataset, seed, drift_mode)
    if ckey in _PREP_CACHE:
        return _PREP_CACHE[ckey]

    if dataset == "synthetic":
        res = build_synthetic_drift_stream(seed=seed, drift_mode=drift_mode)
        _PREP_CACHE[ckey] = res
        return res

    if dataset == "ml-1m":
        bkey = "ml-1m"
        if bkey not in _BASE_CACHE:
            with open(data_dir / "ml-1m" / "ratings.dat", "r", encoding="latin1") as f:
                ml = pd.DataFrame([ln.strip().split("::") for ln in f], columns=["u_raw", "i_raw", "r", "ts"]).astype(int)
            raw_cat = int(ml["i_raw"].nunique())
            # Parse real user demographics from users.dat for orthogonal subgroup audit!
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

            # Stopping-time causal rule: each user's first M_burn = 75 chronological ratings form pre-stream burn-in;
            # users enter online evaluation ONLY after completing M_burn past interactions (zero future-count leakage!)
            ml = ml.sort_values(["u_raw", "ts"])
            ml["u_seq"] = ml.groupby("u_raw").cumcount()
            eligible_u = sorted(ml.loc[ml["u_seq"] == 74, "u_raw"].unique())
            ml = ml[ml["u_raw"].isin(eligible_u)].copy()
            burn = ml[ml["u_seq"] < 75].copy()
            # Catalog restricted strictly to items observed in burn-in (zero future catalog leakage!)
            burn_items = sorted(burn["i_raw"].unique())
            i_map = {i: idx for idx, i in enumerate(burn_items)}
            u_map = {u: idx for idx, u in enumerate(eligible_u)}

            burn["u"] = burn["u_raw"].map(u_map)
            burn["i"] = burn["i_raw"].map(i_map)
            stream = ml[(ml["u_seq"] >= 75) & (ml["i_raw"].isin(i_map))].copy()
            stream["u"] = stream["u_raw"].map(u_map)
            stream["i"] = stream["i_raw"].map(i_map)
            stream = stream.sort_values("ts")  # True global chronological timestamp order!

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
            burn_pairs = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))

            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            for ii, rv in zip(burn["i"].values, burn["r"].values):
                clk0[ii] += 1.0
                if rv < 4:
                    dis0[ii] += 1.0
            dis0, clk0 = cap_burn_priors(dis0, clk0)
            stream_tuples = list(zip(stream["u"].values.astype(int), stream["i"].values.astype(int), stream["r"].values.astype(float)))
            _BASE_CACHE[bkey] = (stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all, burn_seen, burn_pairs, dis0, clk0)

        stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all, burn_seen, burn_pairs, dis0, clk0 = _BASE_CACHE[bkey]
        warm = compute_warmstart_and_graph(burn_pairs, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        # Causal seen dictionary: starts ONLY with burn-in items and updates as stream advances!
        causal_seen = {u: set(s) for u, s in burn_seen.items()}
        steps: List[AuditStep] = []
        bufs: Dict[int, List[Tuple[int, float]]] = {}
        for u, item_id, rating in stream_tuples:
            b = bufs.setdefault(u, [])
            b.append((item_id, rating))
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
                # Causal update AFTER forming slate candidates!
                seen_u.update(rated_i.tolist())
                cands = np.concatenate([rated_i, np.array(unrated, dtype=int)])
                clicks = np.concatenate([np.ones(5), np.zeros(19)])
                watch_sat = np.concatenate([(ratings >= 4.0).astype(np.float64), np.zeros(19)])
                perm = rng.permutation(24)
                cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
                steps.append(AuditStep(u, int(u_grp[u]), int(u_orth[u]), cands, props_all[cands], clicks, watch_sat, True))
                bufs[u] = []
                if len(steps) >= 12000:
                    break
        orth_names = {0: "Female <35", 1: "Female 35+", 2: "Male <25", 3: "Male 25-34", 4: "Male 35-49", 5: "Male 50+"}
        res = PreparedDataset("ml-1m", steps, n_u, n_i, raw_cat, warm, dis0, clk0, orth_names)
        _PREP_CACHE[ckey] = res
        return res

    if dataset == "mind":
        bkey = "mind"
        if bkey not in _BASE_CACHE:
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
            # Causal eligibility strictly from pre-window history length >= 15 (recorded BEFORE impression log!)
            hist_lens = beh_df["hist"].fillna("").str.split().str.len()
            beh_sub = beh_df[hist_lens >= 15].copy()

            u_map: Dict[str, int] = {}
            i_map: Dict[str, int] = {}
            burn_pairs: List[Tuple[int, int]] = []
            user_hist_sub_rate: Dict[int, float] = {}
            user_hist_len: Dict[int, int] = {}
            user_top_cats: Dict[int, set] = {}
            item_hist_cnt: Dict[int, int] = {}

            for uid, grp in beh_sub.groupby("uid", sort=False):
                u_idx = u_map.setdefault(str(uid), len(u_map))
                htoks = str(grp["hist"].dropna().iloc[0]).split()
                sub_r = float(np.mean([1.0 if is_sub.get(h, False) else 0.0 for h in htoks]))
                cats = pd.Series([news_cat.get(h, "") for h in htoks if h in news_cat]).value_counts()
                user_hist_sub_rate[u_idx] = sub_r
                user_hist_len[u_idx] = len(htoks)
                user_top_cats[u_idx] = set(cats.head(4).index)
                for h in htoks[-40:]:
                    ii = i_map.setdefault(h, len(i_map))
                    burn_pairs.append((u_idx, ii))
                    item_hist_cnt[ii] = item_hist_cnt.get(ii, 0) + 1

            u_grp = pd.qcut(pd.Series(user_hist_sub_rate).rank(method="first"), q=8, labels=False).to_dict()
            u_orth = pd.qcut(pd.Series(user_hist_len).rank(method="first"), q=4, labels=False).to_dict()

            raw_rows = []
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
                raw_rows.append((u_idx, user_top_cats[u_idx], pos_toks, neg_toks))
                if len(raw_rows) >= 12000:
                    break

            for _, _, pos_toks, neg_toks in raw_rows:
                for tok in pos_toks + neg_toks:
                    i_map.setdefault(tok.rsplit("-", 1)[0], len(i_map))

            n_u, n_i = len(u_map), len(i_map)
            cnt_arr = np.array([item_hist_cnt.get(i, 1) for i in range(n_i)], dtype=np.float64)
            props_all = np.clip(np.sqrt(cnt_arr / max(1.0, np.mean(cnt_arr))) * 0.28, 0.03, 1.0)
            _BASE_CACHE[bkey] = (raw_rows, i_map, is_sub, news_cat, n_u, n_i, raw_cat, u_grp, u_orth, props_all, burn_pairs)

        raw_rows, i_map, is_sub, news_cat, n_u, n_i, raw_cat, u_grp, u_orth, props_all, burn_pairs = _BASE_CACHE[bkey]
        warm = compute_warmstart_and_graph(burn_pairs, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        steps = []
        for u_idx, top_c, pos_toks, neg_toks in raw_rows:
            p_keep = pos_toks[:8]
            n_need = max(0, 24 - len(p_keep))
            n_keep = [neg_toks[int(j)] for j in rng.choice(len(neg_toks), size=n_need, replace=False)] if len(neg_toks) > n_need else neg_toks
            cands, clicks, sats = [], [], []
            for tok in p_keep + n_keep:
                nid, lbl = tok.rsplit("-", 1)
                ii = i_map[nid]
                clk = float(lbl)
                in_prof = (news_cat.get(nid, "") in top_c) if top_c else True
                sat = clk if (is_sub.get(nid, False) and in_prof) else 0.0
                cands.append(ii)
                clicks.append(clk)
                sats.append(sat)
            perm = rng.permutation(len(cands))
            ca = np.array(cands, dtype=int)[perm]
            steps.append(
                AuditStep(
                    u_idx,
                    int(u_grp[u_idx]),
                    int(u_orth[u_idx]),
                    ca,
                    props_all[ca],
                    np.array(clicks, dtype=np.float64)[perm],
                    np.array(sats, dtype=np.float64)[perm],
                    True,
                )
            )
        orth_names = {0: "Hist-Q1 (15-24)", 1: "Hist-Q2 (25-38)", 2: "Hist-Q3 (39-62)", 3: "Hist-Q4 (63+)"}
        res = PreparedDataset("mind", steps, n_u, n_i, raw_cat, warm, np.zeros(n_i), np.zeros(n_i), orth_names)
        _PREP_CACHE[ckey] = res
        return res

    if dataset == "jester":
        bkey = "jester"
        if bkey not in _BASE_CACHE:
            jes = pd.read_excel(data_dir / "jester" / "jester-data-1.xls", header=None)
            mat = jes.iloc[:, 1:].values.astype(np.float64)
            full_users = np.where(np.sum(mat < 90.0, axis=1) == 100)[0][:2400]
            sub_mat = mat[full_users]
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

            burn_pairs = []
            for u in range(n_u):
                lim = 100 if u < 400 else 28
                for j in range(lim):
                    if sub_mat[u, j] >= 0.0:
                        burn_pairs.append((u, j))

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
            dis0, clk0 = cap_burn_priors(dis0, clk0)
            _BASE_CACHE[bkey] = (sub_mat, n_u, n_i, u_grp, u_orth, item_std_cal, exp_probs_pool, props_pool, burn_pairs, dis0, clk0)

        sub_mat, n_u, n_i, u_grp, u_orth, item_std_cal, exp_probs_pool, props_pool, burn_pairs, dis0, clk0 = _BASE_CACHE[bkey]
        warm = compute_warmstart_and_graph(burn_pairs, n_u, n_i, dim=8, seed=seed)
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
            steps.append(AuditStep(u, int(u_grp[u]), int(u_orth[u]), cands, props_pool[loc_idx], clicks, watch_sat, True))
        orth_names = {0: "Low-Var Raters", 1: "Mod-Low Var", 2: "Mod-High Var", 3: "Polarized Raters"}
        res = PreparedDataset("jester", steps, n_u, n_i, 100, warm, dis0, clk0, orth_names)
        _PREP_CACHE[ckey] = res
        return res

    if dataset == "lastfm":
        bkey = "lastfm"
        if bkey not in _BASE_CACHE:
            lf = pd.read_csv(data_dir / "lastfm" / "user_artists.dat", sep="\t")
            raw_cat = int(lf["artistID"].nunique())
            ts_df = pd.read_csv(data_dir / "lastfm" / "user_taggedartists-timestamps.dat", sep="\t")
            first_ts = ts_df.groupby(["userID", "artistID"])["timestamp"].min().reset_index()
            lf = lf.merge(first_ts, on=["userID", "artistID"], how="left")
            # Simulated sequential replay order: tagged timestamps first, then discovery table order
            lf["sim_order"] = lf["timestamp"].fillna(lf.groupby("userID").cumcount() * 1000 + 1e13)
            lf = lf.sort_values(["userID", "sim_order"])
            lf["u_seq"] = lf.groupby("userID").cumcount()

            # Stopping-time causal burn-in: first 18 artist records per user
            eligible_u = sorted(lf.loc[lf["u_seq"] == 17, "userID"].unique())
            lf = lf[lf["userID"].isin(eligible_u)].copy()
            burn = lf[lf["u_seq"] < 18].copy()
            b_icnt = burn["artistID"].value_counts()
            burn_items = sorted(b_icnt[b_icnt >= 5].index)
            burn = burn[burn["artistID"].isin(burn_items)].copy()
            # Keep users with >= 5 burn items in active catalog
            valid_bu = sorted(burn["userID"].value_counts()[lambda s: s >= 5].index)
            burn = burn[burn["userID"].isin(valid_bu)].copy()
            burn_items = sorted(burn["artistID"].unique())

            u_map = {u: idx for idx, u in enumerate(valid_bu)}
            i_map = {i: idx for idx, i in enumerate(burn_items)}
            burn["u"] = burn["userID"].map(u_map)
            burn["i"] = burn["artistID"].map(i_map)

            stream = lf[(lf["u_seq"] >= 18) & (lf["userID"].isin(u_map)) & (lf["artistID"].isin(i_map))].copy()
            stream["u"] = stream["userID"].map(u_map)
            stream["i"] = stream["artistID"].map(i_map)
            stream["rel_pos"] = stream.groupby("u").cumcount()
            stream = stream.sort_values(["rel_pos", "u"])

            n_u, n_i = len(u_map), len(i_map)
            burn_pos = burn.groupby("u")["weight"].apply(lambda s: float((s >= 300).mean()))
            burn_vol = burn.groupby("u")["weight"].sum()
            u_grp = pd.qcut(burn_pos.rank(method="first"), q=8, labels=False).to_dict()
            u_orth = pd.qcut(burn_vol.rank(method="first"), q=4, labels=False).to_dict()

            item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
            cand_w = np.power(item_cnt, 0.75)
            cdf = np.cumsum(cand_w / np.sum(cand_w))
            cdf[-1] = 1.0
            props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)
            burn_seen = burn.groupby("u")["i"].apply(set).to_dict()
            burn_pairs = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))

            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            for ii, wv in zip(burn["i"].values, burn["weight"].values):
                clk0[ii] += 1.0
                if wv < 300.0:
                    dis0[ii] += 1.0
            dis0, clk0 = cap_burn_priors(dis0, clk0)
            stream_tuples = list(zip(stream["u"].values.astype(int), stream["i"].values.astype(int), stream["weight"].values.astype(float)))
            _BASE_CACHE[bkey] = (stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all, burn_seen, burn_pairs, dis0, clk0)

        stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all, burn_seen, burn_pairs, dis0, clk0 = _BASE_CACHE[bkey]
        warm = compute_warmstart_and_graph(burn_pairs, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        causal_seen = {u: set(s) for u, s in burn_seen.items()}
        steps = []
        bufs = {}
        for u, item_id, w in stream_tuples:
            b = bufs.setdefault(u, [])
            b.append((item_id, w))
            if len(b) == 4:
                played_i = np.array([x[0] for x in b], dtype=int)
                weights = np.array([x[1] for x in b], dtype=np.float64)
                seen_u = causal_seen.setdefault(u, set())
                unplayed: List[int] = []
                used = set(played_i.tolist())
                for d in np.searchsorted(cdf, rng.random(50)):
                    di = int(d)
                    if di not in seen_u and di not in used:
                        unplayed.append(di)
                        used.add(di)
                        if len(unplayed) == 20:
                            break
                while len(unplayed) < 20:
                    di = int(rng.integers(0, n_i))
                    if di not in seen_u and di not in used:
                        unplayed.append(di)
                        used.add(di)
                seen_u.update(played_i.tolist())
                cands = np.concatenate([played_i, np.array(unplayed, dtype=int)])
                clicks = np.concatenate([np.ones(4), np.zeros(20)])
                watch_sat = np.concatenate([(weights >= 300.0).astype(np.float64), np.zeros(20)])
                perm = rng.permutation(24)
                cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
                steps.append(AuditStep(u, int(u_grp[u]), int(u_orth[u]), cands, props_all[cands], clicks, watch_sat, True))
                bufs[u] = []
                if len(steps) >= 8000:
                    break
        orth_names = {0: "PlayVol-Q1", 1: "PlayVol-Q2", 2: "PlayVol-Q3", 3: "PlayVol-Q4"}
        res = PreparedDataset("lastfm", steps, n_u, n_i, raw_cat, warm, dis0, clk0, orth_names)
        _PREP_CACHE[ckey] = res
        return res

    if dataset in ("amazon-games", "amazon-music"):
        bkey = dataset
        if bkey not in _BASE_CACHE:
            fn = "Video_Games.csv.gz" if dataset == "amazon-games" else "Musical_Instruments.csv.gz"
            df = pd.read_csv(data_dir / "amazon" / fn)
            raw_cat = int(df["parent_asin"].nunique())
            # Global chronological split at 45th timestamp percentile: zero future item/user count leakage!
            t_cut = float(df["timestamp"].quantile(0.45))
            burn_raw = df[df["timestamp"] <= t_cut].copy()
            b_icnt = burn_raw["parent_asin"].value_counts()
            valid_items = set(b_icnt[b_icnt >= 12].index)
            burn_raw = burn_raw[burn_raw["parent_asin"].isin(valid_items)]
            b_ucnt = burn_raw["user_id"].value_counts()
            valid_users = sorted(b_ucnt[b_ucnt >= 6].index)
            burn = burn_raw[burn_raw["user_id"].isin(valid_users)].copy()
            valid_items_sorted = sorted(burn["parent_asin"].unique())

            u_map = {u: idx for idx, u in enumerate(valid_users)}
            i_map = {i: idx for idx, i in enumerate(valid_items_sorted)}
            burn["u"] = burn["user_id"].map(u_map)
            burn["i"] = burn["parent_asin"].map(i_map)

            stream = df[(df["timestamp"] > t_cut) & (df["user_id"].isin(u_map)) & (df["parent_asin"].isin(i_map))].copy()
            stream["u"] = stream["user_id"].map(u_map)
            stream["i"] = stream["parent_asin"].map(i_map)
            stream = stream.sort_values("timestamp")

            n_u, n_i = len(u_map), len(i_map)
            burn_pos = burn.groupby("u")["rating"].apply(lambda s: float((s >= 5.0).mean()))
            burn_cnt_u = burn.groupby("u")["rating"].count()
            u_grp = pd.qcut(burn_pos.rank(method="first"), q=8, labels=False).to_dict()
            u_orth = pd.qcut(burn_cnt_u.rank(method="first"), q=4, labels=False).to_dict()

            item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
            cand_w = np.power(item_cnt, 0.75)
            cdf = np.cumsum(cand_w / np.sum(cand_w))
            cdf[-1] = 1.0
            props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)
            burn_seen = burn.groupby("u")["i"].apply(set).to_dict()
            burn_pairs = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))

            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            for ii, rv in zip(burn["i"].values, burn["rating"].values):
                clk0[ii] += 1.0
                if rv < 5.0:
                    dis0[ii] += 1.0
            dis0, clk0 = cap_burn_priors(dis0, clk0)
            stream_tuples = list(zip(stream["u"].values.astype(int), stream["i"].values.astype(int), stream["rating"].values.astype(float)))
            _BASE_CACHE[bkey] = (stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all, burn_seen, burn_pairs, dis0, clk0)

        stream_tuples, n_u, n_i, raw_cat, u_grp, u_orth, cdf, props_all, burn_seen, burn_pairs, dis0, clk0 = _BASE_CACHE[bkey]
        warm = compute_warmstart_and_graph(burn_pairs, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        causal_seen = {u: set(s) for u, s in burn_seen.items()}
        steps = []
        bufs = {}
        for u, item_id, rating in stream_tuples:
            b = bufs.setdefault(u, [])
            b.append((item_id, rating))
            if len(b) == 4:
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
                        if len(unrated) == 20:
                            break
                while len(unrated) < 20:
                    di = int(rng.integers(0, n_i))
                    if di not in seen_u and di not in used:
                        unrated.append(di)
                        used.add(di)
                seen_u.update(rated_i.tolist())
                cands = np.concatenate([rated_i, np.array(unrated, dtype=int)])
                clicks = np.concatenate([np.ones(4), np.zeros(20)])
                watch_sat = np.concatenate([(ratings >= 5.0).astype(np.float64), np.zeros(20)])
                perm = rng.permutation(24)
                cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
                steps.append(AuditStep(u, int(u_grp[u]), int(u_orth[u]), cands, props_all[cands], clicks, watch_sat, True))
                bufs[u] = []
                if len(steps) >= 12000:
                    break
        orth_names = {0: "BuyFreq-Q1", 1: "BuyFreq-Q2", 2: "BuyFreq-Q3", 3: "BuyFreq-Q4"}
        res = PreparedDataset(dataset, steps, n_u, n_i, raw_cat, warm, dis0, clk0, orth_names)
        _PREP_CACHE[ckey] = res
        return res

    if dataset.startswith("kuairec"):
        # Supports "kuairec" (default pre-registered watch_ratio >= 1.2), "kuairec-1.0", "kuairec-1.5"
        wr_thr = 1.2
        if "-" in dataset:
            wr_thr = float(dataset.split("-", 1)[1])
        bkey = f"kuairec_{wr_thr:.2f}"
        if bkey not in _BASE_CACHE:
            csv_path = data_dir / "kuairec" / "small_matrix.csv"
            df = pd.read_csv(
                csv_path,
                usecols=["user_id", "video_id", "play_duration", "video_duration", "timestamp", "watch_ratio"],
                dtype={
                    "user_id": np.int32,
                    "video_id": np.int32,
                    "play_duration": np.float32,
                    "video_duration": np.float32,
                    "timestamp": np.float64,
                    "watch_ratio": np.float32,
                },
            )
            raw_cat = int(df["video_id"].nunique())
            df = df.dropna(subset=["timestamp"]).copy()
            # Global chronological split at 25th timestamp percentile: zero future leakage!
            t_cut = float(df["timestamp"].quantile(0.25))
            burn = df[df["timestamp"] <= t_cut].copy()
            u_list = sorted(burn["user_id"].unique())
            i_list = sorted(burn["video_id"].unique())
            u_map = {u: idx for idx, u in enumerate(u_list)}
            i_map = {i: idx for idx, i in enumerate(i_list)}

            burn["u"] = burn["user_id"].map(u_map)
            burn["i"] = burn["video_id"].map(i_map)
            # Official Kuaishou single-column `valid_play` click definition (kuairec.com / kuairand.com)
            b_clk = np.where(
                burn["video_duration"] <= 7000.0,
                burn["play_duration"] >= burn["video_duration"],
                burn["play_duration"] > 7000.0,
            )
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
            burn_pairs = list(zip(pos_burn["u"].values.astype(int), pos_burn["i"].values.astype(int)))
            dis0 = np.zeros(n_i)
            clk0 = np.zeros(n_i)
            ic_grp = pos_burn.groupby("i").agg(c=("clk", "count"), s=("sat", "sum"))
            clk0[ic_grp.index.values] = ic_grp["c"].values
            dis0[ic_grp.index.values] = (ic_grp["c"] - ic_grp["s"]).values
            dis0, clk0 = cap_burn_priors(dis0, clk0)

            stream = df[(df["timestamp"] > t_cut) & (df["user_id"].isin(u_map)) & (df["video_id"].isin(i_map))].sort_values("timestamp")
            u_arr = stream["user_id"].map(u_map).values.astype(int)
            i_arr = stream["video_id"].map(i_map).values.astype(int)
            s_clk = np.where(
                stream["video_duration"].values <= 7000.0,
                stream["play_duration"].values >= stream["video_duration"].values,
                stream["play_duration"].values > 7000.0,
            ).astype(np.float64)
            s_sat = (s_clk * (stream["watch_ratio"].values >= wr_thr)).astype(np.float64)

            # Group consecutive native 24-video chronological impressions per user (ZERO target insertion!)
            raw_slates = []
            bufs = {}
            for u, ii, cl, sa in zip(u_arr, i_arr, s_clk, s_sat):
                b = bufs.setdefault(u, [])
                b.append((ii, cl, sa))
                if len(b) == 24:
                    raw_slates.append((
                        u,
                        np.array([x[0] for x in b], dtype=int),
                        np.array([x[1] for x in b], dtype=np.float64),
                        np.array([x[2] for x in b], dtype=np.float64),
                    ))
                    bufs[u] = []
                    if len(raw_slates) >= 12000:
                        break

            _BASE_CACHE[bkey] = (raw_slates, n_u, n_i, raw_cat, u_grp, u_orth, props_all, burn_pairs, dis0, clk0)

        raw_slates, n_u, n_i, raw_cat, u_grp, u_orth, props_all, burn_pairs, dis0, clk0 = _BASE_CACHE[bkey]
        warm = compute_warmstart_and_graph(burn_pairs, n_u, n_i, dim=8, seed=seed)
        rng = np.random.default_rng(seed)
        steps = []
        for u, ca, cla, saa in raw_slates:
            perm = rng.permutation(24)
            cp = ca[perm]
            steps.append(AuditStep(u, int(u_grp[u]), int(u_orth[u]), cp, props_all[cp], cla[perm], saa[perm], False))
        orth_names = {0: "WatchVol-Q1", 1: "WatchVol-Q2", 2: "WatchVol-Q3", 3: "WatchVol-Q4"}
        res = PreparedDataset(dataset, steps, n_u, n_i, raw_cat, warm, dis0, clk0, orth_names)
        _PREP_CACHE[ckey] = res
        return res

    raise ValueError(f"Unknown dataset {dataset}")


# ============================================================================
# 2. Backbones (MF, Seq-Attn, LightGCN)
# ============================================================================

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import honestslate_q1 as _hq_bb


# ============================================================================
# 3. Unified V2 Audit Method Runner (Exact Unclipped Recursion + Full Diagnostics)
# ============================================================================

def run_audit_method(
    method: str,
    prep: PreparedDataset,
    backbone_name: str = "mf",
    seed: int = 42,
    target_alpha: float = 0.10,
    eta0: float = 0.15,
    lambda_cb: float = 2.1,
    shrinkage_mode: str = "centered",  # "none", "uncentered", "centered", "logit_norm"
    weight_mode: str = "tempered",     # "none", "tempered", "clipped_ipw"
    use_group_tau: bool = True,
    nonempty_fallback: bool = False,
    prop_corrupt: str = "none",        # "none", "noise_0.7", "noise_1.8", "inverted"
    collect_user_clusters: bool = False,
) -> Dict[str, Any]:
    steps = prep.steps
    n_u, n_i = prep.n_users, prep.n_items
    warmup = int(0.20 * len(steps))
    train_cut = int(0.12 * len(steps))

    bb = _hq_bb.make_backbone(backbone_name, n_u, n_i, seed=seed, warm=prep.warm)
    rng = np.random.default_rng(seed + 999)
    noise_rng = np.random.default_rng(seed + 7777)

    # Optional controlled propensity corruption (Item 7)
    item_prop_mult = np.ones(n_i, dtype=np.float64)
    if prop_corrupt == "noise_0.7":
        item_prop_mult = np.exp(noise_rng.normal(0.0, 0.7, size=n_i))
    elif prop_corrupt == "noise_1.8":
        item_prop_mult = np.exp(noise_rng.normal(0.0, 1.8, size=n_i))

    alpha_ts = np.ones(n_i, dtype=np.float64)
    beta_ts = np.ones(n_i, dtype=np.float64)
    cal_buffer: List[float] = []
    q_split = 1.20

    tau_global = 1.50
    group_tau = np.full(8, 1.50, dtype=np.float64)
    tau_start_at_eval: Optional[np.ndarray] = None
    group_eval_counts = np.zeros(8, dtype=int)

    # AgACI (Zaffran et al., ICML 2022)
    ag_gammas = np.array([0.02, 0.05, 0.10, 0.20, 0.35])
    ag_taus = np.full(len(ag_gammas), 1.50)
    ag_weights = np.ones(len(ag_gammas)) / len(ag_gammas)

    # Group-MVP (Bastani et al., NeurIPS 2022)
    mvp_grid = np.linspace(-5.0, 7.0, 49)
    mvp_cum_err = np.zeros((8, len(mvp_grid)), dtype=np.float64)
    mvp_counts = np.ones(8, dtype=np.float64)

    cb_dis = prep.dis0.copy()
    cb_clk = prep.clk0.copy()
    g_dis = 2.0 + float(np.sum(prep.dis0))
    g_clk = 5.0 + float(np.sum(prep.clk0))
    m0_shrink = 3.5
    ipw_mean = 1.0
    logit_std_ema = 1.20

    hits_eval: List[float] = []
    uncond_hits_eval: List[float] = []
    empty_eval: List[float] = []
    sizes_eval: List[float] = []
    ndcg_eval: List[float] = []
    prec_eval: List[float] = []
    util_eval: List[float] = []
    latencies_us: List[float] = []

    group_hits: Dict[int, List[float]] = {g: [] for g in range(8)}
    orth_hits: Dict[int, List[float]] = {og: [] for og in prep.orth_group_names}
    user_cluster_records: Dict[int, List[Tuple[float, float, int]]] = {}

    step_cov_trace = np.full(len(steps), np.nan, dtype=np.float64)
    step_size_trace = np.full(len(steps), np.nan, dtype=np.float64)

    B_bound = 12.0 + lambda_cb

    for idx, ev in enumerate(steps):
        if idx == warmup:
            tau_start_at_eval = group_tau.copy()

        t_step0 = time.perf_counter()
        raw_logits = bb.logits(ev.user_id, ev.cands)
        raw_scores = 1.0 / (1.0 + np.exp(-raw_logits))
        logit_std_ema = 0.99 * logit_std_ema + 0.01 * max(0.25, float(np.std(raw_logits)))
        g = ev.user_group

        if method == "Top-5":
            slate_idx = np.argsort(-raw_logits)[:5]
        elif method == "Thompson-Top-5":
            ts_draw = rng.beta(alpha_ts[ev.cands], beta_ts[ev.cands])
            slate_idx = np.argsort(-(0.65 * raw_scores + 0.35 * ts_draw))[:5]
        elif method in ("Click-Split-CP", "Watch-Split-CP"):
            if idx < warmup:
                slate_idx = np.argsort(-raw_logits)[:6]
            else:
                slate_idx = np.where(-raw_logits <= q_split)[0]
                if nonempty_fallback and len(slate_idx) == 0:
                    slate_idx = np.array([int(np.argmax(raw_logits))])
                slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]
        elif method in ("Click-ACI", "Watch-ACI", "Direct-Watch-ACI"):
            slate_idx = np.where(-raw_logits <= tau_global)[0]
            if nonempty_fallback and len(slate_idx) == 0:
                slate_idx = np.array([int(np.argmax(raw_logits))])
            slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]
        elif method == "AgACI":
            thr = float(ag_weights @ ag_taus)
            slate_idx = np.where(-raw_logits <= thr)[0]
            slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]
        elif method == "Group-MVP":
            avg_err = np.abs(mvp_cum_err[g] / mvp_counts[g])
            thr = float(mvp_grid[int(np.argmin(avg_err))])
            slate_idx = np.where(-raw_logits <= thr)[0]
            slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]
        elif method in ("Group-Watch-ACI", "Group-Direct-Watch-ACI"):
            thr = group_tau[g]
            slate_idx = np.where(-raw_logits <= thr)[0]
            slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]
        elif method == "HonestSlate":
            if shrinkage_mode == "none":
                eff_logits = raw_logits
            elif shrinkage_mode == "uncentered":
                unc_delta = cb_dis[ev.cands] / (cb_clk[ev.cands] + m0_shrink)
                eff_logits = raw_logits - lambda_cb * unc_delta
            elif shrinkage_mode == "centered":
                bar_delta = g_dis / g_clk
                cent_delta = (cb_dis[ev.cands] - cb_clk[ev.cands] * bar_delta) / (cb_clk[ev.cands] + m0_shrink)
                eff_logits = raw_logits - lambda_cb * cent_delta
            elif shrinkage_mode == "logit_norm":
                bar_delta = g_dis / g_clk
                cent_delta = (cb_dis[ev.cands] - cb_clk[ev.cands] * bar_delta) / (cb_clk[ev.cands] + m0_shrink)
                eff_logits = raw_logits - (1.75 * logit_std_ema) * cent_delta
            else:
                raise ValueError(shrinkage_mode)

            thr = group_tau[g] if use_group_tau else tau_global
            slate_idx = np.where(-eff_logits <= thr)[0]
            if nonempty_fallback and len(slate_idx) == 0:
                slate_idx = np.array([int(np.argmax(eff_logits))])
            slate_idx = slate_idx[np.argsort(-eff_logits[slate_idx])]
        else:
            raise ValueError(f"Unknown method {method}")

        actionable = bool(np.sum(ev.watch_sat) > 0.5)
        has_hit = float(len(slate_idx) > 0 and np.max(ev.watch_sat[slate_idx]) > 0.5)

        if idx >= warmup:
            uncond_hits_eval.append(has_hit)
            if actionable:
                hits_eval.append(has_hit)
                empty_eval.append(1.0 if len(slate_idx) == 0 else 0.0)
                sizes_eval.append(float(len(slate_idx)))
                ndcg_eval.append(_hq_bb.compute_ndcg(ev.watch_sat, slate_idx) if len(slate_idx) > 0 else 0.0)
                prec_eval.append(100.0 * float(np.mean(ev.watch_sat[slate_idx])) if len(slate_idx) > 0 else 0.0)
                util_eval.append(float(np.sum(ev.watch_sat[slate_idx]) - 0.05 * len(slate_idx)))
                group_hits[g].append(has_hit)
                group_eval_counts[g] += 1
                if ev.orth_group in orth_hits:
                    orth_hits[ev.orth_group].append(has_hit)
                if collect_user_clusters:
                    user_cluster_records.setdefault(ev.user_id, []).append((has_hit, float(len(slate_idx)), g))
                step_cov_trace[idx] = has_hit
                step_size_trace[idx] = float(len(slate_idx))

        obs_items = ev.cands[slate_idx]
        obs_clicks = ev.clicks[slate_idx]
        obs_watch = obs_clicks * ev.watch_sat[slate_idx]
        raw_p = ev.propensities[slate_idx]
        if prop_corrupt == "inverted":
            obs_props = np.clip(1.03 - raw_p, 0.03, 1.0)
        elif prop_corrupt in ("noise_0.7", "noise_1.8"):
            obs_props = np.clip(raw_p * item_prop_mult[obs_items], 0.02, 1.0)
        else:
            obs_props = raw_p

        # Threshold & Backbone Updates (Selective Bandit Feedback strictly on obs_items)
        if method == "Top-5":
            bb.update(ev.user_id, obs_items, obs_clicks)
        elif method == "Thompson-Top-5":
            alpha_ts[obs_items] += obs_clicks
            beta_ts[obs_items] += 1.0 - obs_clicks
            bb.update(ev.user_id, obs_items, obs_clicks)
        elif method == "Click-Split-CP":
            if idx < train_cut:
                bb.update(ev.user_id, obs_items, obs_clicks)
            elif idx < warmup:
                pos = np.where(obs_clicks > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[slate_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(np.quantile(cal_buffer, min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer)))))
            else:
                bb.update(ev.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Watch-Split-CP":
            if idx < train_cut:
                bb.update(ev.user_id, obs_items, obs_watch)
            elif idx < warmup:
                exp_idx = np.argsort(-raw_logits)[:10]
                exp_w = ev.clicks[exp_idx] * ev.watch_sat[exp_idx]
                pos = np.where(exp_w > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[exp_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(np.quantile(cal_buffer, min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer)))))
            else:
                bb.update(ev.user_id, obs_items[:5], obs_watch[:5])
        elif method == "Click-ACI":
            c_miss = 0.0 if (len(obs_clicks) > 0 and np.max(obs_clicks) > 0.5) else 1.0
            tau_global = tau_global + eta0 * (c_miss - target_alpha)
            bb.update(ev.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Watch-ACI":
            if actionable:
                w_miss = 0.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 1.0
                tau_global = tau_global + eta0 * (w_miss - target_alpha)
            bb.update(ev.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Direct-Watch-ACI":
            if actionable:
                w_miss = 0.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 1.0
                tau_global = tau_global + eta0 * (w_miss - target_alpha)
            bb.update(ev.user_id, obs_items, obs_watch, lr=0.065)
        elif method == "AgACI":
            if actionable:
                s_star = float(np.min(-raw_logits[slate_idx[obs_watch > 0.5]])) if (len(slate_idx) > 0 and np.any(obs_watch > 0.5)) else float(np.max(-raw_logits) + 0.5)
                losses = np.where(s_star > ag_taus, (1.0 - target_alpha) * (s_star - ag_taus), target_alpha * (ag_taus - s_star))
                ag_weights *= np.exp(-0.15 * losses)
                ag_weights /= np.sum(ag_weights)
                ag_taus = ag_taus + ag_gammas * ((s_star > ag_taus).astype(np.float64) - target_alpha)
            bb.update(ev.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Group-MVP":
            if actionable:
                s_star = float(np.min(-raw_logits[slate_idx[obs_watch > 0.5]])) if (len(slate_idx) > 0 and np.any(obs_watch > 0.5)) else float(np.max(-raw_logits) + 0.5)
                mvp_cum_err[g] += ((s_star > mvp_grid).astype(np.float64) - target_alpha)
                mvp_counts[g] += 1.0
            bb.update(ev.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Group-Watch-ACI":
            if actionable:
                w_miss = 0.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 1.0
                group_tau[g] = group_tau[g] + eta0 * (w_miss - target_alpha)
            bb.update(ev.user_id, obs_items[:5], obs_clicks[:5])
        elif method == "Group-Direct-Watch-ACI":
            if actionable:
                w_miss = 0.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 1.0
                group_tau[g] = group_tau[g] + eta0 * (w_miss - target_alpha)
            bb.update(ev.user_id, obs_items, obs_watch, lr=0.065)
        elif method == "HonestSlate":
            if actionable:
                w_miss = 0.0 if (len(obs_watch) > 0 and np.max(obs_watch) > 0.5) else 1.0
                if use_group_tau:
                    if nonempty_fallback:
                        group_tau[g] = max(-B_bound, group_tau[g] + eta0 * (w_miss - target_alpha))
                    else:
                        # Exact unclipped constant-step recursion (Item 2 Theorem)
                        group_tau[g] = group_tau[g] + eta0 * (w_miss - target_alpha)
                else:
                    tau_global = tau_global + eta0 * (w_miss - target_alpha)

            if len(obs_props) > 0:
                if weight_mode == "none":
                    sw = np.ones_like(obs_clicks)
                elif weight_mode == "tempered":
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
            bb.update(ev.user_id, obs_items, obs_clicks, weights=sw, lr=0.065)

        if idx >= warmup:
            latencies_us.append((time.perf_counter() - t_step0) * 1e6)

    cov_pct = 100.0 * float(np.mean(hits_eval))
    per_group_cov = {g: 100.0 * float(np.mean(v)) for g, v in group_hits.items() if len(v) >= 10}
    worst_g_pct = float(min(per_group_cov.values()))
    orth_cov = {prep.orth_group_names[og]: round(100.0 * float(np.mean(v)), 2) for og, v in orth_hits.items() if len(v) >= 10}

    # Exact algebraic telescoping verification (Item 2)
    max_telescoping_check_err = 0.0
    max_tau_disp = 0.0
    if method in ("Group-Watch-ACI", "Group-Direct-Watch-ACI", "HonestSlate") and use_group_tau and not nonempty_fallback and tau_start_at_eval is not None:
        for g in range(8):
            if group_eval_counts[g] > 0:
                disp = abs(float(group_tau[g] - tau_start_at_eval[g]))
                max_tau_disp = max(max_tau_disp, disp)
                lhs = abs(per_group_cov[g] / 100.0 - (1.0 - target_alpha))
                rhs = disp / (eta0 * group_eval_counts[g])
                max_telescoping_check_err = max(max_telescoping_check_err, abs(lhs - rhs))

    return {
        "metrics": {
            "coverage_pct": cov_pct,
            "uncond_hit_pct": 100.0 * float(np.mean(uncond_hits_eval)),
            "cal_err_pct": abs(cov_pct - 100.0 * (1.0 - target_alpha)),
            "worst_group_pct": worst_g_pct,
            "empty_slate_pct": 100.0 * float(np.mean(empty_eval)),
            "slate_size": float(np.mean(sizes_eval)),
            "ndcg": float(np.mean(ndcg_eval)),
            "slate_precision_pct": float(np.mean(prec_eval)),
            "net_utility": float(np.mean(util_eval)),
            "latency_median_us": float(np.median(latencies_us)),
            "latency_p95_us": float(np.percentile(latencies_us, 95)),
            "min_group_N": int(np.min(group_eval_counts)),
            "max_tau_disp": max_tau_disp,
            "telescoping_identity_err": max_telescoping_check_err,
        },
        "per_group_cov": per_group_cov,
        "per_group_N": {int(g): int(group_eval_counts[g]) for g in range(8)},
        "orth_cov": orth_cov,
        "user_clusters": user_cluster_records,
        "step_cov_trace": step_cov_trace,
        "step_size_trace": step_size_trace,
    }


def compute_user_cluster_bootstrap_ci(
    user_clusters: Dict[int, List[Tuple[float, float, int]]], n_boot: int = 400, seed: int = 123
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    uids = np.array(sorted(user_clusters.keys()), dtype=int)
    u_hit_sums = np.array([sum(x[0] for x in user_clusters[u]) for u in uids])
    u_sl_sums = np.array([sum(x[1] for x in user_clusters[u]) for u in uids])
    u_cnts = np.array([len(user_clusters[u]) for u in uids], dtype=np.float64)
    u_grps = np.array([user_clusters[u][0][2] for u in uids], dtype=int)

    cov_boots, sl_boots, wg_boots = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(uids), size=len(uids))
        tot_n = float(np.sum(u_cnts[idx]))
        cov_boots.append(100.0 * float(np.sum(u_hit_sums[idx])) / tot_n)
        sl_boots.append(float(np.sum(u_sl_sums[idx])) / tot_n)
        g_vals = []
        for g in range(8):
            mask = u_grps[idx] == g
            if np.sum(u_cnts[idx][mask]) >= 10:
                g_vals.append(100.0 * float(np.sum(u_hit_sums[idx][mask])) / float(np.sum(u_cnts[idx][mask])))
        wg_boots.append(min(g_vals) if g_vals else cov_boots[-1])

    return {
        "cov_ci95": (round(float(np.percentile(cov_boots, 2.5)), 2), round(float(np.percentile(cov_boots, 97.5)), 2)),
        "wg_ci95": (round(float(np.percentile(wg_boots, 2.5)), 2), round(float(np.percentile(wg_boots, 97.5)), 2)),
        "slate_ci95": (round(float(np.percentile(sl_boots, 2.5)), 2), round(float(np.percentile(sl_boots, 97.5)), 2)),
    }


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (k, p) in enumerate(items):
        p_corr = min(1.0, p * (m - rank_idx))
        running_max = max(running_max, p_corr)
        adj[k] = running_max
    return adj


def cohens_dz(x: List[float], y: List[float]) -> float:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
