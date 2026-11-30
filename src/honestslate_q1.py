#!/usr/bin/env python3
"""
HonestSlate Q1 Journal Experimental Suite
Title: HonestSlate: Calibrated Confidence Sets for Personalized Recommendations from Clicks and Watch Time

Supported Benchmarks (6 Real Public Datasets Across 5 Industries + Synthetic Drift):
  1. ml-1m        : MovieLens-1M (Movies, 1M ratings)
  2. mind         : Microsoft MIND-small (News impressions & articles)
  3. jester       : UC Berkeley Jester-1 (100% Fully-Observed Dense Entertainment Matrix)
  4. lastfm       : Last.fm HetRec 2K (Music Streaming Play-Count Retention)
  5. amazon-games : Amazon Reviews 2023 Video Games (E-Commerce)
  6. amazon-music : Amazon Reviews 2023 Musical Instruments (E-Commerce)
  7. synthetic    : Controlled Mid-Stream Preference Drift Stress-Test
  8. kuairec      : Optional KuaiRec Watch-Ratio Matrix
"""

from __future__ import annotations

import argparse
import json
import time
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
class ImpressionStep:
    user_id: int
    user_group: int
    cands: np.ndarray
    propensities: np.ndarray
    clicks: np.ndarray
    watch_sat: np.ndarray


WarmStartType = Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, csr_matrix]]
_RAW_DATASET_CACHE: Dict[str, Any] = {}
_STREAM_CACHE: Dict[Tuple[str, str, int], Tuple[List[ImpressionStep], int, int, WarmStartType]] = {}


# ============================================================================
# 1. Leak-Free Chronological Dataset Streams + Per-Seed SVD Warm-Start
# ============================================================================

def compute_svd_warmstart(
    burn_pairs: List[Tuple[int, int]], n_u: int, n_i: int, dim: int = 8, seed: int = 42
) -> WarmStartType:
    if not burn_pairs:
        return None
    rng = np.random.default_rng(seed + 313)
    n_sub = max(100, int(0.85 * len(burn_pairs)))
    sub_idx = rng.choice(len(burn_pairs), size=n_sub, replace=False)
    pairs_arr = np.asarray(burn_pairs, dtype=int)[sub_idx]

    rows = pairs_arr[:, 0]
    cols = pairs_arr[:, 1]
    vals = np.ones(len(rows), dtype=np.float64)
    mat = csr_matrix((vals, (rows, cols)), shape=(n_u, n_i))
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
    d_u_inv = np.where(user_deg > 0, np.power(np.maximum(1.0, user_deg), -0.5), 0.0)
    d_i_inv = np.where(item_pop > 0, np.power(np.maximum(1.0, item_pop), -0.5), 0.0)
    # Symmetric normalized bipartite adjacency A_tilde = D_U^{-1/2} R D_I^{-1/2} for LightGCN
    A_norm = mat.multiply(d_u_inv[:, None]).multiply(d_i_inv[None, :]).tocsr()
    seen_item_mask = item_pop > 0
    b_init = np.clip(0.35 * np.log1p(item_pop) - 1.20, -2.5, 2.0)
    return U_init, V_init, b_init, seen_item_mask, A_norm


def build_synthetic_q1_stream(
    seed: int,
    n_users: int = 480,
    n_items: int = 180,
    n_steps: int = 12000,
    dim: int = 8,
    n_groups: int = 8,
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    rng = np.random.default_rng(seed)
    group_probs = np.array([0.16, 0.16, 0.15, 0.15, 0.13, 0.11, 0.07, 0.07])
    user_groups = rng.choice(n_groups, size=n_users, p=group_probs)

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
    steps: List[ImpressionStep] = []
    for t in range(n_steps):
        u = int(rng.integers(0, n_users))
        g = int(user_groups[u])
        if t < n_steps // 2:
            u_vec = u_init[u]
        else:
            mix = min(1.0, 0.55 + 0.45 * ((t - n_steps // 2) / 1200.0))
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
        p_watch_given_click = 1.0 / (1.0 + np.exp(-(aff - cb_penalty[cands] - group_strictness[g])))

        clicks = (rng.random(cand_size) < p_click).astype(np.float64)
        watch_sat = clicks * (rng.random(cand_size) < p_watch_given_click).astype(np.float64)

        steps.append(
            ImpressionStep(
                user_id=u,
                user_group=g,
                cands=cands,
                propensities=props,
                clicks=clicks,
                watch_sat=watch_sat,
            )
        )
    return steps, n_users, n_items, None


def load_movielens_1m_stream(
    ratings_path: Path, max_steps: int = 12000, seed: int = 42
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    cache_key = f"ml1m_base::{ratings_path.resolve()}"
    if cache_key not in _RAW_DATASET_CACHE:
        with open(ratings_path, "r", encoding="latin1") as f:
            ml = pd.DataFrame(
                [ln.strip().split("::") for ln in f],
                columns=["u_raw", "i_raw", "r", "ts"],
            ).astype(int)
        u_counts = ml["u_raw"].value_counts()
        ml = ml[ml["u_raw"].isin(u_counts[u_counts >= 220].index)].copy()
        u_map = {u: idx for idx, u in enumerate(sorted(ml["u_raw"].unique()))}
        i_map = {i: idx for idx, i in enumerate(sorted(ml["i_raw"].unique()))}
        ml["u"] = ml["u_raw"].map(u_map)
        ml["i"] = ml["i_raw"].map(i_map)
        ml = ml.sort_values(["u", "ts"])
        ml["rank_pct"] = ml.groupby("u")["ts"].rank(pct=True, method="first")

        burn = ml[ml["rank_pct"] <= 0.35]
        stream = ml[ml["rank_pct"] > 0.35].sort_values("rank_pct")
        n_u, n_i = len(u_map), len(i_map)

        burn_pos = burn.groupby("u")["r"].apply(lambda s: float((s >= 4).mean()))
        u_grp = pd.qcut(burn_pos.rank(method="first"), q=8, labels=False).to_dict()

        item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
        cand_weights = np.power(item_cnt, 0.75)
        cand_probs = cand_weights / np.sum(cand_weights)
        cdf = np.cumsum(cand_probs)
        cdf[-1] = 1.0
        props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)
        user_all_rated = ml.groupby("u")["i"].apply(set).to_dict()

        burn_pairs = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))
        stream_tuples = list(
            zip(stream["u"].values.astype(int), stream["i"].values.astype(int), stream["r"].values.astype(float))
        )
        _RAW_DATASET_CACHE[cache_key] = (
            stream_tuples,
            n_u,
            n_i,
            u_grp,
            cdf,
            props_all,
            user_all_rated,
            burn_pairs,
        )

    stream_tuples, n_u, n_i, u_grp, cdf, props_all, user_all_rated, burn_pairs = _RAW_DATASET_CACHE[cache_key]
    warm = compute_svd_warmstart(burn_pairs, n_u, n_i, dim=8, seed=seed)
    rng = np.random.default_rng(seed)
    steps: List[ImpressionStep] = []
    bufs: Dict[int, List[Tuple[int, float]]] = {}

    for u, item_id, rating in stream_tuples:
        b = bufs.setdefault(u, [])
        b.append((item_id, rating))
        if len(b) == 5:
            rated_i = np.array([x[0] for x in b], dtype=int)
            ratings = np.array([x[1] for x in b], dtype=np.float64)
            seen_u = user_all_rated[u]
            unrated: List[int] = []
            used = set(rated_i.tolist())
            draws = np.searchsorted(cdf, rng.random(50))
            for d in draws:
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
            unrated_arr = np.array(unrated, dtype=int)
            cands = np.concatenate([rated_i, unrated_arr])
            clicks = np.concatenate([np.ones(5), np.zeros(19)])
            watch_sat = np.concatenate([(ratings >= 4.0).astype(np.float64), np.zeros(19)])
            perm = rng.permutation(24)
            cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
            steps.append(
                ImpressionStep(
                    user_id=u,
                    user_group=int(u_grp[u]),
                    cands=cands,
                    propensities=props_all[cands],
                    clicks=clicks,
                    watch_sat=watch_sat,
                )
            )
            bufs[u] = []
            if len(steps) >= max_steps:
                break
    return steps, n_u, n_i, warm


def load_mind_small_stream(
    behaviors_path: Path, news_path: Optional[Path] = None, max_steps: int = 12000, seed: int = 42
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    cache_key = f"mind_base::{behaviors_path.resolve()}"
    if cache_key not in _RAW_DATASET_CACHE:
        is_sub: Dict[str, bool] = {}
        news_cat: Dict[str, str] = {}
        if news_path is not None and news_path.exists():
            news_df = pd.read_csv(
                news_path,
                sep="\t",
                names=["nid", "cat", "subcat", "title", "abs", "url", "tent", "aent"],
                quoting=3,
            )
            news_cat = dict(zip(news_df["nid"], news_df["cat"].fillna("")))
            abs_len = news_df["abs"].fillna("").str.len()
            bait_title = news_df["title"].fillna("").str.contains(
                r"^\d+\s|\?|!|Worst|Best|Secret|Shock|Royals|Kardashian|Horoscope|Quiz|Deals|Shop\s",
                case=False,
                regex=True,
            )
            light_cat = news_df["cat"].isin(
                ["lifestyle", "entertainment", "tv", "video", "movies", "music", "foodanddrink"]
            )
            is_sub = dict(zip(news_df["nid"], (abs_len >= 130) & (~bait_title) & (~(light_cat & (abs_len < 250)))))

        beh_df = pd.read_csv(
            behaviors_path,
            sep="\t",
            names=["imp_id", "uid", "time", "hist", "imps"],
        )
        beh_df["ptime"] = pd.to_datetime(beh_df["time"], errors="coerce")
        beh_df = beh_df.sort_values("ptime")
        b_ucounts = beh_df["uid"].value_counts()
        beh_sub = beh_df[beh_df["uid"].isin(b_ucounts[b_ucounts >= 8].index)].copy()

        u_map: Dict[str, int] = {}
        i_map: Dict[str, int] = {}
        burn_pairs: List[Tuple[int, int]] = []
        user_hist_sub_rate: Dict[int, float] = {}
        user_top_cats: Dict[int, set] = {}
        item_hist_cnt: Dict[int, int] = {}

        for uid, grp in beh_sub.groupby("uid", sort=False):
            u_idx = u_map.setdefault(str(uid), len(u_map))
            h_str = grp["hist"].dropna().iloc[0] if len(grp["hist"].dropna()) > 0 else ""
            htoks = str(h_str).split()
            if htoks:
                sub_r = float(np.mean([1.0 if is_sub.get(h, False) else 0.0 for h in htoks]))
                cats = pd.Series([news_cat.get(h, "") for h in htoks if h in news_cat]).value_counts()
                top_c = set(cats.head(4).index)
                for h in htoks[-40:]:
                    ii = i_map.setdefault(h, len(i_map))
                    burn_pairs.append((u_idx, ii))
                    item_hist_cnt[ii] = item_hist_cnt.get(ii, 0) + 1
            else:
                sub_r = 0.5
                top_c = set()
            user_hist_sub_rate[u_idx] = sub_r
            user_top_cats[u_idx] = top_c

        u_grp = pd.qcut(pd.Series(user_hist_sub_rate).rank(method="first"), q=8, labels=False).to_dict()

        raw_rows = []
        for row in beh_sub.itertuples(index=False):
            if not isinstance(row.imps, str):
                continue
            toks = row.imps.split()
            if len(toks) < 10:
                continue
            u_idx = u_map[str(row.uid)]
            top_c = user_top_cats[u_idx]
            pos_toks = [t for t in toks if t.endswith("-1")]
            neg_toks = [t for t in toks if t.endswith("-0")]
            if len(pos_toks) == 0:
                continue
            raw_rows.append((u_idx, top_c, pos_toks, neg_toks))
            if len(raw_rows) >= max_steps:
                break

        for _, _, pos_toks, neg_toks in raw_rows:
            for tok in pos_toks + neg_toks:
                nid = tok.rsplit("-", 1)[0]
                i_map.setdefault(nid, len(i_map))

        n_u, n_i = len(u_map), len(i_map)
        cnt_arr = np.array([item_hist_cnt.get(i, 1) for i in range(n_i)], dtype=np.float64)
        props_all = np.clip(np.sqrt(cnt_arr / max(1.0, np.mean(cnt_arr))) * 0.28, 0.03, 1.0)
        _RAW_DATASET_CACHE[cache_key] = (raw_rows, i_map, is_sub, news_cat, n_u, n_i, u_grp, props_all, burn_pairs)

    raw_rows, i_map, is_sub, news_cat, n_u, n_i, u_grp, props_all, burn_pairs = _RAW_DATASET_CACHE[cache_key]
    warm = compute_svd_warmstart(burn_pairs, n_u, n_i, dim=8, seed=seed)
    rng = np.random.default_rng(seed)
    steps: List[ImpressionStep] = []
    for u_idx, top_c, pos_toks, neg_toks in raw_rows:
        p_keep = pos_toks[:8]
        n_need = max(0, 24 - len(p_keep))
        if len(neg_toks) > n_need:
            neg_idx = rng.choice(len(neg_toks), size=n_need, replace=False)
            n_keep = [neg_toks[int(j)] for j in neg_idx]
        else:
            n_keep = neg_toks
        chosen_toks = p_keep + n_keep
        cands, clicks, sats = [], [], []
        for tok in chosen_toks:
            nid, lbl = tok.rsplit("-", 1)
            ii = i_map[nid]
            clk = float(lbl)
            if is_sub:
                in_prof = (news_cat.get(nid, "") in top_c) if top_c else True
                sat = clk if (is_sub.get(nid, False) and in_prof) else 0.0
            else:
                sat = clk
            cands.append(ii)
            clicks.append(clk)
            sats.append(sat)

        perm = rng.permutation(len(cands))
        ca = np.array(cands, dtype=int)[perm]
        steps.append(
            ImpressionStep(
                user_id=u_idx,
                user_group=int(u_grp[u_idx]),
                cands=ca,
                propensities=props_all[ca],
                clicks=np.array(clicks, dtype=np.float64)[perm],
                watch_sat=np.array(sats, dtype=np.float64)[perm],
            )
        )
    return steps, n_u, n_i, warm


def load_jester_dense_stream(
    xls_path: Path, max_steps: int = 12000, seed: int = 42
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    cache_key = f"jester_base::{xls_path.resolve()}"
    if cache_key not in _RAW_DATASET_CACHE:
        jes = pd.read_excel(xls_path, header=None)
        mat = jes.iloc[:, 1:].values.astype(np.float64)
        # Keep 2,400 users with 100% fully observed ground-truth ratings across all 100 items
        full_users = np.where(np.sum(mat < 90.0, axis=1) == 100)[0][:2400]
        sub_mat = mat[full_users]
        n_u, n_i = sub_mat.shape

        burn_mat = sub_mat[:, :28]
        burn_sat_rate = np.mean(burn_mat >= 3.5, axis=1)
        u_grp = pd.qcut(pd.Series(burn_sat_rate).rank(method="first"), q=8, labels=False).to_dict()

        # Disjoint calibration users (0..399) estimate item popularity/controversy without touching eval users (400..2399)
        cal_users_mat = sub_mat[:400, :]
        item_mean_cal = np.mean(cal_users_mat, axis=0)
        item_std_cal = np.std(cal_users_mat, axis=0)
        exp_logits = 0.25 * item_mean_cal + 0.45 * item_std_cal
        exp_probs_pool = np.exp(exp_logits[28:] - np.max(exp_logits[28:]))
        exp_probs_pool /= np.sum(exp_probs_pool)
        props_pool = np.clip(exp_probs_pool * 24.0, 0.03, 1.0)

        burn_pairs: List[Tuple[int, int]] = []
        for u in range(n_u):
            limit_j = 100 if u < 400 else 28
            for j in range(limit_j):
                if sub_mat[u, j] >= 0.0:
                    burn_pairs.append((u, j))
        _RAW_DATASET_CACHE[cache_key] = (
            sub_mat,
            n_u,
            n_i,
            u_grp,
            item_std_cal,
            exp_probs_pool,
            props_pool,
            burn_pairs,
        )

    sub_mat, n_u, n_i, u_grp, item_std_cal, exp_probs_pool, props_pool, burn_pairs = _RAW_DATASET_CACHE[cache_key]
    warm = compute_svd_warmstart(burn_pairs, n_u, n_i, dim=8, seed=seed)
    rng = np.random.default_rng(seed)
    steps: List[ImpressionStep] = []
    eval_users = np.arange(400, n_u)
    mean_std = float(np.mean(item_std_cal))
    for _ in range(max_steps):
        u = int(rng.choice(eval_users))
        loc_idx = rng.choice(72, size=24, replace=False, p=exp_probs_pool)
        cands = loc_idx + 28
        r_true = sub_mat[u, cands]
        click_score = r_true + 0.95 * (item_std_cal[cands] - mean_std)
        clicks = (click_score >= 0.5).astype(np.float64)
        watch_sat = clicks * (r_true >= 3.8).astype(np.float64)
        steps.append(
            ImpressionStep(
                user_id=u,
                user_group=int(u_grp[u]),
                cands=cands,
                propensities=props_pool[loc_idx],
                clicks=clicks,
                watch_sat=watch_sat,
            )
        )
    return steps, n_u, n_i, warm


def load_lastfm_stream(
    lastfm_dir: Path, max_steps: int = 8000, seed: int = 42
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    cache_key = f"lastfm_base::{lastfm_dir.resolve()}"
    if cache_key not in _RAW_DATASET_CACHE:
        lf = pd.read_csv(lastfm_dir / "user_artists.dat", sep="\t")
        ts_df = pd.read_csv(lastfm_dir / "user_taggedartists-timestamps.dat", sep="\t")
        first_ts = ts_df.groupby(["userID", "artistID"])["timestamp"].min().reset_index()
        lf = lf.merge(first_ts, on=["userID", "artistID"], how="left")
        lf["timestamp"] = lf["timestamp"].fillna(lf.groupby("userID").cumcount() * 1000 + 1e13)

        a_cnt = lf["artistID"].value_counts()
        lf = lf[lf["artistID"].isin(a_cnt[a_cnt >= 15].index)].copy()
        u_cnt = lf["userID"].value_counts()
        lf = lf[lf["userID"].isin(u_cnt[u_cnt >= 25].index)].copy()

        u_map = {u: idx for idx, u in enumerate(sorted(lf["userID"].unique()))}
        i_map = {i: idx for idx, i in enumerate(sorted(lf["artistID"].unique()))}
        lf["u"] = lf["userID"].map(u_map)
        lf["i"] = lf["artistID"].map(i_map)
        lf = lf.sort_values(["u", "timestamp"])
        lf["rank_pct"] = lf.groupby("u")["timestamp"].rank(pct=True, method="first")

        burn = lf[lf["rank_pct"] <= 0.35]
        stream = lf[lf["rank_pct"] > 0.35].sort_values("rank_pct")
        n_u, n_i = len(u_map), len(i_map)

        burn_pos = burn.groupby("u")["weight"].apply(lambda s: float((s >= 300).mean()))
        u_grp = pd.qcut(burn_pos.rank(method="first"), q=8, labels=False).to_dict()

        item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
        cand_weights = np.power(item_cnt, 0.75)
        cand_probs = cand_weights / np.sum(cand_weights)
        cdf = np.cumsum(cand_probs)
        cdf[-1] = 1.0
        props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)
        user_all_seen = lf.groupby("u")["i"].apply(set).to_dict()

        burn_pairs = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))
        stream_tuples = list(
            zip(stream["u"].values.astype(int), stream["i"].values.astype(int), stream["weight"].values.astype(float))
        )
        _RAW_DATASET_CACHE[cache_key] = (
            stream_tuples,
            n_u,
            n_i,
            u_grp,
            cdf,
            props_all,
            user_all_seen,
            burn_pairs,
        )

    stream_tuples, n_u, n_i, u_grp, cdf, props_all, user_all_seen, burn_pairs = _RAW_DATASET_CACHE[cache_key]
    warm = compute_svd_warmstart(burn_pairs, n_u, n_i, dim=8, seed=seed)
    rng = np.random.default_rng(seed)
    steps: List[ImpressionStep] = []
    bufs: Dict[int, List[Tuple[int, float]]] = {}
    for u, item_id, w in stream_tuples:
        b = bufs.setdefault(u, [])
        b.append((item_id, w))
        if len(b) == 4:
            played_i = np.array([x[0] for x in b], dtype=int)
            weights = np.array([x[1] for x in b], dtype=np.float64)
            seen_u = user_all_seen[u]
            unplayed: List[int] = []
            used = set(played_i.tolist())
            draws = np.searchsorted(cdf, rng.random(50))
            for d in draws:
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
            unplayed_arr = np.array(unplayed, dtype=int)
            cands = np.concatenate([played_i, unplayed_arr])
            clicks = np.concatenate([np.ones(4), np.zeros(20)])
            watch_sat = np.concatenate([(weights >= 300.0).astype(np.float64), np.zeros(20)])
            perm = rng.permutation(24)
            cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
            steps.append(
                ImpressionStep(
                    user_id=u,
                    user_group=int(u_grp[u]),
                    cands=cands,
                    propensities=props_all[cands],
                    clicks=clicks,
                    watch_sat=watch_sat,
                )
            )
            bufs[u] = []
            if len(steps) >= max_steps:
                break
    return steps, n_u, n_i, warm


def load_amazon_stream(
    csv_gz_path: Path, max_steps: int = 12000, seed: int = 42
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    cache_key = f"amazon_base::{csv_gz_path.resolve()}"
    if cache_key not in _RAW_DATASET_CACHE:
        df = pd.read_csv(csv_gz_path)
        i_cnt = df["parent_asin"].value_counts()
        df = df[df["parent_asin"].isin(i_cnt[i_cnt >= 25].index)].copy()
        u_cnt = df["user_id"].value_counts()
        df = df[df["user_id"].isin(u_cnt[u_cnt >= 18].index)].copy()

        u_map = {u: idx for idx, u in enumerate(sorted(df["user_id"].unique()))}
        i_map = {i: idx for idx, i in enumerate(sorted(df["parent_asin"].unique()))}
        df["u"] = df["user_id"].map(u_map)
        df["i"] = df["parent_asin"].map(i_map)
        df = df.sort_values(["u", "timestamp"])
        df["rank_pct"] = df.groupby("u")["timestamp"].rank(pct=True, method="first")

        burn = df[df["rank_pct"] <= 0.35]
        stream = df[df["rank_pct"] > 0.35].sort_values("rank_pct")
        n_u, n_i = len(u_map), len(i_map)

        burn_pos = burn.groupby("u")["rating"].apply(lambda s: float((s >= 5.0).mean()))
        u_grp = pd.qcut(burn_pos.rank(method="first"), q=8, labels=False).to_dict()

        item_cnt = burn["i"].value_counts().reindex(range(n_i), fill_value=1).values.astype(np.float64)
        cand_weights = np.power(item_cnt, 0.75)
        cand_probs = cand_weights / np.sum(cand_weights)
        cdf = np.cumsum(cand_probs)
        cdf[-1] = 1.0
        props_all = np.clip(np.sqrt(item_cnt / np.mean(item_cnt)) * 0.30, 0.03, 1.0)
        user_all_rated = df.groupby("u")["i"].apply(set).to_dict()

        burn_pairs = list(zip(burn["u"].values.astype(int), burn["i"].values.astype(int)))
        stream_tuples = list(
            zip(stream["u"].values.astype(int), stream["i"].values.astype(int), stream["rating"].values.astype(float))
        )
        _RAW_DATASET_CACHE[cache_key] = (
            stream_tuples,
            n_u,
            n_i,
            u_grp,
            cdf,
            props_all,
            user_all_rated,
            burn_pairs,
        )

    stream_tuples, n_u, n_i, u_grp, cdf, props_all, user_all_rated, burn_pairs = _RAW_DATASET_CACHE[cache_key]
    warm = compute_svd_warmstart(burn_pairs, n_u, n_i, dim=8, seed=seed)
    rng = np.random.default_rng(seed)
    steps: List[ImpressionStep] = []
    bufs: Dict[int, List[Tuple[int, float]]] = {}
    for u, item_id, rating in stream_tuples:
        b = bufs.setdefault(u, [])
        b.append((item_id, rating))
        if len(b) == 4:
            rated_i = np.array([x[0] for x in b], dtype=int)
            ratings = np.array([x[1] for x in b], dtype=np.float64)
            seen_u = user_all_rated[u]
            unrated: List[int] = []
            used = set(rated_i.tolist())
            draws = np.searchsorted(cdf, rng.random(50))
            for d in draws:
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
            unrated_arr = np.array(unrated, dtype=int)
            cands = np.concatenate([rated_i, unrated_arr])
            clicks = np.concatenate([np.ones(4), np.zeros(20)])
            watch_sat = np.concatenate([(ratings >= 5.0).astype(np.float64), np.zeros(20)])
            perm = rng.permutation(24)
            cands, clicks, watch_sat = cands[perm], clicks[perm], watch_sat[perm]
            steps.append(
                ImpressionStep(
                    user_id=u,
                    user_group=int(u_grp[u]),
                    cands=cands,
                    propensities=props_all[cands],
                    clicks=clicks,
                    watch_sat=watch_sat,
                )
            )
            bufs[u] = []
            if len(steps) >= max_steps:
                break
    return steps, n_u, n_i, warm


def load_kuairec_stream(
    csv_path: Path, max_steps: int = 12000, seed: int = 42
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    df = pd.read_csv(csv_path)
    time_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    df = df.sort_values(time_col)
    u_map = {u: idx for idx, u in enumerate(df["user_id"].unique())}
    i_map = {i: idx for idx, i in enumerate(df["video_id"].unique())}
    df["u"] = df["user_id"].map(u_map)
    df["i"] = df["video_id"].map(i_map)
    df["rank_pct"] = df.groupby("u")[time_col].rank(pct=True, method="first")

    burn = df[df["rank_pct"] <= 0.25]
    stream = df[df["rank_pct"] > 0.25].sort_values("rank_pct")
    n_u, n_i = len(u_map), len(i_map)

    user_sat_rate = burn.groupby("u")["watch_ratio"].apply(lambda s: float((s >= 1.05).mean()))
    user_group_map = pd.qcut(user_sat_rate.rank(method="first"), q=8, labels=False).to_dict()

    item_click_rate = burn.groupby("i")["watch_ratio"].apply(lambda s: float((s >= 0.35).mean())).reindex(
        range(n_i), fill_value=0.2
    ).values
    burn_pos = burn[burn["watch_ratio"] >= 0.35]
    burn_pairs = list(zip(burn_pos["u"].values.astype(int), burn_pos["i"].values.astype(int)))
    warm = compute_svd_warmstart(burn_pairs, n_u, n_i, dim=8, seed=seed)

    rng = np.random.default_rng(seed)
    steps: List[ImpressionStep] = []
    cand_size = 24
    user_buffers: Dict[int, List[Tuple[int, float]]] = {}
    for row in stream.itertuples(index=False):
        u = int(row.u)
        buf = user_buffers.setdefault(u, [])
        buf.append((int(row.i), float(row.watch_ratio)))
        if len(buf) == cand_size:
            cands = np.array([x[0] for x in buf], dtype=int)
            wrs = np.array([x[1] for x in buf], dtype=np.float64)
            perm = rng.permutation(cand_size)
            cands, wrs = cands[perm], wrs[perm]
            clicks = (wrs >= 0.35).astype(np.float64)
            watch_sat = (wrs >= 1.05).astype(np.float64)
            props = np.clip(item_click_rate[cands] / max(1e-6, np.mean(item_click_rate)), 0.03, 1.0)
            steps.append(
                ImpressionStep(
                    user_id=u,
                    user_group=int(user_group_map.get(u, u % 8)),
                    cands=cands,
                    propensities=props,
                    clicks=clicks,
                    watch_sat=watch_sat,
                )
            )
            user_buffers[u] = []
            if len(steps) >= max_steps:
                break
    return steps, n_u, n_i, warm


# ============================================================================
# 2. Recommender Backbones (Pure NumPy: Online-MF & Sequential Self-Attention)
# ============================================================================

class OnlineMFBackbone:
    def __init__(self, n_users: int, n_items: int, dim: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.U = rng.normal(0.0, 0.15, size=(n_users, dim))
        self.V = rng.normal(0.0, 0.15, size=(n_items, dim))
        self.b_i = np.zeros(n_items, dtype=np.float64)

    def logits(self, u: int, items: np.ndarray) -> np.ndarray:
        return np.clip(self.V[items] @ self.U[u] + self.b_i[items], -12.0, 12.0)

    def score(self, u: int, items: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(u, items)))

    def update(
        self,
        u: int,
        items: np.ndarray,
        labels: np.ndarray,
        weights: Optional[np.ndarray] = None,
        lr: float = 0.08,
        reg: float = 0.004,
    ) -> None:
        if len(items) == 0:
            return
        preds = self.score(u, items)
        w = np.ones_like(labels) if weights is None else weights
        err = w * (labels - preds)
        u_old = self.U[u].copy()
        self.U[u] += lr * (err @ self.V[items] - reg * u_old)
        self.V[items] += lr * (err[:, None] * u_old[None, :] - reg * self.V[items])
        self.b_i[items] += lr * (err - reg * self.b_i[items])


class SequentialAttentionBackbone:
    def __init__(self, n_users: int, n_items: int, dim: int = 8, max_len: int = 12, seed: int = 0):
        rng = np.random.default_rng(seed + 17)
        self.dim = dim
        self.max_len = max_len
        self.E = rng.normal(0.0, 0.18, size=(n_items, dim))
        self.W_q = np.eye(dim) + rng.normal(0.0, 0.05, size=(dim, dim))
        self.W_k = np.eye(dim) + rng.normal(0.0, 0.05, size=(dim, dim))
        self.U_res = rng.normal(0.0, 0.10, size=(n_users, dim))
        self.b_i = np.zeros(n_items, dtype=np.float64)
        self.histories: List[List[int]] = [[] for _ in range(n_users)]
        self.pos_decay = np.exp(-0.18 * np.arange(max_len)[::-1])

    def _context_vec(self, u: int) -> np.ndarray:
        hist = self.histories[u]
        if not hist:
            return self.U_res[u]
        seq = np.array(hist[-self.max_len :], dtype=int)
        H = self.E[seq]
        q = H[-1] @ self.W_q
        K = H @ self.W_k
        att_logits = (K @ q) / np.sqrt(self.dim) + np.log(self.pos_decay[-len(seq) :])
        att = np.exp(att_logits - np.max(att_logits))
        att /= np.sum(att)
        return 0.70 * (att @ H) + 0.30 * self.U_res[u]

    def logits(self, u: int, items: np.ndarray) -> np.ndarray:
        ctx = self._context_vec(u)
        return np.clip(self.E[items] @ ctx + self.b_i[items], -12.0, 12.0)

    def score(self, u: int, items: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(u, items)))

    def update(
        self,
        u: int,
        items: np.ndarray,
        labels: np.ndarray,
        weights: Optional[np.ndarray] = None,
        lr: float = 0.08,
        reg: float = 0.004,
    ) -> None:
        if len(items) == 0:
            return
        ctx = self._context_vec(u)
        preds = 1.0 / (1.0 + np.exp(-np.clip(self.E[items] @ ctx + self.b_i[items], -12.0, 12.0)))
        w = np.ones_like(labels) if weights is None else weights
        err = w * (labels - preds)
        self.U_res[u] += lr * (err @ self.E[items] - reg * self.U_res[u])
        self.E[items] += lr * (err[:, None] * ctx[None, :] - reg * self.E[items])
        self.b_i[items] += lr * (err - reg * self.b_i[items])
        for it, lbl in zip(items, labels):
            if lbl > 0.5:
                self.histories[u].append(int(it))
                if len(self.histories[u]) > self.max_len * 2:
                    self.histories[u] = self.histories[u][-self.max_len :]


class LightGCNBackbone:
    """
    2-Layer LightGCN (He et al., SIGIR 2020) over normalized bipartite user-item graph
    A_tilde = D_U^{-1/2} R D_I^{-1/2}, with periodic sparse propagation + online ego updates.
    """
    def __init__(
        self,
        n_users: int,
        n_items: int,
        dim: int = 8,
        seed: int = 0,
        A_norm: Optional[csr_matrix] = None,
    ):
        rng = np.random.default_rng(seed + 41)
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim
        self.E_u0 = rng.normal(0.0, 0.15, size=(n_users, dim))
        self.E_i0 = rng.normal(0.0, 0.15, size=(n_items, dim))
        self.b_i = np.zeros(n_items, dtype=np.float64)
        self.A_norm = A_norm
        self.online_u: List[int] = []
        self.online_i: List[int] = []
        self.step_counter = 0
        self.U_gcn = self.E_u0.copy()
        self.V_gcn = self.E_i0.copy()
        if self.A_norm is not None:
            self.propagate()

    def propagate(self) -> None:
        if self.A_norm is None:
            if not self.online_u:
                self.U_gcn = self.E_u0.copy()
                self.V_gcn = self.E_i0.copy()
                return
            rows = np.asarray(self.online_u, dtype=int)
            cols = np.asarray(self.online_i, dtype=int)
            mat = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.n_users, self.n_items))
            mat.data[:] = 1.0
            u_deg = np.asarray(mat.sum(axis=1)).ravel()
            i_deg = np.asarray(mat.sum(axis=0)).ravel()
            du = np.where(u_deg > 0, np.power(np.maximum(1.0, u_deg), -0.5), 0.0)
            di = np.where(i_deg > 0, np.power(np.maximum(1.0, i_deg), -0.5), 0.0)
            A = mat.multiply(du[:, None]).multiply(di[None, :]).tocsr()
        else:
            A = self.A_norm

        u1 = A @ self.E_i0
        i1 = A.T @ self.E_u0
        u2 = A @ i1
        i2 = A.T @ u1
        self.U_gcn = (self.E_u0 + u1 + u2) / 3.0
        self.V_gcn = (self.E_i0 + i1 + i2) / 3.0

    def logits(self, u: int, items: np.ndarray) -> np.ndarray:
        return np.clip(self.V_gcn[items] @ self.U_gcn[u] + self.b_i[items], -12.0, 12.0)

    def score(self, u: int, items: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(u, items)))

    def update(
        self,
        u: int,
        items: np.ndarray,
        labels: np.ndarray,
        weights: Optional[np.ndarray] = None,
        lr: float = 0.08,
        reg: float = 0.004,
    ) -> None:
        if len(items) == 0:
            return
        preds = self.score(u, items)
        w = np.ones_like(labels) if weights is None else weights
        err = w * (labels - preds)
        u_vec = self.U_gcn[u].copy()
        grad_u = err @ self.V_gcn[items] - reg * self.E_u0[u]
        grad_i = err[:, None] * u_vec[None, :] - reg * self.E_i0[items]
        self.E_u0[u] += lr * grad_u
        self.E_i0[items] += lr * grad_i
        self.U_gcn[u] += 0.65 * lr * grad_u
        self.V_gcn[items] += 0.65 * lr * grad_i
        self.b_i[items] += lr * (err - reg * self.b_i[items])

        pos_items = items[labels > 0.5]
        if self.A_norm is None and len(pos_items) > 0:
            for it in pos_items:
                self.online_u.append(int(u))
                self.online_i.append(int(it))
        self.step_counter += 1
        if self.step_counter % 1500 == 0:
            self.propagate()


def make_backbone(name: str, n_users: int, n_items: int, seed: int, warm: WarmStartType = None):
    if name == "mf":
        bb = OnlineMFBackbone(n_users, n_items, dim=8, seed=seed)
        if warm is not None:
            U0, V0, b0, seen_mask, _ = warm
            bb.U = U0.copy()
            bb.V[seen_mask] = V0[seen_mask]
            bb.b_i = b0.copy()
        return bb
    if name == "seq_attn":
        bb = SequentialAttentionBackbone(n_users, n_items, dim=8, seed=seed)
        if warm is not None:
            U0, V0, b0, seen_mask, _ = warm
            bb.U_res = U0.copy()
            bb.E[seen_mask] = V0[seen_mask]
            bb.b_i = b0.copy()
        return bb
    if name == "lightgcn":
        A_norm = warm[4] if warm is not None else None
        bb = LightGCNBackbone(n_users, n_items, dim=8, seed=seed, A_norm=A_norm)
        if warm is not None:
            U0, V0, b0, seen_mask, _ = warm
            bb.E_u0 = U0.copy()
            bb.E_i0[seen_mask] = V0[seen_mask]
            bb.b_i = b0.copy()
            bb.propagate()
        return bb
    raise ValueError(f"Unknown backbone: {name}")


# ============================================================================
# 3. Evaluation Core (Unbounded Logit-Space Telescoping Martingale Protocol)
# ============================================================================

def compute_ndcg(outcomes: np.ndarray, slate_idx: np.ndarray) -> float:
    k = len(slate_idx)
    gains = outcomes[slate_idx] / np.log2(np.arange(2, k + 2))
    ideal_top = np.sort(outcomes)[::-1][:k]
    ideal = ideal_top / np.log2(np.arange(2, k + 2))
    denom = float(np.sum(ideal))
    return float(np.sum(gains) / denom) if denom > 0 else 0.0


def run_single_method(
    method: str,
    steps: List[ImpressionStep],
    n_users: int,
    n_items: int,
    backbone_name: str,
    seed: int,
    warm: WarmStartType = None,
    target_alpha: float = 0.10,
    use_declickbait: bool = True,
    use_ipw: bool = True,
    use_group_tau: bool = True,
    lambda_cb: float = 2.1,
    n_groups: int = 8,
    eta_base: float = 0.22,
) -> Tuple[Dict[str, float], np.ndarray]:
    t0 = time.perf_counter()
    warmup = int(0.20 * len(steps))
    train_cut = int(0.12 * len(steps))
    backbone = make_backbone(backbone_name, n_users, n_items, seed=seed, warm=warm)
    rng = np.random.default_rng(seed + 999)

    alpha_ts = np.ones(n_items, dtype=np.float64)
    beta_ts = np.ones(n_items, dtype=np.float64)
    cal_buffer: List[float] = []

    q_split = 1.20
    tau_global = 1.50
    group_tau = np.full(n_groups, 1.50, dtype=np.float64)
    group_freq_ema = np.full(n_groups, 1.0 / max(1, n_groups), dtype=np.float64)

    cb_dis_sum = np.zeros(n_items, dtype=np.float64)
    cb_clk_sum = np.zeros(n_items, dtype=np.float64)
    global_dis_sum = 2.0
    global_clk_sum = 5.0
    m0_shrink = 3.5
    running_ipw_mean = 1.0

    hits_eval: List[float] = []
    sizes_eval: List[float] = []
    ndcg_eval: List[float] = []
    group_hits: Dict[int, List[float]] = {g: [] for g in range(8)}
    full_step_hits = np.full(len(steps), np.nan, dtype=np.float64)

    for idx, ev in enumerate(steps):
        raw_logits = backbone.logits(ev.user_id, ev.cands)
        raw_scores = 1.0 / (1.0 + np.exp(-raw_logits))

        if n_groups <= 8:
            alg_g = (ev.user_group * n_groups) // 8
        else:
            alg_g = ((ev.user_group * 2 + (ev.user_id % 2)) * n_groups) // 16
        alg_g = int(np.clip(alg_g, 0, n_groups - 1))
        g_onehot = np.zeros(n_groups, dtype=np.float64)
        g_onehot[alg_g] = 1.0
        group_freq_ema = 0.995 * group_freq_ema + 0.005 * g_onehot

        if method == "Top-5":
            slate_idx = np.argsort(-raw_logits)[:5]

        elif method == "Thompson-Top-5":
            ts_draw = rng.beta(alpha_ts[ev.cands], beta_ts[ev.cands])
            comb = 0.65 * raw_scores + 0.35 * ts_draw
            slate_idx = np.argsort(-comb)[:5]

        elif method in ("Click-Split-CP", "Watch-Split-CP"):
            if idx < warmup:
                slate_idx = np.argsort(-raw_logits)[:6]
            else:
                nonconf = -raw_logits
                slate_idx = np.where(nonconf <= q_split)[0]
                if len(slate_idx) == 0:
                    slate_idx = np.array([int(np.argmax(raw_logits))])
                slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]

        elif method in ("Click-ACI", "Watch-ACI", "Direct-Watch-ACI"):
            nonconf = -raw_logits
            slate_idx = np.where(nonconf <= tau_global)[0]
            if len(slate_idx) == 0:
                slate_idx = np.array([int(np.argmax(raw_logits))])
            slate_idx = slate_idx[np.argsort(-raw_logits[slate_idx])]

        elif method == "HonestSlate":
            if use_declickbait:
                bar_delta = global_dis_sum / global_clk_sum
                centered_delta = (
                    cb_dis_sum[ev.cands] - cb_clk_sum[ev.cands] * bar_delta
                ) / (cb_clk_sum[ev.cands] + m0_shrink)
                eff_logits = raw_logits - lambda_cb * centered_delta
            else:
                eff_logits = raw_logits
            nonconf = -eff_logits
            thr = group_tau[alg_g] if (use_group_tau and n_groups > 1) else tau_global
            slate_idx = np.where(nonconf <= thr)[0]
            if len(slate_idx) == 0:
                slate_idx = np.array([int(np.argmax(eff_logits))])
            slate_idx = slate_idx[np.argsort(-eff_logits[slate_idx])]

        else:
            raise ValueError(f"Unknown method: {method}")

        actionable = np.sum(ev.watch_sat) > 0.5
        if actionable:
            hit = float(np.max(ev.watch_sat[slate_idx]) > 0.5)
            full_step_hits[idx] = hit
            if idx >= warmup:
                hits_eval.append(hit)
                sizes_eval.append(float(len(slate_idx)))
                ndcg_eval.append(compute_ndcg(ev.watch_sat, slate_idx))
                group_hits[ev.user_group].append(hit)

        obs_items = ev.cands[slate_idx]
        obs_clicks = ev.clicks[slate_idx]
        obs_watch = obs_clicks * ev.watch_sat[slate_idx]
        obs_props = ev.propensities[slate_idx]

        if method == "Top-5":
            backbone.update(ev.user_id, obs_items, obs_clicks)

        elif method == "Thompson-Top-5":
            alpha_ts[obs_items] += obs_clicks
            beta_ts[obs_items] += 1.0 - obs_clicks
            backbone.update(ev.user_id, obs_items, obs_clicks)

        elif method == "Click-Split-CP":
            if idx < train_cut:
                backbone.update(ev.user_id, obs_items, obs_clicks)
            elif idx < warmup:
                pos = np.where(obs_clicks > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[slate_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(
                        np.quantile(
                            cal_buffer,
                            min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer))),
                        )
                    )
            else:
                backbone.update(ev.user_id, obs_items[:5], obs_clicks[:5])

        elif method == "Watch-Split-CP":
            if idx < train_cut:
                backbone.update(ev.user_id, obs_items, obs_watch)
            elif idx < warmup:
                exp_idx = np.argsort(-raw_logits)[:10]
                exp_watch = ev.clicks[exp_idx] * ev.watch_sat[exp_idx]
                pos = np.where(exp_watch > 0.5)[0]
                if len(pos) > 0:
                    cal_buffer.append(float(-np.max(raw_logits[exp_idx[pos]])))
                if idx == warmup - 1 and len(cal_buffer) > 10:
                    q_split = float(
                        np.quantile(
                            cal_buffer,
                            min(0.99, (1.0 - target_alpha) * (1.0 + 1.0 / len(cal_buffer))),
                        )
                    )
            else:
                backbone.update(ev.user_id, obs_items[:5], obs_watch[:5])

        elif method == "Click-ACI":
            obs_miss = 1.0 if np.max(obs_clicks) < 0.5 else 0.0
            tau_global = float(np.clip(tau_global + 0.12 * (obs_miss - target_alpha), -15.0, 15.0))
            backbone.update(ev.user_id, obs_items[:5], obs_clicks[:5])

        elif method == "Watch-ACI":
            if actionable:
                obs_watch_miss = 1.0 if np.max(obs_watch) < 0.5 else 0.0
                tau_global = float(np.clip(tau_global + 0.12 * (obs_watch_miss - target_alpha), -15.0, 15.0))
            backbone.update(ev.user_id, obs_items[:5], obs_clicks[:5])

        elif method == "Direct-Watch-ACI":
            if actionable:
                obs_watch_miss = 1.0 if np.max(obs_watch) < 0.5 else 0.0
                tau_global = float(np.clip(tau_global + 0.12 * (obs_watch_miss - target_alpha), -15.0, 15.0))
            backbone.update(ev.user_id, obs_items, obs_watch, lr=0.065)

        elif method == "HonestSlate":
            if actionable:
                obs_watch_miss = 1.0 if np.max(obs_watch) < 0.5 else 0.0
                if use_group_tau and n_groups > 1:
                    g = alg_g
                    freq_scale = min(3.0, (1.0 / n_groups) / max(0.015, float(group_freq_ema[g])))
                    eta_g = eta_base * freq_scale
                    group_tau[g] = float(
                        np.clip(group_tau[g] + eta_g * (obs_watch_miss - target_alpha), -15.0, 15.0)
                    )
                else:
                    tau_global = float(
                        np.clip(tau_global + 0.12 * (obs_watch_miss - target_alpha), -15.0, 15.0)
                    )

            if use_ipw:
                raw_ipw = np.minimum(4.0, 1.0 / np.sqrt(np.maximum(0.04, obs_props)))
                running_ipw_mean = 0.98 * running_ipw_mean + 0.02 * float(np.mean(raw_ipw))
                sample_weights = raw_ipw / max(1e-6, running_ipw_mean)
            else:
                sample_weights = np.ones_like(obs_clicks)

            clicked_mask = obs_clicks > 0.5
            if np.any(clicked_mask):
                ci = obs_items[clicked_mask]
                dis = 1.0 - obs_watch[clicked_mask]
                w_c = sample_weights[clicked_mask]
                cb_dis_sum[ci] = 0.992 * cb_dis_sum[ci] + w_c * dis
                cb_clk_sum[ci] = 0.992 * cb_clk_sum[ci] + w_c
                global_dis_sum = 0.998 * global_dis_sum + float(np.sum(w_c * dis))
                global_clk_sum = 0.998 * global_clk_sum + float(np.sum(w_c))

            backbone.update(ev.user_id, obs_items, obs_clicks, weights=sample_weights, lr=0.065)

    elapsed_us = (time.perf_counter() - t0) * 1e6 / max(1, len(steps))
    cov_pct = 100.0 * float(np.mean(hits_eval))
    target_pct = 100.0 * (1.0 - target_alpha)
    valid_group_covs = [100.0 * float(np.mean(v)) for v in group_hits.values() if len(v) >= 20]
    worst_group_pct = float(min(valid_group_covs)) if valid_group_covs else cov_pct

    metrics = {
        "coverage_pct": cov_pct,
        "cal_err_pct": abs(cov_pct - target_pct),
        "worst_group_pct": worst_group_pct,
        "slate_size": float(np.mean(sizes_eval)),
        "ndcg": float(np.mean(ndcg_eval)),
        "latency_us": elapsed_us,
    }
    return metrics, full_step_hits


# ============================================================================
# 4. Full Q1 Suite Orchestrator (Experiments 1-4 + Figures + LaTeX Export)
# ============================================================================

def aggregate_seeds(seed_dicts: List[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in seed_dicts[0].keys():
        arr = np.array([d[k] for d in seed_dicts], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(arr))
        out[f"{k}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return out


def load_dataset_by_name(
    dataset: str, data_dir: Path, seed: int
) -> Tuple[List[ImpressionStep], int, int, WarmStartType]:
    ckey = (dataset, str(data_dir.resolve()), seed)
    if ckey in _STREAM_CACHE:
        return _STREAM_CACHE[ckey]
    if dataset == "synthetic":
        res = build_synthetic_q1_stream(seed=seed)
    elif dataset == "ml-1m":
        res = load_movielens_1m_stream(data_dir / "ml-1m" / "ratings.dat", seed=seed)
    elif dataset == "mind":
        res = load_mind_small_stream(
            data_dir / "MINDsmall_train" / "behaviors.tsv",
            data_dir / "MINDsmall_train" / "news.tsv",
            seed=seed,
        )
    elif dataset == "jester":
        p1 = data_dir / "jester" / "jester-data-1.xls"
        p2 = data_dir / "jester-data-1.xls"
        res = load_jester_dense_stream(p1 if p1.exists() else p2, seed=seed)
    elif dataset == "lastfm":
        p1 = data_dir / "lastfm"
        res = load_lastfm_stream(p1 if (p1 / "user_artists.dat").exists() else data_dir, seed=seed)
    elif dataset == "amazon-games":
        p1 = data_dir / "amazon" / "Video_Games.csv.gz"
        p2 = data_dir / "Video_Games.csv.gz"
        res = load_amazon_stream(p1 if p1.exists() else p2, seed=seed)
    elif dataset == "amazon-music":
        p1 = data_dir / "amazon" / "Musical_Instruments.csv.gz"
        p2 = data_dir / "Musical_Instruments.csv.gz"
        res = load_amazon_stream(p1 if p1.exists() else p2, seed=seed)
    elif dataset == "kuairec":
        p1 = data_dir / "KuaiRec 2.0" / "data" / "small_matrix.csv"
        p2 = data_dir / "small_matrix.csv"
        res = load_kuairec_stream(p1 if p1.exists() else p2, seed=seed)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    _STREAM_CACHE[ckey] = res
    return res


def run_full_q1_suite(dataset: str, data_dir: Path, out_dir: Path, seeds: List[int]) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [
        "Top-5",
        "Thompson-Top-5",
        "Click-Split-CP",
        "Click-ACI",
        "Watch-Split-CP",
        "Watch-ACI",
        "Direct-Watch-ACI",
        "HonestSlate",
    ]

    exp1_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    exp1_raw: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    drift_curves: Dict[str, List[np.ndarray]] = {
        m: [] for m in ["Click-ACI", "Watch-Split-CP", "Watch-ACI", "HonestSlate"]
    }

    for backbone in ["mf", "seq_attn", "lightgcn"]:
        exp1_raw[backbone] = {m: [] for m in methods}
        for s in seeds:
            steps, n_u, n_i, warm = load_dataset_by_name(dataset, data_dir, seed=s)
            for m in methods:
                met, step_hits = run_single_method(
                    m, steps, n_u, n_i, backbone_name=backbone, seed=s, warm=warm, target_alpha=0.10
                )
                exp1_raw[backbone][m].append(met)
                if backbone == "mf" and m in drift_curves:
                    drift_curves[m].append(step_hits)

        exp1_summary[backbone] = {m: aggregate_seeds(exp1_raw[backbone][m]) for m in methods}

        hs_slate = [d["slate_size"] for d in exp1_raw[backbone]["HonestSlate"]]
        wa_slate = [d["slate_size"] for d in exp1_raw[backbone]["Watch-ACI"]]
        dw_slate = [d["slate_size"] for d in exp1_raw[backbone]["Direct-Watch-ACI"]]
        hs_wg = [d["worst_group_pct"] for d in exp1_raw[backbone]["HonestSlate"]]
        wa_wg = [d["worst_group_pct"] for d in exp1_raw[backbone]["Watch-ACI"]]
        dw_wg = [d["worst_group_pct"] for d in exp1_raw[backbone]["Direct-Watch-ACI"]]
        hs_ndcg = [d["ndcg"] for d in exp1_raw[backbone]["HonestSlate"]]
        wa_ndcg = [d["ndcg"] for d in exp1_raw[backbone]["Watch-ACI"]]

        exp1_summary[backbone]["HonestSlate"]["pval_slate_vs_watch_aci"] = float(
            stats.ttest_rel(hs_slate, wa_slate).pvalue
        )
        exp1_summary[backbone]["HonestSlate"]["pval_worst_group_vs_watch_aci"] = float(
            stats.ttest_rel(hs_wg, wa_wg).pvalue
        )
        exp1_summary[backbone]["HonestSlate"]["pval_ndcg_vs_watch_aci"] = float(
            stats.ttest_rel(hs_ndcg, wa_ndcg).pvalue
        )
        exp1_summary[backbone]["HonestSlate"]["pval_slate_vs_direct_watch_aci"] = float(
            stats.ttest_rel(hs_slate, dw_slate).pvalue
        )
        exp1_summary[backbone]["HonestSlate"]["pval_worst_group_vs_direct_watch_aci"] = float(
            stats.ttest_rel(hs_wg, dw_wg).pvalue
        )

    ablation_configs = {
        "Full HonestSlate": (True, True, True),
        "w/o De-Clickbait Residual": (False, True, True),
        "w/o Self-Normalized IPW": (True, False, True),
        "w/o Group Localization": (True, True, False),
    }
    exp2_raw: Dict[str, List[Dict[str, float]]] = {k: [] for k in ablation_configs}
    for s in seeds:
        steps, n_u, n_i, warm = load_dataset_by_name(dataset, data_dir, seed=s)
        for name, (u_cb, u_ipw, u_grp) in ablation_configs.items():
            met, _ = run_single_method(
                "HonestSlate",
                steps,
                n_u,
                n_i,
                backbone_name="mf",
                seed=s,
                warm=warm,
                target_alpha=0.10,
                use_declickbait=u_cb,
                use_ipw=u_ipw,
                use_group_tau=u_grp,
            )
            exp2_raw[name].append(met)
    exp2_summary = {k: aggregate_seeds(v) for k, v in exp2_raw.items()}

    targets = [0.20, 0.15, 0.10, 0.05]
    exp3_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for alpha in targets:
        lbl = f"{int(round((1.0 - alpha) * 100))}%"
        exp3_summary[lbl] = {}
        for m in ["Watch-Split-CP", "Watch-ACI", "HonestSlate"]:
            runs_alpha = []
            for s in seeds:
                steps, n_u, n_i, warm = load_dataset_by_name(dataset, data_dir, seed=s)
                met, _ = run_single_method(
                    m, steps, n_u, n_i, backbone_name="mf", seed=s, warm=warm, target_alpha=alpha
                )
                runs_alpha.append(met)
            exp3_summary[lbl][m] = aggregate_seeds(runs_alpha)

    _plot_q1_figures(dataset, out_dir, drift_curves, exp2_summary, exp3_summary)
    _write_latex_tables(dataset, out_dir, exp1_summary, exp2_summary, exp3_summary)

    payload = {
        "dataset": dataset,
        "seeds": seeds,
        "exp1_main_benchmark": exp1_summary,
        "exp2_ablation": exp2_summary,
        "exp3_target_sweep": exp3_summary,
    }
    with open(out_dir / f"q1_results_{dataset}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def _rolling_valid_mean(arr_2d: np.ndarray, window: int = 350) -> Tuple[np.ndarray, np.ndarray]:
    seed_means = pd.DataFrame(arr_2d).mean(axis=0).values * 100.0
    s = pd.Series(seed_means).ffill().bfill()
    smooth = s.rolling(window=window, min_periods=50).mean().values
    return np.arange(len(smooth)), smooth


def _plot_q1_figures(
    dataset: str,
    out_dir: Path,
    drift_curves: Dict[str, List[np.ndarray]],
    exp2_summary: Dict[str, Dict[str, float]],
    exp3_summary: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    palette = {
        "HonestSlate": ("#0f766e", "-", 2.2),
        "Watch-ACI": ("#2563eb", "--", 1.7),
        "Watch-Split-CP": ("#d97706", "-.", 1.7),
        "Click-ACI": ("#dc2626", ":", 1.6),
    }
    for m, curves in drift_curves.items():
        if not curves:
            continue
        min_len = min(len(c) for c in curves)
        mat = np.vstack([c[:min_len] for c in curves])
        xs, ys = _rolling_valid_mean(mat, window=min(400, max(100, min_len // 20)))
        col, ls, lw = palette[m]
        warmup_cut = int(0.20 * min_len)
        ax.plot(xs[warmup_cut:], ys[warmup_cut:], label=m, color=col, linestyle=ls, linewidth=lw)

    ax.axhline(90.0, color="#111827", linestyle="--", linewidth=1.1, label="90% Target")
    if dataset == "synthetic":
        ax.axvline(6000, color="#6b7280", linestyle=":", linewidth=1.2, label="Preference Drift Shock")
    ax.set_xlabel("Sequential Recommendation Step")
    ax.set_ylabel("Rolling Watch-Satisfaction Coverage (%)")
    ax.set_title(f"Online Coverage Trajectory ({dataset.upper()}, 5-Seed Mean)")
    ax.set_ylim(15, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig1_drift_trajectory_{dataset}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"fig1_drift_trajectory_{dataset}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1))
    nom = [80, 85, 90, 95]
    ax1.plot(nom, nom, color="#111827", linestyle="--", linewidth=1.2, label="Ideal Diagonal")
    for m, col, mk in [
        ("HonestSlate", "#0f766e", "o"),
        ("Watch-ACI", "#2563eb", "s"),
        ("Watch-Split-CP", "#d97706", "^"),
    ]:
        emp = [exp3_summary[f"{k}%"][m]["coverage_pct_mean"] for k in nom]
        err = [exp3_summary[f"{k}%"][m]["coverage_pct_std"] for k in nom]
        ax1.errorbar(nom, emp, yerr=err, label=m, color=col, marker=mk, linewidth=1.8, capsize=3)

        sl_mean = [exp3_summary[f"{k}%"][m]["slate_size_mean"] for k in nom]
        sl_std = [exp3_summary[f"{k}%"][m]["slate_size_std"] for k in nom]
        ax2.errorbar(nom, sl_mean, yerr=sl_std, label=m, color=col, marker=mk, linewidth=1.8, capsize=3)

    ax1.set_xlabel("Target Confidence Level 1 - alpha (%)")
    ax1.set_ylabel("Empirical Watch Coverage (%)")
    ax1.set_title(f"(a) Calibration Validity ({dataset.upper()})")

    ax2.set_xlabel("Target Confidence Level 1 - alpha (%)")
    ax2.set_ylabel("Mean Slate Size (Lower is Sharper)")
    ax2.set_title(f"(b) Slate Efficiency ({dataset.upper()})")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=True, fontsize=9.0)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(out_dir / f"fig2_target_sweep_{dataset}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"fig2_target_sweep_{dataset}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_latex_tables(
    dataset: str,
    out_dir: Path,
    exp1: Dict[str, Dict[str, Dict[str, float]]],
    exp2: Dict[str, Dict[str, float]],
    exp3: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    lines = [
        f"% Auto-generated Q1 booktabs tables for dataset: {dataset}",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Main 5-Seed Benchmark on {dataset.upper()} (Target Watch Coverage = 90.0\\%).}}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Backbone & Method & Watch Cov (\\%) & Worst-Group (\\%) & $|\\text{Cov}-90|$ & Slate Size $\\downarrow$ & Watch NDCG $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for bb_label, bb_key in [("Online-MF", "mf"), ("Seq-Attn", "seq_attn"), ("LightGCN", "lightgcn")]:
        if bb_key not in exp1:
            continue
        for m, st in exp1[bb_key].items():
            bold = "\\textbf{" if m == "HonestSlate" else ""
            endb = "}" if m == "HonestSlate" else ""
            lines.append(
                f"{bb_label} & {bold}{m}{endb} & "
                f"{st['coverage_pct_mean']:.2f} $\\pm$ {st['coverage_pct_std']:.2f} & "
                f"{st['worst_group_pct_mean']:.2f} $\\pm$ {st['worst_group_pct_std']:.2f} & "
                f"{st['cal_err_pct_mean']:.2f} & "
                f"{st['slate_size_mean']:.2f} $\\pm$ {st['slate_size_std']:.2f} & "
                f"{st['ndcg_mean']:.3f} $\\pm$ {st['ndcg_std']:.3f} \\\\"
            )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.extend(["\\end{tabular}", "\\end{table}", ""])

    lines.extend(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Component Ablation Study on {dataset.upper()} (Online-MF Backbone, 5 Seeds).}}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Variant & Watch Cov (\\%) & Worst-Group (\\%) & Slate Size $\\downarrow$ & Watch NDCG $\\uparrow$ \\\\",
            "\\midrule",
        ]
    )
    for vname, st in exp2.items():
        lines.append(
            f"{vname} & {st['coverage_pct_mean']:.2f} $\\pm$ {st['coverage_pct_std']:.2f} & "
            f"{st['worst_group_pct_mean']:.2f} $\\pm$ {st['worst_group_pct_std']:.2f} & "
            f"{st['slate_size_mean']:.2f} $\\pm$ {st['slate_size_std']:.2f} & "
            f"{st['ndcg_mean']:.3f} $\\pm$ {st['ndcg_std']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    with open(out_dir / f"tables_q1_{dataset}.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_console_report(payload: Dict) -> None:
    ds = payload["dataset"].upper()
    print(f"\n==================== Q1 EXPERIMENT 1: MAIN BENCHMARK ({ds}) ====================")
    for bb in [k for k in ["mf", "seq_attn", "lightgcn"] if k in payload["exp1_main_benchmark"]]:
        print(f"\n--- Backbone: {bb.upper()} (5 seeds, Censored Post-Click Watch Feedback, Target = 90.0%) ---")
        hdr = f"{'Method':<18} | {'Watch Cov (%)':<15} | {'Worst-Grp (%)':<15} | {'Cal Err':<9} | {'Slate Size':<13} | {'Watch NDCG':<13}"
        print(hdr)
        print("-" * len(hdr))
        for m, st in payload["exp1_main_benchmark"][bb].items():
            print(
                f"{m:<18} | "
                f"{st['coverage_pct_mean']:6.2f} ± {st['coverage_pct_std']:4.2f}  | "
                f"{st['worst_group_pct_mean']:6.2f} ± {st['worst_group_pct_std']:4.2f}  | "
                f"{st['cal_err_pct_mean']:5.2f}%   | "
                f"{st['slate_size_mean']:5.2f} ± {st['slate_size_std']:4.2f} | "
                f"{st['ndcg_mean']:5.3f} ± {st['ndcg_std']:5.3f}"
            )
        hs = payload["exp1_main_benchmark"][bb]["HonestSlate"]
        print(
            f"Paired t-test vs Watch-ACI: Slate p = {hs['pval_slate_vs_watch_aci']:.2e}, "
            f"Worst-Group p = {hs['pval_worst_group_vs_watch_aci']:.2e}, "
            f"NDCG p = {hs['pval_ndcg_vs_watch_aci']:.2e} | "
            f"vs Direct-Watch-ACI: Slate p = {hs['pval_slate_vs_direct_watch_aci']:.2e}, "
            f"Worst-Group p = {hs['pval_worst_group_vs_direct_watch_aci']:.2e}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="HonestSlate Q1 Full Experimental Suite")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "ml-1m", "mind", "jester", "lastfm", "amazon-games", "amazon-music", "kuairec"],
        default="synthetic",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--out-dir", type=Path, default=Path("./results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    payload = run_full_q1_suite(args.dataset, args.data_dir, args.out_dir, args.seeds)
    print_console_report(payload)


if __name__ == "__main__":
    main()
