#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSFS + baseline feature-selection runtime benchmark with LSFS stage decomposition.

Reads every CSV recursively under ./DBS by default (last column = label),
uses stratified 5-fold CV, and times FEATURE SELECTION ONLY.

LSFS timing decomposition:
  - stage1_transform_sec          : representation / nonnegative transformation + valid-column checks
  - stage2_signature_sec          : MinHash / Weighted-MinHash signature construction
  - stage4_lsh_retrieval_sec      : LSH bucket construction, retrieval, and adaptive retries
  - stage3_sketch_score_sec       : sketch-space similarity scores on retrieved candidates
  - stage5_exact_refinement_sec   : candidate-only mutual information + hybrid ranking
  - stage6_redundancy_sec         : correlation-based redundancy elimination
  - stage6_budget_sec             : minimum-feature rescue / fixed-K budget completion,
                                    including global MI ONLY when that fallback is actually needed
  - sketch_retrieval_total_sec    : stage1 + stage2 + stage4
  - post_retrieval_total_sec      : stage3 + stage5 + stage6_redundancy + stage6_budget
  - total_selection_sec           : complete LSFS feature-selection runtime

For baselines, total_selection_sec is the complete feature-selection call.

Outputs are protected against collisions across simultaneous machines by a unique run tag:
YYYYMMDD_HHMMSS_microseconds_HOST_pid_UUID8

Required packages:
    pip install numpy pandas scikit-learn datasketch mrmr_selection skrebate
Optional baseline:
    pip install pyHSICLasso
"""

import os
import sys
import glob
import time
import json
import uuid
import socket
import platform
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

from datasketch import MinHash, WeightedMinHashGenerator
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from mrmr import mrmr_classif
from skrebate import ReliefF

# -----------------------------------------------------------------------------
# Optional HSIC Lasso import
# -----------------------------------------------------------------------------
HSICLASSO_AVAILABLE = False
HSICLasso = None
try:
    import pyHSICLasso
    if hasattr(pyHSICLasso, "HSICLasso"):
        HSICLasso = pyHSICLasso.HSICLasso
        HSICLASSO_AVAILABLE = True
    elif hasattr(pyHSICLasso, "HSICLassoClassifier"):
        HSICLasso = pyHSICLasso.HSICLassoClassifier
        HSICLASSO_AVAILABLE = True
    elif hasattr(pyHSICLasso, "HSICLassoRegression"):
        HSICLasso = pyHSICLasso.HSICLassoRegression
        HSICLASSO_AVAILABLE = True
except Exception:
    HSICLASSO_AVAILABLE = False
    HSICLasso = None


# =============================================================================
# USER SETTINGS
# =============================================================================
DBS_FOLDER = "DBS"
OUTPUT_ROOT = "runtime_results"
N_SPLITS = 5
K_FEATURES = 50
RANDOM_STATE = 42

# Exact final LSFS configuration from lsfs_final.py
FINAL_LSFS_PARAMS = dict(
    k=200,
    b=50,
    r=4,
    seed=42,
    top_m=50,
    corr_thresh=0.90,
    min_candidates=10,
    min_features=5,
    drop_constant=True,
    eps_std=1e-12,
    ensure_k_final=True,
    k_final=50,
    adaptive_lsh=True,
    r_retry=None,
    prefer_more_candidates=True,
    use_lsh_score=True,
    alpha=0.50,
    lsh_score_mode="row",
)

METHODS = [
    "LSFS",
    "ANOVA",
    "MI",
    "ReliefF",
    "mRMR",
    "RFE",
    "RF-Imp",
    "L1-LogReg",
    "L1-LinSVC",
    "HSICLasso",
]


# =============================================================================
# Dataset loader -- preserved from the supplied benchmark code
# =============================================================================
def load_dataset_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError(f"Dataset {csv_path} has <2 columns (need features + label).")

    y_col = df.columns[-1]
    X_df = df.iloc[:, :-1].copy()
    y_raw = df[y_col].copy()

    for c in X_df.columns:
        X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
    y_raw = pd.to_numeric(y_raw, errors="coerce")

    df2 = pd.concat([X_df, y_raw.rename(y_col)], axis=1).dropna(axis=0)
    X = df2.iloc[:, :-1].to_numpy(dtype=float)
    y_vals = df2.iloc[:, -1].to_numpy()

    uniq = np.unique(y_vals)
    if len(uniq) != 2:
        med = np.median(y_vals)
        y = (y_vals > med).astype(int)
    else:
        if set(uniq.tolist()) in [{-1.0, 1.0}, {-1, 1}]:
            y = (y_vals == 1).astype(int)
        elif set(uniq.tolist()) == {0, 1}:
            y = y_vals.astype(int)
        elif set(uniq.tolist()) == {1, 2}:
            y = (y_vals == 2).astype(int)
        else:
            y = (y_vals == np.max(y_vals)).astype(int)

    feature_names = df2.columns[:-1].tolist()
    return X, y, feature_names, y_col


# =============================================================================
# LSFS utilities -- preserved from supplied implementation
# =============================================================================
def is_binary_feature_matrix(X, tol=1e-12):
    X = np.asarray(X, dtype=float)
    if X.size == 0 or not np.all(np.isfinite(X)):
        return False
    return bool(np.all((np.abs(X) <= tol) | (np.abs(X - 1.0) <= tol)))


def shift_to_nonnegative_global(X):
    X2 = np.asarray(X, dtype=float).copy()
    if X2.size == 0:
        return X2, 0.0
    m = float(np.min(X2))
    c = -m if m < 0 else 0.0
    if c > 0:
        X2 += c
    X2[X2 < 0] = 0.0
    return X2, c


def _minmax(z):
    z = np.asarray(z, dtype=float)
    if z.size == 0:
        return z
    zmin, zmax = np.nanmin(z), np.nanmax(z)
    if (not np.isfinite(zmin)) or (not np.isfinite(zmax)) or (zmax - zmin) < 1e-15:
        return np.zeros_like(z)
    return (z - zmin) / (zmax - zmin)


def _valid_retry_rows(k, current_r, requested=None):
    if requested is None:
        vals = [d for d in range(int(current_r) - 1, 0, -1) if k % d == 0]
    else:
        vals = []
        for d in requested:
            d = int(d)
            if 0 < d < current_r and k % d == 0 and d not in vals:
                vals.append(d)
    return vals


def _band_key(hv, start, end):
    return tuple(np.asarray(hv[start:end]).reshape(-1).tolist())


def _row_match_rate(hv, y_hv):
    hv = np.asarray(hv)
    y_hv = np.asarray(y_hv)
    if hv.ndim == 1:
        return float(np.mean(hv == y_hv))
    return float(np.mean(np.all(hv == y_hv, axis=1)))


# =============================================================================
# FINAL LSFS with detailed internal timing
# =============================================================================
def lsfs_select_indices_timed(
    X_train, y_train,
    k=100, b=25, r=4,
    top_m=50, corr_thresh=0.90,
    seed=42,
    min_candidates=10,
    min_features=5,
    ensure_k_final=False,
    k_final=None,
    drop_constant=True,
    eps_std=1e-12,
    adaptive_lsh=True,
    r_retry=None,
    prefer_more_candidates=True,
    use_lsh_score=True,
    alpha=0.35,
    lsh_score_mode="row",
):
    """Final LSFS logic with stage-level wall-clock timing."""

    total_t0 = time.perf_counter()
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).ravel()
    n, p = X_train.shape

    timing = {
        "stage1_transform_sec": 0.0,
        "stage2_signature_sec": 0.0,
        "stage3_sketch_score_sec": 0.0,
        "stage4_lsh_retrieval_sec": 0.0,
        "stage5_exact_refinement_sec": 0.0,
        "stage6_redundancy_sec": 0.0,
        "stage6_budget_sec": 0.0,
        "sketch_retrieval_total_sec": 0.0,
        "post_retrieval_total_sec": 0.0,
        "total_selection_sec": np.nan,
    }

    diag = {
        "data_mode": None,
        "n": int(n), "p": int(p),
        "k": int(k), "b_initial": int(b), "r_initial": int(r),
        "b_final": int(b), "r_final": int(r),
        "min_candidates": int(min_candidates),
        "alpha": float(alpha), "corr_thresh": float(corr_thresh),
        "initial_candidate_count": 0,
        "candidate_count": 0,
        "candidate_ratio": 0.0,
        "candidate_ratio_valid": 0.0,
        "valid_feature_count": 0,
        "adaptive_retries": 0,
        "global_mi_used": False,
        "global_mi_reason": "",
        "selected_before_padding": 0,
        "selected_count": 0,
        "shift_constant": 0.0,
    }

    def _finalize(selected):
        selected = [int(j) for j in selected]
        diag["selected_count"] = int(len(selected))
        timing["sketch_retrieval_total_sec"] = float(
            timing["stage1_transform_sec"]
            + timing["stage2_signature_sec"]
            + timing["stage4_lsh_retrieval_sec"]
        )
        timing["post_retrieval_total_sec"] = float(
            timing["stage3_sketch_score_sec"]
            + timing["stage5_exact_refinement_sec"]
            + timing["stage6_redundancy_sec"]
            + timing["stage6_budget_sec"]
        )
        timing["total_selection_sec"] = float(time.perf_counter() - total_t0)
        # Any small gap is validation/control-flow overhead, retained transparently.
        timing["unattributed_overhead_sec"] = max(
            0.0,
            timing["total_selection_sec"]
            - timing["sketch_retrieval_total_sec"]
            - timing["post_retrieval_total_sec"],
        )
        return selected, diag, timing

    if p == 0:
        return _finalize([])
    if k != b * r:
        raise ValueError(f"LSH requires k=b*r. Got k={k}, b={b}, r={r}")

    classes = np.unique(y_train)
    if len(classes) != 2:
        return _finalize([])
    pos = classes[-1]
    y01 = (y_train == pos).astype(float)
    if y01.sum() == 0 or y01.sum() == len(y01):
        return _finalize([])

    binary_mode = is_binary_feature_matrix(X_train)
    diag["data_mode"] = "binary_minhash" if binary_mode else "continuous_weighted_minhash"

    # -------------------------------------------------------------------------
    # Stage 1: feature representation / transformation and valid-column checks
    # -------------------------------------------------------------------------
    s1 = time.perf_counter()
    if binary_mode:
        X_repr = X_train  # set representation is generated from active indices during signature construction
        shift_c = 0.0
        valid_cols = np.arange(p, dtype=int)
        if drop_constant:
            stds = X_train.std(axis=0)
            valid_cols = valid_cols[stds >= eps_std]
    else:
        X_repr, shift_c = shift_to_nonnegative_global(X_train)
        valid_cols = np.arange(p, dtype=int)
        col_sums = X_repr.sum(axis=0)
        valid_cols = valid_cols[col_sums > 0]
        if drop_constant and len(valid_cols) > 0:
            stds = X_train[:, valid_cols].std(axis=0)
            valid_cols = valid_cols[stds >= eps_std]
    diag["shift_constant"] = float(shift_c)
    timing["stage1_transform_sec"] = float(time.perf_counter() - s1)

    if len(valid_cols) == 0:
        return _finalize([])

    # -------------------------------------------------------------------------
    # Stage 2: MinHash / Weighted-MinHash signature construction
    # -------------------------------------------------------------------------
    s2 = time.perf_counter()
    feat_hv = {}

    if binary_mode:
        y_mh = MinHash(num_perm=int(k), seed=int(seed))
        for i in np.flatnonzero(y01 > 0):
            y_mh.update(str(int(i)).encode("utf-8"))
        y_hv = np.asarray(y_mh.hashvalues)

        for j in valid_cols:
            active = np.flatnonzero(X_train[:, j] > 0.5)
            if active.size == 0:
                continue
            mh = MinHash(num_perm=int(k), seed=int(seed))
            for i in active:
                mh.update(str(int(i)).encode("utf-8"))
            feat_hv[int(j)] = np.asarray(mh.hashvalues)
    else:
        gen = WeightedMinHashGenerator(dim=n, sample_size=int(k), seed=int(seed))
        y_hv = np.asarray(gen.minhash(y01).hashvalues)
        for j in valid_cols:
            v = X_repr[:, j]
            if np.all(v == 0):
                continue
            feat_hv[int(j)] = np.asarray(gen.minhash(v).hashvalues)

    timing["stage2_signature_sec"] = float(time.perf_counter() - s2)

    valid_cols = np.asarray(sorted(feat_hv.keys()), dtype=int)
    diag["valid_feature_count"] = int(len(valid_cols))
    if len(valid_cols) == 0:
        return _finalize([])

    # -------------------------------------------------------------------------
    # Stage 4: LSH banding, candidate retrieval, adaptive retries
    # -------------------------------------------------------------------------
    s4 = time.perf_counter()

    def _lsh_candidates(b_use, r_use):
        buckets = [dict() for _ in range(int(b_use))]
        for j, hv in feat_hv.items():
            for band in range(int(b_use)):
                start, end = band * int(r_use), (band + 1) * int(r_use)
                key = _band_key(hv, start, end)
                buckets[band].setdefault(key, []).append(j)

        cands = set()
        for band in range(int(b_use)):
            start, end = band * int(r_use), (band + 1) * int(r_use)
            key = _band_key(y_hv, start, end)
            cands.update(buckets[band].get(key, []))
        return sorted(int(j) for j in cands)

    candidates = _lsh_candidates(b, r)
    diag["initial_candidate_count"] = int(len(candidates))
    best_candidates = candidates
    best_b, best_r = int(b), int(r)

    if adaptive_lsh and len(best_candidates) < int(min_candidates):
        retries = _valid_retry_rows(int(k), int(r), requested=r_retry)
        for r_try in retries:
            b_try = int(k) // int(r_try)
            cand_try = _lsh_candidates(b_try, r_try)
            diag["adaptive_retries"] += 1

            if prefer_more_candidates:
                if len(cand_try) > len(best_candidates):
                    best_candidates = cand_try
                    best_b, best_r = b_try, int(r_try)
            else:
                best_candidates = cand_try
                best_b, best_r = b_try, int(r_try)
                if len(best_candidates) >= int(min_candidates):
                    break

            if len(best_candidates) >= int(min_candidates):
                break

    candidates = sorted(best_candidates)
    timing["stage4_lsh_retrieval_sec"] = float(time.perf_counter() - s4)

    diag["b_final"] = int(best_b)
    diag["r_final"] = int(best_r)
    diag["candidate_count"] = int(len(candidates))
    diag["candidate_ratio"] = float(len(candidates) / p) if p else 0.0
    diag["candidate_ratio_valid"] = float(len(candidates) / len(valid_cols)) if len(valid_cols) else 0.0

    # Lazy global MI helper. Its timing is charged to Stage 6 budget/rescue because
    # it is only invoked for rescue/padding, not normal candidate refinement.
    ranked_valid_cache = None

    def _global_mi_ranking(reason):
        nonlocal ranked_valid_cache
        t_backup = time.perf_counter()
        if ranked_valid_cache is None:
            X_valid = X_train[:, valid_cols]
            discrete = bool(binary_mode)
            mi_valid = mutual_info_classif(
                X_valid, y_train,
                discrete_features=discrete,
                random_state=int(seed),
            )
            ranked_valid_cache = valid_cols[np.argsort(-mi_valid)]
            diag["global_mi_used"] = True
            diag["global_mi_reason"] = reason
        elif reason not in diag["global_mi_reason"]:
            diag["global_mi_reason"] = (diag["global_mi_reason"] + ";" + reason).strip(";")
        timing["stage6_budget_sec"] += float(time.perf_counter() - t_backup)
        return ranked_valid_cache

    if len(candidates) == 0:
        t_budget = time.perf_counter()
        ranked_valid = _global_mi_ranking("zero_candidate_rescue")
        K0 = min(max(int(min_features), 1), len(ranked_valid), p)
        selected0 = [int(j) for j in ranked_valid[:K0]]
        timing["stage6_budget_sec"] += float(time.perf_counter() - t_budget)
        return _finalize(selected0)

    # -------------------------------------------------------------------------
    # Stage 5a: candidate-only exact MI
    # -------------------------------------------------------------------------
    s5 = time.perf_counter()
    Xc = X_train[:, candidates]
    discrete = bool(binary_mode)
    mi_c = mutual_info_classif(
        Xc, y_train,
        discrete_features=discrete,
        random_state=int(seed),
    )
    timing["stage5_exact_refinement_sec"] = float(time.perf_counter() - s5)

    # -------------------------------------------------------------------------
    # Stage 3: sketch-space similarity on candidate set
    # (computed here in implementation, but reported as conceptual Stage 3)
    # -------------------------------------------------------------------------
    if use_lsh_score:
        s3 = time.perf_counter()
        if lsh_score_mode not in {"row", "flat"}:
            raise ValueError("lsh_score_mode must be 'row' or 'flat'")
        lsh_scores = np.zeros(len(candidates), dtype=float)
        for idx, j in enumerate(candidates):
            hv = feat_hv[int(j)]
            if lsh_score_mode == "row":
                lsh_scores[idx] = _row_match_rate(hv, y_hv)
            else:
                lsh_scores[idx] = float(
                    np.mean(np.asarray(hv).reshape(-1) == np.asarray(y_hv).reshape(-1))
                )
        timing["stage3_sketch_score_sec"] = float(time.perf_counter() - s3)

        # Normalization/hybrid score is part of refinement/ranking.
        s5b = time.perf_counter()
        mi_norm = _minmax(mi_c)
        lsh_norm = _minmax(lsh_scores)
        a = float(np.clip(alpha, 0.0, 1.0))
        final_score = a * lsh_norm + (1.0 - a) * mi_norm
        order = np.argsort(-final_score)
        timing["stage5_exact_refinement_sec"] += float(time.perf_counter() - s5b)
    else:
        s5b = time.perf_counter()
        order = np.argsort(-mi_c)
        timing["stage5_exact_refinement_sec"] += float(time.perf_counter() - s5b)

    ranked = [int(candidates[i]) for i in order[:min(int(top_m), len(order))]]

    # -------------------------------------------------------------------------
    # Stage 6a: redundancy pruning
    # -------------------------------------------------------------------------
    s6r = time.perf_counter()
    selected = []
    for j in ranked:
        xj = X_train[:, j]
        if drop_constant and np.std(xj) < eps_std:
            continue
        keep = True
        for s in selected:
            xs = X_train[:, s]
            if drop_constant and np.std(xs) < eps_std:
                continue
            corr = np.corrcoef(xj, xs)[0, 1]
            if np.isnan(corr):
                continue
            if abs(corr) >= float(corr_thresh):
                keep = False
                break
        if keep:
            selected.append(int(j))
    timing["stage6_redundancy_sec"] = float(time.perf_counter() - s6r)
    diag["selected_before_padding"] = int(len(selected))

    # -------------------------------------------------------------------------
    # Stage 6b: rescue / fixed-K budget enforcement
    # -------------------------------------------------------------------------
    s6b = time.perf_counter()

    if len(selected) < int(min_features):
        ranked_valid = _global_mi_ranking("minimum_feature_rescue")
        need = int(min_features) - len(selected)
        sel_set = set(selected)
        for j in ranked_valid:
            j = int(j)
            if j not in sel_set:
                selected.append(j)
                sel_set.add(j)
                need -= 1
                if need <= 0:
                    break

    if ensure_k_final:
        target_k = min(int(k_final if k_final is not None else top_m), p)
        if len(selected) > target_k:
            selected = selected[:target_k]
        elif len(selected) < target_k:
            ranked_valid = _global_mi_ranking("fixed_k_padding")
            need = target_k - len(selected)
            sel_set = set(selected)
            for j in ranked_valid:
                j = int(j)
                if j not in sel_set:
                    selected.append(j)
                    sel_set.add(j)
                    need -= 1
                    if need <= 0:
                        break

    timing["stage6_budget_sec"] += float(time.perf_counter() - s6b)
    return _finalize(selected)


# =============================================================================
# Baseline feature selectors -- preserved from supplied benchmark code
# =============================================================================
def anova_select(X_train, y_train, k_features=50):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    skb = SelectKBest(score_func=f_classif, k=k_features)
    skb.fit(X_train, y_train)
    return np.flatnonzero(skb.get_support()).tolist()


def mi_select(X_train, y_train, k_features=50, seed=42):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    mi = mutual_info_classif(X_train, y_train, random_state=seed)
    return np.argsort(-mi)[:k_features].tolist()


def rf_importance_select(X_train, y_train, k_features=50, seed=42):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    rf = RandomForestClassifier(n_estimators=500, random_state=seed)
    rf.fit(X_train, y_train)
    imp = rf.feature_importances_
    return np.argsort(-imp)[:k_features].tolist()


def mrmr_select(X_train, y_train, k_features=50):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    Xdf = pd.DataFrame(X_train, columns=[f"f{j}" for j in range(X_train.shape[1])])
    ysr = pd.Series(y_train)
    selected_names = mrmr_classif(X=Xdf, y=ysr, K=k_features)
    return [int(s[1:]) for s in selected_names]


def relieff_select(X_train, y_train, k_features=50):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    rel = ReliefF(n_features_to_select=k_features)
    rel.fit(X_train, y_train)
    return np.asarray(rel.top_features_, dtype=int).tolist()


def rfe_logreg_select(X_train, y_train, k_features=50, seed=42):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    base = LogisticRegression(
        penalty="l2", solver="liblinear", max_iter=5000, random_state=seed
    )
    rfe = RFE(estimator=base, n_features_to_select=k_features, step=0.1)
    Xs = StandardScaler().fit_transform(X_train)
    rfe.fit(Xs, y_train)
    return np.flatnonzero(rfe.get_support()).tolist()


def l1_logreg_select(X_train, y_train, k_features=50, seed=42):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    est = LogisticRegression(
        penalty="l1", solver="liblinear", max_iter=5000, random_state=seed
    )
    sfm = SelectFromModel(estimator=est, max_features=k_features)
    Xs = StandardScaler().fit_transform(X_train)
    sfm.fit(Xs, y_train)
    return np.flatnonzero(sfm.get_support()).tolist()


def l1_linsvc_select(X_train, y_train, k_features=50, seed=42):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    est = LinearSVC(penalty="l1", dual=False, max_iter=10000, random_state=seed)
    sfm = SelectFromModel(estimator=est, max_features=k_features)
    Xs = StandardScaler().fit_transform(X_train)
    sfm.fit(Xs, y_train)
    return np.flatnonzero(sfm.get_support()).tolist()


def hsic_lasso_select(X_train, y_train, k_features=50):
    if not HSICLASSO_AVAILABLE or HSICLasso is None:
        raise ImportError("HSICLasso not available on this system.")

    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train).ravel()
    n, p = X.shape
    if p == 0:
        return []

    std = X.std(axis=0)
    keep_mask = std >= 1e-12
    kept_cols = np.where(keep_mask)[0]
    if kept_cols.size == 0:
        return []

    Xk = X[:, kept_cols]
    Xk = StandardScaler(with_mean=True, with_std=True).fit_transform(Xk)
    k = int(min(k_features, Xk.shape[1]))
    if k <= 0:
        return []

    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("HSICLasso expects binary y.")
    pos = classes[-1]
    y_pm = np.where(y == pos, 1.0, -1.0).astype(np.float64)

    hsic = HSICLasso()
    hsic.input(Xk, y_pm)
    hsic.classification(k)

    if hasattr(hsic, "get_index"):
        sel_local = hsic.get_index()
    elif hasattr(hsic, "index"):
        sel_local = hsic.index
    else:
        raise RuntimeError("HSICLasso ran but selected indices not found.")

    sel_local = np.asarray(sel_local, dtype=int).ravel()
    sel_local = sel_local[(sel_local >= 0) & (sel_local < Xk.shape[1])]
    return kept_cols[sel_local].tolist()[:k]


# =============================================================================
# Runtime dispatcher
# =============================================================================
def run_selector_timed(method, Xtr, ytr, k_features):
    if method == "LSFS":
        params = dict(FINAL_LSFS_PARAMS)
        params["k_final"] = int(min(k_features, Xtr.shape[1]))
        params["top_m"] = max(int(params["top_m"]), int(k_features))
        selected, diag, timing = lsfs_select_indices_timed(Xtr, ytr, **params)
        selected = list(dict.fromkeys(int(i) for i in selected if 0 <= int(i) < Xtr.shape[1]))
        return selected[:k_features], diag, timing

    t0 = time.perf_counter()
    if method == "ANOVA":
        selected = anova_select(Xtr, ytr, k_features)
    elif method == "MI":
        selected = mi_select(Xtr, ytr, k_features, seed=RANDOM_STATE)
    elif method == "ReliefF":
        selected = relieff_select(Xtr, ytr, k_features)
    elif method == "mRMR":
        selected = mrmr_select(Xtr, ytr, k_features)
    elif method == "RFE":
        selected = rfe_logreg_select(Xtr, ytr, k_features, seed=RANDOM_STATE)
    elif method == "RF-Imp":
        selected = rf_importance_select(Xtr, ytr, k_features, seed=RANDOM_STATE)
    elif method == "L1-LogReg":
        selected = l1_logreg_select(Xtr, ytr, k_features, seed=RANDOM_STATE)
    elif method == "L1-LinSVC":
        selected = l1_linsvc_select(Xtr, ytr, k_features, seed=RANDOM_STATE)
    elif method == "HSICLasso":
        selected = hsic_lasso_select(Xtr, ytr, k_features)
    else:
        raise ValueError(f"Unknown method: {method}")

    total = float(time.perf_counter() - t0)
    selected = list(dict.fromkeys(int(i) for i in selected if 0 <= int(i) < Xtr.shape[1]))
    timing = {
        "stage1_transform_sec": np.nan,
        "stage2_signature_sec": np.nan,
        "stage3_sketch_score_sec": np.nan,
        "stage4_lsh_retrieval_sec": np.nan,
        "stage5_exact_refinement_sec": np.nan,
        "stage6_redundancy_sec": np.nan,
        "stage6_budget_sec": np.nan,
        "sketch_retrieval_total_sec": np.nan,
        "post_retrieval_total_sec": np.nan,
        "unattributed_overhead_sec": np.nan,
        "total_selection_sec": total,
    }
    return selected[:k_features], {}, timing


# =============================================================================
# Output helpers
# =============================================================================
def make_run_tag():
    now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    host = socket.gethostname().replace(" ", "_").replace("/", "_")
    pid = os.getpid()
    token = uuid.uuid4().hex[:8]
    return f"{now}_{host}_pid{pid}_{token}"


def generated_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def atomic_csv(df, path):
    tmp = path + f".tmp_{uuid.uuid4().hex[:8]}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_checkpoints(output_dir, run_tag, rows):
    """Checkpoint in a run-unique directory; safe to update repeatedly."""
    df = pd.DataFrame(rows)
    checkpoint_path = os.path.join(output_dir, f"{run_tag}_runtime_byfold_CHECKPOINT.csv")
    atomic_csv(df, checkpoint_path)


def save_final_outputs(output_dir, run_tag, rows):
    df = pd.DataFrame(rows)
    ts = generated_timestamp()

    byfold_path = os.path.join(output_dir, f"{run_tag}_runtime_byfold_generated_{ts}.csv")
    atomic_csv(df, byfold_path)

    ok = df[df["status"] == "ok"].copy() if len(df) else pd.DataFrame()
    if len(ok):
        numeric_cols = [
            "total_selection_sec",
            "stage1_transform_sec",
            "stage2_signature_sec",
            "stage3_sketch_score_sec",
            "stage4_lsh_retrieval_sec",
            "stage5_exact_refinement_sec",
            "stage6_redundancy_sec",
            "stage6_budget_sec",
            "sketch_retrieval_total_sec",
            "post_retrieval_total_sec",
            "unattributed_overhead_sec",
            "candidate_count",
            "candidate_ratio",
            "selected_count",
            "adaptive_retries",
        ]
        numeric_cols = [c for c in numeric_cols if c in ok.columns]

        agg_spec = {}
        for c in numeric_cols:
            agg_spec[f"{c}_mean"] = (c, "mean")
            agg_spec[f"{c}_std"] = (c, "std")
            agg_spec[f"{c}_median"] = (c, "median")

        summary = (
            ok.groupby(["dataset", "method"], as_index=False)
              .agg(**agg_spec)
              .sort_values(["dataset", "method"])
        )
        ts2 = generated_timestamp()
        summary_path = os.path.join(output_dir, f"{run_tag}_runtime_summary_generated_{ts2}.csv")
        atomic_csv(summary, summary_path)

        # Simple total-runtime pivot for manuscript comparison.
        pivot = summary.pivot(index="dataset", columns="method", values="total_selection_sec_mean").reset_index()
        ts3 = generated_timestamp()
        pivot_path = os.path.join(output_dir, f"{run_tag}_total_runtime_pivot_generated_{ts3}.csv")
        atomic_csv(pivot, pivot_path)

        # LSFS-only stage decomposition summary.
        lsfs_summary = summary[summary["method"] == "LSFS"].copy()
        ts4 = generated_timestamp()
        lsfs_path = os.path.join(output_dir, f"{run_tag}_lsfs_stage_summary_generated_{ts4}.csv")
        atomic_csv(lsfs_summary, lsfs_path)
    else:
        summary_path = pivot_path = lsfs_path = None

    return byfold_path, summary_path, pivot_path, lsfs_path


# =============================================================================
# Main benchmark
# =============================================================================
def main():
    run_tag = make_run_tag()
    output_dir = os.path.join(OUTPUT_ROOT, f"runtime_{run_tag}")
    os.makedirs(output_dir, exist_ok=False)

    # Recursive search lets DBS contain subfolders.
    csv_files = sorted(glob.glob(os.path.join(DBS_FOLDER, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found recursively under: {os.path.abspath(DBS_FOLDER)}")

    manifest = {
        "run_tag": run_tag,
        "created_at": datetime.now().isoformat(timespec="microseconds"),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "python": sys.version,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "dbs_folder": os.path.abspath(DBS_FOLDER),
        "output_dir": os.path.abspath(output_dir),
        "n_splits": N_SPLITS,
        "K": K_FEATURES,
        "methods": METHODS,
        "hsic_available": HSICLASSO_AVAILABLE,
        "lsfs_params": FINAL_LSFS_PARAMS,
        "datasets": [os.path.abspath(p) for p in csv_files],
    }
    manifest_file = os.path.join(output_dir, f"{run_tag}_manifest_generated_{generated_timestamp()}.json")
    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print("=" * 100, flush=True)
    print("FEATURE-SELECTION RUNTIME BENCHMARK WITH LSFS STAGE DECOMPOSITION", flush=True)
    print(f"Run tag        : {run_tag}", flush=True)
    print(f"Host           : {socket.gethostname()}", flush=True)
    print(f"DBS folder     : {os.path.abspath(DBS_FOLDER)}", flush=True)
    print(f"Datasets found : {len(csv_files)}", flush=True)
    print(f"Output folder  : {os.path.abspath(output_dir)}", flush=True)
    print(f"HSIC available : {HSICLASSO_AVAILABLE}", flush=True)
    print("LSFS params    : " + json.dumps(FINAL_LSFS_PARAMS, sort_keys=True), flush=True)
    print("=" * 100, flush=True)

    rows = []

    for d_idx, path in enumerate(csv_files, 1):
        dataset = os.path.splitext(os.path.basename(path))[0]
        print(f"\n[{d_idx}/{len(csv_files)}] DATASET: {dataset}", flush=True)

        try:
            X, y, feature_names, y_col = load_dataset_csv(path)
        except Exception as e:
            print(f"  LOAD ERROR: {e}", flush=True)
            rows.append({
                "run_tag": run_tag,
                "hostname": socket.gethostname(),
                "dataset": dataset,
                "dataset_path": os.path.abspath(path),
                "fold": np.nan,
                "method": "LOAD",
                "status": "dataset_error",
                "error": str(e),
            })
            save_checkpoints(output_dir, run_tag, rows)
            continue

        print(
            f"  X={X.shape}, label='{y_col}', class_counts={np.bincount(y).tolist()}",
            flush=True,
        )

        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

        for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
            Xtr, ytr = X[tr_idx], y[tr_idx]
            k_fold = max(1, min(K_FEATURES, Xtr.shape[1]))

            print(f"  Fold {fold}/{N_SPLITS} | train={Xtr.shape}", flush=True)

            for m_idx, method in enumerate(METHODS, 1):
                started_at = datetime.now().isoformat(timespec="microseconds")
                print(f"    [{m_idx}/{len(METHODS)}] {method:<12}", end="", flush=True)

                base_row = {
                    "run_tag": run_tag,
                    "hostname": socket.gethostname(),
                    "dataset": dataset,
                    "dataset_path": os.path.abspath(path),
                    "fold": int(fold),
                    "method": method,
                    "n_samples_total": int(X.shape[0]),
                    "n_features_total": int(X.shape[1]),
                    "n_train": int(Xtr.shape[0]),
                    "K": int(k_fold),
                    "started_at": started_at,
                }

                if method == "HSICLasso" and not HSICLASSO_AVAILABLE:
                    row = dict(base_row)
                    row.update({
                        "status": "unavailable",
                        "error": "pyHSICLasso not installed/available",
                        "selected_count": 0,
                        "total_selection_sec": np.nan,
                        "finished_at": datetime.now().isoformat(timespec="microseconds"),
                    })
                    rows.append(row)
                    print(" -> unavailable", flush=True)
                    save_checkpoints(output_dir, run_tag, rows)
                    continue

                try:
                    selected, diag, timing = run_selector_timed(method, Xtr, ytr, k_fold)
                    row = dict(base_row)
                    row.update({
                        "status": "ok",
                        "error": "",
                        "selected_count": int(len(selected)),
                        "finished_at": datetime.now().isoformat(timespec="microseconds"),
                    })
                    row.update(timing)

                    # LSFS diagnostics; NaN for baselines where not applicable.
                    row.update({
                        "data_mode": diag.get("data_mode", "") if diag else "",
                        "valid_feature_count": diag.get("valid_feature_count", np.nan) if diag else np.nan,
                        "initial_candidate_count": diag.get("initial_candidate_count", np.nan) if diag else np.nan,
                        "candidate_count": diag.get("candidate_count", np.nan) if diag else np.nan,
                        "candidate_ratio": diag.get("candidate_ratio", np.nan) if diag else np.nan,
                        "candidate_ratio_valid": diag.get("candidate_ratio_valid", np.nan) if diag else np.nan,
                        "adaptive_retries": diag.get("adaptive_retries", np.nan) if diag else np.nan,
                        "b_final": diag.get("b_final", np.nan) if diag else np.nan,
                        "r_final": diag.get("r_final", np.nan) if diag else np.nan,
                        "selected_before_padding": diag.get("selected_before_padding", np.nan) if diag else np.nan,
                        "global_mi_used": diag.get("global_mi_used", np.nan) if diag else np.nan,
                        "global_mi_reason": diag.get("global_mi_reason", "") if diag else "",
                        "shift_constant": diag.get("shift_constant", np.nan) if diag else np.nan,
                    })
                    rows.append(row)

                    if method == "LSFS":
                        print(
                            f" -> total={timing['total_selection_sec']:.4f}s, "
                            f"sketch+LSH={timing['sketch_retrieval_total_sec']:.4f}s, "
                            f"post={timing['post_retrieval_total_sec']:.4f}s, "
                            f"cand={diag.get('candidate_count', 0)}",
                            flush=True,
                        )
                    else:
                        print(f" -> total={timing['total_selection_sec']:.4f}s", flush=True)

                except Exception as e:
                    row = dict(base_row)
                    row.update({
                        "status": "error",
                        "error": repr(e),
                        "selected_count": 0,
                        "total_selection_sec": np.nan,
                        "finished_at": datetime.now().isoformat(timespec="microseconds"),
                    })
                    rows.append(row)
                    print(f" -> ERROR: {e}", flush=True)
                    traceback.print_exc()

                # Important for long server runs: preserve every completed method/fold.
                save_checkpoints(output_dir, run_tag, rows)

    byfold, summary, pivot, lsfs_stages = save_final_outputs(output_dir, run_tag, rows)

    print("\n" + "=" * 100, flush=True)
    print("BENCHMARK COMPLETE", flush=True)
    print(f"Output directory : {os.path.abspath(output_dir)}", flush=True)
    print(f"By-fold CSV      : {byfold}", flush=True)
    print(f"Summary CSV      : {summary}", flush=True)
    print(f"Runtime pivot    : {pivot}", flush=True)
    print(f"LSFS stages      : {lsfs_stages}", flush=True)
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
