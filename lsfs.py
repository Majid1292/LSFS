# ===== LSFS + baseline feature-selection evaluation + sensitivity analysis =====
#
# Install:
#   pip install datasketch pandas numpy scikit-learn
#   pip install mrmr_selection
#   pip install skrebate
#   pip install pyHSICLasso   # optional; baseline only

import os
import glob
import time
import json
import numpy as np
import pandas as pd
from datetime import datetime

from datasketch import MinHash, WeightedMinHashGenerator

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import (
    mutual_info_classif, SelectKBest, f_classif, RFE, SelectFromModel
)
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, balanced_accuracy_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier





# ---------------------------
# HSIC Lasso import (robust)
# ---------------------------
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


# ---------------------------
# Generic CSV loader
# ---------------------------
def load_dataset_csv(csv_path: str):
    """
    Assumptions:
      - CSV has a header row.
      - The last column is the label.
      - Features are numeric; non-numeric entries are coerced and rows with NaN dropped.
      - Binary classification is expected. If labels are not already binary, the same
        compatibility behavior as the original script is retained.
    """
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


# ---------------------------
# Utilities
# ---------------------------
def jaccard(a, b):
    a, b = set(a), set(b)
    return 0.0 if len(a | b) == 0 else len(a & b) / len(a | b)


def compute_metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = np.nan
    return {
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": auc,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def is_binary_feature_matrix(X, tol=1e-12):
    """Return True only when every finite feature value is effectively 0 or 1."""
    X = np.asarray(X, dtype=float)
    if X.size == 0 or not np.all(np.isfinite(X)):
        return False
    return bool(np.all((np.abs(X) <= tol) | (np.abs(X - 1.0) <= tol)))


def shift_to_nonnegative_global(X):
    """
    Paper-aligned continuous preprocessing:
      m = min_{i,j} X_ij; if m < 0, add c=-m to every feature value.
    No per-column MinMax scaling is applied.
    """
    X2 = np.asarray(X, dtype=float).copy()
    if X2.size == 0:
        return X2, 0.0
    m = float(np.min(X2))
    c = -m if m < 0 else 0.0
    if c > 0:
        X2 += c
    X2[X2 < 0] = 0.0  # numerical safety only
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
    """Return valid smaller divisors of k for adaptive LSH relaxation."""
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


# ---------------------------
# LSFS selection (training split only)
# ---------------------------
def lsfs_select_indices(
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
    return_diagnostics=False,
):
    """
    LSFS stages implemented to match the manuscript:
      1) binary set representation OR continuous nonnegative weighted representation;
      2) ordinary MinHash OR Weighted MinHash signatures;
      3) label-aware sketch similarity;
      4) LSH candidate retrieval with adaptive band relaxation;
      5) exact MI computed on candidates only + optional hybrid ranking;
      6) correlation redundancy pruning + optional fixed-K budget enforcement.

    Exact MI over all valid features is NOT computed during ordinary refinement.
    It is created lazily only if a zero-candidate rescue, minimum-feature rescue,
    or fixed-K padding step actually needs a backup relevance pool.
    """
    t0 = time.perf_counter()
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).ravel()
    n, p = X_train.shape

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
        "retrieved_final_count": 0, "backup_final_count": 0,
        "backup_scored_count": 0,
        "selection_runtime_sec": np.nan,
    }

    def _finish(selected):
        selected = [int(j) for j in selected]
        diag["selected_count"] = int(len(selected))
        diag["selection_runtime_sec"] = float(time.perf_counter() - t0)
        if return_diagnostics:
            return selected, diag
        return selected

    if p == 0:
        return _finish([])
    if k != b * r:
        raise ValueError(f"LSH requires k=b*r. Got k={k}, b={b}, r={r}")

    classes = np.unique(y_train)
    if len(classes) != 2:
        return _finish([])
    pos = classes[-1]
    y01 = (y_train == pos).astype(float)
    if y01.sum() == 0 or y01.sum() == len(y01):
        return _finish([])

    binary_mode = is_binary_feature_matrix(X_train)
    diag["data_mode"] = "binary_minhash" if binary_mode else "continuous_weighted_minhash"

    # Stage 1 + 2: representation and signatures
    feat_hv = {}

    if binary_mode:
        valid_cols = np.arange(p, dtype=int)
        if drop_constant:
            stds = X_train.std(axis=0)
            valid_cols = valid_cols[stds >= eps_std]

        y_mh = MinHash(num_perm=int(k), seed=int(seed))
        for i in np.flatnonzero(y01 > 0):
            y_mh.update(str(int(i)).encode("utf-8"))
        y_hv = np.asarray(y_mh.hashvalues)
        y0_mh = MinHash(num_perm=int(k), seed=int(seed))
        for i in np.flatnonzero(y01 == 0):
            y0_mh.update(str(int(i)).encode("utf-8"))
        y0_hv = np.asarray(y0_mh.hashvalues)

        for j in valid_cols:
            active = np.flatnonzero(X_train[:, j] > 0.5)
            if active.size == 0:
                continue
            mh = MinHash(num_perm=int(k), seed=int(seed))
            for i in active:
                mh.update(str(int(i)).encode("utf-8"))
            feat_hv[int(j)] = np.asarray(mh.hashvalues)
    else:
        # Per-feature min-max representation fitted exclusively on this training fold.
        # Do NOT use a global additive shift: it can erase label dependence.
        col_min = X_train.min(axis=0)
        col_max = X_train.max(axis=0)
        span = col_max - col_min
        X_nonneg = np.zeros_like(X_train, dtype=float)
        nonconstant = span > eps_std
        X_nonneg[:, nonconstant] = (
            X_train[:, nonconstant] - col_min[nonconstant]
        ) / span[nonconstant]
        X_nonneg = np.clip(X_nonneg, 0.0, 1.0)
        valid_cols = np.flatnonzero(nonconstant)
        if drop_constant and len(valid_cols) > 0:
            stds = X_train[:, valid_cols].std(axis=0)
            valid_cols = valid_cols[stds >= eps_std]

        if len(valid_cols) == 0:
            return _finish([])

        gen = WeightedMinHashGenerator(dim=n, sample_size=int(k), seed=int(seed))
        y_hv = np.asarray(gen.minhash(y01).hashvalues)
        y0_hv = np.asarray(gen.minhash(1.0 - y01).hashvalues)
        for j in valid_cols:
            v = X_nonneg[:, j]
            if np.all(v == 0):
                continue
            feat_hv[int(j)] = np.asarray(gen.minhash(v).hashvalues)

    valid_cols = np.asarray(sorted(feat_hv.keys()), dtype=int)
    diag["valid_feature_count"] = int(len(valid_cols))
    if len(valid_cols) == 0:
        return _finish([])

    # Stage 4: LSH candidate retrieval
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
            for query_hv in (y_hv, y0_hv):
                key = _band_key(query_hv, start, end)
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
    diag["b_final"] = int(best_b)
    diag["r_final"] = int(best_r)
    diag["candidate_count"] = int(len(candidates))
    diag["candidate_ratio"] = float(len(candidates) / p) if p else 0.0
    diag["candidate_ratio_valid"] = float(len(candidates) / len(valid_cols)) if len(valid_cols) else 0.0

    # Lazy backup pool: evaluated only when actually needed.
    ranked_valid_cache = None
    def _global_mi_ranking(reason):
        nonlocal ranked_valid_cache
        if ranked_valid_cache is None:
            X_valid = X_train[:, valid_cols]
            discrete = bool(binary_mode)
            mi_valid = mutual_info_classif(
                X_valid, y_train,
                discrete_features=discrete,
                random_state=int(seed)
            )
            ranked_valid_cache = valid_cols[np.argsort(-mi_valid)]
            diag["backup_scored_count"] = int(len(valid_cols))
            diag["global_mi_used"] = True
            diag["global_mi_reason"] = reason
        elif reason not in diag["global_mi_reason"]:
            diag["global_mi_reason"] = (diag["global_mi_reason"] + ";" + reason).strip(";")
        return ranked_valid_cache

    # Exceptional zero-candidate rescue after all adaptive attempts.
    if len(candidates) == 0:
        ranked_valid = _global_mi_ranking("zero_candidate_rescue")
        K0 = min(max(int(min_features), 1), len(ranked_valid), p)
        rescue = []
        for j in ranked_valid:
            if eligible(j, rescue):
                rescue.append(int(j))
            if len(rescue) >= K0:
                break
        diag["backup_final_count"] = len(rescue)
        return _finish(rescue)

    # Stage 3 + 5: sketch score and exact MI ONLY on candidate set
    Xc = X_train[:, candidates]
    discrete = bool(binary_mode)
    mi_c = mutual_info_classif(
        Xc, y_train,
        discrete_features=discrete,
        random_state=int(seed)
    )

    if use_lsh_score:
        if lsh_score_mode not in {"row", "flat"}:
            raise ValueError("lsh_score_mode must be 'row' or 'flat'")
        lsh_scores = np.zeros(len(candidates), dtype=float)
        for idx, j in enumerate(candidates):
            hv = feat_hv[int(j)]
            if lsh_score_mode == "row":
                lsh_scores[idx] = max(_row_match_rate(hv, y_hv),
                                      _row_match_rate(hv, y0_hv))
            else:
                lsh_scores[idx] = max(
                    float(np.mean(np.asarray(hv).reshape(-1) == np.asarray(y_hv).reshape(-1))),
                    float(np.mean(np.asarray(hv).reshape(-1) == np.asarray(y0_hv).reshape(-1))))

        mi_norm = _minmax(mi_c)
        lsh_norm = _minmax(lsh_scores)
        a = float(np.clip(alpha, 0.0, 1.0))
        final_score = a * lsh_norm + (1.0 - a) * mi_norm
        order = np.argsort(-final_score)
    else:
        order = np.argsort(-mi_c)

    ranked = [int(candidates[i]) for i in order[:min(int(top_m), len(order))]]

    # Stage 6: redundancy pruning
    def eligible(j, current):
        xj = X_train[:, int(j)]
        if drop_constant and np.std(xj) < eps_std:
            return False
        for s in current:
            corr = np.corrcoef(xj, X_train[:, int(s)])[0, 1]
            if np.isfinite(corr) and abs(corr) >= float(corr_thresh):
                return False
        return True

    selected = []
    for j in ranked:
        if eligible(j, selected):
            selected.append(int(j))

    diag["selected_before_padding"] = int(len(selected))

    # Optional minimum-feature rescue; lazy global MI only if required.
    if len(selected) < int(min_features):
        ranked_valid = _global_mi_ranking("minimum_feature_rescue")
        need = int(min_features) - len(selected)
        sel_set = set(selected)
        for j in ranked_valid:
            j = int(j)
            if j not in sel_set and eligible(j, selected):
                selected.append(j)
                sel_set.add(j)
                need -= 1
                if need <= 0:
                    break

    # Optional fixed-K budget enforcement for fair benchmark comparison.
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

    diag["retrieved_final_count"] = int(sum(j in set(candidates) for j in selected))
    diag["backup_final_count"] = int(len(selected) - diag["retrieved_final_count"])
    return _finish(selected)
