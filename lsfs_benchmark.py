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

from mrmr import mrmr_classif
from skrebate import ReliefF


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
#  LSFS selection (training split only)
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

        for j in valid_cols:
            active = np.flatnonzero(X_train[:, j] > 0.5)
            if active.size == 0:
                continue
            mh = MinHash(num_perm=int(k), seed=int(seed))
            for i in active:
                mh.update(str(int(i)).encode("utf-8"))
            feat_hv[int(j)] = np.asarray(mh.hashvalues)
    else:
        X_nonneg, shift_c = shift_to_nonnegative_global(X_train)
        diag["shift_constant"] = float(shift_c)

        valid_cols = np.arange(p, dtype=int)
        col_sums = X_nonneg.sum(axis=0)
        valid_cols = valid_cols[col_sums > 0]
        if drop_constant and len(valid_cols) > 0:
            stds = X_train[:, valid_cols].std(axis=0)
            valid_cols = valid_cols[stds >= eps_std]

        if len(valid_cols) == 0:
            return _finish([])

        gen = WeightedMinHashGenerator(dim=n, sample_size=int(k), seed=int(seed))
        y_hv = np.asarray(gen.minhash(y01).hashvalues)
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
            diag["global_mi_used"] = True
            diag["global_mi_reason"] = reason
        elif reason not in diag["global_mi_reason"]:
            diag["global_mi_reason"] = (diag["global_mi_reason"] + ";" + reason).strip(";")
        return ranked_valid_cache

    # Exceptional zero-candidate rescue after all adaptive attempts.
    if len(candidates) == 0:
        ranked_valid = _global_mi_ranking("zero_candidate_rescue")
        K0 = min(max(int(min_features), 1), len(ranked_valid), p)
        return _finish([int(j) for j in ranked_valid[:K0]])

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
                lsh_scores[idx] = _row_match_rate(hv, y_hv)
            else:
                lsh_scores[idx] = float(np.mean(np.asarray(hv).reshape(-1) == np.asarray(y_hv).reshape(-1)))

        mi_norm = _minmax(mi_c)
        lsh_norm = _minmax(lsh_scores)
        a = float(np.clip(alpha, 0.0, 1.0))
        final_score = a * lsh_norm + (1.0 - a) * mi_norm
        order = np.argsort(-final_score)
    else:
        order = np.argsort(-mi_c)

    ranked = [int(candidates[i]) for i in order[:min(int(top_m), len(order))]]

    # Stage 6: redundancy pruning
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

    diag["selected_before_padding"] = int(len(selected))

    # Optional minimum-feature rescue; lazy global MI only if required.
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

    return _finish(selected)


# ---------------------------
# Other feature selection methods (training split only)
# ---------------------------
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
    return [int(s[1:]) for s in selected_names]  # "f12" -> 12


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
    base = LogisticRegression(penalty="l2", solver="liblinear", max_iter=5000, random_state=seed)
    rfe = RFE(estimator=base, n_features_to_select=k_features, step=0.1)
    Xs = StandardScaler().fit_transform(X_train)
    rfe.fit(Xs, y_train)
    return np.flatnonzero(rfe.get_support()).tolist()


def l1_logreg_select(X_train, y_train, k_features=50, seed=42):
    k_features = int(min(k_features, X_train.shape[1]))
    if k_features <= 0:
        return []
    est = LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000, random_state=seed)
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
    """
    HSIC Lasso feature selector using pyHSICLasso (non-sklearn style).
    Returns selected feature indices.
    """
    if not HSICLASSO_AVAILABLE or HSICLasso is None:
        raise ImportError("HSICLasso not available on this system.")

    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train).ravel()

    n, p = X.shape
    if p == 0:
        return []

    # Drop near-constant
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
    # Most builds accept hsic.input(X, y)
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
    sel_global = kept_cols[sel_local].tolist()
    return sel_global[:k]



# ---------------------------
# Selection dispatcher
# ---------------------------
def select_features(method_name, Xtr, ytr, k_features, lsfs_params, return_diagnostics=False):
    if method_name == "LSFS":
        params = dict(lsfs_params)
        params["k_final"] = int(min(k_features, Xtr.shape[1])) if params.get("ensure_k_final", False) else params.get("k_final")
        params["return_diagnostics"] = bool(return_diagnostics)
        out = lsfs_select_indices(Xtr, ytr, **params)
        if return_diagnostics:
            sel, diag = out
            return sel[:k_features], diag
        return out[:k_features]

    if method_name == "MI":
        return mi_select(Xtr, ytr, k_features=k_features, seed=42)
    if method_name == "RF-Imp":
        return rf_importance_select(Xtr, ytr, k_features=k_features, seed=42)
    if method_name == "ANOVA":
        return anova_select(Xtr, ytr, k_features=k_features)
    if method_name == "mRMR":
        return mrmr_select(Xtr, ytr, k_features=k_features)
    if method_name == "ReliefF":
        return relieff_select(Xtr, ytr, k_features=k_features)
    if method_name == "RFE":
        return rfe_logreg_select(Xtr, ytr, k_features=k_features, seed=42)
    if method_name == "L1-LogReg":
        return l1_logreg_select(Xtr, ytr, k_features=k_features, seed=42)
    if method_name == "L1-LinSVC":
        return l1_linsvc_select(Xtr, ytr, k_features=k_features, seed=42)
    if method_name == "HSICLasso":
        return hsic_lasso_select(Xtr, ytr, k_features=k_features)
    raise ValueError(f"Unknown method: {method_name}")


# ---------------------------
# Classifiers
# ---------------------------
def fit_predict_classifier(clf_name, Xtr, ytr, Xte):
    if clf_name == "logreg":
        clf = LogisticRegression(max_iter=3000)
    elif clf_name == "svm":
        clf = SVC(probability=True)
    elif clf_name == "rf":
        clf = RandomForestClassifier(n_estimators=500, random_state=42)
    else:
        raise ValueError("Unknown classifier")

    clf.fit(Xtr, ytr)
    y_pred = clf.predict(Xte)
    y_prob = clf.predict_proba(Xte)[:, 1]
    return y_pred, y_prob



# ---------------------------
# Evaluation per dataset
# ---------------------------
def evaluate_one_dataset(
    X, y, dataset_name,
    k_features=50,
    lsfs_params=None,
    n_splits=5,
    methods=None
):
    if lsfs_params is None:
        lsfs_params = default_lsfs_params()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    classifiers = ["logreg", "svm", "rf"]
    if methods is None:
        methods = ["LSFS", "MI", "RF-Imp", "ANOVA", "mRMR", "ReliefF", "RFE", "L1-LogReg", "L1-LinSVC", "HSICLasso"]

    selections = {m: [] for m in methods}
    rows, overlap_rows, lsfs_diag_rows = [], [], []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        k_fold = max(1, int(min(k_features, Xtr.shape[1])))

        sel_map = {}
        for m in methods:
            try:
                if m == "LSFS":
                    sel, diag = select_features(m, Xtr, ytr, k_fold, lsfs_params, return_diagnostics=True)
                    lsfs_diag_rows.append({"dataset": dataset_name, "fold": fold, **diag})
                else:
                    sel = select_features(m, Xtr, ytr, k_fold, lsfs_params, return_diagnostics=False)
            except Exception as e:
                print(f"[{dataset_name} | Fold {fold}] method={m} FAILED: {e}")
                sel = []

            sel = list(dict.fromkeys([int(i) for i in sel if 0 <= int(i) < Xtr.shape[1]]))
            if len(sel) > k_fold:
                sel = sel[:k_fold]
            sel_map[m] = sel
            selections[m].append(sel)

        base = sel_map.get("LSFS", [])
        for m in methods:
            if m == "LSFS":
                continue
            overlap_rows.append({
                "dataset": dataset_name, "fold": fold, "method": m,
                "overlap_vs_lsfs": jaccard(base, sel_map[m]),
                "lsfs_features": len(base), "method_features": len(sel_map[m]),
            })

        for method_name in methods:
            sel = sel_map[method_name]
            if len(sel) == 0:
                continue
            Xtr_s, Xte_s = Xtr[:, sel], Xte[:, sel]
            for clf_name in classifiers:
                try:
                    y_pred, y_prob = fit_predict_classifier(clf_name, Xtr_s, ytr, Xte_s)
                    met = compute_metrics(yte, y_pred, y_prob)
                except Exception as e:
                    print(f"[{dataset_name} | Fold {fold}] classifier={clf_name}, method={method_name} FAILED: {e}")
                    continue
                rows.append({
                    "dataset": dataset_name, "fold": fold,
                    "method": method_name, "classifier": clf_name,
                    "num_features": len(sel), **met,
                })

        print(f"[{dataset_name}] Fold {fold} done. (k_fold={k_fold}, |LSFS|={len(base)})")

    df_perf = pd.DataFrame(rows)
    df_overlap = pd.DataFrame(overlap_rows)
    df_lsfs_diag = pd.DataFrame(lsfs_diag_rows)

    stab_rows = []
    for m in methods:
        sels = selections[m]
        pairs = [jaccard(sels[i], sels[j]) for i in range(len(sels)) for j in range(i + 1, len(sels))]
        stab_rows.append({"dataset": dataset_name, "method": m, "stability": float(np.mean(pairs)) if pairs else np.nan})
    df_stab = pd.DataFrame(stab_rows)

    df_ov_summary = (
        df_overlap.groupby(["dataset", "method"]).mean(numeric_only=True).reset_index().sort_values(["dataset", "method"])
        if len(df_overlap) else pd.DataFrame()
    )
    return df_perf, df_stab, df_overlap, df_ov_summary, df_lsfs_diag


# ---------------------------
# Default LSFS configuration (paper notation)
# ---------------------------
def default_lsfs_params():
    return dict(
        k=100, b=25, r=4,
        seed=42,
        top_m=50,
        corr_thresh=0.90,       # rho
        min_candidates=10,      # tau
        min_features=5,
        drop_constant=True,
        eps_std=1e-12,
        ensure_k_final=True,
        k_final=50,             # K; fold budget will override safely
        adaptive_lsh=True,
        r_retry=None,           # auto: valid smaller divisors of r
        prefer_more_candidates=True,
        use_lsh_score=True,
        alpha=0.35,
        lsh_score_mode="row",
    )


# ---------------------------
# Run all benchmark methods on every CSV in a folder
# ---------------------------
def run_folder_dbs(
    dbs_folder="DBS1",
    pattern="*.csv",
    output_prefix="dbs1_all_methods",
    k_features=50,
    lsfs_params=None,
    n_splits=5,
    methods=None
):
    if lsfs_params is None:
        lsfs_params = default_lsfs_params()

    csv_files = sorted(glob.glob(os.path.join(dbs_folder, pattern)))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in folder: {dbs_folder}/ with pattern {pattern}")

    all_perf, all_stab, all_overlap, all_ovsum, all_diag = [], [], [], [], []
    for path in csv_files:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n=== Running benchmark dataset: {name} ===")
        X, y, _, y_col = load_dataset_csv(path)
        print(f"Loaded {name}: X={X.shape}, label='{y_col}', class_counts={np.bincount(y)}")
        df_perf, df_stab, df_ov, df_ovsum, df_diag = evaluate_one_dataset(
            X, y, dataset_name=name,
            k_features=k_features, lsfs_params=lsfs_params,
            n_splits=n_splits, methods=methods
        )
        all_perf.append(df_perf); all_stab.append(df_stab); all_overlap.append(df_ov); all_ovsum.append(df_ovsum); all_diag.append(df_diag)

    df_perf_all = pd.concat(all_perf, ignore_index=True) if all_perf else pd.DataFrame()
    df_stab_all = pd.concat(all_stab, ignore_index=True) if all_stab else pd.DataFrame()
    df_overlap_all = pd.concat(all_overlap, ignore_index=True) if all_overlap else pd.DataFrame()
    df_ovsum_all = pd.concat(all_ovsum, ignore_index=True) if all_ovsum else pd.DataFrame()
    df_diag_all = pd.concat(all_diag, ignore_index=True) if all_diag else pd.DataFrame()

    df_perf_summary = (
        df_perf_all.groupby(["dataset", "method", "classifier"]).mean(numeric_only=True).reset_index().sort_values(["dataset", "method", "classifier"])
        if len(df_perf_all) else pd.DataFrame()
    )
    df_diag_summary = (
        df_diag_all.groupby(["dataset", "data_mode"]).mean(numeric_only=True).reset_index()
        if len(df_diag_all) else pd.DataFrame()
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = f"{output_prefix}_{ts}"
    df_perf_all.to_csv(f"{out_base}_perf_byfold.csv", index=False)
    df_perf_summary.to_csv(f"{out_base}_perf_summary.csv", index=False)
    df_stab_all.to_csv(f"{out_base}_stability_by_method.csv", index=False)
    df_overlap_all.to_csv(f"{out_base}_overlap_vs_lsfs_byfold.csv", index=False)
    df_ovsum_all.to_csv(f"{out_base}_overlap_vs_lsfs_summary.csv", index=False)
    df_diag_all.to_csv(f"{out_base}_lsfs_diagnostics_byfold.csv", index=False)
    df_diag_summary.to_csv(f"{out_base}_lsfs_diagnostics_summary.csv", index=False)

    print(f"\nSaved benchmark outputs with base: {out_base}")
    return df_perf_summary, df_stab_all, df_ovsum_all, df_diag_summary, out_base


# ---------------------------
# Sensitivity configurations: one factor at a time (OFAT)
# ---------------------------
def build_sensitivity_configs(base_params=None):
    base = default_lsfs_params() if base_params is None else dict(base_params)
    configs = []

    def add(name, value, overrides):
        cfg = dict(base)
        cfg.update(overrides)
        configs.append({
            "sensitivity_parameter": name,
            "sensitivity_value": str(value),
            "config": cfg,
        })

    # Baseline configuration is included once for reference.
    add("baseline", "default", {})

    # k sensitivity while holding r=4 fixed, so b=k/r changes and k=br remains valid.
    for kval in [40, 100, 200, 400]:
        add("k", kval, {"k": kval, "r": 4, "b": kval // 4})

    # LSH band sensitivity at fixed k=100.
    for bval, rval in [(50, 2), (25, 4), (20, 5), (10, 10)]:
        add("band_config", f"b={bval},r={rval}", {"k": 100, "b": bval, "r": rval})

    # Hybrid-weight sensitivity.
    for aval in [0.0, 0.25, 0.35, 0.50, 0.75, 1.0]:
        add("alpha", aval, {"alpha": aval})

    # Redundancy threshold sensitivity.
    for rhoval in [0.70, 0.80, 0.90, 0.95]:
        add("rho", rhoval, {"corr_thresh": rhoval})

    # Minimum candidate target sensitivity.
    for tauval in [5, 10, 20, 50]:
        add("tau", tauval, {"min_candidates": tauval})

    # Remove exact duplicate configs (e.g., defaults repeated inside a grid).
    unique = []
    seen = set()
    for item in configs:
        cfg = item["config"]
        key = json.dumps(cfg, sort_keys=True, default=str)
        pair = (item["sensitivity_parameter"], item["sensitivity_value"], key)
        if pair not in seen:
            seen.add(pair)
            unique.append(item)
    return unique


def run_lsfs_sensitivity_one_dataset(
    X, y, dataset_name,
    configs,
    k_features=50,
    n_splits=5,
    classifiers=("logreg", "svm", "rf"),
):
    """Run LSFS-only sensitivity analysis using the same folds for every configuration."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_indices = list(skf.split(X, y))
    perf_rows, diag_rows, selection_rows = [], [], []

    for config_id, item in enumerate(configs, 1):
        pname = item["sensitivity_parameter"]
        pvalue = item["sensitivity_value"]
        cfg = dict(item["config"])
        print(f"  [{dataset_name}] sensitivity {config_id}/{len(configs)}: {pname}={pvalue}")

        for fold, (tr_idx, te_idx) in enumerate(fold_indices, 1):
            Xtr, Xte = X[tr_idx], X[te_idx]
            ytr, yte = y[tr_idx], y[te_idx]
            k_fold = max(1, int(min(k_features, Xtr.shape[1])))

            cfg_fold = dict(cfg)
            if cfg_fold.get("ensure_k_final", False):
                cfg_fold["k_final"] = k_fold

            try:
                sel, diag = lsfs_select_indices(Xtr, ytr, return_diagnostics=True, **cfg_fold)
            except Exception as e:
                print(f"    Fold {fold} LSFS FAILED: {e}")
                diag_rows.append({
                    "dataset": dataset_name, "config_id": config_id,
                    "sensitivity_parameter": pname, "sensitivity_value": pvalue,
                    "fold": fold, "error": str(e),
                })
                continue

            sel = list(dict.fromkeys(int(i) for i in sel if 0 <= int(i) < Xtr.shape[1]))[:k_fold]
            diag_rows.append({
                "dataset": dataset_name, "config_id": config_id,
                "sensitivity_parameter": pname, "sensitivity_value": pvalue,
                "fold": fold, "error": "", **diag,
            })
            selection_rows.append({
                "dataset": dataset_name, "config_id": config_id,
                "sensitivity_parameter": pname, "sensitivity_value": pvalue,
                "fold": fold, "selected_features": " ".join(map(str, sel)),
                "num_features": len(sel),
            })

            if not sel:
                continue
            Xtr_s, Xte_s = Xtr[:, sel], Xte[:, sel]
            for clf_name in classifiers:
                try:
                    y_pred, y_prob = fit_predict_classifier(clf_name, Xtr_s, ytr, Xte_s)
                    met = compute_metrics(yte, y_pred, y_prob)
                except Exception as e:
                    print(f"    Fold {fold} classifier={clf_name} FAILED: {e}")
                    continue
                perf_rows.append({
                    "dataset": dataset_name, "config_id": config_id,
                    "sensitivity_parameter": pname, "sensitivity_value": pvalue,
                    "fold": fold, "classifier": clf_name,
                    "num_features": len(sel), **met,
                })

    return pd.DataFrame(perf_rows), pd.DataFrame(diag_rows), pd.DataFrame(selection_rows)


def run_sensitivity_folder(
    dbs_folder="DBS1",
    pattern="*.csv",
    output_prefix="dbs1_lsfs_sensitivity",
    k_features=50,
    base_params=None,
    n_splits=5,
    classifiers=("logreg", "svm", "rf"),
):
    """Run the full LSFS sensitivity grid on every CSV file under dbs_folder."""
    base = default_lsfs_params() if base_params is None else dict(base_params)
    configs = build_sensitivity_configs(base)

    csv_files = sorted(glob.glob(os.path.join(dbs_folder, pattern)))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in folder: {dbs_folder}/ with pattern {pattern}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = f"{output_prefix}_{ts}"

    # Save the exact configurations used for reproducibility.
    config_rows = []
    for i, item in enumerate(configs, 1):
        cfg = item["config"]
        config_rows.append({
            "config_id": i,
            "sensitivity_parameter": item["sensitivity_parameter"],
            "sensitivity_value": item["sensitivity_value"],
            **{f"cfg_{k}": v for k, v in cfg.items()},
        })
    pd.DataFrame(config_rows).to_csv(f"{out_base}_configs.csv", index=False)

    all_perf, all_diag, all_sel = [], [], []
    for path in csv_files:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n=== Sensitivity dataset: {name} ===")
        X, y, _, y_col = load_dataset_csv(path)
        print(f"Loaded {name}: X={X.shape}, label='{y_col}', class_counts={np.bincount(y)}")
        df_perf, df_diag, df_sel = run_lsfs_sensitivity_one_dataset(
            X, y, dataset_name=name,
            configs=configs, k_features=k_features,
            n_splits=n_splits, classifiers=classifiers,
        )
        all_perf.append(df_perf); all_diag.append(df_diag); all_sel.append(df_sel)

        # Incremental checkpoint after each dataset.
        pd.concat(all_perf, ignore_index=True).to_csv(f"{out_base}_perf_byfold.csv", index=False)
        pd.concat(all_diag, ignore_index=True).to_csv(f"{out_base}_diagnostics_byfold.csv", index=False)
        pd.concat(all_sel, ignore_index=True).to_csv(f"{out_base}_selections_byfold.csv", index=False)

    df_perf_all = pd.concat(all_perf, ignore_index=True) if all_perf else pd.DataFrame()
    df_diag_all = pd.concat(all_diag, ignore_index=True) if all_diag else pd.DataFrame()

    perf_summary = (
        df_perf_all.groupby(["dataset", "sensitivity_parameter", "sensitivity_value", "classifier"])
        .mean(numeric_only=True).reset_index()
        if len(df_perf_all) else pd.DataFrame()
    )
    diag_summary = (
        df_diag_all[df_diag_all.get("error", "") == ""]
        .groupby(["dataset", "sensitivity_parameter", "sensitivity_value", "data_mode"])
        .mean(numeric_only=True).reset_index()
        if len(df_diag_all) and "data_mode" in df_diag_all.columns else pd.DataFrame()
    )

    perf_summary.to_csv(f"{out_base}_perf_summary.csv", index=False)
    diag_summary.to_csv(f"{out_base}_diagnostics_summary.csv", index=False)
    print(f"\nSaved sensitivity outputs with base: {out_base}")
    return perf_summary, diag_summary, out_base


# ---------------------------
# Entry point
# ---------------------------
if __name__ == "__main__":
    # Folder containing ALL CSV benchmark datasets.
    DBS_FOLDER = "DBS1"

    # Toggle either experiment independently.
    RUN_FULL_BENCHMARKS = True
    RUN_SENSITIVITY = True

    K_FEATURES = 50
    N_SPLITS = 5

    LSFS_PARAMS = default_lsfs_params()

    METHODS = [
        "LSFS", "MI", "RF-Imp",
        "ANOVA", "mRMR", "ReliefF",
        "RFE", "L1-LogReg", "L1-LinSVC",
        "HSICLasso",
    ]

    if RUN_FULL_BENCHMARKS:
        perf_summary, stability_by_method, overlap_summary, lsfs_diag_summary, out_base = run_folder_dbs(
            dbs_folder=DBS_FOLDER,
            pattern="*.csv",
            output_prefix="dbs1_all_methods",
            k_features=K_FEATURES,
            lsfs_params=LSFS_PARAMS,
            n_splits=N_SPLITS,
            methods=METHODS,
        )

        print("\n=== Benchmark compact view (mean AUC/F1/Precision/Recall) ===")
        if len(perf_summary):
            cols = ["dataset", "method", "classifier", "num_features", "auc", "f1", "precision", "recall", "acc", "mcc"]
            print(perf_summary[cols].sort_values(["dataset", "classifier", "method"]).to_string(index=False))

    if RUN_SENSITIVITY:
        sens_perf, sens_diag, sens_base = run_sensitivity_folder(
            dbs_folder=DBS_FOLDER,
            pattern="*.csv",
            output_prefix="dbs1_lsfs_sensitivity",
            k_features=K_FEATURES,
            base_params=LSFS_PARAMS,
            n_splits=N_SPLITS,
            classifiers=("logreg", "svm", "rf"),
        )

        print("\n=== Sensitivity compact view ===")
        if len(sens_perf):
            cols = ["dataset", "sensitivity_parameter", "sensitivity_value", "classifier", "f1", "precision", "recall", "auc", "acc", "mcc"]
            print(sens_perf[cols].sort_values(["dataset", "sensitivity_parameter", "classifier", "sensitivity_value"]).to_string(index=False))
