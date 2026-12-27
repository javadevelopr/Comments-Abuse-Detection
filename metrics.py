"""Evaluation: standard classification metrics, calibration, bootstrap intervals, and the
identity-bias metrics from the Jigsaw Unintended Bias competition (Borkan et al. 2019)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: average |observed rate - mean predicted prob| over prob bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError:
        return np.nan


def evaluate(y, p, threshold: float = 0.5, soft=None) -> dict:
    """Ranking (ROC/PR AUC), thresholded (F1, precision, recall) and calibration metrics.
    If `soft` (annotator fractions) is given, also the Brier score against it."""
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p >= threshold).astype(int)
    out = {"n": len(y), "pos_rate": y.mean(),
           "roc_auc": _safe(roc_auc_score, y, p), "pr_auc": _safe(average_precision_score, y, p),
           "f1": f1_score(y, yhat, zero_division=0), "precision": precision_score(y, yhat, zero_division=0),
           "recall": recall_score(y, yhat, zero_division=0),
           "brier": brier_score_loss(y, p), "ece": ece(y, p)}
    if soft is not None:
        out["brier_soft"] = float(np.mean((p - np.asarray(soft)) ** 2))
    return out


def bootstrap_ci(fn, *arrays, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap interval of fn(*arrays) resampling rows (use for small subsets)."""
    rng = np.random.default_rng(seed)
    m = len(arrays[0])
    vals = []
    for _ in range(n):
        i = rng.integers(0, m, m)
        v = _safe(fn, *(np.asarray(a)[i] for a in arrays))
        if not np.isnan(v):
            vals.append(v)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ----------------------------------------------------------------------------- identity bias
def bias_table(df: pd.DataFrame, score: np.ndarray, identities, label_col: str = "label",
               min_n: int = 100) -> pd.DataFrame:
    """Per identity g (comments where >=50% of raters said g is mentioned):

    subgroup AUC : AUC on comments mentioning g only. Low -> the model cannot separate toxic from
                   non-toxic talk about g.
    BPSN AUC     : Background Positive, Subgroup Negative: non-toxic comments mentioning g vs toxic
                   comments not mentioning g. Low -> harmless mentions of g score as high as real
                   toxicity elsewhere (false positives against the group).
    BNSP AUC     : Background Negative, Subgroup Positive: toxic comments mentioning g vs non-toxic
                   comments not mentioning g. Low -> toxicity aimed at g is under-scored (misses).
    """
    y = df[label_col].to_numpy()
    rows = []
    for g in identities:
        m = (df[g].fillna(0) >= 0.5).to_numpy()
        if m.sum() < min_n:
            continue
        sub = m
        bpsn = (m & (y == 0)) | (~m & (y == 1))
        bnsp = (m & (y == 1)) | (~m & (y == 0))
        rows.append({"identity": g, "n": int(m.sum()), "pos_rate": y[m].mean(),
                     "subgroup_auc": _safe(roc_auc_score, y[sub], score[sub]),
                     "bpsn_auc": _safe(roc_auc_score, y[bpsn], score[bpsn]),
                     "bnsp_auc": _safe(roc_auc_score, y[bnsp], score[bnsp])})
    return pd.DataFrame(rows).set_index("identity")


def final_bias_score(overall_auc: float, table: pd.DataFrame, p: float = -5, w: float = 0.25) -> float:
    """Competition metric: w*overall AUC + w*sum over the three bias metrics of their
    generalised power mean (p=-5, so the worst identities dominate)."""
    pm = lambda v: float(np.mean(np.asarray(v) ** p) ** (1 / p))
    return w * overall_auc + w * sum(pm(table[c].dropna()) for c in ("subgroup_auc", "bpsn_auc", "bnsp_auc"))
