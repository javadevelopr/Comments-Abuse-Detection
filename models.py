"""Logistic regression training helpers: scaling + C search on a dev set + threshold choice,
and the soft-label trick (cross-entropy against an annotator fraction p)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FittedLR:
    pipe: object
    C: float
    threshold: float
    dev_scores: dict = field(default_factory=dict)

    def predict_proba(self, X) -> np.ndarray:
        return self.pipe.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients on the standardised features (comparable in size across features)."""
        return self.pipe[-1].coef_[0]


def best_f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5


def soft_expand(X, p):
    """Soft cross-entropy with a plain classifier: every row appears twice, as a positive with
    weight p and as a negative with weight 1-p. The weighted log-loss is then exactly
    -[p log q + (1-p) log(1-q)], the cross-entropy against the annotator fraction p."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    X2 = np.vstack([X, X])
    y2 = np.r_[np.ones(n, int), np.zeros(n, int)]
    w2 = np.r_[p, 1 - p]
    keep = w2 > 0
    return X2[keep], y2[keep], w2[keep]


def fit_lr(X_train, y_train, X_dev, y_dev, Cs=(0.0003, 0.001, 0.003, 0.01, 0.03), sample_weight=None,
           class_weight="balanced", max_iter: int = 3000, verbose: bool = False) -> FittedLR:
    """Fit StandardScaler + LogisticRegression for each C, keep the one with the best dev PR-AUC,
    and choose the decision threshold that maximises dev F1."""
    best = None
    for C in Cs:
        pipe = make_pipeline(StandardScaler(),
                             LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter))
        pipe.fit(X_train, y_train, logisticregression__sample_weight=sample_weight)
        p = pipe.predict_proba(X_dev)[:, 1]
        ap = average_precision_score(y_dev, p)
        if verbose:
            print(f"  C={C:<6} dev PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, C, pipe, p)
    ap, C, pipe, p = best
    return FittedLR(pipe=pipe, C=C, threshold=best_f1_threshold(y_dev, p), dev_scores={"pr_auc": ap})
