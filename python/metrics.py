"""Brier score, its standard error, and Bernoulli log loss."""

from __future__ import annotations

import numpy as np


def brier_score(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def brier_se(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    err = (p - y) ** 2
    if len(err) < 2:
        return float("nan")
    return float(np.std(err, ddof=1) / np.sqrt(len(err)))


def log_loss(y, p, eps: float = 1e-6) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_se_defined(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    return brier_se(y[ok], p[ok])
