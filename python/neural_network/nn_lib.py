"""Single-hidden-layer classifier with the same criterion as nnet.

One logistic hidden layer, a logistic output, Bernoulli negative log-likelihood,
and an L2 penalty on every weight and every bias. Size 0 is a skip-layer
logistic regression. BFGS minimises the criterion.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
from scipy.optimize import minimize

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from metrics import brier_score, brier_se, log_loss

NUMERIC_PREDICTORS = ("tenure", "MonthlyCharges", "TotalCharges")


def _sigmoid(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    out = np.empty(t.shape, dtype=float)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    exp_t = np.exp(t[~pos])
    out[~pos] = exp_t / (1.0 + exp_t)
    return out


def _as_01(series: pd.Series) -> np.ndarray:
    if str(series.dtype) == "object" or isinstance(series.dtype, pd.CategoricalDtype):
        return (series.astype(str) == "Yes").to_numpy(dtype=float)
    return series.to_numpy(dtype=float)


def predictor_center_scale(df: pd.DataFrame) -> dict:
    present = [v for v in NUMERIC_PREDICTORS if v in df.columns]
    center = {v: float(df[v].mean()) for v in present}
    scale = {v: float(df[v].std(ddof=1)) for v in present}
    for v, s in scale.items():
        if s == 0 or not np.isfinite(s):
            scale[v] = 1.0
    return {"vars": present, "center": center, "scale": scale}


def apply_center_scale(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = df.copy()
    for v in spec["vars"]:
        out[v] = (out[v].astype(float) - spec["center"][v]) / spec["scale"][v]
    return out


def as_churn_factor(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Churn"] = pd.Categorical(
        np.where(_as_01(out["Churn"]) == 1, "Yes", "No"),
        categories=["No", "Yes"],
    )
    return out


def _design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    y = _as_01(df["Churn"])
    rhs = " + ".join(c for c in df.columns if c != "Churn")
    x_frame = patsy.dmatrix(f"~ {rhs}", df, return_type="dataframe")
    x_frame = x_frame.drop(columns=["Intercept"])
    return y, np.asarray(x_frame, dtype=float), list(x_frame.columns)


class NNetFit:
    def __init__(self, wts, size, decay, coefnames, value, convergence):
        self.wts = np.asarray(wts, dtype=float)
        self.size = int(size)
        self.decay = float(decay)
        self.coefnames = list(coefnames)
        self.value = float(value)
        self.convergence = int(convergence)
        d = len(self.coefnames)
        h = 0 if size == 0 else int(size)
        self.n = [d, h, 1]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _forward(x, self.wts, self.size)[0]


def _unpack(wts: np.ndarray, d: int, h: int):
    if h == 0:
        return wts[:d].reshape(d), wts[d]
    w1 = wts[: d * h].reshape(d, h)
    b1 = wts[d * h : d * h + h]
    rest = wts[d * h + h :]
    w2 = rest[:h]
    b2 = rest[h]
    return w1, b1, w2, b2


def _forward(x: np.ndarray, wts: np.ndarray, size: int):
    d = x.shape[1]
    h = 0 if size == 0 else int(size)
    if h == 0:
        w, b = _unpack(wts, d, 0)
        eta = x @ w + b
        p = _sigmoid(eta)
        return p, eta, None
    w1, b1, w2, b2 = _unpack(wts, d, h)
    hidden = _sigmoid(x @ w1 + b1)
    eta = hidden @ w2 + b2
    p = _sigmoid(eta)
    return p, eta, hidden


def _criterion_and_grad(wts, x, y, size, decay):
    p, eta, hidden = _forward(x, wts, size)
    # stable negative log-likelihood: softplus(eta) - y * eta
    nll = np.sum(np.logaddexp(0, eta) - y * eta)
    pen = decay * np.sum(wts * wts)
    delta = p - y
    d = x.shape[1]
    h = 0 if size == 0 else int(size)
    grad = np.zeros_like(wts)
    if h == 0:
        grad[:d] = x.T @ delta
        grad[d] = np.sum(delta)
    else:
        w1, b1, w2, b2 = _unpack(wts, d, h)
        grad[d * h + h : d * h + h + h] = hidden.T @ delta
        grad[d * h + h + h] = np.sum(delta)
        dhidden = delta[:, None] * w2
        dpre = dhidden * hidden * (1 - hidden)
        grad[: d * h] = (x.T @ dpre).reshape(-1)
        grad[d * h : d * h + h] = np.sum(dpre, axis=0)
    grad += 2 * decay * wts
    return nll + pen, grad


def fit_nnet_once(data: pd.DataFrame, size: int, decay: float, seed: int, maxit: int = 400, rang: float = 0.5):
    y, x, names = _design(data)
    d = x.shape[1]
    h = int(size)
    n_w = d + 1 if h == 0 else (d + 1) * h + (h + 1)
    rng = np.random.default_rng(int(seed))
    w0 = rng.uniform(-rang, rang, size=n_w)

    def fun(w):
        val, grad = _criterion_and_grad(w, x, y, h, decay)
        return val, grad

    result = minimize(
        fun,
        w0,
        method="BFGS",
        jac=True,
        options={"maxiter": int(maxit), "gtol": 1e-6},
    )
    converged = 0 if (result.success and result.nit < maxit) else 1
    return NNetFit(result.x, h, decay, names, float(result.fun), converged)


def nnet_probability(fit: NNetFit, newdata: pd.DataFrame) -> np.ndarray:
    _y, x, names = _design(newdata)
    if names != fit.coefnames:
        x = _align(x, names, fit.coefnames)
    return fit.predict_proba(x)


def _align(x: np.ndarray, names: list[str], target: list[str]) -> np.ndarray:
    pos = {n: i for i, n in enumerate(names)}
    out = np.zeros((x.shape[0], len(target)))
    for j, name in enumerate(target):
        if name in pos:
            out[:, j] = x[:, pos[name]]
    return out


def select_network(train_raw, val_raw, sizes, decays, n_starts, maxit: int = 400):
    spec = predictor_center_scale(train_raw)
    train = apply_center_scale(train_raw, spec)
    val = apply_center_scale(val_raw, spec)
    y_tr = _as_01(train["Churn"])
    y_val = _as_01(val["Churn"])
    rows = []
    for size in sizes:
        for decay in decays:
            print(f"Tuning size = {size}, decay = {decay} ({n_starts} starts)", flush=True)
            starts = []
            for s in range(1, int(n_starts) + 1):
                seed = 100000 + int(size) * 1000 + int(round(float(decay) * 100)) * 10 + int(s)
                starts.append(
                    fit_nnet_once(train, size=int(size), decay=float(decay), seed=seed, maxit=maxit)
                )
            criteria = [f.value for f in starts]
            best = int(np.argmin(criteria))
            fit = starts[best]
            p_tr = nnet_probability(fit, train)
            p_val = nnet_probability(fit, val)
            rows.append(
                {
                    "size": int(size),
                    "decay": float(decay),
                    "n_inputs": fit.n[0],
                    "n_hidden": fit.n[1],
                    "n_weights": len(fit.wts),
                    "converged": fit.convergence == 0,
                    "start_kept": best + 1,
                    "train_brier": brier_score(y_tr, p_tr),
                    "val_brier": brier_score(y_val, p_val),
                    "val_brier_se": brier_se(y_val, p_val),
                    "val_log_loss": log_loss(y_val, p_val),
                }
            )
    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["val_brier", "size", "decay"], ascending=[True, True, False], kind="mergesort"
    ).reset_index(drop=True)
    return {"table": table, "best": table.iloc[0]}


def refit_network(train_raw, size, decay, n_starts, maxit: int = 400):
    spec = predictor_center_scale(train_raw)
    train = apply_center_scale(train_raw, spec)
    fits = []
    for s in range(1, int(n_starts) + 1):
        fits.append(
            fit_nnet_once(
                train,
                size=int(size),
                decay=float(decay),
                seed=20000 + int(s),
                maxit=maxit,
            )
        )
    criteria = np.array([f.value for f in fits], dtype=float)
    best = int(np.argmin(criteria))
    return {
        "fit": fits[best],
        "spec": spec,
        "train_scaled": train,
        "start_kept": best + 1,
        "criteria": criteria,
    }
