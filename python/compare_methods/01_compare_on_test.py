"""Compare classification methods on one shared test set.

This program does not fit models. It loads every output/test_predictions/*.pkl
file written by save_test_predictions().
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import auc, roc_curve

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from compare_methods.prediction_io import PRED_DIR, load_test_predictions
from metrics import brier_score, log_loss
from paths import FIGURES, ensure_figures

ensure_figures()
PRED_DIR.mkdir(parents=True, exist_ok=True)
methods = load_test_predictions(PRED_DIR)
y_test = np.asarray(methods[0]["y"], dtype=int)
train_prevalence = float(methods[0]["split"]["train_prevalence"])
n_test = len(y_test)
print(
    f"Loaded {len(methods)} method(s) on {n_test} shared test rows "
    f"(split seed {methods[0]['split']['seed']}, training prevalence {train_prevalence:.4f})."
)


def classification_at(y, p, threshold):
    y = np.asarray(y, dtype=int)
    yhat = (np.asarray(p) >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (yhat == 1)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    n = len(y)
    return {
        "accuracy": (tp + tn) / n,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
    }


def auc_delong(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, np.nan, np.nan
    diff = pos[:, None] - neg[None, :]
    v10 = (diff > 0).mean(axis=1) + 0.5 * (diff == 0).mean(axis=1)
    v01 = (diff < 0).mean(axis=0) + 0.5 * (diff == 0).mean(axis=0)
    auc_hat = float(v10.mean())
    var = v10.var(ddof=1) / len(pos) + v01.var(ddof=1) / len(neg)
    se = np.sqrt(max(var, 0))
    z = norm.ppf(0.975)
    return auc_hat, auc_hat - z * se, auc_hat + z * se


rng = np.random.default_rng(2028)
boot_idx = np.column_stack([rng.choice(n_test, size=n_test, replace=True) for _ in range(2000)])


def brier_bootstrap(y, p, idx):
    se = (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2
    return se[idx].mean(axis=0)


rows = []
for obj in methods:
    y = np.asarray(obj["y"], dtype=int)
    p = np.asarray(obj["p"], dtype=float)
    auc_hat, auc_lo, auc_hi = auc_delong(y, p)
    brier_hat = brier_score(y, p)
    brier_boot = brier_bootstrap(y, p, boot_idx)
    lo, hi = np.quantile(brier_boot, [0.025, 0.975])
    at_half = classification_at(y, p, 0.5)
    at_prev = classification_at(y, p, train_prevalence)
    rows.append(
        {
            "method_id": obj["method_id"],
            "method_label": obj["method_label"],
            "detail": obj["detail"],
            "n": len(y),
            "p_min": float(np.min(p)),
            "p_max": float(np.max(p)),
            "n_outside_01": int(np.sum((p < 0) | (p > 1))),
            "mean_p": float(np.mean(p)),
            "brier": brier_hat,
            "brier_ci_low": float(lo),
            "brier_ci_high": float(hi),
            "log_loss": log_loss(y, p),
            "auc": auc_hat,
            "auc_ci_low": auc_lo,
            "auc_ci_high": auc_hi,
            "accuracy_05": at_half["accuracy"],
            "sensitivity_05": at_half["sensitivity"],
            "specificity_05": at_half["specificity"],
            "precision_05": at_half["precision"],
            "accuracy_prevalence": at_prev["accuracy"],
            "sensitivity_prevalence": at_prev["sensitivity"],
            "specificity_prevalence": at_prev["specificity"],
            "precision_prevalence": at_prev["precision"],
        }
    )
comparison_scores = pd.DataFrame(rows)
brier_ref = brier_score(y_test, np.full(n_test, train_prevalence))
log_loss_ref = log_loss(y_test, np.full(n_test, train_prevalence))
comparison_scores["brier_skill"] = 1 - comparison_scores["brier"] / brier_ref
print(
    f"Reference forecast (constant training prevalence) on the test set: "
    f"Brier {brier_ref:.4f}, log loss {log_loss_ref:.4f}. "
    f"Always predicting stay: accuracy {np.mean(y_test == 0):.3f}."
)
print("Log loss clips scores to (1e-6, 1 - 1e-6). n_outside_01 counts scores outside [0, 1] before that clip.")

pair_rows = []
if len(methods) >= 2:
    for i in range(len(methods) - 1):
        for j in range(i + 1, len(methods)):
            se_diff = (methods[i]["p"] - y_test) ** 2 - (methods[j]["p"] - y_test) ** 2
            boot = se_diff[boot_idx].mean(axis=0)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            pair_rows.append(
                {
                    "method_a": methods[i]["method_label"],
                    "method_b": methods[j]["method_label"],
                    "brier_a_minus_b": float(np.mean(se_diff)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                }
            )
comparison_brier_diff = pd.DataFrame(pair_rows)
comparison_classes = comparison_scores[
    [
        "method_label",
        "detail",
        "accuracy_05",
        "sensitivity_05",
        "specificity_05",
        "precision_05",
        "accuracy_prevalence",
        "sensitivity_prevalence",
        "specificity_prevalence",
        "precision_prevalence",
    ]
]
comparison_scores.to_csv(PRED_DIR / "comparison_scores.csv", index=False)
comparison_classes.to_csv(PRED_DIR / "comparison_classes.csv", index=False)
comparison_brier_diff.to_csv(PRED_DIR / "comparison_brier_diff.csv", index=False)
print("Probability scores (test set):")
print(
    comparison_scores[
        [
            "method_label",
            "n_outside_01",
            "brier",
            "brier_ci_low",
            "brier_ci_high",
            "brier_skill",
            "log_loss",
            "auc",
            "auc_ci_low",
            "auc_ci_high",
        ]
    ].to_string(index=False)
)
print("Decisions at 0.5 and at the training prevalence:")
print(comparison_classes.to_string(index=False))
if len(comparison_brier_diff):
    print("Paired Brier difference (A minus B) with a 95% bootstrap interval:")
    print(comparison_brier_diff.to_string(index=False))

method_levels = list(comparison_scores["method_label"])
known = {
    "Linear probability": "#7b3294",
    "Logistic regression": "#018571",
    "Neural network": "#d95f02",
}
extra = ["#e7298a", "#66a61e", "#7570b3", "#e6ab02", "#1b9e77", "#a6761d", "#666666"]
missing = [m for m in method_levels if m not in known]
compare_colours = dict(known)
for i, label in enumerate(missing):
    compare_colours[label] = extra[i % len(extra)]


def emit(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    try:
        from IPython.display import display

        display(fig)
    except Exception:
        pass
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6.8, 5.6))
ax.plot([0, 1], [0, 1], linestyle="--", color="0.5")
for obj in methods:
    fpr, tpr, _ = roc_curve(obj["y"], obj["p"])
    ax.plot(fpr, tpr, color=compare_colours[obj["method_label"]], lw=1.5, label=obj["method_label"])
ax.set_aspect("equal")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_title("ROC curves on the shared test set")
ax.legend(frameon=False, fontsize=8)
emit(fig, "compare_roc_test.png")


def calibration_df(y, p, n_bins=10):
    breaks = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(breaks) < 3:
        breaks = np.linspace(np.min(p), np.max(p), 5)
    bins = pd.cut(p, bins=breaks, include_lowest=True)
    return (
        pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "bin": bins})
        .groupby("bin", observed=True)
        .agg(mean_pred=("p", "mean"), mean_obs=("y", "mean"))
        .reset_index(drop=True)
    )


fig, ax = plt.subplots(figsize=(7.4, 5.4))
ax.plot([0, 1], [0, 1], linestyle="--", color="0.5")
for obj in methods:
    cal = calibration_df(obj["y"], obj["p"])
    ax.plot(cal["mean_pred"], cal["mean_obs"], color=compare_colours[obj["method_label"]], label=obj["method_label"])
    ax.scatter(cal["mean_pred"], cal["mean_obs"], color=compare_colours[obj["method_label"]], s=18)
ax.set_xlabel("Mean predicted value")
ax.set_ylabel("Observed churn rate")
ax.set_title("Calibration on the shared test set")
ax.legend(frameon=False, fontsize=8)
emit(fig, "compare_calibration_test.png")

fig, ax = plt.subplots(figsize=(7.4, 4.2))
plot_df = comparison_scores.iloc[::-1]
ax.axvline(brier_ref, linestyle="--", color="0.4")
ax.errorbar(
    plot_df["brier"],
    plot_df["method_label"],
    xerr=[plot_df["brier"] - plot_df["brier_ci_low"], plot_df["brier_ci_high"] - plot_df["brier"]],
    fmt="o",
    color="0.2",
)
for _, row in plot_df.iterrows():
    ax.scatter(row["brier"], row["method_label"], color=compare_colours[row["method_label"]], zorder=3)
ax.set_xlabel("Brier score on the test set (95% bootstrap interval)")
ax.set_title("Lower Brier is better")
emit(fig, "compare_brier_test.png")

comparison_summary = comparison_scores
