"""Test-set figures for the fitted network. Run after 01_fit_network.py."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import auc, roc_curve

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from metrics import brier_score, log_loss
from neural_network.nn_lib import apply_center_scale, as_churn_factor, nnet_probability
from paths import FIGURES, ensure_figures

if "01_fit_network" in sys.modules:
    fit = sys.modules["01_fit_network"]
else:
    from _bootstrap import load_script

    fit = load_script("neural_network/01_fit_network.py")

ensure_figures()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def emit(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    try:
        from IPython.display import display

        display(fig)
    except Exception:
        pass
    plt.close(fig)


def confusion_at(y, p, threshold=0.5):
    y = np.asarray(y)
    p = np.asarray(p)
    yhat = (p >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (yhat == 1)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    n = len(y)
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / n,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
    }


def roc_auc(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(auc(fpr, tpr)), fpr, tpr


nn_y_train = fit.nn_y_train
nn_y_test = fit.nn_y_test
nn_train_p = fit.nn_train_p
nn_test_p = fit.nn_test_p
train_auc, _, _ = roc_auc(nn_y_train, nn_train_p)
test_auc, fpr, tpr = roc_auc(nn_y_test, nn_test_p)
nn_holdout = pd.DataFrame(
    {
        "metric": ["Brier", "Log loss", "AUC"],
        "train": [brier_score(nn_y_train, nn_train_p), log_loss(nn_y_train, nn_train_p), train_auc],
        "test": [brier_score(nn_y_test, nn_test_p), log_loss(nn_y_test, nn_test_p), test_auc],
    }
)
print(nn_holdout.to_string(index=False))
thr_rate = float(np.mean(fit.telco_train["Churn"]))
nn_confusion = pd.DataFrame(
    [
        {"cut": "0.5", **confusion_at(nn_y_test, nn_test_p, 0.5)},
        {"cut": "training prevalence", **confusion_at(nn_y_test, nn_test_p, thr_rate)},
    ]
)
print(nn_confusion.to_string(index=False))
print(
    f"Test predictions outside [0, 1]: {int(np.sum((nn_test_p < 0) | (nn_test_p > 1)))}. "
    f"Range: {nn_test_p.min():.4f} to {nn_test_p.max():.4f}."
)
print(f"Always predicting 'stay' on the test set has accuracy {np.mean(nn_y_test == 0):.3f}.")

sel = fit.nn_selection.copy()
fig, ax = plt.subplots(figsize=(7.5, 4.6))
colours = {0.05: "#fdb863", 0.5: "#e66101", 2.0: "#5e3c99"}
for decay, part in sel.groupby("decay"):
    ax.plot(part["size"], part["val_brier"], marker="o", color=colours.get(float(decay), "grey"), label=str(decay))
chosen = sel[(sel["size"] == fit.nn_chosen["size"]) & (sel["decay"] == fit.nn_chosen["decay"])]
ax.scatter(chosen["size"], chosen["val_brier"], s=160, facecolors="none", edgecolors="0.1", linewidths=1.5, zorder=3)
ax.set_xlabel("Hidden units (0 = skip-layer logistic)")
ax.set_ylabel("Validation Brier score")
ax.set_title("Validation Brier by hidden-layer size and weight decay")
ax.legend(title="Weight decay", frameon=False)
emit(fig, "nn_selection_brier.png")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(nn_test_p, bins=40, color="#d95f02", edgecolor="white")
ax.axvline(0, color="0.2", linestyle="--")
ax.axvline(1, color="0.2", linestyle="--")
ax.set_xlim(0, 1)
ax.set_xlabel("Predicted P(churn = 1)")
ax.set_ylabel("Customers (test set)")
ax.set_title("Neural network scores stay inside (0, 1)")
emit(fig, "nn_test_histogram.png")

fig, ax = plt.subplots(figsize=(6.2, 5.4))
ax.plot([0, 1], [0, 1], linestyle="--", color="0.5")
ax.plot(fpr, tpr, color="#d95f02", lw=2)
ax.set_aspect("equal")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_title(f"Test ROC for the network (AUC = {test_auc:.3f})")
emit(fig, "nn_roc_test.png")

qs = np.quantile(nn_test_p, np.linspace(0, 1, 11))
breaks = np.unique(qs)
bins = pd.cut(nn_test_p, bins=breaks, include_lowest=True)
cal = pd.DataFrame({"y": nn_y_test, "p": nn_test_p, "bin": bins}).groupby("bin", observed=True).agg(
    mean_pred=("p", "mean"), mean_obs=("y", "mean")
)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.plot([0, 1], [0, 1], linestyle="--", color="0.5")
ax.plot(cal["mean_pred"], cal["mean_obs"], color="#d95f02")
ax.scatter(cal["mean_pred"], cal["mean_obs"], color="#d95f02")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Mean predicted P(churn)")
ax.set_ylabel("Observed churn rate")
ax.set_title("Calibration of the network on the test set")
emit(fig, "nn_calibration_test.png")

train = fit.telco_train
base = train.iloc[[0]].copy()
for col in train.columns:
    if col == "Churn":
        continue
    if pd.api.types.is_numeric_dtype(train[col]) and not isinstance(train[col].dtype, pd.CategoricalDtype):
        base[col] = train[col].median()
    else:
        mode = train[col].astype(str).mode().iloc[0]
        base[col] = mode
rows = []
for contract in ("Month-to-month", "Two year"):
    for tenure in range(0, 73):
        row = base.iloc[0].copy()
        row["Contract"] = contract
        row["tenure"] = tenure
        row["TotalCharges"] = tenure * float(row["MonthlyCharges"])
        rows.append(row)
nn_prof = pd.DataFrame(rows)
for col in train.columns:
    if isinstance(train[col].dtype, pd.CategoricalDtype):
        nn_prof[col] = pd.Categorical(nn_prof[col].astype(str), categories=train[col].cat.categories)
nn_prof_scaled = apply_center_scale(as_churn_factor(nn_prof), fit.nn_spec)
nn_prof["Neural network"] = nnet_probability(fit.nn_fit, nn_prof_scaled)
formula = fit.prep.churn_formula
lpm = smf.ols(formula, data=train).fit()
logit_mod = smf.logit(formula, data=train).fit(disp=False)
nn_prof["Linear probability"] = lpm.predict(nn_prof)
nn_prof["Logistic regression"] = logit_mod.predict(nn_prof)
fig, ax = plt.subplots(figsize=(8, 4.8))
colours = {"Linear probability": "#7b3294", "Logistic regression": "#018571", "Neural network": "#d95f02"}
for contract, style in (("Month-to-month", "-"), ("Two year", "--")):
    part = nn_prof[nn_prof["Contract"].astype(str) == contract]
    for model, colour in colours.items():
        ax.plot(part["tenure"], part[model], color=colour, linestyle=style, label=f"{model}, {contract}")
ax.axhline(0, color="0.5", linestyle=":")
ax.axhline(1, color="0.5", linestyle=":")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Predicted churn probability")
ax.set_title("Same typical profile, three mean functions")
ax.legend(fontsize=8, frameon=False, ncol=2)
emit(fig, "nn_profile_contract_tenure.png")
