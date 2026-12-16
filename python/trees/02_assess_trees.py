"""Train/test scores and figures for the tree methods."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from metrics import brier_score, log_loss
from paths import FIGURES, ensure_figures
from trees.tree_lib import (
    as_churn_numeric,
    gbm_probability,
    importance,
    rpart_probability,
    vote_share_at,
)

if "01_fit_trees" in sys.modules:
    fit = sys.modules["01_fit_trees"]
else:
    from _bootstrap import load_script

    fit = load_script("trees/01_fit_trees.py")

ensure_figures()
TREE_COLOURS = {
    "Classification tree": "#e7298a",
    "Bagging": "#66a61e",
    "Random forest": "#7570b3",
    "Boosting": "#e6ab02",
    "Logistic regression": "#018571",
}


def emit(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    try:
        from IPython.display import display

        display(fig)
    except Exception:
        pass
    plt.close(fig)


print(fit.tree_fit)


def draw_tree(tree):
    # Simple top-down layout of a small pruned tree.
    positions = {}
    labels = {}

    def walk(node, depth, x0, x1):
        x = 0.5 * (x0 + x1)
        positions[node] = (x, -depth)
        tot = tree.value[node].sum()
        p = 0.0 if tot <= 0 else tree.value[node, 1] / tot
        n_here = int(tree.n_node[node])
        if tree._is_leaf(node):
            labels[node] = f"leaf\nn={n_here}\n{p:.2f}"
            return
        label = tree.labels[int(tree.feature[node])]
        short = label if len(label) < 28 else label[:25] + "..."
        labels[node] = f"{short}\nn={n_here}"
        walk(int(tree.left[node]), depth + 1, x0, x)
        walk(int(tree.right[node]), depth + 1, x, x1)

    walk(0, 0, 0, 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    for node, (x, y) in positions.items():
        if not tree._is_leaf(node):
            for child in (int(tree.left[node]), int(tree.right[node])):
                xc, yc = positions[child]
                ax.plot([x, xc], [y, yc], color="0.6", lw=0.8)
    for node, (x, y) in positions.items():
        ax.text(
            x, y, labels[node], ha="center", va="center", fontsize=7,
            bbox=dict(boxstyle="round", facecolor="#f7f7f7", edgecolor="0.4"),
        )
    ax.set_axis_off()
    ax.set_title("Pruned classification tree on the training rows")
    return fig


fig = draw_tree(fit.tree_fit)
emit(fig, "tree_pruned.png")

fig, ax = plt.subplots()
ax.plot(fit.tree_selection_plot["n_leaf"], fit.tree_selection_plot["val_brier"], marker="o")
ax.scatter([fit.tree_chosen["n_leaf"]], [fit.tree_chosen["val_brier"]], s=160, facecolors="none", edgecolors="0.1")
ax.set_xlabel("Number of leaves")
ax.set_ylabel(r"$B_{val}$")
ax.set_title("Validation Brier along the cost-complexity path")
emit(fig, "tree_cp_brier.png")

fig, ax = plt.subplots()
ax.plot(fit.bag_path_plot["M"], fit.bag_path_plot["oob_brier"], color=TREE_COLOURS["Bagging"])
ax.scatter([fit.bag_chosen["M"]], [fit.bag_chosen["oob_brier"]], s=160, facecolors="none", edgecolors="0.1")
ax.set_xlabel("Number of trees M")
ax.set_ylabel(r"$B_{oob}$")
ax.set_title("Bagging: out-of-bag Brier of the vote share")
emit(fig, "bagging_brier_path.png")

fig, ax = plt.subplots()
for mtry, part in fit.rf_path_plot.groupby("mtry"):
    ax.plot(part["M"], part["oob_brier"], label=str(int(mtry)))
ax.scatter([fit.rf_chosen["M"]], [fit.rf_chosen["oob_brier"]], s=160, facecolors="none", edgecolors="0.1")
ax.set_xlabel("Number of trees M")
ax.set_ylabel(r"$B_{oob}$")
ax.set_title("Random forest: out-of-bag Brier of the vote share")
ax.legend(title=r"$m_{try}$", frameon=False)
emit(fig, "rf_brier_path.png")

fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
for ax, (depth, part) in zip(axes, fit.boost_path_plot.groupby("depth")):
    for shrink, sub in part.groupby("shrinkage"):
        ax.plot(sub["M"], sub["val_brier"], label=str(shrink))
    ax.set_title(f"depth = {int(depth)}")
    ax.set_xlabel("M")
axes[0].set_ylabel(r"$B_{val}$")
if int(fit.boost_chosen["depth"]) in set(fit.boost_path_plot["depth"]):
    axes[int(fit.boost_chosen["depth"]) - 1].scatter(
        [fit.boost_chosen["M"]], [fit.boost_chosen["val_brier"]], s=140, facecolors="none", edgecolors="0.1"
    )
axes[-1].legend(title="Shrinkage", frameon=False, fontsize=8)
fig.suptitle("Boosting: validation Brier")
emit(fig, "boosting_brier_path.png")


def gini_bar(imp, method):
    d = imp[["MeanDecreaseGini"]].copy()
    d["covariate"] = d.index
    d = d.sort_values("MeanDecreaseGini")
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(d["covariate"], d["MeanDecreaseGini"], color=TREE_COLOURS[method], label=method)
    ax.set_xlabel(r"$Gini_j$")
    ax.set_title(f"Gini decrease: {method}")
    ax.legend(frameon=False)
    return fig


emit(gini_bar(importance(fit.bag_fit), "Bagging"), "bagging_gini_importance.png")
rf_imp = importance(fit.rf_fit, scale=False)
emit(gini_bar(rf_imp, "Random forest"), "rf_gini_importance.png")
perm = rf_imp[["MeanDecreaseAccuracy"]].copy()
perm["covariate"] = perm.index
perm = perm.sort_values("MeanDecreaseAccuracy")
fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.barh(perm["covariate"], perm["MeanDecreaseAccuracy"], color=TREE_COLOURS["Random forest"], label="Random forest")
ax.set_xlabel(r"$I_j$")
ax.set_title("Permutation importance: Random forest")
ax.legend(frameon=False)
emit(fig, "rf_importance.png")


def calibration(y, p, n_bins=10):
    breaks = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(breaks) < 3:
        breaks = np.linspace(np.min(p), np.max(p), 5)
    bins = pd.cut(p, bins=breaks, include_lowest=True)
    return (
        pd.DataFrame({"y": y, "p": p, "bin": bins})
        .groupby("bin", observed=True)
        .agg(mean_pred=("p", "mean"), mean_obs=("y", "mean"))
        .reset_index(drop=True)
    )


fig, ax = plt.subplots(figsize=(7.4, 5.2))
ax.plot([0, 1], [0, 1], linestyle="--", color="0.5")
for name, p in (
    ("Classification tree", fit.tree_test_p),
    ("Bagging", fit.bag_test_p),
    ("Random forest", fit.rf_test_p),
    ("Boosting", fit.boost_test_p),
):
    cal = calibration(fit.y_test, p)
    ax.plot(cal["mean_pred"], cal["mean_obs"], color=TREE_COLOURS[name], label=name)
    ax.scatter(cal["mean_pred"], cal["mean_obs"], color=TREE_COLOURS[name], s=18)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Mean predicted probability in the bin")
ax.set_ylabel("Observed churn rate")
ax.set_title("Calibration on the test set")
ax.legend(frameon=False)
emit(fig, "tree_calibration_test.png")

train = fit.telco_train
base = train.iloc[[0]].copy()
for col in train.columns:
    if col == "Churn":
        continue
    if pd.api.types.is_numeric_dtype(train[col]) and not isinstance(train[col].dtype, pd.CategoricalDtype):
        base[col] = train[col].median()
    else:
        base[col] = train[col].astype(str).mode().iloc[0]
rows = []
for contract in ("Month-to-month", "Two year"):
    for tenure in range(0, 73):
        row = base.iloc[0].copy()
        row["Contract"] = contract
        row["tenure"] = tenure
        row["TotalCharges"] = tenure * float(row["MonthlyCharges"])
        rows.append(row)
prof = pd.DataFrame(rows)
for col in train.columns:
    if isinstance(train[col].dtype, pd.CategoricalDtype):
        prof[col] = pd.Categorical(prof[col].astype(str), categories=train[col].cat.categories)
prof_fac = prof.copy()
prof_fac["Churn"] = pd.Categorical(["No"] * len(prof), categories=["No", "Yes"])
prof["Classification tree"] = rpart_probability(fit.tree_fit, prof_fac)
prof["Bagging"] = vote_share_at(fit.bag_fit, prof_fac, int(fit.bag_chosen["M"]))
prof["Random forest"] = vote_share_at(fit.rf_fit, prof_fac, int(fit.rf_chosen["M"]))
prof["Boosting"] = gbm_probability(fit.boost_fit, as_churn_numeric(prof_fac), int(fit.boost_chosen["M"]))
logit_mod = smf.logit(fit.prep.churn_formula, data=train).fit(disp=False)
prof["Logistic regression"] = logit_mod.predict(prof)
fig, ax = plt.subplots(figsize=(8, 4.8))
for contract, style in (("Month-to-month", "-"), ("Two year", "--")):
    part = prof[prof["Contract"].astype(str) == contract]
    for model, colour in TREE_COLOURS.items():
        ax.plot(part["tenure"], part[model], color=colour, linestyle=style, lw=1, label=f"{model}, {contract}")
ax.axhline(0, color="0.5", linestyle=":")
ax.axhline(1, color="0.5", linestyle=":")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Predicted P(churn = 1)")
ax.set_title("Profile at a fixed training row")
ax.legend(fontsize=7, frameon=False, ncol=2)
emit(fig, "tree_profile_contract_tenure.png")


def brier_defined(y, p):
    ok = ~np.isnan(p)
    return brier_score(np.asarray(y)[ok], np.asarray(p)[ok])


tree_holdout = pd.DataFrame(
    {
        "method": ["Classification tree", "Bagging", "Random forest", "Boosting"],
        "train_brier": [
            brier_score(fit.y_train, fit.tree_train_p),
            brier_score(fit.y_train, fit.bag_train_p),
            brier_score(fit.y_train, fit.rf_train_p),
            brier_score(fit.y_train, fit.boost_train_p),
        ],
        "oob_brier": [
            np.nan,
            brier_defined(fit.y_train, fit.bag_oob_p),
            brier_defined(fit.y_train, fit.rf_oob_p),
            np.nan,
        ],
        "test_brier": [
            brier_score(fit.y_test, fit.tree_test_p),
            brier_score(fit.y_test, fit.bag_test_p),
            brier_score(fit.y_test, fit.rf_test_p),
            brier_score(fit.y_test, fit.boost_test_p),
        ],
        "test_log_loss": [
            log_loss(fit.y_test, fit.tree_test_p),
            log_loss(fit.y_test, fit.bag_test_p),
            log_loss(fit.y_test, fit.rf_test_p),
            log_loss(fit.y_test, fit.boost_test_p),
        ],
    }
)
print(tree_holdout.to_string(index=False))


def confusion_at(y, p, threshold):
    y = np.asarray(y)
    yhat = (np.asarray(p) >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (yhat == 1)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    n_rows = len(y)
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / n_rows,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
    }


train_prevalence = float(np.mean(fit.y_train))
rows = []
for threshold in (0.5, train_prevalence):
    for method, p in (
        ("Classification tree", fit.tree_test_p),
        ("Bagging", fit.bag_test_p),
        ("Random forest", fit.rf_test_p),
        ("Boosting", fit.boost_test_p),
    ):
        rows.append({"method": method, **confusion_at(fit.y_test, p, threshold)})
tree_confusion = pd.DataFrame(rows)
print(tree_confusion.to_string(index=False))
