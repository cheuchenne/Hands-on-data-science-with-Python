"""Classification tree, bagging, random forest, and gradient boosting.

The tree and the boosting triple are chosen on a validation slice.
Bagging and the random forest are grown on all training rows; their number
of trees, and mtry, are chosen by the out-of-bag Brier score.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from _bootstrap import load_script
from compare_methods.prediction_io import churn_split_info, save_test_predictions
from metrics import brier_score, brier_se
from trees.tree_lib import (
    as_churn_factor,
    as_churn_numeric,
    brier_along_oob,
    brier_se_defined,
    cost_complexity_table,
    gbm,
    gbm_probability,
    oob_vote_share_path,
    randomForest,
    rpart,
    rpart_probability,
    vote_share_at,
)

prep = load_script("01_prepare_data.py")
telco = prep.telco
telco_train = prep.telco_train
telco_test = prep.telco_test
test_id = prep.test_id

train_fac = as_churn_factor(telco_train)
test_fac = as_churn_factor(telco_test)
p_cov = train_fac.shape[1] - 1

rng = np.random.default_rng(2027)
val_n = int(np.floor(0.20 * len(train_fac)))
tree_val_id = np.sort(rng.choice(len(train_fac), size=val_n, replace=False))
fit_mask = np.ones(len(train_fac), dtype=bool)
fit_mask[tree_val_id] = False
fit_fac = train_fac.loc[fit_mask].reset_index(drop=True)
val_fac = train_fac.loc[~fit_mask].reset_index(drop=True)
y_fit = telco_train["Churn"].to_numpy(dtype=int)[fit_mask]
y_val = telco_train["Churn"].to_numpy(dtype=int)[~fit_mask]
y_train = telco_train["Churn"].to_numpy(dtype=int)
y_test = telco_test["Churn"].to_numpy(dtype=int)

print(
    f"Tree tuning: {len(fit_fac)} fitting rows, {len(val_fac)} validation rows, "
    f"{p_cov} covariates. Test set is held out ({len(test_fac)} rows)."
)

tree_cp_floor = 0.001
tree_grid = cost_complexity_table(fit_fac, cp_floor=tree_cp_floor)
rows = []
for tree in tree_grid:
    p_val = rpart_probability(tree, val_fac)
    rows.append(
        {
            "cp": tree.cp_floor,
            "nsplit": tree.n_leaves() - 1,
            "n_leaf": tree.n_leaves(),
            "val_brier": brier_score(y_val, p_val),
            "val_brier_se": brier_se(y_val, p_val),
        }
    )
tree_selection = pd.DataFrame(rows).sort_values(
    ["val_brier", "cp"], ascending=[True, False], kind="mergesort"
).reset_index(drop=True)
tree_chosen = tree_selection.iloc[0]

print("Bagging: 500 trees", flush=True)
bag_ntree = 500
bag_fit = randomForest(
    train_fac,
    ntree=bag_ntree,
    mtry=p_cov,
    replace=True,
    sampsize=len(train_fac),
    keep_inbag=True,
    importance=False,
    seed=31000,
)
bag_oob_path = oob_vote_share_path(bag_fit, train_fac)
bag_path = pd.DataFrame(
    {"M": np.arange(1, bag_ntree + 1), "mtry": p_cov, "oob_brier": brier_along_oob(bag_oob_path, y_train)}
)
bag_path = bag_path.sort_values(["oob_brier", "M"], kind="mergesort").reset_index(drop=True)
bag_chosen = bag_path.iloc[0].copy()
bag_chosen["oob_brier_se"] = brier_se_defined(y_train, bag_oob_path[:, int(bag_chosen["M"]) - 1])
bag_oob_p = bag_oob_path[:, int(bag_chosen["M"]) - 1]
bag_train_p = vote_share_at(bag_fit, train_fac, int(bag_chosen["M"]))
bag_test_p = vote_share_at(bag_fit, test_fac, int(bag_chosen["M"]))

rf_mtry_grid = [2, 4, 6, 8, 12]
rf_ntree = 500
rf_path_list = []
rf_oob_by_mtry = {}
rf_fit_by_mtry = {}
for mtry in rf_mtry_grid:
    print(f"Forest tuning mtry = {mtry}, ntree = {rf_ntree}", flush=True)
    fit_m = randomForest(
        train_fac,
        ntree=rf_ntree,
        mtry=mtry,
        replace=True,
        sampsize=len(train_fac),
        keep_inbag=True,
        importance=True,
        seed=32000 + mtry,
    )
    oob_path = oob_vote_share_path(fit_m, train_fac)
    rf_oob_by_mtry[mtry] = oob_path
    rf_fit_by_mtry[mtry] = fit_m
    rf_path_list.append(
        pd.DataFrame(
            {
                "M": np.arange(1, rf_ntree + 1),
                "mtry": mtry,
                "oob_brier": brier_along_oob(oob_path, y_train),
            }
        )
    )
rf_path = pd.concat(rf_path_list, ignore_index=True)
rf_ranked = rf_path.sort_values(["oob_brier", "M", "mtry"], kind="mergesort").reset_index(drop=True)
rf_chosen = rf_ranked.iloc[0].copy()
rf_fit = rf_fit_by_mtry[int(rf_chosen["mtry"])]
rf_oob_p = rf_oob_by_mtry[int(rf_chosen["mtry"])][:, int(rf_chosen["M"]) - 1]
rf_chosen["oob_brier_se"] = brier_se_defined(y_train, rf_oob_p)
rf_train_p = vote_share_at(rf_fit, train_fac, int(rf_chosen["M"]))
rf_test_p = vote_share_at(rf_fit, test_fac, int(rf_chosen["M"]))
rf_fit_by_mtry = None

boost_depths = [1, 2, 3]
boost_shrinkages = [0.01, 0.05, 0.1]
boost_ntree = 1000
boost_M_grid = list(range(25, boost_ntree + 1, 25))
boost_bag_fraction = 0.5
boost_min_node = 10
fit_num = as_churn_numeric(fit_fac)
val_num = as_churn_numeric(val_fac)
boost_rows = []
for depth in boost_depths:
    for shrinkage in boost_shrinkages:
        seed = 33000 + 100 * depth + int(round(1000 * shrinkage))
        print(f"Boosting tuning depth = {depth}, shrinkage = {shrinkage}, n.trees = {boost_ntree}", flush=True)
        fit_b = gbm(
            fit_num,
            n_trees=boost_ntree,
            interaction_depth=depth,
            shrinkage=shrinkage,
            bag_fraction=boost_bag_fraction,
            n_minobsinnode=boost_min_node,
            seed=seed,
            m_grid=boost_M_grid,
            monitor=val_num,
        )
        for m in boost_M_grid:
            boost_rows.append(
                {
                    "M": m,
                    "depth": depth,
                    "shrinkage": shrinkage,
                    "val_brier": brier_score(y_val, fit_b.monitor_p[m]),
                    "val_p": fit_b.monitor_p[m],
                }
            )
boost_path = pd.DataFrame([{k: r[k] for k in ("M", "depth", "shrinkage", "val_brier")} for r in boost_rows])
boost_ranked = boost_path.sort_values(
    ["val_brier", "M", "depth", "shrinkage"], kind="mergesort"
).reset_index(drop=True)
boost_chosen = boost_ranked.iloc[0].copy()
chosen_p = next(
    r["val_p"]
    for r in boost_rows
    if r["M"] == boost_chosen["M"]
    and r["depth"] == boost_chosen["depth"]
    and r["shrinkage"] == boost_chosen["shrinkage"]
)
boost_chosen["val_brier_se"] = brier_se(y_val, chosen_p)

print(
    f"Chosen tree cp = {tree_chosen['cp']:.4g}, leaves = {int(tree_chosen['n_leaf'])}, "
    f"validation Brier = {tree_chosen['val_brier']:.4f}"
)
print(f"Chosen bagging M = {int(bag_chosen['M'])}, OOB Brier = {bag_chosen['oob_brier']:.4f}")
print(
    f"Chosen forest mtry = {int(rf_chosen['mtry'])}, M = {int(rf_chosen['M'])}, "
    f"OOB Brier = {rf_chosen['oob_brier']:.4f}"
)
print(
    f"Chosen boosting depth = {int(boost_chosen['depth'])}, shrinkage = {boost_chosen['shrinkage']}, "
    f"M = {int(boost_chosen['M'])}, validation Brier = {boost_chosen['val_brier']:.4f}"
)

tree_fit = rpart(train_fac, cp=float(tree_chosen["cp"]), xval=0)
tree_train_p = rpart_probability(tree_fit, train_fac)
tree_test_p = rpart_probability(tree_fit, test_fac)

train_num = as_churn_numeric(train_fac)
test_num = as_churn_numeric(test_fac)
print("Refit boosting on the training rows", flush=True)
boost_fit = gbm(
    train_num,
    n_trees=int(boost_chosen["M"]),
    interaction_depth=int(boost_chosen["depth"]),
    shrinkage=float(boost_chosen["shrinkage"]),
    bag_fraction=boost_bag_fraction,
    n_minobsinnode=boost_min_node,
    seed=43000,
)
boost_train_p = gbm_probability(boost_fit, train_num, int(boost_chosen["M"]))
boost_test_p = gbm_probability(boost_fit, test_num, int(boost_chosen["M"]))

split_info = churn_split_info(telco, telco_train)
save_test_predictions(
    method_id="04_classification_tree",
    method_label="Classification tree",
    y=y_test,
    p=tree_test_p,
    test_row=test_id,
    split=split_info,
    detail=f"rpart class, cp {tree_chosen['cp']:.4g}, {tree_fit.n_leaves()} leaves",
)
save_test_predictions(
    method_id="05_bagging",
    method_label="Bagging",
    y=y_test,
    p=bag_test_p,
    test_row=test_id,
    split=split_info,
    detail=f"randomForest mtry {p_cov}, {int(bag_chosen['M'])} trees, vote share",
)
save_test_predictions(
    method_id="06_random_forest",
    method_label="Random forest",
    y=y_test,
    p=rf_test_p,
    test_row=test_id,
    split=split_info,
    detail=f"randomForest mtry {int(rf_chosen['mtry'])}, {int(rf_chosen['M'])} trees, vote share",
)
save_test_predictions(
    method_id="07_boosting",
    method_label="Boosting",
    y=y_test,
    p=boost_test_p,
    test_row=test_id,
    split=split_info,
    detail=(
        f"gbm bernoulli, depth {int(boost_chosen['depth'])}, "
        f"shrinkage {boost_chosen['shrinkage']:g}, {int(boost_chosen['M'])} trees"
    ),
)

bag_path_plot = bag_path.sort_values("M").reset_index(drop=True)
rf_path_plot = rf_path.sort_values(["mtry", "M"]).reset_index(drop=True)
boost_path_plot = boost_path.sort_values(["depth", "shrinkage", "M"]).reset_index(drop=True)
tree_selection_plot = tree_selection.sort_values("cp", ascending=False).reset_index(drop=True)

print("Cost-complexity path on the validation slice:")
print(tree_selection_plot.to_string(index=False))
print("Bagging out-of-bag Brier at M = 1, 50, 100, 250, 500:")
print(bag_path_plot[bag_path_plot["M"].isin([1, 50, 100, 250, 500])].to_string(index=False))
rf_best_by_mtry = (
    rf_path.sort_values(["oob_brier", "M"], kind="mergesort").groupby("mtry", as_index=False).head(1)
)
print("Best M inside each mtry, by out-of-bag Brier:")
print(rf_best_by_mtry.to_string(index=False))
boost_best_by_pair = (
    boost_path.sort_values(["val_brier", "M"], kind="mergesort")
    .groupby(["depth", "shrinkage"], as_index=False)
    .head(1)
)
print("Best M inside each (depth, shrinkage):")
print(boost_best_by_pair.to_string(index=False))
