"""Fit a single-hidden-layer network for churn.

Size and weight decay are chosen on a validation slice of the training data.
The test set is not used until the scores are saved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from _bootstrap import load_script
from compare_methods.prediction_io import churn_split_info, save_test_predictions
from neural_network.nn_lib import (
    apply_center_scale,
    as_churn_factor,
    nnet_probability,
    refit_network,
    select_network,
)

prep = load_script("01_prepare_data.py")
telco = prep.telco
telco_train = prep.telco_train
telco_test = prep.telco_test
test_id = prep.test_id

nn_train = as_churn_factor(telco_train)
nn_test = as_churn_factor(telco_test)

rng = np.random.default_rng(2027)
val_n = int(np.floor(0.20 * len(nn_train)))
nn_val_id = np.sort(rng.choice(len(nn_train), size=val_n, replace=False))
fit_mask = np.ones(len(nn_train), dtype=bool)
fit_mask[nn_val_id] = False
nn_fit_slice = nn_train.loc[fit_mask].reset_index(drop=True)
nn_val_slice = nn_train.loc[~fit_mask].reset_index(drop=True)

nn_sizes = [0, 2, 5, 10]
nn_decays = [0.05, 0.5, 2]
nn_maxit = 400
nn_tune_starts = 3
nn_final_starts = 5

print(
    f"Network tuning: {len(nn_fit_slice)} fitting rows, "
    f"{len(nn_val_slice)} validation rows. Test set is held out ({len(nn_test)} rows)."
)

nn_sel = select_network(
    train_raw=nn_fit_slice,
    val_raw=nn_val_slice,
    sizes=nn_sizes,
    decays=nn_decays,
    n_starts=nn_tune_starts,
    maxit=nn_maxit,
)
nn_selection = nn_sel["table"]
nn_benchmark = nn_selection.iloc[0]
nn_hidden = nn_selection[nn_selection["size"] > 0]
if nn_hidden.empty:
    raise RuntimeError("The tuning grid has no hidden-layer network.")
nn_chosen = nn_hidden.iloc[0]
print(nn_selection.to_string(index=False))
print(
    f"Best row on the grid (may have no hidden layer): size = {int(nn_benchmark['size'])}, "
    f"decay = {nn_benchmark['decay']}, validation Brier = {nn_benchmark['val_brier']:.4f} "
    f"(SE {nn_benchmark['val_brier_se']:.4f})."
)
print(
    f"Network taken forward: size = {int(nn_chosen['size'])}, decay = {nn_chosen['decay']}, "
    f"validation Brier = {nn_chosen['val_brier']:.4f} (SE {nn_chosen['val_brier_se']:.4f})."
)

nn_refit = refit_network(
    train_raw=nn_train,
    size=int(nn_chosen["size"]),
    decay=float(nn_chosen["decay"]),
    n_starts=nn_final_starts,
    maxit=nn_maxit,
)
nn_fit = nn_refit["fit"]
nn_spec = nn_refit["spec"]
nn_train_scaled = nn_refit["train_scaled"]
nn_test_scaled = apply_center_scale(nn_test, nn_spec)
print(
    "Final starts (training criterion, lower is better): "
    + ", ".join(f"{v:.1f}" for v in nn_refit["criteria"])
    + f" | kept start {nn_refit['start_kept']} | converged = {nn_fit.convergence == 0}"
)
print(
    f"Inputs {nn_fit.n[0]}, hidden {nn_fit.n[1]}, output {nn_fit.n[2]}, weights {len(nn_fit.wts)}"
)

nn_train_p = nnet_probability(nn_fit, nn_train_scaled)
nn_test_p = nnet_probability(nn_fit, nn_test_scaled)
nn_y_train = telco_train["Churn"].to_numpy(dtype=int)
nn_y_test = telco_test["Churn"].to_numpy(dtype=int)

save_test_predictions(
    method_id="03_neural_network",
    method_label="Neural network",
    y=nn_y_test,
    p=nn_test_p,
    test_row=test_id,
    split=churn_split_info(telco, telco_train),
    detail=f"nnet, {int(nn_chosen['size'])} hidden units, decay {nn_chosen['decay']:g}",
)
