"""Refit the linear probability model and the logistic regression and store test scores."""

from __future__ import annotations

import sys
from pathlib import Path

import statsmodels.formula.api as smf

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from _bootstrap import load_script
from compare_methods.prediction_io import churn_split_info, save_test_predictions

prep = load_script("01_prepare_data.py")
lpm = smf.ols(prep.churn_formula, data=prep.telco_train).fit()
logit_mod = smf.logit(prep.churn_formula, data=prep.telco_train).fit(disp=False)
y_test = prep.telco_test["Churn"].to_numpy()
split_info = churn_split_info(prep.telco, prep.telco_train)
save_test_predictions(
    method_id="01_linear_probability",
    method_label="Linear probability",
    y=y_test,
    p=lpm.predict(prep.telco_test),
    test_row=prep.test_id,
    split=split_info,
    detail="OLS linear probability model",
)
save_test_predictions(
    method_id="02_logistic",
    method_label="Logistic regression",
    y=y_test,
    p=logit_mod.predict(prep.telco_test),
    test_row=prep.test_id,
    split=split_info,
    detail="Binomial GLM, logit link",
)
