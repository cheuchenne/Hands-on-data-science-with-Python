"""Prepare the IBM Telco customer churn data for linear and logistic models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from paths import DATA_PATH

CAT_REFS = {
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "No",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
}

INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def _as_category(series: pd.Series, reference: str | None = None) -> pd.Categorical:
    cats = list(pd.Index(series.astype(str).unique()))
    if reference is not None and reference in cats:
        cats = [reference] + [c for c in cats if c != reference]
    return pd.Categorical(series.astype(str), categories=cats)


def prepare() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, int, np.ndarray]:
    telco_raw = pd.read_csv(DATA_PATH, na_values=["", " ", "NA"])
    n_blank_total = int(telco_raw["TotalCharges"].isna().sum())
    telco_raw["TotalCharges"] = telco_raw["TotalCharges"].fillna(0)

    telco_raw["MultipleLines"] = np.where(
        telco_raw["MultipleLines"] == "No phone service",
        "No",
        telco_raw["MultipleLines"],
    )
    for col in INTERNET_ADDONS:
        telco_raw[col] = np.where(
            telco_raw[col] == "No internet service",
            "No",
            telco_raw[col],
        )

    telco = telco_raw.copy()
    telco["Churn"] = (telco["Churn"] == "Yes").astype(int)
    telco["SeniorCitizen"] = np.where(telco["SeniorCitizen"] == 1, "Yes", "No")
    telco = telco.drop(columns=["customerID"])

    object_cols = telco.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        telco[col] = _as_category(telco[col], CAT_REFS.get(col))

    assert not telco.isna().any().any()
    assert set(telco["Churn"].unique()) <= {0, 1}

    rng = np.random.default_rng(2026)
    n = len(telco)
    chosen = rng.choice(n, size=int(np.floor(0.30 * n)), replace=False)
    test_mask = np.zeros(n, dtype=bool)
    test_mask[chosen] = True
    # Row order of telco_test follows the original frame, so test_id is sorted.
    test_positions = np.flatnonzero(test_mask).astype(int)
    telco_train = telco.loc[~test_mask].reset_index(drop=True)
    telco_test = telco.loc[test_mask].reset_index(drop=True)

    rhs = " + ".join(c for c in telco.columns if c != "Churn")
    formula = f"Churn ~ {rhs}"
    return telco, telco_train, telco_test, formula, n_blank_total, test_positions


telco, telco_train, telco_test, churn_formula, n_blank_total, test_id = prepare()

if __name__ == "__main__":
    print(
        f"Prepared {len(telco)} rows; {n_blank_total} TotalCharges values set to 0; "
        f"train n = {len(telco_train)}, test n = {len(telco_test)}."
    )
    print("Formula:", churn_formula)
