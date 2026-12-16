"""Save and load test-set predictions for one shared churn split.

Every classification method writes one pickle. The comparison program reads
those files and does not refit anything.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PY = Path(__file__).resolve().parents[1]
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from paths import ROOT

PRED_DIR = ROOT / "output" / "test_predictions"
REQUIRED_SPLIT = ("seed", "test_frac", "n_rows", "n_train", "train_prevalence")


def churn_split_info(telco: pd.DataFrame, telco_train: pd.DataFrame) -> dict:
    y = telco_train["Churn"]
    if isinstance(y.dtype, pd.CategoricalDtype) or str(y.dtype) == "object":
        raise ValueError("telco_train['Churn'] must be coded 0/1, not as a category.")
    return {
        "seed": 2026,
        "test_frac": 0.30,
        "n_rows": int(len(telco)),
        "n_train": int(len(telco_train)),
        "train_prevalence": float(np.mean(np.asarray(y, dtype=float))),
    }


def save_test_predictions(
    method_id: str,
    method_label: str,
    y,
    p,
    test_row,
    split: dict,
    detail: str = "",
    directory: Path | None = None,
) -> dict:
    if not str(method_id).replace("_", "").isalnum():
        raise ValueError("method_id must contain only letters, digits, and underscores.")
    y = np.asarray(y, dtype=int).reshape(-1)
    p = np.asarray(p, dtype=float).reshape(-1)
    test_row = np.asarray(test_row, dtype=int).reshape(-1)
    if not (len(y) == len(p) == len(test_row)):
        raise ValueError("y, p, and test_row must have the same length.")
    if len(y) == 0:
        raise ValueError("y is empty.")
    if np.isnan(y).any() or np.isnan(p).any() or np.isnan(test_row.astype(float)).any():
        raise ValueError("y, p, and test_row must not contain NA.")
    if not np.isfinite(p).all():
        raise ValueError("p must be finite.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must be coded 0/1.")
    if len(np.unique(test_row)) != len(test_row):
        raise ValueError("test_row contains duplicate rows.")
    if not isinstance(split, dict) or any(k not in split for k in REQUIRED_SPLIT):
        raise ValueError("split is missing one of: " + ", ".join(REQUIRED_SPLIT) + ".")

    directory = Path(directory) if directory is not None else PRED_DIR
    directory.mkdir(parents=True, exist_ok=True)
    obj = {
        "schema": 1,
        "method_id": str(method_id),
        "method_label": str(method_label),
        "detail": str(detail),
        "y": y,
        "p": p,
        "test_row": test_row,
        "split": {
            "seed": int(split["seed"]),
            "test_frac": float(split["test_frac"]),
            "n_rows": int(split["n_rows"]),
            "n_train": int(split["n_train"]),
            "train_prevalence": float(split["train_prevalence"]),
        },
    }
    path = directory / f"{method_id}.pkl"
    with path.open("wb") as fh:
        pickle.dump(obj, fh)
    print(f"Saved test predictions: {path}")
    return obj


def load_test_predictions(directory: Path | None = None) -> list[dict]:
    directory = Path(directory) if directory is not None else PRED_DIR
    files = sorted(directory.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(
            f"No .pkl files in {directory}.\n"
            "Export scores first, for example:\n"
            "  python python/compare_methods/00_export_linear_logistic.py\n"
            "  python python/neural_network/00_run_all.py"
        )
    objs = []
    for path in files:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        stem = path.stem
        if not isinstance(obj, dict) or any(
            k not in obj for k in ("method_id", "y", "p", "test_row", "split")
        ):
            raise ValueError(f"{path} is not a test-prediction file written by save_test_predictions().")
        if stem != obj["method_id"]:
            raise ValueError(f"File name {stem} does not match method_id {obj['method_id']}.")
        objs.append(obj)

    ref = objs[0]
    ref_rows = np.sort(np.asarray(ref["test_row"], dtype=int))
    aligned = []
    for obj in objs:
        rows = np.asarray(obj["test_row"], dtype=int)
        if set(rows.tolist()) != set(ref_rows.tolist()):
            raise ValueError(
                f"{obj['method_id']} was not scored on the same test rows as {ref['method_id']}."
            )
        if (
            int(obj["split"]["seed"]) != int(ref["split"]["seed"])
            or int(obj["split"]["n_rows"]) != int(ref["split"]["n_rows"])
            or int(obj["split"]["n_train"]) != int(ref["split"]["n_train"])
        ):
            raise ValueError(
                f"{obj['method_id']} does not carry the same split description as {ref['method_id']}."
            )
        if not np.isclose(obj["split"]["train_prevalence"], ref["split"]["train_prevalence"]):
            raise ValueError(
                f"{obj['method_id']} has a different training prevalence from {ref['method_id']}."
            )
        order = {int(r): i for i, r in enumerate(rows)}
        idx = [order[int(r)] for r in ref_rows]
        y = np.asarray(obj["y"], dtype=int)[idx]
        ref_y = np.asarray(ref["y"], dtype=int)[[order_ref(ref, r) for r in ref_rows]]
        if not np.array_equal(y, ref_y):
            raise ValueError(
                f"{obj['method_id']} has different observed outcomes on the shared test rows."
            )
        obj = dict(obj)
        obj["y"] = y
        obj["p"] = np.asarray(obj["p"], dtype=float)[idx]
        obj["test_row"] = ref_rows
        aligned.append(obj)
    return aligned


def order_ref(ref: dict, row: int) -> int:
    rows = np.asarray(ref["test_row"], dtype=int)
    hits = np.flatnonzero(rows == row)
    return int(hits[0])
