"""K-Fold 交差検証。前処理は fold ごとに fit（データリークなし）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


@dataclass
class CVResult:
    rmse: float
    mae: float
    r2: float
    fold_metrics: pd.DataFrame
    oof: np.ndarray  # 各サンプルの out-of-fold 予測


def metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def cross_validate(pipeline, X: pd.DataFrame, y, n_splits: int = 5, seed: int = 42) -> CVResult:
    y = np.asarray(y, dtype=float)
    n_splits = max(2, min(n_splits, len(y)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    rows = []
    for k, (tr, te) in enumerate(kf.split(X), start=1):
        est = clone(pipeline).fit(X.iloc[tr], y[tr])
        oof[te] = est.predict(X.iloc[te])
        rows.append({"fold": k, **metrics(y[te], oof[te])})
    overall = metrics(y, oof)
    return CVResult(overall["RMSE"], overall["MAE"], overall["R2"], pd.DataFrame(rows), oof)
