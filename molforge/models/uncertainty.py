"""予測と不確実性。

* GPR: 予測標準偏差
* Random Forest: 各決定木の予測の標準偏差
* LightGBM / Ridge: ネイティブな分散が無いため、学習データへのkNN距離（非類似度）で代替
  いずれも ``uncertainty_method`` に算出種別を返す。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from molforge.models.ad import KnnReference

KNN_K = 5


def predict_with_uncertainty(
    pipeline,
    X: pd.DataFrame,
    model_name: str,
    knn_ref: KnnReference | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    Z = prep.transform(X)
    zv = Z.to_numpy() if hasattr(Z, "to_numpy") else np.asarray(Z)
    if model_name == "GPR":
        pred, std = model.predict(Z, return_std=True)
        return pred, std, "gpr_std"
    if model_name == "Random Forest":
        trees = np.stack([t.predict(zv) for t in model.estimators_])
        return trees.mean(axis=0), trees.std(axis=0), "rf_tree_std"
    pred = model.predict(Z)
    if knn_ref is None:
        return pred, np.full(len(pred), np.nan), "unavailable"
    return pred, knn_ref.distances(zv, k=KNN_K), f"knn_distance_k{KNN_K}"
