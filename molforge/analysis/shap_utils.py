"""SHAP / 特徴量重要度。計算コストの高い条件では制限または代替表示（エラーにしない）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

MAX_ROWS_TREE = 500
MAX_ROWS_PERM = 300
MAX_FEATURES_PERM = 150


@dataclass
class ImportanceResult:
    method: str  # "shap_tree" | "shap_linear" | "permutation"
    values: Optional[np.ndarray]  # (n_rows, n_features) SHAP値。permutationはNone
    global_importance: pd.DataFrame  # feature, importance
    row_index: np.ndarray  # 計算に使った Z の行位置
    note: str = ""


def _top(names, imp, n=None) -> pd.DataFrame:
    df = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)
    return df.head(n).reset_index(drop=True) if n else df.reset_index(drop=True)


def compute_importance(art, Z: np.ndarray, rows: Optional[np.ndarray] = None, seed: int = 0) -> ImportanceResult:
    """Z: 前処理後の行列。rows: 対象行位置（None=全体、上限超過時はサンプリング）。"""
    model = art.pipeline.named_steps["model"]
    names = art.feature_names
    rng = np.random.default_rng(seed)
    n = len(Z)
    idx = np.arange(n) if rows is None else np.asarray(rows)
    note = ""
    name = art.model_name

    if name in ("Random Forest", "LightGBM"):
        import shap

        if len(idx) > MAX_ROWS_TREE:
            idx = np.sort(rng.choice(idx, MAX_ROWS_TREE, replace=False))
            note = f"計算コスト抑制のため {MAX_ROWS_TREE} 件にサンプリングしました"
        sv = shap.TreeExplainer(model).shap_values(Z[idx], check_additivity=False)
        sv = np.asarray(sv)
        return ImportanceResult("shap_tree", sv, _top(names, np.abs(sv).mean(axis=0)), idx, note)

    if name == "Ridge":
        # 線形モデル: SHAP値 = coef * (x - 平均)（独立仮定のLinear SHAPと同値）
        sv = (Z[idx] - art.Z_train.mean(axis=0)) * model.coef_
        return ImportanceResult("shap_linear", sv, _top(names, np.abs(sv).mean(axis=0)), idx, note)

    # GPR等: KernelSHAPは高次元で非現実的 → permutation importance（上位分散列のみ・件数制限）で代替
    ref = np.arange(len(art.Z_train))
    if len(ref) > MAX_ROWS_PERM:
        ref = np.sort(rng.choice(ref, MAX_ROWS_PERM, replace=False))
    Zr, yr = art.Z_train[ref], art.y[ref]
    cols = np.argsort(-Zr.var(axis=0))[:MAX_FEATURES_PERM]

    def mse(arr):
        return float(np.mean((model.predict(pd.DataFrame(arr, columns=names)) - yr) ** 2))

    base = mse(Zr)
    imp = np.zeros(len(cols))
    for j, c in enumerate(cols):  # 1列ずつシャッフルしたときのMSE悪化量（3回平均）
        deltas = []
        for _ in range(3):
            Zp = Zr.copy()
            Zp[:, c] = rng.permutation(Zp[:, c])
            deltas.append(mse(Zp) - base)
        imp[j] = np.mean(deltas)
    note = (
        f"{name} はSHAPの計算コストが高いため、学習データ{len(ref)}件・分散上位{len(cols)}特徴量の"
        "permutation importance で代替表示しています"
    )
    return ImportanceResult("permutation", None, _top([names[c] for c in cols], imp), ref, note)
