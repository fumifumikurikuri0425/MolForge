"""K-Fold 交差検証。前処理は fold ごとに fit（データリークなし）。

`collect_reliability=True` のとき、不確実性とADスコアも out-of-fold で集める。
これらは「自分のデータで不確実性/ADが機能しているか」を検証するために使う。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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
    # 以下は collect_reliability=True のときだけ埋まる
    oof_uncertainty: Optional[np.ndarray] = None
    oof_ad_tanimoto: Optional[np.ndarray] = None
    oof_ad_distance: Optional[np.ndarray] = None
    uncertainty_method: str = ""
    y_true: Optional[np.ndarray] = None  # abs_error の算出に使う

    @property
    def has_reliability(self) -> bool:
        return self.oof_uncertainty is not None

    @property
    def abs_error(self) -> np.ndarray:
        """OOF予測の絶対誤差。信頼性検証の基準となる「実際の誤差」。"""
        return np.abs(self.oof - self.y_true) if self.y_true is not None else np.array([])


def metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def cross_validate(
    pipeline,
    X: pd.DataFrame,
    y,
    n_splits: int = 5,
    seed: int = 42,
    collect_reliability: bool = False,
    model_name: str = "",
    smiles: Optional[list[str]] = None,
) -> CVResult:
    """K-Fold CV。collect_reliability=True なら不確実性・ADスコアもOOFで収集する。

    ADスコアは必ず **fold-train のみ** を基準に計算する。全学習データを基準にすると
    分子自身が最近傍になり、ADが過度に楽観的になる（リーク）。
    """
    from molforge.models.ad import KnnReference, tanimoto_scores
    from molforge.models.uncertainty import predict_with_uncertainty

    y = np.asarray(y, dtype=float)
    n_splits = max(2, min(n_splits, len(y)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    unc = np.full(len(y), np.nan) if collect_reliability else None
    ad_t = np.full(len(y), np.nan) if collect_reliability else None
    ad_d = np.full(len(y), np.nan) if collect_reliability else None
    unc_method = ""
    rows = []

    for k, (tr, te) in enumerate(kf.split(X), start=1):
        est = clone(pipeline).fit(X.iloc[tr], y[tr])
        if collect_reliability:
            prep = est.named_steps["prep"]
            Z_tr = prep.transform(X.iloc[tr]).to_numpy()
            ref = KnnReference.fit(Z_tr)
            pred, u, unc_method = predict_with_uncertainty(est, X.iloc[te], model_name, ref)
            oof[te], unc[te] = pred, u
            # AD: fold-train のみを基準に（リーク防止）
            ad_d[te] = ref.distances(prep.transform(X.iloc[te]).to_numpy(), k=1)
            if smiles is not None:
                ad_t[te] = tanimoto_scores([smiles[i] for i in tr], [smiles[i] for i in te], k=1)
        else:
            oof[te] = est.predict(X.iloc[te])
        rows.append({"fold": k, **metrics(y[te], oof[te])})

    overall = metrics(y, oof)
    return CVResult(
        overall["RMSE"], overall["MAE"], overall["R2"], pd.DataFrame(rows), oof,
        oof_uncertainty=unc, oof_ad_tanimoto=ad_t, oof_ad_distance=ad_d,
        uncertainty_method=unc_method, y_true=y,
    )
