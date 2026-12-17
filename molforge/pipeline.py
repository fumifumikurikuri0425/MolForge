"""Step2/3 をつなぐ高水準API（UIから呼ぶ）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import clone

from molforge.features.fingerprints import FeatureConfig
from molforge.features.preprocess import transformed_names
from molforge.models.ad import KnnReference
from molforge.models.cv import CVResult, cross_validate
from molforge.models.regressors import make_pipeline
from molforge.models.uncertainty import predict_with_uncertainty
from molforge.schema import ID_COL, SMILES_COL


@dataclass
class ModelArtifact:
    model_name: str
    cfg: FeatureConfig
    pipeline: object  # 全学習データでfit済み Pipeline(prep, model)
    cv: CVResult
    train_ids: list[str]
    train_smiles: list[str]
    y: np.ndarray
    X_train: pd.DataFrame  # 生特徴量（前処理前）
    Z_train: np.ndarray  # 前処理後（標準化後）
    feature_names: list[str]  # 前処理後の列名
    knn_ref: KnnReference
    seed: int = 42
    n_splits: int = 5
    settings: dict = field(default_factory=dict)


def train_model(
    model_name: str,
    cfg: FeatureConfig,
    train_ids: list[str],
    train_smiles: list[str],
    y,
    X_train: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    max_missing: float = 0.3,
    scale: bool = True,
) -> ModelArtifact:
    """CV → 全データで最終fit → AD/不確実性用の参照(kNN)構築。"""
    y = np.asarray(y, dtype=float)
    pipe = make_pipeline(model_name, seed=seed, max_missing=max_missing, scale=scale)
    cv = cross_validate(
        pipe, X_train, y, n_splits=n_splits, seed=seed,
        collect_reliability=True, model_name=model_name, smiles=list(train_smiles),
    )
    final = clone(pipe).fit(X_train, y)
    Z = final.named_steps["prep"].transform(X_train).to_numpy()
    return ModelArtifact(
        model_name=model_name,
        cfg=cfg,
        pipeline=final,
        cv=cv,
        train_ids=list(train_ids),
        train_smiles=list(train_smiles),
        y=y,
        X_train=X_train,
        Z_train=Z,
        feature_names=transformed_names(final.named_steps["prep"]),
        knn_ref=KnnReference.fit(Z),
        seed=seed,
        n_splits=n_splits,
        settings={"max_missing": max_missing, "scale": scale},
    )


def predict_library(art: ModelArtifact, lib: pd.DataFrame, X_lib: pd.DataFrame) -> pd.DataFrame:
    """ライブラリ全体の予測と不確実性。ADスコアはUI側で付与（閾値即時再判定のため）。"""
    pred, unc, method = predict_with_uncertainty(art.pipeline, X_lib, art.model_name, art.knn_ref)
    out = lib.copy().reset_index(drop=True)
    out["pred_y"] = pred
    out["uncertainty"] = unc
    out["uncertainty_method"] = method
    return out
