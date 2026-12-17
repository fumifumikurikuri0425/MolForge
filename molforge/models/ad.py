"""適用範囲(AD)判定。スコアは1度だけ計算し、閾値判定は別関数にして即時再判定を可能にする。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.neighbors import NearestNeighbors

AD_TANIMOTO = "Tanimoto類似度"
AD_DISTANCE = "特徴量空間kNN距離"


def _fps(smiles: list[str]):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


def tanimoto_scores(train_smiles: list[str], query_smiles: list[str], k: int = 1) -> np.ndarray:
    """学習データとの上位k平均Tanimoto類似度（k=1 は max_sim）。大きいほどAD内。

    Morgan(r=2, 2048bit) を AD判定専用に使用（モデルの特徴量設定とは独立）。
    """
    train_fps = [f for f in _fps(train_smiles) if f is not None]
    k = max(1, min(k, len(train_fps)))
    out = np.full(len(query_smiles), np.nan)
    for i, fp in enumerate(_fps(query_smiles)):
        if fp is None:
            continue
        sims = np.sort(np.asarray(DataStructs.BulkTanimotoSimilarity(fp, train_fps)))[::-1]
        out[i] = sims[:k].mean()
    return out


@dataclass
class KnnReference:
    """標準化後（前処理済み）特徴量空間での学習データkNN。"""

    nn: NearestNeighbors
    n_train: int

    @classmethod
    def fit(cls, train_z: np.ndarray) -> "KnnReference":
        nn = NearestNeighbors().fit(np.asarray(train_z, dtype=float))
        return cls(nn, len(train_z))

    def distances(self, z: np.ndarray, k: int = 1, exclude_self: bool = False) -> np.ndarray:
        """上位k近傍の平均距離。exclude_self=True は学習データ自身を除く(LOO)。"""
        kk = min(k + (1 if exclude_self else 0), self.n_train)
        d, _ = self.nn.kneighbors(np.asarray(z, dtype=float), n_neighbors=kk)
        if exclude_self:
            d = d[:, 1:]
        if d.shape[1] == 0:
            return np.full(len(z), np.nan)
        return d[:, : max(1, k)].mean(axis=1)


def suggest_distance_threshold(ref: KnnReference, train_z: np.ndarray, k: int = 1, q: float = 0.95) -> float:
    """学習データ自身のLOO kNN距離の q 分位点を既定閾値とする。"""
    d = ref.distances(train_z, k=k, exclude_self=True)
    d = d[np.isfinite(d)]
    return float(np.quantile(d, q)) if len(d) else 1.0


def judge(score: np.ndarray, threshold: float, method: str) -> np.ndarray:
    """Tanimoto: score >= 閾値でAD内 / 距離: score <= 閾値でAD内。NaNはAD外。"""
    s = np.asarray(score, dtype=float)
    with np.errstate(invalid="ignore"):
        inside = s >= threshold if method == AD_TANIMOTO else s <= threshold
    return np.where(np.isfinite(s), inside, False)
