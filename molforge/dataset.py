"""特徴量付きデータセットの組み立て（ダウンロード用）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW = "生の特徴量（前処理前）"
PROCESSED = "前処理後の特徴量（欠損補完・定数列除外・標準化済み）"


def build_dataset(meta: pd.DataFrame, art, X_raw: pd.DataFrame, kind: str, Z: np.ndarray | None = None) -> pd.DataFrame:
    """meta（mol_id, canonical_smiles, y/予測値など）と特徴量を横結合する。

    kind=RAW: X_raw をそのまま。kind=PROCESSED: art の前処理後列名で Z を使う。
    """
    meta = meta.reset_index(drop=True)
    if kind == PROCESSED:
        if Z is None:
            Z = art.pipeline.named_steps["prep"].transform(X_raw).to_numpy()
        feats = pd.DataFrame(Z, columns=art.feature_names)
    else:
        feats = X_raw.reset_index(drop=True)
    return pd.concat([meta, feats], axis=1)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, float_format="%.6g").encode("utf-8-sig")
