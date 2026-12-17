"""特徴量のディスクキャッシュ。キー = SMILES群ハッシュ + ブロック別パラメータ。

Streamlit側の @st.cache_data と併用する（このモジュール自体は streamlit 非依存）。
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from molforge.features.fingerprints import FeatureConfig, block_frame
from molforge.schema import smiles_hash

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "features"


def _block_params(block: str, cfg: FeatureConfig) -> dict:
    d = cfg.to_dict()
    keys = {
        "morgan": ["morgan_radius", "morgan_nbits", "morgan_count"],
        "maccs": [],
        "rdkit": ["rdkit_nbits"],
        "mordred": [],
    }[block]
    return {k: d[k] for k in keys}


def block_key(smiles: list[str], block: str, cfg: FeatureConfig) -> str:
    payload = json.dumps({"b": block, "p": _block_params(block, cfg)}, sort_keys=True)
    return hashlib.sha1((smiles_hash(smiles) + payload).encode()).hexdigest()[:20]


def compute_features(
    smiles: list[str],
    cfg: FeatureConfig,
    use_disk: bool = True,
    progress: Optional[Callable[[str, float], None]] = None,
) -> pd.DataFrame:
    """設定された全ブロックを連結した生特徴量行列を返す（行順は smiles と同じ）。"""
    smiles = list(smiles)
    frames = []
    blocks = cfg.blocks
    if not blocks:
        raise ValueError("特徴量セットが1つも選択されていません")
    for n, block in enumerate(blocks):
        if progress:
            progress(block, n / len(blocks))
        path = CACHE_DIR / f"{block_key(smiles, block, cfg)}.pkl"
        if use_disk and path.exists():
            try:
                frames.append(pickle.loads(path.read_bytes()))
                continue
            except Exception:
                pass
        df = block_frame(smiles, block, cfg)
        if use_disk:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(df))
        frames.append(df)
    if progress:
        progress("done", 1.0)
    return pd.concat(frames, axis=1)
