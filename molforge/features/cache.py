"""特徴量のディスクキャッシュ。

2段構え:
* **分子単位**（Mordred）: parquet ストアに canonical_smiles をインデックスとして貯める。
  ライブラリに分子を足しても、未計算の分子だけを計算すればよい。Mordred は重いのでこれが効く。
* **SMILES群単位**（Morgan / MACCS / RDKit FP）: 群全体のハッシュで丸ごとキャッシュ。
  これらは計算が速く、2048列の行ストアを維持する方が割に合わない。

Streamlit側の @st.cache_data と併用する（このモジュール自体は streamlit 非依存）。
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from molforge.features.fingerprints import FeatureConfig, block_frame
from molforge.schema import smiles_hash

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "features"
MOL_CACHE_DIR = CACHE_DIR / "mol"

# 分子単位でキャッシュするブロック（計算が重く、差分計算の利得が大きいもの）
MOLECULE_CACHED_BLOCKS = {"mordred"}


def _block_params(block: str, cfg: FeatureConfig) -> dict:
    d = cfg.to_dict()
    keys = {
        "morgan": ["morgan_radius", "morgan_nbits", "morgan_count"],
        "maccs": [],
        "rdkit": ["rdkit_nbits"],
        "mordred": [],
    }[block]
    return {k: d[k] for k in keys}


def _params_key(block: str, cfg: FeatureConfig) -> str:
    payload = json.dumps({"b": block, "p": _block_params(block, cfg)}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def block_key(smiles: list[str], block: str, cfg: FeatureConfig) -> str:
    payload = json.dumps({"b": block, "p": _block_params(block, cfg)}, sort_keys=True)
    return hashlib.sha1((smiles_hash(smiles) + payload).encode()).hexdigest()[:20]


def _store_path(block: str, cfg: FeatureConfig) -> Path:
    return MOL_CACHE_DIR / f"{block}_{_params_key(block, cfg)}.parquet"


def _molecule_cached_frame(
    smiles: list[str],
    block: str,
    cfg: FeatureConfig,
    use_disk: bool,
    progress: Optional[Callable[[str, float], None]] = None,
) -> pd.DataFrame:
    """未計算の分子だけ計算し、ストアへ追記して、元の行順で返す。"""
    uniq = list(dict.fromkeys(smiles))  # 重複SMILESは1回だけ計算
    path = _store_path(block, cfg)
    store = pd.DataFrame()
    if use_disk and path.exists():
        try:
            store = pd.read_parquet(path)
        except Exception:
            store = pd.DataFrame()

    known = set(store.index) if not store.empty else set()
    missing = [s for s in uniq if s not in known]
    if missing:
        inner = (lambda f: progress(block, f)) if progress else None
        fresh = block_frame(missing, block, cfg, progress=inner)
        fresh.index = pd.Index(missing, name="canonical_smiles")
        store = fresh if store.empty else pd.concat([store, fresh])
        store = store[~store.index.duplicated(keep="last")]
        if use_disk:
            MOL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                store.to_parquet(path)
            except Exception:
                pass  # 書けなくても計算結果は返す
    if progress:
        progress(block, 1.0)
    # 元の行順・重複をそのまま再現
    return store.reindex(smiles).reset_index(drop=True)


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
        if block in MOLECULE_CACHED_BLOCKS:
            frames.append(_molecule_cached_frame(smiles, block, cfg, use_disk, progress))
            continue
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
