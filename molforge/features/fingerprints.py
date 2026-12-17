"""生の特徴量生成（フィンガープリント）。前処理（欠損・標準化等）は preprocess.py に分離。"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator


@dataclass(frozen=True)
class FeatureConfig:
    morgan: bool = True
    morgan_radius: int = 2
    morgan_nbits: int = 2048
    morgan_count: bool = False  # False=Bit, True=Count
    maccs: bool = False
    rdkit_fp: bool = False
    rdkit_nbits: int = 2048
    mordred: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def blocks(self) -> list[str]:
        out = []
        if self.morgan:
            out.append("morgan")
        if self.maccs:
            out.append("maccs")
        if self.rdkit_fp:
            out.append("rdkit")
        if self.mordred:
            out.append("mordred")
        return out


PRESETS: dict[str, FeatureConfig] = {
    "Morgan (r=2, 2048bit)": FeatureConfig(),
    "Mordred 2D": FeatureConfig(morgan=False, mordred=True),
    "Morgan + Mordred 2D": FeatureConfig(mordred=True),
}


def _mols(smiles: list[str]) -> list[Optional[Chem.Mol]]:
    return [Chem.MolFromSmiles(s) for s in smiles]


def morgan_matrix(smiles: list[str], radius: int, nbits: int, count: bool) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    out = np.zeros((len(smiles), nbits), dtype=np.float32)
    for i, m in enumerate(_mols(smiles)):
        if m is None:
            out[i] = np.nan
            continue
        out[i] = gen.GetCountFingerprintAsNumPy(m) if count else gen.GetFingerprintAsNumPy(m)
    return out


def maccs_matrix(smiles: list[str]) -> np.ndarray:
    """MACCS Keys 166bit（RDKitの先頭ダミービット0を除く）。"""
    out = np.zeros((len(smiles), 166), dtype=np.float32)
    for i, m in enumerate(_mols(smiles)):
        if m is None:
            out[i] = np.nan
            continue
        arr = np.zeros((167,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), arr)
        out[i] = arr[1:]
    return out


def rdkit_fp_matrix(smiles: list[str], nbits: int) -> np.ndarray:
    gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=nbits)
    out = np.zeros((len(smiles), nbits), dtype=np.float32)
    for i, m in enumerate(_mols(smiles)):
        if m is None:
            out[i] = np.nan
            continue
        out[i] = gen.GetFingerprintAsNumPy(m)
    return out


def _frame(arr: np.ndarray, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(arr, columns=[f"{prefix}_{i}" for i in range(arr.shape[1])])


def block_frame(smiles: list[str], block: str, cfg: FeatureConfig, progress=None) -> pd.DataFrame:
    """1ブロック分の生特徴量。列名は '{block}_{i}'（Mordredは '{block}__{記述子名}'）。

    progress(fraction) はブロック内の進捗（Mordredのみ報告する）。
    """
    if block == "morgan":
        return _frame(morgan_matrix(smiles, cfg.morgan_radius, cfg.morgan_nbits, cfg.morgan_count), "morgan")
    if block == "maccs":
        return _frame(maccs_matrix(smiles), "maccs")
    if block == "rdkit":
        return _frame(rdkit_fp_matrix(smiles, cfg.rdkit_nbits), "rdkit")
    if block == "mordred":
        from molforge.features.mordred2d import mordred_frame

        return mordred_frame(smiles, progress=progress)
    raise ValueError(block)
