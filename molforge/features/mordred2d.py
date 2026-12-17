"""Mordred 2D記述子（mordredcommunity）。3Dは将来拡張のため ignore_3D=True 固定。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem

_calc = None


def _get_calc():
    global _calc
    if _calc is None:
        from mordred import Calculator, descriptors

        _calc = Calculator(descriptors, ignore_3D=True)
    return _calc


def mordred_frame(smiles: list[str], nproc: int = 1) -> pd.DataFrame:
    """非数値・計算エラー・Missing は NaN。列名は 'mordred__<name>'。"""
    calc = _get_calc()
    names = [str(d) for d in calc.descriptors]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    arr = np.full((len(mols), len(names)), np.nan, dtype=np.float64)
    valid = [i for i, m in enumerate(mols) if m is not None]
    if valid:
        df = calc.pandas([mols[i] for i in valid], nproc=nproc, nmols=len(valid), quiet=True)
        # Missing / Error 型は数値化で NaN になる
        num = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        arr[valid] = num
    out = pd.DataFrame(arr, columns=[f"mordred__{n}" for n in names])
    return out.replace([np.inf, -np.inf], np.nan)
