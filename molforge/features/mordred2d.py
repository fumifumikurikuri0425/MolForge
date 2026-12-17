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


CHUNK = 200  # 進捗を細かく出すための分割単位


def mordred_frame(smiles: list[str], nproc: int = 1, progress=None) -> pd.DataFrame:
    """非数値・計算エラー・Missing は NaN。列名は 'mordred__<name>'。

    progress(done_fraction) を渡すと、チャンクごとに進捗を報告する。
    """
    calc = _get_calc()
    names = [str(d) for d in calc.descriptors]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    arr = np.full((len(mols), len(names)), np.nan, dtype=np.float64)
    valid = [i for i, m in enumerate(mols) if m is not None]
    for start in range(0, len(valid), CHUNK):
        idx = valid[start:start + CHUNK]
        df = calc.pandas([mols[i] for i in idx], nproc=nproc, nmols=len(idx), quiet=True)
        # Missing / Error 型は数値化で NaN になる
        arr[idx] = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if progress:
            progress(min(1.0, (start + len(idx)) / max(1, len(valid))))
    out = pd.DataFrame(arr, columns=[f"mordred__{n}" for n in names])
    return out.replace([np.inf, -np.inf], np.nan)
