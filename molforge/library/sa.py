"""合成可能性: SAscore（RDKit Contrib）。SCscore/RAscoreは将来拡張。"""
from __future__ import annotations

import os
import sys
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import RDConfig

_sascorer = None


def _load():
    global _sascorer
    if _sascorer is None:
        path = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if path not in sys.path:
            sys.path.append(path)
        import sascorer  # type: ignore

        _sascorer = sascorer
    return _sascorer


def sa_score(smiles: str) -> float:
    """SAscore(1=易 〜 10=難)。計算失敗時は NaN。"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return float("nan")
        return float(_load().calculateScore(mol))
    except Exception:
        return float("nan")


def sa_scores(smiles: Iterable[str]) -> np.ndarray:
    return np.array([sa_score(s) for s in smiles], dtype=float)
