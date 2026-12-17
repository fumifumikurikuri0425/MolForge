"""置換基（配位子フラグメント）の描画。Streamlit非依存。"""
from __future__ import annotations

from typing import Optional

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

SITE_COLOR = (0.85, 0.9, 1.0)  # scaffold_svg の非選択サイトと同じ


def substituent_svg(smiles: str, label: str = "R", size=(180, 140)) -> Optional[str]:
    """配位子フラグメントを描き、結合点のダミー原子に `label`（R1等）を付ける。

    無効なSMILES・描画失敗時は None。
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    hl, colors = [], {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetProp("atomLabel", label)
            hl.append(a.GetIdx())
            colors[a.GetIdx()] = SITE_COLOR
    try:
        d = rdMolDraw2D.MolDraw2DSVG(*size)
        rdMolDraw2D.PrepareAndDrawMolecule(
            d, mol, highlightAtoms=hl, highlightAtomColors=colors, highlightBonds=[]
        )
        d.FinishDrawing()
        return d.GetDrawingText()
    except Exception:
        return None
