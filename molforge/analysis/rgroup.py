"""R基・置換位置別の傾向分析。"""
from __future__ import annotations

import pandas as pd


def r_columns(df: pd.DataFrame) -> list[str]:
    """R1, R2, ... 列（ステップ1由来のR基情報）。無ければ空。"""
    cols = [c for c in df.columns if c.startswith("R") and c[1:].isdigit()]
    return sorted(cols, key=lambda c: int(c[1:]))


def summarize_by_site(df: pd.DataFrame, site: str) -> pd.DataFrame:
    """置換基ごとの pred_y 統計・AD内割合・SAscore平均。"""
    g = df.groupby(site, dropna=False)
    out = g["pred_y"].agg(count="count", mean="mean", std="std", min="min", max="max")
    if "in_ad" in df.columns:
        out["ad_in_ratio"] = g["in_ad"].mean()
    if "SAscore" in df.columns:
        out["SAscore_mean"] = g["SAscore"].mean()
    return out.reset_index().sort_values("mean", ascending=False).reset_index(drop=True)


def pair_heatmap_table(df: pd.DataFrame, site_x: str, site_y: str, value: str = "pred_y") -> pd.DataFrame:
    return df.pivot_table(index=site_y, columns=site_x, values=value, aggfunc="mean")


def scaffold_svg(scaffold_smiles: str, highlight_site: str | None = None, size=(420, 300)) -> str | None:
    """母骨格を描画し、各ダミー原子に置換位置名（R1, R2…）のラベルを付ける。

    highlight_site（例 "R1"）を渡すと、その置換位置を強調表示する。
    """
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    from molforge.library.builder import parse_scaffold

    mol, sites, errors = parse_scaffold(scaffold_smiles)
    if mol is None or errors:
        return None
    mol = Chem.Mol(mol)
    colors, hl_atoms = {}, []
    for s in sites:
        a = mol.GetAtomWithIdx(s.atom_idx)
        a.SetAtomMapNum(0)
        a.SetIsotope(0)
        a.SetProp("atomLabel", s.name)
        hl_atoms.append(s.atom_idx)
        colors[s.atom_idx] = (1.0, 0.45, 0.2) if s.name == highlight_site else (0.85, 0.9, 1.0)
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    d.drawOptions().annotationFontScale = 0.9
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=hl_atoms, highlightAtomColors=colors, highlightBonds=[],
    )
    d.FinishDrawing()
    return d.GetDrawingText()
