"""Morgan Fingerprint の各ビット寄与を原子・結合へ割り当ててハイライトする。

寄与度は「そのビットを0にした(オクルージョン)ときの予測値の変化」で定義する。
モデルに依存せず Bit / Count の両方で使える。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

from molforge.features.fingerprints import FeatureConfig


def morgan_available(cfg: FeatureConfig) -> bool:
    return bool(cfg.morgan)


def bit_contributions(pipeline, x_row: pd.DataFrame, cfg: FeatureConfig, bit_ids: list[int]) -> dict[int, float]:
    """各ビットを0にした予測との差 (= pred(x) - pred(x without bit))。"""
    base = float(pipeline.predict(x_row)[0])
    cols = [f"morgan_{b}" for b in bit_ids if f"morgan_{b}" in x_row.columns]
    if not cols:
        return {}
    batch = pd.concat([x_row] * len(cols), ignore_index=True)
    for i, c in enumerate(cols):
        batch.loc[i, c] = 0.0
    preds = pipeline.predict(batch)
    return {int(c.split("_")[1]): base - float(p) for c, p in zip(cols, preds)}


def atom_bond_scores(smiles: str, cfg: FeatureConfig, contrib: dict[int, float]):
    """ビット寄与を、そのビットを生んだ環境の原子/結合へ均等配分して合算。"""
    mol = Chem.MolFromSmiles(smiles)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=cfg.morgan_radius, fpSize=cfg.morgan_nbits)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    gen.GetFingerprint(mol, additionalOutput=ao)
    atom_s: dict[int, float] = defaultdict(float)
    bond_s: dict[int, float] = defaultdict(float)
    for bit, envs in ao.GetBitInfoMap().items():
        c = contrib.get(int(bit))
        if not c:
            continue
        share = c / len(envs)  # 同一ビットが複数環境に出る場合は等分
        for center, radius in envs:
            if radius == 0:
                atom_s[center] += share
                continue
            bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center)
            atoms = {center}
            for b in bonds:
                bd = mol.GetBondWithIdx(b)
                atoms.update([bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()])
            for a in atoms:
                atom_s[a] += share / len(atoms)
            for b in bonds:
                bond_s[b] += share / len(bonds)
    return mol, dict(atom_s), dict(bond_s)


def _color(v: float, vmax: float) -> tuple[float, float, float]:
    """正の寄与=赤、負の寄与=青（予測値を上げる/下げる）。"""
    t = min(1.0, abs(v) / vmax) if vmax > 0 else 0.0
    a = 0.25 + 0.75 * t
    return (1.0, 1 - a, 1 - a) if v >= 0 else (1 - a, 1 - a, 1.0)


def draw_highlight_svg(smiles: str, cfg: FeatureConfig, contrib: dict[int, float], size=(480, 360),
                       vmax: float | None = None) -> tuple[str, pd.DataFrame]:
    """vmax を指定すると色スケールを固定できる（複数分子の比較用）。省略時は分子ごとに自動。"""
    mol, atom_s, bond_s = atom_bond_scores(smiles, cfg, contrib)
    if vmax is None:
        vmax = max([abs(v) for v in list(atom_s.values()) + list(bond_s.values())] + [1e-12])
    acol = {i: _color(v, vmax) for i, v in atom_s.items()}
    bcol = {i: _color(v, vmax) for i, v in bond_s.items()}
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=list(acol), highlightAtomColors=acol,
        highlightBonds=list(bcol), highlightBondColors=bcol,
    )
    d.FinishDrawing()
    table = pd.DataFrame(
        [{"atom_idx": i, "symbol": mol.GetAtomWithIdx(i).GetSymbol(), "contribution": v} for i, v in sorted(atom_s.items())]
    )
    return d.GetDrawingText(), table


def molecule_contributions(pipeline, X: pd.DataFrame, smiles: list[str], rows: list[int], cfg: FeatureConfig) -> list[dict[int, float]]:
    """rows(Xの行位置)ごとのMorganビット寄与。"""
    out = []
    for i in rows:
        x_row = X.iloc[[i]]
        bits = [int(c.split("_")[1]) for c in x_row.columns if c.startswith("morgan_") and x_row.iloc[0][c] > 0]
        out.append(bit_contributions(pipeline, x_row, cfg, bits))
    return out


def highlight_vmax(smiles: list[str], cfg: FeatureConfig, contribs: list[dict[int, float]], q: float = 0.98) -> float:
    """複数分子で共通の色スケール上限（外れ値に引きずられないよう分位点）。"""
    vals = []
    for smi, c in zip(smiles, contribs):
        _, a, b = atom_bond_scores(smi, cfg, c)
        vals += [abs(v) for v in list(a.values()) + list(b.values())]
    return float(np.quantile(vals, q)) if vals else 1e-12
