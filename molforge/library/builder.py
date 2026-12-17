"""母骨格のダミー原子(置換位置)へ配位子フラグメントを単結合で網羅的に結合する。

規約
----
* 母骨格: 置換位置をダミー原子で表す。サイトIDは原子マップ番号(`[*:1]`)、
  無ければ同位体番号(`[1*]`)、どちらも無ければ出現順(1,2,...)。サイト名は ``R{id}``。
* 配位子: ダミー原子 `*` をちょうど1つ持つフラグメント（例: ``*C``, ``*c1ccccc1``）。
* 結合は常に単結合。
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from rdkit import Chem

from molforge.schema import ID_COL, SMILES_COL


@dataclass
class Site:
    site_id: int
    atom_idx: int

    @property
    def name(self) -> str:
        return f"R{self.site_id}"


@dataclass
class ValidationReport:
    sites: list[Site] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # サイト名 -> 有効な配位子SMILES
    valid_ligands: dict[str, list[str]] = field(default_factory=dict)
    # サイト名 -> [(入力SMILES, 理由)]
    invalid_ligands: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    @property
    def total_combinations(self) -> int:
        if not self.sites or self.errors:
            return 0
        n = 1
        for s in self.sites:
            n *= len(self.valid_ligands.get(s.name, []))
        return n


def parse_scaffold(smiles: str) -> tuple[Optional[Chem.Mol], list[Site], list[str]]:
    """母骨格SMILESを解析し、置換サイトを返す。"""
    errors: list[str] = []
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None, [], ["母骨格のSMILESが無効です"]
    sites: list[Site] = []
    seq = 0
    used: set[int] = set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        seq += 1
        sid = atom.GetAtomMapNum() or atom.GetIsotope() or seq
        if sid in used:
            errors.append(f"置換位置ID R{sid} が重複しています")
        used.add(sid)
        if atom.GetDegree() != 1:
            errors.append(f"R{sid}: ダミー原子の結合数が1ではありません（単結合1本のみ対応）")
        elif mol.GetBondBetweenAtoms(atom.GetIdx(), atom.GetNeighbors()[0].GetIdx()).GetBondType() != Chem.BondType.SINGLE:
            errors.append(f"R{sid}: ダミー原子との結合が単結合ではありません")
        sites.append(Site(sid, atom.GetIdx()))
    if not sites:
        errors.append(
            "置換位置（ダミー原子 * / R基）が母骨格に含まれていません。"
            "Ketcherの左のツールバーにある「R-Group Label Tool」で、置換したい原子にR1, R2…を付けてください"
        )
    # 母骨格は1つながりの分子であること。Ketcherのキャンバスに別の構造が残っていると、
    # 母骨格と無関係な分子が混ざった（"A.B" の）生成物が、エラーなしで作られてしまう。
    n_pieces = len(Chem.GetMolFrags(mol))
    if n_pieces > 1:
        errors.append(
            f"母骨格が {n_pieces} つの分子に分かれています。Ketcherのキャンバスに、"
            "使わない構造（最初に表示されているベンゼンなど）が残っていませんか？ 不要な構造を削除して、"
            "もう一度「Apply」を押してください"
        )
    return mol, sites, errors


def validate_ligand(smiles: str) -> tuple[Optional[Chem.Mol], str]:
    """配位子が結合点(ダミー原子)をちょうど1つ・単結合で持つか検証する。"""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None, "SMILESが無効"
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return None, f"結合点(*)が{len(dummies)}個（1個必要）"
    d = dummies[0]
    if d.GetDegree() != 1:
        return None, "結合点の結合数が1ではない"
    nb = d.GetNeighbors()[0]
    if mol.GetBondBetweenAtoms(d.GetIdx(), nb.GetIdx()).GetBondType() != Chem.BondType.SINGLE:
        return None, "結合点との結合が単結合ではない"
    return mol, ""


def validate(scaffold_smiles: str, ligands_by_site: dict[str, list[str]]) -> ValidationReport:
    """母骨格・配位子リストを検証し、組み合わせ総数の算出に必要な情報を返す。"""
    rep = ValidationReport()
    mol, sites, errors = parse_scaffold(scaffold_smiles)
    rep.sites, rep.errors = sites, list(errors)
    for s in sites:
        raw = [x.strip() for x in ligands_by_site.get(s.name, []) if x and x.strip()]
        good, bad, seen = [], [], set()
        for smi in raw:
            m, reason = validate_ligand(smi)
            if m is None:
                bad.append((smi, reason))
            elif smi not in seen:
                seen.add(smi)
                good.append(smi)
        rep.valid_ligands[s.name] = good
        rep.invalid_ligands[s.name] = bad
        if not good:
            rep.errors.append(f"{s.name}: 有効な配位子がありません")
    return rep


def _attach(scaffold: Chem.Mol, site_atom: int, ligand: Chem.Mol) -> Chem.Mol:
    """scaffold の site_atom（ダミー）を ligand のダミーと置き換える形で単結合接続。

    原子インデックスがずれるため、呼び出し側は結合ごとに母骨格内ダミー位置を再取得する。
    """
    ldummy = next(a.GetIdx() for a in ligand.GetAtoms() if a.GetAtomicNum() == 0)
    lnb = ligand.GetAtomWithIdx(ldummy).GetNeighbors()[0].GetIdx()
    snb = scaffold.GetAtomWithIdx(site_atom).GetNeighbors()[0].GetIdx()
    combo = Chem.CombineMols(scaffold, ligand)
    off = scaffold.GetNumAtoms()
    rw = Chem.RWMol(combo)
    rw.AddBond(snb, lnb + off, Chem.BondType.SINGLE)
    # 大きいインデックスから削除
    for idx in sorted([site_atom, ldummy + off], reverse=True):
        rw.RemoveAtom(idx)
    return rw.GetMol()


def build_molecule(scaffold: Chem.Mol, sites: list[Site], ligand_smiles: dict[str, str]) -> Optional[str]:
    """1組み合わせを組み立て、サニタイズしたカノニカルSMILESを返す（失敗時None）。"""
    # サイトを atom map/isotope ごとに追跡するため、一時的にタグを付ける
    work = Chem.Mol(scaffold)
    for s in sites:
        work.GetAtomWithIdx(s.atom_idx).SetIntProp("_site", s.site_id)
    try:
        for s in sites:
            idx = next(
                a.GetIdx() for a in work.GetAtoms()
                if a.HasProp("_site") and a.GetIntProp("_site") == s.site_id
            )
            lig = Chem.MolFromSmiles(ligand_smiles[s.name])
            work = _attach(work, idx, lig)
        for a in work.GetAtoms():
            a.ClearProp("_site") if a.HasProp("_site") else None
        Chem.SanitizeMol(work)
        # 明示的なHを暗黙のHへ（`*[H]` による無置換が、無置換の母骨格と同一分子に集約されるように）。
        # 立体の表現に必要なHは RemoveHs が残す。
        work = Chem.RemoveHs(work)
        return Chem.MolToSmiles(work)
    except Exception:
        return None


def build_library(
    scaffold_smiles: str,
    ligands_by_site: dict[str, list[str]],
    known_smiles: Optional[set[str]] = None,
    max_combinations: int = 200_000,
) -> tuple[pd.DataFrame, ValidationReport, list[dict]]:
    """網羅生成 → 重複集約（R履歴保持）→ 既知フラグ付与。

    Returns
    -------
    (library_df, report, failed)
        library_df: mol_id, canonical_smiles, R1.., n_duplicates, r_history(JSON), is_known
        failed: 構築/サニタイズに失敗した組み合わせ
    """
    rep = validate(scaffold_smiles, ligands_by_site)
    if rep.errors:
        return pd.DataFrame(), rep, []
    if rep.total_combinations > max_combinations:
        rep.errors.append(
            f"組み合わせ総数 {rep.total_combinations:,} が上限 {max_combinations:,} を超えています"
        )
        return pd.DataFrame(), rep, []

    scaffold, sites, _ = parse_scaffold(scaffold_smiles)
    names = [s.name for s in sites]
    groups: dict[str, list[dict]] = {}
    failed: list[dict] = []
    for combo in itertools.product(*(rep.valid_ligands[n] for n in names)):
        assign = dict(zip(names, combo))
        smi = build_molecule(scaffold, sites, assign)
        if smi is None:
            failed.append(assign)
            continue
        groups.setdefault(smi, []).append(assign)

    rows = []
    for smi, hist in groups.items():  # 定義順で代表を保持
        row = {SMILES_COL: smi, **hist[0]}
        row["n_duplicates"] = len(hist)
        row["r_history"] = json.dumps(hist, ensure_ascii=False)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df, rep, failed
    df.insert(0, ID_COL, [f"L{i + 1:06d}" for i in range(len(df))])
    known = known_smiles or set()
    df["is_known"] = df[SMILES_COL].isin(known)
    return df, rep, failed
