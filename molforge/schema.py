"""共通スキーマ: mol_id と canonical_smiles を軸にしたテーブルへ正規化する。"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ID_COL = "mol_id"
SMILES_COL = "canonical_smiles"

# 同梱のサンプル学習データ。実行ディレクトリに依存しないよう、リポジトリのルートから解決する
# （どこから `streamlit run` しても読めるように。相対パスだとルート以外から起動したときに落ちる）。
SAMPLE_TRAIN_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_train.csv"


def canonicalize(smiles: str) -> Optional[str]:
    """RDKitで妥当性検証したカノニカルSMILESを返す。無効ならNone。"""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def normalize_table(
    df: pd.DataFrame,
    smiles_col: str,
    id_prefix: str = "M",
    keep_cols: Optional[Iterable[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """任意のSMILES列を持つDataFrameを共通スキーマへ正規化する。

    Returns
    -------
    (normalized, invalid_rows)
        normalized: mol_id, canonical_smiles + keep_cols(省略時は残り全列)
        invalid_rows: SMILESが無効で除外された行（元の列のまま）
    """
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES列 '{smiles_col}' が見つかりません")
    work = df.copy().reset_index(drop=True)
    canon = work[smiles_col].map(canonicalize)
    invalid = work[canon.isna()].copy()
    work = work[canon.notna()].copy()
    work[SMILES_COL] = canon[canon.notna()].values

    if keep_cols is None:
        keep_cols = [c for c in work.columns if c not in (SMILES_COL, ID_COL)]
    keep_cols = [c for c in keep_cols if c not in (SMILES_COL, ID_COL)]

    if ID_COL in df.columns and df.loc[work.index, ID_COL].is_unique:
        ids = df.loc[work.index, ID_COL].astype(str).values
    else:
        ids = [f"{id_prefix}{i + 1:06d}" for i in range(len(work))]
    out = work[keep_cols].copy()
    out.insert(0, SMILES_COL, work[SMILES_COL].values)
    out.insert(0, ID_COL, ids)
    return out.reset_index(drop=True), invalid.reset_index(drop=True)


def smiles_hash(smiles: Iterable[str]) -> str:
    """SMILES群の順序込みハッシュ（キャッシュ/整合性管理のキー）。"""
    h = hashlib.sha1()
    for s in smiles:
        h.update(str(s).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def flag_known(df: pd.DataFrame, known_smiles: Iterable[str]) -> pd.DataFrame:
    """既知化合物（学習データ等）と一致する行に is_known を付与する（除外はしない）。"""
    known = {s for s in known_smiles if isinstance(s, str)}
    out = df.copy()
    out["is_known"] = out[SMILES_COL].isin(known)
    return out
