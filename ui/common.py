"""UI共通: キャッシュ付き特徴量計算、図、CSV読み込み。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from molforge.features.cache import compute_features
from molforge.features.fingerprints import FeatureConfig
from molforge.schema import SMILES_COL, normalize_table, smiles_hash


BLOCK_LABELS = {"morgan": "Morgan FP", "maccs": "MACCS Keys", "rdkit": "RDKit FP", "mordred": "Mordred 2D"}

# プロセス内メモ。@st.cache_data は「キャッシュ関数の中から st 要素を更新できない」ため使えない
# （進捗バーを出したい）。モジュール変数は再実行をまたいで残るので同じ役割を果たす。
_MEMO: dict[str, pd.DataFrame] = {}
_MEMO_ORDER: list[str] = []
_MEMO_MAX = 6


def _memo_key(smiles: list[str], cfg: FeatureConfig) -> str:
    return smiles_hash(smiles) + json.dumps(cfg.to_dict(), sort_keys=True)


def features_with_progress(smiles: list[str], cfg: FeatureConfig, label: str = "特徴量を計算中") -> pd.DataFrame:
    """ブロックごとの進捗をバーで出す（Mordredは分子数が多いと時間がかかるため）。

    1度計算したものはプロセス内メモから即座に返す（ディスクキャッシュの読み直しも省く）。
    """
    key = _memo_key(smiles, cfg)
    hit = _MEMO.get(key)
    if hit is not None:
        return hit

    bar = st.progress(0.0, text=f"{label}（{len(smiles):,}件）")

    def on_progress(block: str, frac: float) -> None:
        name = BLOCK_LABELS.get(block, block)
        text = f"{label}: 完了" if block == "done" else f"{label}: {name}（{len(smiles):,}件）"
        bar.progress(min(max(frac, 0.0), 1.0), text=text)

    try:
        df = compute_features(list(smiles), cfg, progress=on_progress)
    finally:
        bar.empty()

    _MEMO[key] = df
    _MEMO_ORDER.append(key)
    while len(_MEMO_ORDER) > _MEMO_MAX:
        _MEMO.pop(_MEMO_ORDER.pop(0), None)
    return df


def read_csv_upload(file, key: str, id_prefix: str, require_target: bool = False):
    """CSVを読み込み、SMILES列（と目的変数列）を選ばせ、共通スキーマへ正規化する。"""
    raw = pd.read_csv(file)
    cols = list(raw.columns)
    guess = next((i for i, c in enumerate(cols) if "smiles" in c.lower()), 0)
    c1, c2 = st.columns(2)
    smi_col = c1.selectbox("SMILES列", cols, index=guess, key=f"{key}_smi")
    target = None
    if require_target:
        nums = [c for c in cols if c != smi_col and pd.api.types.is_numeric_dtype(raw[c])]
        if not nums:
            st.error("目的変数に使える数値列がありません")
            return None
        target = c2.selectbox("目的変数（物性）列", nums, key=f"{key}_y")
    keep = [c for c in cols if c != smi_col] if not require_target else [target]
    norm, invalid = normalize_table(raw, smi_col, id_prefix=id_prefix, keep_cols=keep if require_target else None)
    if require_target:
        norm = norm.rename(columns={target: "y"})
        before = len(norm)
        norm = norm.dropna(subset=["y"]).reset_index(drop=True)
        if len(norm) < before:
            st.warning(f"目的変数が欠損の {before - len(norm)} 行を除外しました")
    if len(invalid):
        st.warning(f"無効なSMILESの {len(invalid)} 行を除外しました")
        with st.expander("除外された行"):
            st.dataframe(invalid)
    return norm


def parity_plot(y_true, y_pred, title="Parity Plot (CV)") -> go.Figure:
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="y = x"))
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", marker=dict(size=7, opacity=0.7), name="CV予測"))
    fig.update_layout(title=title, xaxis_title="実測値", yaxis_title="CV予測値", height=420, margin=dict(t=40, b=10))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def need(cond: bool, msg: str) -> bool:
    """前提が満たされていなければ案内を出して False を返す。"""
    if not cond:
        st.info(msg)
    return cond


def mol_svg(smiles: str, size=(300, 220)) -> str | None:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    return d.GetDrawingText()


def structure_grid(df: pd.DataFrame, key: str, caption_fn) -> None:
    """構造のカード一覧（ページング・列数選択）。caption_fn(row)->str がカード下の説明。"""
    c = st.columns([1, 1, 1, 2])
    per_page = c[0].selectbox("1ページの件数", [12, 24, 48, 96], index=1, key=f"{key}_pp")
    ncols = c[1].selectbox("列数", [3, 4, 5, 6], index=1, key=f"{key}_nc")
    n_pages = max(1, -(-len(df) // per_page))
    page = int(c[2].number_input("ページ", 1, n_pages, 1, key=f"{key}_pg"))
    c[3].caption(f"{len(df):,}件 / {n_pages} ページ")
    chunk = df.iloc[(page - 1) * per_page: page * per_page]
    rows = list(chunk.iterrows())
    for start in range(0, len(rows), ncols):
        cols = st.columns(ncols)
        for col, (_, row) in zip(cols, rows[start:start + ncols]):
            with col:
                svg = mol_svg(row[SMILES_COL])
                if svg:
                    st.image(svg, width="stretch")
                st.caption(caption_fn(row))


def dataset_download(label: str, meta: pd.DataFrame, art, X_raw: pd.DataFrame, file_stem: str, key: str, Z=None) -> None:
    """特徴量付きデータセットのダウンロードUI。CSVはボタン押下時にだけ生成する。"""
    from molforge.dataset import PROCESSED, RAW, build_dataset, to_csv_bytes

    kind = st.radio("特徴量の種類", [RAW, PROCESSED], key=f"{key}_kind", horizontal=False)
    n_feat = X_raw.shape[1] if kind == RAW else len(art.feature_names)
    st.caption(f"{len(meta):,} 行 × メタ情報 {meta.shape[1]} 列 + 特徴量 {n_feat:,} 列"
               "（特徴量が多いとCSVは数十MBになります）")
    st.download_button(
        label, data=lambda: to_csv_bytes(build_dataset(meta, art, X_raw, kind, Z)),
        file_name=f"{file_stem}_{'raw' if kind == RAW else 'processed'}.csv", mime="text/csv", key=f"{key}_dl",
    )


@st.cache_data(show_spinner=False, max_entries=512)
def sub_svg(smiles: str, label: str) -> str | None:
    """置換基フラグメントのSVG（結合点に label）。再描画を避けるためキャッシュ。"""
    from molforge.library.draw import substituent_svg

    return substituent_svg(smiles, label)
