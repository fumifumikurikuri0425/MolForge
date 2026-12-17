"""UI共通: キャッシュ付き特徴量計算、図、CSV読み込み。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from molforge.features.cache import compute_features
from molforge.features.fingerprints import FeatureConfig
from molforge.schema import SMILES_COL, normalize_table


@st.cache_data(show_spinner=False, max_entries=8)
def cached_features(smiles: tuple[str, ...], cfg_dict: dict) -> pd.DataFrame:
    """@st.cache_data（メモリ）+ ディスクキャッシュ（features/cache.py）の二段構え。"""
    return compute_features(list(smiles), FeatureConfig(**cfg_dict))


def features_with_progress(smiles: list[str], cfg: FeatureConfig, label: str = "特徴量を計算中") -> pd.DataFrame:
    with st.spinner(f"{label}（{', '.join(cfg.blocks)} / {len(smiles):,}件）。Mordredは初回に時間がかかります"):
        return cached_features(tuple(smiles), cfg.to_dict())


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
