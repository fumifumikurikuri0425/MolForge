"""st.session_state の軽量UI状態と、上流変更時の下流クリア（整合性管理）。

依存関係（上流 → 下流）:
  lib_df           → pred_df, selected_mol_id, filters
  train_df / art   → pred_df, selected_mol_id, filters
  (art は train_df・特徴量設定・モデル設定が変わると無効)
"""
from __future__ import annotations

from typing import Any

import streamlit as st

from molforge.schema import smiles_hash

# キー → 変更時に無効化する下流キー
DOWNSTREAM: dict[str, list[str]] = {
    "lib_df": ["pred_df", "pred_ctx", "view_df", "filtered_df", "selected_mol_id", "filters"],
    "train_df": ["art", "pred_df", "pred_ctx", "view_df", "filtered_df", "selected_mol_id", "filters"],
    "art": ["pred_df", "pred_ctx", "view_df", "filtered_df", "selected_mol_id", "filters"],
}

LABELS = {
    "pred_df": "予測結果",
    "art": "学習済みモデル",
    "selected_mol_id": "選択分子",
    "filters": "フィルタ条件",
}


def init() -> None:
    defaults: dict[str, Any] = {
        "step": 0,  # 起動時はホーム画面
        "lib_df": None,
        "lib_meta": None,
        "train_df": None,
        "train_is_sample": False,
        "art": None,
        "pred_df": None,
        "pred_ctx": None,
        "view_df": None,
        "filtered_df": None,
        "selected_mol_id": None,
        "filters": None,
        "notices": [],
        "hash_lib": None,
        "hash_train": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _clear_downstream(key: str) -> None:
    cleared = []
    for d in DOWNSTREAM.get(key, []):
        if st.session_state.get(d) is not None:
            cleared.append(LABELS.get(d, d))
        st.session_state[d] = None
    if cleared:
        st.session_state["notices"] = [
            f"上流の変更により次の結果をクリアしました（要更新）: {'、'.join(cleared)}"
        ]


def set_library(df, meta: dict | None = None) -> None:
    """ライブラリ(ステップ1生成物 or CSV)を設定。内容が変わったときだけ下流をクリア。"""
    h = smiles_hash(df["canonical_smiles"]) if df is not None else None
    changed = h != st.session_state.get("hash_lib")
    st.session_state["lib_df"] = df
    st.session_state["lib_meta"] = meta  # 生成条件（母骨格・配位子）。CSV投入ならNone
    st.session_state["hash_lib"] = h
    if changed:
        _clear_downstream("lib_df")


def set_train(df, is_sample: bool = False) -> None:
    h = None if df is None else smiles_hash(df["canonical_smiles"]) + smiles_hash(df["y"].astype(str))
    changed = h != st.session_state.get("hash_train")
    st.session_state["train_df"] = df
    st.session_state["train_is_sample"] = is_sample  # 擬似データの注記を出すか
    st.session_state["hash_train"] = h
    if changed:
        _clear_downstream("train_df")


def set_artifact(art) -> None:
    st.session_state["art"] = art
    _clear_downstream("art")


def show_notices() -> None:
    for n in st.session_state.get("notices", []):
        st.warning(n)
