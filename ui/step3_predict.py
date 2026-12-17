"""ステップ3: 物性予測・AD/不確実性評価・絞り込み"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from molforge import state
from molforge.analysis.rgroup import r_columns
from molforge.library.sa import sa_scores
from molforge.models import ad
from molforge.pipeline import predict_library
from molforge.schema import SMILES_COL, flag_known, smiles_hash
from ui import guide
from ui.common import dataset_download, features_with_progress, need, parity_plot
from ui.reliability import render_ad_threshold_evidence, uncertainty_caveat


@st.cache_data(show_spinner=False)
def _ad_scores(method: str, k: int, train_key: str, lib_key: str, _art, _lib_smiles, _Z_lib) -> np.ndarray:
    """ADスコアはk・手法ごとに1度だけ計算（閾値の変更では再計算しない）。"""
    if method == ad.AD_TANIMOTO:
        return ad.tanimoto_scores(_art.train_smiles, list(_lib_smiles), k=k)
    return _art.knn_ref.distances(_Z_lib, k=k)


def render() -> None:
    st.header("ステップ3：物性予測・AD/不確実性評価・絞り込み")
    guide.step_header(3)
    art, lib = st.session_state.get("art"), st.session_state.get("lib_df")
    if not need(art is not None, "先にステップ2でモデルを学習してください。"):
        return
    if not need(lib is not None, "予測対象ライブラリがありません。ステップ1で生成するかCSVを投入してください。"):
        return

    st.markdown(
        f"モデル: **{art.model_name}** ／ 特徴量: {', '.join(art.cfg.blocks)} ／ "
        f"CV: RMSE {art.cv.rmse:.3f}, MAE {art.cv.mae:.3f}, R² {art.cv.r2:.3f}　"
        f"対象ライブラリ: **{len(lib):,}** 分子"
    )
    with st.expander("CVの精度確認（Parity Plot）"):
        st.plotly_chart(parity_plot(art.y, art.cv.oof), width="stretch")

    if st.button("ライブラリを一括予測", type="primary"):
        smiles = lib[SMILES_COL].tolist()
        X = features_with_progress(smiles, art.cfg, "ライブラリの特徴量を計算中")
        with st.spinner("予測中…"):
            out = predict_library(art, flag_known(lib, art.train_smiles), X)
            if "SAscore" not in out:
                out["SAscore"] = sa_scores(out[SMILES_COL])
            Z = art.pipeline.named_steps["prep"].transform(X).to_numpy()
        st.session_state["pred_df"] = out
        st.session_state["pred_ctx"] = {"X_lib": X, "Z_lib": Z}
        st.session_state["selected_mol_id"] = None
        st.session_state["notices"] = []
        st.rerun()

    pred = st.session_state.get("pred_df")
    if pred is None:
        return
    ctx = st.session_state["pred_ctx"]

    # ---- AD判定 ----
    st.subheader("AD（適用範囲）判定")
    c = st.columns([2, 1, 3])
    method = c[0].radio("判定方式", [ad.AD_TANIMOTO, ad.AD_DISTANCE], horizontal=True,
                        help=guide.GLOSSARY["適用範囲 (AD)"])
    k = int(c[1].number_input("上位k平均", 1, 20, 1, help="k=1 は最大類似度 / 最近傍距離"))
    train_key = smiles_hash(art.train_smiles)
    scores = _ad_scores(method, k, train_key, smiles_hash(pred[SMILES_COL]), art, tuple(pred[SMILES_COL]), ctx["Z_lib"])
    finite = scores[np.isfinite(scores)]
    if method == ad.AD_TANIMOTO:
        lo, hi, default = 0.0, 1.0, 0.4
    else:
        hi = float(np.nanmax(finite)) if len(finite) else 1.0
        lo = 0.0
        default = ad.suggest_distance_threshold(art.knn_ref, art.Z_train, k=k)
        default = min(default, hi)
    thr = c[2].slider("閾値（即時再判定）" + ("：類似度 ≥ 閾値でAD内" if method == ad.AD_TANIMOTO else "：距離 ≤ 閾値でAD内"),
                      float(lo), float(max(hi, lo + 1e-6)), float(default), step=0.01, key=f"thr_{method}_{k}")
    view = pred.copy()
    view["ad_score"] = scores
    view["ad_method"] = method
    view["in_ad"] = ad.judge(scores, thr, method)
    st.session_state["view_df"] = view
    st.caption(f"AD内 {int(view['in_ad'].sum()):,} / {len(view):,}（{view['in_ad'].mean():.1%}）")
    if method == ad.AD_DISTANCE:
        st.caption("既定閾値 = 学習データ自身のLOO最近傍距離の95%点")
    with st.expander("この閾値の根拠（学習データのOOF誤差で検証）", expanded=False):
        render_ad_threshold_evidence(art, method, thr)

    # ---- フィルタ ----
    st.subheader("絞り込み")
    f1, f2, f3 = st.columns(3)
    y_lo, y_hi = float(view["pred_y"].min()), float(view["pred_y"].max())
    yr = f1.slider("予測物性値 pred_y", y_lo, max(y_hi, y_lo + 1e-6), (y_lo, max(y_hi, y_lo + 1e-6)))
    ad_sel = f2.radio("AD判定", ["すべて", "AD内", "AD外"], horizontal=True)
    known_sel = f3.radio("既知フラグ", ["すべて", "新規", "既知"], horizontal=True,
                         help=guide.GLOSSARY["is_known（既知フラグ）"])
    g1, g2 = st.columns(2)
    u = view["uncertainty"].dropna()
    u_max = g1.slider("不確実性の上限", 0.0, float(max(u.max(), 1e-6)) if len(u) else 1.0,
                      float(max(u.max(), 1e-6)) if len(u) else 1.0,
                      help=guide.GLOSSARY["不確実性"])
    sa = view["SAscore"].dropna()
    sa_rng = (g2.slider("SAscore 範囲", 1.0, 10.0, (1.0, 10.0), step=0.1,
                        help=guide.GLOSSARY["SAscore"]) if len(sa) else (1.0, 10.0))

    mask = view["pred_y"].between(*yr)
    mask &= view["uncertainty"].isna() | (view["uncertainty"] <= u_max)
    if ad_sel != "すべて":
        mask &= view["in_ad"] == (ad_sel == "AD内")
    if known_sel != "すべて" and "is_known" in view:
        mask &= view["is_known"] == (known_sel == "既知")
    mask &= view["SAscore"].isna() | view["SAscore"].between(*sa_rng)
    for rc in r_columns(view):
        opts = sorted(view[rc].dropna().unique().tolist())
        if opts:
            chosen = st.multiselect(f"置換基 {rc}", opts, default=[], placeholder="すべて")
            if chosen:
                mask &= view[rc].isin(chosen)
    res = view[mask]

    st.markdown(f"**該当 {len(res):,} 件** / {len(view):,}　（不確実性の算出法: `{view['uncertainty_method'].iloc[0]}`）")
    uncertainty_caveat(art)
    sort_col = st.selectbox("ソート列", ["pred_y", "uncertainty", "ad_score", "SAscore"], index=0)
    asc = st.checkbox("昇順", value=False)
    res = res.sort_values(sort_col, ascending=asc, na_position="last")
    st.session_state["filtered_df"] = res
    show_cols = [c for c in ["mol_id", SMILES_COL, *r_columns(res), "pred_y", "uncertainty", "uncertainty_method",
                             "ad_score", "in_ad", "SAscore", "is_known"] if c in res.columns]
    ev = st.dataframe(res[show_cols], width="stretch", height=380, hide_index=True,
                      on_select="rerun", selection_mode="single-row", key="pred_table")
    st.download_button("絞り込み結果をCSV出力", res.drop(columns=["r_history"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                       "filtered_predictions.csv", "text/csv")
    rows = ev.selection.rows if ev is not None else []
    if rows:
        st.session_state["selected_mol_id"] = res.iloc[rows[0]]["mol_id"]
    sel = st.session_state.get("selected_mol_id")
    if sel:
        st.success(f"選択中: {sel} — ステップ4で構造寄与を確認できます")
    else:
        st.caption("表の行を選択すると、ステップ4へ分子を連携できます。")

    with st.expander("ライブラリ全体の特徴量付きデータセットをダウンロード（予測値・AD判定を含む）"):
        meta = view.drop(columns=["r_history"], errors="ignore")
        dataset_download("ライブラリデータセットCSV", meta, art, ctx["X_lib"], "library_dataset", "dl_lib", Z=ctx["Z_lib"])
