"""ステップ2: 特徴量生成・モデル学習準備"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from molforge import state
from molforge.features.fingerprints import FeatureConfig, PRESETS
from molforge.models.regressors import MODEL_NAMES, available_models, lightgbm_available
from molforge.pipeline import train_model
from ui.common import dataset_download, features_with_progress, parity_plot, read_csv_upload


def feature_config_ui() -> FeatureConfig:
    preset = st.selectbox("特徴量プリセット", list(PRESETS) + ["カスタム"], key="preset")
    base = PRESETS.get(preset, FeatureConfig())
    custom = preset == "カスタム"
    with st.expander("カスタム設定", expanded=custom):
        st.caption("プリセット選択時は読み取り専用です。変更するには「カスタム」を選んでください。")
        morgan = st.checkbox("Morgan Fingerprint", value=base.morgan, disabled=not custom)
        c = st.columns(3)
        radius = c[0].number_input("radius", 1, 6, base.morgan_radius, disabled=not custom)
        nbits = c[1].selectbox("nBits", [512, 1024, 2048, 4096], index=[512, 1024, 2048, 4096].index(base.morgan_nbits), disabled=not custom)
        count = c[2].radio("種別", ["Bit", "Count"], index=int(base.morgan_count), horizontal=True, disabled=not custom) == "Count"
        maccs = st.checkbox("MACCS Keys（166bit）", value=base.maccs, disabled=not custom)
        rdk = st.checkbox("RDKit Fingerprint（2048bit）", value=base.rdkit_fp, disabled=not custom)
        mord = st.checkbox("Mordred 記述子（2Dのみ）", value=base.mordred, disabled=not custom)
    if not custom:
        return base
    return FeatureConfig(morgan=morgan, morgan_radius=int(radius), morgan_nbits=int(nbits), morgan_count=count,
                         maccs=maccs, rdkit_fp=rdk, mordred=mord)


def render() -> None:
    st.header("ステップ2：特徴量生成・モデル学習準備")

    st.subheader("① 学習データ（SMILES＋物性）")
    c = st.columns([3, 1])
    f = c[0].file_uploader("学習データCSV", type="csv", key="train_csv")
    if c[1].button("サンプルデータを使う"):
        raw = pd.read_csv("data/sample_train.csv")
        from molforge.schema import normalize_table

        df, _ = normalize_table(raw, "smiles", id_prefix="T")
        state.set_train(df)
        st.rerun()
    if f is not None:
        df = read_csv_upload(f, "train", "T", require_target=True)
        if df is not None and st.button("この学習データを採用", type="primary"):
            state.set_train(df)
            st.rerun()

    train = st.session_state.get("train_df")
    if train is None:
        st.info("学習データを読み込んでください。")
        st.caption(
            "「サンプルデータを使う」= パラ二置換ベンゼン150分子。物性 y は **RDKit計算のCrippen logP（脂溶性）＋ノイズ(σ=0.15)** "
            "による擬似値で、実測値ではありません（動作確認用）。"
        )
        return
    st.success(f"学習データ: {len(train):,} 件（y: 平均 {train['y'].mean():.3g} / 範囲 {train['y'].min():.3g}〜{train['y'].max():.3g}）")
    with st.expander("学習データのプレビュー（y = 目的変数＝予測対象の物性）"):
        st.dataframe(train, width="stretch", height=250, hide_index=True)
        if train["mol_id"].iloc[0].startswith("T") and len(train) == 150 and "サンプル" not in st.session_state.get("_note", ""):
            st.caption("サンプルデータ使用時: y は Crippen logP＋ノイズの擬似値（実測値ではありません）。")
    if st.session_state.get("lib_df") is not None:
        n = int(st.session_state["lib_df"]["canonical_smiles"].isin(set(train["canonical_smiles"])).sum())
        st.caption(f"ライブラリのうち学習データと一致する分子: {n} 件（Step3で is_known として残します）")

    st.subheader("② 特徴量")
    cfg = feature_config_ui()
    if not cfg.blocks:
        st.error("特徴量セットを1つ以上選択してください")
        return

    st.subheader("③ モデル構築・交差検証")
    ok, why = lightgbm_available()
    if not ok:
        st.warning(f"LightGBM は利用できないため選択肢から除外しています（{why}）。macOSでは `brew install libomp` が必要です。")
    c = st.columns(4)
    model_name = c[0].selectbox("モデル", available_models())
    k = c[1].number_input("CV分割数 K", 2, 20, 5)
    seed = c[2].number_input("乱数シード", 0, 10_000, 42)
    max_missing = c[3].slider("欠損率の上限（超過列は除外）", 0.0, 1.0, 0.3, 0.05)
    if model_name == "GPR" and len(train) > 3000:
        st.warning("GPRは学習データが多いと計算量が急増します（O(N³)）")

    if st.button("特徴量生成 → 学習・CV実行", type="primary"):
        X = features_with_progress(train["canonical_smiles"].tolist(), cfg, "学習データの特徴量を計算中")
        with st.spinner("交差検証と最終モデル学習中…"):
            art = train_model(model_name, cfg, train["mol_id"].tolist(), train["canonical_smiles"].tolist(),
                              train["y"].values, X, n_splits=int(k), seed=int(seed), max_missing=max_missing)
        state.set_artifact(art)
        st.rerun()

    art = st.session_state.get("art")
    if art is None:
        return
    st.divider()
    st.markdown(f"### 結果: {art.model_name} / 特徴量 {', '.join(art.cfg.blocks)}")
    m = st.columns(4)
    m[0].metric("RMSE", f"{art.cv.rmse:.3f}")
    m[1].metric("MAE", f"{art.cv.mae:.3f}")
    m[2].metric("R²", f"{art.cv.r2:.3f}")
    m[3].metric("前処理後の特徴量数", f"{len(art.feature_names):,}")
    l, r = st.columns(2)
    l.plotly_chart(parity_plot(art.y, art.cv.oof), width="stretch")
    r.markdown("**Fold別指標**")
    r.dataframe(art.cv.fold_metrics.round(4), width="stretch", hide_index=True)
    st.caption("精度を確認したら、ステップ3で予測対象ライブラリへ一括予測します。")

    with st.expander("学習データセット（SMILES＋物性＋特徴量）をダウンロード"):
        meta = pd.DataFrame({"mol_id": art.train_ids, "canonical_smiles": art.train_smiles, "y": art.y})
        dataset_download("学習データセットCSV", meta, art, art.X_train, "train_dataset", "dl_train", Z=art.Z_train)
