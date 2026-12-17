"""ステップ2: 特徴量生成・モデル学習準備"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from molforge import state
from molforge.features.fingerprints import FeatureConfig, PRESETS
from molforge.models.regressors import available_models, lightgbm_available
from molforge.persistence import estimate_size_mb, load_artifact, save_artifact
from molforge.pipeline import train_model
from ui import guide
from ui.common import dataset_download, features_with_progress, parity_plot, read_csv_upload
from ui.reliability import render_training_reliability


def feature_config_ui() -> FeatureConfig:
    preset = st.selectbox("特徴量プリセット", list(PRESETS) + ["カスタム"], key="preset",
                          help=guide.FEATURE_HELP)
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


PICKLE_WARNING = (
    "⚠️ モデルファイルの読み込みは、その中身のコードを実行しうる形式（pickle）です。"
    "**自分が保存したファイルだけ**を読み込んでください。"
)


def _load_model_ui() -> None:
    with st.expander("保存したモデルを読み込む"):
        st.warning(PICKLE_WARNING)
        up = st.file_uploader("モデルファイル（.joblib）", type=["joblib"], key="model_file")
        if up is None:
            return
        try:
            art, summary = load_artifact(up.getvalue())
        except Exception as e:
            st.error(f"読み込めませんでした: {e}")
            return
        st.json(summary, expanded=False)
        st.caption(
            f"{summary.get('model_name')} / 特徴量 {', '.join(summary.get('feature_blocks', []))} / "
            f"学習 {summary.get('n_train')} 件 / 保存 {summary.get('saved_at')}"
        )
        if st.button("このモデルを採用", type="primary", key="adopt_model"):
            state.set_artifact(art)
            st.success("モデルを読み込みました。ステップ3で予測できます。")
            st.rerun()


def _save_model_ui(art) -> None:
    with st.expander("学習済みモデルを保存（次回は学習せずに読み込める）"):
        size = estimate_size_mb(art)
        st.caption(
            f"学習データの特徴量も同梱するため、AD判定・不確実性・SHAPまで再現できます"
            f"（圧縮前の目安 {size:.1f} MB）。"
        )
        st.download_button(
            "モデルを保存（.joblib）",
            data=lambda: save_artifact(art),
            file_name=f"molforge_{art.model_name.replace(' ', '')}_{len(art.train_smiles)}.joblib",
            mime="application/octet-stream", key="dl_model",
        )


def render() -> None:
    st.header("ステップ2：特徴量生成・モデル学習準備")
    guide.step_header(2)

    st.subheader("① 学習データ（SMILES＋物性）")
    c = st.columns([3, 1])
    f = c[0].file_uploader("学習データCSV", type="csv", key="train_csv")
    if c[1].button("サンプルデータを使う"):
        from molforge.schema import SAMPLE_TRAIN_CSV, normalize_table

        raw = pd.read_csv(SAMPLE_TRAIN_CSV)
        df, _ = normalize_table(raw, "smiles", id_prefix="T")
        state.set_train(df, is_sample=True)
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
        if st.session_state.get("train_is_sample"):
            st.caption("サンプルデータ使用中: y は Crippen logP＋ノイズの擬似値で、実測値ではありません。")
    if st.session_state.get("lib_df") is not None:
        n = int(st.session_state["lib_df"]["canonical_smiles"].isin(set(train["canonical_smiles"])).sum())
        st.caption(f"ライブラリのうち学習データと一致する分子: {n} 件（Step3で is_known として残します）")

    st.subheader("② 特徴量")
    cfg = feature_config_ui()
    if not cfg.blocks:
        st.error("特徴量セットを1つ以上選択してください")
        return

    _load_model_ui()

    st.subheader("③ モデル構築・交差検証")
    ok, why = lightgbm_available()
    if not ok:
        st.warning(f"LightGBM は利用できないため選択肢から除外しています（{why}）。macOSでは `brew install libomp` が必要です。")
    c = st.columns(4)
    model_name = c[0].selectbox("モデル", available_models(), help=guide.MODEL_HELP)
    k = c[1].number_input("CV分割数 K", 2, 20, 5, help=guide.GLOSSARY["交差検証 (CV)"])
    seed = c[2].number_input("乱数シード", 0, 10_000, 42)
    max_missing = c[3].slider("欠損率の上限（超過列は除外）", 0.0, 1.0, 0.3, 0.05,
                              help="学習データでこの割合を超えて値が欠けている特徴量を除外します。Mordred記述子は一部の分子で計算できないことがあります。")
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
    l.caption(guide.GLOSSARY["Parity Plot"])
    r.markdown("**Fold別指標**")
    r.dataframe(art.cv.fold_metrics.round(4), width="stretch", hide_index=True)
    st.caption("精度を確認したら、ステップ3で予測対象ライブラリへ一括予測します。")

    st.subheader("④ 信頼性の検証")
    st.caption(
        "ステップ3で使う「不確実性」と「AD判定」が、**このデータで実際の誤差と対応しているか**を確認します。"
        "対応していない指標で絞り込んでも、誤差は減りません。"
    )
    with st.expander("不確実性・ADが機能しているかを見る", expanded=False):
        render_training_reliability(art)

    with st.expander("学習データセット（SMILES＋物性＋特徴量）をダウンロード"):
        meta = pd.DataFrame({"mol_id": art.train_ids, "canonical_smiles": art.train_smiles, "y": art.y})
        dataset_download("学習データセットCSV", meta, art, art.X_train, "train_dataset", "dl_train", Z=art.Z_train)

    _save_model_ui(art)
