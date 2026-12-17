"""ホーム画面: 何ができるか・利用シーン・用意するもの、そしてワンクリックのデモ。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from molforge import state
from molforge.features.cache import compute_features
from molforge.features.fingerprints import FeatureConfig
from molforge.library.builder import build_library
from molforge.library.sa import sa_scores
from molforge.pipeline import predict_library, train_model
from molforge.schema import SMILES_COL, flag_known, normalize_table
from ui import guide

DEMO_SCAFFOLD = "c1([*:1])ccc([*:2])cc1"
DEMO_LIGANDS = {
    "R1": ["*C", "*CC", "*C(C)C", "*O", "*OC", "*F", "*Cl", "*C(F)(F)F", "*C#N"],
    "R2": ["*C", "*O", "*OC", "*F", "*N", "*c1ccccc1"],
}
DEMO_MODEL = "Random Forest"


def _run_demo() -> None:
    """サンプルデータでステップ1〜3を一気に実行し、全ステップ分の状態を用意する。"""
    cfg = FeatureConfig()
    bar = st.progress(0.0, text="サンプルの学習データを読み込み中…")

    raw = pd.read_csv("data/sample_train.csv")
    train, _ = normalize_table(raw, "smiles", id_prefix="T")
    state.set_train(train, is_sample=True)

    bar.progress(0.2, text="候補ライブラリを生成中…")
    lib, rep, _ = build_library(DEMO_SCAFFOLD, DEMO_LIGANDS, set(train[SMILES_COL]))
    if rep.errors:
        bar.empty()
        st.error("デモ用ライブラリの生成に失敗しました: " + " / ".join(rep.errors))
        return
    lib["SAscore"] = sa_scores(lib[SMILES_COL])
    state.set_library(lib, meta={"scaffold": DEMO_SCAFFOLD, "ligands": DEMO_LIGANDS})

    bar.progress(0.4, text="特徴量を計算し、モデルを学習中…")
    X = compute_features(train[SMILES_COL].tolist(), cfg)
    art = train_model(
        DEMO_MODEL, cfg, train["mol_id"].tolist(), train[SMILES_COL].tolist(),
        train["y"].values, X, n_splits=5,
    )
    state.set_artifact(art)

    bar.progress(0.8, text="候補ライブラリを一括予測中…")
    X_lib = compute_features(lib[SMILES_COL].tolist(), cfg)
    pred = predict_library(art, flag_known(lib, art.train_smiles), X_lib)
    if "SAscore" not in pred:
        pred["SAscore"] = sa_scores(pred[SMILES_COL])
    Z_lib = art.pipeline.named_steps["prep"].transform(X_lib).to_numpy()

    # ステップ3の予測実行部と同じ形で設定する（両方揃わないとステップ4が動かない）
    st.session_state["pred_df"] = pred
    st.session_state["pred_ctx"] = {"X_lib": X_lib, "Z_lib": Z_lib}
    st.session_state["selected_mol_id"] = None
    st.session_state["notices"] = []
    st.session_state["demo_ran"] = True
    # サイドバーの radio(key="step") は既に生成済みなので直接は書き換えられない。
    # app.py が次の実行の冒頭（ウィジェット生成前）に反映する。
    st.session_state["goto_step"] = 2
    bar.empty()


def render() -> None:
    st.header("⚗️ MolForge")
    st.markdown(guide.ONE_LINER)

    st.subheader("こんなときに使います")
    for i, uc in enumerate(guide.USE_CASES, start=1):
        with st.container(border=True):
            st.markdown(f"**{i}. {uc['title']}**")
            st.caption(f"**状況**　{uc['situation']}")
            st.caption(f"**MolForgeでやること**　{uc['do']}")
            st.caption(f"**得られるもの**　{uc['get']}")
    st.info(guide.COMMON_VALUE)

    st.subheader("まず動かしてみる")
    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("サンプルで動かしてみる", type="primary", width="stretch", key="run_demo"):
            _run_demo()
            st.rerun()
    c2.caption(
        "同梱のサンプルデータで、候補生成からモデル学習・一括予測までを一度に実行します"
        "（数秒）。終わるとステップ2に移動し、各ステップに見どころの案内が出ます。"
    )
    st.caption(f"※ {guide.SAMPLE_CAVEAT}")

    left, right = st.columns(2)
    with left:
        st.subheader("用意するもの")
        st.markdown(guide.DATA_REQUIREMENTS)
    with right:
        st.subheader("得られるもの")
        for o in guide.OUTCOMES:
            st.markdown(f"- {o}")
        st.subheader("4ステップの流れ")
        for n, g in guide.STEP_GUIDE.items():
            st.markdown(f"**ステップ{n}**　{g['do']}")
        st.caption(
            "自分のデータを使う場合は、**ステップ2（学習データの読み込み）から始めるのが確実**です。"
            "候補リストに既知フラグを正しく付けるために、先に学習データを読み込んでおきます。"
        )

    with st.expander("用語の説明"):
        guide.render_glossary()
