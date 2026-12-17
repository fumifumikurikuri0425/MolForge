"""MolForge — 分子設計・物性予測支援アプリ（Streamlit）"""
import streamlit as st

from molforge import state
from ui import home, step1_library, step2_features, step3_predict, step4_analysis

st.set_page_config(page_title="MolForge", page_icon="⚗️", layout="wide")
state.init()

STEPS = {
    0: ("🏠 ホーム", home),
    1: ("① ライブラリ構築", step1_library),
    2: ("② 特徴量・モデル学習", step2_features),
    3: ("③ 予測・AD・絞り込み", step3_predict),
    4: ("④ 構造解析・寄与可視化", step4_analysis),
}

# 画面側から要求された移動を、radio(key="step") を作る前に反映する
_pending = st.session_state.pop("goto_step", None)
if _pending is not None:
    st.session_state["step"] = _pending

with st.sidebar:
    st.title("⚗️ MolForge")
    step = st.radio("ワークフロー", list(STEPS), format_func=lambda k: STEPS[k][0], key="step")
    st.divider()
    lib, train, art, pred = (st.session_state.get(k) for k in ("lib_df", "train_df", "art", "pred_df"))
    st.caption("状態")
    st.write(f"{'✅' if lib is not None else '⬜'} ライブラリ" + (f"（{len(lib):,}）" if lib is not None else ""))
    st.write(f"{'✅' if train is not None else '⬜'} 学習データ" + (f"（{len(train):,}）" if train is not None else ""))
    st.write(f"{'✅' if art is not None else '⬜'} 学習済みモデル")
    st.write(f"{'✅' if pred is not None else '⬜'} 予測結果")
    if st.button("全状態をリセット"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

state.show_notices()
STEPS[step][1].render()
st.session_state["notices"] = []


def _go(n: int) -> None:
    # コールバック内ならウィジェット(key="step")の値を安全に書き換えられる
    st.session_state["step"] = n


st.divider()
prev_col, _, next_col = st.columns([1, 4, 1])
if step > min(STEPS):
    prev_col.button(f"← {STEPS[step - 1][0]}", on_click=_go, args=(step - 1,), key="btn_prev", width="stretch")
if step < max(STEPS):
    next_col.button("次のステップへ →", on_click=_go, args=(step + 1,), key="btn_next", type="primary", width="stretch",
                    help=f"次: {STEPS[step + 1][0]}")
