"""信頼性の検証UI: 不確実性・ADが実際の誤差と対応しているかを見せる。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from molforge.models import ad as ad_mod
from molforge.models.validation import (
    HIGHER_IS_SAFER,
    LOWER_IS_SAFER,
    Reliability,
    at_threshold,
    error_coverage_curve,
    reliability,
)

BASIS = "基準は out-of-fold 予測の絶対誤差（学習に使っていない予測の誤差）です。"


def _verdict_box(r: Reliability, subject: str) -> None:
    msg = f"**{subject}**: Spearman ρ = {r.rho:+.3f}（n={r.n}） — {r.verdict}"
    if r.is_weak:
        st.warning(msg + "\n\nこの指標での絞り込みは、実際の誤差を減らさない可能性があります。")
    else:
        st.success(msg)


def _scatter(score: np.ndarray, err: np.ndarray, xlabel: str, direction: str) -> go.Figure:
    """散布図にビン平均の折れ線を重ねる（傾向が目で追えるように）。"""
    ok = np.isfinite(score) & np.isfinite(err)
    s, e = score[ok], err[ok]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s, y=e, mode="markers", name="分子", marker=dict(size=6, opacity=0.5)))
    if len(s) >= 12 and not np.allclose(s, s[0]):
        try:
            bins = pd.qcut(s, min(8, len(s) // 4), duplicates="drop")
            g = pd.DataFrame({"s": s, "e": e, "b": bins}).groupby("b", observed=True)
            fig.add_trace(go.Scatter(x=g["s"].mean(), y=g["e"].mean(), mode="lines+markers",
                                     name="ビン平均", line=dict(color="crimson", width=3)))
        except ValueError:
            pass
    note = "右ほど信頼できるはず" if direction == HIGHER_IS_SAFER else "右ほど危ないはず"
    fig.update_layout(height=340, margin=dict(t=30, b=10), yaxis_title="絶対誤差",
                      xaxis_title=f"{xlabel}（{note}）", legend=dict(orientation="h", y=1.12))
    return fig


def reliability_block(score: np.ndarray, err: np.ndarray, subject: str, xlabel: str, direction: str) -> None:
    r = reliability(score, err, direction)
    _verdict_box(r, subject)
    if r.quartiles.empty:
        st.caption("区分別の集計ができませんでした（スコアの変動が小さすぎます）。")
        return
    l, rcol = st.columns([3, 2])
    l.plotly_chart(_scatter(np.asarray(score, float), np.asarray(err, float), xlabel, direction), width="stretch")
    rcol.markdown("**区分別の実際の誤差**")
    rcol.dataframe(r.quartiles.round(3), hide_index=True, width="stretch")
    rcol.caption(
        "指標が効いていれば、上の行ほど誤差が小さくなります。"
        "順序がばらついていれば、その指標は当てになりません。"
    )


def render_training_reliability(art) -> None:
    """ステップ2: 学習データのOOF予測で、不確実性とADを検証する。"""
    cv = art.cv
    if not cv.has_reliability:
        st.info("この学習結果には検証用データがありません。再学習してください。")
        return
    err = cv.abs_error
    st.caption(BASIS + f" モデル: {art.model_name} / 不確実性の算出法: `{cv.uncertainty_method}`")

    reliability_block(cv.oof_uncertainty, err, "不確実性", "不確実性", LOWER_IS_SAFER)
    st.divider()
    reliability_block(cv.oof_ad_tanimoto, err, "AD（Tanimoto類似度）", "学習データとの最大類似度", HIGHER_IS_SAFER)
    st.divider()
    reliability_block(cv.oof_ad_distance, err, "AD（特徴量空間kNN距離）", "最近傍距離", LOWER_IS_SAFER)
    st.caption(
        "ADスコアは各foldの学習側のみを基準に算出しています（全データ基準だと分子自身が最近傍になり、"
        "ADが過度に楽観的になるため）。"
    )


def uncertainty_caveat(art) -> None:
    """不確実性で絞り込む場所に、その指標が効いているかを一行で添える。"""
    cv = art.cv
    if not cv.has_reliability or cv.oof_uncertainty is None:
        return
    r = reliability(cv.oof_uncertainty, cv.abs_error, LOWER_IS_SAFER)
    if r.is_weak:
        st.caption(
            f"⚠️ 不確実性は学習データ上で実際の誤差とほぼ対応していません（ρ={r.rho:+.3f}）。"
            "この列での絞り込みは誤差を減らさない可能性があります（ステップ2の「信頼性の検証」参照）。"
        )
    else:
        st.caption(f"不確実性は実際の誤差と対応しています（ρ={r.rho:+.3f}）。絞り込みの判断材料に使えます。")


def render_ad_threshold_evidence(art, method: str, threshold: float) -> None:
    """ステップ3: いま選んでいるAD閾値が学習データ基準でどう効くかを示す。"""
    cv = art.cv
    if not cv.has_reliability:
        return
    if method == ad_mod.AD_TANIMOTO:
        score, direction, xlab = cv.oof_ad_tanimoto, HIGHER_IS_SAFER, "閾値（類似度）"
    else:
        score, direction, xlab = cv.oof_ad_distance, LOWER_IS_SAFER, "閾値（距離）"
    if score is None or not np.isfinite(score).any():
        return
    err = cv.abs_error
    curve = error_coverage_curve(score, err, direction)
    if curve.empty:
        return
    point = at_threshold(curve, threshold, direction)
    r = reliability(score, err, direction)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["threshold"], y=curve["RMSE"], name="AD内のRMSE", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=curve["threshold"], y=curve["coverage"], name="AD内の割合", mode="lines",
                             yaxis="y2", line=dict(dash="dot")))
    fig.add_vline(x=threshold, line=dict(color="crimson", width=2),
                  annotation_text="現在の閾値", annotation_position="top")
    fig.update_layout(
        height=320, margin=dict(t=40, b=10), xaxis_title=xlab,
        yaxis=dict(title="RMSE（学習データのOOF）"),
        yaxis2=dict(title="AD内の割合", overlaying="y", side="right", range=[0, 1], tickformat=".0%"),
        legend=dict(orientation="h", y=1.15),
    )
    st.plotly_chart(fig, width="stretch")
    if point:
        st.caption(
            f"この閾値なら、学習データ基準で **AD内の RMSE {point['RMSE']:.3f}**（全体 {cv.rmse:.3f}）、"
            f"学習データの **{point['coverage']:.0%}** が AD内に残ります。"
        )
    if r.is_weak:
        st.warning(
            f"ただし AD スコアと実際の誤差の相関は弱く（ρ={r.rho:+.3f}）、"
            "この閾値を厳しくしても誤差はあまり減りません。ステップ2の「信頼性の検証」も確認してください。"
        )
