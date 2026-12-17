"""信頼性の検証: 不確実性・ADスコアが「実際の誤差」と対応しているかを測る。

基準となる誤差は常に out-of-fold 予測の絶対誤差（学習に使っていない予測の誤差）。
これが無ければ、不確実性もAD閾値も根拠のない数字でしかない。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# スコアの向き。AD類似度だけが「大きいほど信頼できる」
HIGHER_IS_SAFER = "higher_is_safer"  # Tanimoto類似度
LOWER_IS_SAFER = "lower_is_safer"  # kNN距離、不確実性

# この値を下回ったら「指標として機能していない」と警告する
WEAK_RHO = 0.2


@dataclass
class Reliability:
    rho: float  # Spearman相関（符号は「スコアが大きい→誤差が大きい」が正になるよう揃える）
    p_value: float
    quartiles: pd.DataFrame  # 四分位別の件数・平均|誤差|・RMSE
    n: int
    direction: str

    @property
    def is_weak(self) -> bool:
        return not np.isfinite(self.rho) or self.rho < WEAK_RHO

    @property
    def verdict(self) -> str:
        if not np.isfinite(self.rho):
            return "判定不能（スコアに変動がありません）"
        if self.rho < WEAK_RHO:
            return "このデータでは誤差の指標として機能していません"
        if self.rho < 0.4:
            return "弱いながら誤差と対応しています"
        return "誤差とよく対応しています"


def _aligned(score: np.ndarray, abs_error: np.ndarray, direction: str):
    """「大きいほど誤差が大きい」向きに揃えた有限値のみを返す。"""
    s = np.asarray(score, dtype=float)
    e = np.asarray(abs_error, dtype=float)
    ok = np.isfinite(s) & np.isfinite(e)
    s, e = s[ok], e[ok]
    if direction == HIGHER_IS_SAFER:
        s = -s  # 類似度が高い=安全 → 符号反転で「高い=危ない」に揃える
    return s, e


def reliability(score: np.ndarray, abs_error: np.ndarray, direction: str = LOWER_IS_SAFER) -> Reliability:
    """スコアと実際の誤差の対応を Spearman 相関と四分位で評価する。"""
    s, e = _aligned(score, abs_error, direction)
    if len(s) < 4 or np.allclose(s, s[0]):
        return Reliability(float("nan"), float("nan"), pd.DataFrame(), len(s), direction)
    r = spearmanr(s, e)
    try:
        q = pd.qcut(s, 4, labels=["安全側 25%", "やや安全", "やや危険", "危険側 25%"], duplicates="drop")
    except ValueError:
        return Reliability(float(r.statistic), float(r.pvalue), pd.DataFrame(), len(s), direction)
    g = pd.DataFrame({"bin": q, "err": e}).groupby("bin", observed=True)["err"]
    table = pd.DataFrame({
        "区分": g.count().index.astype(str),
        "件数": g.count().values,
        "平均|誤差|": g.mean().values,
        "RMSE": g.apply(lambda v: float(np.sqrt((v ** 2).mean()))).values,
    })
    return Reliability(float(r.statistic), float(r.pvalue), table, len(s), direction)


def error_coverage_curve(
    score: np.ndarray,
    abs_error: np.ndarray,
    direction: str = LOWER_IS_SAFER,
    n_points: int = 40,
) -> pd.DataFrame:
    """閾値を掃引し、採用される分子の割合(coverage)とその部分集合のRMSEを返す。

    AD閾値を決める根拠。閾値を厳しくするほど coverage は下がり、
    ADが機能していれば RMSE も下がる。下がらなければADは効いていない。
    """
    s_raw = np.asarray(score, dtype=float)
    e = np.asarray(abs_error, dtype=float)
    ok = np.isfinite(s_raw) & np.isfinite(e)
    s_raw, e = s_raw[ok], e[ok]
    if len(s_raw) == 0:
        return pd.DataFrame(columns=["threshold", "coverage", "n_kept", "RMSE"])

    thresholds = np.unique(np.quantile(s_raw, np.linspace(0, 1, n_points)))
    rows = []
    for t in thresholds:
        keep = s_raw >= t if direction == HIGHER_IS_SAFER else s_raw <= t
        if keep.sum() < 2:
            continue
        kept = e[keep]
        rows.append({
            "threshold": float(t),
            "coverage": float(keep.mean()),
            "n_kept": int(keep.sum()),
            "RMSE": float(np.sqrt((kept ** 2).mean())),
            "MAE": float(kept.mean()),
        })
    return pd.DataFrame(rows)


def at_threshold(curve: pd.DataFrame, threshold: float, direction: str = LOWER_IS_SAFER) -> dict | None:
    """曲線から、指定した閾値にいちばん近い点を取り出す（UIの現在位置表示用）。"""
    if curve.empty:
        return None
    i = int((curve["threshold"] - threshold).abs().idxmin())
    return curve.loc[i].to_dict()
