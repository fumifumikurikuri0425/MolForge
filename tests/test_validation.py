"""信頼性の検証（不確実性・ADが実際の誤差と対応しているか）のテスト。"""
import numpy as np
import pandas as pd
import pytest

from molforge.models.validation import (
    HIGHER_IS_SAFER,
    LOWER_IS_SAFER,
    at_threshold,
    error_coverage_curve,
    reliability,
)

rng = np.random.default_rng(0)


def test_rho_high_when_score_tracks_error():
    score = rng.uniform(0, 1, 400)
    err = score * 2 + rng.normal(0, 0.05, 400)  # スコアが大きいほど誤差が大きい
    r = reliability(score, np.abs(err), LOWER_IS_SAFER)
    assert r.rho > 0.9 and not r.is_weak
    # 四分位は「安全側→危険側」で誤差が単調に増えるはず
    assert r.quartiles["平均|誤差|"].is_monotonic_increasing


def test_rho_near_zero_when_score_is_noise():
    score = rng.uniform(0, 1, 400)
    err = np.abs(rng.normal(0, 1, 400))  # 無関係
    r = reliability(score, err, LOWER_IS_SAFER)
    assert abs(r.rho) < 0.2 and r.is_weak
    assert "機能していません" in r.verdict


def test_direction_is_flipped_for_similarity():
    """Tanimotoは「大きいほど安全」。向きを揃えて正の相関として扱えること。"""
    sim = rng.uniform(0, 1, 300)
    err = (1 - sim) * 2 + rng.normal(0, 0.05, 300)  # 類似度が低いほど誤差が大きい
    good = reliability(sim, np.abs(err), HIGHER_IS_SAFER)
    bad = reliability(sim, np.abs(err), LOWER_IS_SAFER)  # 向きを間違えた場合
    assert good.rho > 0.9
    assert bad.rho < -0.9


def test_constant_score_is_undecidable():
    r = reliability(np.ones(50), np.abs(rng.normal(0, 1, 50)), LOWER_IS_SAFER)
    assert not np.isfinite(r.rho) and r.is_weak
    assert "判定不能" in r.verdict


def test_coverage_curve_is_monotonic_and_error_drops():
    score = rng.uniform(0, 1, 400)
    err = np.abs(score * 2 + rng.normal(0, 0.1, 400))
    curve = error_coverage_curve(score, err, LOWER_IS_SAFER)
    assert not curve.empty
    # 閾値を緩める(大きくする)ほど採用率は上がる = 単調非減少
    assert (curve["coverage"].diff().dropna() >= -1e-9).all()
    # ADが効いているデータなら、厳しい閾値ほどRMSEは小さい
    assert curve["RMSE"].iloc[0] < curve["RMSE"].iloc[-1]


def test_at_threshold_picks_nearest_point():
    curve = error_coverage_curve(rng.uniform(0, 1, 200), np.abs(rng.normal(0, 1, 200)), LOWER_IS_SAFER)
    p = at_threshold(curve, 0.5, LOWER_IS_SAFER)
    assert p is not None and abs(p["threshold"] - 0.5) <= curve["threshold"].diff().abs().max()


def test_empty_input_returns_empty_curve():
    assert error_coverage_curve(np.array([]), np.array([]), LOWER_IS_SAFER).empty
    assert at_threshold(pd.DataFrame(), 0.5) is None
