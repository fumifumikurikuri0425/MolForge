"""回帰モデル（Ridge / Random Forest / LightGBM / GPR）と前処理込みPipelineの構築。"""
from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from molforge.features.preprocess import make_preprocessor

MODEL_NAMES = ["Ridge", "Random Forest", "LightGBM", "GPR"]


def lightgbm_available() -> tuple[bool, str]:
    """LightGBM が import・実行可能か（macOSでlibomp未導入だと失敗する）。"""
    try:
        import lightgbm  # noqa: F401
        import numpy as np

        lightgbm.LGBMRegressor(n_estimators=1, verbose=-1).fit(np.random.rand(10, 2), np.random.rand(10))
        return True, ""
    except Exception as e:  # OSError(dlopen) 等
        return False, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"


def available_models() -> list[str]:
    return MODEL_NAMES if lightgbm_available()[0] else [m for m in MODEL_NAMES if m != "LightGBM"]


def make_model(name: str, seed: int = 42, **params):
    if name == "Ridge":
        return Ridge(alpha=params.get("alpha", 10.0), random_state=seed)
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=params.get("n_estimators", 300), n_jobs=-1, random_state=seed
        )
    if name == "LightGBM":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=params.get("n_estimators", 400),
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=5,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
    if name == "GPR":
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(10.0, (1e-1, 1e4)) + WhiteKernel(0.1, (1e-5, 1e1))
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed, n_restarts_optimizer=0)
    raise ValueError(f"未対応のモデル: {name}")


def make_pipeline(name: str, seed: int = 42, max_missing: float = 0.3, scale: bool = True, **params) -> Pipeline:
    """前処理(prep) + モデル(model)。CVでは fold ごとに prep も再fitされる。"""
    return Pipeline(
        [("prep", make_preprocessor(max_missing=max_missing, scale=scale)), ("model", make_model(name, seed, **params))]
    )
