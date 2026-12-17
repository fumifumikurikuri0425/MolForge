"""学習データ基準の前処理。sklearn Pipeline として組み、CVのfold内でfitすることでリークを防ぐ。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class InfToNan(BaseEstimator, TransformerMixin):
    """±inf を NaN にする。"""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(getattr(X, "columns", range(np.shape(X)[1])), dtype=object)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isinf(arr), np.nan, arr)
        return pd.DataFrame(arr, columns=self.feature_names_in_)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class MissingRateFilter(BaseEstimator, TransformerMixin):
    """学習データでの欠損率が max_missing を超える列を除外する。"""

    def __init__(self, max_missing: float = 0.3):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        rate = df.isna().mean().to_numpy()
        self.keep_ = rate <= self.max_missing
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=self.feature_names_in_)
        return df.loc[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.keep_]


class _Frame(BaseEstimator, TransformerMixin):
    """numpy出力のsklearn部品の後でDataFrameに戻す（列名維持）。"""

    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y=None):
        self.inner_ = self.inner.fit(X, y)
        self.names_in_ = np.asarray(getattr(X, "columns", range(np.shape(X)[1])), dtype=object)
        return self

    def transform(self, X):
        out = self.inner_.transform(X)
        return pd.DataFrame(out, columns=self.get_feature_names_out())

    def get_feature_names_out(self, input_features=None):
        inner = self.inner_
        if hasattr(inner, "get_support"):
            return self.names_in_[inner.get_support()]
        if isinstance(inner, SimpleImputer):
            # 全欠損列は除外される（keep_empty_features=False）
            stats = inner.statistics_
            return self.names_in_[~np.isnan(stats)]
        return self.names_in_


def make_preprocessor(
    max_missing: float = 0.3,
    impute: str = "median",
    scale: bool = True,
) -> Pipeline:
    """inf→NaN → 欠損率フィルタ → 補完 → 定数列除外 → 標準化。"""
    steps = [
        ("inf", InfToNan()),
        ("missing", MissingRateFilter(max_missing)),
        ("impute", _Frame(SimpleImputer(strategy=impute))),
        ("variance", _Frame(VarianceThreshold(0.0))),
    ]
    if scale:
        steps.append(("scale", _Frame(StandardScaler())))
    return Pipeline(steps)


def transformed_names(prep: Pipeline) -> list[str]:
    return list(prep[-1].get_feature_names_out())
