"""R基・置換位置別の傾向分析。"""
from __future__ import annotations

import pandas as pd


def r_columns(df: pd.DataFrame) -> list[str]:
    """R1, R2, ... 列（ステップ1由来のR基情報）。無ければ空。"""
    cols = [c for c in df.columns if c.startswith("R") and c[1:].isdigit()]
    return sorted(cols, key=lambda c: int(c[1:]))


def summarize_by_site(df: pd.DataFrame, site: str) -> pd.DataFrame:
    """置換基ごとの pred_y 統計・AD内割合・SAscore平均。"""
    g = df.groupby(site, dropna=False)
    out = g["pred_y"].agg(count="count", mean="mean", std="std", min="min", max="max")
    if "in_ad" in df.columns:
        out["ad_in_ratio"] = g["in_ad"].mean()
    if "SAscore" in df.columns:
        out["SAscore_mean"] = g["SAscore"].mean()
    return out.reset_index().sort_values("mean", ascending=False).reset_index(drop=True)


def pair_heatmap_table(df: pd.DataFrame, site_x: str, site_y: str, value: str = "pred_y") -> pd.DataFrame:
    return df.pivot_table(index=site_y, columns=site_x, values=value, aggfunc="mean")
