"""学習済みモデル（ModelArtifact）の保存・再読込。

注意: joblib は内部で pickle を使うため、読み込みは任意コード実行を伴いうる。
自分が保存したファイルだけを読み込むこと。UI側でもその警告を常時表示する。
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import joblib

FORMAT_VERSION = 1


def artifact_summary(art) -> dict[str, Any]:
    """ファイルに同梱し、読込時に画面へ出すメタ情報。"""
    return {
        "format_version": FORMAT_VERSION,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": art.model_name,
        "feature_blocks": art.cfg.blocks,
        "feature_config": art.cfg.to_dict(),
        "n_train": len(art.train_smiles),
        "n_features": len(art.feature_names),
        "cv": {"RMSE": art.cv.rmse, "MAE": art.cv.mae, "R2": art.cv.r2, "n_splits": art.n_splits},
        "seed": art.seed,
        "settings": art.settings,
    }


def save_artifact(art, compress: int = 3) -> bytes:
    """ModelArtifact をバイト列へ。メタ情報を同じファイルに含める。"""
    buf = io.BytesIO()
    joblib.dump({"summary": artifact_summary(art), "artifact": art}, buf, compress=compress)
    return buf.getvalue()


def load_artifact(data: bytes) -> tuple[Any, dict]:
    """保存したバイト列から (ModelArtifact, summary) を復元する。

    形式が違う場合や想定キーが無い場合は ValueError。
    """
    try:
        obj = joblib.load(io.BytesIO(data))
    except Exception as e:  # 壊れたファイル・別形式は pickle 内部の多様な例外になる
        raise ValueError(f"ファイルを復元できませんでした（{type(e).__name__}）") from e
    if not isinstance(obj, dict) or "artifact" not in obj:
        raise ValueError("MolForge のモデルファイルではありません")
    summary = obj.get("summary", {})
    ver = summary.get("format_version")
    if ver != FORMAT_VERSION:
        raise ValueError(f"対応していない形式バージョンです（ファイル: {ver} / 対応: {FORMAT_VERSION}）")
    art = obj["artifact"]
    for attr in ("model_name", "cfg", "pipeline", "cv", "train_smiles", "feature_names", "knn_ref"):
        if not hasattr(art, attr):
            raise ValueError(f"モデルの内容が壊れています（{attr} がありません）")
    return art, summary


def estimate_size_mb(art) -> float:
    """保存前のおおよそのサイズ（圧縮前の主要配列から見積もる）。"""
    n_bytes = 0
    for arr in (getattr(art, "Z_train", None), getattr(art, "y", None)):
        if arr is not None and hasattr(arr, "nbytes"):
            n_bytes += int(arr.nbytes)
    X = getattr(art, "X_train", None)
    if X is not None:
        n_bytes += int(X.memory_usage(deep=True).sum())
    return n_bytes / 1024 / 1024
