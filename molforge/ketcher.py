"""Ketcher（化学構造エディタ）。公式の最新ビルドを使い、未導入なら従来の streamlit-ketcher に戻る。

同梱の streamlit-ketcher (0.0.1) は古い Ketcher を含み、縮合環の描画や表示が崩れることがある。
公式ビルドは `uv run python scripts/fetch_ketcher.py` で取得する（リポジトリには含めない）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit.components.v1 as components

FRONTEND = Path(__file__).parent / "ketcher_component" / "frontend"
BUNDLE = FRONTEND / "ketcher"

_component = None


def bundled_version() -> Optional[str]:
    """導入済みの公式Ketcherの版。未導入なら None。"""
    v = BUNDLE / "VERSION"
    return v.read_text().strip() if (BUNDLE / "index.html").exists() and v.exists() else None


def using_official() -> bool:
    return bundled_version() is not None


def _get_component():
    global _component
    if _component is None:
        _component = components.declare_component("molforge_ketcher", path=str(FRONTEND))
    return _component


def ketcher_editor(value: str = "", *, height: int = 700, key: Optional[str] = None) -> str:
    """構造エディタを表示し、「Apply」で確定されたSMILESを返す（初回は渡した value）。"""
    if using_official():
        return _get_component()(molecule=value, height=height, key=key, default=value)
    from streamlit_ketcher import st_ketcher  # 従来版（古いKetcher）

    return st_ketcher(value, height=height, key=key)
