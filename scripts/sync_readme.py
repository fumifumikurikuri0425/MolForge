"""README の自動生成ブロックを molforge/storyboard.py から再生成する。

    uv run python scripts/sync_readme.py          # 書き換える
    uv run python scripts/sync_readme.py --check  # ずれていれば終了コード1（CI向け）

対象は2つのブロック（マーカーの間だけを置き換える）:
  * <!-- overview:start --> 〜 <!-- overview:end -->  アプリの概要
  * <!-- workflow:start --> 〜 <!-- workflow:end -->  これまでと何が変わるか・ユーザーストーリー
手で編集すると画面と食い違うので、文面を変えたいときは storyboard.py を直してから実行する。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molforge import storyboard as sb  # noqa: E402

README = ROOT / "README.md"

# (開始マーカー, 終了マーカー, 中身を作る関数)
BLOCKS = (
    (sb.OVERVIEW_START, sb.OVERVIEW_END, sb.overview_block),
    (sb.README_START, sb.README_END, sb.readme_block),
)


def render(text: str) -> str:
    for start, end, make in BLOCKS:
        if start not in text or end not in text:
            raise SystemExit(f"README.md に {start} / {end} のマーカーがありません")
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{start}\n{make()}\n{end}{tail}"
    return text


def main() -> int:
    current = README.read_text(encoding="utf-8")
    updated = render(current)
    if "--check" in sys.argv:
        if updated != current:
            print("README.md が storyboard.py とずれています。uv run python scripts/sync_readme.py を実行してください。")
            return 1
        print("README.md は最新です。")
        return 0
    if updated != current:
        README.write_text(updated, encoding="utf-8")
        print("README.md を更新しました。")
    else:
        print("変更はありません。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
