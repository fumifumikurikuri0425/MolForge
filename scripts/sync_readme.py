"""README の「これまでと何が変わるか」を molforge/storyboard.py から再生成する。

    uv run python scripts/sync_readme.py          # 書き換える
    uv run python scripts/sync_readme.py --check  # ずれていれば終了コード1（CI向け）

マーカー `<!-- workflow:start -->` 〜 `<!-- workflow:end -->` の間だけを置き換える。
手で編集すると画面と食い違うので、文面を変えたいときは storyboard.py を直してから実行する。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molforge.storyboard import README_END, README_START, readme_block  # noqa: E402

README = ROOT / "README.md"


def render(text: str) -> str:
    if README_START not in text or README_END not in text:
        raise SystemExit(f"README.md に {README_START} / {README_END} のマーカーがありません")
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    return f"{head}{README_START}\n{readme_block()}\n{README_END}{tail}"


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
