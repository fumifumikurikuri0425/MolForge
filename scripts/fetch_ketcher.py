"""公式の Ketcher（ビルド済み standalone）を取得して、ローカルに展開する。

    uv run python scripts/fetch_ketcher.py            # 取得（導入済みなら何もしない）
    uv run python scripts/fetch_ketcher.py --force    # 取り直す

同梱の streamlit-ketcher (0.0.1) は古い Ketcher を含み、縮合環などで表示・描画が崩れることがあるため、
EPAM が配布する公式ビルドに差し替える。本体は大きい（展開後 約30MB）のでリポジトリには入れず、このスクリプトで取得する。
未導入のときアプリは従来の streamlit-ketcher に自動で戻る。

安全のため、ダウンロードしたファイルは固定した SHA-256 と一致しない限り展開しない。
Ketcher は Apache-2.0（https://github.com/epam/ketcher）。
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "3.21.0"
URL = f"https://github.com/epam/ketcher/releases/download/v{VERSION}/ketcher-standalone-{VERSION}.zip"
# GitHub が公表している asset の digest と一致（取得時に確認済み）
SHA256 = "215f5ac6cd280342df3ba3a4f8347e9b72c40ec5cc1e1e9fc2751de5b3e5c73c"

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "molforge" / "ketcher_component" / "frontend" / "ketcher"

# 使わない付属ページ（別画面用のエントリとそのJS/CSS。各8MB程度）は展開しない
SKIP_PREFIXES = ("static/js/duo.", "static/js/popup.", "static/js/closable.",
                 "static/css/duo.", "static/css/popup.", "static/css/closable.")
SKIP_NAMES = {"duo.html", "popup.html", "closable.html", "iframe.html", "serve.json", "robots.txt"}


def wanted(name: str) -> bool:
    if name.endswith("/") or name in SKIP_NAMES:
        return False
    return not name.startswith(SKIP_PREFIXES)


def safe_target(name: str, dest: Path) -> Path:
    """zip-slip 対策: 展開先の外へ出るパスは拒否する。"""
    target = (dest / name).resolve()
    if dest.resolve() not in target.parents and target != dest.resolve():
        raise ValueError(f"不正なパスを含むzipです: {name}")
    return target


def installed() -> bool:
    return (DEST / "index.html").exists() and (DEST / "VERSION").read_text().strip() == VERSION if (DEST / "VERSION").exists() else False


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(zip_path: Path, dest: Path) -> int:
    """検証済みのzipから、必要なファイルだけを展開する。展開したファイル数を返す。"""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if not wanted(info.filename):
                continue
            target = safe_target(info.filename, dest)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
    (dest / "VERSION").write_text(VERSION + "\n")
    return n


def main() -> int:
    if installed() and "--force" not in sys.argv:
        print(f"Ketcher {VERSION} は導入済みです（{DEST}）")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        zp = Path(tmp) / "ketcher.zip"
        print(f"ダウンロード中: {URL}")
        urllib.request.urlretrieve(URL, zp)
        got = sha256_of(zp)
        if got != SHA256:
            print(f"SHA-256 が一致しません。展開しません。\n  期待: {SHA256}\n  実際: {got}")
            return 1
        n = extract(zp, DEST)
    size = sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file()) / 1e6
    print(f"Ketcher {VERSION} を導入しました（{n} ファイル、約 {size:.0f} MB）: {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
