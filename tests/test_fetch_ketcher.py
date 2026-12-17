"""公式Ketcherの取得スクリプト: 検証と展開の安全性。ネットワークには接続しない。"""
import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_ketcher", ROOT / "scripts" / "fetch_ketcher.py")
fk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fk)


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)


def test_pinned_sha256_and_version_are_well_formed():
    assert len(fk.SHA256) == 64 and set(fk.SHA256) <= set("0123456789abcdef")
    assert fk.VERSION in fk.URL and fk.URL.startswith("https://github.com/epam/ketcher/releases/")


def test_extract_skips_unused_entries_and_writes_version(tmp_path):
    z = tmp_path / "k.zip"
    _zip(z, {"index.html": "<html>", "static/js/main.1.js": "x", "static/js/duo.1.js": "big", "static/js/popup.1.js": "big",
             "duo.html": "x", "iframe.html": "x", "static/css/main.1.css": "x", "favicon.ico": "x"})
    dest = tmp_path / "out"
    n = fk.extract(z, dest)
    assert (dest / "index.html").exists() and (dest / "static/js/main.1.js").exists()
    assert not (dest / "static/js/duo.1.js").exists() and not (dest / "duo.html").exists()
    assert (dest / "VERSION").read_text().strip() == fk.VERSION and n == 4


def test_extract_rejects_paths_that_escape_the_destination(tmp_path):
    z = tmp_path / "evil.zip"
    _zip(z, {"../escaped.txt": "boom"})
    with pytest.raises(ValueError):
        fk.extract(z, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists()


def test_sha256_of_matches_hashlib(tmp_path):
    f = tmp_path / "a.bin"; f.write_bytes(b"hello")
    assert fk.sha256_of(f) == hashlib.sha256(b"hello").hexdigest()


def test_the_official_build_is_gitignored():
    ignore = (ROOT / ".gitignore").read_text()
    assert "molforge/ketcher_component/frontend/ketcher/" in ignore
