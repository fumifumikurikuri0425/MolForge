"""新品のclone（GitHubから1から構築）で、特殊な操作を要求しないための回帰テスト。

「手元では動く」と「新品のcloneで動く」は別。以前は次の2点で、clone直後の人がつまずいた:
  * README に `fetch_ketcher.py`（公式Ketcherの取得）が書かれておらず、旧Ketcherに戻って縮合環が崩れた
  * サンプルデータを実行ディレクトリ基準の相対パスで読んでおり、ルート以外から起動すると落ちた
"""
import os
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


# ---- 手順書 ---------------------------------------------------------------------------

def _setup_section() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return text.split("## セットアップ・起動", 1)[1].split("\n## ", 1)[0]


def test_readme_setup_lists_every_required_step_in_order():
    sec = _setup_section()
    cmds = re.findall(r"^(git clone .*|cd MolForge|uv sync.*|uv run python scripts/fetch_ketcher\.py.*|uv run streamlit run app\.py.*)$",
                      sec, flags=re.M)
    heads = [c.split()[0:3] for c in cmds]
    order = [i for i, c in enumerate(cmds) if "git clone" in c], [i for i, c in enumerate(cmds) if c.startswith("uv sync")], \
        [i for i, c in enumerate(cmds) if "fetch_ketcher" in c], [i for i, c in enumerate(cmds) if "streamlit run" in c]
    assert all(order), f"手順が欠けている: {cmds}"
    # clone → uv sync → fetch_ketcher → 起動 の順
    assert order[0][0] < order[1][0] < order[2][0] < order[3][0], cmds


def test_readme_explains_why_fetch_ketcher_must_not_be_skipped():
    sec = _setup_section()
    assert "省略しないで" in sec and "縮合環" in sec and "SHA-256" in sec


def test_readme_states_the_prerequisites():
    sec = _setup_section()
    for word in ("uv", "git", "インターネット", "Python 3.13"):
        assert word in sec, word


def test_readme_command_for_ketcher_matches_the_real_script():
    assert (ROOT / "scripts" / "fetch_ketcher.py").exists()
    assert "scripts/fetch_ketcher.py" in _setup_section()


# ---- clone直後に必要なファイルが git に入っていること ----------------------------------------

REQUIRED_TRACKED = ["pyproject.toml", "uv.lock", ".python-version", "app.py", "data/sample_train.csv",
                    "scripts/fetch_ketcher.py", "molforge/ketcher_component/frontend/index.html"]


def _in_git_checkout() -> bool:
    import subprocess

    r = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


@pytest.mark.skipif(not _in_git_checkout(), reason="gitのチェックアウトではない（zip展開など）ので、追跡状況は調べられない")
@pytest.mark.parametrize("path", REQUIRED_TRACKED)
def test_files_needed_after_a_fresh_clone_are_tracked_by_git(path):
    import subprocess

    out = subprocess.run(["git", "ls-files", "--error-unmatch", path], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, f"{path} が git に入っていない（clone 直後に存在しない）"


def test_python_version_is_pinned_so_uv_can_provision_it():
    assert (ROOT / ".python-version").read_text().strip() == "3.13"
    assert 'requires-python = ">=3.13"' in (ROOT / "pyproject.toml").read_text()


# ---- 実行ディレクトリに依存しないこと --------------------------------------------------------

def test_sample_data_path_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    from molforge.schema import SAMPLE_TRAIN_CSV

    monkeypatch.chdir(tmp_path)  # リポジトリのルートではない場所
    assert SAMPLE_TRAIN_CSV.is_absolute() and SAMPLE_TRAIN_CSV.exists()
    assert SAMPLE_TRAIN_CSV.parent == ROOT / "data"


def test_demo_runs_when_started_from_another_directory(tmp_path, monkeypatch):
    """以前は FileNotFoundError: 'data/sample_train.csv' で落ちていた。"""
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    next(b for b in at.button if b.key == "run_demo").click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["art"] is not None and at.session_state["pred_df"] is not None


def test_step2_sample_button_works_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["step"] = 2
    at.run()
    next(b for b in at.button if "サンプルデータを使う" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["train_df"] is not None and len(at.session_state["train_df"]) == 150


def test_no_hardcoded_relative_data_paths_remain_in_the_app_code():
    """`"data/..."` のような相対パスの直書きを再発させない。"""
    offenders = []
    for base in ("ui", "molforge"):
        for p in (ROOT / base).rglob("*.py"):
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"""(read_csv|open|Path)\(\s*["']data/""", line):
                    offenders.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not offenders, offenders
