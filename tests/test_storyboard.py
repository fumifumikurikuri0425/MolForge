"""「これまでと何が変わるか」の文面・生成物のテスト。"""
import re
from pathlib import Path

import pytest

from molforge import storyboard as sb

ROOT = Path(__file__).resolve().parents[1]


def test_every_phase_is_complete_and_maps_to_a_real_step():
    assert len(sb.WORKFLOW_PHASES) == 6
    for p in sb.WORKFLOW_PHASES:
        for field in (p.phase, p.before, p.after, p.outcome):
            assert field.strip(), p
        assert p.steps and set(p.steps) <= set(sb.STEP_NAMES), p  # 実在する画面(1〜4)
        assert list(p.steps) == sorted(p.steps)


def test_phase_names_are_unique():
    names = [p.phase for p in sb.WORKFLOW_PHASES]
    assert len(set(names)) == len(names)


def test_stories_are_complete():
    assert len(sb.STORIES) == 3
    for s in sb.STORIES:
        for k, v in s.__dict__.items():
            assert v.strip(), f"{s.title}.{k} が空"
    # 「〜として」で終わる役割になっている（ユーザーストーリー形式）
    assert all(s.as_a.endswith("として") for s in sb.STORIES)


def test_shifts_has_five_items():
    assert len(sb.SHIFTS) == 5
    for a, b, c in sb.SHIFTS:
        assert a.strip() and b.strip() and c.strip()


def test_no_unmeasured_numbers_in_before_after_claims():
    """実測していない削減率・時間などの数値を載せない（方針の担保）。"""
    texts = []
    for p in sb.WORKFLOW_PHASES:
        texts += [p.before, p.after, p.outcome]
    for s in sb.STORIES:
        texts += [s.before, s.with_molforge, s.outcome]
    for a, b, c in sb.SHIFTS:
        texts += [b, c]
    forbidden = re.compile(r"\d+\s*(%|％|倍|割|時間|日|週間|分の)|半分|\d+分の\d+")
    for t in texts:
        assert not forbidden.search(t), f"数値の主張が含まれている: {t}"


def test_retrain_is_not_described_as_an_in_app_feature():
    """アプリ内に追記機能は無い。CSVに追記して読み直す運用だと明記されていること。"""
    assert "CSV" in sb.RETRAIN_NOTE and "追記" in sb.RETRAIN_NOTE
    assert "ありません" in sb.RETRAIN_NOTE
    last = sb.WORKFLOW_PHASES[-1]
    assert "CSV" in last.after and "読み直" in last.after


def test_steps_label():
    assert sb.steps_label((2, 3)) == "②③"
    assert sb.steps_text((1,)) == "ステップ①"


# ---- Mermaid の構文健全性（GitHubで描画できないと図が壊れて見えるため） ----------

def _mermaid_body():
    m = sb.workflow_mermaid()
    assert m.startswith("```mermaid\nflowchart") and m.rstrip().endswith("```")
    return m.splitlines()[1:-1]


def test_mermaid_subgraphs_are_balanced():
    lines = [l.strip() for l in _mermaid_body()]
    opens = sum(l.startswith("subgraph ") for l in lines)
    closes = sum(l == "end" for l in lines)
    assert opens == closes == 2


def test_mermaid_node_ids_are_unique_and_edges_reference_them():
    lines = _mermaid_body()
    node_ids = re.findall(r"^\s+([ab]\d+)\[\"", "\n".join(lines), flags=re.M)
    assert len(node_ids) == 2 * len(sb.WORKFLOW_PHASES)
    assert len(set(node_ids)) == len(node_ids)
    for l in lines:
        for ref in re.findall(r"\b([ab]\d+)\s*(?:-->|-\.|\.->)", l):
            assert ref in node_ids, f"未定義のノードを参照: {ref}"


def test_mermaid_labels_have_no_syntax_breaking_characters():
    for l in _mermaid_body():
        m = re.match(r"^\s+[ab]\d+\[\"(.*)\"\]$", l)
        if m:
            label = m.group(1)
            assert '"' not in label and "[" not in label and "]" not in label and "|" not in label, label


def test_mermaid_has_the_retrain_loop_back_to_step_two():
    body = "\n".join(_mermaid_body())
    last = len(sb.WORKFLOW_PHASES) - 1
    target = next(i for i, p in enumerate(sb.WORKFLOW_PHASES) if p.steps == (2,))
    assert re.search(rf"a{last} -\. \".+\" \.-> a{target}", body)


def test_markdown_table_has_a_row_per_phase_and_stays_rectangular():
    rows = sb.workflow_table_md().splitlines()
    assert len(rows) == 2 + len(sb.WORKFLOW_PHASES)
    assert len({r.count("|") for r in rows}) == 1  # 全行で列数が同じ（セル内に | が漏れていない）


# ---- README が storyboard.py と同期していること ---------------------------------

def test_readme_is_in_sync_with_storyboard():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert sb.README_START in text and sb.README_END in text
    inner = text.split(sb.README_START, 1)[1].split(sb.README_END, 1)[0].strip("\n")
    assert inner == sb.readme_block(), (
        "README.md が molforge/storyboard.py とずれています。"
        "`uv run python scripts/sync_readme.py` を実行してください。"
    )


def test_sync_script_check_passes():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_readme.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
