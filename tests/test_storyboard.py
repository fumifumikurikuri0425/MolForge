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


# ===================== アプリの概要 =====================

def test_features_cover_every_step_exactly_once():
    assert len(sb.FEATURES) == 4
    assert sorted(f.step for f in sb.FEATURES) == [1, 2, 3, 4]
    assert set(f.step for f in sb.FEATURES) == set(sb.STEP_NAMES)
    for f in sb.FEATURES:
        assert f.name.strip() and f.headline.strip()
        assert len(f.capabilities) >= 3 and all(c.strip() for c in f.capabilities), f.name


def test_feature_names_match_the_screens():
    """機能名がワークフロー画面の名前（app.py の STEPS / STEP_NAMES）とずれていないこと。"""
    for f in sb.FEATURES:
        assert f.name == sb.STEP_NAMES[f.step] or f.name.replace("・", "") in sb.STEP_NAMES[f.step].replace("・", "") or \
            sb.STEP_NAMES[f.step].replace("・", "") in f.name.replace("・", ""), (f.name, sb.STEP_NAMES[f.step])


def test_io_and_audience_are_filled():
    assert len(sb.IO_INPUTS) == 2 and len(sb.IO_OUTPUTS) == 5
    assert all(x.strip() for x in sb.IO_INPUTS + sb.IO_OUTPUTS + sb.AUDIENCE_WHEN)
    assert sb.AUDIENCE_WHO.strip() and sb.OVERVIEW.strip() and sb.ENTRY_NOTE.strip()
    # 図の短いラベルは、詳細と同じ件数（ずれると図と箇条書きが対応しなくなる）
    assert len(sb.IO_INPUTS_SHORT) == len(sb.IO_INPUTS)
    assert len(sb.IO_OUTPUTS_SHORT) == len(sb.IO_OUTPUTS)


def test_overview_states_it_runs_in_the_browser_without_coding():
    assert "ブラウザ" in sb.OVERVIEW and "プログラム" in sb.OVERVIEW


# ---- 文面が実装と食い違っていないこと（ドリフト防止） ------------------------------

def test_step2_text_lists_every_implemented_model_and_feature():
    from molforge.models.regressors import MODEL_NAMES

    step2 = " ".join(next(f for f in sb.FEATURES if f.step == 2).capabilities)
    for m in MODEL_NAMES:
        assert m in step2, f"実装済みのモデル {m} が機能一覧に無い"
    for feat in ("Morgan", "MACCS", "RDKit", "Mordred"):
        assert feat in step2, feat


def test_step2_text_does_not_promise_models_that_are_not_implemented():
    from molforge.models.regressors import MODEL_NAMES

    step2 = " ".join(next(f for f in sb.FEATURES if f.step == 2).capabilities)
    for unimplemented in ("XGBoost", "ニューラル", "SVM", "CatBoost", "Transformer"):
        assert unimplemented not in step2
    listed = step2.split("モデル:")[1].split("・交差")[0] if "モデル:" in step2 else ""
    assert set(MODEL_NAMES) <= {x.strip() for x in listed.replace("・", ",").split(",")} | set(MODEL_NAMES)


def test_substituent_presets_claimed_in_step1_actually_exist():
    from molforge.library.presets import CATEGORIES

    step1 = " ".join(next(f for f in sb.FEATURES if f.step == 1).capabilities)
    assert "プリセット" in step1 and len(CATEGORIES) >= 1


def test_overview_outputs_match_the_shared_guide_outcomes():
    """guide.OUTCOMES は storyboard.IO_OUTPUTS を共有している（二重管理しない）。"""
    from ui import guide

    assert guide.OUTCOMES == list(sb.IO_OUTPUTS)


# ---- 概要の Mermaid 構文 ----------------------------------------------------------

def _overview_body():
    m = sb.overview_mermaid()
    assert m.startswith("```mermaid\nflowchart LR") and m.rstrip().endswith("```")
    return m.splitlines()[1:-1]


def test_overview_mermaid_subgraphs_are_balanced():
    lines = [l.strip() for l in _overview_body()]
    assert sum(l.startswith("subgraph ") for l in lines) == sum(l == "end" for l in lines) == 3


def test_overview_mermaid_ids_unique_and_edges_resolve():
    body = "\n".join(_overview_body())
    ids = re.findall(r"^\s+([iop]\d+)\[\"", body, flags=re.M)
    assert len(ids) == len(sb.IO_INPUTS_SHORT) + len(sb.FEATURES) + len(sb.IO_OUTPUTS_SHORT)
    assert len(set(ids)) == len(ids)
    for ref in re.findall(r"\b(p\d+)\s*-->", body) + re.findall(r"-->\s*(p\d+)", body):
        assert ref in ids, ref
    assert "INPUT ==> PROCESS" in body and "PROCESS ==> OUTPUT" in body


def test_overview_mermaid_labels_have_no_breaking_characters():
    for l in _overview_body():
        m = re.match(r"^\s+[iop]\d+\[\"(.*)\"\]$", l)
        if m:
            assert not any(c in m.group(1) for c in '"[]|'), m.group(1)


def test_overview_table_stays_rectangular():
    rows = sb.features_table_md().splitlines()
    assert len(rows) == 2 + len(sb.FEATURES)
    assert len({r.count("|") for r in rows}) == 1


# ---- README ------------------------------------------------------------------------

def _readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _between(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0].strip("\n")


def test_readme_overview_block_is_in_sync():
    text = _readme()
    assert sb.OVERVIEW_START in text and sb.OVERVIEW_END in text
    assert _between(text, sb.OVERVIEW_START, sb.OVERVIEW_END) == sb.overview_block(), (
        "README の概要が storyboard.py とずれています。`uv run python scripts/sync_readme.py` を実行してください。"
    )


def test_readme_puts_the_overview_before_the_problem_and_the_change():
    text = _readme()
    i_over = text.index("## アプリの概要")
    assert i_over < text.index("## 解く課題") < text.index("## これまでと何が変わるか")


def test_readme_limits_heading_appears_exactly_once():
    """概要へ移した「向いていないケース」が、前後比較側にも残って重複していないこと。"""
    assert _readme().count("### 向いていないケース") == 1
    assert "向いていないケース" not in sb.readme_block()


def test_sync_script_covers_both_blocks():
    src = (ROOT / "scripts" / "sync_readme.py").read_text(encoding="utf-8")
    assert "overview_block" in src and "readme_block" in src
