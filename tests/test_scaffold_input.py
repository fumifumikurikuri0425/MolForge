"""母骨格の入力: Ketcherで描き直したら、母骨格SMILES欄に反映されること。

不具合: key付きの st.text_input は、一度作られると value の変更を無視する。
そのため Ketcher で描き直しても入力欄が最初の値のままで、「描けない」ように見えていた。
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
DEFAULT = "c1([*:1])ccc([*:2])cc1"
ANTHRACENE = "c1ccc2c([*:1])c3ccccc3c([*:2])c2c1"


def _app_with_fake_ketcher(returns):
    """st_ketcher を差し替え、描画結果を returns[0] から返す（実Ketcherはブラウザ内なのでテストできない）。"""
    import ui.step1_library as s1

    calls = []

    def fake(value="", *, height=500, key=None, **kw):
        calls.append({"value": value, "height": height, "key": key})
        return returns[0] if returns[0] is not None else value

    s1.st_ketcher = fake
    return calls


@pytest.fixture
def run(monkeypatch):
    def _run(returns):
        calls = []
        import streamlit_ketcher

        def fake(value="", *, height=500, key=None, **kw):
            calls.append({"value": value, "height": height, "key": key})
            return returns[0] if returns[0] is not None else value

        monkeypatch.setattr(streamlit_ketcher, "st_ketcher", fake)
        import ui.step1_library as s1

        monkeypatch.setattr(s1, "st_ketcher", fake)
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["step"] = 1
        at.run()
        return at, calls

    return _run


def _scaffold_box(at):
    return next(t for t in at.text_input if t.key == "scaffold_smiles")


def test_initial_scaffold_is_the_default(run):
    at, _ = run([None])
    assert not at.exception, at.exception
    assert _scaffold_box(at).value == DEFAULT


def test_redrawing_in_ketcher_updates_the_scaffold_field(run):
    returns = [None]
    at, _ = run(returns)
    assert _scaffold_box(at).value == DEFAULT
    returns[0] = ANTHRACENE  # ユーザーがKetcherでアントラセンを描いて Apply した
    at.run()
    assert not at.exception, at.exception
    assert _scaffold_box(at).value == ANTHRACENE, "Ketcherの描画が母骨格欄に反映されていない"


# ---- プリセットの構造が正しいこと -------------------------------------------------

def test_every_scaffold_preset_parses_with_two_sites_and_no_errors():
    from molforge.library.builder import parse_scaffold
    from molforge.library.presets import SCAFFOLD_PRESETS

    assert len(SCAFFOLD_PRESETS) >= 8
    for name, smi in SCAFFOLD_PRESETS.items():
        mol, sites, errors = parse_scaffold(smi)
        assert mol is not None and not errors, f"{name}: {errors}"
        assert len(sites) == 2, name
        assert [s.name for s in sites] == ["R1", "R2"] or sorted(s.name for s in sites) == ["R1", "R2"], name


def test_each_preset_is_the_intended_parent_with_sites_replaced_by_hydrogen():
    """置換位置を水素に置き換えると、名前どおりの母体になること（構造の取り違え防止）。"""
    from rdkit import Chem

    from molforge.library.builder import build_library
    from molforge.library.presets import SCAFFOLD_PARENTS, SCAFFOLD_PRESETS

    assert set(SCAFFOLD_PARENTS) == set(SCAFFOLD_PRESETS)
    for name, smi in SCAFFOLD_PRESETS.items():
        df, rep, _ = build_library(smi, {"R1": ["*[H]"], "R2": ["*[H]"]})
        assert not rep.errors, f"{name}: {rep.errors}"
        got = df.canonical_smiles.iloc[0]
        want = Chem.MolToSmiles(Chem.MolFromSmiles(SCAFFOLD_PARENTS[name]))
        assert got == want, f"{name}: {got} != {want}"


def test_anthracene_9_10_substitution_is_at_the_middle_ring():
    """9,10-位は中央の環。置換基が末端の環に付いていないこと。"""
    from rdkit import Chem

    from molforge.library.builder import build_library
    from molforge.library.presets import SCAFFOLD_PRESETS

    df, _, _ = build_library(SCAFFOLD_PRESETS["アントラセン（9,10-位）"], {"R1": ["*C"], "R2": ["*C"]})
    want = Chem.MolToSmiles(Chem.MolFromSmiles("Cc1c2ccccc2c(C)c2ccccc12"))  # 9,10-ジメチルアントラセン
    assert df.canonical_smiles.iloc[0] == want
    df2, _, _ = build_library(SCAFFOLD_PRESETS["アントラセン（2,6-位）"], {"R1": ["*C"], "R2": ["*C"]})
    assert df2.canonical_smiles.iloc[0] != want  # 2,6-位は別の異性体


def test_preset_libraries_can_actually_be_generated_with_real_substituents():
    from molforge.library.builder import build_library
    from molforge.library.presets import SCAFFOLD_PRESETS

    for name, smi in SCAFFOLD_PRESETS.items():
        df, rep, failed = build_library(smi, {"R1": ["*C", "*O", "*F"], "R2": ["*C", "*Cl"]})
        assert not rep.errors and not failed and len(df) >= 4, name


# ---- 画面の挙動 -------------------------------------------------------------------

def test_choosing_a_preset_fills_the_field_and_recreates_ketcher(run):
    from molforge.library.presets import SCAFFOLD_PRESETS

    at, calls = run([None])
    key_before = calls[-1]["key"]
    sel = next(s for s in at.selectbox if s.key == "scaffold_preset")
    sel.select("アントラセン（9,10-位）").run()
    assert not at.exception, at.exception
    assert _scaffold_box(at).value == SCAFFOLD_PRESETS["アントラセン（9,10-位）"]
    # Ketcherが作り直され、新しい構造から描画される（キャンバスが古いままにならない）
    assert calls[-1]["key"] != key_before
    assert calls[-1]["value"] == SCAFFOLD_PRESETS["アントラセン（9,10-位）"]


def test_manual_edit_of_the_field_is_kept_until_ketcher_changes(run):
    returns = [None]
    at, _ = run(returns)
    _scaffold_box(at).set_value("c1ccc2ccccc2c1").run()  # 手でナフタレンを入力
    assert _scaffold_box(at).value == "c1ccc2ccccc2c1"
    at.run()  # Ketcherは変わっていない → 手入力を上書きしない
    assert _scaffold_box(at).value == "c1ccc2ccccc2c1"
    returns[0] = ANTHRACENE  # Ketcherで描き直した → こちらが優先
    at.run()
    assert _scaffold_box(at).value == ANTHRACENE


def test_ketcher_is_tall_enough_and_apply_hint_is_shown(run):
    at, calls = run([None])
    assert calls[-1]["height"] >= 650, "Ketcherが低いと、テンプレート一覧のダイアログが欠ける"
    caps = " ".join(c.value for c in at.caption)
    assert "Apply" in caps


def test_drawn_anthracene_flows_into_library_generation(run):
    """描いたアントラセンが、実際にライブラリ生成まで届くこと（描画→反映→生成の一気通貫）。"""
    returns = [None]
    at, _ = run(returns)
    returns[0] = ANTHRACENE
    at.run()
    assert _scaffold_box(at).value == ANTHRACENE
    at.session_state["lig_R1"] = "*C\n*O"
    at.session_state["lig_R2"] = "*C\n*F"
    at.run()
    next(b for b in at.button if "ライブラリを生成" in b.label).click().run()
    assert not at.exception, at.exception
    lib = at.session_state["lib_df"]
    assert lib is not None and len(lib) == 4
    assert all(s.count("c") >= 14 for s in lib.canonical_smiles)  # アントラセン骨格（芳香族C14）を持つ
    assert at.session_state["lib_meta"]["scaffold"] == ANTHRACENE


# ---- 描き方の案内と、母骨格が分かれているときのエラー表示 ---------------------------------

MIXED = "c1%91ccc%92cc1.[*:1]%91.[*:2]%92.C1=C2C(C=C3C=CC=CC3=C2)=CC=C1 |$;;;;;;_R1;_R2;;;;;;;;;;;;;;$|"
ANTHRACENE_NO_SITES = "C1=C2C(C=C3C=CC=CC3=C2)=CC=C1"


def test_howto_mentions_the_real_button_names(run):
    """案内の手順が、実際のKetcherで確認したボタン名と一致していること。"""
    from ui.step1_library import KETCHER_HOWTO

    for name in ("Clear Canvas", "Structure Library", "Aromatics", "Anthracene", "Single Bond", "R-Group Label Tool", "Apply"):
        assert name in KETCHER_HOWTO, name
    at, _ = run([None])
    assert any("Ketcherの使い方" in (e.label or "") for e in at.expander)


def test_leftover_benzene_shows_an_actionable_error_and_blocks_generation(run):
    returns = [None]
    at, _ = run(returns)
    returns[0] = MIXED  # 初期のベンゼンを消さずにアントラセンを足してApplyした状態
    at.run()
    assert not at.exception, at.exception
    errs = " ".join(e.value for e in at.error)
    assert "2 つの分子に分かれて" in errs and "Clear Canvas" not in errs  # 文言は短く、詳細は案内側へ
    gen = next(b for b in at.button if "ライブラリを生成" in b.label) if any("ライブラリを生成" in b.label for b in at.button) else None
    assert gen is None or gen.disabled


def test_anthracene_without_r_groups_tells_the_user_how_to_add_them(run):
    returns = [None]
    at, _ = run(returns)
    returns[0] = ANTHRACENE_NO_SITES
    at.run()
    errs = " ".join(e.value for e in at.error)
    assert "R-Group Label Tool" in errs


def test_howto_warns_not_to_label_ring_atoms_directly():
    """R-Group Label Tool を環の原子に直接使うと、その原子がR1に置き換わって環が壊れる（実機で確認）。
    案内が「結合を伸ばして、その先端に付ける」手順になっていること。"""
    from ui.step1_library import KETCHER_HOWTO

    assert "先端" in KETCHER_HOWTO and "Single Bond" in KETCHER_HOWTO
    assert "置き換わって" in KETCHER_HOWTO  # 誤用の警告


# ---- 公式Ketcher 3.21 が実際に返した文字列（実ブラウザで操作して取得）---------------------
# アントラセンの9,10位に「結合を伸ばして、先端にR1/R2」を付けて Apply したもの。
KETCHER_321_ANTHRACENE_9_10 = "C1=C2C(C%91=C3C=CC=CC3=C%922)=CC=C1.[*:1]%92.[*:2]%91 |$;;;;;;;;;;;;;;_R1;_R2$|"
# 同じ操作を、環の原子に直接R-Group Label Toolで付けてしまった場合（環が壊れて、2つに分かれた構造になる）
KETCHER_321_RING_ATOMS_RELABELED = "C1=C%91C%92=CC=C1.[*:1]%91=C1C%91C=CC=C1.[*:2]%92=%91 |$;;;;;;_R1;;;;;;;_R2$|"


def test_real_ketcher_321_output_generates_9_10_dimethylanthracene():
    """実機の出力を、アプリの解析と生成にそのまま通して、期待どおりの分子ができること。"""
    from rdkit import Chem

    from molforge.library.builder import build_library, parse_scaffold

    mol, sites, errors = parse_scaffold(KETCHER_321_ANTHRACENE_9_10)
    assert not errors and sorted(s.name for s in sites) == ["R1", "R2"]
    assert len(Chem.GetMolFrags(mol)) == 1
    df, rep, failed = build_library(KETCHER_321_ANTHRACENE_9_10, {"R1": ["*C"], "R2": ["*C"]})
    assert not rep.errors and not failed
    assert df.canonical_smiles.iloc[0] == Chem.MolToSmiles(Chem.MolFromSmiles("Cc1c2ccccc2c(C)c2ccccc12"))
    df2, _, _ = build_library(KETCHER_321_ANTHRACENE_9_10, {"R1": ["*C", "*O", "*F"], "R2": ["*C", "*Cl"]})
    assert len(df2) == 6 and all("." not in x for x in df2.canonical_smiles)


def test_mislabeled_ring_atoms_do_not_silently_produce_a_wrong_library():
    """環の原子をR基に置き換えてしまった構造は、誤った分子を黙って作らないこと（エラーか、少なくとも混合物にしない）。"""
    from molforge.library.builder import build_library

    df, rep, _ = build_library(KETCHER_321_RING_ATOMS_RELABELED, {"R1": ["*C"], "R2": ["*C"]})
    assert df.empty or all("." not in x for x in df.canonical_smiles)


# ---- 公式Ketcherへの切り替え ------------------------------------------------------------

def test_wrapper_falls_back_to_the_old_component_when_the_official_build_is_missing(monkeypatch):
    import molforge.ketcher as mk

    monkeypatch.setattr(mk, "BUNDLE", Path("/nonexistent/ketcher"))
    assert not mk.using_official() and mk.bundled_version() is None
    called = {}
    import streamlit_ketcher

    monkeypatch.setattr(streamlit_ketcher, "st_ketcher", lambda v, **kw: called.setdefault("v", v) or v)
    assert mk.ketcher_editor("CCO", height=300, key="x") == "CCO" and called["v"] == "CCO"


def test_old_ketcher_warning_is_shown_only_when_the_official_build_is_missing(run, monkeypatch):
    import ui.step1_library as s1

    monkeypatch.setattr(s1, "using_official", lambda: False)
    at, _ = run([None])
    assert any("fetch_ketcher.py" in w.value for w in at.warning)
    monkeypatch.setattr(s1, "using_official", lambda: True)
    at2, _ = run([None])
    assert not any("fetch_ketcher.py" in w.value for w in at2.warning)
