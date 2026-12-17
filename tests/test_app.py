"""Streamlit AppTest による画面フロー確認（CSV直接投入ルート含む）。"""
from streamlit.testing.v1 import AppTest


def _at():
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    at.run()
    return at


def test_all_pages_render_without_exception():
    at = _at()
    for step in (1, 2, 3, 4):
        at.session_state["step"] = step
        at.run()
        assert not at.exception, at.exception


def test_flow_sample_train_to_prediction():
    import pandas as pd
    from molforge import state
    from molforge.schema import normalize_table

    at = _at()
    raw = pd.read_csv("data/sample_train.csv").head(60)
    train, _ = normalize_table(raw, "smiles", id_prefix="T")
    lib, _ = normalize_table(pd.DataFrame({"smiles": ["CCO", "c1ccccc1C", "CC(=O)Nc1ccccc1", train.canonical_smiles[0]]}), "smiles", id_prefix="L")
    at.session_state["train_df"] = train
    at.session_state["lib_df"] = lib
    at.session_state["step"] = 2
    at.run()
    next(b for b in at.button if "学習・CV" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["art"] is not None
    at.session_state["step"] = 3
    at.run()
    next(b for b in at.button if "一括予測" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["pred_df"] is not None
    assert at.session_state["view_df"]["in_ad"].dtype == bool
    assert at.session_state["view_df"]["is_known"].sum() >= 1
    at.session_state["step"] = 4
    at.run()
    assert not at.exception, at.exception
    next(b for b in at.button if "重要度" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["imp"][0].method == "shap_tree" or at.session_state["imp"][0].method in ("shap_linear", "permutation")


def test_highlight_grid_renders():
    import pandas as pd
    from molforge.schema import normalize_table

    at = _at()
    train, _ = normalize_table(pd.read_csv("data/sample_train.csv").head(60), "smiles", id_prefix="T")
    lib, _ = normalize_table(pd.DataFrame({"smiles": pd.read_csv("data/sample_train.csv").smiles[60:90]}), "smiles", id_prefix="L")
    at.session_state["train_df"], at.session_state["lib_df"] = train, lib
    at.session_state["step"] = 2
    at.run()
    next(b for b in at.button if "学習・CV" in b.label).click(); at.run()
    at.session_state["step"] = 3; at.run()
    next(b for b in at.button if "一括予測" in b.label).click(); at.run()
    at.session_state["lib_meta"] = {"scaffold": "c1([*:1])ccc([*:2])cc1", "ligands": {"R1": ["*C"], "R2": ["*O"]}}
    at.session_state["step"] = 4; at.run()
    assert not at.exception, at.exception
    assert any("母骨格と置換位置" in m.value for m in at.markdown)
    assert len(at.get("imgs")) >= 12 or len(at.get("image")) >= 12  # グリッドの構造画像


def test_library_structure_grid():
    import pandas as pd
    from molforge import state  # noqa: F401
    from molforge.library.builder import build_library
    from molforge.library.sa import sa_scores

    at = _at()
    df, _, _ = build_library("c1([*:1])ccc([*:2])cc1", {"R1": ["*C", "*O", "*F", "*Cl"], "R2": ["*C", "*O", "*N"]})
    df["SAscore"] = sa_scores(df.canonical_smiles)
    at.session_state["lib_df"] = df
    at.session_state["step"] = 1
    at.run()
    assert not at.exception, at.exception
    assert len(at.get("imgs")) >= len(df) or len(at.get("image")) >= len(df)


def test_next_and_prev_buttons_navigate():
    at = _at()
    assert at.session_state["step"] == 1
    for expected in (2, 3, 4):
        next(b for b in at.button if b.key == "btn_next").click()
        at.run()
        assert at.session_state["step"] == expected and not at.exception
    assert not any(b.key == "btn_next" for b in at.button)  # 最終ステップには無い
    next(b for b in at.button if b.key == "btn_prev").click()
    at.run()
    assert at.session_state["step"] == 3
