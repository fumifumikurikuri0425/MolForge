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


def _trained_app(n_lib=30):
    import pandas as pd
    from molforge.schema import normalize_table

    at = _at()
    s = pd.read_csv("data/sample_train.csv")
    train, _ = normalize_table(s.head(60), "smiles", id_prefix="T")
    lib, _ = normalize_table(pd.DataFrame({"smiles": s.smiles[60:60 + n_lib]}), "smiles", id_prefix="L")
    at.session_state["train_df"], at.session_state["lib_df"] = train, lib
    at.session_state["step"] = 2
    at.run()
    next(b for b in at.button if "学習・CV" in b.label).click()
    at.run()
    return at


def test_step2_shows_reliability_verdict():
    """不確実性が誤差と対応していないサンプルデータで、警告が出ること。"""
    at = _trained_app()
    assert not at.exception, at.exception
    assert at.session_state["art"].cv.has_reliability
    texts = [w.value for w in at.warning] + [m.value for m in at.markdown] + [s.value for s in at.success]
    assert any("Spearman" in t for t in texts), "信頼性の判定が表示されていない"
    assert any("機能していません" in t for t in texts), "弱い指標への警告が出ていない"


def test_step3_shows_ad_threshold_evidence():
    at = _trained_app()
    at.session_state["step"] = 3
    at.run()
    next(b for b in at.button if "一括予測" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    caps = [c.value for c in at.caption]
    assert any("AD内の RMSE" in c for c in caps), "閾値の根拠が表示されていない"
    assert any("不確実性" in c and "ρ=" in c for c in caps), "不確実性の注意書きが出ていない"


def test_model_save_load_through_ui():
    from molforge.persistence import load_artifact, save_artifact

    at = _trained_app()
    art = at.session_state["art"]
    loaded, _ = load_artifact(save_artifact(art))
    at.session_state["art"] = None
    at.run()
    at.session_state["art"] = loaded  # 読み込み相当
    at.session_state["step"] = 3
    at.run()
    assert not at.exception, at.exception


def test_substituent_presets_render_in_step1():
    at = _at()
    at.session_state["step"] = 1
    at.run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.multiselect]
    assert any("プリセット" in str(lbl) for lbl in labels), "プリセット選択が出ていない"


def test_step1_shows_ligand_structures_and_invalid_reason():
    at = _at()
    at.session_state["step"] = 1
    at.run()
    assert not at.exception, at.exception
    assert len(at.get("imgs")) >= 5 or len(at.get("image")) >= 5  # 既定の配位子5件
    at.session_state["lig_R1"] = "*C\n*C(\n**"
    at.run()
    assert not at.exception, at.exception
    errs = " ".join(e.value for e in at.error)
    assert "*C(" in errs and "結合点" in errs or "無効" in errs


def test_step4_rgroup_shows_substituent_structures():
    import pandas as pd
    from molforge.library.builder import build_library
    from molforge.library.sa import sa_scores
    from molforge.schema import normalize_table

    at = _at()
    s = pd.read_csv("data/sample_train.csv")
    train, _ = normalize_table(s.head(60), "smiles", id_prefix="T")
    lib, _, _ = build_library("c1([*:1])ccc([*:2])cc1", {"R1": ["*C", "*O", "*F", "*Cl", "*N"], "R2": ["*C", "*O", "*Br"]})
    lib["SAscore"] = sa_scores(lib.canonical_smiles)
    at.session_state["train_df"] = train
    at.session_state["lib_df"] = lib
    at.session_state["lib_meta"] = {"scaffold": "c1([*:1])ccc([*:2])cc1", "ligands": {"R1": [], "R2": []}}
    at.session_state["step"] = 2; at.run()
    next(b for b in at.button if "学習・CV" in b.label).click(); at.run()
    at.session_state["step"] = 3; at.run()
    next(b for b in at.button if "一括予測" in b.label).click(); at.run()
    at.session_state["step"] = 4; at.run()
    assert not at.exception, at.exception
    n_img = len(at.get("imgs")) or len(at.get("image"))
    assert n_img >= 5, "R1の置換基5種の構造が出ていない"  # 母骨格(1)+R1置換基5
    assert any("平均" in c.value and "n=" in c.value for c in at.caption)
