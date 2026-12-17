"""Streamlit AppTest による画面フロー確認（CSV直接投入ルート含む）。"""
from streamlit.testing.v1 import AppTest


def _at():
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    at.run()
    return at


def test_all_pages_render_without_exception():
    at = _at()
    for step in (0, 1, 2, 3, 4):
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
    assert at.session_state["step"] == 0  # 起動直後はホーム
    for expected in (1, 2, 3, 4):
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


def test_home_shows_overview_first_then_workflow_change():
    from molforge import storyboard

    at = _at()
    assert at.session_state["step"] == 0
    assert not at.exception, at.exception
    heads = [h.value for h in at.subheader]
    # 概要が、前後比較より先に出る
    assert "アプリの概要" in heads and "これまでと何が変わるか" in heads
    assert heads.index("アプリの概要") < heads.index("これまでと何が変わるか") < heads.index("ユーザーストーリー")
    body = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [s.value for s in at.success])
    # 概要: 何か・入出力・4機能・対象
    assert storyboard.OVERVIEW in body
    for t in storyboard.IO_INPUTS + storyboard.IO_OUTPUTS:
        assert t in body, t
    for f in storyboard.FEATURES:
        assert f.name in body, f.name
        for c in f.capabilities:
            assert c in body, c
    assert storyboard.AUDIENCE_WHO in body
    for x in storyboard.AUDIENCE_WHEN:
        assert x in body, x
    # 前後比較とストーリー（従来どおり）
    for p in storyboard.WORKFLOW_PHASES:
        assert p.before in body and p.after in body and p.outcome in body, p.phase
    for st_ in storyboard.STORIES:
        assert st_.title in body and st_.outcome in body, st_.title
    assert "擬似値" in body


def test_home_no_longer_duplicates_overview_sections_at_the_bottom():
    """概要へ統合した「得られるもの」「4ステップの流れ」が、下部に重複して残っていないこと。"""
    at = _at()
    heads = [h.value for h in at.subheader]
    assert "得られるもの" not in heads and "4ステップの流れ" not in heads
    assert "用意するもの" in heads  # こちらは残す
    # ステップ②から始める注意は1か所だけ
    body = " ".join([c.value for c in at.caption] + [m.value for m in at.markdown])
    assert body.count("ステップ②（学習データの読み込み）から始めるのが確実") == 1


def test_home_points_to_the_demo_from_the_overview():
    at = _at()
    caps = " ".join(c.value for c in at.caption)
    assert "まず動かしてみる" in caps
    assert any(b.key == "run_demo" for b in at.button)


def test_one_click_demo_prepares_every_step():
    at = _at()
    next(b for b in at.button if b.key == "run_demo").click()
    at.run()
    assert not at.exception, at.exception
    for key in ("train_df", "lib_df", "art", "pred_df", "pred_ctx"):
        assert at.session_state[key] is not None, f"{key} が用意されていない"
    assert at.session_state["demo_ran"] and at.session_state["step"] == 2
    ctx = at.session_state["pred_ctx"]
    assert "X_lib" in ctx and "Z_lib" in ctx
    assert len(at.session_state["pred_df"]) == len(at.session_state["lib_df"])
    # デモ後はステップ4まで中身入りで描画できる
    for step in (1, 2, 3, 4):
        at.session_state["step"] = step
        at.run()
        assert not at.exception, f"step{step}: {at.exception}"
    infos = " ".join(i.value for i in at.info)
    assert "デモ" in infos, "デモの見どころ案内が出ていない"


def test_every_step_shows_its_guide_header():
    from ui import guide

    at = _at()
    for step, g in guide.STEP_GUIDE.items():
        at.session_state["step"] = step
        at.run()
        assert not at.exception, at.exception
        body = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])
        assert g["do"] in body, f"step{step} のやることが出ていない"
        assert g["need"] in body and g["get"] in body
