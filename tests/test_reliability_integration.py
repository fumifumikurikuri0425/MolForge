"""OOFでの信頼性データ収集・モデル保存・プリセット・分子単位キャッシュの結合テスト。"""
import numpy as np
import pandas as pd
import pytest

from molforge.features.cache import compute_features
from molforge.features.fingerprints import FeatureConfig
from molforge.models import ad
from molforge.pipeline import predict_library, train_model

TRAIN = pd.read_csv("data/sample_train.csv").head(60)
SMI = TRAIN.smiles.tolist()
CFG = FeatureConfig()


@pytest.fixture(scope="module")
def artifact():
    X = compute_features(SMI, CFG, use_disk=True)
    return train_model("Random Forest", CFG, [f"T{i}" for i in range(len(SMI))], SMI, TRAIN.y.values, X, n_splits=3)


def test_cv_collects_oof_reliability(artifact):
    cv = artifact.cv
    assert cv.has_reliability
    for arr in (cv.oof_uncertainty, cv.oof_ad_tanimoto, cv.oof_ad_distance):
        assert arr is not None and len(arr) == len(SMI) and np.isfinite(arr).all()
    assert cv.uncertainty_method == "rf_tree_std"
    assert np.allclose(cv.abs_error, np.abs(cv.oof - TRAIN.y.values))


def test_oof_ad_is_not_leaky(artifact):
    """ADスコアはfold-train基準。全データ基準より必ず悲観的（類似度は低く、距離は大きい）。"""
    leaky_sim = ad.tanimoto_scores(SMI, SMI, k=1)
    assert np.allclose(leaky_sim, 1.0)  # 全データ基準だと自分自身が最近傍で常に1.0
    oof_sim = artifact.cv.oof_ad_tanimoto
    assert (oof_sim <= leaky_sim + 1e-9).all()
    assert oof_sim.max() < 1.0 - 1e-9  # 自分自身を参照していない

    leaky_dist = artifact.knn_ref.distances(artifact.Z_train, k=1)
    assert np.allclose(leaky_dist, 0.0, atol=1e-6)  # 全データ基準だと距離0
    assert (artifact.cv.oof_ad_distance >= leaky_dist - 1e-9).all()
    assert artifact.cv.oof_ad_distance.max() > 0


def test_save_load_roundtrip_preserves_predictions(artifact):
    from molforge.persistence import estimate_size_mb, load_artifact, save_artifact

    data = save_artifact(artifact)
    loaded, summary = load_artifact(data)
    assert summary["model_name"] == "Random Forest" and summary["n_train"] == len(SMI)
    assert summary["cv"]["RMSE"] == pytest.approx(artifact.cv.rmse)
    assert estimate_size_mb(artifact) > 0

    lib = pd.DataFrame({"mol_id": ["a", "b"], "canonical_smiles": ["CCO", SMI[0]]})
    X = compute_features(lib.canonical_smiles.tolist(), CFG, use_disk=False)
    before, after = predict_library(artifact, lib, X), predict_library(loaded, lib, X)
    assert np.allclose(before.pred_y, after.pred_y)
    assert np.allclose(before.uncertainty, after.uncertainty)
    assert loaded.cv.has_reliability  # 信頼性の検証データも保持される


def test_load_rejects_non_molforge_payload():
    import io

    import joblib

    from molforge.persistence import load_artifact

    with pytest.raises(ValueError):
        load_artifact(b"not a model")
    buf = io.BytesIO()
    joblib.dump({"summary": {"format_version": 999}, "artifact": object()}, buf)
    with pytest.raises(ValueError, match="バージョン"):
        load_artifact(buf.getvalue())


def test_all_presets_are_valid_ligands():
    from molforge.library.builder import build_library, validate_ligand
    from molforge.library.presets import CATEGORIES, collect, merge_into

    every = collect(CATEGORIES)
    assert len(every) > 20
    for smi in every:
        mol, why = validate_ligand(smi)
        assert mol is not None, f"{smi}: {why}"
    # 実際に母骨格へ結合できること
    df, rep, failed = build_library("c1([*:1])ccccc1", {"R1": every})
    assert not rep.errors and not failed and len(df) >= 1
    assert merge_into("*C\n*F", ["*F", "*Br"]) == "*C\n*F\n*Br"  # 重複は足さない


def test_hydrogen_preset_merges_with_unsubstituted_scaffold():
    """`*[H]` は明示的Hを残さず、無置換の分子として集約されること。"""
    from molforge.library.builder import build_library

    df, _, _ = build_library("c1([*:1])ccc([*:2])cc1", {"R1": ["*C", "*[H]"], "R2": ["*C", "*[H]"]})
    smiles = set(df.canonical_smiles)
    assert "c1ccccc1" in smiles and "Cc1ccccc1" in smiles
    assert not any("[H]" in s for s in smiles)
    assert int(df.loc[df.canonical_smiles == "Cc1ccccc1", "n_duplicates"].iloc[0]) == 2


def test_mordred_cache_only_computes_new_molecules(tmp_path, monkeypatch):
    """分子を足したとき、未計算の分子だけを計算すること。"""
    import molforge.features.cache as cache_mod
    import molforge.features.fingerprints as fp_mod

    monkeypatch.setattr(cache_mod, "MOL_CACHE_DIR", tmp_path)
    calls = []
    original = fp_mod.block_frame

    def spy(smiles, block, cfg, progress=None):
        calls.append(len(smiles))
        return original(smiles, block, cfg, progress=progress)

    monkeypatch.setattr(cache_mod, "block_frame", spy)
    cfg = FeatureConfig(morgan=False, mordred=True)
    first = cache_mod.compute_features(SMI[:10], cfg)
    second = cache_mod.compute_features(SMI[:13], cfg)
    assert calls == [10, 3]  # 2回目は新規3分子だけ
    assert np.allclose(first.to_numpy(), second.iloc[:10].to_numpy(), equal_nan=True)
    # 重複SMILESを含めても行順どおりに返る
    dup = cache_mod.compute_features([SMI[0], SMI[0], SMI[1]], cfg)
    assert dup.shape[0] == 3
    assert np.allclose(dup.iloc[0].to_numpy(), dup.iloc[1].to_numpy(), equal_nan=True)


def test_substituent_svg_draws_all_presets_with_site_label():
    from molforge.library.draw import substituent_svg
    from molforge.library.presets import CATEGORIES, collect

    for smi in collect(CATEGORIES):
        assert substituent_svg(smi, "R1"), smi
    assert substituent_svg("*C(", "R1") is None and substituent_svg("", "R1") is None
    # 結合点ラベルが描画に反映される（ラベルが違えばSVGも変わる）
    assert substituent_svg("*C(F)(F)F", "R1") != substituent_svg("*C(F)(F)F", "R2")
    assert substituent_svg("*[H]", "R1")
