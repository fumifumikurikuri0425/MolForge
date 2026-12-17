import numpy as np
import pandas as pd
import pytest

from molforge.features.cache import compute_features
from molforge.features.fingerprints import FeatureConfig, PRESETS
from molforge.features.preprocess import make_preprocessor
from molforge.models import ad
from molforge.models.regressors import available_models
from molforge.pipeline import predict_library, train_model
from molforge.schema import normalize_table, flag_known

TRAIN = pd.read_csv("data/sample_train.csv")


def test_normalize_drops_invalid():
    df, bad = normalize_table(pd.DataFrame({"s": ["CCO", "xx", "OCC"], "y": [1, 2, 3]}), "s")
    assert len(df) == 2 and len(bad) == 1
    assert df.canonical_smiles.tolist() == ["CCO", "CCO"]
    assert list(df.columns[:2]) == ["mol_id", "canonical_smiles"]


def test_feature_shapes():
    s = ["CCO", "c1ccccc1"]
    for cfg, n in [(FeatureConfig(), 2048), (FeatureConfig(morgan=False, maccs=True), 166), (FeatureConfig(morgan=False, rdkit_fp=True), 2048)]:
        assert compute_features(s, cfg, use_disk=False).shape == (2, n)
    cnt = compute_features(["CCCCCC"], FeatureConfig(morgan_count=True), use_disk=False)
    assert cnt.to_numpy().max() > 1


def test_mordred_nan_handling():
    X = compute_features(["CCO", "c1ccccc1", "[Na+].[Cl-]"], FeatureConfig(morgan=False, mordred=True), use_disk=False)
    assert X.shape[0] == 3 and X.shape[1] > 1000
    assert not np.isinf(X.to_numpy(dtype=float)).any()
    assert all(np.issubdtype(t, np.number) for t in X.dtypes)


def test_preprocessor_fits_on_train_only():
    tr = pd.DataFrame({"a": [1.0, 2, 3, 4], "const": [5.0] * 4, "mostly_nan": [np.nan, np.nan, np.nan, 1], "inf": [1, np.inf, 2, 3]})
    te = pd.DataFrame({"a": [100.0], "const": [9.0], "mostly_nan": [1.0], "inf": [1.0]})
    p = make_preprocessor(max_missing=0.3).fit(tr)
    out_tr, out_te = p.transform(tr), p.transform(te)
    assert list(out_tr.columns) == ["a", "inf"]  # 定数列・高欠損列は除外
    assert abs(out_tr["a"].mean()) < 1e-9  # 平均は学習データ基準
    assert out_te["a"].iloc[0] > 10  # テストは学習データの統計で標準化（リークなし）


def test_ad_judge_directions():
    assert ad.judge(np.array([0.9, 0.2, np.nan]), 0.5, ad.AD_TANIMOTO).tolist() == [True, False, False]
    assert ad.judge(np.array([0.1, 2.0]), 1.0, ad.AD_DISTANCE).tolist() == [True, False]


def test_tanimoto_self_is_one():
    t = TRAIN.smiles.tolist()
    assert np.allclose(ad.tanimoto_scores(t, t[:5], k=1), 1.0)


@pytest.mark.parametrize("model", [m for m in available_models()])
def test_train_predict_uncertainty(model):
    cfg = FeatureConfig()
    smi = TRAIN.smiles.tolist()[:60]
    X = compute_features(smi, cfg, use_disk=False)
    art = train_model(model, cfg, [f"T{i}" for i in range(60)], smi, TRAIN.y.values[:60], X, n_splits=3)
    assert np.isfinite(art.cv.rmse)
    lib = pd.DataFrame({"mol_id": ["a", "b"], "canonical_smiles": ["CCO", smi[0]]})
    out = predict_library(art, lib, compute_features(lib.canonical_smiles.tolist(), cfg, use_disk=False))
    assert out.uncertainty.notna().all()
    expected = {"GPR": "gpr_std", "Random Forest": "rf_tree_std"}.get(model, "knn_distance_k5")
    assert out.uncertainty_method.iloc[0] == expected


def test_highlight_and_importance():
    from molforge.analysis.highlight import bit_contributions, draw_highlight_svg
    from molforge.analysis.shap_utils import compute_importance

    cfg = FeatureConfig()
    smi = TRAIN.smiles.tolist()[:60]
    X = compute_features(smi, cfg, use_disk=False)
    for model in ["Ridge", "Random Forest", "GPR"]:
        art = train_model(model, cfg, [f"T{i}" for i in range(60)], smi, TRAIN.y.values[:60], X, n_splits=3)
        bits = [int(c.split("_")[1]) for c in X.columns[X.iloc[0].to_numpy() > 0]]
        contrib = bit_contributions(art.pipeline, X.iloc[[0]], cfg, bits)
        svg, tbl = draw_highlight_svg(smi[0], cfg, contrib)
        assert svg.startswith("<?xml") or "<svg" in svg
        res = compute_importance(art, art.Z_train)
        assert len(res.global_importance) > 0


def test_build_dataset_raw_and_processed():
    from molforge.dataset import PROCESSED, RAW, build_dataset, to_csv_bytes

    cfg = FeatureConfig()
    smi = TRAIN.smiles.tolist()[:40]
    X = compute_features(smi, cfg, use_disk=False)
    art = train_model("Ridge", cfg, [f"T{i}" for i in range(40)], smi, TRAIN.y.values[:40], X, n_splits=3)
    meta = pd.DataFrame({"mol_id": art.train_ids, "canonical_smiles": smi, "y": art.y})
    raw = build_dataset(meta, art, X, RAW)
    proc = build_dataset(meta, art, X, PROCESSED, Z=art.Z_train)
    assert raw.shape == (40, 3 + X.shape[1])
    assert proc.shape == (40, 3 + len(art.feature_names))
    assert list(proc.columns[:3]) == ["mol_id", "canonical_smiles", "y"]
    assert len(to_csv_bytes(proc)) > 0


def test_scaffold_svg_labels_sites():
    from molforge.analysis.rgroup import scaffold_svg

    svg = scaffold_svg("c1([*:1])ccc([*:2])cc1", highlight_site="R2")
    assert svg and "<svg" in svg
    assert scaffold_svg("c1ccccc1") is None  # 置換位置なし
