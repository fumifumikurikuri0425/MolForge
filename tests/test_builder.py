from molforge.library.builder import build_library, validate

SCAF = "c1([*:1])ccc([*:2])cc1"


def test_combination_count_and_invalid_ligands():
    rep = validate(SCAF, {"R1": ["*C", "*O", "**", "C"], "R2": ["*C", "*F"]})
    assert rep.total_combinations == 4
    assert len(rep.invalid_ligands["R1"]) == 2


def test_duplicate_aggregation_keeps_history_and_known_flag():
    df, rep, failed = build_library(SCAF, {"R1": ["*C", "*O"], "R2": ["*C", "*O"]}, known_smiles={"Cc1ccc(C)cc1"})
    assert not rep.errors and not failed
    assert len(df) == 3  # C/O と O/C が同一分子に集約
    dup = df[df.canonical_smiles == "Cc1ccc(O)cc1"].iloc[0]
    assert dup.n_duplicates == 2 and "r_history" in df.columns
    assert df.set_index("canonical_smiles").loc["Cc1ccc(C)cc1", "is_known"]
    assert len(df) == df.canonical_smiles.nunique()


def test_scaffold_without_site_is_error():
    df, rep, _ = build_library("c1ccccc1", {})
    assert rep.errors and df.empty


def test_ligand_count_limit():
    df, rep, _ = build_library(SCAF, {"R1": ["*C", "*O"], "R2": ["*C", "*O"]}, max_combinations=2)
    assert rep.errors and df.empty
