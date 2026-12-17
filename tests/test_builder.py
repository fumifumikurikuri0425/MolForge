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


# ---- 母骨格が複数の分子に分かれている場合（Ketcherのキャンバスに不要な構造が残っている等） ----------
# Ketcher が実際に返した文字列。初期のベンゼン(R1/R2)を消さずにアントラセンを追加して Apply したもの。
KETCHER_BENZENE_PLUS_ANTHRACENE = (
    "c1%91ccc%92cc1.[*:1]%91.[*:2]%92.C1=C2C(C=C3C=CC=CC3=C2)=CC=C1 |$;;;;;;_R1;_R2;;;;;;;;;;;;;;$|"
)
# アントラセンだけを描いて Apply した場合に Ketcher が返した文字列（置換位置なし）
KETCHER_ANTHRACENE_ONLY = "C1=C2C(C=C3C=CC=CC3=C2)=CC=C1"


def test_scaffold_split_into_several_molecules_is_rejected_not_silently_mixed():
    """以前は 'Cc1ccc(O)cc1.c1ccc2cc3ccccc3cc2c1' のような混合物を黙って生成していた。"""
    from molforge.library.builder import parse_scaffold

    mol, sites, errors = parse_scaffold(KETCHER_BENZENE_PLUS_ANTHRACENE)
    assert any("2 つの分子に分かれて" in e for e in errors), errors
    df, rep, _ = build_library(KETCHER_BENZENE_PLUS_ANTHRACENE, {"R1": ["*C"], "R2": ["*O"]})
    assert df.empty and rep.errors  # 生成されない
    assert not any("." in s for s in df.get("canonical_smiles", []))


def test_split_scaffold_error_tells_how_many_pieces_and_what_to_do():
    from molforge.library.builder import parse_scaffold

    _, _, errors = parse_scaffold(KETCHER_BENZENE_PLUS_ANTHRACENE)
    msg = " ".join(errors)
    assert "2" in msg and ("キャンバス" in msg or "削除" in msg)


def test_single_connected_scaffold_is_unaffected():
    from molforge.library.builder import parse_scaffold

    for smi in ("c1([*:1])ccc([*:2])cc1", "c1ccc2c([*:1])c3ccccc3c([*:2])c2c1",
                "c1%91ccc%92cc1.[*:1]%91.[*:2]%92"):  # 環閉鎖でつながったR基は1分子として扱う
        _, sites, errors = parse_scaffold(smi)
        assert not errors and len(sites) == 2, (smi, errors)


def test_anthracene_without_sites_says_how_to_add_them():
    """アントラセン単体（置換位置なし）のとき、R基の付け方を案内すること。"""
    from molforge.library.builder import parse_scaffold

    _, sites, errors = parse_scaffold(KETCHER_ANTHRACENE_ONLY)
    assert not sites and errors
    assert any("R-Group" in e or "R基" in e for e in errors)
