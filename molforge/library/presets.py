"""よく使う置換基（R基）のプリセット。

各SMILESは結合点のダミー原子 `*` をちょうど1つ持つ。
`builder.validate_ligand` を通ることをテストで保証している。
"""
from __future__ import annotations

SUBSTITUENT_PRESETS: dict[str, list[str]] = {
    "ハロゲン": ["*F", "*Cl", "*Br", "*I"],
    "アルキル": ["*C", "*CC", "*CCC", "*C(C)C", "*C(C)(C)C", "*C1CC1", "*C1CCCCC1"],
    "電子供与基 (EDG)": ["*O", "*OC", "*OCC", "*N", "*NC", "*N(C)C", "*SC", "*C=C"],
    "電子求引基 (EWG)": [
        "*C(F)(F)F", "*C#N", "*[N+](=O)[O-]", "*C(=O)C", "*C(=O)O",
        "*C(=O)OC", "*C(=O)N", "*S(=O)(=O)C", "*S(=O)(=O)N",
    ],
    "芳香環・複素環": ["*c1ccccc1", "*c1ccncc1", "*c1ccco1", "*c1cccs1", "*c1cc[nH]c1", "*Oc1ccccc1"],
    "極性・水素結合": ["*O", "*N", "*C(=O)N", "*C(=O)O", "*S(=O)(=O)N", "*CO", "*CCO"],
    "無置換（水素）": ["*[H]"],
}

CATEGORIES = list(SUBSTITUENT_PRESETS)


def collect(categories: list[str]) -> list[str]:
    """選んだカテゴリのSMILESを、順序を保ったまま重複なく集める。"""
    out: list[str] = []
    for c in categories:
        for s in SUBSTITUENT_PRESETS.get(c, []):
            if s not in out:
                out.append(s)
    return out


def merge_into(existing_text: str, additions: list[str]) -> str:
    """既存のテキストエリア内容へ、重複を避けて追記する。"""
    lines = [x.strip() for x in existing_text.splitlines() if x.strip()]
    for s in additions:
        if s not in lines:
            lines.append(s)
    return "\n".join(lines)


# ---- 母骨格のプリセット -------------------------------------------------------
# Ketcherでの描画が難しい／面倒な定番の芯。置換位置は [*:n] で示す。
# どの位置が R1/R2 かは、選んだ後にステップ1の母骨格プレビューで確認できる。
SCAFFOLD_PRESETS: dict[str, str] = {
    "ベンゼン（1,4-位）": "c1([*:1])ccc([*:2])cc1",
    "ナフタレン（2,6-位）": "[*:1]c1ccc2cc([*:2])ccc2c1",
    "アントラセン（9,10-位）": "c1ccc2c([*:1])c3ccccc3c([*:2])c2c1",
    "アントラセン（2,6-位）": "[*:1]c1ccc2cc3cc([*:2])ccc3cc2c1",
    "ビフェニル（4,4'-位）": "[*:1]c1ccc(cc1)c1ccc([*:2])cc1",
    "フルオレン（2,7-位）": "[*:1]c1ccc2c(c1)Cc1cc([*:2])ccc12",
    "カルバゾール（3,6-位）": "[*:1]c1ccc2[nH]c3ccc([*:2])cc3c2c1",
    "チオフェン（2,5-位）": "[*:1]c1ccc([*:2])s1",
    "ピリジン（2,5-位）": "[*:1]c1ccc([*:2])nc1",
}

# 各プリセットの置換位置を水素に置き換えたときの母体（検証用。構造の取り違えを防ぐ）
SCAFFOLD_PARENTS: dict[str, str] = {
    "ベンゼン（1,4-位）": "c1ccccc1",
    "ナフタレン（2,6-位）": "c1ccc2ccccc2c1",
    "アントラセン（9,10-位）": "c1ccc2cc3ccccc3cc2c1",
    "アントラセン（2,6-位）": "c1ccc2cc3ccccc3cc2c1",
    "ビフェニル（4,4'-位）": "c1ccc(cc1)c1ccccc1",
    "フルオレン（2,7-位）": "C1c2ccccc2-c2ccccc12",
    "カルバゾール（3,6-位）": "c1ccc2c(c1)[nH]c1ccccc12",
    "チオフェン（2,5-位）": "c1ccsc1",
    "ピリジン（2,5-位）": "c1ccncc1",
}

DEFAULT_SCAFFOLD = SCAFFOLD_PRESETS["ベンゼン（1,4-位）"]
