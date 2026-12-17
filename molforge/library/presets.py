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
