"""案内文面の整合性テスト。"""
from ui import guide


def test_every_step_has_a_complete_guide():
    assert set(guide.STEP_GUIDE) == {1, 2, 3, 4}
    for n, g in guide.STEP_GUIDE.items():
        assert set(g) == {"do", "need", "get"}, n
        for k, v in g.items():
            assert v.strip(), f"step{n}.{k} が空"


def test_use_cases_are_complete():
    assert len(guide.USE_CASES) == 3
    for uc in guide.USE_CASES:
        assert set(uc) == {"title", "situation", "do", "get"}
        for k, v in uc.items():
            assert v.strip(), f"{uc.get('title')}.{k} が空"


def test_glossary_entries_are_filled():
    assert len(guide.GLOSSARY) >= 8
    for term, desc in guide.GLOSSARY.items():
        assert term.strip() and len(desc.strip()) > 10, term


def test_demo_hints_cover_every_step():
    assert set(guide.DEMO_HINTS) == {1, 2, 3, 4}


def test_texts_used_by_widgets_exist():
    """step2 が参照するヘルプ文面が存在すること。"""
    assert guide.MODEL_HELP.strip() and guide.FEATURE_HELP.strip()
    assert guide.ONE_LINER.strip() and guide.COMMON_VALUE.strip()
    assert guide.DATA_REQUIREMENTS.strip() and guide.OUTCOMES
    assert "擬似値" in guide.SAMPLE_CAVEAT
