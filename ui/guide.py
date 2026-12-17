"""使い方・利用シーン・用語の文面を1か所に集める。

各画面はここを参照して表示するだけにし、文面の重複と食い違いを防ぐ。
想定分野: 材料・機能性化学（発光材料、色素、樹脂添加剤などの物性予測）。
「これまでと何が変わるか」の文面は molforge/storyboard.py にあり、README と共有している。
"""
from __future__ import annotations

import streamlit as st

from molforge import storyboard

ONE_LINER = (
    "**実測データが少ないうちに、まだ合成していない分子の物性を予測し、"
    "どれから作るかを決めるための道具です。**"
)

COMMON_VALUE = (
    "どのシーンでも共通して、**予測をどこまで信じてよいか**を確認できます。"
    "適用範囲(AD)と不確実性が、あなたのデータで実際の誤差と対応しているかを検証し、"
    "対応していなければ警告します。当てにならない指標で絞り込んでしまうことを防ぎます。"
)

DATA_REQUIREMENTS = """
**学習データ（必須）** — CSVファイル1つ

| 列 | 内容 |
|---|---|
| SMILES列 | 構造式。列名は何でもよく、読み込み時に選びます |
| 物性列 | 予測したい数値（屈折率、融点、λmax など）。1列、数値のみ |

- **件数の目安**: 最低20〜30件。50件以上あると精度と信頼性の判定が安定します
- **同じ系統の構造**をまとめたデータが向いています。予測対象と構造が離れていると、
  適用範囲(AD)の外と判定され、予測が当てになりません
- 対数を取るべき物性（溶解度など）は、**あらかじめ変換した値**を入れてください
- 無効なSMILESや物性が空の行は、読み込み時に自動で除外し、件数を知らせます

**予測対象（必須）** — 次のどちらか
- 母骨格と置換基を指定してアプリ内で生成する（ステップ1）
- 候補構造のSMILESを含むCSVを投入する（ステップ1のCSVタブ）
"""

OUTCOMES = list(storyboard.IO_OUTPUTS)  # 概要の「出力」と同一の文面を共有

STEP_GUIDE: dict[int, dict[str, str]] = {
    1: {
        "do": "予測したい候補分子のリストを用意します。母骨格と置換基から自動生成するか、CSVを投入します。",
        "need": "母骨格のSMILESと置換基の候補、または候補構造のCSV",
        "get": "候補分子の一覧（重複を集約し、合成しやすさSAscoreと既知フラグつき）",
    },
    2: {
        "do": "実測データから予測モデルを作り、その精度と信頼性を確かめます。",
        "need": "SMILESと物性値を含むCSV（20件以上が目安）",
        "get": "学習済みモデル、交差検証の精度、AD・不確実性が機能しているかの判定",
    },
    3: {
        "do": "候補分子を一括予測し、条件で絞り込んで合成候補を決めます。",
        "need": "ステップ1の候補リストと、ステップ2の学習済みモデル",
        "get": "予測値・AD判定・不確実性つきの候補リスト（CSV出力可）",
    },
    4: {
        "do": "どの置換基・どの部分構造が物性を動かしているかを確認します。",
        "need": "ステップ3の予測結果",
        "get": "置換基ごとの傾向、分子上の寄与の色分け、特徴量の重要度",
    },
}

GLOSSARY: dict[str, str] = {
    "適用範囲 (AD)": (
        "予測が当てになる構造の範囲のこと。学習データとかけ離れた構造は外挿になり、"
        "予測値が大きく外れることがあります。学習データとの似かたで判定します。"
    ),
    "不確実性": (
        "その1件の予測がどれくらい危ういかの目安。モデルによって算出法が異なります"
        "（GPRは予測の標準偏差、ランダムフォレストは決定木ごとのばらつき、"
        "その他は学習データからの距離）。"
    ),
    "SAscore": (
        "合成のしやすさの目安（1が易しく、10が難しい）。構造の複雑さから計算する推定値で、"
        "実際の合成経路を考慮したものではありません。"
    ),
    "交差検証 (CV)": (
        "データを分割し、一部を隠して学習・予測することを繰り返して精度を測る方法。"
        "学習に使っていないデータでの予測なので、実力に近い値が出ます。"
    ),
    "OOF予測": (
        "交差検証で、その分子が学習に使われていない回に得られた予測値。"
        "AD・不確実性が機能しているかを検証する基準に使います。"
    ),
    "Parity Plot": "横軸に実測値、縦軸に予測値を取った図。対角線に近いほど精度が高いことを表します。",
    "Morgan Fingerprint": (
        "分子を、部分構造の有無のビット列に変換したもの。似た構造は似たビット列になります。"
        "計算が速く、まず試す標準的な特徴量です。"
    ),
    "Mordred記述子": (
        "分子量や極性など、分子全体の性質を表す数値を多数まとめたもの。"
        "物理的な意味が読み取りやすい反面、計算に時間がかかります。"
    ),
    "SHAP": "その予測値に、どの特徴量がどれだけ寄与したかを分解して示す手法。",
    "is_known（既知フラグ）": (
        "生成した候補のうち、学習データに同じ構造が含まれているもの。"
        "除外はせず、印をつけて残します。新規の候補だけを見たいときに絞り込めます。"
    ),
}

MODEL_HELP = (
    "まず Random Forest か LightGBM を試すのが無難です。"
    "Ridge は線形で速く、GPR は不確実性を直接出せますが、データが多いと計算量が急増します。"
    "どれが良いかは交差検証の精度で比べてください。"
)

FEATURE_HELP = (
    "Morgan Fingerprint は部分構造の有無を表す標準的な特徴量で、計算が速くまず試す選択肢です。"
    "Mordred 2D は分子全体の性質を表す記述子で、物理的な意味を読み取りやすい反面、計算に時間がかかります。"
)

DEMO_HINTS: dict[int, str] = {
    1: "**デモ**: 母骨格 × 置換基から候補分子が生成済みです。「構造一覧」タブで中身を見られます。",
    2: "**デモ**: 学習と交差検証が済んでいます。Parity Plot で精度を、"
       "「④ 信頼性の検証」で AD・不確実性が機能しているかを確認してください。",
    3: "**デモ**: 一括予測まで済んでいます。AD の閾値スライダーや絞り込み条件を動かして、"
       "候補が絞られる様子を見てください。",
    4: "**デモ**: 「R基・置換位置別の傾向」で、どの置換基が効いているかを確認できます。"
       "「部分構造ハイライト」では分子上の寄与を色分けします。",
}

SAMPLE_CAVEAT = (
    "サンプルデータの物性値は、RDKitが計算した Crippen logP にノイズを加えた**擬似値**です。"
    "実測値ではないため、数値そのものに化学的な意味はありません。動作確認用です。"
)


def step_header(n: int) -> None:
    """各ステップ冒頭の「やること / 必要なもの / 得られるもの」。"""
    g = STEP_GUIDE.get(n)
    if not g:
        return
    with st.container(border=True):
        st.markdown(f"**このステップでやること**　{g['do']}")
        c1, c2 = st.columns(2)
        c1.caption(f"**必要なもの**　{g['need']}")
        c2.caption(f"**得られるもの**　{g['get']}")
    if st.session_state.get("demo_ran") and n in DEMO_HINTS:
        st.info(DEMO_HINTS[n])


def render_glossary() -> None:
    for term, desc in GLOSSARY.items():
        st.markdown(f"**{term}**　{desc}")


def render_workflow_change() -> None:
    """工程ごとに行を揃えた前後比較。左=これまで / 右=MolForgeでは。"""
    st.caption(f"想定する利用者: {storyboard.PERSONA}")
    head = st.columns([2, 5, 1, 5])
    head[0].markdown("**工程**")
    head[1].markdown("**これまで** — 経験と勘で選ぶ")
    head[3].markdown("**MolForgeでは** — データに基づいて選ぶ")
    for i, p in enumerate(storyboard.WORKFLOW_PHASES, start=1):
        with st.container(border=True):
            c = st.columns([2, 5, 1, 5])
            c[0].markdown(f"**{i}. {p.phase}**")
            c[1].markdown(p.before)
            c[2].markdown("➡️")
            c[3].markdown(p.after)
            c[3].caption(f"{storyboard.steps_text(p.steps)}　→　**{p.outcome}**")
    st.caption(f"↻ 最後の工程のあとは、工程2に戻って再学習します。{storyboard.RETRAIN_NOTE}")


def render_shifts() -> None:
    """「変わること」の要約。数値は載せない。"""
    c = st.columns([2, 3, 3])
    c[0].markdown("**観点**")
    c[1].markdown("**これまで**")
    c[2].markdown("**MolForgeでは**")
    for aspect, before, after in storyboard.SHIFTS:
        c = st.columns([2, 3, 3])
        c[0].markdown(aspect)
        c[1].markdown(before)
        c[2].markdown(f"**{after}**")
    st.caption("削減率などの数値は載せていません。実測していない数値を示すと誤解を招くためです。")


def render_stories() -> None:
    """ユーザーストーリー: 〜として、〜したい、なぜなら〜 → これまで → MolForge → アウトカム。"""
    for i, s in enumerate(storyboard.STORIES, start=1):
        with st.container(border=True):
            st.markdown(f"**{i}. {s.title}**")
            st.markdown(f"> {s.as_a}、**{s.want}**。なぜなら、{s.because}。")
            c1, c2 = st.columns(2)
            c1.caption(f"**これまで**　{s.before}")
            c2.caption(f"**MolForgeでは**　{s.with_molforge}")
            st.success(f"**アウトカム**　{s.outcome}")


def render_limits() -> None:
    for x in storyboard.LIMITS:
        st.markdown(f"- {x}")


def _arrow(col) -> None:
    """流れ図の矢印。HTMLは使わず、標準部品だけで縦位置を合わせる。"""
    for _ in range(3):
        col.write("")
    col.markdown("### ➡️")


def render_io_flow() -> None:
    """入力 → 処理（4ステップ） → 出力 の流れ図。標準部品だけで組む。"""
    cols = st.columns([4, 1, 5, 1, 4])
    with cols[0].container(border=True):
        st.markdown("**入力**")
        for t in storyboard.IO_INPUTS:
            st.markdown(f"- {t}")
    _arrow(cols[1])
    with cols[2].container(border=True):
        st.markdown("**処理（4つのステップ）**")
        for i, f in enumerate(storyboard.FEATURES):
            st.markdown(f"**{storyboard.CIRCLED[f.step]} {f.name}**")
            st.caption(f.headline)
            if i < len(storyboard.FEATURES) - 1:
                st.markdown("↓")
    _arrow(cols[3])
    with cols[4].container(border=True):
        st.markdown("**出力**")
        for t in storyboard.IO_OUTPUTS:
            st.markdown(f"- {t}")
    st.caption(storyboard.ENTRY_NOTE)


def render_features() -> None:
    """主な機能の一覧（4件）。各カードにステップ番号と、できることを並べる。"""
    for f in storyboard.FEATURES:
        with st.container(border=True):
            st.markdown(f"**{storyboard.steps_text((f.step,))}　{f.name}**　{f.headline}")
            for c in f.capabilities:
                st.markdown(f"- {c}")


def render_audience() -> None:
    """こんな人・場面向け、と向いていないケース。"""
    st.markdown(f"**対象**　{storyboard.AUDIENCE_WHO}")
    st.markdown("**こんなときに**")
    for x in storyboard.AUDIENCE_WHEN:
        st.markdown(f"- {x}")
    with st.expander("向いていないケース"):
        render_limits()


def render_overview() -> None:
    """ホーム冒頭の「アプリの概要」。何か → 入出力の流れ → 機能 → 対象。"""
    st.markdown(storyboard.OVERVIEW)
    st.caption("すぐに試したい場合は、下の「まず動かしてみる」から、サンプルで一通り動かせます。")
    st.markdown("##### 入力から出力まで")
    render_io_flow()
    st.markdown("##### 主な機能")
    render_features()
    st.markdown("##### こんな人・場面向け")
    render_audience()
