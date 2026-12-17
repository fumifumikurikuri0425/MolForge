"""「これまでの進め方が、MolForgeでどう変わるか」の文面とその生成関数。

画面（ui/guide.py）と README の両方がここを参照するので、食い違いが起きない。
Streamlit 非依存の純粋データなので、単体テストできる。

方針:
* 起点は「経験と勘で候補を選ぶ」進め方（ユーザー確認済み）
* **数値は入れない**。実測していない削減率は誤解を招くため、工程・判断・根拠の違いで示す
* 機能として無いものを、あるかのように書かない
"""
from __future__ import annotations

from dataclasses import dataclass

PERSONA = "材料開発の研究者。発光材料の側鎖設計を担当し、実測は30件ほど。"

# 画面番号 → 名前（app.py の STEPS と対応）
STEP_NAMES = {
    1: "ライブラリ構築",
    2: "特徴量・モデル学習",
    3: "予測・AD・絞り込み",
    4: "構造解析・寄与可視化",
}
CIRCLED = {1: "①", 2: "②", 3: "③", 4: "④"}


@dataclass(frozen=True)
class Phase:
    phase: str  # 工程名
    before: str  # これまで
    after: str  # MolForgeでは
    steps: tuple[int, ...]  # 対応する画面（複数にまたがる工程もある）
    outcome: str  # 何が変わるか


WORKFLOW_PHASES: tuple[Phase, ...] = (
    Phase(
        "候補を挙げる",
        "経験から、思いつく置換基を数個選ぶ",
        "母骨格 × 置換基の全組み合わせを自動生成（重複は集約）",
        (1,),
        "見落としていた組み合わせも含め、全体を見渡せる",
    ),
    Phase(
        "根拠を用意する",
        "過去の結果はExcelやノートに散在。頭の中で類推する",
        "実測データCSVからモデルを学習し、交差検証で精度を確認",
        (2,),
        "判断の根拠が、手元のデータに基づく数値になる",
    ),
    Phase(
        "予測を信じてよいか判断する",
        "確かめる手段がない。当たるかは作ってみるまで分からない",
        "適用範囲(AD)と不確実性が実際の誤差と対応しているか検証し、効いていなければ警告",
        (2, 3),
        "「この予測は当てにならない」と合成する前に分かる",
    ),
    Phase(
        "候補を絞る",
        "感覚で数個に絞る",
        "予測値・AD内・合成しやすさ・新規性で絞り込み、優先順位リストを出力",
        (3,),
        "根拠つきの優先順位リスト（CSV）が手に入る",
    ),
    Phase(
        "設計指針を得る",
        "結果を見て経験則を更新する（暗黙知のまま）",
        "置換基ごとの傾向、分子上の寄与、特徴量の重要度を可視化",
        (4,),
        "次の設計の指針が、見える形で残る",
    ),
    Phase(
        "次の一手",
        "合成→測定→結果を見て、また勘で考える",
        "上位候補だけ合成・測定し、新しい実測値をCSVに追記してステップ②で読み直し、再学習",
        (2,),
        "測るたびに予測が賢くなる循環ができる",
    ),
)

# 再学習の運用上の注意。機能として無いものを、あるかのように読ませない。
RETRAIN_NOTE = (
    "再学習は、新しい実測値を**CSVに追記して、ステップ②で読み直す**運用です"
    "（アプリ内にデータを追記する機能はありません）。"
)


@dataclass(frozen=True)
class Story:
    title: str
    as_a: str
    want: str
    because: str
    before: str
    with_molforge: str
    outcome: str


STORIES: tuple[Story, ...] = (
    Story(
        "側鎖スクリーニング — どれから合成するか決める",
        "材料開発の研究者として",
        "数百ある組み合わせから、合成する順番を決めたい",
        "全部は作れないから",
        "思いつく数個を、経験と勘で選んで合成していた",
        "母骨格と置換基から全組み合わせを生成し、実測30件で学習したモデルで一括予測。"
        "予測の信頼度（AD・不確実性）つきで絞り込む",
        "次に作る候補が、根拠つきの優先順位で決まる",
    ),
    Story(
        "社内測定データの活用",
        "過去の測定データ（CSV）を持つ研究者として",
        "検討中の候補の値を、作る前に知りたい",
        "測定の手戻りを減らしたいから",
        "測定データはフォルダに眠っていて、次の判断には使われていなかった",
        "測定データCSVを学習データに、候補構造のCSVを予測対象に投入する（母骨格からの生成は不要）",
        "蓄積したデータが、次の判断に直接使える",
    ),
    Story(
        "構造と物性の関係をつかむ",
        "次の骨格設計に活かしたい研究者として",
        "どの置換基・どの部分構造が物性を動かしているかを知りたい",
        "設計の指針が欲しいから",
        "経験則として頭の中にあるだけで、他の人と共有できなかった",
        "置換位置ごとに置換基を平均予測値の順で並べ、分子上の寄与を色分けし、SHAPで特徴量の効きを見る",
        "設計指針が、共有できる形で残る",
    ),
)

# 「変わること」の要約。数値は入れない。
SHIFTS: tuple[tuple[str, str, str], ...] = (
    ("見渡す範囲", "思いついた数個", "全組み合わせ"),
    ("選ぶ根拠", "経験と勘", "実測データに基づく予測"),
    ("予測の信頼性", "確かめる手段がない", "検証され、足りなければ警告される"),
    ("実測データの効き方", "散在していて次に活きにくい", "再学習で積み上がる"),
    ("知見の共有", "個人の頭の中", "保存したモデルとCSVで共有できる"),
)

# 期待値を正しく置くための、向いていないケース
LIMITS: tuple[str, ...] = (
    "学習データと構造の系統が大きく離れた候補（適用範囲(AD)の外と判定され、予測は当てになりません）",
    "実測がごく少ない場合（20件未満）。精度と信頼性の判定が不安定になります",
    "3D構造・立体配座に強く依存する物性、分類タスク（現在は対象外です）",
)


def steps_label(steps: tuple[int, ...]) -> str:
    """対応する画面を「②③」のように表す。"""
    return "".join(CIRCLED[s] for s in steps)


def steps_text(steps: tuple[int, ...]) -> str:
    """対応する画面を「ステップ②③」のように表す。"""
    return f"ステップ{steps_label(steps)}"


# ---- README 生成 --------------------------------------------------------------

README_START = "<!-- workflow:start -->"
README_END = "<!-- workflow:end -->"


def _cell(text: str) -> str:
    """Markdown表のセル用。区切り文字と改行を無害化する。"""
    return text.replace("|", "／").replace("\n", " ")


def workflow_table_md() -> str:
    """工程ごとの前後比較（Markdown表）。Mermaidが描画されない環境でも必ず読める。"""
    rows = [
        "| 工程 | これまで | MolForgeでは | 画面 | 何が変わるか |",
        "|---|---|---|---|---|",
    ]
    for p in WORKFLOW_PHASES:
        rows.append(
            f"| **{_cell(p.phase)}** | {_cell(p.before)} | {_cell(p.after)} "
            f"| {steps_text(p.steps)} | {_cell(p.outcome)} |"
        )
    return "\n".join(rows)


def _mm(text: str) -> str:
    """Mermaidのノード文用。構文を壊す文字を置換する。"""
    for src, dst in (('"', "'"), ("[", "（"), ("]", "）"), ("|", "／"), ("<", "＜"), (">", "＞")):
        text = text.replace(src, dst)
    return text


def workflow_mermaid() -> str:
    """Before/After を並べた Mermaid の flowchart（GitHubが標準で描画する）。

    After の各ノードに画面番号を付け、最後の工程から再学習のステップ②へ破線で戻す。
    """
    lines = ["```mermaid", "flowchart LR"]
    lines.append('  subgraph BEFORE["これまで — 経験と勘で選ぶ"]')
    lines.append("    direction TB")
    for i, p in enumerate(WORKFLOW_PHASES):
        lines.append(f'    b{i}["{_mm(p.phase)}<br/>{_mm(p.before)}"]')
    for i in range(len(WORKFLOW_PHASES) - 1):
        lines.append(f"    b{i} --> b{i + 1}")
    lines.append("  end")
    lines.append('  subgraph AFTER["MolForgeでは — データに基づいて選ぶ"]')
    lines.append("    direction TB")
    for i, p in enumerate(WORKFLOW_PHASES):
        lines.append(f'    a{i}["{_mm(p.phase)}（{steps_text(p.steps)}）<br/>{_mm(p.after)}"]')
    for i in range(len(WORKFLOW_PHASES) - 1):
        lines.append(f"    a{i} --> a{i + 1}")
    last = len(WORKFLOW_PHASES) - 1
    retrain_target = next(i for i, p in enumerate(WORKFLOW_PHASES) if p.steps == (2,))
    lines.append(f'    a{last} -. "新しい実測値を追記して再学習" .-> a{retrain_target}')
    lines.append("  end")
    lines.append("  BEFORE ==> AFTER")
    lines.append("```")
    return "\n".join(lines)


def stories_md() -> str:
    """ユーザーストーリー（README用）。"""
    out = []
    for i, s in enumerate(STORIES, start=1):
        out += [
            f"**{i}. {s.title}**",
            "",
            f"> {s.as_a}、**{s.want}**。なぜなら、{s.because}。",
            "",
            f"- **これまで**: {s.before}",
            f"- **MolForgeでは**: {s.with_molforge}",
            f"- **アウトカム**: {s.outcome}",
            "",
        ]
    return "\n".join(out).rstrip()


def shifts_md() -> str:
    rows = ["| 観点 | これまで | MolForgeでは |", "|---|---|---|"]
    rows += [f"| {a} | {b} | {c} |" for a, b, c in SHIFTS]
    return "\n".join(rows)


def readme_block() -> str:
    """README のマーカー間に入る内容の全体。"""
    return "\n".join(
        [
            f"> 想定する利用者: {PERSONA}",
            "",
            "### 工程ごとの変化",
            "",
            workflow_table_md(),
            "",
            f"※ {RETRAIN_NOTE.replace('**', '')}",
            "",
            workflow_mermaid(),
            "",
            "### 変わること",
            "",
            shifts_md(),
            "",
            "※ 削減率などの数値は載せていません。実測していない数値を示すと誤解を招くためです。",
            "",
            "## ユーザーストーリー",
            "",
            stories_md(),
            "",
            "## 向いていないケース",
            "",
            "\n".join(f"- {x}" for x in LIMITS),
        ]
    )
