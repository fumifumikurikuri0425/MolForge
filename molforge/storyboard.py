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

# ---- アプリの概要 -------------------------------------------------------------

OVERVIEW = (
    "化学構造（SMILES）と実測した物性値から予測モデルを作り、まだ合成していない候補分子の物性を予測します。"
    "予測の信頼度（適用範囲・不確実性）を確かめながら絞り込み、どの置換基が効いているかまで見られます。"
    "ブラウザ上で完結し、プログラムを書く必要はありません。"
)

IO_INPUTS: tuple[str, ...] = (
    "実測データのCSV（SMILES と 物性値）",
    "予測したい候補（母骨格＋置換基から生成、または候補のCSV）",
)

IO_OUTPUTS: tuple[str, ...] = (
    "予測値つきの候補リスト（CSV出力可）",
    "各候補が適用範囲(AD)の内か外か、予測の不確実性",
    "合成しやすさの目安（SAscore）と、既知化合物かどうかのフラグ",
    "置換基ごとの傾向、分子上の寄与の色分け、特徴量の重要度",
    "学習済みモデルの保存（次回は学習せずに読み込める）",
)

# 図のノード用の短いラベル（IO_INPUTS / IO_OUTPUTS と同じ順・同じ件数）
IO_INPUTS_SHORT: tuple[str, ...] = ("実測データCSV", "予測したい候補")
IO_OUTPUTS_SHORT: tuple[str, ...] = ("予測値つき候補リスト", "AD判定・不確実性", "SAscore・既知フラグ", "置換基の傾向・寄与", "保存モデル")

ENTRY_NOTE = (
    "自分のデータを使う場合は、**ステップ②（学習データの読み込み）から始めるのが確実**です。"
    "候補リストに既知フラグを正しく付けるために、先に学習データを読み込んでおきます。"
)


@dataclass(frozen=True)
class Feature:
    step: int
    name: str
    headline: str
    capabilities: tuple[str, ...]  # 実装済みの機能だけを書く


FEATURES: tuple[Feature, ...] = (
    Feature(
        1, "ライブラリ構築", "予測したい候補分子のリストを用意する",
        (
            "母骨格を描き、置換位置ごとの置換基の全組み合わせを自動生成",
            "置換基はプリセットから追加でき、構造を確認してから生成できる",
            "重複の集約、既知化合物のフラグ、合成しやすさ(SAscore)の算出",
            "既存のSMILES CSVをそのまま候補として投入することも可能",
        ),
    ),
    Feature(
        2, "特徴量・モデル学習", "実測データから予測モデルを作り、精度と信頼性を確かめる",
        (
            "特徴量: Morgan Fingerprint・MACCS Keys・RDKit Fingerprint・Mordred 2D",
            "モデル: Ridge・Random Forest・LightGBM・GPR",
            "交差検証による精度確認とParity Plot",
            "適用範囲(AD)と不確実性が、実際の誤差と対応しているかの検証",
            "学習済みモデルの保存と再読込",
        ),
    ),
    Feature(
        3, "予測・AD・絞り込み", "候補を一括予測し、条件で絞り込んで合成候補を決める",
        (
            "候補の一括予測と、予測の不確実性",
            "適用範囲(AD)の判定（類似度・距離の2方式）と閾値の即時調整",
            "予測値・AD・合成しやすさ・既知かどうかで絞り込み、CSVで出力",
        ),
    ),
    Feature(
        4, "構造解析・寄与可視化", "どの置換基・どの部分構造が物性を動かしているかを確かめる",
        (
            "置換基ごとの傾向を、構造つきのランキングで確認",
            "分子上の部分構造の寄与を色分けし、多数の分子を一覧で比較",
            "SHAP・特徴量重要度による、効いている特徴量の確認",
        ),
    ),
)

AUDIENCE_WHO = "材料・機能性化学の研究者。実測は数十〜数百件で、候補は全部は作れないほど多い。"
AUDIENCE_WHEN: tuple[str, ...] = (
    "どの候補から合成するか、優先順位をつけたいとき",
    "過去に貯まった測定データを、次の判断に使いたいとき",
    "どの置換基・部分構造が物性に効いているかを知りたいとき",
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
OVERVIEW_START = "<!-- overview:start -->"
OVERVIEW_END = "<!-- overview:end -->"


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
        ]
    )


# ---- 概要の README 生成 -------------------------------------------------------

def features_table_md() -> str:
    """主な機能の表（Markdown）。Mermaidが描画されない環境でも読める。"""
    rows = ["| 画面 | 機能 | できること |", "|---|---|---|"]
    for f in FEATURES:
        caps = "<br>".join(f"・{_cell(c)}" for c in f.capabilities)
        rows.append(f"| {steps_text((f.step,))} | **{_cell(f.name)}** | {_cell(f.headline)}<br>{caps} |")
    return "\n".join(rows)


def overview_mermaid() -> str:
    """入力 → 処理（ステップ①〜④）→ 出力 の流れ（GitHubが標準で描画する）。"""
    lines = ["```mermaid", "flowchart LR"]
    lines.append('  subgraph INPUT["入力"]')
    lines.append("    direction TB")
    for i, t in enumerate(IO_INPUTS_SHORT):
        lines.append(f'    i{i}["{_mm(t)}"]')
    lines.append("  end")
    lines.append('  subgraph PROCESS["処理（4つのステップ）"]')
    lines.append("    direction TB")
    for f in FEATURES:
        lines.append(f'    p{f.step}["{CIRCLED[f.step]} {_mm(f.name)}<br/>{_mm(f.headline)}"]')
    for a, b in zip(FEATURES, FEATURES[1:]):
        lines.append(f"    p{a.step} --> p{b.step}")
    lines.append("  end")
    lines.append('  subgraph OUTPUT["出力"]')
    lines.append("    direction TB")
    for i, t in enumerate(IO_OUTPUTS_SHORT):
        lines.append(f'    o{i}["{_mm(t)}"]')
    lines.append("  end")
    lines.append("  INPUT ==> PROCESS")
    lines.append("  PROCESS ==> OUTPUT")
    lines.append("```")
    return "\n".join(lines)


def overview_block() -> str:
    """README の概要マーカー間に入る内容の全体。"""
    return "\n".join(
        [
            OVERVIEW,
            "",
            "### 入力と出力",
            "",
            "**入力**",
            "",
            "\n".join(f"- {x}" for x in IO_INPUTS),
            "",
            "**出力**",
            "",
            "\n".join(f"- {x}" for x in IO_OUTPUTS),
            "",
            overview_mermaid(),
            "",
            f"※ {ENTRY_NOTE.replace('**', '')}",
            "",
            "### 主な機能",
            "",
            features_table_md(),
            "",
            "### こんな人・場面向け",
            "",
            f"- **対象**: {AUDIENCE_WHO}",
            "- **こんなときに**",
            "\n".join(f"  - {x}" for x in AUDIENCE_WHEN),
            "",
            "### 向いていないケース",
            "",
            "\n".join(f"- {x}" for x in LIMITS),
        ]
    )
