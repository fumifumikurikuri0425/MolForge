# MolForge

分子設計・物性予測支援アプリ（仕様: `document.md`）。ライブラリ構築 → 特徴量・学習 → 予測/AD/不確実性 → 構造寄与可視化 の4ステップ。

## セットアップ・起動
```
uv sync
uv run streamlit run app.py
uv run pytest
```
Python 3.13 / mordredcommunity（Mordred 2D）を単一環境で使用。

### LightGBM（macOS）
`libomp` が無いと LightGBM は読み込めず、アプリは自動的にモデル選択肢から外します。使う場合は `brew install libomp`。

## 使い方
1. **サンプルで試す**: ステップ2で「サンプルデータを使う」（物性はCrippen logP＋ノイズの擬似値）→ 学習・CV
2. ステップ1で骨格（例 `c1([*:1])ccc([*:2])cc1`）と配位子（`*C`, `*O` …）からライブラリ生成、またはCSV投入
3. ステップ3で一括予測 → AD閾値・フィルタ → CSV出力、行選択でステップ4へ

## 規約メモ
- 置換位置: 母骨格のダミー原子（`[*:1]` / `[1*]` / `*`＝出現順）。配位子は `*` を1つ持つフラグメント。結合は単結合のみ。
- `is_known` は既知化合物（学習データ）との一致のみで付与。重複集約は `n_duplicates` / `r_history` に保持。
- ADのTanimotoは Morgan(r=2, 2048bit) 固定。距離ADは前処理後(標準化)空間のkNN距離。
- LightGBM / Ridge の不確実性は学習データへのkNN距離（`uncertainty_method=knn_distance_k5`）。
