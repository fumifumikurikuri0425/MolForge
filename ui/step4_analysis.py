"""ステップ4: 構造解析・寄与可視化"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from molforge.analysis import rgroup
from molforge.analysis.highlight import bit_contributions, draw_highlight_svg, highlight_vmax, molecule_contributions
from molforge.analysis.shap_utils import compute_importance
from molforge.schema import SMILES_COL, smiles_hash
from ui import guide
from ui.common import need, sub_svg


def _select_molecule(df: pd.DataFrame) -> str | None:
    ids = df["mol_id"].tolist()
    cur = st.session_state.get("selected_mol_id")
    idx = ids.index(cur) if cur in ids else 0
    sel = st.selectbox("対象分子（ステップ3で選択した分子が初期値）", ids, index=idx,
                       format_func=lambda i: f"{i}  {df.loc[df.mol_id == i, SMILES_COL].iloc[0]}")
    st.session_state["selected_mol_id"] = sel
    return sel


def _scaffold_header() -> None:
    """どの置換位置(R1, R2…)の話かを示すため、母骨格を上部に表示する。"""
    meta = st.session_state.get("lib_meta")
    if not meta:
        st.caption("母骨格: ライブラリがCSV直接投入のため、置換位置情報はありません。")
        return
    svg = rgroup.scaffold_svg(meta["scaffold"], highlight_site=st.session_state.get("rsite"))
    with st.container(border=True):
        l, r = st.columns([2, 3])
        if svg:
            l.image(svg, width="stretch")
        r.markdown("**母骨格と置換位置**")
        r.caption("ラベル付きの原子が各置換位置です。「R基・置換位置別の傾向」で選んだ置換位置はオレンジで強調されます。")
        rows = [{"置換位置": k, "配位子数": len(v), "配位子": "  ".join(v[:8]) + (" …" if len(v) > 8 else "")}
                for k, v in meta["ligands"].items()]
        r.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        r.code(meta["scaffold"], language=None)


def _model_key(art) -> str:
    """モデルを一意に識別する文字列。再学習後に古い寄与を返さないためキャッシュキーに含める。"""
    return f"{art.model_name}|{sorted(art.cfg.to_dict().items())}|{smiles_hash(art.train_smiles)}|{art.seed}"


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_contributions(
    mol_ids: tuple[str, ...], rows: tuple[int, ...], model_key: str, _art, _X
) -> list[dict[int, float]]:
    """ページ送りのたびに再計算しないようキャッシュ（_付き引数はハッシュ対象外）。"""
    return molecule_contributions(_art.pipeline, _X, list(rows), _art.cfg)


def _substituent_cards(summ: pd.DataFrame, site: str) -> None:
    """置換基を構造付きのカードで、平均予測値の順に並べる。"""
    c = st.columns([2, 1, 1])
    order = c[0].radio("並び順", ["平均pred_y 降順", "平均pred_y 昇順"], horizontal=True, key="sub_order")
    ncols = int(c[1].selectbox("列数", [4, 5, 6], index=1, key="sub_ncols"))
    limit = c[2].selectbox("表示件数", [12, 24, 48, "すべて"], index=1, key="sub_limit")
    ranked = summ.sort_values("mean", ascending=order.endswith("昇順")).reset_index(drop=True)
    total = len(ranked)
    if limit != "すべて":
        ranked = ranked.head(int(limit))
    st.caption(f"{site} の置換基 {total} 種のうち {len(ranked)} 種を表示。構造の結合点が {site} です。")
    rows = list(ranked.iterrows())
    for start in range(0, len(rows), ncols):
        cols = st.columns(ncols)
        for col, (i, row) in zip(cols, rows[start:start + ncols]):
            with col:
                smi = str(row[site])
                svg = sub_svg(smi, site)
                if svg:
                    st.image(svg, width="stretch")
                else:
                    st.code(smi, language=None)
                lines = [f"**#{i + 1}** `{smi}`", f"平均 **{row['mean']:.2f}**（n={int(row['count'])}）"]
                extra = []
                if "ad_in_ratio" in row and pd.notna(row["ad_in_ratio"]):
                    extra.append(f"AD内 {row['ad_in_ratio']:.0%}")
                if "SAscore_mean" in row and pd.notna(row["SAscore_mean"]):
                    extra.append(f"SA {row['SAscore_mean']:.1f}")
                if extra:
                    lines.append(" ・ ".join(extra))
                st.caption("  \n".join(lines))


def _grid(art, df: pd.DataFrame, ctx) -> None:
    """多数分子のハイライトをカード状に一覧表示（ページング・共通色スケール）。"""
    src_opts = ["ライブラリ全体"]
    filt = st.session_state.get("filtered_df")
    if filt is not None:
        src_opts.insert(0, f"ステップ3の絞り込み結果（{len(filt):,}件）")
    c = st.columns([3, 1, 1, 1])
    src = c[0].selectbox("対象", src_opts)
    per_page = c[1].selectbox("1ページの件数", [12, 24, 48, 96], index=1)
    ncols = c[2].selectbox("列数", [3, 4, 5, 6], index=1)
    shared = c[3].checkbox("色スケール共通", value=True, help="ページ内で寄与の大きさを揃えて比較できます")
    base = filt if src != "ライブラリ全体" else df
    if len(base) == 0:
        st.info("対象の分子がありません。")
        return
    c = st.columns([2, 1, 2])
    sort_col = c[0].selectbox("並び順", ["ステップ3の順", "pred_y 降順", "pred_y 昇順", "uncertainty 降順"], key="grid_sort")
    base = {"pred_y 降順": base.sort_values("pred_y", ascending=False),
            "pred_y 昇順": base.sort_values("pred_y"),
            "uncertainty 降順": base.sort_values("uncertainty", ascending=False)}.get(sort_col, base)
    n_pages = max(1, -(-len(base) // per_page))
    page = int(c[1].number_input("ページ", 1, n_pages, 1)) 
    c[2].caption(f"{len(base):,}件 / {n_pages} ページ")
    chunk = base.iloc[(page - 1) * per_page: page * per_page]
    pos = [int(df.index[df.mol_id == m][0]) for m in chunk["mol_id"]]
    smis = chunk[SMILES_COL].tolist()
    with st.spinner(f"{len(chunk)}分子の寄与を計算中…"):
        contribs = _cached_contributions(tuple(chunk["mol_id"]), tuple(pos), _model_key(art), art, ctx["X_lib"])
        vmax = highlight_vmax(smis, art.cfg, contribs) if shared else None
        items = []
        for (_, row), smi, ct in zip(chunk.iterrows(), smis, contribs):
            svg, _ = draw_highlight_svg(smi, art.cfg, ct, size=(300, 220), vmax=vmax)
            ad_txt = "" if "in_ad" not in row else (" ・AD内" if row["in_ad"] else " ・AD外")
            items.append((svg, f"**{row['mol_id']}**  pred={row['pred_y']:.2f}{ad_txt}"))
    for start in range(0, len(items), ncols):
        cols = st.columns(ncols)
        for col, (svg, cap) in zip(cols, items[start:start + ncols]):
            with col:
                st.image(svg, width="stretch")
                st.caption(cap)
    st.caption("赤: 予測値を上げる部分構造 / 青: 下げる部分構造。"
               + ("色の濃さはこのページ内で共通です。" if shared else "色の濃さは分子ごとに正規化されています。"))


def render() -> None:
    st.header("ステップ4：構造解析・寄与可視化")
    guide.step_header(4)
    art = st.session_state.get("art")
    df = st.session_state.get("view_df") if st.session_state.get("pred_df") is not None else None
    if not need(art is not None and df is not None, "ステップ3でライブラリの予測を実行してください。"):
        return
    ctx = st.session_state["pred_ctx"]
    _scaffold_header()
    t1, t2, t3 = st.tabs(["R基・置換位置別の傾向", "部分構造ハイライト", "SHAP / 記述子重要度"])

    # ---- 1. R基別 ----
    with t1:
        rcols = rgroup.r_columns(df)
        if not rcols:
            st.info("R基情報がありません（CSV直接投入のライブラリ等）。ステップ1の生成ライブラリで利用できます。")
        else:
            site = st.selectbox("置換位置", rcols, key="rsite")
            summ = rgroup.summarize_by_site(df, site)
            _substituent_cards(summ, site)
            with st.expander("集計表"):
                st.dataframe(summ.round(3), width="stretch", hide_index=True)
            fig = px.box(df, x=site, y="pred_y", points="all", category_orders={site: summ[site].tolist()})
            fig.update_layout(height=400, margin=dict(t=20))
            st.plotly_chart(fig, width="stretch")
            if "in_ad" in df:
                bar = px.bar(summ, x=site, y="ad_in_ratio", title="AD内割合")
                st.plotly_chart(bar, width="stretch")
            if len(rcols) >= 2:
                c = st.columns(2)
                sx = c[0].selectbox("横軸", rcols, index=0, key="hx")
                sy = c[1].selectbox("縦軸", rcols, index=1, key="hy")
                if sx != sy:
                    hm = rgroup.pair_heatmap_table(df, sx, sy)
                    st.plotly_chart(px.imshow(hm, aspect="auto", color_continuous_scale="RdBu_r", labels=dict(color="平均pred_y")),
                                    width="stretch")

    # ---- 2. ハイライト ----
    with t2:
        if not art.cfg.morgan:
            st.info("この機能は **Morgan Fingerprint 有効時に利用可能** です（現在の特徴量設定: "
                    f"{', '.join(art.cfg.blocks)}）。ステップ2でMorganを含む設定にして再学習してください。")
        else:
            mode = st.radio("表示", ["一覧（グリッド）", "1分子（詳細）"], horizontal=True)
            if mode == "一覧（グリッド）":
                _grid(art, df, ctx)
            else:
                mol_id = _select_molecule(df)
                i = int(df.index[df.mol_id == mol_id][0])
                smi = df.loc[i, SMILES_COL]
                x_row = ctx["X_lib"].iloc[[i]]
                bits = [int(c.split("_")[1]) for c in x_row.columns if c.startswith("morgan_") and x_row.iloc[0][c] > 0]
                contrib = bit_contributions(art.pipeline, x_row, art.cfg, bits)
                svg, tbl = draw_highlight_svg(smi, art.cfg, contrib)
                l, r = st.columns([3, 2])
                l.image(svg)
                l.caption("赤: 予測値を上げる寄与 / 青: 下げる寄与（ビットを0にしたときの予測変化の原子・結合への配分）")
                r.metric("予測値 pred_y", f"{df.loc[i, 'pred_y']:.3f}")
                r.dataframe(tbl.round(4), hide_index=True, width="stretch")
            if art.cfg.mordred:
                st.caption("Mordred記述子の寄与はハイライトには反映されません（SHAPタブで確認）。")

    # ---- 3. SHAP ----
    with t3:
        scope = st.radio("対象", ["ライブラリ全体", "選択分子"], horizontal=True,
                         help=guide.GLOSSARY["SHAP"])
        if st.button("重要度を計算", type="primary"):
            with st.spinner("計算中…"):
                if scope == "選択分子":
                    mol_id = st.session_state.get("selected_mol_id") or df.mol_id.iloc[0]
                    rows = np.array([int(df.index[df.mol_id == mol_id][0])])
                    res = compute_importance(art, ctx["Z_lib"], rows)
                    res_scope = mol_id
                else:
                    res = compute_importance(art, ctx["Z_lib"])
                    res_scope = "全体"
            st.session_state["imp"] = (res, res_scope)
        got = st.session_state.get("imp")
        if got:
            res, res_scope = got
            st.caption(f"手法: `{res.method}` ／ 対象: {res_scope}")
            if res.note:
                st.info(res.note)
            top = res.global_importance.head(20).iloc[::-1]
            st.plotly_chart(px.bar(top, x="importance", y="feature", orientation="h", height=520), width="stretch")
            if res.values is not None and len(res.row_index) == 1:
                v = pd.DataFrame({"feature": art.feature_names, "shap": res.values[0]})
                v = v.reindex(v.shap.abs().sort_values(ascending=False).index).head(20).iloc[::-1]
                st.plotly_chart(px.bar(v, x="shap", y="feature", orientation="h", title="選択分子のSHAP値（上位20）", height=520),
                                width="stretch")
