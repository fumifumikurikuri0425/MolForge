"""ステップ1: 化合物ライブラリ構築"""
from __future__ import annotations

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw
from streamlit_ketcher import st_ketcher

from molforge import state
from molforge.library import builder
from molforge.library.draw import substituent_svg
from molforge.library.presets import CATEGORIES, collect, merge_into
from molforge.library.sa import sa_scores
from molforge.schema import SMILES_COL, flag_known
from ui.common import read_csv_upload, structure_grid


def _known_set() -> set[str]:
    tr = st.session_state.get("train_df")
    return set(tr[SMILES_COL]) if tr is not None else set()


def _draw(smiles: str, size=(220, 160)):
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return Draw.MolToImage(m, size=size) if m is not None else None


DEFAULT_LIGANDS = "*C\n*CC\n*O\n*F\n*Cl"


def _ligand_input(site_name: str) -> list[str]:
    """置換位置ごとの配位子入力。プリセットから一括追加もできる。"""
    key = f"lig_{site_name}"
    sel_key = f"preset_{site_name}"
    st.session_state.setdefault(key, DEFAULT_LIGANDS)

    def _add() -> None:
        chosen = st.session_state.get(sel_key, [])
        if chosen:
            st.session_state[key] = merge_into(st.session_state.get(key, ""), collect(chosen))
            st.session_state[sel_key] = []

    cats = st.multiselect(f"{site_name} プリセット", CATEGORIES, key=sel_key, placeholder="カテゴリを選ぶ")
    st.button(
        f"{len(collect(cats))} 個を追加" if cats else "プリセットを追加",
        key=f"add_{site_name}", on_click=_add, disabled=not cats, width="stretch",
    )
    txt = st.text_area(site_name, height=160, key=key)
    return [x.strip() for x in txt.splitlines() if x.strip()]


@st.cache_data(show_spinner=False, max_entries=512)
def _sub_svg(smiles: str, label: str) -> str | None:
    return substituent_svg(smiles, label)


def _ligand_gallery(site: str, smiles_list: list[str], ncols: int = 6) -> None:
    """配位子をカードで一覧。無効なものは理由つきの赤字カード、重複は件数を知らせる。"""
    if not smiles_list:
        st.caption("配位子が入力されていません。")
        return
    uniq = list(dict.fromkeys(smiles_list))
    if len(uniq) < len(smiles_list):
        st.caption(f"重複 {len(smiles_list) - len(uniq)} 行は1つにまとめて表示しています。")
    for start in range(0, len(uniq), ncols):
        cols = st.columns(ncols)
        for col, smi in zip(cols, uniq[start:start + ncols]):
            with col:
                mol, why = builder.validate_ligand(smi)
                svg = _sub_svg(smi, site) if mol is not None else None
                if svg:
                    st.image(svg, width="stretch")
                    st.caption(f"`{smi}`")
                else:
                    st.error(f"`{smi}`\n\n{why or '描画できません'}")


def render() -> None:
    st.header("ステップ1：化合物ライブラリ構築")
    tab_gen, tab_csv = st.tabs(["骨格 × 配位子から生成", "既存SMILESのCSVを投入"])

    with tab_gen:
        st.markdown(
            "**1. 母骨格を描画**し、置換位置に **R基（R1, R2…）またはダミー原子 `*`** を置きます。"
            "描画後は下のSMILES欄で確認・修正できます（`[*:1]` / `[1*]` / `*` のいずれも可。単結合のみ）。"
        )
        drawn = st_ketcher("c1([*:1])ccc([*:2])cc1", height=450, key="ketcher_scaffold")
        scaffold = st.text_input("母骨格SMILES", value=drawn or "", key="scaffold_smiles")

        mol, sites, errs = builder.parse_scaffold(scaffold) if scaffold else (None, [], [])
        for e in errs:
            st.error(e)
        if not sites:
            return

        st.markdown("**2. 各置換位置の配位子リスト**（1行1フラグメント。結合位置は `*` を1つ。例: `*C`, `*c1ccccc1`, `*C(F)(F)F`）")
        ligs: dict[str, list[str]] = {}
        cols = st.columns(len(sites))
        for col, s in zip(cols, sites):
            with col:
                ligs[s.name] = _ligand_input(s.name)

        st.markdown("**3. 配位子の構造を確認**（結合点が各置換位置のラベルです）")
        tabs = st.tabs([s.name for s in sites])
        for tab, s in zip(tabs, sites):
            with tab:
                _ligand_gallery(s.name, ligs[s.name])

        rep = builder.validate(scaffold, ligs)
        st.markdown("**4. 生成前プレビュー**")
        m1, m2 = st.columns([1, 3])
        m1.metric("組み合わせ総数", f"{rep.total_combinations:,}")
        with m2:
            for name, bad in rep.invalid_ligands.items():
                for smi, why in bad:
                    st.warning(f"{name}: `{smi}` を除外 — {why}")
            for e in rep.errors:
                st.error(e)

        max_c = st.number_input("組み合わせ上限", 100, 1_000_000, 50_000, step=1000)
        if st.button("ライブラリを生成", type="primary", disabled=bool(rep.errors)):
            with st.spinner("生成中…"):
                df, rep2, failed = builder.build_library(scaffold, ligs, _known_set(), int(max_c))
                if rep2.errors:
                    for e in rep2.errors:
                        st.error(e)
                else:
                    df["SAscore"] = sa_scores(df[SMILES_COL])
                    state.set_library(df, meta={"scaffold": scaffold, "ligands": ligs})
                    st.session_state["lib_failed"] = len(failed)
                    st.success(
                        f"{len(df):,} 分子を生成（重複集約前 {rep.total_combinations:,}）"
                        + (f"。構築失敗 {len(failed)} 件" if failed else "")
                    )

    with tab_csv:
        f = st.file_uploader("SMILESを含むCSV（予測対象ライブラリとして使用）", type="csv", key="lib_csv")
        if f is not None:
            df = read_csv_upload(f, "libcsv", "L")
            if df is not None and st.button("このCSVをライブラリとして採用", type="primary"):
                df["SAscore"] = sa_scores(df[SMILES_COL])
                df = flag_known(df, _known_set())
                state.set_library(df)
                st.success(f"{len(df):,} 分子をライブラリに設定しました（R基情報なし）")

    lib = st.session_state.get("lib_df")
    if lib is not None:
        st.divider()
        st.subheader(f"現在のライブラリ: {len(lib):,} 分子")
        c = st.columns(3)
        c[0].metric("既知(is_known)", int(lib["is_known"].sum()) if "is_known" in lib else "—")
        c[1].metric("SAscore計算失敗(NaN)", int(lib["SAscore"].isna().sum()))
        c[2].metric("重複集約された分子", int((lib.get("n_duplicates", pd.Series(dtype=int)) > 1).sum()))
        t_tab, t_grid = st.tabs(["表", "構造一覧"])
        with t_tab:
            st.dataframe(lib.drop(columns=["r_history"], errors="ignore"), width="stretch", height=300)
        with t_grid:
            from molforge.analysis.rgroup import r_columns

            c = st.columns([2, 2, 2])
            order = c[0].selectbox("並び順", ["生成順", "SAscore 昇順（合成しやすい順）", "SAscore 降順"], key="lib_order")
            known = c[1].radio("既知フラグ", ["すべて", "新規のみ", "既知のみ"], horizontal=True, key="lib_known") if "is_known" in lib else "すべて"
            view = lib
            if known != "すべて":
                view = view[view["is_known"] == (known == "既知のみ")]
            if order != "生成順":
                view = view.sort_values("SAscore", ascending=order.startswith("SAscore 昇順"), na_position="last")
            rc = r_columns(lib)

            def cap(row):
                parts = [f"**{row['mol_id']}**"]
                if not pd.isna(row.get("SAscore", float("nan"))):
                    parts.append(f"SA={row['SAscore']:.2f}")
                parts += [f"{r}={row[r]}" for r in rc]
                if row.get("is_known"):
                    parts.append("既知")
                if row.get("n_duplicates", 1) > 1:
                    parts.append(f"重複×{int(row['n_duplicates'])}")
                return "  ".join(parts)

            structure_grid(view, "lib", cap)
        st.download_button("ライブラリCSV", lib.to_csv(index=False).encode("utf-8-sig"), "library.csv", "text/csv")
