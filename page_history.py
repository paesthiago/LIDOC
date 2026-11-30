"""History: previous runs (open, download, compare two runs)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

import runs
from config import config
from i18n import t
from page_review import known_run_paths, run_label
from ui_helpers import _run_signature, can_open_folders, load_run, nav_to, open_folder, short_path, zip_buttons


def render() -> None:
    st.subheader(t("h.title"))
    paths_ = known_run_paths()
    if not paths_:
        st.info(t("h.none", path=short_path(config.data_dir)))
        return
    loaded = [load_run(p) for p in paths_]

    rows = []
    for r in loaded:
        s = r.summary()
        rows.append({
            t("h.col.date"): r.started.strftime("%d/%m/%Y %H:%M:%S") if r.started else r.name,
            t("h.col.folder"): r.source_dir.name,
            t("h.col.files"): s["files"],
            t("h.col.pages"): s["pages"],
            t("h.col.failed"): s["failed"],
            t("h.col.partial"): s["partial"],
            t("h.col.corrected"): s["corrected"],
            t("h.col.spp"): round(s["sec_per_page"], 1),
            t("h.col.engine"): s["engine"],
            t("h.col.model"): str(s["model"]).replace(".gguf", ""),
            t("h.col.anchor"): t("yes") if s["anchoring"] else t("no"),
            t("h.col.format"): (s["image_format"] or "").upper(),
        })
    event = st.dataframe(rows, hide_index=True, use_container_width=True, on_select="rerun",
                         selection_mode="single-row", key="h_table")
    sel = (event.selection.rows if event and event.selection else []) or []
    if sel:
        run = loaded[sel[0]]
        c1, c2, c3, _ = st.columns([1.3, 1, 1, 2])
        with c1:
            if st.button(t("h.open") + " →", type="primary", use_container_width=True):
                nav_to("review", active_run=str(run.path), rv_file=None, rv_page=None)
        with c2:
            if can_open_folders() and st.button(t("open_folder"), use_container_width=True):
                open_folder(run.path)
        with c3:
            zip_buttons(run, "history")
    else:
        st.caption(t("h.select_hint"))

    st.divider()
    _accuracy(paths_)
    st.divider()
    _compare(paths_)


def _accuracy(paths_: list[str]) -> None:
    """CER/WER of a run against the pages corrected by hand in Review."""
    st.subheader(t("h.acc.title"))
    st.caption(t("h.acc.help"))
    path = st.selectbox(t("h.acc.run"), paths_, key="acc_run", format_func=run_label)
    res = _evaluate_cached(path, _run_signature(path), load_run(path))
    sm = res["summary"]
    if not sm["pages"]:
        st.info(t("h.acc.none"))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("h.acc.pages"), sm["pages"])
    m2.metric("CER", f"{sm['cer'] * 100:.2f} %")
    m3.metric("WER", f"{sm['wer'] * 100:.2f} %")
    m4.metric(t("h.acc.chars"), f"{sm['ref_chars']:,}")
    st.caption(t("h.acc.detail", cm=f"{sm['cer_mean'] * 100:.2f}", cmed=f"{sm['cer_median'] * 100:.2f}",
                 wm=f"{sm['wer_mean'] * 100:.2f}", wmed=f"{sm['wer_median'] * 100:.2f}"))
    by_leg = sm.get("by_legibility") or {}
    if set(by_leg) - {"unclassified"} or sm.get("classified_total"):
        st.markdown("**" + t("h.acc.by_leg") + "**")
        st.dataframe([{t("h.acc.leg"): t("r.leg." + k) if k != "unclassified" else t("h.acc.unclassified"),
                       t("h.acc.pages"): v["pages"], "CER (%)": round(v["cer"] * 100, 2),
                       "WER (%)": round(v["wer"] * 100, 2)} for k, v in by_leg.items()],
                     hide_index=True, use_container_width=True)
        n = sm["classified_total"]
        shares = []
        for c in runs.LEGIBILITY:
            k = sm["classified"][c]
            lo, hi = runs.wilson_interval(k, n)
            shares.append(f"{t('r.leg.' + c)}: {k}/{n} ({k / n * 100:.1f} %; IC95% {lo * 100:.1f}–{hi * 100:.1f} %)")
        st.caption(t("h.acc.shares") + " " + " · ".join(shares))
        if sm["classified"]["illegible"]:
            st.caption(t("h.acc.illegible", n=sm["classified"]["illegible"],
                         chars=f"{sm['illegible_output_chars_mean']:.0f}"))
    st.dataframe([{t("r.doc"): r["file"], t("h.col.page"): r["page"], "CER (%)": round(r["cer"] * 100, 2),
                   "WER (%)": round(r["wer"] * 100, 2), t("h.acc.chars"): r["ref_chars"]} for r in res["rows"]],
                 hide_index=True, use_container_width=True)
    st.download_button(t("h.acc.csv"), runs.evaluation_csv(res).encode("utf-8-sig"),
                       file_name=f"{Path(path).name}_cer_wer.csv", mime="text/csv", key="acc_csv")


@st.cache_data(show_spinner=False, max_entries=8)
def _evaluate_cached(path: str, sig: tuple, _run: "runs.Run") -> dict:
    return runs.evaluate_run(_run)


def _compare(paths_: list[str]) -> None:
    st.subheader(t("h.compare"))
    st.caption(t("h.compare_help"))
    if len(paths_) < 2:
        st.info(t("h.need_two"))
        return
    c1, c2 = st.columns(2)
    with c1:
        pa = st.selectbox(t("h.run_a"), paths_, index=1, key="cmp_a", format_func=run_label)
    with c2:
        pb = st.selectbox(t("h.run_b"), paths_, index=0, key="cmp_b", format_func=run_label)
    if pa == pb:
        st.warning(t("h.same"))
        return
    a, b = load_run(pa), load_run(pb)
    rows = _compare_cached(pa, pb, _run_signature(pa), _run_signature(pb), a, b)
    if not rows:
        st.info(t("h.no_common"))
        return
    sa, sb = a.summary(), b.summary()
    mean_sim = sum(r["similarity"] for r in rows) / len(rows)
    # All values as text: a column mixing numbers and "95.1 %" can't be serialized to Arrow
    st.dataframe([
        {t("h.metric"): t("h.m.pages"), "A": str(sa["pages"]), "B": str(sb["pages"])},
        {t("h.metric"): t("h.m.failed"), "A": str(sa["failed"]), "B": str(sb["failed"])},
        {t("h.metric"): t("h.m.partial"), "A": str(sa["partial"]), "B": str(sb["partial"])},
        {t("h.metric"): t("h.m.spp"), "A": f"{sa['sec_per_page']:.2f}", "B": f"{sb['sec_per_page']:.2f}"},
        {t("h.metric"): t("h.m.tokens"), "A": f"{sa['tokens']:,}", "B": f"{sb['tokens']:,}"},
        {t("h.metric"): t("h.m.sim"), "A": f"{mean_sim:.1f} %", "B": f"{mean_sim:.1f} %"},
    ], hide_index=True, use_container_width=True)

    table = [{t("r.doc"): r["file"], t("h.col.page"): r["page"], t("h.col.sim"): r["similarity"],
              "A": t(f"r.badge.{r['status_a']}"), "B": t(f"r.badge.{r['status_b']}"),
              "s A": round(r["sec_a"], 1), "s B": round(r["sec_b"], 1)} for r in rows]
    ev = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                      selection_mode="single-row", key=f"cmp_table_{pa}_{pb}",
                      column_config={t("h.col.sim"): st.column_config.ProgressColumn(
                          t("h.col.sim"), min_value=0, max_value=100, format="%.1f")})
    sel = (ev.selection.rows if ev and ev.selection else []) or []
    if not sel:
        st.caption(t("h.diff_hint"))
        return
    r = rows[sel[0]]
    da, db = runs.diff_html(a.get(r["file"], r["page"]).final_text, b.get(r["file"], r["page"]).final_text)
    d1, d2 = st.columns(2)
    for col, label, body in ((d1, "A", da), (d2, "B", db)):
        with col:
            st.markdown(f"**{label}** — {r['file']} · {t('r.page')} {r['page']}")
            with st.container(height=520, border=True):
                st.markdown(f"<div class='diff'>{body}</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=8)
def _compare_cached(pa: str, pb: str, sig_a: tuple, sig_b: tuple, _a: "runs.Run", _b: "runs.Run") -> list[dict]:
    return runs.compare_runs(_a, _b)
