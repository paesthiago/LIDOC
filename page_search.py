"""Search: accent/case-insensitive full-text search over extracted pages."""
from __future__ import annotations

import html

import streamlit as st

import runs
from i18n import t
from page_review import known_run_paths, select_run
from ui_helpers import load_run, nav_to

SHOW = 50


def render() -> None:
    st.subheader(t("s.title"))
    c1, c2 = st.columns([3, 2])
    with c1:
        query = st.text_input(t("s.query"), key="s_query", help=t("s.help"))
    with c2:
        scope = st.segmented_control(t("s.scope"), ["current", "all"], default="current", key="s_scope",
                                     format_func=lambda k: t(f"s.scope.{k}")) or "current"
    if scope == "current":
        run = select_run("s_run")
        targets = [run] if run else []
    else:
        targets = [load_run(p) for p in known_run_paths()]
    if not query.strip():
        return

    hits = runs.search(targets, query, max_hits=500)
    if not hits:
        st.info(t("s.none"))
        return
    st.caption(t("s.count", n=len(hits)) + (" · " + t("s.more", shown=SHOW, n=len(hits)) if len(hits) > SHOW else ""))
    labels = {}
    for h in hits[:SHOW]:
        with st.container(border=True):
            c1, c2 = st.columns([6, 1])
            with c1:
                where = f"<b>{html.escape(h.file)}</b> — {t('r.page')} {h.page}"
                if scope == "all":
                    if h.run not in labels:
                        labels[h.run] = load_run(h.run).started
                    when = labels[h.run]
                    where += f" <span class='muted'>· {when.strftime('%d/%m/%Y %H:%M:%S') if when else h.run.name}</span>"
                st.markdown(f"{where}<div class='snippet'>{h.snippet_html}</div>", unsafe_allow_html=True)
            with c2:
                if st.button(t("s.open"), key=f"open_{h.run}_{h.file}_{h.page}", use_container_width=True):
                    nav_to("review", active_run=str(h.run), rv_file=h.file, rv_page=h.page, rv_filter="all")
