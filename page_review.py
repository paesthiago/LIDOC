"""② Review: page image next to the extracted text, filters, corrections."""
from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Optional

import streamlit as st

import runs
import worker
from config import config
from i18n import t
from ui_helpers import load_run, render_page_jpeg, short_path, status_icon, zip_buttons

VIEW_HEIGHT = 720


# ── Which run is shown (shared with Search) ───────────────────────────────────

def known_run_paths() -> list[str]:
    roots = [config.data_dir, *config.recent_folders]
    found = [str(p) for p in runs.find_runs(roots)]
    for extra in (st.session_state.get("active_run"), worker.get_progress().get("output_dir")):
        if extra and Path(extra).exists() and extra not in found:
            found.insert(0, extra)
    return found


def run_label(path: str) -> str:
    run = load_run(path)
    s = run.summary()
    when = run.started.strftime("%d/%m/%Y %H:%M:%S") if run.started else run.name
    return f"{when} · {run.source_dir.name} · {s['pages']} " + t("p.col.pages").lower()


def select_run(key: str) -> Optional[runs.Run]:
    options = known_run_paths()
    if not options:
        return None
    active = st.session_state.get("active_run")
    if active not in options:
        active = options[0]
    idx = options.index(active)
    chosen = st.selectbox(t("r.run"), options, index=idx, key=f"{key}_{idx}_{len(options)}", format_func=run_label)
    if chosen != st.session_state.get("active_run"):
        st.session_state["active_run"] = chosen
        st.session_state["rv_file"] = None
    return load_run(chosen)


# ── Page ──────────────────────────────────────────────────────────────────────

def render() -> None:
    run = select_run("rv_run")
    if run is None:
        st.info(t("r.none"))
        return

    prog = worker.get_progress()
    live = worker.is_running() and prog.get("output_dir") == str(run.path)
    s = run.summary()
    c1, c2, c3 = st.columns([4, 1, 1])
    with c1:
        st.caption(t("r.metrics", pages=s["pages"], failed=s["failed"], partial=s["partial"],
                     corrected=s["corrected"]) + f" · `{short_path(run.path, keep=3)}`", help=str(run.path))
    with c2:
        if live and st.button("↻ " + t("r.refresh"), use_container_width=True):
            st.rerun()
    with c3:
        zip_buttons(run, "review")
    if live:
        st.info(t("r.running"))
    if not run.pages:
        return

    # Document + filter
    files = [f for f in run.files if run.doc_pages(f)]
    st.session_state.setdefault("rv_filter", "all")
    flt = st.session_state.get("rv_filter") or "all"
    matches = {f: _filtered(run.doc_pages(f), flt) for f in files}
    if st.session_state.get("rv_file") not in files:
        st.session_state["rv_file"] = files[0]
    # Filter finds nothing in this document but does in another → go there
    if not matches[st.session_state["rv_file"]]:
        other = next((f for f in files if matches[f]), None)
        if other:
            st.session_state.update(rv_file=other, rv_page=None)

    def doc_label(f: str) -> str:
        n_prob = sum(p.is_problem for p in run.doc_pages(f))
        return f"{f}  ·  {len(run.doc_pages(f))} " + t("p.col.pages").lower() + (f"  ·  ⚠ {n_prob}" if n_prob else "")

    f1, f2, f4, f3 = st.columns([3, 3, 1.6, 1.4])
    with f1:
        file = st.selectbox(t("r.doc"), files, index=files.index(st.session_state["rv_file"]),
                            key=f"rv_doc_{st.session_state['rv_file']}", format_func=doc_label)
        if file != st.session_state["rv_file"]:
            st.session_state.update(rv_file=file, rv_page=None)
            st.rerun()
    with f2:
        new_flt = st.segmented_control(t("r.filter"), ["all", "problems", "corrected"], key="rv_filter",
                                       format_func=lambda k: t(f"r.filter.{k}")) or "all"
        if new_flt != flt:
            st.rerun()
    with f4:
        st.markdown("<div class='btn-align'></div>", unsafe_allow_html=True)
        st.toggle(t("r.blind"), key="rv_blind", help=t("r.blind_help"))
    with f3:
        st.markdown("<div class='btn-align'></div>", unsafe_allow_html=True)
        name = Path(file).stem
        st.download_button("⬇ .md", runs.doc_markdown(run, file), file_name=f"{name}.md", mime="text/markdown",
                           use_container_width=True, help=t("r.download_md", name=name))

    pages = matches[file]
    if not pages:
        st.info(t("r.filter_empty"))
        return
    numbers = [p.page for p in pages]
    cur = st.session_state.get("rv_page")
    if cur not in numbers:
        cur = numbers[0]
        st.session_state["rv_page"] = cur
    i = numbers.index(cur)
    page = pages[i]

    _navigator(pages, i, file, flt)
    _page_view(run, page)


def _filtered(pages: list, flt: str) -> list:
    if flt == "problems":
        return [p for p in pages if p.is_problem]
    if flt == "corrected":
        return [p for p in pages if p.corrected is not None]
    return pages


def _navigator(pages: list, i: int, file: str, flt: str) -> None:
    numbers = [p.page for p in pages]
    cur = numbers[i]
    n1, n2, n3, n4 = st.columns([1.3, 5, 2, 1.3])
    with n1:
        if st.button("◀ " + t("r.prev"), disabled=i == 0, use_container_width=True, key="rv_prev"):
            st.session_state["rv_page"] = numbers[i - 1]
            st.rerun()
    with n2:
        lo = max(0, min(i - 4, len(numbers) - 9))
        window = pages[lo:lo + 9]
        picked = st.pills(t("r.page"), [p.page for p in window], default=cur, label_visibility="collapsed",
                          key=f"rv_strip_{file}_{flt}_{cur}",
                          format_func=lambda n: f"{status_icon(_rec(pages, n).status, _rec(pages, n).corrected is not None)} {n}")
        if picked and picked != cur:
            st.session_state["rv_page"] = picked
            st.rerun()
    with n3:
        jump = st.selectbox(t("r.page"), numbers, index=i, key=f"rv_jump_{file}_{flt}_{cur}",
                            label_visibility="collapsed",
                            format_func=lambda n: f"{t('r.page')} {n} / {numbers[-1]}")
        if jump != cur:
            st.session_state["rv_page"] = jump
            st.rerun()
    with n4:
        if st.button(t("r.next") + " ▶", disabled=i == len(numbers) - 1, use_container_width=True, key="rv_next"):
            st.session_state["rv_page"] = numbers[i + 1]
            st.rerun()


def _rec(pages: list, n: int):
    return next(p for p in pages if p.page == n)


def _badges(p: runs.PageRecord) -> str:
    s = p.stats
    out = [f"<span class='badge b-{p.status}'>{t('r.badge.' + p.status)}</span>"]
    if p.corrected is not None:
        out.append(f"<span class='badge b-corrected'>{t('r.badge.corrected')}</span>")
    if p.legibility:
        out.append(f"<span class='badge b-info'>{t('r.leg.' + p.legibility)}</span>")
    if s.get("rotation_applied"):
        out.append(f"<span class='badge b-info'>{t('r.badge.rotated', deg=s['rotation_applied'])}</span>")
    if s.get("blocks"):                                   # MinerU: layout blocks instead of retries
        out.append(f"<span class='badge b-info'>{t('r.badge.blocks', n=len(s['blocks']))}</span>")
    elif int(s.get("attempts") or 1) > 1:
        out.append(f"<span class='badge b-info'>{t('r.badge.attempts', n=s['attempts'])}</span>")
    lang = (s.get("front_matter") or {}).get("primary_language") or "—"
    stats = t("r.stats", sec=f"{float(s.get('processing_time_sec') or 0):.1f}",
              tokens=f"{int(s.get('total_tokens') or 0):,}".replace(",", "."), dpi=s.get("dpi", "?"), lang=lang)
    return " ".join(out) + f"<span class='page-stats'>{html.escape(stats)}</span>"


def _page_view(run: runs.Run, p: runs.PageRecord) -> None:
    st.markdown(f"<div class='page-head'><b>{html.escape(p.file)}</b> — {t('r.page')} {p.page} "
                f"&nbsp; {_badges(p)}</div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        zoom = st.segmented_control(t("r.zoom"), [100, 150, 200], default=100, key="rv_zoom",
                                    format_func=lambda z: f"{z}%", label_visibility="collapsed") or 100
        pdf = run.source_dir / p.file
        with st.container(height=VIEW_HEIGHT, border=True):
            if pdf.exists():
                jpg = render_page_jpeg(str(pdf), pdf.stat().st_mtime, p.page,
                                       int(p.stats.get("rotation_applied") or 0))
                if jpg:
                    b64 = base64.b64encode(jpg).decode()
                    st.markdown(f"<div class='zoom-box'><img src='data:image/jpeg;base64,{b64}' "
                                f"style='width:{zoom}%'></div>", unsafe_allow_html=True)
            else:
                st.warning(t("r.pdf_missing", path=short_path(pdf, keep=3)))
        leg = st.segmented_control(t("r.leg.label"), list(runs.LEGIBILITY), default=p.legibility,
                                   format_func=lambda v: t("r.leg." + v), key=f"leg_{p.file}_{p.page}",
                                   help=t("r.leg.help"))
        if leg != p.legibility:
            runs.save_legibility(run.path, p.file, p.page, leg)
            st.rerun()
    with right:
        if st.session_state.get("rv_blind") and not p.legibility:
            st.info(t("r.blind_wait"))
            return
        tab_text, tab_md, tab_fix = st.tabs([t("r.tab.text"), t("r.tab.markdown"), t("r.tab.correct")])
        text = p.final_text
        with tab_text:
            with st.container(height=VIEW_HEIGHT - 40, border=True):
                if p.status == "failed" and not text:
                    st.error(t("r.failed", error=p.stats.get("error") or ""))
                else:
                    if p.stats.get("warning"):
                        st.warning(p.stats["warning"])
                    st.markdown(runs.render_markdown_safe(text, run.path) if text.strip() else t("r.empty_page"),
                                unsafe_allow_html=True)
        with tab_md:
            with st.container(height=VIEW_HEIGHT - 40, border=True):
                st.code(text or "", language="markdown", wrap_lines=True)
        with tab_fix:
            key = f"fix_{p.file}_{p.page}"
            st.caption(t("r.correct_help"))
            edited = st.text_area(t("r.tab.correct"), value=text, height=VIEW_HEIGHT - 190, key=key,
                                  label_visibility="collapsed")
            b1, b2 = st.columns(2)
            with b1:
                if st.button(t("r.save"), type="primary", use_container_width=True, key=f"save_{key}",
                             disabled=edited == text):
                    runs.save_correction(run.path, p.file, p.page, edited)
                    st.toast(t("r.saved"))
                    st.rerun()
            with b2:
                if st.button(t("r.revert"), use_container_width=True, key=f"rev_{key}",
                             disabled=p.corrected is None):
                    runs.delete_correction(run.path, p.file, p.page)
                    st.session_state.pop(key, None)
                    st.toast(t("r.reverted"))
                    st.rerun()

    with st.expander(t("r.details")):
        if p.stats.get("blocks"):
            st.dataframe(p.stats["blocks"], hide_index=True, use_container_width=True)
        log = p.stats.get("attempt_log")
        if log:
            st.dataframe(log, hide_index=True, use_container_width=True)
        fm = p.stats.get("front_matter")
        if fm:
            st.json(fm, expanded=False)
        if p.stats.get("error"):
            st.code(str(p.stats["error"]))
