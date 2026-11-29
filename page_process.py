"""① Process: choose documents, start the batch, follow progress."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import streamlit as st

import paths
import runs
import worker
from config import config
from i18n import fmt_duration, t
from llama_service import llama_service
from ui_helpers import (can_open_folders, load_run, nav_to, open_folder, pdf_info, short_path, zip_buttons)


def render() -> None:
    worker.drain_results()  # results are read from disk; drop in-memory images
    st.session_state.setdefault("ocr_use_anchoring", config.use_anchoring)
    st.session_state.setdefault(_prompt_key(), config.ocr_prompt)     # one prompt per OCR model
    st.session_state.setdefault("ocr_dpi", config.default_dpi)
    running = worker.is_running()

    with st.container(border=True):
        st.subheader("1 · " + t("p.step1"))
        selected = _choose_documents(running)

    with st.container(border=True):
        st.subheader("2 · " + t("p.step2"))
        _options(running, selected)
        _start_stop(running, selected)
        _progress(running)


# ── Step 1 ─────────────────────────────────────────────────────────────────────

_SKIP_SUBDIRS = ("Markdown_Outputs", ".", "images", "corrections", "__")


def _folder_options() -> list[str]:
    """Data folder, its subfolders, then folders used recently on this computer."""
    base = Path(config.data_dir)
    opts = [str(base)]
    if base.is_dir():
        opts += sorted(str(p) for p in base.iterdir() if p.is_dir() and not p.name.startswith(_SKIP_SUBDIRS))
    for f in config.recent_folders:
        if Path(f).is_dir() and f not in opts:
            opts.append(f)
    return opts


def _pdfs_below(folder: Path, max_depth: int = 3, cap: int = 2000) -> dict[Path, int]:
    """PDF count per subfolder (not the folder itself), to help when the folder looks empty."""
    found: dict[Path, int] = {}
    stack, seen = [(folder, 0)], 0
    while stack and seen < cap:
        d, depth = stack.pop()
        try:
            entries = list(d.iterdir())
        except OSError:
            continue
        for e in entries:
            seen += 1
            if e.is_dir() and depth < max_depth and not e.name.startswith(_SKIP_SUBDIRS):
                stack.append((e, depth + 1))
            elif depth > 0 and e.is_file() and e.suffix.lower() == ".pdf":
                found[d] = found.get(d, 0) + 1
    return dict(sorted(found.items(), key=lambda kv: -kv[1]))


def _go_to(folder: Path) -> None:
    st.session_state["_ocr_folder_pending"] = str(folder)
    st.rerun()


def _uploader(folder: Path, expanded: bool, running: bool) -> None:
    """Drag-and-drop PDFs into the chosen folder (browser → this computer's app; no internet)."""
    with st.expander(t("p.upload"), expanded=expanded):
        st.caption(t("p.upload_help", folder=short_path(folder, keep=3)))
        n = st.session_state.get("_upl_n", 0)
        files = st.file_uploader(t("p.upload"), type=["pdf"], accept_multiple_files=True, key=f"upl_{n}",
                                 disabled=running, label_visibility="collapsed")
        if files:
            folder.mkdir(parents=True, exist_ok=True)
            saved, skipped = 0, []
            for f in files:
                data = f.getvalue()
                if not data.startswith(b"%PDF"):
                    skipped.append(f.name)
                    continue
                target = folder / Path(f.name).name
                k = 2
                while target.exists():
                    target = folder / f"{Path(f.name).stem} ({k}).pdf"
                    k += 1
                target.write_bytes(data)
                saved += 1
            st.session_state["_upl_n"] = n + 1          # new widget → clears the selection
            st.session_state["_upl_msg"] = (saved, skipped)
            st.rerun()
        msg = st.session_state.pop("_upl_msg", None)
        if msg:
            st.success(t("p.uploaded", n=msg[0]))
            if msg[1]:
                st.warning(t("p.upload_not_pdf", names=", ".join(msg[1])))


def _choose_documents(running: bool) -> list[Path]:
    opts = _folder_options()
    root = opts[0]
    if "_ocr_folder_pending" in st.session_state:
        st.session_state["ocr_folder_typed"] = st.session_state.pop("_ocr_folder_pending")
    can_browse = paths.dialogs_available()

    c1, c2, c3 = st.columns([3, 3, 1]) if can_browse else (*st.columns([3, 3]), None)
    recent = set(config.recent_folders)

    def folder_label(p: str) -> str:
        if p == root:
            return "📁 " + t("p.folder_root", name=Path(p).name)
        if p in recent and Path(p).parent != Path(root):
            return "🕘 " + Path(p).name + f"  ({short_path(Path(p).parent, keep=2, max_len=30)})"
        return "📁 " + Path(p).name

    with c1:
        chosen = st.selectbox(t("p.folder"), opts, disabled=running, key="ocr_folder_choice",
                              format_func=folder_label, help=config.data_dir)
    with c2:
        typed = st.text_input(t("p.other_folder"), key="ocr_folder_typed", disabled=running,
                              placeholder=t("p.other_folder_ph"), help=t("p.other_folder_help"))
    if c3 is not None:
        with c3:
            st.markdown("<div class='btn-align'></div>", unsafe_allow_html=True)
            if st.button(t("browse"), key="ocr_browse", disabled=running, use_container_width=True):
                picked = paths.browse("dir", typed or chosen, title=t("p.folder"))
                if picked:
                    st.session_state["_ocr_folder_pending"] = picked
                    st.rerun()
    folder = Path(paths.resolve(typed) if typed.strip() else chosen)
    st.session_state["ocr_folder"] = str(folder)

    # Always show WHERE the program is looking (the exe's data folder sits next to LIDOC.exe)
    p1, p2 = st.columns([6, 1])
    with p1:
        st.markdown(f"<div class='looking-in'>{t('p.looking_in')} <code>{folder}</code></div>",
                    unsafe_allow_html=True)
    with p2:
        if folder.is_dir() and can_open_folders() and st.button(t("open_folder"), key="ocr_open_folder",
                                                                 use_container_width=True):
            open_folder(folder)

    if not folder.is_dir():
        st.warning(t("p.folder_missing", path=folder))
        return []
    pdfs = worker.list_pdf_files(folder)
    if not pdfs:
        below = _pdfs_below(folder)
        if below:
            st.info(t("p.pdfs_in_sub", n=sum(below.values())))
            for sub, n in list(below.items())[:6]:
                if st.button(t("p.use_sub", name=str(sub.relative_to(folder)), n=n), key=f"sub_{sub}",
                             disabled=running):
                    _go_to(sub)
        else:
            others = [Path(f) for f in config.recent_folders if Path(f) != folder and worker.list_pdf_files(f)]
            st.info(t("p.no_pdfs_help", path=folder))
            for f in others[:3]:
                if st.button(t("p.use_recent", name=f.name, n=len(worker.list_pdf_files(f))), key=f"rec_{f}",
                             disabled=running):
                    _go_to(f)
        _uploader(folder, expanded=True, running=running)
        return []

    infos = [pdf_info(p) for p in pdfs]
    rows = [{"use": True, "file": p.name, "pages": i["pages"], "size": i["size_mb"],
             "kind": t(f"kind.{i['kind']}")} for p, i in zip(pdfs, infos)]
    edited = st.data_editor(
        rows, key=f"files_{abs(hash(str(folder)))}", hide_index=True, use_container_width=True,
        disabled=running,
        column_config={
            "use": st.column_config.CheckboxColumn(t("p.col.use"), width="small"),
            "file": st.column_config.TextColumn(t("p.col.file"), disabled=True),
            "pages": st.column_config.NumberColumn(t("p.col.pages"), disabled=True, width="small"),
            "size": st.column_config.NumberColumn(t("p.col.size"), disabled=True, width="small", format="%.2f"),
            "kind": st.column_config.TextColumn(t("p.col.kind"), disabled=True),
        },
        height=min(38 + 35 * len(rows), 360),
    )
    selected = [p for p, r in zip(pdfs, edited) if r.get("use")]
    sel_infos = [i for p, i, r in zip(pdfs, infos, edited) if r.get("use")]
    n_pages = sum(i["pages"] for i in sel_infos)
    st.session_state["ocr_selected_kinds"] = [i["kind"] for i in sel_infos]

    line = t("p.selection", n=len(selected), total=len(pdfs), pages=n_pages)
    est = runs.estimate_seconds(n_pages, _latest_run(), config.parallel_slots)
    if est:
        line += t("p.estimate", time=fmt_duration(est))
    st.caption(line, help=str(folder))
    _uploader(folder, expanded=False, running=running)
    return selected


@st.cache_data(ttl=60, show_spinner=False)
def _latest_run_path(data_dir: str, folders: tuple) -> str:
    found = runs.find_runs([data_dir, *folders])
    return str(found[0]) if found else ""


def _latest_run():
    p = _latest_run_path(config.data_dir, tuple(config.recent_folders))
    return load_run(p) if p else None


# ── Step 2 ─────────────────────────────────────────────────────────────────────

def _prompt_key() -> str:
    return f"ocr_prompt_{config.active_engine.id}"


def _options(running: bool, selected: list[Path]) -> None:
    engine = config.active_engine
    pkey, ekey = _prompt_key(), f"ocr_prompt_editor_{engine.id}"
    st.caption(t("p.engine", name=engine.label) + " · " + t("p.profile", name=t(f"preset.{config.current_preset()}")))
    with st.expander(t("p.options")):
        if engine.id == "olmocr":
            st.session_state["ocr_use_anchoring"] = st.toggle(
                t("p.anchoring"), value=st.session_state["ocr_use_anchoring"], disabled=running,
                help=t("p.anchoring_help"))
            kinds = st.session_state.get("ocr_selected_kinds") or []
            if st.session_state["ocr_use_anchoring"] and kinds and all(k == "scanned" for k in kinds):
                st.info(t("p.anchoring_scanned"))
        if engine.prompt_editable:
            if st.session_state.pop("_ocr_reset_prompt", False):
                st.session_state.pop(ekey, None)
            st.session_state[pkey] = st.text_area(
                t("p.prompt").replace("olmOCR 2", engine.label), value=st.session_state[pkey], height=130,
                key=ekey, disabled=running)
            if st.button(t("p.reset_prompt"), disabled=running):
                st.session_state[pkey] = engine.default_prompt
                st.session_state["_ocr_reset_prompt"] = True
                st.rerun()
        else:
            st.caption(t("p.prompt_fixed"))
        st.session_state["ocr_dpi"] = st.slider(
            t("p.dpi"), config.min_dpi, config.max_dpi, st.session_state["ocr_dpi"],
            disabled=running, help=t("p.dpi_help"))
    warn = config.context_warning()
    if warn:
        st.warning(warn)


def _start_stop(running: bool, selected: list[Path]) -> None:
    status = llama_service.status()
    c1, c2 = st.columns([1, 4])
    with c1:
        if running:
            if st.button("■ " + t("p.stop"), key="ocr_stop", use_container_width=True):
                worker.stop()
                st.rerun()
        else:
            ready = status == "online" and bool(selected)
            if st.button("▶ " + t("p.start"), key="ocr_start", type="primary", use_container_width=True,
                         disabled=not ready):
                _start(selected)
                st.rerun()
    with c2:
        if not running:
            why = ("p.why.server" if status == "offline" else "p.why.loading" if status == "loading"
                   else "p.why.conflict" if status == "conflict"
                   else "p.why.nofiles" if not selected else "")
            if why:
                st.caption(t(why))


def _start(selected: list[Path]) -> None:
    name = f"{config.output_folder_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    folder = str(selected[0].parent)
    if folder not in config.recent_folders:
        config.recent_folders = ([folder] + config.recent_folders)[:10]
        try:
            config.save_settings()
        except OSError:
            pass
    worker.start(
        pdf_files=selected, output_folder_name=name,
        dpi=int(st.session_state["ocr_dpi"]), poppler_path=config.poppler_default_path,
        prompt=(st.session_state.get(_prompt_key()) or config.ocr_prompt) if config.active_engine.prompt_editable
        else config.ocr_prompt,
        use_anchoring=bool(st.session_state["ocr_use_anchoring"]) and config.active_engine.id == "olmocr",
    )
    st.session_state["active_run"] = str(Path(folder) / name)
    _latest_run_path.clear()


# ── Progress (auto-refresh while running) ─────────────────────────────────────

def _progress(running: bool) -> None:
    prog = worker.get_progress()
    if not prog.get("output_dir"):
        return

    @st.fragment(run_every=2 if running else None)
    def _live():
        worker.drain_results()
        prog = worker.get_progress()
        still = worker.is_running()
        out = Path(prog["output_dir"])
        run = load_run(out) if out.exists() else None
        done, total = prog.get("pages_done", 0), prog.get("total_pages_all", 0)

        if still:
            elapsed = time.time() - float(prog.get("started_at") or time.time())
            text = t("p.progress", done=done, total=total) if total else t("p.preparing")
            if done and total and done < total:
                text += t("p.remaining", time=fmt_duration(elapsed / done * (total - done)))
            st.progress(done / total if total else 0.0, text=text)
        else:
            dur = float(prog.get("ended_at") or time.time()) - float(prog.get("started_at") or time.time())
            failed, partial = prog.get("pages_failed", 0), prog.get("pages_partial", 0)
            if prog.get("stopped"):
                st.warning(t("p.stopped", pages=done))
            else:
                msg = t("p.finished", pages=done, files=prog.get("files_done", 0), time=fmt_duration(dur))
                (st.warning if failed else st.success)(msg + (t("p.finished_issues", failed=failed, partial=partial)
                                                              if failed or partial else ""))
        if prog.get("error"):
            st.error(t("p.worker_error", error=prog["error"]))

        if run is not None:
            _doc_table(run, prog, still)
            st.caption(f"{t('p.output')}: `{short_path(out, keep=3)}`", help=str(out))
            if not still:
                b1, b2, b3, _ = st.columns([1.3, 1, 1, 2])
                with b1:
                    if st.button(t("p.go_review") + " →", type="primary", use_container_width=True, key="go_rev"):
                        nav_to("review", active_run=str(out), rv_file=None, rv_page=None)
                with b2:
                    if can_open_folders() and st.button(t("open_folder"), use_container_width=True, key="open_out"):
                        open_folder(out)
                with b3:
                    zip_buttons(run, "process")
        if running and not still:
            st.rerun()

    _live()


def _doc_table(run: "runs.Run", prog: dict, running: bool) -> None:
    rows = []
    for f in prog.get("files") or run.files:
        pages = run.doc_pages(f)
        total = pdf_info(run.source_dir / f)["pages"] or len(pages)
        secs = [float(p.stats.get("processing_time_sec") or 0) for p in pages]
        state = ("state.done" if len(pages) >= total and total else
                 "state.running" if pages and running else
                 "state.stopped" if not running and prog.get("stopped") else
                 "state.waiting" if running else "state.done")
        rows.append({
            t("p.col.doc"): f,
            t("p.col.done"): f"{len(pages)}/{total}",
            t("p.col.ok"): sum(p.status == "ok" for p in pages),
            t("p.col.partial"): sum(p.status == "partial" for p in pages),
            t("p.col.failed"): sum(p.status == "failed" for p in pages),
            t("p.col.spp"): round(sum(secs) / len(secs), 1) if secs else None,
            t("p.col.state"): t(state),
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)
