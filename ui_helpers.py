"""Small UI helpers shared by the pages."""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

import streamlit as st

import runs
from config import config


def short_path(p: str | Path, keep: int = 2, max_len: int = 48) -> str:
    """'C:\\Users\\x\\…\\ui\\data' style shortening for display (full path in tooltips)."""
    s = str(p)
    if len(s) <= max_len:
        return s
    parts = Path(s).parts
    if len(parts) <= keep + 1:
        return s
    return str(Path(parts[0], "…", *parts[-keep:]))


def nav_to(page: str, **state) -> None:
    """Switches page on the next rerun (and sets any extra session values)."""
    st.session_state["_nav_to"] = page
    for k, v in state.items():
        st.session_state[k] = v
    st.rerun()


def open_folder(path: str | Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            import subprocess
            import sys
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    except Exception as e:
        st.error(str(e))


def can_open_folders() -> bool:
    return config.manage_server  # not in Docker


def _run_signature(path: str) -> tuple:
    """Changes whenever the run log grows or a correction is saved/removed."""
    p = Path(path)
    sig = []
    for f in (p / "run_log.jsonl", p / "run_config.json", p / runs.LEGIBILITY_FILE):
        try:
            sig.append(f.stat().st_mtime_ns)
        except OSError:
            sig.append(0)
    corr = p / runs.CORRECTIONS_DIR
    if corr.is_dir():
        sig.append(tuple(sorted((str(f), f.stat().st_mtime_ns) for f in corr.rglob("*.md"))))
    return tuple(sig)


@st.cache_data(show_spinner=False, max_entries=64)
def _load_run_cached(path: str, signature: tuple) -> "runs.Run":
    return runs.load_run(path)


def load_run(path: str | Path) -> "runs.Run":
    return _load_run_cached(str(path), _run_signature(str(path)))


@st.cache_data(show_spinner=False, max_entries=512)
def pdf_info_cached(path: str, mtime: float, size: int) -> dict:
    return runs.pdf_info(path)


def pdf_info(path: Path) -> dict:
    try:
        stt = path.stat()
        return pdf_info_cached(str(path), stt.st_mtime, stt.st_size)
    except OSError:
        return {"pages": 0, "size_mb": 0, "kind": "?", "error": "missing"}


@st.cache_data(show_spinner=False, max_entries=48)
def render_page_jpeg(pdf: str, mtime: float, page: int, rotation: int, longest: int = 1400) -> Optional[bytes]:
    """Renders one PDF page for the review screen (rotation-corrected), as JPEG bytes."""
    from pdf2image import convert_from_path

    from document_processor import DocumentProcessor, rotate_image
    dpi = DocumentProcessor.compute_render_dpi(Path(pdf), page, target_px=longest)
    imgs = convert_from_path(pdf, dpi=dpi, first_page=page, last_page=page,
                             poppler_path=config.poppler_default_path or None)
    if not imgs:
        return None
    img = rotate_image(imgs[0].convert("RGB"), int(rotation or 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def status_icon(status: str, corrected: bool = False) -> str:
    if corrected:
        return "✏️"
    return {"ok": "✅", "partial": "⚠️", "failed": "❌"}.get(status, "•")


def zip_buttons(run: "runs.Run", key: str) -> None:
    """Two-step .zip export (Streamlit 1.44 needs the bytes before showing the download)."""
    from i18n import t
    state_key = f"_zip_{key}"
    ready = st.session_state.get(state_key)
    if ready and ready[0] == str(run.path):
        st.download_button(t("zip.download"), ready[1], file_name=f"{run.name}.zip", mime="application/zip",
                           key=f"dl_{key}", use_container_width=True)
    elif st.button(t("zip.prepare"), key=f"prep_{key}", use_container_width=True):
        st.session_state[state_key] = (str(run.path), runs.zip_run(runs.load_run(run.path)))
        st.rerun()
