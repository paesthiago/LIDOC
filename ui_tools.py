"""Settings → "Programas necessários": one-click download of llama-server and Poppler
from their official releases (see tool_catalog.py)."""
from __future__ import annotations

import time

import streamlit as st

import paths
import tool_catalog as tc
from config import config
from i18n import fmt_duration, t
from llama_service import llama_service
from ui_models import _gb, _num

_BACKEND_LABEL = {"vulkan": "Vulkan (AMD · Intel · NVIDIA)", "cuda": "CUDA 12.4 (NVIDIA)", "cpu": "CPU"}


def render(busy: bool) -> None:
    if not paths.IS_WINDOWS:
        return                                    # the downloads are Windows builds
    show_server = config.manage_server
    st.markdown(f"**{t('tl.title')}**")
    st.caption(t("tl.note", bin=paths.portable(str(tc.BIN_DIR)) or "bin",
                 poppler=paths.portable(str(tc.POPPLER_DIR)) or "poppler"))
    running = any((tc.job(k) or {}).get("status") == "running" for k in _job_keys())

    @st.fragment(run_every=1.0 if running else None)
    def _cards():
        now = False
        if show_server:
            now |= _llama_card(busy)
        now |= _poppler_card(busy)
        if running and not now:
            st.rerun()                            # an install finished: refresh the page once

    _cards()


def _job_keys() -> list[str]:
    return ["poppler", *(f"llama-{b}" for b in tc.BACKENDS)]


# ── cards ──────────────────────────────────────────────────────────────────────

def _llama_card(busy: bool) -> bool:
    vendor = paths.gpu_vendor()
    rec = tc.recommended_backend(vendor)
    with st.expander(t("tl.llama"), expanded=any((tc.job(f"llama-{b}") or {}).get("status") == "running"
                                               for b in tc.BACKENDS)):
        st.markdown("[GitHub · ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases)")
        st.caption(t("tl.llama_help", gpu=vendor.upper()))
        backends = list(tc.BACKENDS)
        backend = st.selectbox(t("tl.backend"), backends, index=backends.index(rec), key="tl_backend", disabled=busy,
                               format_func=lambda b: _BACKEND_LABEL[b] + (f"  —  {t('tl.rec')}" if b == rec else ""))
        return _tool_body(f"llama-{backend}", "tl_rel_llama", lambda: tc.find_llama(backend), busy,
                          use=_use_server)


def _poppler_card(busy: bool) -> bool:
    with st.expander(t("tl.poppler"), expanded=(tc.job("poppler") or {}).get("status") == "running"):
        st.markdown("[GitHub · oschwartz10612/poppler-windows](https://github.com/oschwartz10612/poppler-windows/releases)")
        st.caption(t("tl.poppler_help"))
        return _tool_body("poppler", "tl_rel_poppler", tc.find_poppler, busy, use=_use_poppler)


def _tool_body(tool_id: str, state_key: str, finder, busy: bool, use) -> bool:
    """Check → download & install → use. Returns True while an install is running."""
    key = f"{state_key}:{tool_id}"
    rel = st.session_state.get(key)
    j = tc.job(tool_id)
    if j and j["status"] == "running":
        _progress(j, tool_id)
        return True
    if rel is None:
        if st.button(t("tl.check"), key=f"{key}_check", disabled=busy):
            with st.spinner(t("tl.checking")):
                try:
                    st.session_state[key] = finder()
                except Exception as e:           # noqa: BLE001 — offline, rate limit, no matching asset
                    st.error(t("tl.check_failed", error=f"{type(e).__name__}: {e}"))
                    return False
            st.rerun()
        return False

    st.caption(f"[{rel.label}]({rel.page}) · {t('dl.total', size=_gb(rel.total))}")
    if j and j["status"] == "error":
        st.error(t("dl.error", error=j["error"]))
    elif j and j["status"] == "cancelled":
        st.info(t("dl.cancelled"))
    have = tc.installed_path(rel)
    b1, b2 = st.columns(2)
    with b1:
        if have:
            st.success(t("tl.installed"))
        elif st.button(t("tl.install", size=_gb(rel.total)), key=f"{key}_go", type="primary", disabled=busy,
                       use_container_width=True):
            tc.start_install(rel)
            st.rerun()
    with b2:
        done_path = have or (j["path"] if j and j["status"] == "done" else "")
        if done_path:
            in_use = _in_use(tool_id, done_path)
            if st.button(t("dl.in_use") if in_use else t("tl.use"), key=f"{key}_use", disabled=busy or in_use,
                         use_container_width=True):
                use(done_path)
    return False


def _progress(j: dict, tool_id: str) -> None:
    if j["stage"] == "extract":
        st.progress(1.0, text=t("tl.extracting"))
        return
    frac = j["done"] / j["total"] if j["total"] else 0.0
    left = (j["total"] - j["done"]) / j["speed"] if j["speed"] > 0 else 0
    st.progress(min(frac, 1.0), text=t("dl.progress", pct=f"{frac * 100:.0f}", done=_gb(j["done"]),
                                          total=_gb(j["total"]), speed=_num(j["speed"] / 1e6),
                                          left=fmt_duration(left)))
    if st.button(t("dl.cancel"), key=f"tl_cancel_{tool_id}"):
        tc.cancel(tool_id)


def _in_use(tool_id: str, path: str) -> bool:
    if tool_id == "poppler":
        return paths.resolve(config.poppler_default_path) == paths.resolve(path)
    return paths.resolve(config.server_path) == paths.resolve(path)


# ── apply ──────────────────────────────────────────────────────────────────────

def _remember(field: str, value: str) -> bool:
    setattr(config, field, value)
    config.path_sources[field] = "profile"
    st.session_state.setdefault("_pending_paths", {})[field] = value
    try:
        config.save_settings()
    except OSError as e:
        st.error(str(e))
        return False
    return True


def _use_server(path: str) -> None:
    if not _remember("server_path", path):
        return
    if llama_service.owns_process:
        with st.spinner(t("st.restarting")):
            llama_service.stop_server()
            time.sleep(1)
            ok = llama_service.start_server()
        st.toast(t("dl.used_restarted") if ok else (llama_service.error or "?"))
    else:
        st.toast(t("tl.used"))
    st.rerun()


def _use_poppler(path: str) -> None:
    if _remember("poppler_default_path", path):
        st.toast(t("tl.used"))
        st.rerun()
