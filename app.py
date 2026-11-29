"""
LIDOC — local document OCR on llama.cpp — Streamlit application (start it with LIDOC.exe or launcher.py).

Runs a local llama-server (olmOCR 2, MinerU, PaddleOCR-VL or GLM-OCR GGUF + mmproj) and converts folders of
PDFs into Markdown entirely on this machine. Pages:
  ① Process   choose PDFs, run the batch, follow progress
  ② Review    page image next to the text, problems filter, corrections
  Search      accent-insensitive full-text search over results
  History     previous runs: open, download, compare two runs
  Settings    profile, per-computer paths, advanced server/generation settings
  Advanced    test chat, server logs
"""
import html
import os
from urllib.parse import urlparse

import streamlit as st

import page_advanced
import page_history
import page_process
import page_review
import page_search
import page_settings
import worker
from config import config
from i18n import LANGUAGES, t
from llama_service import llama_service
from styles import apply_styles

st.set_page_config(page_title="LIDOC", page_icon="📄", layout="wide", initial_sidebar_state="expanded")

PAGES = {
    "process": page_process.render,
    "review": page_review.render,
    "search": page_search.render,
    "history": page_history.render,
    "settings": page_settings.render,
    "advanced": page_advanced.render,
}


def main() -> None:
    apply_styles()
    _first_run_setup()
    _render_sidebar()

    st.markdown(f"<div class='app-title'>LIDOC <span class='app-sub'>{t('app.subtitle')}</span></div>",
                unsafe_allow_html=True)
    missing = config.missing_paths()
    if missing:
        st.warning(t("setup.needed", machine=config.machine, items=", ".join(t(f"path.{m}") for m in missing)))

    if "_nav_to" in st.session_state:
        st.session_state["nav"] = st.session_state.pop("_nav_to")
    st.session_state.setdefault("nav", "process")   # value via session state only (no default= too)
    page = st.segmented_control("nav", list(PAGES), key="nav",
                                format_func=lambda k: t(f"nav.{k}"), label_visibility="collapsed")
    if page is None:                         # clicking the active button deselects it
        page = st.session_state.get("_nav_last", "process")
    st.session_state["_nav_last"] = page
    PAGES[page]()


def _first_run_setup() -> None:
    if "paths_checked" not in st.session_state:
        st.session_state["paths_checked"] = True
        if config.missing_paths():
            with st.spinner(t("setup.searching", machine=config.machine)):
                filled = config.autodetect_missing(full_scan=True)
            if filled and not config.missing_paths():
                try:
                    config.save_settings()
                    st.toast(t("setup.found_saved"))
                except OSError:
                    pass
    if "llama_initialized" not in st.session_state:
        if config.auto_start and llama_service.can_manage and not config.missing_paths() \
                and llama_service.status(fresh=True) == "offline":   # never when the port is taken
            with st.spinner(t("starting_server")):
                llama_service.start_server()
        st.session_state["llama_initialized"] = True


# ── Sidebar ────────────────────────────────────────────────────────────────────

def _server_action(action) -> None:
    """Runs start/stop and keeps the outcome visible after the rerun."""
    ok = action()
    if not ok:
        st.session_state["_srv_flash"] = llama_service.error or "?"
    st.rerun()


def _render_sidebar() -> None:
    with st.sidebar:
        status = llama_service.status()            # cached for ~2 s: no network call on every click
        owner = llama_service.port_owner() if status == "conflict" else ""
        help_text = (t("sb.status.conflict_help", port=config.server_port, owner=owner or "?")
                     if status == "conflict" else t("sb.status." + status + "_help"))
        st.markdown(f"<div class='status-card s-{status}'><div class='status-dot'></div>"
                    f"<div><div class='status-title'>{t('sb.status.' + status)}</div>"
                    f"<div class='status-help'>{html.escape(help_text)}</div></div></div>",
                    unsafe_allow_html=True)

        busy = worker.is_running()
        missing = config.missing_paths()
        if not llama_service.can_manage:
            st.caption(t("sb.external"))
        elif status == "conflict":
            if st.button(t("sb.use_free_port"), key="srv_port", type="primary", use_container_width=True,
                         disabled=busy):
                port = llama_service.find_free_port()
                llama_service.use_port(port)
                try:
                    config.save_settings()
                except OSError:
                    pass
                st.session_state["_srv_flash_ok"] = t("sb.port_changed", port=port)
                st.rerun()
        elif status == "offline":
            if st.button(t("sb.turn_on"), key="srv_on", type="primary", use_container_width=True,
                         disabled=bool(missing), help=t("sb.need_setup") if missing else None):
                with st.spinner(t("starting_server")):
                    _server_action(llama_service.start_server)
        elif llama_service.owns_process:
            if st.button(t("sb.turn_off"), key="srv_off", use_container_width=True, disabled=busy,
                         help=t("sb.busy") if busy else None):
                _server_action(llama_service.stop_server)
        else:
            st.caption(t("sb.started_elsewhere"))

        flash = st.session_state.pop("_srv_flash", None)
        if flash:
            st.error(flash)
        elif llama_service.error and status == "offline":
            st.error(llama_service.error)
        ok_flash = st.session_state.pop("_srv_flash_ok", None)
        if ok_flash:
            st.success(ok_flash)
        if status == "online":
            models = llama_service.get_models() or [config.model_name]
            st.caption(f"{t('sb.model')}: **{html.escape(models[0].split('/')[-1])}**")

        st.divider()
        _privacy()

        lang = st.selectbox(t("sb.language"), list(LANGUAGES), index=list(LANGUAGES).index(config.language)
                            if config.language in LANGUAGES else 0, format_func=LANGUAGES.get, key="sb_lang")
        if lang != config.language:
            config.language = lang
            try:
                config.save_settings()
            except OSError:
                pass
            st.rerun()

        with st.expander(t("sb.tech")):
            st.caption(f"{t('sb.machine')}: `{config.machine}`")
            st.caption(f"API: `{config.api_url}`")
            st.caption(f"llama-server: `{config.server_host}:{config.server_port}`"
                       + (" · API key" if config.api_key else ""))
            st.caption(f"GPU layers: `{config.gpu_layers}` · slots: `{config.parallel_slots}` · "
                       f"ctx: `{config.context_length:,}`" + (" (shared)" if config.kv_unified else " (split)"))


def privacy_checks() -> list[tuple[bool, str]]:
    """What the app can verify about data staying on this computer."""
    checks = []
    loopback = ("127.0.0.1", "localhost", "::1")
    if config.server_host in loopback:
        checks.append((True, t("priv.llama_local", host=config.server_host)))
    elif config.api_key:
        checks.append((True, t("priv.llama_open_key", host=config.server_host)))
    else:
        checks.append((False, t("priv.llama_open", host=config.server_host)))
    host = urlparse(config.api_url).hostname or ""
    local_api = host in loopback or host == "host.docker.internal"
    checks.append((local_api, t("priv.api_local" if local_api else "priv.api_remote", url=host)))
    address = st.get_option("server.address") or ""
    in_docker = os.path.exists("/.dockerenv")
    if address in loopback:
        checks.append((True, t("priv.ui_local")))
    elif in_docker:
        checks.append((True, t("priv.ui_docker")))
    else:
        checks.append((False, t("priv.ui_open")))
    telemetry = bool(st.get_option("browser.gatherUsageStats"))
    checks.append((not telemetry, t("priv.telemetry_on" if telemetry else "priv.telemetry")))
    checks.append((True, t("priv.fonts")))
    return checks


def _privacy() -> None:
    checks = privacy_checks()
    ok = all(c[0] for c in checks)
    with st.expander(("🔒 " + t("priv.ok")) if ok else ("⚠️ " + t("priv.warn")), expanded=not ok):
        st.caption(t("priv.intro"))
        for good, text in checks:
            st.markdown(f"<div class='check {'ok' if good else 'bad'}'>{'✓' if good else '✗'} {text}</div>",
                        unsafe_allow_html=True)


def _profiled_main() -> None:
    """LIDOC_PROFILE=1 → log a timing breakdown of every script run (developer aid)."""
    import cProfile
    import io
    import pstats
    import sys
    import time
    pr, t0 = cProfile.Profile(), time.perf_counter()
    pr.enable()
    try:
        main()
    finally:
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(r"LIDOC|olmOCR|urllib|socket|subprocess|runs|paths|config", 25)
        print(f"\n[profile] page={st.session_state.get('nav')} total={1000 * (time.perf_counter() - t0):.0f} ms\n"
              + "\n".join(l for l in s.getvalue().splitlines()[:60] if l.strip()), file=sys.stderr, flush=True)


if __name__ == "__main__":
    # (plain if/else: a bare `a() if x else b()` expression would be printed by Streamlit "magic")
    if os.getenv("LIDOC_PROFILE") or os.getenv("OLMOCR_PROFILE"):
        _profiled_main()
    else:
        main()
