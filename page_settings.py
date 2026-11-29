"""Settings: profile + paths (basic), server / generation / pipeline (advanced)."""
from __future__ import annotations

import time

import streamlit as st

import paths
import worker
from config import PRESETS, SETTINGS_FILE, config
from i18n import t
from llama_service import llama_service

_PATH_ROWS = [  # name, kind, Browse patterns
    ("server_path", "file", "llama-server*"),
    ("model_path", "file", "*.gguf"),
    ("mmproj_path", "file", "mmproj*.gguf"),
    ("poppler_default_path", "dir", ""),
    ("data_dir", "dir", ""),
]


def render() -> None:
    busy = worker.is_running()
    if busy:
        st.info(t("st.locked"))
    before_cmd = config.get_server_command()

    st.subheader(t("st.basic"))
    _profile(busy)
    new_paths = _paths(busy)
    engine_id = _engine(busy, new_paths.get("model_path", config.model_path))
    import ui_tools
    import ui_models
    ui_tools.render(busy)
    ui_models.render(busy)

    with st.expander(t("st.advanced"), expanded=False):
        adv = _advanced(busy)
    adv["engine"] = engine_id

    server_relevant = llama_service.can_manage
    label = t("st.save_restart") if server_relevant and _server_changed(new_paths, adv, before_cmd) else t("st.save")
    if st.button(label, type="primary", use_container_width=True, disabled=busy, key="st_save"):
        _apply(new_paths, adv)
        try:
            config.save_settings()
        except OSError as e:
            st.error(t("st.save_failed", file=SETTINGS_FILE, error=e))
            return
        if server_relevant and config.get_server_command() != before_cmd:
            with st.spinner(t("st.restarting")):
                llama_service.stop_server()
                time.sleep(1)
                ok = llama_service.start_server()
            st.toast(t("st.restarted") if ok else (llama_service.error or "?"))
        else:
            st.toast(t("st.saved"))
        st.rerun()

    others = [m for m in config.known_machines() if m != config.machine]
    st.caption(t("st.file", file=SETTINGS_FILE, machine=config.machine)
               + (t("st.others", names=", ".join(others)) if others else ""))


# ── Basic ──────────────────────────────────────────────────────────────────────

def _profile(busy: bool) -> None:
    current = config.current_preset()
    options = list(PRESETS) + (["custom"] if current == "custom" else [])
    choice = st.radio(t("st.profile"), options, index=options.index(current), horizontal=True,
                      format_func=lambda k: t(f"preset.{k}"), disabled=busy, key=f"st_preset_{current}")
    st.caption(t(f"preset.{choice}_help"))
    if choice != current and choice in PRESETS:
        config.apply_preset(choice)
        try:
            config.save_settings()
        except OSError:
            pass
        st.rerun()


def _engine(busy: bool, model_path: str) -> str:
    """OCR model selector: automatic (from the model file name) or a fixed engine."""
    import engines
    st.markdown(f"**{t('st.engine')}**")
    detected = engines.engine_for_path(paths.resolve(model_path) if model_path else "")
    options = ["auto", *engines.ENGINES]

    def label(k: str) -> str:
        if k == "auto":
            return t("st.engine_auto", name=detected.label if detected else t("st.engine_unknown"))
        return engines.ENGINES[k].label

    current = config.engine if config.engine in options else "auto"
    choice = st.selectbox(t("st.engine"), options, index=options.index(current), format_func=label,
                          disabled=busy, key="st_engine", label_visibility="collapsed")
    effective = engines.resolve(choice, paths.resolve(model_path) if model_path else "")
    lang = config.language if config.language in ("pt", "en") else "pt"
    st.caption(effective.description.get(lang, ""))
    if choice != "auto" and detected and detected.id != choice:
        st.warning(t("st.engine_mismatch", file=detected.label, chosen=effective.label))
    return choice


def _path_ok(kind: str, name: str, value: str) -> bool:
    return paths.poppler_ok(value) if name == "poppler_default_path" else paths.is_valid(kind, value)


def _paths(busy: bool) -> dict:
    st.markdown(f"**{t('st.paths')}**")
    st.caption(t("st.paths_help", machine=config.machine))
    rows = [r for r in _PATH_ROWS if config.manage_server or r[0] in ("poppler_default_path", "data_dir")]
    for name, value in st.session_state.pop("_pending_paths", {}).items():
        st.session_state[f"path_{name}"] = value
    can_browse = paths.dialogs_available()
    values = {}
    for name, kind, patterns in rows:
        key = f"path_{name}"
        st.session_state.setdefault(key, getattr(config, name))
        source = config.path_sources.get(name, "missing")
        c1, c2 = st.columns([6, 1]) if can_browse else (st.container(), None)
        with c1:
            st.text_input(t(f"st.p.{name}"), key=key, disabled=busy or source == "env",
                          help=t("st.p.mmproj_help") if name == "mmproj_path" else None)
        if c2 is not None:
            with c2:
                st.markdown("<div class='btn-align'></div>", unsafe_allow_html=True)
                if st.button(t("browse"), key=f"browse_{name}", disabled=busy or source == "env",
                             use_container_width=True):
                    picked = paths.browse(kind, st.session_state[key], title=t(f"st.p.{name}"), patterns=patterns)
                    if picked:
                        st.session_state["_pending_paths"] = {name: picked}
                        st.rerun()
        value = st.session_state[key]
        ok = _path_ok(kind, name, value)
        changed = paths.resolve(value) != getattr(config, name)
        src = t("st.src.edited") if changed else t(f"st.src.{source}")
        st.markdown(f"<div class='path-status {'ok' if ok else 'bad'}'>"
                    f"{'✓ ' + t('st.found') if ok else '✗ ' + t('st.not_found')} · {src}</div>",
                    unsafe_allow_html=True)
        values[name] = value
    _autodetect(busy)
    return values


def _autodetect(busy: bool) -> None:
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("<div class='btn-align'></div>", unsafe_allow_html=True)
        if st.button(t("st.detect"), disabled=busy, use_container_width=True, help=t("st.detect_help")):
            with st.spinner(t("st.detecting")):
                st.session_state["_detection"] = paths.detect_all(full_scan=True, name_hint=config.model_name_hint)
    with c2:
        hint = st.text_input(t("st.hint"), value=config.model_name_hint, disabled=busy, key="st_hint",
                             placeholder=t("st.hint_ph"))
        config.model_name_hint = hint.strip()

    det = st.session_state.get("_detection")
    if not det:
        return
    st.caption(t("st.det_time", sec=det.seconds))
    picks = {}
    if config.manage_server:
        if det.server:
            picks["server"] = st.selectbox(t("st.det_server", gpu=paths.gpu_vendor().upper()), det.server,
                                           key="det_server", format_func=paths.describe_server)
        else:
            st.warning(t("st.det_no_server"))
        if det.models:
            i = st.selectbox(t("st.det_model"), range(len(det.models)), key="det_model",
                             format_func=lambda i: det.models[i].label)
            picks["model"] = det.models[i]
        else:
            st.warning(t("st.det_no_model", hint=config.model_name_hint or "olmOCR / MinerU / PaddleOCR-VL / GLM-OCR"))
    if det.poppler:
        picks["poppler"] = st.selectbox(t("st.det_poppler"), det.poppler, key="det_poppler")
    elif not paths.poppler_ok(""):
        st.warning(t("st.det_no_poppler"))
    if picks and st.button(t("st.use_selected"), type="primary"):
        pending = {}
        if "server" in picks:
            pending["server_path"] = picks["server"]
        if "model" in picks:
            pending["model_path"] = picks["model"].model
            if picks["model"].mmproj:
                pending["mmproj_path"] = picks["model"].mmproj
        if "poppler" in picks:
            pending["poppler_default_path"] = picks["poppler"]
        st.session_state["_pending_paths"] = pending
        st.session_state.pop("_detection", None)
        st.toast(t("st.filled"))
        st.rerun()


# ── Advanced ───────────────────────────────────────────────────────────────────

def _advanced(busy: bool) -> dict:
    v: dict = {}
    if llama_service.can_manage:
        st.markdown(f"**{t('st.server')}**")
        st.caption(t("st.server_note"))
        c1, c2 = st.columns(2)
        with c1:
            v["server_port"] = st.number_input(t("st.port"), value=config.server_port, min_value=1024,
                                               max_value=65535, disabled=busy)
            v["gpu_layers"] = st.number_input(t("st.gpu"), value=config.gpu_layers, min_value=-1, disabled=busy)
        with c2:
            v["context_length"] = st.number_input(t("st.ctx"), value=config.context_length, min_value=2048,
                                                  step=1024, disabled=busy)
            v["parallel_slots"] = st.number_input(t("st.slots"), value=config.parallel_slots, min_value=1,
                                                  max_value=16, disabled=busy)
            v["kv_unified"] = st.toggle(t("st.kvu"), value=config.kv_unified, disabled=busy, help=t("st.kvu_help"))
    else:
        v["parallel_slots"] = st.number_input(t("st.slots"), value=config.parallel_slots, min_value=1,
                                              max_value=16, disabled=busy)

    st.markdown(f"**{t('st.sampling')}**")
    s1, s2, s3 = st.columns(3)
    with s1:
        v["max_tokens"] = st.number_input(t("st.max_tokens"), value=config.max_tokens, min_value=256, step=256,
                                          disabled=busy)
        temps = st.text_input(t("st.temps"), value=", ".join(f"{x:g}" for x in config.temperature_by_attempt),
                              disabled=busy, help=t("st.temps_help"))
        try:
            parsed = tuple(float(x) for x in temps.replace(";", ",").split(",") if x.strip())
            if not parsed or any(x < 0 or x > 2 for x in parsed):
                raise ValueError
            v["temperature_by_attempt"] = parsed
        except ValueError:
            st.error(t("st.temps_bad"))
    with s2:
        v["top_p"] = st.slider(t("st.top_p"), 0.0, 1.0, float(config.top_p), 0.01, disabled=busy)
        v["top_k"] = st.number_input(t("st.top_k"), value=config.top_k, min_value=0, disabled=busy)
        v["min_p"] = st.slider(t("st.min_p"), 0.0, 1.0, float(config.min_p), 0.01, disabled=busy)
    with s3:
        v["repeat_penalty"] = st.slider(t("st.rep"), 1.0, 2.0, float(config.repeat_penalty), 0.05, disabled=busy,
                                        help=t("st.rep_help"))
        v["seed"] = st.number_input(t("st.seed"), value=config.seed, min_value=-1, disabled=busy)
        v["temperature"] = st.slider(t("st.chat_temp"), 0.0, 2.0, float(config.temperature), 0.05, disabled=busy)

    st.markdown(f"**{t('st.pipeline')}**")
    p1, p2 = st.columns(2)
    with p1:
        v["image_format"] = st.segmented_control(t("st.img_format"), ["png", "jpeg"], default=config.image_format,
                                                 disabled=busy, key="st_imgfmt",
                                                 format_func=str.upper) or config.image_format
        v["max_rotation_retries"] = st.number_input(t("st.rot_retries"), value=config.max_rotation_retries,
                                                    min_value=0, max_value=6, disabled=busy)
    with p2:
        v["detect_repetition"] = st.toggle(t("st.repetition"), value=config.detect_repetition, disabled=busy)
        v["crop_figures"] = st.toggle(t("st.crop"), value=config.crop_figures, disabled=busy)

    slots = int(v.get("parallel_slots", config.parallel_slots))
    ctx = int(v.get("context_length", config.context_length))
    kvu = bool(v.get("kv_unified", config.kv_unified))
    need = int(v["max_tokens"]) + 2000
    if (kvu and ctx < need * slots) or (not kvu and ctx // slots < need):
        st.warning(t("st.ctx_warn", need=f"{need:,}", min=f"{need * slots:,}"))
    return v


def _apply(new_paths: dict, adv: dict) -> None:
    for name, value in new_paths.items():
        if config.path_sources.get(name) != "env":
            setattr(config, name, paths.resolve(value))
    for k, val in adv.items():
        cur = getattr(config, k)
        setattr(config, k, type(cur)(val) if isinstance(cur, (int, float, bool)) and not isinstance(val, tuple)
                else val)
    if config.api_url.startswith(("http://localhost:", "http://127.0.0.1:")):
        config.api_url = f"http://127.0.0.1:{config.server_port}/v1"


def _server_changed(new_paths: dict, adv: dict, before_cmd: list) -> bool:
    saved = {k: getattr(config, k) for k in list(new_paths) + list(adv)}
    saved_url = config.api_url
    try:
        _apply(new_paths, adv)
        return config.get_server_command() != before_cmd
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        config.api_url = saved_url
