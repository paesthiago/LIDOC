"""Settings → "Baixar modelos": project links, latest-version check and downloads."""
from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

import model_catalog as mc
import paths
from config import config
from i18n import fmt_duration, t
from llama_service import llama_service


def _num(x: float, digits: int = 1) -> str:
    s = f"{x:.{digits}f}"
    return s.replace(".", ",") if config.language == "pt" else s     # decimal comma in Portuguese


def _gb(n: int) -> str:
    return f"{_num(n / 1e9, 2)} GB"


def render(busy: bool) -> None:
    st.markdown(f"**{t('dl.title')}**")
    st.caption(t("dl.note", folder=paths.portable(str(mc.MODELS_DIR)) or "models"))
    any_running = any((mc.job(e) or {}).get("status") == "running" for e in mc.CATALOG)
    if st.button(t("dl.check_all"), key="dl_check_all", disabled=busy):
        with st.spinner(t("dl.checking")):
            for eid in mc.CATALOG:
                st.session_state[f"_cat_{eid}"] = mc.find_latest(eid)

    @st.fragment(run_every=1.0 if any_running else None)
    def _cards():
        running_now = False
        for eid, entry in mc.CATALOG.items():
            running_now |= _card(eid, entry, busy)
        if any_running and not running_now:
            st.rerun()                     # a download finished: refresh the whole page once

    _cards()


def _card(eid: str, entry: mc.CatalogEntry, busy: bool) -> bool:
    res = st.session_state.get(f"_cat_{eid}")
    j = mc.job(eid)
    active = config.active_engine.id == eid and Path(config.model_path).is_file()
    title = entry.label + ("  ·  ✓ " + t("dl.in_use") if active else "")
    with st.expander(title, expanded=bool(j and j["status"] == "running")):
        st.markdown(" · ".join(f"[{label}]({url})" for label, url in entry.links))
        if res is None:
            if st.button(t("dl.check"), key=f"dl_check_{eid}", disabled=busy):
                with st.spinner(t("dl.checking")):
                    st.session_state[f"_cat_{eid}"] = mc.find_latest(eid)
                st.rerun()
            return False
        cands, err = res
        if not cands:
            st.warning(t("dl.none", error=err))
            return False
        if err:
            st.caption(t("dl.offline", error=err))

        repo_i = st.selectbox(
            t("dl.version"), range(len(cands)), key=f"dl_repo_{eid}", disabled=busy,
            format_func=lambda i: cands[i].repo.split("/")[-1].replace("-GGUF", "")
            + ("  —  " + t("dl.latest") if i == 0 else ""))
        rf = cands[repo_i]
        c1, c2 = st.columns(2)
        with c1:
            mi = st.selectbox(t("dl.model_file"), range(len(rf.models)), key=f"dl_m_{eid}_{repo_i}", disabled=busy,
                              format_func=lambda i: f"{rf.models[i][0]}  ({_gb(rf.models[i][1])})")
        with c2:
            pi = st.selectbox(t("dl.mmproj_file"), range(len(rf.mmprojs)), key=f"dl_p_{eid}_{repo_i}", disabled=busy,
                              format_func=lambda i: f"{rf.mmprojs[i][0]}  ({_gb(rf.mmprojs[i][1])})")
        files = [rf.models[mi], rf.mmprojs[pi]]
        total = sum(s for _, s in files)
        have = all(mc.installed(rf.repo, n, s) for n, s in files)
        st.caption(f"[{rf.repo}]({mc.HF}/{rf.repo}) · {t('dl.total', size=_gb(total))}")

        j = mc.job(eid)
        if j and j["status"] == "running" and j["repo"] == rf.repo:
            frac = j["done"] / j["total"] if j["total"] else 0.0
            left = (j["total"] - j["done"]) / j["speed"] if j["speed"] > 0 else 0
            st.progress(min(frac, 1.0), text=t("dl.progress", pct=f"{frac * 100:.0f}", done=_gb(j["done"]),
                                                  total=_gb(j["total"]),
                                                  speed=_num(j["speed"] / 1e6),
                                                  left=fmt_duration(left)))
            if st.button(t("dl.cancel"), key=f"dl_cancel_{eid}"):
                mc.cancel(eid)
            return True
        if j and j["status"] == "error" and j["repo"] == rf.repo:
            st.error(t("dl.error", error=j["error"]))
        if j and j["status"] == "cancelled" and j["repo"] == rf.repo:
            st.info(t("dl.cancelled"))

        b1, b2 = st.columns(2)
        with b1:
            if have:
                st.success(t("dl.downloaded"))
            elif st.button(t("dl.download", size=_gb(total)), key=f"dl_go_{eid}", type="primary", disabled=busy,
                           use_container_width=True):
                mc.start_download(eid, rf.repo, files)
                st.rerun()
        with b2:
            if have and config.manage_server:
                model_p = str(mc.dest_dir(rf.repo) / files[0][0])
                proj_p = str(mc.dest_dir(rf.repo) / files[1][0])
                in_use = paths.resolve(config.model_path) == paths.resolve(model_p)
                if st.button(t("dl.use") if not in_use else t("dl.in_use"), key=f"dl_use_{eid}",
                             disabled=busy or in_use, use_container_width=True):
                    _use(eid, model_p, proj_p)
    return False


def _use(eid: str, model_p: str, proj_p: str) -> None:
    """Points the app at the downloaded files, saves, and restarts our server if it was running."""
    config.model_path, config.mmproj_path = model_p, proj_p
    config.engine = "auto"
    config.path_sources["model_path"] = config.path_sources["mmproj_path"] = "profile"
    st.session_state["_pending_paths"] = {"model_path": model_p, "mmproj_path": proj_p}
    st.session_state.pop("st_engine", None)
    try:
        config.save_settings()
    except OSError as e:
        st.error(str(e))
        return
    if llama_service.owns_process:
        with st.spinner(t("st.restarting")):
            llama_service.stop_server()
            time.sleep(1)
            ok = llama_service.start_server()
        st.toast(t("dl.used_restarted") if ok else (llama_service.error or "?"))
    else:
        st.toast(t("dl.used"))
    st.rerun()
