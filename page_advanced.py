"""Advanced: test chat, server logs, server command line."""
from __future__ import annotations

import html

import streamlit as st
from openai import OpenAI

from config import config
from i18n import t
from llama_service import llama_service


def render() -> None:
    tab_chat, tab_logs = st.tabs([t("a.chat"), t("a.logs")])
    with tab_chat:
        _chat()
    with tab_logs:
        _logs()


def _sampling_kwargs() -> dict:
    kw = {
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "extra_body": {"top_k": config.top_k, "repeat_penalty": config.repeat_penalty, "min_p": config.min_p},
    }
    if config.seed is not None and config.seed >= 0:
        kw["seed"] = config.seed
    return kw


def _chat() -> None:
    st.session_state.setdefault("messages", [])
    if not llama_service.is_running:
        st.info(t("a.chat_offline"))
        return
    st.caption(t("a.chat_note"))
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    user_input = st.chat_input(t("a.chat_input"))
    if user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        try:
            client = OpenAI(base_url=config.api_url, api_key=config.api_key or "not-needed",
                            timeout=config.api_timeout)
            response = client.chat.completions.create(model=config.model_name,
                                                      messages=st.session_state["messages"],
                                                      stream=False, **_sampling_kwargs())
            answer = response.choices[0].message.content or "(empty response)"
        except Exception as e:
            answer = f"⚠️ {e}"
        st.session_state["messages"].append({"role": "assistant", "content": answer})
        st.rerun()
    if st.session_state["messages"] and st.button(t("a.chat_clear")):
        st.session_state["messages"] = []
        st.rerun()


def _logs() -> None:
    logs = llama_service.get_logs(last_n=300)
    if logs:
        body = "\n".join(f"<p class='log-line'>{html.escape(line)}</p>" for line in logs)
        st.markdown(f"<div class='log-console'>{body}</div>", unsafe_allow_html=True)
    else:
        st.caption(t("a.no_logs"))
    if st.button("↻ " + t("r.refresh"), key="logs_refresh"):
        st.rerun()
    with st.expander(t("a.command")):
        st.code(" ".join(f'"{a}"' if " " in a else a for a in config.get_server_command()), language="bash")
