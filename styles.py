"""Custom CSS for the Streamlit app (no external fonts or resources)."""

_CSS = """
<style>
.stApp { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
/* Higher-contrast inline code (paths were hard to read) */
.stApp code { color: #BFDBFE; background: rgba(148,163,184,.14); padding: 1px 5px; border-radius: 4px; }
.muted { color: #94A3B8; }

/* ── Title (compact; shrinks on phones) ─────────────────────────────── */
.app-title { font-size: 1.9rem; font-weight: 700; color: #E2E8F0; letter-spacing: -.5px; margin: -1.2rem 0 .6rem; }
.app-title .app-sub { font-size: .95rem; font-weight: 400; color: #94A3B8; margin-left: .6rem; letter-spacing: 0; }
@media (max-width: 640px) {
  .app-title { font-size: 1.4rem; margin-top: -.6rem; }
  .app-title .app-sub { display: block; margin: .2rem 0 0; font-size: .85rem; }
}

/* ── Sidebar status card ────────────────────────────────────────────── */
section[data-testid="stSidebar"] { background: #0B1222; border-right: 1px solid #1E293B; }
.status-card { display: flex; gap: .75rem; align-items: flex-start; padding: .8rem .9rem; border-radius: 12px;
               border: 1px solid; margin-bottom: .6rem; }
.status-dot { width: .8rem; height: .8rem; border-radius: 50%; margin-top: .3rem; flex: none; }
.status-title { font-weight: 650; font-size: 1.05rem; }
.status-help { font-size: .8rem; color: #94A3B8; margin-top: .1rem; }
.s-online  { background: rgba(34,197,94,.08);  border-color: rgba(34,197,94,.35); }
.s-online .status-dot  { background: #22C55E; box-shadow: 0 0 0 4px rgba(34,197,94,.2); }
.s-online .status-title { color: #4ADE80; }
.s-loading { background: rgba(234,179,8,.08); border-color: rgba(234,179,8,.35); }
.s-loading .status-dot { background: #EAB308; animation: pulse 1.2s infinite; }
.s-loading .status-title { color: #FACC15; }
.s-offline { background: rgba(148,163,184,.07); border-color: rgba(148,163,184,.3); }
.s-offline .status-dot { background: #64748B; }
.s-offline .status-title { color: #CBD5E1; }
.s-conflict { background: rgba(249,115,22,.08); border-color: rgba(249,115,22,.4); }
.s-conflict .status-dot { background: #F97316; }
.s-conflict .status-title { color: #FDBA74; }
@keyframes pulse { 50% { opacity: .35; } }

/* ── Check lists (privacy, paths) ───────────────────────────────────── */
.check, .path-status { font-size: .82rem; line-height: 1.35; margin: .15rem 0 .35rem; }
.check.ok, .path-status.ok { color: #86EFAC; }
.check.bad, .path-status.bad { color: #FCA5A5; }
.path-status { margin-top: -.55rem; margin-bottom: .7rem; }

.looking-in { font-size: .85rem; color: #94A3B8; margin: .35rem 0 .2rem; word-break: break-all; }
.looking-in code { font-size: .8rem; }

/* Aligns a button with neighbouring labelled inputs */
.btn-align { height: 1.75rem; }

/* ── Review screen ──────────────────────────────────────────────────── */
.page-head { font-size: 1rem; margin: .2rem 0 .5rem; display: flex; flex-wrap: wrap; gap: .35rem; align-items: center; }
.badge { display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .75rem; font-weight: 600;
         border: 1px solid; }
.b-ok { color: #4ADE80; border-color: rgba(74,222,128,.4); background: rgba(74,222,128,.08); }
.b-partial { color: #FACC15; border-color: rgba(250,204,21,.4); background: rgba(250,204,21,.08); }
.b-failed { color: #F87171; border-color: rgba(248,113,113,.45); background: rgba(248,113,113,.08); }
.b-corrected { color: #C4B5FD; border-color: rgba(196,181,253,.45); background: rgba(196,181,253,.08); }
.b-info { color: #93C5FD; border-color: rgba(147,197,253,.35); background: rgba(147,197,253,.06); }
.page-stats { color: #94A3B8; font-size: .8rem; margin-left: .4rem; }
.zoom-box { overflow: auto; }
.zoom-box img { display: block; max-width: none; border-radius: 4px; background: #fff; }
.stMarkdown table { border-collapse: collapse; margin: .5rem 0; }
.stMarkdown td, .stMarkdown th { border: 1px solid #334155; padding: .25rem .5rem; }

/* ── Search / compare ───────────────────────────────────────────────── */
.snippet { color: #CBD5E1; font-size: .9rem; margin-top: .25rem; line-height: 1.5; }
.snippet mark { background: rgba(250,204,21,.3); color: #FEF9C3; padding: 0 2px; border-radius: 3px; }
.diff { white-space: pre-wrap; font-size: .88rem; line-height: 1.55; }
.diff del { background: rgba(248,113,113,.22); color: #FECACA; text-decoration: none; border-radius: 3px; }
.diff ins { background: rgba(74,222,128,.2); color: #BBF7D0; text-decoration: none; border-radius: 3px; }

/* ── Server log console ─────────────────────────────────────────────── */
.log-console { background: #0B1222; border: 1px solid #1E293B; border-radius: 8px; padding: 12px 14px;
               max-height: 480px; overflow-y: auto; font-family: 'Cascadia Mono', Consolas, monospace;
               font-size: .78rem; line-height: 1.5; color: #CBD5E1; }
.log-console .log-line { margin: 0; white-space: pre-wrap; word-break: break-all; }

/* Main navigation (segmented control) a bit larger */
div[data-testid="stButtonGroup"] button p { font-size: .95rem; }
</style>
"""


def apply_styles() -> None:
    import streamlit as st
    st.markdown(_CSS, unsafe_allow_html=True)
