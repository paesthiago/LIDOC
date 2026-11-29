"""Starts LIDOC: double-click LIDOC.exe (built with build_exe.bat) or run
`python launcher.py`.

- If LIDOC is already running, just opens the browser on it.
- Otherwise starts the Streamlit app on 127.0.0.1 (first free port from 8501),
  then opens the browser when the page is ready.
- Closing this window stops the app (and the llama-server it started).

The .exe also has a dialog-only mode used by the Browse… buttons:
    LIDOC.exe --lidoc-dialog <file|dir> <initial> <title> [patterns]
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

def _utf8_output() -> None:
    """Never crash on printing: consoles/redirects on some Windows installs use a
    legacy code page (e.g. cp932, cp1252) that can't encode "—", "→" or emoji."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8:replace")


_utf8_output()

FROZEN = bool(getattr(sys, "frozen", False))
# Folder holding app.py & co.: bundled inside the exe, or this source folder.
APP_DIR = Path(getattr(sys, "_MEIPASS", "")) / "app" if FROZEN else Path(__file__).resolve().parent
HOST = "127.0.0.1"
APP_NAME = "LIDOC"


def _env(name: str) -> str | None:
    """LIDOC_<name>; the old OLMOCR_<name> is still accepted."""
    return os.getenv(f"LIDOC_{name}") or os.getenv(f"OLMOCR_{name}")


def _health(port: int, timeout: float = 1.0) -> bool:
    """True if a Streamlit app answers on this port."""
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/_stcore/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((HOST, port)) != 0


def _choose_port(start: int = 8501, tries: int = 20) -> tuple[int, bool]:
    """Returns (port, already_running). Reuses a running instance of this app."""
    lock = _lock_file()
    if lock.exists() and not _env("PORT"):
        try:
            port = int(lock.read_text().strip())
            if _health(port):
                return port, True
        except (ValueError, OSError):
            pass
    for port in range(start, start + tries):
        if _port_free(port):
            return port, False
    raise RuntimeError(f"No free port between {start} and {start + tries - 1}.")


def _lock_file() -> Path:
    base = Path(sys.executable).resolve().parent if FROZEN else APP_DIR
    return base / ".lidoc_port"


def _open_when_ready(port: int) -> None:
    url = f"http://{HOST}:{port}"
    for _ in range(240):  # up to 2 minutes
        if _health(port, timeout=0.5):
            print(f"\n  ✅ {APP_NAME} is running:  {url}\n  (Close this window to stop it.)\n", flush=True)
            if not _env("NO_BROWSER"):
                webbrowser.open(url)
            return
        time.sleep(0.5)
    print(f"\n  ⚠️ The app did not answer at {url} yet — open it manually.\n", flush=True)


def _banner(port: int) -> None:
    print("=" * 62)
    print(f"  {APP_NAME} — local PDF → Markdown (OCR models on llama.cpp)")
    print("=" * 62)
    print(f"  Folder : {_lock_file().parent}")
    print(f"  Address: http://{HOST}:{port}  (this computer only)")
    print("  Starting… the browser opens automatically.\n", flush=True)


def _run_streamlit(port: int) -> int:
    os.chdir(APP_DIR)  # Streamlit reads ./.streamlit/config.toml from here
    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", str(APP_DIR / "app.py"),
        "--global.developmentMode=false",
        "--server.headless=true",            # no "enter your email" prompt; we open the browser
        f"--server.port={port}",
        f"--server.address={HOST}",          # reachable from this computer only
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",      # hides Streamlit's "Deploy" (publish to the cloud) button
        "--server.fileWatcherType=none" if FROZEN else "--server.runOnSave=false",
        "--theme.base=dark",
    ]
    return stcli.main()


def _selftest() -> int:
    """LIDOC.exe --selftest: imports every dependency and exercises the code paths that
    load lazily (tables → pandas/numpy/pyarrow, PDF rendering, dialogs, app modules)."""
    sys.path.insert(0, str(APP_DIR))
    failures = []

    def check(name, fn):
        try:
            fn()
            print(f"  ok   {name}")
        except BaseException as e:                          # noqa: BLE001
            failures.append(name)
            print(f"  FAIL {name}: {type(e).__name__}: {e}")

    def tables():
        import numpy as np
        import pandas as pd
        import pyarrow as pa
        df = pd.DataFrame({"Arquivo": ["a.pdf"], "Páginas": [np.int64(3)], "Tamanho": [0.14]})
        pa.Table.from_pandas(df)                            # what st.dataframe/data_editor do
        from streamlit import dataframe_util
        dataframe_util.convert_anything_to_pandas_df([{"use": True, "file": "x.pdf"}])

    def pdf():
        import io
        from PIL import Image
        from pypdf import PdfReader
        buf = io.BytesIO()
        Image.new("RGB", (50, 70), "white").save(buf, format="PDF")
        assert len(PdfReader(io.BytesIO(buf.getvalue())).pages) == 1
        import pdf2image  # noqa: F401

    def app_modules():
        for m in ("config", "paths", "engines", "mineru", "runs", "model_catalog", "worker",
                  "document_processor", "ocr_service", "anchor", "i18n", "tool_catalog"):
            __import__(m)

    check("numpy / pandas / pyarrow tables", tables)
    check("PDF (Pillow, pypdf, pdf2image)", pdf)
    check("openai, tenacity, ftfy", lambda: [__import__(m) for m in ("openai", "tenacity", "ftfy")])
    check("tkinter (Browse… dialogs)", lambda: __import__("tkinter.filedialog"))
    check("streamlit", lambda: __import__("streamlit.web.cli"))
    check("app modules", app_modules)
    print("SELFTEST " + ("OK" if not failures else f"FAILED: {', '.join(failures)}"))
    return 1 if failures else 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        return _selftest()
    if len(sys.argv) > 1 and sys.argv[1] in ("--lidoc-dialog", "--olmocr-dialog"):
        sys.path.insert(0, str(APP_DIR))
        import paths
        print(paths.run_dialog(sys.argv[2:]), end="")
        return 0

    port, running = _choose_port(start=int(_env("PORT") or "8501"))
    if running:
        print(f"{APP_NAME} is already running — opening http://{HOST}:{port}")
        webbrowser.open(f"http://{HOST}:{port}")
        time.sleep(2)
        return 0

    _banner(port)
    try:
        _lock_file().write_text(str(port))
    except OSError:
        pass
    threading.Thread(target=_open_when_ready, args=(port,), daemon=True).start()
    try:
        return _run_streamlit(port) or 0
    finally:
        try:
            _lock_file().unlink()
        except OSError:
            pass


def _bundle_hints() -> None:  # pragma: no cover
    """Never called. Lets PyInstaller see the packages the app modules import
    (those modules are shipped as plain .py files, so it can't analyse them)."""
    import ftfy, openai, pdf2image, pypdf, tenacity, tkinter, tkinter.filedialog  # noqa: F401,E401
    import numpy, pandas, pyarrow  # noqa: F401,E401  (tables)
    from PIL import Image, ImageDraw  # noqa: F401


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        if FROZEN and sys.stdin and sys.stdin.isatty():
            try:
                input("\nLIDOC could not start (details above). Press Enter to close...")
            except EOFError:
                pass
        sys.exit(1)
