"""Builds dist/LIDOC/LIDOC.exe with PyInstaller (run via build_exe.bat).

Result: a self-contained folder —Python and all libraries included —that can
be copied to any Windows computer. Not included (machine-specific, found at
runtime or chosen in Settings): llama-server, the model .gguf files, Poppler.
Put them next to the exe (e.g. bin/, models/, poppler/) for a fully portable copy.
"""
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NAME = "LIDOC"
SEP = ";" if sys.platform == "win32" else ":"

# App modules shipped as plain files: Streamlit runs app.py from disk.
APP_FILES = ["app.py", "config.py", "paths.py", "llama_service.py", "worker.py", "document_processor.py",
             "ocr_service.py", "anchor.py", "styles.py", "i18n.py", "runs.py", "ui_helpers.py",
             "page_process.py", "page_review.py", "page_search.py", "page_history.py",
             "page_settings.py", "page_advanced.py", "engines.py", "mineru.py", "model_catalog.py",
             "ui_models.py", "tool_catalog.py", "ui_tools.py"]


def make_icon(path: Path) -> None:
    """Draws a simple document icon (no binary asset needed in the repo)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([40, 16, 216, 240], radius=22, fill=(37, 99, 235))
    d.polygon([(164, 16), (216, 68), (164, 68)], fill=(147, 197, 253))
    for i, w in enumerate((120, 136, 96, 136, 112)):
        y = 96 + i * 26
        d.rounded_rectangle([72, y, 72 + w, y + 12], radius=6, fill=(255, 255, 255))
    img.save(path, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def _locked(exe: Path) -> bool:
    try:                                       # a running LIDOC.exe locks its own files
        with open(exe, "r+b"):
            return False
    except OSError:
        return True


def _selftest(exe: Path) -> bool:
    import subprocess
    r = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr.strip()[-3000:])
    return r.returncode == 0


def _install(staged: Path, out: Path) -> None:
    """Replaces ONLY the program files; settings.json, models\\, data\\, bin\\ … stay untouched."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "_internal").exists():
        shutil.rmtree(out / "_internal")
    shutil.copytree(staged / "_internal", out / "_internal")
    shutil.copy2(staged / f"{NAME}.exe", out / f"{NAME}.exe")
    shutil.rmtree(staged.parent, ignore_errors=True)
    for lock_name in (".lidoc_port", ".olmocr_port"):
        stale_lock = out / lock_name
        if stale_lock.exists():
            stale_lock.unlink()
    (out / "data").mkdir(exist_ok=True)
    for f in ("README.md",):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, out / f)
    (out / "LEIA-ME.txt").write_text(
        "LIDOC — double-click LIDOC.exe to start.\r\n\r\n"
        "This folder can be copied to any Windows computer (Python is included).\r\n"
        "On a new computer the app looks for llama-server, the OCR model (.gguf + mmproj)\r\n"
        "and Poppler automatically; anything missing can be chosen in Settings -> Paths,\r\n"
        "or downloaded in Settings -> Baixar programas necessarios (llama-server, Poppler)\r\n"
        "and Settings -> Baixar modelos.\r\n"
        "Paths are saved per computer in settings.json (next to the exe).\r\n\r\n"
        "PDF folders can go in data\\ (or drag PDFs onto the Process page).\r\n", encoding="utf-8")


def main() -> None:
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    icon = build / "lidoc.ico"
    make_icon(icon)

    args = [
        str(ROOT / "launcher.py"),
        "--name", NAME,
        "--noconfirm", "--clean",
        "--onedir",            # fast start; onefile would unpack ~300 MB on every launch
        "--console",           # the window shows status; closing it stops the app
        "--icon", str(icon),
        # Build into a staging folder: PyInstaller DELETES its output folder, and dist\olmOCR\
        # holds the user's settings.json, models\ (GBs) and data\ — those must survive rebuilds.
        # (dist\LIDOC\ — formerly dist\olmOCR\)
        "--distpath", str(build / "staging"),
        "--workpath", str(build / "pyinstaller"),
        "--specpath", str(build),
        "--collect-all", "streamlit",
        "--copy-metadata", "streamlit",
        "--collect-all", "ftfy",
        # Tables (st.dataframe / st.data_editor) need pandas → numpy and pyarrow. PyInstaller's
        # numpy hook missed numpy 2.5's pure-Python numpy._core modules ("No module named
        # numpy._core._exceptions" when the file table first appeared), so take them whole.
        "--collect-all", "numpy",
        "--collect-all", "pandas",
        "--collect-all", "pyarrow",
        "--collect-submodules", "openai",
        "--collect-submodules", "pypdf",
        "--exclude-module", "pytest",
        "--add-data", f"{ROOT / '.streamlit'}{SEP}app/.streamlit",
    ]
    for f in APP_FILES:
        args += ["--add-data", f"{ROOT / f}{SEP}app"]
    staged = build / "staging" / NAME
    if "--install" not in sys.argv:            # --install: only copy an already-tested build
        import PyInstaller.__main__          # only needed to build, not for --install
        PyInstaller.__main__.run(args)
        # Test the NEW build before it replaces anything (imports every dependency for real)
        if not _selftest(staged / f"{NAME}.exe"):
            raise SystemExit("SELFTEST FAILED: the new build is missing dependencies (see above). "
                             "Your current dist\\LIDOC was NOT touched.")
    elif not (staged / f"{NAME}.exe").exists():
        raise SystemExit("Nothing to install: run build_exe.py first.")

    out = ROOT / "dist" / NAME
    exe = out / f"{NAME}.exe"
    if exe.exists() and _locked(exe):
        print(f"\n{exe} is running. The tested build is ready in {staged}.\n"
              "Close LIDOC, then run:  python build_exe.py --install")
        raise SystemExit(2)
    _install(staged, out)
    print(f"\nBuilt: {out / (NAME + '.exe')}")


if __name__ == "__main__":
    main()
