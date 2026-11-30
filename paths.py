"""Path resolution and auto-detection, so the app runs on different computers.

Every path the app needs (llama-server, model GGUF, mmproj GGUF, Poppler, data
folder) is resolved with this precedence:

    1. environment variable        (LLAMA_SERVER_PATH, LLAMA_MODEL_PATH, ...)
    2. this computer's profile     (settings.json → "machines" → <hostname>)
    3. auto-detection              (PATH, project folder, model caches, drives)

Paths may be written relative to the project folder (``models/x.gguf``) and may
use ``~`` or environment variables (``%USERPROFILE%``, ``$HOME``), which keeps a
self-contained copy of the project portable.

Run ``python paths.py`` to print what would be detected on this computer.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import string
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

FROZEN = bool(getattr(sys, "frozen", False))   # running as the built LIDOC.exe
# The "project folder" (settings.json, data/, models/, bin/) is the folder of
# LIDOC.exe when frozen, otherwise the source folder.
PROJECT_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
IS_WINDOWS = os.name == "nt"
EXE = ".exe" if IS_WINDOWS else ""

# name → (environment variable, kind) ; kind: "file" or "dir"
PATH_FIELDS = {
    "server_path": ("LLAMA_SERVER_PATH", "file"),
    "model_path": ("LLAMA_MODEL_PATH", "file"),
    "mmproj_path": ("LLAMA_MMPROJ_PATH", "file"),
    "poppler_default_path": ("POPPLER_PATH", "dir"),
    "data_dir": ("DATA_DIR", "dir"),
}

_SKIP_DIRS = {
    "$recycle.bin", "system volume information", "windows", "programdata", "recovery",
    "node_modules", ".git", "__pycache__", ".venv", "venv", "site-packages", "appdata",
    "msocache", "perflogs", "config.msi", "intel", "amd", "nvidia",
}


# ── Normalisation ──────────────────────────────────────────────────────────────

def machine_id() -> str:
    """Identifier of this computer, used as the key of its settings profile."""
    return os.getenv("LIDOC_MACHINE") or os.getenv("OLMOCR_MACHINE") or platform.node() or "default"


def resolve(p: str) -> str:
    """Expands ~ and environment variables; makes relative paths project-relative."""
    if not p:
        return ""
    p = os.path.expandvars(os.path.expanduser(p.strip().strip('"')))
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return os.path.normpath(str(path))


def portable(p: str) -> str:
    """Stores paths inside the project folder as relative paths (portable bundle)."""
    if not p:
        return ""
    try:
        rel = Path(resolve(p)).relative_to(PROJECT_DIR)
        return rel.as_posix() or "."
    except ValueError:
        return p


# Windows PE machine types this computer can run natively (x64; ARM64 also runs x64 builds).
_PE_MACHINES = {"AMD64": {0x8664}, "X86_64": {0x8664}, "ARM64": {0xAA64, 0x8664}}


def is_native_executable(p: str) -> bool:
    """True if `p` is a program this computer can start.

    On Windows the file must be a real PE executable for this CPU (e.g. x64). This rejects
    placeholder or truncated files named llama-server.exe / pdftoppm.exe, which Windows
    refuses with WinError 216 ("This version of %1 is not compatible…").
    Elsewhere any existing file is accepted.
    """
    if not p or not os.path.isfile(p):
        return False
    if not IS_WINDOWS:
        return True
    try:
        with open(p, "rb") as f:
            head = f.read(4096)
        if head[:2] != b"MZ" or len(head) < 0x40:
            return False
        pe = struct.unpack_from("<I", head, 0x3C)[0]
        if pe + 6 > len(head) or head[pe:pe + 4] != b"PE\x00\x00":
            return False
        machine = struct.unpack_from("<H", head, pe + 4)[0]
    except (OSError, struct.error):
        return False
    allowed = _PE_MACHINES.get(platform.machine().upper(), {0x8664})
    return machine in allowed


def is_valid(kind: str, p: str) -> bool:
    if not p:
        return False
    rp = resolve(p)
    return os.path.isfile(rp) if kind == "file" else os.path.isdir(rp)


def poppler_ok(p: str) -> bool:
    """Empty is OK if pdftoppm is on PATH; otherwise the folder must contain it."""
    if not p:
        w = shutil.which("pdftoppm")
        return w is not None and is_native_executable(w)
    return is_native_executable(os.path.join(resolve(p), "pdftoppm" + EXE))


# ── Bounded filesystem walk ────────────────────────────────────────────────────

def _drive_roots() -> list[Path]:
    if IS_WINDOWS:
        roots = []
        for letter in string.ascii_uppercase:
            d = Path(f"{letter}:\\")
            try:
                if d.exists():
                    roots.append(d)
            except OSError:
                pass
        return roots
    return [Path("/opt"), Path("/usr/local"), Path("/srv"), Path("/mnt"), Path("/media")]


def _walk(root: Path, max_depth: int, hint: tuple[str, ...] = (), hint_depth: int = 4,
          peek: int = 2, deadline: Optional[float] = None) -> Iterator[Path]:
    """Yields files under `root`, at most `max_depth` levels deep.

    Below that depth the walk keeps *peeking* `peek` more levels at folder names
    only: a folder whose name contains one of `hint` (e.g. "llama", "poppler")
    is entered with `hint_depth` levels of budget. So
    D:\\OCR_LLM\\Release-25.12.0-0\\poppler-25.12.0\\Library\\bin\\pdftoppm.exe is
    found without scanning whole drives deeply. Stops at `deadline`.
    """
    stack = [(root, max_depth)]
    temp_dir = os.path.normcase(os.path.realpath(tempfile.gettempdir()))
    while stack:
        if deadline and time.time() > deadline:
            return
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except (PermissionError, FileNotFoundError, NotADirectoryError, OSError):
            continue
        for e in entries:
            try:
                if e.is_file(follow_symlinks=True):
                    if depth >= 0:
                        yield Path(e.path)
                elif e.is_dir(follow_symlinks=False):
                    name = e.name.lower()
                    if name in _SKIP_DIRS or (name.startswith(".") and name not in (".lmstudio", ".cache")):
                        continue
                    if os.path.normcase(e.path) == temp_dir:      # never pick up leftovers in %TEMP%
                        continue
                    if hint and any(h in name for h in hint):
                        stack.append((Path(e.path), max(depth - 1, hint_depth)))
                    elif depth - 1 >= -peek:
                        stack.append((Path(e.path), depth - 1))
            except OSError:
                continue


def _unique(paths: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for p in paths:
        key = os.path.normcase(os.path.normpath(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


# ── Detectors ──────────────────────────────────────────────────────────────────

_GPU_VENDOR: Optional[str] = None


def gpu_vendor() -> str:
    """"amd" | "nvidia" | "intel" | "apple" | "unknown" (cached; best effort, ≤5 s once)."""
    global _GPU_VENDOR
    if _GPU_VENDOR is not None:
        return _GPU_VENDOR
    names = ""
    try:
        if IS_WINDOWS:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name -join ';'"],
                capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            names = r.stdout.lower()
        elif sys.platform == "darwin":
            names = "apple"
        else:
            r = subprocess.run(["sh", "-c", "lspci 2>/dev/null | grep -iE 'vga|3d|display'"],
                               capture_output=True, text=True, timeout=5)
            names = r.stdout.lower()
    except Exception:
        pass
    vendors = [v for v, keys in (("nvidia", ("nvidia", "geforce", "rtx", "quadro")),
                                 ("amd", ("amd", "radeon", "ati ")),
                                 ("intel", ("intel", "arc ")),
                                 ("apple", ("apple",))) if any(k in names for k in keys)]
    # A discrete GPU wins over integrated Intel graphics
    _GPU_VENDOR = next((v for v in ("nvidia", "amd", "apple", "intel") if v in vendors), "unknown")
    return _GPU_VENDOR


def server_backend(path: str) -> str:
    """Guesses the GPU backend of a llama-server build from its folder name."""
    p = path.lower()
    for key, label in (("hip", "HIP/ROCm (AMD)"), ("rocm", "HIP/ROCm (AMD)"), ("vulkan", "Vulkan"),
                       ("cuda", "CUDA (NVIDIA)"), ("sycl", "SYCL (Intel)"), ("metal", "Metal"),
                       ("cpu", "CPU"), ("avx", "CPU")):
        if key in p:
            return label
    return "unknown backend"


def describe_server(path: str) -> str:
    bundled = " · bundled with LM Studio" if ".lmstudio" in path.lower() else ""
    return f"{server_backend(path)}{bundled} — {path}"


def _server_rank(path: str) -> tuple:
    import re
    p = path.lower()
    bundled = ".lmstudio" in p or ".docker" in p
    preferred = {"amd": ("HIP/ROCm (AMD)", "Vulkan"), "nvidia": ("CUDA (NVIDIA)", "Vulkan"),
                 "intel": ("SYCL (Intel)", "Vulkan"), "apple": ("Metal",)}.get(gpu_vendor(), ("Vulkan",))
    backend = server_backend(path)
    backend_rank = preferred.index(backend) if backend in preferred else (
        len(preferred) if backend == "unknown backend" else len(preferred) + 1)
    version = tuple(-int(n) for n in re.findall(r"\d+", Path(path).parent.name))
    return (bundled, backend_rank, version)


def find_llama_server(full_scan: bool = False, budget_sec: float = 6.0) -> list[str]:
    """Finds llama-server executables, best first: standalone installs before copies
    bundled in other apps, builds matching this computer's GPU vendor, newest version.
    Fast: PATH + project folder + home. Full: also the top of every drive."""
    name = "llama-server" + EXE
    found: list[str] = []
    w = shutil.which("llama-server")
    if w:
        found.append(w)
    roots = [(PROJECT_DIR, 4), (Path.home(), 2)]
    if IS_WINDOWS:
        for env in ("ProgramFiles", "LOCALAPPDATA"):
            if os.getenv(env):
                roots.append((Path(os.environ[env]), 1))
    if full_scan:
        roots += [(d, 2) for d in _drive_roots()]
    deadline = time.time() + budget_sec
    for root, depth in roots:
        for f in _walk(root, depth, hint=("llama",), hint_depth=4, deadline=deadline):
            if f.name.lower() == name:
                found.append(str(f))
    found = [f for f in _unique(found) if is_native_executable(f)]
    return sorted(found, key=_server_rank)


def _model_roots(full_scan: bool) -> list[tuple[Path, int]]:
    home = Path.home()
    roots: list[tuple[Path, int]] = []
    for env in ("LLAMA_MODELS_DIR", "MODELS_DIR"):
        if os.getenv(env):
            roots.append((Path(resolve(os.environ[env])), 4))
    roots += [
        (PROJECT_DIR / "models", 4),
        (home / ".lmstudio" / "models", 3),               # LM Studio (publisher/repo/file)
        (home / ".cache" / "lm-studio" / "models", 3),    # older LM Studio
        (home / ".cache" / "huggingface" / "hub", 4),     # HF cache (models--x/snapshots/h/file)
        (home / ".cache" / "llama.cpp", 2),               # llama.cpp -hf download cache (Linux)
    ]
    if IS_WINDOWS and os.getenv("LOCALAPPDATA"):
        roots.append((Path(os.environ["LOCALAPPDATA"]) / "llama.cpp", 2))
    if os.getenv("LLAMA_CACHE"):
        roots.append((Path(os.environ["LLAMA_CACHE"]), 2))
    if full_scan:
        roots += [(d, 3) for d in _drive_roots()]
    return roots


@dataclass
class ModelPair:
    model: str
    mmproj: str            # "" if no projector was found next to the model

    @property
    def engine_label(self) -> str:
        import engines
        e = engines.engine_for_path(self.model)
        return e.label if e else "?"

    @property
    def label(self) -> str:
        m = Path(self.model)
        proj = Path(self.mmproj).name if self.mmproj else "⚠️ no mmproj found"
        return f"[{self.engine_label}]  {m.name}  +  {proj}   ({m.parent})"


_QUANT_RE = re.compile(r"[-_.]?(i?q\d[\w]*|f16|bf16|f32|fp16)$", re.I)


def _stem_key(name: str) -> str:
    """'mmproj-olmOCR-2-7B-1025-F16.gguf' / 'olmOCR-2-7B-1025-Q4_K_M.gguf' → 'olmocr-2-7b-1025'."""
    s = Path(name).stem.lower().replace("mmproj", "").strip("-_. ")
    s = _QUANT_RE.sub("", s).replace("-gguf", "").strip("-_. ")
    return s


def _best_mmproj(model: str, candidates: list[str]) -> str:
    """mmproj whose name shares the longest prefix with the model; then F16; then shortest."""
    if not candidates:
        return ""
    key = _stem_key(model)

    def score(p: str) -> tuple:
        k = _stem_key(p)
        common = len(os.path.commonprefix([key, k]))
        return (-common, "f16" not in p.lower(), len(p))
    return sorted(candidates, key=score)[0]


def find_model_pairs(name_hint="", full_scan: bool = False, budget_sec: float = 8.0) -> list[ModelPair]:
    """Finds OCR model GGUFs whose file (or folder) name contains one of the hints, each
    paired with the best-matching mmproj in the same folder. `name_hint` may be a string
    or a tuple; empty = every supported engine (olmOCR, MinerU, PaddleOCR-VL, GLM-OCR)."""
    import engines
    if isinstance(name_hint, str):
        hints = (name_hint.lower(),) if name_hint.strip() else engines.ALL_HINTS
    else:
        hints = tuple(h.lower() for h in name_hint if h) or engines.ALL_HINTS
    deadline = time.time() + budget_sec
    models: dict[str, list[str]] = {}
    projs: dict[str, list[str]] = {}
    for root, depth in _model_roots(full_scan):
        if not root.is_dir():
            continue
        for f in _walk(root, depth, hint=(*hints, "models", "gguf"), hint_depth=4, deadline=deadline):
            n = f.name.lower()
            if not n.endswith(".gguf"):
                continue
            folder = str(f.parent)
            if "mmproj" in n:
                projs.setdefault(folder, []).append(str(f))
            elif any(h in n or h in folder.lower() for h in hints):
                models.setdefault(folder, []).append(str(f))

    pairs = []
    for folder, ms in models.items():
        for m in sorted(ms, key=_quant_rank):
            pairs.append(ModelPair(m, _best_mmproj(m, projs.get(folder, []))))
    pairs.sort(key=lambda pr: (pr.mmproj == "", _quant_rank(pr.model)))
    return pairs


def _quant_rank(path: str) -> tuple:
    """Orders quantizations: Q4_K_M first (the dissertation's default), then larger."""
    n = Path(path).name.upper()
    order = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "Q4_K_S", "F16", "BF16"]
    for i, q in enumerate(order):
        if q in n:
            return (i, n)
    return (len(order), n)


def find_poppler(full_scan: bool = False, budget_sec: float = 6.0) -> list[str]:
    """Finds folders that contain pdftoppm. "" in the result means "on PATH"."""
    exe = "pdftoppm" + EXE
    found: list[str] = []
    w = shutil.which("pdftoppm")
    if w:
        found.append(str(Path(w).parent))
    if IS_WINDOWS:
        roots = [(PROJECT_DIR, 4), (Path.home(), 2)]
        for env in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if os.getenv(env):
                roots.append((Path(os.environ[env]), 2))
        roots += [(Path(r"C:\poppler"), 3)]
        if full_scan:
            roots += [(d, 2) for d in _drive_roots()]
        deadline = time.time() + budget_sec
        for root, depth in roots:
            for f in _walk(root, depth, hint=("poppler",), hint_depth=4, deadline=deadline):
                if f.name.lower() == exe and is_native_executable(str(f)):
                    found.append(str(f.parent))
    return _unique(found)


@dataclass
class Detection:
    server: list[str]
    models: list[ModelPair]
    poppler: list[str]
    seconds: float


def detect_all(full_scan: bool = False, name_hint="") -> Detection:
    t0 = time.time()
    return Detection(
        server=find_llama_server(full_scan),
        models=find_model_pairs(name_hint, full_scan),
        poppler=find_poppler(full_scan),
        seconds=round(time.time() - t0, 1),
    )


# ── Native file dialogs (only when running on a desktop, not in Docker) ───────

def run_dialog(args: list[str]) -> str:
    """Shows a native file/folder dialog (call in its own process). args = kind, initial, title, patterns."""
    import tkinter as tk
    from tkinter import filedialog
    kind, initial, title = (args + ["file", "", "Select"])[:3]
    patterns = args[3] if len(args) > 3 else ""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if kind == "dir":
        p = filedialog.askdirectory(initialdir=initial or None, title=title)
    else:
        pats = patterns.split(";") if patterns else ["*"]
        p = filedialog.askopenfilename(initialdir=initial or None, title=title,
                                       filetypes=[("Matching files", " ".join(pats)), ("All files", "*")])
    root.destroy()
    return p or ""


_DIALOG = (
    "import sys; sys.path.insert(0, %r); import paths; "
    "print(paths.run_dialog(sys.argv[1:]), end='')" % str(Path(__file__).resolve().parent)
)


def dialogs_available() -> bool:
    """True if a native file dialog can be shown (desktop session with tkinter)."""
    if os.getenv("MANAGE_SERVER", "true").lower() in ("0", "false", "no"):
        return False  # container mode: no desktop
    if not IS_WINDOWS and not os.getenv("DISPLAY") and sys.platform != "darwin":
        return False
    try:
        import importlib.util
        return importlib.util.find_spec("tkinter") is not None
    except Exception:
        return False


def browse(kind: str, initial: str = "", title: str = "Select", patterns: str = "") -> str:
    """Opens a native file/folder dialog in a subprocess (Tk is not thread-safe
    inside Streamlit). Returns the chosen path or "" if cancelled."""
    init = resolve(initial) if initial else ""
    if init and os.path.isfile(init):
        init = os.path.dirname(init)
    if init and not os.path.isdir(init):
        init = ""
    # In the .exe, sys.executable is LIDOC.exe itself: it has a dialog-only mode
    # (see launcher.py) instead of a Python interpreter accepting "-c".
    cmd = ([sys.executable, "--lidoc-dialog"] if FROZEN else [sys.executable, "-c", _DIALOG])
    try:
        r = subprocess.run(cmd + [kind, init, title, patterns],
                           capture_output=True, text=True, timeout=600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if FROZEN else 0)
        return os.path.normpath(r.stdout.strip()) if r.stdout.strip() else ""
    except Exception:
        return ""


if __name__ == "__main__":
    full = "--quick" not in sys.argv
    print(f"Machine: {machine_id()}   GPU vendor: {gpu_vendor()}   Project: {PROJECT_DIR}   "
          f"({'full' if full else 'quick'} scan)")
    d = detect_all(full_scan=full)
    print(f"\nllama-server ({len(d.server)}, best first):")
    for p in d.server:
        print("  ", describe_server(p))
    print(f"\nOCR models ({len(d.models)}):")
    for m in d.models:
        print("  ", m.label)
    print(f"\nPoppler ({len(d.poppler)}):")
    for p in d.poppler:
        print("  ", p)
    print(f"\nScan took {d.seconds}s")
