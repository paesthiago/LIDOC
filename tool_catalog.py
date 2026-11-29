"""Tool catalog: downloads llama-server (llama.cpp) and Poppler from THEIR OWN official
GitHub releases, so LIDOC never has to redistribute third-party binaries.

  llama-server → <program folder>/bin/llama-<backend>/     (ggml-org/llama.cpp)
  Poppler      → <program folder>/poppler/<release>/       (oschwartz10612/poppler-windows)

Network use: only when the user clicks "check" / "download"; requests go to api.github.com
and github.com. No document is ever sent. Downloads are verified against the SHA-256 digest
published by GitHub (when present) and extracted with zip-slip protection.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from paths import EXE, IS_WINDOWS, PROJECT_DIR

API = "https://api.github.com"
USER_AGENT = "LIDOC-desktop/1.0"
LLAMA_REPO = "ggml-org/llama.cpp"
POPPLER_REPO = "oschwartz10612/poppler-windows"
BIN_DIR = PROJECT_DIR / "bin"
POPPLER_DIR = PROJECT_DIR / "poppler"

# backend → (regex of the main zip, regexes of extra zips that go in the same folder)
BACKENDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "vulkan": (r"^llama-b\d+-bin-win-vulkan-x64\.zip$", ()),
    "cuda": (r"^llama-b\d+-bin-win-cuda-12\.4-x64\.zip$", (r"^cudart-llama-bin-win-cuda-12\.4-x64\.zip$",)),
    "cpu": (r"^llama-b\d+-bin-win-cpu-x64\.zip$", ()),
}
POPPLER_ASSET = r"^Release-[\d.]+-\d+\.zip$"


def recommended_backend(vendor: str) -> str:
    """CUDA build for NVIDIA; Vulkan runs on AMD, Intel and as a fallback everywhere."""
    return "cuda" if vendor == "nvidia" else "vulkan"


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    size: int
    sha256: str = ""            # hex digest from GitHub ("" when not published)


@dataclass
class ToolRelease:
    tool_id: str                # "llama-<backend>" or "poppler"
    label: str
    tag: str
    page: str                   # release page (link shown to the user)
    assets: list = field(default_factory=list)
    dest: Optional[Path] = None

    @property
    def total(self) -> int:
        return sum(a.size for a in self.assets)


# ── GitHub API ─────────────────────────────────────────────────────────────────

def _get_json(url: str, timeout: float = 20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def pick_assets(release: dict, patterns: tuple[str, ...]) -> Optional[list[Asset]]:
    """Assets of a release json matching each pattern (in order); None if any is missing."""
    found = []
    by_name = {a.get("name", ""): a for a in release.get("assets", [])}
    for pat in patterns:
        match = next((a for n, a in sorted(by_name.items()) if re.match(pat, n)), None)
        if match is None:
            return None
        digest = str(match.get("digest") or "")
        found.append(Asset(match["name"], match["browser_download_url"], int(match.get("size") or 0),
                           digest.split(":", 1)[1].lower() if digest.startswith("sha256:") else ""))
    return found


def find_llama(backend: str, releases: Optional[list] = None) -> ToolRelease:
    """Newest llama.cpp build that has the files of this backend. (The 'latest' release of the
    repository is not reliable here: the project tags builds as bNNNN and may publish others.
    Note: llama.cpp flags every build as a GitHub "pre-release", so only drafts are skipped.)"""
    main, extras = BACKENDS[backend]
    releases = releases if releases is not None else _get_json(f"{API}/repos/{LLAMA_REPO}/releases?per_page=15")
    for rel in releases:
        if rel.get("draft"):
            continue
        assets = pick_assets(rel, (main, *extras))
        if assets:
            return ToolRelease(f"llama-{backend}", f"llama.cpp {rel['tag_name']} ({backend})", rel["tag_name"],
                               rel.get("html_url", ""), assets, BIN_DIR / f"llama-{backend}")
    raise LookupError(f"no llama.cpp release with Windows {backend} files found")


def find_poppler(release: Optional[dict] = None) -> ToolRelease:
    release = release or _get_json(f"{API}/repos/{POPPLER_REPO}/releases/latest")
    assets = pick_assets(release, (POPPLER_ASSET,))
    if not assets:
        raise LookupError("no Poppler for Windows zip found in the latest release")
    tag = release.get("tag_name", "")
    return ToolRelease("poppler", f"Poppler {tag}", tag, release.get("html_url", ""), assets,
                       POPPLER_DIR / (tag or "latest"))


# ── What is installed ──────────────────────────────────────────────────────────

def server_exe(backend: str) -> Path:
    return BIN_DIR / f"llama-{backend}" / f"llama-server{EXE}"


def poppler_bin(root: Path = POPPLER_DIR) -> str:
    """Folder holding pdftoppm under `root` ("" if none)."""
    if root.is_dir():
        for f in sorted(root.rglob("pdftoppm" + EXE), reverse=True):
            return str(f.parent)
    return ""


def installed_path(rel: ToolRelease) -> str:
    """Path to point the settings at, if this release is already installed ("" otherwise)."""
    if rel.tool_id.startswith("llama-"):
        exe = rel.dest / f"llama-server{EXE}"
        return str(exe) if exe.is_file() and (rel.dest / ".tag").is_file() \
            and (rel.dest / ".tag").read_text().strip() == rel.tag else ""
    return poppler_bin(rel.dest) if rel.dest else ""


# ── Safe extraction ────────────────────────────────────────────────────────────

def safe_extract(zip_path: Path, target: Path) -> None:
    """Extracts a zip into `target`, refusing members that would land outside it."""
    root = target.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            out = (root / info.filename).resolve()
            if out != root and root not in out.parents:
                raise ValueError(f"unsafe path in zip: {info.filename}")
        z.extractall(root)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Install job (background) ───────────────────────────────────────────────────

_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def job(tool_id: str) -> Optional[dict]:
    with _lock:
        j = _jobs.get(tool_id)
        return dict(j) if j else None


def cancel(tool_id: str) -> None:
    with _lock:
        if tool_id in _jobs:
            _jobs[tool_id]["cancel"] = True


def start_install(rel: ToolRelease) -> None:
    if not IS_WINDOWS:
        raise OSError("downloads are Windows builds")
    rel.dest.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(rel.dest.parent).free
    with _lock:
        if _jobs.get(rel.tool_id, {}).get("status") == "running":
            return
        _jobs[rel.tool_id] = {"status": "running", "stage": "download", "tag": rel.tag, "done": 0,
                              "total": rel.total, "error": "", "path": "", "cancel": False, "speed": 0.0}
    if free < rel.total * 3:         # zip + extracted copy
        with _lock:
            _jobs[rel.tool_id].update(status="error", error=f"not enough disk space ({free / 1e9:.1f} GB free)")
        return
    threading.Thread(target=_run, args=(rel,), daemon=True, name=f"tool-{rel.tool_id}").start()


def _download(rel: ToolRelease, asset: Asset, dl_dir: Path, done_before: int) -> Path:
    final = dl_dir / asset.name
    if final.is_file() and (not asset.size or final.stat().st_size == asset.size):
        return final
    part = final.with_suffix(final.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(asset.url, headers=headers), timeout=60) as r:
        resumed = have > 0 and r.status == 206
        if not resumed:
            have = 0
        t0, got0 = time.time(), have
        with open(part, "ab" if resumed else "wb") as f:
            while True:
                with _lock:
                    if _jobs[rel.tool_id]["cancel"]:
                        raise InterruptedError("cancelled")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                have += len(chunk)
                with _lock:
                    _jobs[rel.tool_id].update(done=done_before + have,
                                              speed=(have - got0) / max(time.time() - t0, 1e-3))
    if asset.size and have != asset.size:
        raise IOError(f"{asset.name}: got {have} of {asset.size} bytes")
    part.replace(final)
    return final


def _run(rel: ToolRelease) -> None:
    dl_dir = rel.dest.parent / ".downloads"
    staging = rel.dest.with_name(rel.dest.name + ".new")
    try:
        dl_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
        zips, done = [], 0
        for a in rel.assets:
            z = _download(rel, a, dl_dir, done)
            if a.sha256 and _sha256(z) != a.sha256:
                z.unlink(missing_ok=True)
                raise IOError(f"{a.name}: SHA-256 does not match the one published by GitHub")
            zips.append(z)
            done += a.size
        with _lock:
            _jobs[rel.tool_id].update(stage="extract")
        staging.mkdir(parents=True)
        for z in zips:
            safe_extract(z, staging)
        if rel.tool_id.startswith("llama-"):
            if not (staging / f"llama-server{EXE}").is_file():
                raise IOError("llama-server was not found inside the downloaded zip")
            (staging / ".tag").write_text(rel.tag)
        elif not poppler_bin(staging):
            raise IOError("pdftoppm was not found inside the downloaded zip")
        try:
            shutil.rmtree(rel.dest)             # replaces an older copy of the same backend / release
        except FileNotFoundError:
            pass
        except PermissionError as e:
            raise PermissionError(f"{rel.dest} is in use — turn the model server off and try again") from e
        staging.replace(rel.dest)
        for z in zips:
            z.unlink(missing_ok=True)
        path = str(rel.dest / f"llama-server{EXE}") if rel.tool_id.startswith("llama-") else poppler_bin(rel.dest)
        with _lock:
            _jobs[rel.tool_id].update(status="done", stage="done", path=path, done=rel.total)
    except InterruptedError:
        shutil.rmtree(staging, ignore_errors=True)
        with _lock:
            _jobs[rel.tool_id].update(status="cancelled")
    except Exception as e:                                       # noqa: BLE001
        shutil.rmtree(staging, ignore_errors=True)
        with _lock:
            _jobs[rel.tool_id].update(status="error", error=f"{type(e).__name__}: {e}")
