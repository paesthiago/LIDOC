"""Model catalog: project links, discovery of the latest GGUF release on Hugging Face,
and resumable background downloads into <program folder>/models/<repo>/.

"Latest" is decided from the version in the repository NAME, not from Hugging Face's
lastModified date (a README edit makes an older repo look newer: e.g. MinerU2.5-Pro-2604
was modified after 2605, PaddleOCR-VL-1.5 after 1.6).

Network use: only when the user clicks "check" / "download"; requests go to
huggingface.co (or HF_ENDPOINT, e.g. a mirror). No document is ever sent.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from paths import PROJECT_DIR

HF = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
USER_AGENT = "LIDOC-desktop/1.0"
MODELS_DIR = Path(os.getenv("LIDOC_MODELS_DIR") or os.getenv("OLMOCR_MODELS_DIR") or (PROJECT_DIR / "models"))


@dataclass(frozen=True)
class CatalogEntry:
    engine_id: str
    label: str
    sources: tuple                  # ((author, search), …) for the Hugging Face API
    name_re: str                    # regex on the lowercase repo name; groups → version key
    model_prefs: tuple              # preferred quantizations, best first
    mmproj_prefs: tuple
    links: tuple                    # ((label, url), …) project pages
    fallback: tuple = ()            # (repo,) used if the API is unreachable
    variants: dict = field(default_factory=dict)   # variant name → rank (higher = preferred)
    variant_group: int = -1         # index of the regex group holding the variant (pro/flash)


CATALOG: dict[str, CatalogEntry] = {
    "olmocr": CatalogEntry(
        "olmocr", "olmOCR 2", (("lmstudio-community", "olmOCR"),),
        r"^olmocr-(\d+)-\d+b-(\d{4})-gguf$", ("Q4_K_M", "Q6_K", "Q8_0"), ("F16", "Q8_0"),
        (("GitHub · allenai/olmocr", "https://github.com/allenai/olmocr"),
         ("Hugging Face · allenai/olmOCR-2-7B-1025", "https://huggingface.co/allenai/olmOCR-2-7B-1025")),
        fallback=("lmstudio-community/olmOCR-2-7B-1025-GGUF",)),
    "mineru": CatalogEntry(
        "mineru", "MinerU2.5 / 2.5-Pro", (("mradermacher", "MinerU2.5"), ("mradermacher", "MinerU")),
        r"^mineru(\d+(?:\.\d+)?)-(pro|flash)?-?(\d{4})?-?[\d.]+b-gguf$", ("Q8_0", "Q6_K", "Q4_K_M"),
        ("Q8_0", "f16"),
        (("GitHub · opendatalab/MinerU", "https://github.com/opendatalab/MinerU"),
         ("Hugging Face · opendatalab", "https://huggingface.co/opendatalab"),
         ("mineru-vl-utils (protocolo)", "https://github.com/opendatalab/mineru-vl-utils")),
        fallback=("mradermacher/MinerU2.5-Pro-2605-1.2B-GGUF",),
        variants={"pro": 2, "": 1, "flash": 0}, variant_group=1),
    "paddleocr_vl": CatalogEntry(
        "paddleocr_vl", "PaddleOCR-VL", (("PaddlePaddle", "PaddleOCR-VL"),),
        r"^paddleocr-vl(?:-(\d+(?:\.\d+)?))?-gguf$", ("Q8_0", "Q6_K", "Q4_K_M", "BF16", "F16"), ("F16", "Q8_0"),
        (("GitHub · PaddlePaddle/PaddleOCR", "https://github.com/PaddlePaddle/PaddleOCR"),
         ("Hugging Face · PaddlePaddle", "https://huggingface.co/PaddlePaddle"),
         ("Documentação PaddleOCR-VL", "https://www.paddleocr.ai/")),
        fallback=("PaddlePaddle/PaddleOCR-VL-1.6-GGUF",)),
    "glm_ocr": CatalogEntry(
        "glm_ocr", "GLM-OCR", (("ggml-org", "GLM-OCR"),),
        r"^glm-ocr(?:-v?(\d+(?:\.\d+)?))?-gguf$", ("Q8_0", "Q6_K", "Q4_K_M", "F16"), ("Q8_0", "F16"),
        (("GitHub · zai-org/GLM-OCR", "https://github.com/zai-org/GLM-OCR"),
         ("Hugging Face · zai-org/GLM-OCR", "https://huggingface.co/zai-org/GLM-OCR"),
         ("GGUF oficial · ggml-org", "https://huggingface.co/ggml-org/GLM-OCR-GGUF")),
        fallback=("ggml-org/GLM-OCR-GGUF",)),
}


# ── Hugging Face API ───────────────────────────────────────────────────────────

def _get_json(url: str, timeout: float = 20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _version_key(entry: CatalogEntry, repo: str) -> Optional[tuple]:
    m = re.match(entry.name_re, repo.split("/")[-1].lower())
    if not m:
        return None
    key = []
    for i, g in enumerate(m.groups()):
        if i == entry.variant_group:
            key.append(entry.variants.get(g or "", 0))          # e.g. Pro > base > Flash
        else:
            key.append(tuple(int(x) for x in g.split(".")) if g else ())   # "2.5" → (2, 5); missing → ()
    return tuple(key)


def list_repos(entry: CatalogEntry) -> list[str]:
    """Candidate GGUF repos for an engine, newest version first."""
    found: dict[str, tuple] = {}
    for author, search in entry.sources:
        q = urllib.parse.urlencode({"author": author, "search": search, "limit": 50})
        for item in _get_json(f"{HF}/api/models?{q}"):
            rid = item.get("id") or item.get("modelId") or ""
            if "-i1-" in rid.lower():          # imatrix duplicates usually ship without mmproj
                continue
            key = _version_key(entry, rid)
            if key is not None:
                found[rid] = key
    return sorted(found, key=lambda r: found[r], reverse=True)


@dataclass
class RepoFiles:
    repo: str
    models: list            # [(filename, size_bytes)], preferred first
    mmprojs: list
    original: str = ""      # base model repo (link)

    @property
    def ok(self) -> bool:
        return bool(self.models and self.mmprojs)


def _rank(name: str, prefs: tuple) -> tuple:
    up = name.upper()
    for i, p in enumerate(prefs):
        if p.upper() in up:
            return (i, len(name))
    return (len(prefs), len(name))


def repo_files(entry: CatalogEntry, repo: str) -> RepoFiles:
    tree = _get_json(f"{HF}/api/models/{repo}/tree/main")
    ggufs = [(f["path"], int(f.get("size") or (f.get("lfs") or {}).get("size") or 0))
             for f in tree if str(f.get("path", "")).lower().endswith(".gguf") and "/" not in f["path"]]
    models = sorted([g for g in ggufs if "mmproj" not in g[0].lower()], key=lambda g: _rank(g[0], entry.model_prefs))
    projs = sorted([g for g in ggufs if "mmproj" in g[0].lower()], key=lambda g: _rank(g[0], entry.mmproj_prefs))
    name = repo.split("/")[-1]
    original = re.sub(r"(?i)-gguf$", "", name)
    return RepoFiles(repo, models, projs, original)


def find_latest(entry_id: str) -> tuple[list[RepoFiles], str]:
    """Returns (candidate repos with files — best first, error message)."""
    entry = CATALOG[entry_id]
    error, used_fallback = "", False
    try:
        repos = list_repos(entry)
    except Exception as e:                     # offline / blocked: try the known repo
        repos, error, used_fallback = list(entry.fallback), f"{type(e).__name__}: {e}", True
    out = []
    for repo in repos[:4]:
        try:
            rf = repo_files(entry, repo)
            if rf.ok:
                out.append(rf)
        except Exception as e:
            error = error or f"{type(e).__name__}: {e}"
    if out:   # keep the warning when the list may be stale (fallback repo, API unreachable)
        return out, error if used_fallback else ""
    return out, error or "no GGUF repository with model + mmproj found"


# ── Downloads (background, resumable) ─────────────────────────────────────────

_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def dest_dir(repo: str) -> Path:
    return MODELS_DIR / repo.split("/")[-1]


def installed(repo: str, filename: str, size: int) -> bool:
    p = dest_dir(repo) / filename
    return p.is_file() and (not size or p.stat().st_size == size)


def job(entry_id: str) -> Optional[dict]:
    with _lock:
        j = _jobs.get(entry_id)
        return dict(j) if j else None


def cancel(entry_id: str) -> None:
    with _lock:
        if entry_id in _jobs:
            _jobs[entry_id]["cancel"] = True


def start_download(entry_id: str, repo: str, files: list[tuple[str, int]]) -> None:
    """Downloads files (filename, size) of a repo in a background thread."""
    total = sum(s for _, s in files)
    target = dest_dir(repo)
    target.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target).free
    with _lock:
        if _jobs.get(entry_id, {}).get("status") == "running":
            return
        _jobs[entry_id] = {"status": "running", "repo": repo, "done": 0, "total": total, "file": "",
                           "error": "", "paths": [], "cancel": False, "started": time.time(), "speed": 0.0}
    if total and free < total * 1.05:
        with _lock:
            _jobs[entry_id].update(status="error", error=f"not enough disk space ({free / 1e9:.1f} GB free, "
                                                         f"{total / 1e9:.1f} GB needed)")
        return
    threading.Thread(target=_run, args=(entry_id, repo, files), daemon=True, name=f"dl-{entry_id}").start()


def _run(entry_id: str, repo: str, files: list[tuple[str, int]]) -> None:
    done_before = 0
    paths: list[str] = []
    try:
        for name, size in files:
            final = dest_dir(repo) / name
            if final.is_file() and (not size or final.stat().st_size == size):
                done_before += size or final.stat().st_size
                paths.append(str(final))
                with _lock:
                    _jobs[entry_id].update(done=done_before)
                continue
            part = final.with_suffix(final.suffix + ".part")
            have = part.stat().st_size if part.exists() else 0
            url = f"{HF}/{repo}/resolve/main/{urllib.parse.quote(name)}"
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"            # resume an interrupted download
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                if r.status != 206:
                    have = 0
                t0, got0 = time.time(), have
                while True:
                    with _lock:
                        if _jobs[entry_id]["cancel"]:
                            raise InterruptedError("cancelled")
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    have += len(chunk)
                    el = max(time.time() - t0, 1e-3)
                    with _lock:
                        _jobs[entry_id].update(done=done_before + have, file=name, speed=(have - got0) / el)
            if size and have != size:
                raise IOError(f"{name}: got {have} of {size} bytes")
            part.replace(final)
            done_before += have
            paths.append(str(final))
        with _lock:
            _jobs[entry_id].update(status="done", paths=paths, done=done_before)
    except InterruptedError:
        with _lock:
            _jobs[entry_id].update(status="cancelled")
    except Exception as e:                                       # noqa: BLE001
        with _lock:
            _jobs[entry_id].update(status="error", error=f"{type(e).__name__}: {e}")
