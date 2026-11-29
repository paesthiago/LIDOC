"""Reading, searching, comparing and exporting OCR runs (no UI code here).

A *run* is an output folder written by worker.py:
    <pdf folder>/Markdown_Outputs_<timestamp>/
        run_config.json   settings used
        run_log.jsonl     one JSON record per finished page (text, status, stats …)
        <doc>.md          assembled Markdown per PDF
        images/           cropped figures
        corrections/      human-corrected page texts (written by the Review screen)

Because the worker appends to run_log.jsonl as pages finish, the same code
serves the live view of a running batch and the history of past batches.
"""
from __future__ import annotations

import base64
import difflib
import html
import io
import json
import os
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

CORRECTIONS_DIR = "corrections"


# ── Run model ──────────────────────────────────────────────────────────────────

@dataclass
class PageRecord:
    file: str
    page: int
    status: str                      # ok | partial | failed
    text: str
    stats: dict = field(default_factory=dict)
    corrected: Optional[str] = None  # human correction, if any

    @property
    def final_text(self) -> str:
        return self.corrected if self.corrected is not None else self.text

    @property
    def is_problem(self) -> bool:
        s = self.stats
        return (self.status != "ok" or int(s.get("attempts", 1) or 1) > 1
                or bool(s.get("rotation_applied")) or bool(s.get("warning")))


@dataclass
class Run:
    path: Path
    config: dict
    pages: list[PageRecord]

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def source_dir(self) -> Path:
        """Folder with the original PDFs (the run folder is created inside it)."""
        return self.path.parent

    @property
    def started(self) -> Optional[datetime]:
        try:
            return datetime.fromisoformat(self.config.get("started_at", ""))
        except ValueError:
            return None

    @property
    def files(self) -> list[str]:
        listed = list(self.config.get("files") or [])
        seen = {p.file for p in self.pages}
        return listed + sorted(seen - set(listed))

    def doc_pages(self, file: str) -> list[PageRecord]:
        return sorted((p for p in self.pages if p.file == file), key=lambda p: p.page)

    def get(self, file: str, page: int) -> Optional[PageRecord]:
        return next((p for p in self.pages if p.file == file and p.page == page), None)

    def summary(self) -> dict:
        n = len(self.pages)
        wall = [float(p.stats.get("wall_time_sec") or p.stats.get("processing_time_sec") or 0) for p in self.pages]
        inf = [float(p.stats.get("processing_time_sec") or 0) for p in self.pages]
        settings = self.config.get("settings") or {}
        return {
            "pages": n,
            "files": len(self.files),
            "ok": sum(p.status == "ok" for p in self.pages),
            "partial": sum(p.status == "partial" for p in self.pages),
            "failed": sum(p.status == "failed" for p in self.pages),
            "corrected": sum(p.corrected is not None for p in self.pages),
            "tokens": sum(int(p.stats.get("total_tokens") or 0) for p in self.pages),
            "sec_per_page": (sum(inf) / n) if n else 0.0,
            "wall_sec_per_page": (sum(wall) / n) if n else 0.0,
            "model": self.config.get("model", "?"),
            "engine": self.config.get("engine_label") or "olmOCR 2",
            "anchoring": bool(self.config.get("use_anchoring")),
            "seed": settings.get("seed"),
            "image_format": self.config.get("image_format"),
            "machine": settings.get("machine", ""),
        }


def _safe_stem(name: str) -> str:
    return re.sub(r"[^\w\-.]", "_", Path(name).stem) or "doc"


def _correction_path(run_dir: Path, file: str, page: int) -> Path:
    return run_dir / CORRECTIONS_DIR / _safe_stem(file) / f"page_{page:04d}.md"


def load_run(run_dir: Path | str) -> Run:
    """Loads a run folder. Tolerates a partially written last line (live runs)."""
    run_dir = Path(run_dir)
    try:
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        config = {}
    records: dict[tuple, PageRecord] = {}
    log = run_dir / "run_log.jsonl"
    if log.exists():
        with open(log, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue  # line still being written
                key = (r.get("file", "?"), int(r.get("page", 0)))
                stats = {k: v for k, v in r.items() if k not in ("file", "page", "status", "text")}
                records[key] = PageRecord(key[0], key[1], r.get("status", "ok"), r.get("text") or "", stats)
    for rec in records.values():
        cp = _correction_path(run_dir, rec.file, rec.page)
        if cp.exists():
            rec.corrected = cp.read_text(encoding="utf-8")
    pages = sorted(records.values(), key=lambda p: (p.file, p.page))
    return Run(run_dir, config, pages)


def find_runs(roots: Iterable[Path | str], max_depth: int = 3) -> list[Path]:
    """Finds run folders (containing run_config.json) under the given roots, newest first."""
    found: dict[str, Path] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            if (d / "run_config.json").exists():
                found[os.path.normcase(str(d))] = d
                continue
            if depth >= max_depth:
                continue
            try:
                for e in os.scandir(d):
                    if e.is_dir(follow_symlinks=False) and not e.name.startswith((".", "__")) \
                            and e.name not in ("images", CORRECTIONS_DIR):
                        stack.append((Path(e.path), depth + 1))
            except OSError:
                continue
    return sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)


# ── Corrections ────────────────────────────────────────────────────────────────

def save_correction(run_dir: Path | str, file: str, page: int, text: str) -> Path:
    p = _correction_path(Path(run_dir), file, page)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def delete_correction(run_dir: Path | str, file: str, page: int) -> None:
    p = _correction_path(Path(run_dir), file, page)
    if p.exists():
        p.unlink()


# ── Export ─────────────────────────────────────────────────────────────────────

def doc_markdown(run: Run, file: str, corrected: bool = True) -> str:
    """Assembles a document's Markdown (with human corrections applied by default)."""
    parts = []
    for p in run.doc_pages(file):
        text = p.final_text if corrected else p.text
        if p.status == "failed" and not text:
            text = f"> ⚠️ *Page could not be processed — {p.stats.get('error') or ''}*"
        parts.append(f"## Page {p.page}\n\n{text}\n\n---\n\n")
    return "".join(parts)


def zip_run(run: Run) -> bytes:
    """Whole run as a .zip: original + corrected Markdown, figures, logs, corrections."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in run.files:
            stem = Path(f).stem
            z.writestr(f"{stem}.md", doc_markdown(run, f, corrected=False))
            if any(p.corrected is not None for p in run.doc_pages(f)):
                z.writestr(f"{stem}.corrected.md", doc_markdown(run, f, corrected=True))
        for sub in ("images", CORRECTIONS_DIR):
            base = run.path / sub
            if base.is_dir():
                for fp in base.rglob("*"):
                    if fp.is_file():
                        z.write(fp, f"{sub}/{fp.relative_to(base).as_posix()}")
        for name in ("run_config.json", "run_log.jsonl"):
            if (run.path / name).exists():
                z.write(run.path / name, name)
    return buf.getvalue()


# ── Display helpers ────────────────────────────────────────────────────────────

_ALLOWED_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "colgroup", "col",
                 "br", "sub", "sup", "b", "i", "u", "strong", "em", "s", "p", "ul", "ol", "li", "hr",
                 "h1", "h2", "h3", "h4", "h5", "h6", "pre", "code", "blockquote", "mark"}
_TAG_RE = re.compile(r"<(/?)([a-zA-Z][a-zA-Z0-9]*)([^<>]*)>")
_SPAN_RE = re.compile(r'\b(colspan|rowspan)\s*=\s*["\']?(\d{1,3})')


def sanitize_html(text: str) -> str:
    """Keeps only harmless formatting/table tags (no attributes except col/rowspan).

    olmOCR outputs HTML tables, so Markdown must be rendered with raw HTML
    enabled; text coming from a document must not be able to inject scripts,
    event handlers (<img onerror=…>), iframes or styles. Other tags are shown
    as literal text.
    """
    def repl(m: re.Match) -> str:
        closing, tag, attrs = m.group(1), m.group(2).lower(), m.group(3)
        if tag not in _ALLOWED_TAGS:
            return html.escape(m.group(0))
        if closing:
            return f"</{tag}>"
        keep = "".join(f' {k.lower()}="{v}"' for k, v in _SPAN_RE.findall(attrs))
        return f"<{tag}{keep}>"
    return _TAG_RE.sub(repl, text)


_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def inline_images(text: str, run_dir: Path, max_bytes: int = 4_000_000) -> str:
    """Replaces local figure links (images/x.png) with embedded data URIs so they
    display inside the app (the browser cannot open files from the run folder)."""
    def repl(m: re.Match) -> str:
        alt, src = m.group(1), m.group(2)
        if src.startswith(("data:", "http://", "https://")):
            return m.group(0)
        fp = (run_dir / src).resolve()
        try:
            fp.relative_to(run_dir.resolve())       # never read outside the run folder
            data = fp.read_bytes()
        except (ValueError, OSError):
            return f"*[{alt or 'figure'}]*"
        if len(data) > max_bytes:
            return f"*[{alt or 'figure'} — {fp.name}]*"
        mime = "image/png" if fp.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(data).decode()
        return f'<img src="data:{mime};base64,{b64}" alt="{html.escape(alt)}" style="max-width:100%">'
    return _MD_IMG_RE.sub(repl, text)


def render_markdown_safe(text: str, run_dir: Path) -> str:
    """Sanitize first, then embed figures (the <img> tags we add are trusted)."""
    return inline_images(sanitize_html(text), run_dir)


# ── Search ─────────────────────────────────────────────────────────────────────

def _fold(s: str) -> str:
    """Case- and accent-insensitive form ("Ação" → "acao"), same length as input."""
    out = []
    for ch in s:
        d = unicodedata.normalize("NFD", ch)
        base = "".join(c for c in d if not unicodedata.combining(c)) or ch
        out.append(base[0].casefold() if base else ch)
    return "".join(out)


_TAG_ANY_RE = re.compile(r"<[^<>]+>")
_MD_ESCAPE = {c: f"&#{ord(c)};" for c in "\\`*_{}[]()#+-.!|>~"}


def plain_text(text: str) -> str:
    """Readable text for search/snippets: figures → their description, HTML tags and
    Markdown heading/emphasis marks removed, whitespace collapsed."""
    t = _MD_IMG_RE.sub(lambda m: f" [{m.group(1) or 'figura'}] ", text)
    t = _TAG_ANY_RE.sub(" ", t)
    t = html.unescape(t)
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)          # headings
    t = re.sub(r"(\*\*|__|\*|`)", "", t)                  # emphasis / code marks
    t = re.sub(r"[ \t]*\n[ \t]*", "\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def _escape_snippet(s: str) -> str:
    """HTML-escape + neutralise Markdown syntax (snippets are shown with st.markdown)."""
    return "".join(_MD_ESCAPE.get(c, c) for c in html.escape(s, quote=False))


@dataclass
class Hit:
    run: Path
    file: str
    page: int
    score: int
    snippet_html: str


def search(runs: Iterable[Run], query: str, max_hits: int = 200, context: int = 70) -> list[Hit]:
    """All query words must appear on the page (accent/case-insensitive).
    "quoted phrases" are matched as a whole. Ranked by number of occurrences."""
    raw = [phrase or word for phrase, word in re.findall(r'"([^"]+)"|(\S+)', query)]
    terms = [_fold(t) for t in raw if t.strip()]
    if not terms:
        return []
    hits: list[Hit] = []
    for run in runs:
        for p in run.pages:
            text = plain_text(p.final_text)
            folded = _fold(text)
            if not all(t in folded for t in terms):
                continue
            positions = sorted((m.start(), m.start() + len(t)) for t in terms
                               for m in re.finditer(re.escape(t), folded))
            score = len(positions)
            first = positions[0][0]
            a, b = max(0, first - context), min(len(text), first + context * 2)
            spans = [(s - a, e - a) for s, e in positions if s >= a and e <= b]
            snippet, last = [], 0
            seg = text[a:b]
            for s, e in spans:
                if s < last:
                    continue
                snippet.append(_escape_snippet(seg[last:s]))
                snippet.append(f"<mark>{_escape_snippet(seg[s:e])}</mark>")
                last = e
            snippet.append(_escape_snippet(seg[last:]))
            snip = ("…" if a > 0 else "") + "".join(snippet).replace("\n", " ") + ("…" if b < len(text) else "")
            hits.append(Hit(run.path, p.file, p.page, score, snip))
    hits.sort(key=lambda h: -h.score)
    return hits[:max_hits]


# ── Compare ────────────────────────────────────────────────────────────────────

def similarity(a: str, b: str, cap: int = 15000) -> float:
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a[:cap], b[:cap]).ratio()


def compare_runs(a: Run, b: Run) -> list[dict]:
    """Per-page comparison of two runs over the pages they share (lowest similarity first)."""
    rows = []
    for pa in a.pages:
        pb = b.get(pa.file, pa.page)
        if pb is None:
            continue
        rows.append({
            "file": pa.file, "page": pa.page,
            "similarity": round(similarity(pa.final_text, pb.final_text) * 100, 1),
            "status_a": pa.status, "status_b": pb.status,
            "chars_a": len(pa.final_text), "chars_b": len(pb.final_text),
            "sec_a": float(pa.stats.get("processing_time_sec") or 0),
            "sec_b": float(pb.stats.get("processing_time_sec") or 0),
        })
    rows.sort(key=lambda r: r["similarity"])
    return rows


def diff_html(a: str, b: str) -> tuple[str, str]:
    """Word-level diff: returns (a_html, b_html) with removed/added words highlighted."""
    wa, wb = re.findall(r"\S+|\s+", a), re.findall(r"\S+|\s+", b)
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    oa, ob = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        ta, tb = html.escape("".join(wa[i1:i2])), html.escape("".join(wb[j1:j2]))
        if op == "equal":
            oa.append(ta)
            ob.append(tb)
        else:
            if ta:
                oa.append(f"<del>{ta}</del>")
            if tb:
                ob.append(f"<ins>{tb}</ins>")
    return "".join(oa), "".join(ob)


# ── PDF inspection (for the file table) ────────────────────────────────────────

def pdf_info(path: Path | str, sample_pages: int = 3) -> dict:
    """Pages, size and kind: "digital" (has a text layer), "scanned" (image only)
    or "mixed". Only the first `sample_pages` pages are inspected."""
    path = Path(path)
    info = {"pages": 0, "size_mb": round(path.stat().st_size / 1_048_576, 2), "kind": "?", "error": ""}
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        info["pages"] = len(reader.pages)
        with_text = 0
        n = min(sample_pages, info["pages"])
        for i in range(n):
            try:
                if len((reader.pages[i].extract_text() or "").strip()) >= 30:
                    with_text += 1
            except Exception:
                pass
        info["kind"] = "digital" if n and with_text == n else ("scanned" if with_text == 0 else "mixed")
    except Exception as e:
        info["error"] = str(e)[:120]
    return info


def estimate_seconds(pages: int, recent: Optional[Run], slots: int) -> Optional[float]:
    """Rough batch duration from a previous run's average wall time per page."""
    if not recent or not recent.pages or pages <= 0:
        return None
    s = recent.summary()["wall_sec_per_page"]
    return pages * s / max(1, slots) if s > 0 else None
