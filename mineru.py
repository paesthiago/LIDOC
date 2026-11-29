"""MinerU2.5 / MinerU2.5-Pro two-step pipeline on llama-server.

Re-implements the protocol of opendatalab/mineru-vl-utils (used by MinerU 4):

  1. Layout: the page is resized to 1036×1036 and sent with "\\nLayout Detection:".
     The model answers with blocks
         <|box_start|>x1 y1 x2 y2<|box_end|><|ref_start|>type<|ref_end|>[<|rotate_…|>][txt_contd_tgt]
     in reading order, coordinates 0–1000 relative to the page.
  2. Recognition: each block is cropped from the full-resolution page (rotated with
     PIL rotate(angle) when the model reports rotate_right/down/left), and sent with
     the prompt for its type: "\\nTable Recognition:", "\\nFormula Recognition:" or
     "\\nText Recognition:". Tables come back as OTSL and are converted to HTML.

Pure functions (parse_layout, otsl_to_html, crop_block, assemble_markdown) have no
I/O and are unit-tested; run_page() does the requests.
"""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from PIL import Image

LAYOUT_SIZE = (1036, 1036)
LAYOUT_PROMPT = "\nLayout Detection:"
PROMPTS = {"table": "\nTable Recognition:", "equation": "\nFormula Recognition:"}
DEFAULT_PROMPT = "\nText Recognition:"

# Sampling, translated from mineru-vl-utils DEFAULT_SAMPLING_PARAMS to llama-server fields
_BASE = {"temperature": 0.0, "top_p": 0.01, "top_k": 1, "repeat_penalty": 1.0, "min_p": 0.0}
LAYOUT_SAMPLING = dict(_BASE)
TEXT_SAMPLING = dict(_BASE, presence_penalty=1.0, frequency_penalty=0.05, repeat_last_n=512)
TABLE_SAMPLING = dict(_BASE, presence_penalty=1.0, frequency_penalty=0.005)
LAYOUT_MAX_TOKENS = 4096
BLOCK_MAX_TOKENS = 4096

ANGLES = {"up": 0, "right": 90, "down": 180, "left": 270}
DROP_TYPES = {"header", "footer", "page_number"}             # page furniture: not part of the text
SKIP_TYPES = {"list", "equation_block", "image_block"}       # containers (their children are blocks)
FIGURE_TYPES = {"image", "chart"}                           # saved as cropped figures, not recognised
HEADING = {"doc_title": "#", "title": "##", "paragraph_title": "###"}
CODE_TYPES = {"code", "algorithm"}

# Accepts the full form (llama-server started with --special)
#   <|box_start|>082 026 474 038<|box_end|><|ref_start|>header<|ref_end|><|rotate_up|>
# and the form llama-server returns WITHOUT --special (special tokens stripped):
#   082 026 474 038header        ← rotation and continuation markers are lost in this form
_LAYOUT_RE = re.compile(
    r"(?:<\|box_start\|>)?[ \t]*(\d{1,4})\s+(\d{1,4})\s+(\d{1,4})\s+(\d{1,4})[ \t]*(?:<\|box_end\|>)?"
    r"[ \t]*(?:<\|ref_start\|>)?([a-z_]+)(?:<\|ref_end\|>)?"
    r"(?:<\|rotate_(up|right|down|left)\|>)?"
    r"(.*?)(?=<\|box_start\|>|\n[ \t]*\d{1,4}\s+\d{1,4}\s+\d{1,4}\s+\d{1,4}|$)", re.S)


@dataclass
class Block:
    type: str
    bbox: tuple                     # (x1, y1, x2, y2) in 0–1
    angle: int = 0
    merge_prev: bool = False
    content: Optional[str] = None
    figure: Optional[str] = None    # relative path of the saved crop (images/…)
    status: str = "ok"              # ok | partial | failed

    def as_dict(self) -> dict:
        return {"type": self.type, "bbox": [round(v, 4) for v in self.bbox], "angle": self.angle,
                "merge_prev": self.merge_prev, "status": self.status, "chars": len(self.content or "")}


# ── Layout ─────────────────────────────────────────────────────────────────────

def parse_layout(text: str) -> list[Block]:
    blocks = []
    for m in _LAYOUT_RE.finditer(text or ""):
        x1, y1, x2, y2 = (int(v) for v in m.group(1, 2, 3, 4))
        kind = m.group(5).lower()
        if kind == "inline_formula":
            continue
        if kind == "unknown":
            kind = "image"
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            continue
        angle = ANGLES.get(m.group(6) or "up", 0)
        merge = kind == "text" and "txt_contd_tgt" in (m.group(7) or "")
        blocks.append(Block(kind, (x1 / 1000, y1 / 1000, x2 / 1000, y2 / 1000), angle, merge))
    return blocks


def crop_block(page: Image.Image, block: Block, min_edge: int = 28, max_ratio: float = 50) -> Image.Image:
    w, h = page.size
    x1, y1, x2, y2 = block.bbox
    img = page.convert("RGB").crop((round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h)))
    if block.angle in (90, 180, 270):
        img = img.rotate(block.angle, expand=True)          # PIL: counter-clockwise, as mineru-vl-utils
    bw, bh = img.size
    if max(bw, bh) / max(1, min(bw, bh)) > max_ratio:      # pad extreme strips onto a white canvas
        size = (bw, math.ceil(bw / max_ratio)) if bw > bh else (math.ceil(bh / max_ratio), bh)
        canvas = Image.new("RGB", size, "white")
        canvas.paste(img, ((size[0] - bw) // 2, (size[1] - bh) // 2))
        img = canvas
    if min(img.size) < min_edge:
        s = min_edge / min(img.size)
        img = img.resize((max(min_edge, round(img.width * s)), max(min_edge, round(img.height * s))), Image.BICUBIC)
    return img


_CTRL_RE = re.compile(r"<\|[A-Za-z_][A-Za-z0-9_]*\|>")


def _clean_content(raw: str) -> str:
    """Drops chat/control tokens (<|im_end|>, <|content_end|>, …) but keeps OTSL cells (<fcel>, <nl>…)."""
    return _CTRL_RE.sub("", raw or "").strip()


def prompt_for(kind: str) -> str:
    return PROMPTS.get(kind, DEFAULT_PROMPT)


def sampling_for(kind: str) -> dict:
    return TABLE_SAMPLING if kind == "table" else TEXT_SAMPLING


# ── OTSL → HTML ────────────────────────────────────────────────────────────────

_OTSL_TOKENS = ("<nl>", "<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>")
_OTSL_SPLIT = re.compile("(" + "|".join(re.escape(t) for t in _OTSL_TOKENS) + ")")


def otsl_to_html(s: str) -> str:
    """Converts an OTSL table (<fcel> text, <ecel> empty, <lcel> merged left, <ucel> merged up,
    <xcel> merged both, <nl> new row) to an HTML table with rowspan/colspan."""
    s = (s or "").strip()
    if s.startswith("<table") and s.endswith("</table>"):
        return s
    if not any(t in s for t in _OTSL_TOKENS):
        return s
    rows: list[list[tuple[str, str]]] = [[]]
    tok, text = None, []
    for part in _OTSL_SPLIT.split(s):
        if part in _OTSL_TOKENS:
            if tok is not None:
                rows[-1].append((tok, "".join(text).strip()))
            tok, text = part, []
            if part == "<nl>":
                tok = None
                rows.append([])
        elif tok is not None:
            text.append(part)
    if tok is not None:
        rows[-1].append((tok, "".join(text).strip()))
    rows = [r for r in rows if r]
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    rows = [r + [("<ecel>", "")] * (ncols - len(r)) for r in rows]
    out = ["<table>"]
    for i, row in enumerate(rows):
        cells = []
        for j, (t, txt) in enumerate(row):
            if t not in ("<fcel>", "<ecel>"):
                continue                                           # covered by a span
            colspan = 1
            while j + colspan < ncols and rows[i][j + colspan][0] in ("<lcel>", "<xcel>"):
                colspan += 1
            rowspan = 1
            while i + rowspan < len(rows) and rows[i + rowspan][j][0] in ("<ucel>", "<xcel>"):
                rowspan += 1
            attrs = (f' rowspan="{rowspan}"' if rowspan > 1 else "") + (f' colspan="{colspan}"' if colspan > 1 else "")
            cells.append(f"<td{attrs}>{html.escape(txt, quote=False)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</table>")
    return "".join(out)


# ── Markdown assembly ──────────────────────────────────────────────────────────

def _clean_equation(s: str) -> str:
    s = (s or "").strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("$", "$")):
        if s.startswith(a) and s.endswith(b) and len(s) > len(a) + len(b):
            s = s[len(a):-len(b)].strip()
            break
    return s


def assemble_markdown(blocks: list[Block]) -> str:
    parts: list[str] = []
    prev: Optional[Block] = None
    for b in blocks:
        if b.type in DROP_TYPES or b.type in SKIP_TYPES:
            continue
        c = (b.content or "").strip()
        if b.type in FIGURE_TYPES:
            if b.figure:
                parts.append(f"![{b.type}]({b.figure})")
            prev = b
            continue
        if not c:
            continue
        if b.type in HEADING:
            parts.append(f"{HEADING[b.type]} {' '.join(c.split())}")
        elif b.type == "table":
            parts.append(otsl_to_html(c))
        elif b.type == "equation":
            parts.append(f"$$\n{_clean_equation(c)}\n$$")
        elif b.type == "formula_number" and parts and parts[-1].endswith("\n$$"):
            parts[-1] = parts[-1][:-3] + f" \\tag{{{c.strip('()')}}}\n$$"
        elif b.type in CODE_TYPES:
            parts.append(f"```\n{c}\n```")
        elif b.merge_prev and prev is not None and prev.type == "text" and parts:
            joiner = "" if parts[-1].endswith("-") else " "
            parts[-1] = (parts[-1][:-1] if joiner == "" else parts[-1]) + joiner + c
        else:
            parts.append(c)
        prev = b
    return "\n\n".join(parts)


# ── Requests ───────────────────────────────────────────────────────────────────

Request = Callable[..., Awaitable[tuple[str, dict]]]   # (image, prompt, sampling, max_tokens) → (text, stats)


@dataclass
class PageResult:
    text: str
    blocks: list[Block]
    stats: dict = field(default_factory=dict)
    status: str = "ok"
    warning: str = ""


async def run_page(page: Image.Image, request: Request,
                   save_figure: Optional[Callable[[Image.Image, int], str]] = None,
                   stop: Optional[Callable[[], bool]] = None) -> PageResult:
    """Layout detection, then one recognition request per block (in reading order)."""
    totals = {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "processing_time_sec": 0.0,
              "requests": 0}
    log: list[dict] = []

    def add(st: dict, what: str, outcome: str) -> None:
        for k in ("total_tokens", "prompt_tokens", "completion_tokens"):
            totals[k] += int(st.get(k) or 0)
        totals["processing_time_sec"] += float(st.get("processing_time_sec") or 0)
        totals["requests"] += 1
        log.append({"step": what, "finish_reason": st.get("finish_reason"), "outcome": outcome,
                    "completion_tokens": st.get("completion_tokens", 0)})

    # 1. Layout (one retry with a little temperature if nothing parseable comes back)
    layout_img = page.convert("RGB").resize(LAYOUT_SIZE, Image.BICUBIC)
    blocks: list[Block] = []
    for attempt, temp in enumerate((0.0, 0.1)):
        raw, st = await request(layout_img, LAYOUT_PROMPT, dict(LAYOUT_SAMPLING, temperature=temp), LAYOUT_MAX_TOKENS)
        blocks = parse_layout(raw)
        add(st, "layout", f"{len(blocks)} blocks" if blocks else "no blocks")
        if blocks:
            break
    warning = ""
    if not blocks:  # fall back to reading the whole page as one text block
        blocks = [Block("text", (0.0, 0.0, 1.0, 1.0))]
        warning = "Layout detection returned no blocks; the page was read as a single text block."

    # 2. Recognition per block
    for i, b in enumerate(blocks):
        if stop and stop():
            raise InterruptedError("Stopped by user.")
        if b.type in DROP_TYPES or b.type in SKIP_TYPES:
            continue
        if b.type in FIGURE_TYPES:
            if save_figure:
                b.figure = save_figure(crop_block(page, b), i)
            continue
        crop = crop_block(page, b)
        samp = sampling_for(b.type)
        raw, st = await request(crop, prompt_for(b.type), samp, BLOCK_MAX_TOKENS)
        if st.get("finish_reason") == "length":          # truncated/looping: one retry, stronger penalty
            add(st, f"{b.type}#{i}", "retry: truncated")
            raw, st = await request(crop, prompt_for(b.type),
                                    dict(samp, temperature=0.2, frequency_penalty=0.3), BLOCK_MAX_TOKENS)
            b.status = "partial" if st.get("finish_reason") == "length" else "ok"
        b.content = _clean_content(raw)
        add(st, f"{b.type}#{i}", b.status)

    status = "partial" if any(b.status != "ok" for b in blocks) or warning else "ok"
    if any(b.status == "partial" for b in blocks):
        warning = (warning + " " if warning else "") + "Some blocks were truncated (max tokens) — see the attempt log."
    totals["blocks"] = [b.as_dict() for b in blocks]
    totals["attempt_log"] = log
    # "attempts" = 1 + real retries (not the number of requests: MinerU makes one per block)
    retries = sum(1 for e in log if str(e["outcome"]).startswith("retry")) + \
        max(0, sum(1 for e in log if e["step"] == "layout") - 1)
    totals["attempts"] = 1 + retries
    return PageResult(assemble_markdown(blocks), blocks, totals, status, warning)
