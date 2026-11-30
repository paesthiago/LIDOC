"""OCR model "engines": everything that differs between OCR models served by llama-server.

Each engine defines how to recognise its GGUF files, how to prepare page images,
which prompt(s) and sampling to use, extra llama-server flags, and how to turn
the raw model output into Markdown.

    olmocr        olmOCR 2 (allenai)            1 request/page, YAML front matter, rotation
    mineru        MinerU2.5 / MinerU2.5-Pro      2 steps: layout detection → per-block recognition
                  (the model behind MinerU 4)
    paddleocr_vl  PaddleOCR-VL-1.6 (Baidu)       1 request/page, prompt "OCR:"
    glm_ocr       GLM-OCR (Z.ai)                 1 request/page, prompt "Text Recognition:"

PaddleOCR-VL and GLM-OCR are element-level recognisers: their official pipelines
first find regions with PP-DocLayout (a PaddlePaddle model llama.cpp cannot run).
Here they read whole pages — text is good, complex tables are weaker than in their
own pipelines. MinerU2.5 detects the layout itself, so its full pipeline runs here.

Sources: allenai/olmocr pipeline.py; opendatalab/mineru-vl-utils (prompts, sampling,
1036×1036 layout input, 0–1000 boxes, OTSL tables); PaddlePaddle/PaddleOCR-VL-1.6-GGUF
model card (prompts, --temp 0, image_max_pixels 1003520); zai-org/GLM-OCR model card and
llama.cpp discussion #19721 / issue #31298 (prompt, flash-attn off, chat template).
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

OLMOCR_PROMPT = (
    "Attached is one page of a document that you must process. "
    "Just return the plain text representation of this document as if you were reading it naturally. "
    "Convert equations to LateX and tables to HTML.\n"
    "If there are any figures or charts, label them with the following markdown syntax "
    "![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
    "Return your output as markdown, with a front matter section on top specifying values "
    "for the primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters."
)

# Pass-through chat template for completion-style OCR GGUFs that ship without one
# (e.g. Ollama's GLM-OCR conversion → template-token repetition loops; llama.cpp #31298).
PASSTHROUGH_TEMPLATE = "{% for message in messages %}{{ message.content }}{% endfor %}"


# ── Image sizing ───────────────────────────────────────────────────────────────

def resize_longest(image: Image.Image, target: int) -> Image.Image:
    w, h = image.size
    if max(w, h) == target:
        return image
    s = target / max(w, h)
    return image.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)


def resize_max_pixels(image: Image.Image, max_pixels: int, multiple: int = 28) -> Image.Image:
    """Downscales (never upscales) to at most `max_pixels`, sides rounded to `multiple`
    (Qwen2-VL-style patch merging), keeping the aspect ratio."""
    w, h = image.size
    s = min(1.0, math.sqrt(max_pixels / float(w * h)))
    nw = max(multiple, int(w * s) // multiple * multiple)
    nh = max(multiple, int(h * s) // multiple * multiple)
    return image if (nw, nh) == (w, h) else image.resize((nw, nh), Image.LANCZOS)


_SPECIAL_RE = re.compile(r"<\|[A-Za-z_][A-Za-z0-9_]*\|>")


def strip_special(text: str) -> str:
    """Removes leftover chat/control tokens such as <|im_end|>, <|endoftext|>, <|content_end|>."""
    return _SPECIAL_RE.sub("", text or "")


def strip_fences(text: str) -> str:
    t = re.sub(r"^\s*```[a-zA-Z]*\s*\n", "", strip_special(text))
    return re.sub(r"\n?```\s*$", "", t).strip()


# ── Engine definition ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Engine:
    id: str
    label: str
    hints: tuple                      # lowercase substrings that identify the GGUF files
    kind: str                         # "page" (1 request/page) or "two_step" (layout + blocks)
    default_prompt: str
    render_longest: int               # px of the page render (crops come from this image)
    resize: Callable[[Image.Image], Image.Image]
    parse: str = "plain"              # "olmocr_yaml" | "plain"
    supports_rotation: bool = False   # model reports page rotation (olmOCR front matter)
    figure_markup: bool = False       # model emits ![alt](page_x_y_w_h.png)
    first_temperature: Optional[float] = None   # overrides the first retry temperature
    sampling: dict = field(default_factory=dict)  # extra request fields (llama-server names)
    flash_attention: Optional[bool] = None       # None = keep the user setting
    needs_chat_template: bool = False            # add pass-through template if GGUF has none
    server_flags: tuple = ()                     # extra llama-server flags
    description: dict = field(default_factory=dict)  # {"pt": …, "en": …}
    prompt_editable: bool = True
    # Message order: prompt text before the image. olmOCR 2 is trained and served this way
    # (allenai/olmocr pipeline.py; the olmOCR 2 report standardized on "text first").
    text_first: bool = False

    def first_temp(self, schedule: tuple) -> list:
        temps = list(schedule) or [0.1]
        if self.first_temperature is not None:
            temps[0] = self.first_temperature
        return temps


ENGINES: dict[str, Engine] = {
    "olmocr": Engine(
        id="olmocr", label="olmOCR 2", hints=("olmocr",), kind="page",
        default_prompt=OLMOCR_PROMPT, render_longest=1288,
        resize=lambda im: resize_longest(im, 1288),
        parse="olmocr_yaml", supports_rotation=True, figure_markup=True, text_first=True,
        description={
            "pt": "Uma requisição por página. Markdown com tabelas em HTML e fórmulas em LaTeX; corrige páginas "
                  "giradas; marca figuras. Modelo de 7B (mais lento, mais VRAM).",
            "en": "One request per page. Markdown with HTML tables and LaTeX; fixes rotated pages; marks figures. "
                  "7B model (slower, more VRAM)."},
    ),
    "mineru": Engine(
        id="mineru", label="MinerU2.5 / 2.5-Pro", hints=("mineru",), kind="two_step",
        default_prompt="\nLayout Detection:", render_longest=2000,
        resize=lambda im: im.resize((1036, 1036), Image.BICUBIC),     # layout input, as in mineru-vl-utils
        first_temperature=0.0, prompt_editable=False,
        sampling={"top_p": 0.01, "top_k": 1, "repeat_penalty": 1.0, "min_p": 0.0},
        # llama-server strips special tokens from the output by default; MinerU's layout
        # (<|box_start|>, <|rotate_left|>, txt_contd), and OTSL table cells are special tokens.
        server_flags=("--special",),
        description={
            "pt": "Duas etapas, como no MinerU 4: detecta o layout da página e reconhece cada bloco com o prompt "
                  "do seu tipo (texto, título, tabela→HTML, fórmula→LaTeX, código). Descarta cabeçalhos, rodapés "
                  "e números de página; recorta figuras. Modelo de 1,2B (rápido).",
            "en": "Two steps, as in MinerU 4: detects the page layout, then recognises each block with the prompt "
                  "for its type (text, title, table→HTML, formula→LaTeX, code). Drops headers, footers and page "
                  "numbers; crops figures. 1.2B model (fast)."},
    ),
    "paddleocr_vl": Engine(
        id="paddleocr_vl", label="PaddleOCR-VL-1.6", hints=("paddleocr", "paddle-ocr", "paddle_ocr"), kind="page",
        default_prompt="OCR:", render_longest=1600,
        resize=lambda im: resize_max_pixels(im, 1003520),             # mmproj image_max_pixels default
        first_temperature=0.0, sampling={"repeat_penalty": 1.0},
        description={
            "pt": "Página inteira com o prompt “OCR:”. Texto muito bom e rápido (0,9B). O pipeline oficial usa "
                  "um modelo de layout do PaddlePaddle que o llama.cpp não executa — por isso tabelas complexas "
                  "saem mais fracas que no PaddleOCR. Não corrige rotação.",
            "en": "Whole page with the prompt “OCR:”. Very good and fast text (0.9B). The official pipeline uses "
                  "a PaddlePaddle layout model llama.cpp cannot run — so complex tables are weaker than in "
                  "PaddleOCR. No rotation correction."},
    ),
    "glm_ocr": Engine(
        id="glm_ocr", label="GLM-OCR", hints=("glm-ocr", "glm_ocr", "glmocr"), kind="page",
        default_prompt="Text Recognition:", render_longest=1600,
        resize=lambda im: resize_max_pixels(im, 1003520),
        first_temperature=0.0, sampling={"repeat_penalty": 1.0},
        flash_attention=False, needs_chat_template=True,
        description={
            "pt": "Página inteira com o prompt “Text Recognition:”. Bom para texto (0,9B). O pipeline oficial usa o "
                  "PP-DocLayoutV3 para separar regiões — sem ele, tabelas complexas saem mais fracas. O servidor é "
                  "iniciado com flash attention desligado e, se o GGUF não tiver chat template, com um template "
                  "neutro (evita loops de repetição).",
            "en": "Whole page with the prompt “Text Recognition:”. Good for text (0.9B). The official pipeline uses "
                  "PP-DocLayoutV3 to split regions — without it, complex tables are weaker. The server is started "
                  "with flash attention off and, if the GGUF has no chat template, a neutral template (avoids "
                  "repetition loops)."},
    ),
}

ALL_HINTS = tuple(h for e in ENGINES.values() for h in e.hints)


def engine_for_path(path: str) -> Optional[Engine]:
    """Engine whose hints match the model file name (or its folder)."""
    p = (path or "").replace("\\", "/").lower()
    name = p.rsplit("/", 1)[-1]
    for scope in (name, p):
        for e in ENGINES.values():
            if any(h in scope for h in e.hints):
                return e
    return None


def resolve(engine_id: str, model_path: str) -> Engine:
    """Configured engine; "auto" → from the model file name; fallback olmOCR."""
    if engine_id in ENGINES:
        return ENGINES[engine_id]
    return engine_for_path(model_path) or ENGINES["olmocr"]


# ── GGUF inspection ────────────────────────────────────────────────────────────

@lru_cache(maxsize=32)
def _gguf_has_chat_template(path: str, mtime: float) -> bool:
    """True if the GGUF metadata contains tokenizer.chat_template. Metadata sits at the start
    of the file (after the vocabulary arrays), so scanning the first 64 MB is enough."""
    needle = b"tokenizer.chat_template"
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return True                  # not a GGUF: don't interfere
            tail = b""
            for _ in range(64):
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                if needle in tail + chunk:
                    return True
                tail = chunk[-len(needle):]
    except OSError:
        return True
    return False


def gguf_has_chat_template(path: str) -> bool:
    try:
        return _gguf_has_chat_template(path, os.path.getmtime(path))
    except OSError:
        return True


def server_args(engine: Engine, model_path: str) -> list[str]:
    """Extra llama-server flags required by an engine."""
    args: list[str] = list(engine.server_flags)
    if engine.needs_chat_template and model_path and os.path.isfile(model_path) \
            and not gguf_has_chat_template(model_path):
        args += ["--chat-template", PASSTHROUGH_TEMPLATE]
    return args
