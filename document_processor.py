"""PDF Document Processor for OCR."""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from PIL import Image  # type: ignore
from pdf2image import convert_from_path, pdfinfo_from_path  # type: ignore

from ocr_service import OCRService, OLMOCR_TARGET_LONGEST_SIDE  # type: ignore
from config import config  # type: ignore
from anchor import get_anchor_text
import engines


# Kept for backwards compatibility (Debug page / older imports).
TEMPERATURE_BY_ATTEMPT = list(config.temperature_by_attempt)

# PIL transpose for a model-reported rotation_correction. Matches the official
# olmOCR pipeline: a correction of N degrees is undone by rotating N degrees
# COUNTER-clockwise (Image.Transpose.ROTATE_N). In olmOCR training data, a page
# turned 90° CCW is labelled rotation_correction=270, and ROTATE_270 restores it.
_TRANSPOSE_FOR_ROTATION = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}

# ![alt text](page_<x>_<y>_<w>_<h>.png) — figure markup requested by the olmOCR 2 prompt.
_FIGURE_RE = re.compile(r'!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]*)\)')
_FIGURE_COORDS_RE = re.compile(r'page_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)')

# YAML front matter (olmOCR 2 output), optionally wrapped in a ``` fence.
_YAML_FM_RE = re.compile(
    r'^\s*(?:```[a-zA-Z]*\s*\n)?---[ \t]*\n(?P<fm>.*?)\n---[ \t]*(?:\n|$)(?P<body>.*)$',
    re.DOTALL,
)


class PageProcessingError(Exception):
    """Raised when a page could not be OCR'd after all attempts.

    Carries the accumulated telemetry so the failure can still be logged.
    """

    def __init__(self, message: str, stats: Optional[dict] = None):
        super().__init__(message)
        self.stats = stats or {}


# ── Pure helpers (unit-testable, no I/O) ───────────────────────────────────────

def _coerce_scalar(value: str):
    """Converts a YAML scalar string into bool / int / float / None / str."""
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        return v[1:-1]
    low = v.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none", "~", ""):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def parse_model_output(raw: str) -> tuple[dict, str]:
    """Splits a raw olmOCR response into (front_matter, page_text).

    Supports, in order:
      1. olmOCR 2 YAML front matter: ``---\\nkey: value\\n---\\n<text>``
      2. olmOCR 1 JSON object: ``{"natural_text": ..., "is_rotation_valid": ...}``
      3. Plain text (no metadata) — returned as-is with an empty dict.
    """
    text = raw or ""

    m = _YAML_FM_RE.match(text)
    if m:
        fm: dict = {}
        for line in m.group("fm").splitlines():
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip()
            if key:
                fm[key] = _coerce_scalar(value)
        body = m.group("body")
        body = re.sub(r'\n?```\s*$', '', body)
        return fm, body.strip()

    stripped = re.sub(r'^\s*```(?:json)?\s*', '', text)
    stripped = re.sub(r'\s*```\s*$', '', stripped)
    if stripped.lstrip().startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                body = obj.get("natural_text") or ""
                return obj, str(body).strip()
        except (json.JSONDecodeError, ValueError):
            pass

    body = re.sub(r'^\s*```(?:markdown|md)?\s*\n', '', text)
    body = re.sub(r'\n?```\s*$', '', body)
    return {}, body.strip()


def detect_repetition(text: str, tail_chars: int = 3000, min_repeats: int = 12,
                      min_span: int = 400) -> bool:
    """Heuristically detects a degenerate repetition loop at the end of `text`.

    Looks for a block of 1–200 characters repeated back-to-back at least
    `min_repeats` times, covering at least `min_span` characters, at the end of
    the output. Thresholds are deliberately conservative so that legitimately
    repetitive content (table rows, dotted leaders) does not trigger it.
    """
    if not text or len(text) < min_span:
        return False
    tail = text[-tail_chars:].rstrip()
    n = len(tail)
    for period in range(1, 201):
        if period * min_repeats > n:
            break
        block = tail[n - period:]
        reps = 1
        pos = n - period
        while pos - period >= 0 and tail[pos - period:pos] == block:
            reps += 1
            pos -= period
        if reps >= min_repeats and reps * period >= min_span:
            return True
    return False


def build_prompt(base_prompt: str, anchor_text: str) -> str:
    """Appends the anchor block to the prompt when anchor text is available."""
    if not anchor_text:
        return base_prompt
    return base_prompt + config.anchor_block_template.format(anchor_text=anchor_text)


def rotate_image(image: Image.Image, rotation: int) -> Image.Image:
    """Applies an olmOCR rotation_correction (0/90/180/270) to an image."""
    rotation = rotation % 360
    if rotation == 0:
        return image
    return image.transpose(_TRANSPOSE_FOR_ROTATION[rotation])


@lru_cache(maxsize=64)
def _page_sizes_pt(pdf_path: str, mtime: float) -> tuple:
    """Returns ((width_pt, height_pt), ...) for every page, via pypdf. Cached per file version."""
    from pypdf import PdfReader  # local import keeps module import light
    reader = PdfReader(pdf_path)
    sizes = []
    for page in reader.pages:
        box = page.mediabox
        unit = float(page.get("/UserUnit", 1) or 1)
        sizes.append((float(box.width) * unit, float(box.height) * unit))
    return tuple(sizes)


class DocumentProcessor:
    """Processes PDF documents using LLM-based OCR.

    This class handles the orchestration of PDF parsing, high-resolution rendering,
    optional text anchoring, and prompting the OCR service for markdown extraction.

    Attributes:
        ocr_service (OCRService): The instantiated service client handling LLM inference.
        dpi (int): Minimum DPI used to render PDF pages (before resizing to 1288 px).
        poppler_path (str): The absolute path to the Poppler bin directory containing `pdftoppm`.
    """

    def __init__(
        self,
        ocr_service: OCRService,
        dpi: Optional[int] = None,
        poppler_path: Optional[str] = None,
    ):
        self.ocr_service = ocr_service
        self.dpi = dpi or config.default_dpi
        self.poppler_path = poppler_path or config.poppler_default_path

    # ── Image helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def compute_render_dpi(pdf_path: Path, page_num: int, poppler_path: str = "",
                           target_px: int = OLMOCR_TARGET_LONGEST_SIDE,
                           min_dpi: int = 72) -> int:
        """Computes the DPI at which THIS page's longest side renders to `target_px`.

        Uses the page's own MediaBox (pypdf), so documents mixing page sizes or
        orientations get a correct value per page. (The previous implementation
        read only page 1 via `pdfinfo`.) `poppler_path` is kept for compatibility.

        Returns:
            int: The DPI that yields ~`target_px` on the longest side (>= min_dpi).
        """
        try:
            p = str(pdf_path)
            sizes = _page_sizes_pt(p, os.path.getmtime(p))
            w_pt, h_pt = sizes[page_num - 1]
            longest_in = max(w_pt, h_pt) / 72.0
            if longest_in > 0:
                return max(int(round(target_px / longest_in)), min_dpi)
        except Exception:
            pass
        return max(min_dpi, 150)

    def render_page(self, pdf_path: Path, page_num: int, dpi: int) -> Image.Image:
        """Renders one PDF page to a PIL image with Poppler (blocking)."""
        images = convert_from_path(
            str(pdf_path),
            dpi=dpi,
            poppler_path=self.poppler_path or None,
            first_page=page_num,
            last_page=page_num,
        )
        if not images:
            raise ValueError(f"Could not convert page {page_num} of {pdf_path.name}")
        return images[0]

    # ── Page processing ────────────────────────────────────────────────────────

    def extract_page_text(self, pdf_path: Path, page_num: int) -> str:
        """Extracts spatial anchor text (text + approximate coordinates) with pypdf.

        Returns an empty string for image-only pages or on extraction failure.
        """
        try:
            return get_anchor_text(local_pdf_path=str(pdf_path), page=page_num, pdf_engine="pdfreport")
        except Exception as e:
            print(f"❌ Anchor extraction failed for {pdf_path.name} page {page_num}: {e}")
            return ""

    def _parse_frontmatter(self, text: str) -> dict:
        """Backwards-compatible wrapper around `parse_model_output`."""
        return parse_model_output(text)[0]

    async def process_single_page(
        self,
        pdf_path: Path,
        page_num: int,
        output_images_dir: Path,
        prompt: Optional[str] = None,
        stop_event: Optional[threading.Event] = None,
        pre_extracted_image_path: Optional[str] = None,  # deprecated, ignored
        use_anchoring: Optional[bool] = None,
    ) -> tuple[Image.Image, str, dict]:
        """Runs the complete OCR pipeline for a single page.

        Steps: render → (optional) anchor text → prompt → inference with validation
        and retries → rotation correction → front-matter parsing → figure export.

        A response is accepted only if it finished normally (finish_reason "stop"),
        is not a degenerate repetition loop, and reports a valid rotation. Otherwise
        the page is retried with the next temperature in
        ``config.temperature_by_attempt``. Rotation corrections are cumulative and
        always applied to the ORIGINAL render (as in the official olmOCR pipeline).

        Raises:
            InterruptedError: If `stop_event` is set.
            PageProcessingError: If no usable output was obtained.
        """
        if use_anchoring is None:
            use_anchoring = config.use_anchoring
        engine = engines.resolve(config.engine, config.model_path)
        if engine.id != "olmocr":
            use_anchoring = False      # anchor text is an olmOCR prompt convention

        # 1. Render (blocking work moved off the event loop so parallel requests overlap)
        render_dpi = await asyncio.to_thread(self.compute_render_dpi, pdf_path, page_num, "",
                                             engine.render_longest)
        effective_dpi = max(render_dpi, self.dpi)
        original_image = await asyncio.to_thread(self.render_page, pdf_path, page_num, effective_dpi)
        if engine.kind == "two_step":
            return await self._process_two_step(engine, pdf_path, page_num, original_image, effective_dpi,
                                                output_images_dir, stop_event)

        # 2. Optional anchor text
        anchor_text = ""
        if use_anchoring:
            anchor_text = await asyncio.to_thread(self.extract_page_text, pdf_path, page_num)

        # 3. Prompt
        base_prompt = prompt or engine.default_prompt
        full_prompt = build_prompt(base_prompt, anchor_text)

        # 4. Inference with validation, temperature escalation and rotation handling
        temperatures = engine.first_temp(tuple(config.temperature_by_attempt))
        max_attempts = len(temperatures) + config.max_rotation_retries
        cumulative_rotation = 0
        rotation_retries = 0
        temp_idx = 0

        stats: dict = {
            "total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "processing_time_sec": 0.0,
        }
        attempt_log: list[dict] = []
        accepted: Optional[tuple[dict, str]] = None
        fallback_candidate: Optional[tuple[dict, str, str]] = None  # (fm, body, reason)
        last_error = "no attempts made"
        last_attempt_stats: dict = {}

        for attempt in range(1, max_attempts + 1):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Stopped by user.")
            if temp_idx >= len(temperatures):
                break
            temp = temperatures[temp_idx]
            image_to_send = rotate_image(original_image, cumulative_rotation)
            entry = {"attempt": attempt, "temperature": temp, "rotation": cumulative_rotation}

            try:
                raw, attempt_stats = await self._process_page(
                    image_to_send, prompt=full_prompt, temperature=temp, stop_event=stop_event,
                    resize=engine.resize, overrides=engine.sampling, text_first=engine.text_first,
                )
            except InterruptedError:
                raise
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                entry["outcome"] = f"error: {last_error[:200]}"
                attempt_log.append(entry)
                print(f"⚠️ {pdf_path.name} p{page_num} attempt {attempt}: {last_error}")
                temp_idx += 1
                await asyncio.sleep(1)
                continue

            last_attempt_stats = attempt_stats
            for key in ("total_tokens", "prompt_tokens", "completion_tokens"):
                stats[key] += int(attempt_stats.get(key, 0) or 0)
            stats["processing_time_sec"] += float(attempt_stats.get("processing_time_sec", 0.0))

            finish_reason = attempt_stats.get("finish_reason")
            entry["finish_reason"] = finish_reason
            entry["completion_tokens"] = attempt_stats.get("completion_tokens", 0)
            fm, body = (parse_model_output(raw) if engine.parse == "olmocr_yaml"
                        else ({}, engines.strip_fences(raw)))

            # 4a. Truncated or looping output → retry at a higher temperature
            problem = None
            if finish_reason not in (None, "stop"):
                problem = f"finish_reason={finish_reason} (output truncated at max_tokens?)"
            elif config.detect_repetition and detect_repetition(raw):
                problem = "repetition loop detected"
            if problem:
                last_error = problem
                entry["outcome"] = f"rejected: {problem}"
                attempt_log.append(entry)
                if body and (fallback_candidate is None or len(body) > len(fallback_candidate[1])):
                    fallback_candidate = (fm, body, problem)
                temp_idx += 1
                continue

            # 4b. Rotation: model says the page is not upright → rotate and retry
            if engine.supports_rotation and fm.get("is_rotation_valid") is False:
                correction = fm.get("rotation_correction")
                if isinstance(correction, int) and correction % 360 in (90, 180, 270) \
                        and rotation_retries < config.max_rotation_retries:
                    cumulative_rotation = (cumulative_rotation + correction) % 360
                    rotation_retries += 1
                    entry["outcome"] = f"rotation: model asked for {correction}°"
                    attempt_log.append(entry)
                    print(f"🔄 {pdf_path.name} p{page_num}: rotating {correction}° "
                          f"(cumulative {cumulative_rotation}°) and retrying")
                    continue  # rotation retries don't consume a temperature step

            entry["outcome"] = "accepted"
            attempt_log.append(entry)
            accepted = (fm, body)
            break

        stats["attempts"] = len(attempt_log)
        stats["attempt_log"] = attempt_log
        stats["rotation_applied"] = cumulative_rotation
        stats["finish_reason"] = last_attempt_stats.get("finish_reason")
        for key in ("image_kb", "image_format", "image_size"):
            if key in last_attempt_stats:
                stats[key] = last_attempt_stats[key]
        stats["render_size"] = f"{original_image.size[0]}×{original_image.size[1]}"
        stats["dpi"] = effective_dpi
        stats["model"] = config.model_name
        stats["engine"] = engine.id
        stats["full_prompt"] = full_prompt
        stats["anchoring"] = "Anchoring Enabled" if anchor_text else (
            "Anchoring On (no embedded text)" if use_anchoring else "No Anchors")
        if anchor_text:
            stats["anchor_text"] = anchor_text
        if stats["total_tokens"] and stats["processing_time_sec"] > 0:
            stats["tokens_per_sec"] = round(stats["completion_tokens"] / stats["processing_time_sec"], 1)
        stats["processing_time_sec"] = round(stats["processing_time_sec"], 2)

        if accepted is not None:
            front_matter, page_text = accepted
            stats["status"] = "ok"
        elif fallback_candidate is not None:
            # Same policy as olmOCR: if no attempt was fully valid but some text was
            # produced, keep the best one — but flag it clearly.
            front_matter, page_text, reason = fallback_candidate
            stats["status"] = "partial"
            stats["warning"] = f"No fully valid attempt; kept best partial output ({reason})."
        else:
            stats["status"] = "failed"
            raise PageProcessingError(
                f"No usable output after {len(attempt_log)} attempts. Last error: {last_error}",
                stats=stats,
            )

        final_image = rotate_image(original_image, cumulative_rotation)
        stats["front_matter"] = {k: v for k, v in front_matter.items() if k != "natural_text"}

        # 5. Figures → crop + keep alt text
        if engine.figure_markup and "![" in page_text:
            page_text = await asyncio.to_thread(
                self._export_figures, page_text, final_image, pdf_path, page_num, output_images_dir
            )

        stats["output_chars"] = len(page_text)
        return final_image, page_text, stats

    def _export_figures(self, page_text: str, page_image: Image.Image, pdf_path: Path,
                        page_num: int, output_images_dir: Path) -> str:
        """Saves each referenced figure and rewrites the markdown links.

        The olmOCR 2 prompt asks the model to name figures
        ``page_<x>_<y>_<w>_<h>.png``. Coordinates are interpreted in the pixel space
        of the image sent to the model (longest side = 1288) and scaled to the
        rendered page. If coordinates are missing/invalid (or cropping is disabled),
        the full page is saved instead. The model's alt text is preserved — it is
        searchable content describing the figure.
        """
        safe_stem = self.sanitize_filename(pdf_path.stem)
        output_images_dir.mkdir(parents=True, exist_ok=True)
        folder = config.images_folder_name
        sent_longest = OLMOCR_TARGET_LONGEST_SIDE
        scale = max(page_image.size) / float(sent_longest)
        W, H = page_image.size
        counter = {"n": 0}
        full_page_name: dict = {}

        def save_full_page() -> str:
            if "name" not in full_page_name:
                name = f"{safe_stem}_p{page_num}.png"
                page_image.save(str(output_images_dir / name))
                full_page_name["name"] = name
            return full_page_name["name"]

        def replace(match: re.Match) -> str:
            alt = (match.group("alt") or "Figure").strip().replace("\n", " ") or "Figure"
            src = match.group("src") or ""
            name = None
            coords = _FIGURE_COORDS_RE.search(src)
            if config.crop_figures and coords:
                x, y, w, h = (float(c) * scale for c in coords.groups())
                x0, y0 = max(0, int(x)), max(0, int(y))
                x1, y1 = min(W, int(x + w)), min(H, int(y + h))
                if x1 - x0 >= 16 and y1 - y0 >= 16:
                    counter["n"] += 1
                    name = f"{safe_stem}_p{page_num}_fig{counter['n']}.png"
                    page_image.crop((x0, y0, x1, y1)).save(str(output_images_dir / name))
            if name is None:
                name = save_full_page()
            return f"![{alt}]({folder}/{name})"

        return _FIGURE_RE.sub(replace, page_text)

    async def _process_page(
        self,
        page_image: Image.Image,
        on_chunk: Optional[Callable[[str], None]] = None,
        prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
        resize: Optional[Callable] = None,
        overrides: Optional[dict] = None,
        max_tokens: Optional[int] = None,
        text_first: Optional[bool] = None,
    ) -> tuple[str, dict]:
        """Runs one streaming inference request and collects text + telemetry.

        Returns:
            tuple[str, dict]: Raw model output and stats (tokens, time, finish_reason,
            image size/format).

        Raises:
            InterruptedError: If the `stop_event` is set during token generation.
        """
        start_time = time.time()
        stream, stats = await self.ocr_service.process_image(page_image, prompt=prompt, temperature=temperature,
                                                             resize=resize, overrides=overrides,
                                                             max_tokens=max_tokens, text_first=text_first)
        parts: list[str] = []
        finish_reason = None

        async for chunk in stream:
            if stop_event is not None and stop_event.is_set():
                if hasattr(stream, "close"):
                    await stream.close()
                raise InterruptedError("Stopped by user during generation.")

            if chunk.choices:
                choice = chunk.choices[0]
                if choice.delta and choice.delta.content:
                    parts.append(str(choice.delta.content))
                    if on_chunk:
                        on_chunk("".join(parts))
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason

            usage = getattr(chunk, "usage", None)
            if usage:
                stats["total_tokens"] = getattr(usage, "total_tokens", 0) or 0
                stats["prompt_tokens"] = getattr(usage, "prompt_tokens", 0) or 0
                stats["completion_tokens"] = getattr(usage, "completion_tokens", 0) or 0

        stats["processing_time_sec"] = round(time.time() - start_time, 2)
        stats["finish_reason"] = finish_reason
        return "".join(parts), stats

    async def _process_two_step(self, engine, pdf_path: Path, page_num: int, page_image: Image.Image,
                                dpi: int, output_images_dir: Path,
                                stop_event: Optional[threading.Event]) -> tuple[Image.Image, str, dict]:
        """MinerU2.5 / 2.5-Pro: layout detection, then one request per block (see mineru.py)."""
        import mineru

        safe = self.sanitize_filename(pdf_path.stem)
        folder = config.images_folder_name

        def save_figure(img: Image.Image, i: int) -> Optional[str]:
            if not config.crop_figures:
                return None
            output_images_dir.mkdir(parents=True, exist_ok=True)
            name = f"{safe}_p{page_num}_fig{i + 1}.png"
            img.save(str(output_images_dir / name))
            return f"{folder}/{name}"

        async def request(img: Image.Image, prompt: str, sampling: dict, max_tokens: int) -> tuple[str, dict]:
            samp = dict(sampling)
            temp = samp.pop("temperature", None)
            last: Exception = RuntimeError("no attempt")
            for _ in range(3):                      # transient server/network errors
                try:
                    return await self._process_page(img, prompt=prompt, temperature=temp, stop_event=stop_event,
                                                    resize=lambda im: im, overrides=samp, max_tokens=max_tokens)
                except InterruptedError:
                    raise
                except Exception as e:              # noqa: BLE001
                    last = e
                    await asyncio.sleep(1)
            raise last

        base = {"engine": engine.id, "dpi": dpi, "model": config.model_name, "anchoring": "No Anchors",
                "render_size": f"{page_image.size[0]}×{page_image.size[1]}", "rotation_applied": 0,
                "full_prompt": "\\nLayout Detection: → per block: \\nText Recognition: / "
                               "\\nTable Recognition: / \\nFormula Recognition:"}
        try:
            res = await mineru.run_page(page_image, request, save_figure,
                                        stop=lambda: bool(stop_event is not None and stop_event.is_set()))
        except InterruptedError:
            raise
        except Exception as e:                      # noqa: BLE001
            raise PageProcessingError(f"MinerU pipeline failed: {type(e).__name__}: {e}",
                                      stats=dict(base, status="failed"))
        stats = dict(res.stats, **base, status=res.status, output_chars=len(res.text))
        if res.warning:
            stats["warning"] = res.warning
        if stats.get("completion_tokens") and stats.get("processing_time_sec"):
            stats["tokens_per_sec"] = round(stats["completion_tokens"] / stats["processing_time_sec"], 1)
        stats["processing_time_sec"] = round(float(stats.get("processing_time_sec") or 0), 2)
        return page_image, res.text, stats

    # ── Utilities ──────────────────────────────────────────────────────────────

    def get_pdf_page_count(self, pdf_path: Path) -> int:
        """Returns the total number of pages in the PDF (0 if unreadable)."""
        try:
            info = pdfinfo_from_path(str(pdf_path), poppler_path=self.poppler_path or None)
            return int(info["Pages"])
        except Exception:
            try:
                p = str(pdf_path)
                return len(_page_sizes_pt(p, os.path.getmtime(p)))
            except Exception:
                return 0

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Sanitizes a filename for safe use in URLs and file systems."""
        s = filename.replace(" ", "_")
        s = re.sub(r'[^\w\-\.]', '', s)
        return s

    @staticmethod
    def fix_image_references(markdown_text: str, image_filename: str,
                             images_folder: str) -> str:
        """Points every image reference at one local file, keeping alt text.

        Kept for compatibility; the pipeline now uses `_export_figures`.
        """
        if "![" not in markdown_text:
            return markdown_text
        relative_path = f"{images_folder}/{image_filename}"
        return _FIGURE_RE.sub(lambda m: f"![{m.group('alt') or 'Image'}]({relative_path})", markdown_text)
