"""Offline tests for the OCR pipeline (no llama-server needed).

Run from the project root:
    python -m pytest tests -q

A fake OCR service replays scripted model responses, so retry, rotation,
truncation and output-writing logic can be verified deterministically.
Requires Poppler (pdftoppm/pdfinfo) to render the generated test PDFs.
"""
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import document_processor as dp  # noqa: E402
from document_processor import (  # noqa: E402
    DocumentProcessor, PageProcessingError, detect_repetition, parse_model_output, rotate_image,
)

YAML_OK = (
    "---\nprimary_language: pt\nis_rotation_valid: True\nrotation_correction: 0\n"
    "is_table: False\nis_diagram: False\n---\nOlá mundo. Texto da página."
)


def yaml_rot(correction: int) -> str:
    return (
        f"---\nprimary_language: pt\nis_rotation_valid: False\nrotation_correction: {correction}\n"
        "is_table: False\nis_diagram: False\n---\nlixo de página girada"
    )


# ── Fake OCR service ───────────────────────────────────────────────────────────

class _FakeStream:
    def __init__(self, text: str, finish_reason: str):
        self._chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=None)], usage=None),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason=finish_reason)], usage=None),
            SimpleNamespace(choices=[], usage=SimpleNamespace(total_tokens=150, prompt_tokens=100, completion_tokens=50)),
        ]

    def __aiter__(self):
        self._it = iter(self._chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


class FakeOCRService:
    """Replays a script of (text, finish_reason) or Exception per call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []  # (image, prompt, temperature)

    async def process_image(self, image, prompt=None, temperature=None, resize=None, overrides=None,
                            max_tokens=None, text_first=None):
        self.calls.append((image.copy(), prompt, temperature))       # image as passed by the app
        sent = resize(image) if resize is not None else image          # image as it would go over the wire
        self.kwargs = getattr(self, "kwargs", []) + [{"overrides": overrides, "max_tokens": max_tokens,
                                                      "sent_size": sent.size, "text_first": text_first}]
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        text, finish = item
        return _FakeStream(text, finish), {"image_kb": 10.0, "image_format": "png", "image_size": "910×1288"}


@pytest.fixture
def pdf_path(tmp_path) -> Path:
    """A 2-page A4 PDF; page 2 is landscape (to exercise per-page DPI)."""
    p1 = Image.new("RGB", (595, 842), "white")
    ImageDraw.Draw(p1).rectangle([50, 50, 200, 120], fill="black")
    p2 = Image.new("RGB", (842, 595), "white")
    path = tmp_path / "doc.pdf"
    p1.save(path, save_all=True, append_images=[p2], resolution=72)
    return path


def run(coro):
    return asyncio.run(coro)


_real_sleep = asyncio.sleep


@pytest.fixture(autouse=True)
def no_backoff_sleep(monkeypatch):
    """Skip the 1 s back-off between failed attempts to keep tests fast."""
    monkeypatch.setattr(asyncio, "sleep", lambda *a, **k: _real_sleep(0))


# ── Pure helpers ───────────────────────────────────────────────────────────────

def test_parse_yaml_front_matter():
    fm, body = parse_model_output(YAML_OK)
    assert fm["is_rotation_valid"] is True
    assert fm["rotation_correction"] == 0
    assert fm["primary_language"] == "pt"
    assert body == "Olá mundo. Texto da página."


def test_parse_yaml_in_code_fence_and_rotation_false():
    fm, body = parse_model_output("```markdown\n" + yaml_rot(90) + "\n```")
    assert fm["is_rotation_valid"] is False
    assert fm["rotation_correction"] == 90
    assert body == "lixo de página girada"


def test_parse_legacy_json():
    fm, body = parse_model_output('{"is_rotation_valid": false, "rotation_correction": 180, "natural_text": "abc"}')
    assert fm["rotation_correction"] == 180 and body == "abc"


def test_parse_plain_text_keeps_content():
    fm, body = parse_model_output("Só texto, sem metadados {com chaves}.")
    assert fm == {} and body == "Só texto, sem metadados {com chaves}."


def test_parse_empty_page():
    fm, body = parse_model_output("---\nprimary_language: null\nis_rotation_valid: True\nrotation_correction: 0\n---\n")
    assert fm["primary_language"] is None and body == ""


def test_detect_repetition():
    assert detect_repetition("Introdução. " + "o mesmo trecho " * 80)
    table = "<table>" + "".join(f"<tr><td>{i}</td><td>R$ {i*3},00</td></tr>" for i in range(200)) + "</table>"
    assert not detect_repetition(table)
    assert not detect_repetition("Texto normal de uma página. " * 3)


def test_rotation_direction_matches_olmocr_training():
    """olmOCR training: page transposed ROTATE_90 is labelled correction=270."""
    img = Image.new("RGB", (40, 20), "white")
    img.putpixel((0, 0), (255, 0, 0))
    turned = img.transpose(Image.Transpose.ROTATE_90)
    restored = rotate_image(turned, 270)
    assert restored.size == img.size
    assert restored.getpixel((0, 0)) == (255, 0, 0)
    assert rotate_image(img, 0) is img


def test_per_page_dpi(pdf_path):
    portrait = DocumentProcessor.compute_render_dpi(pdf_path, 1)
    landscape = DocumentProcessor.compute_render_dpi(pdf_path, 2)
    # Both pages are A4 → same longest side → same DPI (~110 for 1288 px)
    assert portrait == landscape
    assert 100 <= portrait <= 120


# ── process_single_page with scripted responses ───────────────────────────────

def make_processor(script):
    svc = FakeOCRService(script)
    return DocumentProcessor(svc, dpi=72), svc


def test_success_first_try(pdf_path, tmp_path):
    proc, svc = make_processor([(YAML_OK, "stop")])
    img, text, stats = run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    assert text == "Olá mundo. Texto da página."
    assert stats["status"] == "ok" and stats["attempts"] == 1
    assert stats["front_matter"]["primary_language"] == "pt"
    assert "RAW_TEXT_START" not in svc.calls[0][1]  # anchoring off by default


def test_truncated_output_is_retried_with_higher_temperature(pdf_path, tmp_path):
    proc, svc = make_processor([(YAML_OK[:60], "length"), (YAML_OK, "stop")])
    _, text, stats = run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    assert stats["status"] == "ok" and stats["attempts"] == 2
    assert [c[2] for c in svc.calls] == [0.1, 0.1]
    assert stats["attempt_log"][0]["outcome"].startswith("rejected: finish_reason=length")
    assert stats["completion_tokens"] == 100  # summed over attempts


def test_rotation_is_applied_counterclockwise_and_cumulative(pdf_path, tmp_path):
    proc, svc = make_processor([(yaml_rot(90), "stop"), (YAML_OK, "stop")])
    img, text, stats = run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    first, second = svc.calls[0][0], svc.calls[1][0]
    assert second.size == (first.size[1], first.size[0])
    assert second.tobytes() == first.transpose(Image.Transpose.ROTATE_90).tobytes()
    assert stats["rotation_applied"] == 90 and text.startswith("Olá")
    assert img.size == second.size  # returned image is the corrected one


def test_rotation_retries_are_capped(pdf_path, tmp_path):
    proc, svc = make_processor([(yaml_rot(90), "stop")])  # model never satisfied
    _, _, stats = run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    assert len(svc.calls) == dp.config.max_rotation_retries + 1
    assert stats["status"] == "ok"  # accepted after cap, like the official pipeline


def test_all_attempts_fail_raises_instead_of_empty_page(pdf_path, tmp_path):
    proc, svc = make_processor([RuntimeError("llama-server API error: boom")])
    with pytest.raises(PageProcessingError) as ei:
        run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    assert len(svc.calls) == len(dp.config.temperature_by_attempt)
    assert ei.value.stats["status"] == "failed"


def test_only_truncated_outputs_returns_partial(pdf_path, tmp_path):
    proc, _ = make_processor([(YAML_OK, "length")])
    _, text, stats = run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    assert stats["status"] == "partial" and "finish_reason=length" in stats["warning"]
    assert text


def test_anchoring_appends_anchor_block(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    Image.new("RGB", (595, 842), "white").save(pdf)
    proc, svc = make_processor([(YAML_OK, "stop")])
    monkeypatch.setattr(proc, "extract_page_text", lambda p, n: "[10x20]Texto embutido")
    _, _, stats = run(proc.process_single_page(pdf, 1, tmp_path / "img", use_anchoring=True))
    prompt = svc.calls[0][1]
    assert prompt.startswith(dp.config.ocr_prompt_fallback)
    assert "RAW_TEXT_START\n[10x20]Texto embutido\nRAW_TEXT_END" in prompt
    assert stats["anchoring"] == "Anchoring Enabled"


def test_figures_cropped_and_alt_text_kept(pdf_path, tmp_path):
    out = YAML_OK + "\n\n![Gráfico de barras de vendas](page_100_100_300_200.png)\n\n![Logo](figure.png)"
    proc, _ = make_processor([(out, "stop")])
    img_dir = tmp_path / "img"
    _, text, _ = run(proc.process_single_page(pdf_path, 1, img_dir))
    assert "![Gráfico de barras de vendas](images/doc_p1_fig1.png)" in text
    assert "![Logo](images/doc_p1.png)" in text  # no coords → full page
    crop = Image.open(img_dir / "doc_p1_fig1.png")
    assert crop.size[0] < Image.open(img_dir / "doc_p1.png").size[0]


# ── Full worker run ────────────────────────────────────────────────────────────

def test_worker_writes_md_log_and_config(pdf_path, monkeypatch):
    import ocr_service
    import worker

    script = [(YAML_OK, "stop"), RuntimeError("down")]

    class ScriptedService(FakeOCRService):
        def __init__(self, *a, **k):
            super().__init__([])

        async def process_image(self, image, prompt=None, temperature=None, **kw):
            # page 1 (portrait) succeeds, page 2 (landscape) always fails
            self.script = [script[0]] if image.size[0] < image.size[1] else [script[1]]
            return await super().process_image(image, prompt, temperature, **kw)

    monkeypatch.setattr(ocr_service, "OCRService", ScriptedService)

    worker.start([pdf_path], "out_test", 72, dp.config.poppler_default_path, dp.config.ocr_prompt)
    deadline = time.time() + 60
    while worker.is_running() and time.time() < deadline:
        time.sleep(0.2)
    assert not worker.is_running()

    prog = worker.get_progress()
    assert prog["pages_done"] == 2 and prog["pages_failed"] == 1 and prog["files_done"] == 1

    out_dir = pdf_path.parent / "out_test"
    md = (out_dir / "doc.md").read_text(encoding="utf-8")
    assert md.index("## Page 1") < md.index("## Page 2")
    assert "Olá mundo" in md and "could not be processed" in md

    records = [json.loads(l) for l in (out_dir / "run_log.jsonl").read_text(encoding="utf-8").splitlines()]
    by_page = {r["page"]: r for r in records}
    assert by_page[1]["status"] == "ok" and by_page[1]["text"].startswith("Olá")
    assert by_page[2]["status"] == "failed" and by_page[2]["error"]

    cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["use_anchoring"] is False and cfg["image_format"] == "png"
    assert cfg["settings"]["max_tokens"] == 8000
    assert cfg["backend"].startswith("llama-server")

    results = worker.drain_results()
    assert {r.page_num for r in results} == {1, 2}
    # No leftover pre-sliced JPEGs in the images folder
    assert not list((out_dir / "images").glob("*.jpg"))


def test_pipeline_passes_text_first_for_olmocr(pdf_path, tmp_path, monkeypatch):
    from config import config as _cfg
    monkeypatch.setattr(_cfg, "engine", "olmocr")
    svc = FakeOCRService([("---\nprimary_language: pt\nis_rotation_valid: true\nrotation_correction: 0\n"
                           "is_table: false\nis_diagram: false\n---\nTexto", "stop")])
    proc = DocumentProcessor(svc, dpi=72)
    asyncio.run(proc.process_single_page(pdf_path, 1, tmp_path / "img"))
    assert svc.kwargs[0]["text_first"] is True
