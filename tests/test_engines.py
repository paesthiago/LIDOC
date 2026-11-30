"""Tests for the OCR engines (olmOCR, MinerU2.5, PaddleOCR-VL-1.6, GLM-OCR)."""
import asyncio
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engines  # noqa: E402
import mineru  # noqa: E402
import paths  # noqa: E402
from config import config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline import FakeOCRService, YAML_OK, make_processor  # noqa: E402


# ── Engine selection ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,expected", [
    ("olmOCR-2-7B-1025-Q4_K_M.gguf", "olmocr"),
    ("MinerU2.5-Pro-2605-1.2B.Q4_K_M.gguf", "mineru"),
    ("MinerU2.5-2509-1.2B-Q8_0.gguf", "mineru"),
    ("PaddleOCR-VL-1.6.gguf", "paddleocr_vl"),
    ("PaddleOCR-VL-1.6-GGUF.gguf", "paddleocr_vl"),
    ("GLM-OCR-Q8_0.gguf", "glm_ocr"),
    ("glm_ocr-ita-Q8_0.gguf", "glm_ocr"),
    (r"C:\models\lmstudio-community\olmOCR-2-7B-1025-GGUF\model-Q4_K_M.gguf", "olmocr"),   # folder name
])
def test_engine_for_path(name, expected):
    assert engines.engine_for_path(name).id == expected


def test_unknown_model_falls_back_to_olmocr_but_explicit_choice_wins():
    assert engines.engine_for_path("qwen2.5-vl-7b.gguf") is None
    assert engines.resolve("auto", "qwen2.5-vl-7b.gguf").id == "olmocr"
    assert engines.resolve("glm_ocr", "olmOCR-2.gguf").id == "glm_ocr"


def test_resize_policies():
    page = Image.new("RGB", (1654, 2339))                  # A4 at 200 DPI
    p = engines.ENGINES["paddleocr_vl"].resize(page)
    assert p.size[0] * p.size[1] <= 1003520 and p.size[0] % 28 == 0 and p.size[1] % 28 == 0
    assert abs(p.size[0] / p.size[1] - 1654 / 2339) < 0.03
    assert max(engines.ENGINES["olmocr"].resize(page).size) == 1288
    assert engines.ENGINES["mineru"].resize(page).size == (1036, 1036)
    small = Image.new("RGB", (400, 300))
    assert engines.ENGINES["glm_ocr"].resize(small).size[0] <= 400      # never upscales


def _fake_gguf(path: Path, with_template: bool) -> Path:
    body = b"GGUF" + b"\x03\x00\x00\x00" + b"general.architecture" + b"\x00" * 64
    if with_template:
        body += b"tokenizer.chat_template" + b"{{ messages }}"
    path.write_bytes(body + b"\x00" * 2048)
    return path


def test_gguf_chat_template_detection_and_server_flags(tmp_path, monkeypatch):
    with_t = _fake_gguf(tmp_path / "GLM-OCR-Q8_0.gguf", True)
    without = _fake_gguf(tmp_path / "glm-ocr-ollama.gguf", False)
    assert engines.gguf_has_chat_template(str(with_t)) is True
    assert engines.gguf_has_chat_template(str(without)) is False
    glm = engines.ENGINES["glm_ocr"]
    assert engines.server_args(glm, str(with_t)) == []
    assert engines.server_args(glm, str(without)) == ["--chat-template", engines.PASSTHROUGH_TEMPLATE]
    assert engines.server_args(engines.ENGINES["olmocr"], str(without)) == []

    monkeypatch.setattr(config, "engine", "auto")
    monkeypatch.setattr(config, "model_path", str(without))
    monkeypatch.setattr(config, "flash_attention", True)
    cmd = config.get_server_command()
    assert cmd[cmd.index("--flash-attn") + 1] == "off"                 # GLM-OCR needs flash attention off
    assert "--chat-template" in cmd
    monkeypatch.setattr(config, "model_path", str(tmp_path / "olmOCR-2.gguf"))
    cmd = config.get_server_command()
    assert cmd[cmd.index("--flash-attn") + 1] == "on" and "--chat-template" not in cmd


def test_mmproj_pairing_prefers_matching_name():
    model = r"C:\m\PaddleOCR-VL-1.6-Q4_K_M.gguf"
    cands = [r"C:\m\mmproj-olmOCR-2-7B-F16.gguf", r"C:\m\PaddleOCR-VL-1.6-mmproj.gguf",
             r"C:\m\mmproj-PaddleOCR-VL-1.6-Q8_0.gguf"]
    assert paths._best_mmproj(model, cands).endswith("PaddleOCR-VL-1.6-mmproj.gguf") or \
        "PaddleOCR" in paths._best_mmproj(model, cands)
    assert "olmOCR" not in paths._best_mmproj(model, cands)


def test_detection_finds_all_engines(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_MODELS_DIR", str(tmp_path))
    for folder, model, proj in [("olm", "olmOCR-2-7B-1025-Q4_K_M.gguf", "mmproj-olmOCR-2-7B-1025-F16.gguf"),
                                ("mineru", "MinerU2.5-Pro-2605-1.2B.Q4_K_M.gguf", "MinerU2.5-Pro-2605-1.2B.mmproj-f16.gguf"),
                                ("paddle", "PaddleOCR-VL-1.6.gguf", "PaddleOCR-VL-1.6-mmproj.gguf"),
                                ("glm", "GLM-OCR-Q8_0.gguf", "mmproj-GLM-OCR-Q8_0.gguf"),
                                ("other", "llama-3-8b-Q4_K_M.gguf", "mmproj-llama.gguf")]:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / model).write_bytes(b"x")
        (tmp_path / folder / proj).write_bytes(b"x")
    pairs = paths.find_model_pairs()
    labels = sorted(p.engine_label for p in pairs)
    assert labels == sorted(["olmOCR 2", "MinerU2.5 / 2.5-Pro", "PaddleOCR-VL-1.6", "GLM-OCR"])
    assert all(p.mmproj and Path(p.mmproj).parent == Path(p.model).parent for p in pairs)
    only_glm = paths.find_model_pairs(engines.ENGINES["glm_ocr"].hints)
    assert [Path(p.model).name for p in only_glm] == ["GLM-OCR-Q8_0.gguf"]


# ── MinerU pieces ──────────────────────────────────────────────────────────────

LAYOUT = ("<|box_start|>100 50 900 120<|box_end|><|ref_start|>doc_title<|ref_end|>"
          "<|box_start|>100 150 900 300<|box_end|><|ref_start|>text<|ref_end|>"
          "<|box_start|>100 300 900 400<|box_end|><|ref_start|>text<|ref_end|>txt_contd_tgt"
          "<|box_start|>100 420 900 600<|box_end|><|ref_start|>table<|ref_end|>"
          "<|box_start|>300 620 700 680<|box_end|><|ref_start|>equation<|ref_end|>"
          "<|box_start|>750 620 800 680<|box_end|><|ref_start|>formula_number<|ref_end|>"
          "<|box_start|>100 700 500 900<|box_end|><|ref_start|>image<|ref_end|>"
          "<|box_start|>50 960 950 990<|box_end|><|ref_start|>footer<|ref_end|>"
          "<|box_start|>10 10 20 20<|box_end|><|ref_start|>inline_formula<|ref_end|>"
          "<|box_start|>500 400 400 500<|box_end|><|ref_start|>text<|ref_end|>"            # invalid: x1 > x2
          "<|box_start|>600 700 900 900<|box_end|><|ref_start|>unknown<|ref_end|>"
          "<|box_start|>910 100 990 900<|box_end|><|ref_start|>aside_text<|ref_end|><|rotate_left|>")


def test_parse_layout():
    blocks = mineru.parse_layout(LAYOUT)
    assert [b.type for b in blocks] == ["doc_title", "text", "text", "table", "equation", "formula_number",
                                         "image", "footer", "image", "aside_text"]
    assert blocks[2].merge_prev and not blocks[1].merge_prev
    assert blocks[0].bbox == (0.1, 0.05, 0.9, 0.12)
    assert blocks[-1].angle == 270


def test_parse_layout_without_special_tokens():
    """What llama-server returns when started WITHOUT --special (real output of MinerU2.5-Pro)."""
    raw = ("082 026 474 038header\n165 080 833 104title\n130 148 836 204text\n145 255 853 343table\n"
           "130 386 412 413equation\n156 438 705 609image\n130 619 668 634image_caption\n861 962 915 973page_number")
    blocks = mineru.parse_layout(raw)
    assert [b.type for b in blocks] == ["header", "title", "text", "table", "equation", "image",
                                         "image_caption", "page_number"]
    assert blocks[3].bbox == (0.145, 0.255, 0.853, 0.343)


def test_otsl_to_html_spans():
    otsl = ("<fcel>Ano<fcel>Receita<lcel><nl>"
            "<ucel><fcel>2024<fcel>2025<nl>"
            "<fcel>Total<fcel>10<fcel>12<nl>")
    html = mineru.otsl_to_html(otsl)
    assert html.startswith("<table>") and html.endswith("</table>")
    assert '<td rowspan="2">Ano</td>' in html and '<td colspan="2">Receita</td>' in html
    assert html.count("<tr>") == 3 and "<td>Total</td><td>10</td><td>12</td>" in html
    assert mineru.otsl_to_html("<table><tr><td>x</td></tr></table>") == "<table><tr><td>x</td></tr></table>"
    assert "&lt;b&gt;" in mineru.otsl_to_html("<fcel><b>x</b><nl>") or "<b>" not in mineru.otsl_to_html("<fcel>&<nl>")


def test_crop_block_rotation_padding_upscale():
    page = Image.new("RGB", (1000, 2000), "white")
    ImageDraw.Draw(page).rectangle([100, 100, 199, 149], fill="black")      # 100×50 block
    b = mineru.Block("text", (0.1, 0.05, 0.2, 0.075))
    assert mineru.crop_block(page, b).size == (100, 50)
    b.angle = 90
    assert mineru.crop_block(page, b).size == (50, 100)                    # rotated (expand)
    strip = mineru.Block("text", (0.0, 0.0, 1.0, 0.005))                   # 1000×10 → ratio 100 > 50
    c = mineru.crop_block(page, strip)
    assert c.size[0] / c.size[1] <= 50 and min(c.size) >= 20
    tiny = mineru.Block("text", (0.0, 0.0, 0.01, 0.005))                   # 10×10 → upscaled to ≥ 28
    assert min(mineru.crop_block(page, tiny).size) >= 28


def test_assemble_markdown():
    B = mineru.Block
    blocks = [B("header", (0, 0, 1, .05), content="Cabeçalho"),
              B("doc_title", (0, 0, 1, .1), content="Relatório\nAnual"),
              B("text", (0, .1, 1, .2), content="Primeira parte da fra-"),
              B("text", (0, .2, 1, .3), merge_prev=True, content="se continua."),
              B("table", (0, .3, 1, .4), content="<fcel>a<fcel>b<nl>"),
              B("equation", (0, .4, 1, .5), content="\\[ E = mc^2 \\]"),
              B("formula_number", (0, .4, 1, .5), content="(1)"),
              B("image", (0, .5, 1, .6), figure="images/x_p1_fig7.png"),
              B("code", (0, .6, 1, .7), content="print(1)"),
              B("page_number", (0, .95, 1, 1), content="3")]
    md = mineru.assemble_markdown(blocks)
    assert md.startswith("# Relatório Anual")
    assert "Primeira parte da frase continua." in md
    assert "<table><tr><td>a</td><td>b</td></tr></table>" in md
    assert "$$\nE = mc^2 \\tag{1}\n$$" in md
    assert "![image](images/x_p1_fig7.png)" in md and "```\nprint(1)\n```" in md
    assert "Cabeçalho" not in md and "\n3" not in md


def _fake_request(answers: dict, calls: list):
    async def request(img, prompt, sampling, max_tokens):
        calls.append((prompt, img.size, dict(sampling)))
        ans = answers[prompt]
        text, finish = ans.pop(0) if isinstance(ans, list) else (ans, "stop")
        return text, {"finish_reason": finish, "total_tokens": 10, "completion_tokens": 5,
                      "processing_time_sec": 0.1}
    return request


def test_run_page_two_steps():
    page = Image.new("RGB", (1000, 1400), "white")
    calls, figs = [], []
    layout = ("<|box_start|>100 50 900 120<|box_end|><|ref_start|>title<|ref_end|>"
              "<|box_start|>100 150 900 400<|box_end|><|ref_start|>text<|ref_end|>"
              "<|box_start|>100 420 900 600<|box_end|><|ref_start|>table<|ref_end|>"
              "<|box_start|>100 620 900 900<|box_end|><|ref_start|>chart<|ref_end|>"
              "<|box_start|>100 950 900 990<|box_end|><|ref_start|>page_number<|ref_end|>")
    req = _fake_request({mineru.LAYOUT_PROMPT: layout,
                         "\nText Recognition:": [("Título", "stop"), ("x " * 50, "length"), ("Texto final.", "stop")],
                         "\nTable Recognition:": "<fcel>1<fcel>2<nl>"}, calls)
    res = asyncio.run(mineru.run_page(page, req, save_figure=lambda im, i: figs.append(im.size) or f"images/f{i}.png"))
    assert calls[0][0] == mineru.LAYOUT_PROMPT and calls[0][1] == (1036, 1036)
    assert [c[0] for c in calls[1:]] == ["\nText Recognition:", "\nText Recognition:", "\nText Recognition:",
                                         "\nTable Recognition:"]
    assert calls[3][2]["frequency_penalty"] == 0.3                 # retry after truncation
    assert calls[4][2]["frequency_penalty"] == 0.005               # table sampling
    assert res.text == ("## Título\n\nTexto final.\n\n<table><tr><td>1</td><td>2</td></tr></table>"
                        "\n\n![chart](images/f3.png)")
    assert figs == [(800, 392)] and res.status == "ok"
    assert res.stats["attempts"] == 2 and len(res.stats["blocks"]) == 5


def test_run_page_falls_back_when_layout_fails():
    calls = []
    req = _fake_request({mineru.LAYOUT_PROMPT: [("nonsense", "stop"), ("still nothing", "stop")],
                         "\nText Recognition:": "Página inteira."}, calls)
    res = asyncio.run(mineru.run_page(Image.new("RGB", (800, 1000)), req))
    assert res.text == "Página inteira." and res.status == "partial" and "single text block" in res.warning
    assert calls[1][2]["temperature"] == 0.1 and calls[2][1] == (800, 1000)


# ── Engines through the real DocumentProcessor ────────────────────────────────

@pytest.fixture
def pdf(tmp_path):
    p = tmp_path / "doc.pdf"
    Image.new("RGB", (595, 842), "white").save(p, resolution=72)
    return p


def test_paddleocr_page_mode(pdf, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "engine", "paddleocr_vl")
    proc, svc = make_processor([("```\nTexto da página\n```", "stop")])
    img, text, stats = asyncio.run(proc.process_single_page(pdf, 1, tmp_path / "img"))
    assert text == "Texto da página" and stats["engine"] == "paddleocr_vl" and stats["status"] == "ok"
    _, prompt, temp = svc.calls[0]
    assert prompt == "OCR:" and temp == 0.0
    w, h = svc.kwargs[0]["sent_size"]
    assert w * h <= 1003520
    assert svc.kwargs[0]["overrides"]["repeat_penalty"] == 1.0
    assert "rotation_applied" in stats and stats["rotation_applied"] == 0


def test_glm_ignores_yaml_and_rotation(pdf, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "engine", "glm_ocr")
    rot = "---\nis_rotation_valid: False\nrotation_correction: 90\n---\nTexto"
    proc, svc = make_processor([(rot, "stop")])
    _, text, stats = asyncio.run(proc.process_single_page(pdf, 1, tmp_path / "img"))
    assert len(svc.calls) == 1 and svc.calls[0][1] == "Text Recognition:"
    assert stats["rotation_applied"] == 0 and text.endswith("Texto")


def test_mineru_through_document_processor(pdf, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "engine", "mineru")
    layout = ("<|box_start|>100 100 900 300<|box_end|><|ref_start|>text<|ref_end|>"
              "<|box_start|>100 400 900 700<|box_end|><|ref_start|>image<|ref_end|>")

    class Svc(FakeOCRService):
        async def process_image(self, image, prompt=None, temperature=None, **kw):
            self.script = [(layout, "stop")] if "Layout" in prompt else [("Olá mundo.", "stop")]
            return await super().process_image(image, prompt, temperature, **kw)

    from document_processor import DocumentProcessor
    proc = DocumentProcessor(Svc([]), dpi=72)
    img_dir = tmp_path / "img"
    _, text, stats = asyncio.run(proc.process_single_page(pdf, 1, img_dir, prompt="ignored"))
    assert text.startswith("Olá mundo.") and "![image](images/doc_p1_fig2.png)" in text
    assert (img_dir / "doc_p1_fig2.png").exists()
    assert stats["engine"] == "mineru" and stats["status"] == "ok" and len(stats["blocks"]) == 2


# ── Message order (text before image for olmOCR 2) ───────────────────────────

def _capture_request(engine_id, monkeypatch):
    import asyncio
    from PIL import Image as _Img
    import ocr_service
    from config import config as _cfg
    monkeypatch.setattr(_cfg, "engine", engine_id)
    svc = ocr_service.OCRService(base_url="http://127.0.0.1:9/v1")
    seen = {}

    async def fake_exec(kwargs):
        seen.update(kwargs)
        return None
    monkeypatch.setattr(svc, "_execute_completion", fake_exec)
    asyncio.run(svc.process_image(_Img.new("RGB", (300, 400), "white"), prompt="P"))
    return [part["type"] for part in seen["messages"][0]["content"]]


def test_olmocr_sends_text_before_image(monkeypatch):
    # Official allenai/olmocr pipeline.py builds [text, image_url]; the olmOCR 2 report
    # standardized on "text first" after finding a train/inference order mismatch.
    assert engines.ENGINES["olmocr"].text_first is True
    assert _capture_request("olmocr", monkeypatch) == ["text", "image_url"]


def test_other_engines_keep_image_first(monkeypatch):
    for eid in ("mineru", "paddleocr_vl", "glm_ocr"):
        assert engines.ENGINES[eid].text_first is False
        assert _capture_request(eid, monkeypatch) == ["image_url", "text"]
