"""Tests for the logic behind Review / Search / History and the translations."""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import i18n  # noqa: E402
import runs  # noqa: E402


def make_run(base: Path, name="Markdown_Outputs_2026-01-01_10-00-00", pages=None, started="2026-01-01T10:00:00",
             anchoring=False) -> Path:
    d = base / name
    (d / "images").mkdir(parents=True)
    pages = pages or [
        ("a.pdf", 1, "ok", "# Relatório\n\nA ação foi aprovada pelo conselho."),
        ("a.pdf", 2, "partial", "Tabela <table><tr><td colspan=\"2\">x</td></tr></table>"),
        ("b.pdf", 1, "failed", ""),
    ]
    (d / "run_config.json").write_text(json.dumps({"started_at": started, "files": ["a.pdf", "b.pdf"],
                                                   "model": "olmOCR-Q4_K_M.gguf", "use_anchoring": anchoring,
                                                   "image_format": "png", "settings": {"seed": 42}}),
                                       encoding="utf-8")
    with open(d / "run_log.jsonl", "w", encoding="utf-8") as f:
        for file, page, status, text in pages:
            f.write(json.dumps({"file": file, "page": page, "status": status, "text": text,
                                "processing_time_sec": 2.0, "total_tokens": 100, "attempts": 1,
                                "error": "boom" if status == "failed" else None}) + "\n")
        f.write('{"file": "a.pdf", "page": 3, "sta')          # half-written line of a live run
    return d


def test_load_run_tolerates_partial_line_and_summarises(tmp_path):
    run = runs.load_run(make_run(tmp_path))
    assert [(p.file, p.page) for p in run.pages] == [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]
    s = run.summary()
    assert (s["pages"], s["ok"], s["partial"], s["failed"]) == (3, 1, 1, 1)
    assert run.source_dir == tmp_path and run.started.year == 2026
    assert [p.page for p in run.pages if p.is_problem] == [2, 1]


def test_search_ignores_case_and_accents_and_supports_phrases(tmp_path):
    run = runs.load_run(make_run(tmp_path))
    hits = runs.search([run], "ACAO aprovada")
    assert len(hits) == 1 and hits[0].page == 1
    assert "<mark>ação</mark>" in hits[0].snippet_html and "<mark>aprovada</mark>" in hits[0].snippet_html
    assert runs.search([run], '"pelo conselho"')[0].file == "a.pdf"
    assert runs.search([run], '"conselho pelo"') == []
    assert runs.search([run], "ação inexistente") == []


def test_search_snippet_is_plain_and_inert(tmp_path):
    d = make_run(tmp_path, pages=[("x.pdf", 1, "ok",
                                    "# Título\n\n<table><tr><td>valor</td></tr></table> palavra "
                                    "![Gráfico de pizza](images/x.png) **negrito** <script>alert(1)</script>")])
    hit = runs.search([runs.load_run(d)], "palavra")[0]
    s = hit.snippet_html
    assert "<script" not in s and "<table" not in s and "<td" not in s          # no raw tags
    assert "](" not in s and "!&#91;" not in s.replace("&#33;&#91;", "")        # no markdown image syntax left
    assert "Gráfico de pizza" in s and "Título" in s and "negrito" in s and "**" not in s
    assert runs.search([runs.load_run(d)], "grafico pizza")                      # figure descriptions are searchable
    assert not runs.search([runs.load_run(d)], "table")                         # tag names are not


def test_corrections_are_used_everywhere(tmp_path):
    d = make_run(tmp_path)
    runs.save_correction(d, "a.pdf", 1, "Texto corrigido à mão")
    run = runs.load_run(d)
    assert run.get("a.pdf", 1).final_text == "Texto corrigido à mão"
    assert runs.search([run], "corrigido")[0].page == 1
    assert "corrigido" in runs.doc_markdown(run, "a.pdf") and "aprovada" in runs.doc_markdown(run, "a.pdf", False)
    z = zipfile.ZipFile(io.BytesIO(runs.zip_run(run)))
    names = set(z.namelist())
    assert {"a.md", "a.corrected.md", "b.md", "run_log.jsonl", "run_config.json"} <= names
    assert any(n.startswith("corrections/") for n in names)
    runs.delete_correction(d, "a.pdf", 1)
    assert runs.load_run(d).get("a.pdf", 1).corrected is None


def test_sanitize_keeps_tables_and_blocks_scripts():
    dirty = ('<table><tr><td colspan="2" onclick="x()">ok</td></tr></table>'
             '<script>alert(1)</script><img src=x onerror=alert(1)><iframe src="http://e"></iframe>'
             '<b style="color:red">bold</b> > quote')
    clean = runs.sanitize_html(dirty)
    assert '<td colspan="2">ok</td>' in clean and "<b>bold</b>" in clean
    real_tags = re.findall(r"<[a-zA-Z/][^<>]*>", clean)
    assert not [tag for tag in real_tags if re.search(r"script|img|iframe|\bon\w+=|style=", tag, re.I)], real_tags
    # disallowed tags survive only as visible, inert text
    assert "&lt;script&gt;" in clean and "&lt;img src=x onerror=alert(1)&gt;" in clean and "> quote" in clean


def test_inline_images_embeds_figures_but_not_outside_files(tmp_path):
    d = make_run(tmp_path)
    Image.new("RGB", (4, 4), "red").save(d / "images" / "f.png")
    (tmp_path / "secret.png").write_bytes(b"x")
    out = runs.render_markdown_safe("![Gráfico](images/f.png) ![x](../secret.png)", d)
    assert 'src="data:image/png;base64,' in out and 'alt="Gráfico"' in out
    assert "secret" not in out.split("base64,")[0] and "*[x]*" in out


def test_compare_and_diff(tmp_path):
    a = runs.load_run(make_run(tmp_path, "run_a"))
    b = runs.load_run(make_run(tmp_path, "run_b", pages=[
        ("a.pdf", 1, "ok", "# Relatório\n\nA ação foi rejeitada pelo conselho."),
        ("a.pdf", 2, "ok", "Tabela <table><tr><td colspan=\"2\">x</td></tr></table>"),
    ]))
    rows = runs.compare_runs(a, b)
    assert [(r["file"], r["page"]) for r in rows] == [("a.pdf", 1), ("a.pdf", 2)]
    assert rows[0]["similarity"] < 100 and rows[1]["similarity"] == 100
    da, db = runs.diff_html(a.get("a.pdf", 1).text, b.get("a.pdf", 1).text)
    assert "<del>aprovada</del>" in da and "<ins>rejeitada</ins>" in db


def test_find_runs_newest_first(tmp_path):
    import os
    import time
    old = make_run(tmp_path / "lote1", "Markdown_Outputs_old")
    os.utime(old / "run_config.json")
    time.sleep(0.05)
    new = make_run(tmp_path / "lote2", "Markdown_Outputs_new")
    os.utime(new, None)
    found = runs.find_runs([tmp_path])
    assert set(found) == {old, new} and found[0] == new


def test_pdf_info_detects_scanned_and_digital(tmp_path):
    scanned = tmp_path / "scan.pdf"
    im = Image.new("RGB", (595, 842), "white")
    ImageDraw.Draw(im).text((50, 50), "image only", fill="black")
    im.save(scanned)
    info = runs.pdf_info(scanned)
    assert info["pages"] == 1 and info["kind"] == "scanned"
    digital = tmp_path / "digital.pdf"
    digital.write_bytes(_text_pdf("Texto digital com uma camada de texto selecionavel."))
    assert runs.pdf_info(digital)["kind"] == "digital"


def _text_pdf(text: str) -> bytes:
    """Minimal one-page PDF with real text (no extra dependencies)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>stream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


def test_estimate_seconds(tmp_path):
    run = runs.load_run(make_run(tmp_path))
    assert runs.estimate_seconds(10, run, slots=2) == pytest.approx(10 * 2.0 / 2)
    assert runs.estimate_seconds(10, None, 2) is None


# ── Translations ───────────────────────────────────────────────────────────────

def test_every_used_key_is_translated_in_both_languages():
    used = set()
    for f in ROOT.glob("*.py"):
        if f.name == "i18n.py":
            continue
        src = f.read_text(encoding="utf-8")
        # literal keys only: t("key") / t("key", x=…); concatenations like t("a." + b) are dynamic
        used |= set(re.findall(r"""\bt\(\s*["']([a-z0-9_.?-]+)["']\s*[,)]""", src))
    # keys built dynamically: t(f"prefix.{x}")
    dynamic_prefixes = {"nav.", "path.", "sb.status.", "kind.", "state.", "r.filter.", "r.badge.", "s.scope.",
                        "preset.", "st.p.", "st.src."}
    missing = [k for k in used if k not in i18n.TEXTS]
    assert not missing, f"keys used but not defined: {missing}"
    for key, entry in i18n.TEXTS.items():
        assert entry.get("pt") and entry.get("en"), f"{key} must have pt and en"
    for prefix in dynamic_prefixes:
        assert any(k.startswith(prefix) for k in i18n.TEXTS), prefix
    for k in ("ok", "partial", "failed", "corrected"):
        assert f"r.badge.{k}" in i18n.TEXTS
    for k in ("digital", "scanned", "mixed", "?"):
        assert f"kind.{k}" in i18n.TEXTS
    for k in ("quality", "fast", "reproducible", "custom"):
        assert f"preset.{k}" in i18n.TEXTS and f"preset.{k}_help" in i18n.TEXTS


def test_placeholders_match_between_languages():
    for key, entry in i18n.TEXTS.items():
        ph = [set(re.findall(r"{(\w+)", entry[lang])) for lang in ("pt", "en")]
        assert ph[0] == ph[1], f"{key}: {ph}"


def test_fmt_duration(monkeypatch):
    from config import config
    monkeypatch.setattr(config, "language", "pt")
    assert i18n.fmt_duration(42) == "42 s"
    assert i18n.fmt_duration(600) == "10 min"
    assert i18n.fmt_duration(3900) == "1 h 05 min"


def test_presets_roundtrip(tmp_path, monkeypatch):
    import config as config_module
    monkeypatch.setattr(config_module, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setenv("LIDOC_MACHINE", "PRESET-PC")
    c = config_module.AppConfig()
    assert c.current_preset() == "quality"
    c.apply_preset("reproducible")
    assert c.current_preset() == "reproducible" and c.temperature_by_attempt == (0.0,)
    c.save_settings()
    c2 = config_module.AppConfig()
    assert c2.current_preset() == "reproducible" and c2.temperature_by_attempt == (0.0,)
    c2.image_format = "jpeg"
    assert c2.current_preset() == "custom"


# ── CER / WER ────────────────────────────────────────────────────────────────

def _dp_lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def test_edit_distance_known_values():
    assert runs.edit_distance("kitten", "sitting") == 3
    assert runs.edit_distance("", "abc") == 3
    assert runs.edit_distance("abc", "") == 3
    assert runs.edit_distance("igual", "igual") == 0
    assert runs.edit_distance(["a", "b", "c"], ["a", "c"]) == 1


def test_edit_distance_matches_reference_dp_on_random_strings():
    import random
    rng = random.Random(7)
    for _ in range(300):
        a = "".join(rng.choice("abcà ") for _ in range(rng.randint(0, 40)))
        b = "".join(rng.choice("abcà ") for _ in range(rng.randint(0, 40)))
        assert runs.edit_distance(a, b) == _dp_lev(a, b), (a, b)


def test_edit_distance_long_text_is_fast():
    import time
    a = ("O processo administrativo foi instaurado em 2019. " * 200)
    b = a.replace("instaurado", "instaurada").replace("2019", "2O19")
    t0 = time.time()
    assert runs.edit_distance(a, b) == 400
    assert time.time() - t0 < 2


def test_normalize_ignores_markup_figures_and_spacing():
    raw = "# Título\n\n**Ação**  aprovada.\n\n![gráfico](images/x.png)\n<table><tr><td>1</td><td>2</td></tr></table>"
    assert runs.normalize_for_metrics(raw) == "Título Ação aprovada. 1 2"


def test_evaluate_run_cer_wer(tmp_path):
    d = make_run(tmp_path, pages=[
        ("a.pdf", 1, "ok", "A ação foi aprovada."),
        ("a.pdf", 2, "ok", "sem correção"),
    ])
    runs.save_correction(d, "a.pdf", 1, "A ação foi aprovada pelo conselho.")
    res = runs.evaluate_run(runs.load_run(d))
    assert res["summary"]["pages"] == 1                       # page 2 has no reference
    r = res["rows"][0]
    assert r["ref_words"] == 6 and r["word_edits"] == 3
    assert r["char_edits"] == len(" pelo conselho")
    assert res["summary"]["wer"] == pytest.approx(3 / 6)
    assert "a.pdf;1;ok" in runs.evaluation_csv(res)


def test_evaluate_run_without_corrections(tmp_path):
    res = runs.evaluate_run(runs.load_run(make_run(tmp_path)))
    assert res["summary"]["pages"] == 0 and res["rows"] == []


# ── Legibility classification ────────────────────────────────────────────────

def test_legibility_save_load_and_clear(tmp_path):
    d = make_run(tmp_path)
    runs.save_legibility(d, "a.pdf", 1, "partial")
    runs.save_legibility(d, "a.pdf", 2, "illegible")
    run = runs.load_run(d)
    assert run.get("a.pdf", 1).legibility == "partial"
    assert run.get("a.pdf", 2).legibility == "illegible"
    assert run.get("b.pdf", 1).legibility is None
    runs.save_legibility(d, "a.pdf", 2, None)
    assert runs.load_run(d).get("a.pdf", 2).legibility is None
    with pytest.raises(ValueError):
        runs.save_legibility(d, "a.pdf", 1, "talvez")


def test_evaluation_excludes_illegible_and_splits_by_class(tmp_path):
    d = make_run(tmp_path, pages=[
        ("a.pdf", 1, "ok", "texto certo"),
        ("a.pdf", 2, "ok", "texto qase certo"),
        ("a.pdf", 3, "ok", "lixo inventado pelo modelo"),
        ("a.pdf", 4, "ok", "sem referencia"),
    ])
    runs.save_correction(d, "a.pdf", 1, "texto certo")
    runs.save_correction(d, "a.pdf", 2, "texto quase certo")
    runs.save_correction(d, "a.pdf", 3, "x")                 # has a correction but is illegible
    runs.save_legibility(d, "a.pdf", 1, "legible")
    runs.save_legibility(d, "a.pdf", 2, "partial")
    runs.save_legibility(d, "a.pdf", 3, "illegible")
    res = runs.evaluate_run(runs.load_run(d))
    sm = res["summary"]
    assert sm["pages"] == 2                                   # illegible page left out of CER/WER
    assert {r["page"] for r in res["rows"]} == {1, 2}
    assert sm["by_legibility"]["legible"]["cer"] == 0
    assert sm["by_legibility"]["partial"]["cer"] == pytest.approx(1 / len("texto quase certo"))
    assert sm["classified"] == {"legible": 1, "partial": 1, "illegible": 1}
    assert sm["classified_total"] == 3
    assert sm["illegible_output_chars_mean"] == len("lixo inventado pelo modelo")
    assert "legibility" in runs.evaluation_csv(res).splitlines()[0]
    assert ";partial;" in runs.evaluation_csv(res)


def test_wilson_interval():
    lo, hi = runs.wilson_interval(0, 10)
    assert lo == 0 and 0.27 < hi < 0.29
    lo, hi = runs.wilson_interval(5, 10)
    assert lo == pytest.approx(1 - hi)
    assert runs.wilson_interval(0, 0) == (0.0, 0.0)


def test_zip_includes_legibility(tmp_path):
    d = make_run(tmp_path)
    runs.save_legibility(d, "a.pdf", 1, "legible")
    names = zipfile.ZipFile(io.BytesIO(runs.zip_run(runs.load_run(d)))).namelist()
    assert "legibility.json" in names
