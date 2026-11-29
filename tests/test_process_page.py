"""① Processar: finding the PDFs (empty folder help, subfolders, recent folders)."""
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest  # noqa: E402

from config import config  # noqa: E402


def make_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 140), "white").save(path)
    return path


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(config, "manage_server", False)
    monkeypatch.setattr(config, "recent_folders", [])
    monkeypatch.setattr(config, "api_url", "http://127.0.0.1:9/v1")       # nothing listens: offline
    monkeypatch.setattr(config, "language", "pt")
    monkeypatch.setattr(config, "save_settings", lambda: None)

    def run(data_dir: Path, pending: str = "") -> AppTest:
        """One fresh script run. (Streamlit's AppTest cannot re-run after a click while the
        page has a segmented_control, so a click's effect is tested via `pending`, which is
        exactly what the button stores before rerunning.)"""
        monkeypatch.setattr(config, "data_dir", str(data_dir))
        at = AppTest.from_file("app.py", default_timeout=60)
        at.session_state["paths_checked"] = True
        at.session_state["llama_initialized"] = True
        if pending:
            at.session_state["_ocr_folder_pending"] = pending
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return at
    return run


def texts(at) -> str:
    return " ".join([m.value for m in at.markdown] + [i.value for i in at.info] + [w.value for w in at.warning])


def test_empty_folder_shows_where_and_what_to_do(app, tmp_path):
    data = tmp_path / "dist" / "olmOCR" / "data"            # the exe's (empty) data folder
    data.mkdir(parents=True)
    at = app(data)
    body = texts(at)
    assert "Procurando PDFs em:" in body and str(data) in body
    assert "Não há nenhum PDF em" in body and "arraste os PDFs" in body
    assert "arquivo(s) selecionado(s)" not in " ".join(c.value for c in at.caption)   # no file table


def test_pdfs_only_in_subfolder_offer_a_button(app, tmp_path):
    data = tmp_path / "data"
    make_pdf(data / "Lote 1" / "contrato.pdf")
    make_pdf(data / "Lote 1" / "Markdown_Outputs_2026" / "ignored.pdf")   # outputs are not counted
    make_pdf(data / "Lote 2" / "sub" / "a.pdf")
    at = app(data)
    assert "subpastas abaixo têm 2" in texts(at)
    labels = [b.label for b in at.button]
    assert "📁 Lote 1 — 1 PDF(s)" in labels and any(lbl.startswith("📁 Lote 2") for lbl in labels)
    import page_process
    below = page_process._pdfs_below(data)
    assert below == {data / "Lote 1": 1, data / "Lote 2" / "sub": 1}
    at2 = app(data, pending=str(data / "Lote 1"))                # = after clicking "📁 Lote 1"
    assert at2.session_state["ocr_folder"] == str(data / "Lote 1")
    assert "1** de 1 arquivo(s)" in " ".join(c.value for c in at2.caption)


def test_recent_folder_with_pdfs_is_suggested(app, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    elsewhere = tmp_path / "Documentos" / "Digitalizados"
    make_pdf(elsewhere / "x.pdf")
    monkeypatch.setattr(config, "recent_folders", [str(elsewhere)])
    at = app(data)
    btn = next(b for b in at.button if "Digitalizados" in b.label)
    assert "1 PDF(s)" in btn.label
    # the recent folder is also offered in the folder selector
    sel = next(s for s in at.selectbox if s.label == "Pasta")
    assert str(elsewhere) in sel.options or any("Digitalizados" in o for o in sel.options)
    at2 = app(data, pending=str(elsewhere))
    assert at2.session_state["ocr_folder"] == str(elsewhere)
    assert "1** de 1 arquivo(s)" in " ".join(c.value for c in at2.caption)
