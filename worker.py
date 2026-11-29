"""
Background worker for PDF processing.

All processing happens in a daemon thread so the Streamlit UI
stays responsive. The Streamlit page polls `drain_results()` every
few seconds instead of calling st.rerun() on every single page.

Module-level globals persist across Streamlit reruns (unlike session_state),
making this the correct place for long-running thread state.

Outputs per run (inside <pdf folder>/<output_folder_name>/):
  - <pdf stem>.md      written as soon as all pages of that PDF are finished
  - images/            exported figures
  - run_config.json    snapshot of every setting used in this run
  - run_log.jsonl      one JSON record per page (text, status, tokens, timings,
                       attempts, rotation, finish_reason, errors) — written
                       incrementally, so a crash never loses finished pages
"""
from __future__ import annotations

import asyncio
import json
import platform
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image  # type: ignore


# ── Shared result type ─────────────────────────────────────────────────────────

@dataclass
class PageResult:
    """Thread-safe payload for reporting OCR outcomes to the primary UI thread.

    Attributes:
        filename (str): The name of the source PDF.
        page_num (int): The 1-indexed page number.
        image (Optional[Image.Image]): The (rotation-corrected) render of the page.
        text (str): The extracted Markdown text.
        stats (Optional[dict]): Telemetry (tokens, time, attempts, status, ...).
        error_details (Optional[dict]): Diagnostics if processing failed.
    """
    filename: str
    page_num: int
    image: Optional[Image.Image]
    text: str
    stats: Optional[dict] = None
    error_details: Optional[dict] = None


# ── Module-level worker state ──────────────────────────────────────────────────

_thread: Optional[threading.Thread] = None
_stop_event: threading.Event = threading.Event()
_results_queue: queue.SimpleQueue = queue.SimpleQueue()

_progress: dict = {
    "current_file": "",
    "current_page": 0,
    "total_pages_current": 0,
    "files_done": 0,
    "total_files": 0,
    "pages_done": 0,
    "pages_failed": 0,
    "pages_partial": 0,
    "total_pages_all": 0,
    "done": True,
    "status": "",
    "error": None,
}
_progress_lock = threading.Lock()


# ── Public API ─────────────────────────────────────────────────────────────────

def start(
    pdf_files: list[Path],
    output_folder_name: str,
    dpi: int,
    poppler_path: str,
    prompt: str,
    use_anchoring: Optional[bool] = None,
) -> None:
    """Launches the background orchestration thread.

    Every setting is snapshotted here, so changing the UI while a batch runs
    cannot alter the configuration mid-run. Safe to call only when
    `is_running()` is False.
    """
    global _thread, _stop_event, _results_queue
    from config import config  # type: ignore

    if use_anchoring is None:
        use_anchoring = config.use_anchoring

    _stop_event = threading.Event()
    _results_queue = queue.SimpleQueue()
    with _progress_lock:
        _progress.update({
            "current_file": "",
            "current_page": 0,
            "total_pages_current": 0,
            "files_done": 0,
            "total_files": len(pdf_files),
            "pages_done": 0,
            "pages_failed": 0,
            "pages_partial": 0,
            "total_pages_all": 0,
            "done": False,
            "status": "Starting…",
            "error": None,
            # Lets the UI find the live run on disk even after a browser reload
            "output_dir": str(pdf_files[0].parent / output_folder_name) if pdf_files else "",
            "started_at": time.time(),
            "ended_at": None,
            "files": [p.name for p in pdf_files],
            "stopped": False,
        })

    _thread = threading.Thread(
        target=_worker_main,
        args=(pdf_files, output_folder_name, dpi, poppler_path, prompt, bool(use_anchoring)),
        daemon=True,
        name="ocr-worker",
    )
    _thread.start()


def stop() -> None:
    """Triggers the cancellation token, halting worker execution cleanly."""
    _stop_event.set()
    _update_progress(stopped=True)


def is_running() -> bool:
    """True while the background orchestration thread is alive."""
    return _thread is not None and _thread.is_alive()


def get_progress() -> dict:
    """Thread-safe snapshot of the current batch progress."""
    with _progress_lock:
        return dict(_progress)


def drain_results() -> list[PageResult]:
    """Retrieves all pending results from the communication queue (main thread only)."""
    results = []
    while not _results_queue.empty():
        try:
            results.append(_results_queue.get_nowait())
        except queue.Empty:
            break
    return results


# ── Run configuration snapshot ─────────────────────────────────────────────────

def build_run_config(dpi: int, poppler_path: str, prompt: str, use_anchoring: bool,
                     pdf_files: list[Path]) -> dict:
    """Collects every setting that can influence the output of a run."""
    from config import config  # type: ignore
    settings = config.as_dict()
    for key in ("ocr_prompt_fallback",):
        settings.pop(key, None)
    model = config.model_name
    if model == "unknown":
        # Server managed outside the app (e.g. Docker): record what the server reports
        try:
            from llama_service import llama_service
            reported = llama_service.get_models()
            if reported:
                model = reported[0].split("/")[-1]
        except Exception:
            pass
    return {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "backend": "llama-server (llama.cpp)",
        "engine": config.active_engine.id,
        "engine_label": config.active_engine.label,
        "model": model,
        "model_path": config.model_path,
        "mmproj_path": config.mmproj_path,
        "server_command": config.get_server_command(),
        "settings": settings,
        "api_url": config.api_url,
        "prompt": prompt,
        "use_anchoring": use_anchoring,
        "anchor_block_template": config.anchor_block_template if use_anchoring else None,
        "min_dpi": dpi,
        "target_longest_side_px": 1288,
        "image_format": config.image_format,
        "image_quality_jpeg": config.image_quality,
        "temperature_by_attempt": list(config.temperature_by_attempt),
        "max_rotation_retries": config.max_rotation_retries,
        "detect_repetition": config.detect_repetition,
        "crop_figures": config.crop_figures,
        "poppler_path": poppler_path,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "files": [p.name for p in pdf_files],
    }


# ── Internal worker ────────────────────────────────────────────────────────────

def create_output_directories(base_path, markdown_folder: str, images_folder: str) -> Tuple[Path, Path]:
    """Creates <base>/<markdown_folder>/<images_folder> and returns both paths."""
    markdown_dir = Path(base_path) / markdown_folder
    images_dir = markdown_dir / images_folder
    images_dir.mkdir(parents=True, exist_ok=True)
    return markdown_dir, images_dir


def list_pdf_files(folder_path) -> List[Path]:
    """Lists PDF files (non-recursive, sorted) in a folder."""
    folder = Path(folder_path)
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf")


def _update_progress(**kwargs) -> None:
    with _progress_lock:
        _progress.update(kwargs)


class _RunWriter:
    """Writes run_log.jsonl incrementally and assembles each PDF's Markdown file
    as soon as all of its pages are done. Thread-/task-safe via a lock."""

    def __init__(self, enabled_log: bool):
        self._lock = threading.Lock()
        self._enabled_log = enabled_log
        self._chunks: Dict[str, Dict[int, str]] = {}
        self._remaining: Dict[str, int] = {}
        self._md_path: Dict[str, Path] = {}
        self._log_path: Dict[str, Path] = {}

    def register(self, pdf: Path, n_pages: int, md_path: Path, log_path: Path) -> None:
        key = str(pdf)
        self._chunks[key] = {}
        self._remaining[key] = n_pages
        self._md_path[key] = md_path
        self._log_path[key] = log_path

    def record(self, pdf: Path, page_num: int, md_chunk: str, log_record: dict) -> bool:
        """Stores a finished page. Returns True if this completed the PDF."""
        key = str(pdf)
        with self._lock:
            if self._enabled_log:
                try:
                    with open(self._log_path[key], "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_record, ensure_ascii=False, default=str) + "\n")
                except Exception as e:
                    print(f"⚠️ Could not write run log: {e}")
            self._chunks[key][page_num] = md_chunk
            self._remaining[key] -= 1
            if self._remaining[key] == 0:
                self._write_md(key)
                return True
        return False

    def flush_all(self) -> None:
        """Writes whatever is available (used on stop/crash)."""
        with self._lock:
            for key, chunks in self._chunks.items():
                if chunks and self._remaining.get(key, 0) > 0:
                    self._write_md(key)

    def _write_md(self, key: str) -> None:
        try:
            with open(self._md_path[key], "w", encoding="utf-8") as f:
                for _, chunk in sorted(self._chunks[key].items()):
                    f.write(chunk)
        except Exception as e:
            print(f"⚠️ Could not write {self._md_path[key]}: {e}")


async def _process_page_task(
    pdf_path: Path,
    page_num: int,
    images_dir: Path,
    prompt: str,
    processor,
    use_anchoring: bool,
    writer: _RunWriter,
) -> None:
    """Processes one page and reports the outcome (success, partial, or failure).

    Retries live in exactly one place: DocumentProcessor.process_single_page
    (temperature escalation / rotation) plus tenacity in OCRService for transient
    network errors. No extra retry layer here.
    """
    from document_processor import PageProcessingError  # type: ignore

    if _stop_event.is_set():
        return

    t0 = time.time()
    try:
        image, text, stats = await processor.process_single_page(
            pdf_path, page_num, images_dir, prompt=prompt,
            stop_event=_stop_event, use_anchoring=use_anchoring,
        )
        error_details = None
    except InterruptedError:
        return
    except Exception as exc:
        tb = traceback.format_exc()
        stats = getattr(exc, "stats", {}) if isinstance(exc, PageProcessingError) else {}
        stats = dict(stats or {})
        stats["status"] = "failed"
        image, text = None, ""
        error_details = _build_error_details(exc, tb, pdf_path, page_num, processor.dpi, stats)

    status = stats.get("status", "ok")
    wall = round(time.time() - t0, 2)

    if status == "failed":
        md_chunk = (
            f"## Page {page_num}\n\n"
            f"> ⚠️ *Page could not be processed — {error_details['error']}*\n\n---\n\n"
        )
        ui_text = f"⚠️ Page {page_num} could not be processed.\n\nError: {error_details['error']}"
    else:
        warn = f"> ⚠️ *{stats['warning']}*\n\n" if stats.get("warning") else ""
        md_chunk = f"## Page {page_num}\n\n{warn}{text}\n\n---\n\n"
        ui_text = text

    log_record = {
        "file": pdf_path.name,
        "page": page_num,
        "status": status,
        "wall_time_sec": wall,
        "text": text,
        "error": error_details["error"] if error_details else None,
        **{k: v for k, v in stats.items() if k not in ("full_prompt", "anchor_text")},
        "anchor_chars": len(stats.get("anchor_text", "") or ""),
    }
    completed_pdf = writer.record(pdf_path, page_num, md_chunk, log_record)

    _results_queue.put(PageResult(
        filename=pdf_path.name,
        page_num=page_num,
        image=image,
        text=ui_text,
        stats=stats,
        error_details=error_details,
    ))

    with _progress_lock:
        _progress["pages_done"] += 1
        if status == "failed":
            _progress["pages_failed"] += 1
        elif status == "partial":
            _progress["pages_partial"] += 1
        if completed_pdf:
            _progress["files_done"] += 1
        _progress["current_file"] = pdf_path.name
        _progress["current_page"] = page_num


async def _worker_main_async(
    pdf_files: list[Path],
    output_folder_name: str,
    dpi: int,
    poppler_path: str,
    prompt: str,
    use_anchoring: bool,
) -> None:
    """Coordinates the batch run: count pages, prepare outputs, process pages
    concurrently (bounded by `parallel_slots`), write results incrementally."""
    writer: Optional[_RunWriter] = None
    try:
        from config import config  # type: ignore
        from document_processor import DocumentProcessor  # type: ignore
        from ocr_service import OCRService  # type: ignore

        # One shared client/processor: AsyncOpenAI is safe to share within one event loop.
        processor = DocumentProcessor(OCRService(), dpi=dpi, poppler_path=poppler_path)
        writer = _RunWriter(enabled_log=config.write_run_log)
        run_config = build_run_config(dpi, poppler_path, prompt, use_anchoring, pdf_files)

        total_pages_all = 0
        all_tasks: List[Tuple[Path, int, Path]] = []
        written_configs: set = set()

        _update_progress(status="Counting pages…")
        for pdf in pdf_files:
            if _stop_event.is_set():
                break
            n = await asyncio.to_thread(processor.get_pdf_page_count, pdf)
            if n <= 0:
                print(f"⚠️ Could not read page count for {pdf.name}; skipping.")
                continue
            total_pages_all += n

            markdown_dir, images_dir = create_output_directories(
                pdf.parent, output_folder_name, config.images_folder_name,
            )
            md_path = markdown_dir / f"{pdf.stem}.md"
            md_path.write_text("", encoding="utf-8")
            log_path = markdown_dir / "run_log.jsonl"
            writer.register(pdf, n, md_path, log_path)

            if config.write_run_log and markdown_dir not in written_configs:
                (markdown_dir / "run_config.json").write_text(
                    json.dumps(run_config, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
                written_configs.add(markdown_dir)

            for p in range(1, n + 1):
                all_tasks.append((pdf, p, images_dir))

        _update_progress(total_pages_all=total_pages_all, status="Processing…", error=None)

        # One in-flight page per llama-server slot.
        num_workers = max(1, int(config.parallel_slots or 1))
        semaphore = asyncio.Semaphore(num_workers)

        async def _bounded_task(t: Tuple[Path, int, Path]) -> None:
            async with semaphore:
                if _stop_event.is_set():
                    return
                pdf, p, img_dir = t
                await _process_page_task(
                    pdf_path=pdf, page_num=p, images_dir=img_dir, prompt=prompt,
                    processor=processor, use_anchoring=use_anchoring, writer=writer,
                )

        try:
            async with asyncio.TaskGroup() as tg:
                for task in all_tasks:
                    tg.create_task(_bounded_task(task))
        except Exception as e:
            if not _stop_event.is_set():
                _update_progress(error=f"Worker Error: {e}")

        _update_progress(status="Stopped" if _stop_event.is_set() else "Finished")

    except Exception as e:
        _update_progress(error=str(e), status="Crashed")
    finally:
        if writer is not None:
            writer.flush_all()
        _update_progress(done=True, ended_at=time.time())


def _worker_main(
    pdf_files: list[Path],
    output_folder_name: str,
    dpi: int,
    poppler_path: str,
    prompt: str,
    use_anchoring: bool,
) -> None:
    """Thread entry point wrapper that launches the asyncio event loop."""
    asyncio.run(_worker_main_async(pdf_files, output_folder_name, dpi, poppler_path, prompt, use_anchoring))


def _build_error_details(
    exc: Exception,
    tb: str,
    pdf_path: Path,
    page_num: int,
    dpi: int,
    stats: dict,
) -> dict:
    """Assembles a diagnostic payload for a failed page from the real telemetry
    collected during the attempts (no re-rendering, no placeholder values)."""
    from config import config  # type: ignore

    lms = config
    attempt_log = stats.get("attempt_log", []) or []
    outcomes = " | ".join(str(a.get("outcome", "")) for a in attempt_log)

    likely_causes = []
    if "finish_reason=length" in outcomes:
        likely_causes.append(
            f"🔴 Output hit max_tokens ({lms.max_tokens}) — dense page or repetition loop. "
            "Raise max tokens / context length in Settings."
        )
    if "repetition" in outcomes:
        likely_causes.append("🔴 Model fell into a repetition loop on every attempt.")
    if "APIConnectionError" in outcomes or "Connection" in str(exc):
        likely_causes.append("🔴 Could not reach llama-server — is it running (sidebar) with the model and mmproj loaded?")
    if "image" in str(exc).lower() and "mmproj" not in " ".join(config.get_server_command()):
        likely_causes.append("🔴 llama-server was started without --mmproj, so it cannot read images.")
    ctx_warn = config.context_warning()
    if ctx_warn:
        likely_causes.append("🟡 " + ctx_warn)
    if not likely_causes:
        likely_causes.append("🟡 API returned an error — see the attempt log and traceback below.")

    return {
        "error": str(exc),
        "traceback": tb,
        "file": pdf_path.name,
        "page": page_num,
        "dpi": stats.get("dpi", dpi),
        "image_raw": f"{stats.get('render_size', '?')} px",
        "image_sent": f"{stats.get('image_size', '?')} px",
        "jpeg_kb": f"{stats.get('image_kb', '?')} KB ({stats.get('image_format', '?')})",
        "attempt_log": attempt_log,
        "model": config.model_name,
        "context_length": lms.context_length or "(default)",
        "temperature": lms.temperature or "(default)",
        "top_p": lms.top_p or "(default)",
        "top_k": lms.top_k or "(default)",
        "likely_causes": likely_causes,
    }
