# LIDOC

**Local document OCR** — a private, offline PDF → Markdown pipeline built on llama.cpp.
It runs several OCR models (olmOCR 2, MinerU2.5, PaddleOCR-VL, GLM-OCR) behind one interface, with review,
search and run-comparison tools.

Local PDF → Markdown extraction with vision-language OCR models (GGUF + mmproj) served by
**llama-server** (llama.cpp, e.g. the HIP/ROCm build for AMD GPUs). Nothing leaves the
machine: the model server binds to `127.0.0.1`, Streamlit telemetry is off, and no
external fonts/CDNs are loaded.

## Supported OCR models

The model is recognised from the GGUF file name (Settings → *Modelo de OCR* → Automático),
or can be chosen explicitly. Each one runs with its own prompts, image size, sampling and
server flags (`engines.py`).

| Model | Size | How it runs here | Notes |
|---|---|---|---|
| **olmOCR 2** (`allenai/olmOCR-2-7B-1025`) | 7B | 1 request/page, official v4 prompt, YAML front matter | Rotation correction, HTML tables, LaTeX, figure markup. |
| **MinerU2.5 / MinerU2.5-Pro** (the model behind **MinerU 4**) | 1.2B | **2 steps, MinerU protocol**: layout detection on a 1036×1036 copy, then one request per block (text / table / formula) on crops of the full page | Tables (OTSL→HTML with spans), `$$` formulas with `\tag`, headings, cropped figures; headers/footers/page numbers dropped; per-block rotation. |
| **PaddleOCR-VL-1.6** | 0.9B | 1 request/page, prompt `OCR:`, ≤ 1,003,520 px | Fast, strong text. Its official pipeline detects regions with PP-DocLayout (PaddlePaddle, not runnable in llama.cpp), so complex tables are weaker than in PaddleOCR. |
| **GLM-OCR** (`ggml-org/GLM-OCR-GGUF`) | 0.9B | 1 request/page, prompt `Text Recognition:` | Started with `--flash-attn off`; if the GGUF has no chat template (e.g. Ollama's conversion) a pass-through template is added automatically to avoid repetition loops. Same table caveat as PaddleOCR-VL. |

**Configurações → Baixar modelos** has, for each model, links to the project pages and a
**Verificar versão mais recente** button. The latest release is chosen from the version in the
repository name (e.g. MinerU2.5-Pro-**2605** > 2604, PaddleOCR-VL-**1.6** > 1.5) — not from the
Hub's modification date, which README edits change. Pick the quantization, click **Baixar**
(progress, speed, cancel; an interrupted download resumes), then **Usar este modelo** fills in
the paths, saves and restarts the server. Files go to `models\<repo>\` next to the program
(`LIDOC_MODELS_DIR` overrides; `HF_ENDPOINT` selects a Hugging Face mirror).

**Configurações → Baixar programas necessários** installs the two other pieces a new computer needs,
straight from their official GitHub releases (LIDOC does not redistribute them):

| Program | Source | Goes to |
|---|---|---|
| **llama-server** (llama.cpp) — CUDA 12.4 for NVIDIA, Vulkan for AMD / Intel / any GPU, or CPU | `ggml-org/llama.cpp` | `bin\llama-<backend>\` |
| **Poppler** for Windows (GPL) | `oschwartz10612/poppler-windows` | `poppler\<release>\` |

The right build for the detected GPU is pre-selected. Each download is verified against the SHA-256
published by GitHub and extracted with zip-slip protection; **Usar este** then fills in and saves the path.

These two features (models and programs) are the only ones that use the internet, only when clicked,
and no document is ever sent.

Models downloaded by hand also work: put the model **and** its `mmproj` file in a folder
(e.g. `models\` next to the exe); *Detectar automaticamente* lists every supported model it
finds, paired with its projector.
History records the engine of each run, so runs of different models can be compared side by side.

## Start with LIDOC.exe (Windows, recommended)

**Build once** (on any computer with Python 3.11+): double-click **`build_exe.bat`**.
It creates `dist\LIDOC\` (~210 MB) with `LIDOC.exe` — Python and all libraries are
inside, so that folder runs on computers **without Python**. Copy the whole folder.

**Run:** double-click **`LIDOC.exe`**. A console window shows the status and the browser
opens at `http://127.0.0.1:8501` (only reachable from this computer). Double-clicking it
again while it runs just reopens the browser. **Closing the window stops everything**,
including the llama-server it started (tied to the app with a Windows job object, so
it cannot be left running in the background holding GPU memory).

`settings.json`, `data\` and optionally `bin\llama-server.exe`, `models\…gguf` and a
Poppler folder go **next to `LIDOC.exe`** — then the folder is fully self-contained.

## Run from source

```bash
pip install -r requirements.txt      # Python 3.11+; Poppler must be installed (pdftoppm on PATH)
python launcher.py                   # or: streamlit run app.py
```

1. On the first start on a computer the app **searches for** llama-server, the olmOCR model +
   its mmproj, and Poppler. If everything is found it is saved for that computer and the
   server starts; otherwise a banner says what is missing.
2. **Configurações → Caminhos neste computador**: each path shows ✓/✗ and where it came from.
   Use **Procurar…** (native file dialog) or **Detectar automaticamente** (lists every install
   found, best first) → **Salvar**.
3. **① Processar** → pick a folder, tick the PDFs in the table → **Iniciar**.

## Using the app

The interface is in Portuguese by default (English in the sidebar → *Idioma*).

| Page | What it does |
|---|---|
| **① Processar** | Folder + table of PDFs (pages, size, *digital* or *digitalizado*) with checkboxes; time estimate from the previous run; live progress per document with time remaining; at the end: *Revisar resultados*, open folder, download .zip. |
| **② Revisar** | Page image (zoom 100–200 %) next to the extracted text at the same height; previous/next and a strip of nearby pages with status icons; filter **Só problemas** (failed, partial, rotated or retried pages) or **Corrigidas**; tabs Texto / Markdown / **Corrigir**. |
| **Buscar** | Full-text search, ignoring case and accents (`acao` finds *Ação*), `"exact phrases"`, in one run or all runs; *Abrir* jumps to the page. |
| **Histórico** | All previous runs (also after restarting); open, open folder, .zip; **compare two runs** (e.g. anchoring on/off, Q4_K_M × Q8_0): totals side by side, per-page text similarity and a word-level diff. |
| **Configurações** | Profile **Qualidade / Rápido / Reprodutível**, per-computer paths; *Avançado*: server, generation, pipeline. |
| **Avançado** | Test chat and server logs. |

**Corrections** made in *Revisar* are saved in `corrections/<document>/page_0001.md` inside the run
folder (the original model output is never changed). They are used by search, by the downloaded
`<document>.corrected.md`, and can serve as reference texts to measure OCR accuracy.

The sidebar shows the server state in plain words and a **🔒 100% local** check list that the app
verifies live (model server bound to this computer, inference URL local, interface not exposed,
Streamlit telemetry off, no external fonts/scripts).

Model output is rendered with a whitelist sanitizer (tables and basic formatting only), so text
coming from a document cannot inject scripts into the page.

## Running on several computers

`settings.json` keeps **one profile per computer** (by computer name) for paths and
hardware settings (GPU layers, context, slots, port), plus a **shared** section for run
settings (sampling, max tokens, seed) so results stay comparable everywhere. Copying the
project between computers never overwrites another computer's paths.

Path precedence: **environment variable** > **this computer's profile** > **auto-detection**.

| Variable | Path |
|---|---|
| `LLAMA_SERVER_PATH` | llama-server executable |
| `LLAMA_MODEL_PATH` / `LLAMA_MMPROJ_PATH` | model / projector `.gguf` |
| `POPPLER_PATH` | folder containing `pdftoppm` |
| `DATA_DIR` | documents folder |
| `LLAMA_MODELS_DIR` | extra folder searched for models |
| `LIDOC_MACHINE` | override the computer name used for the profile |

(The former `OLMOCR_MACHINE`, `OLMOCR_PORT`, `OLMOCR_MODELS_DIR`… names are still accepted.)

Paths may be relative to the project folder (a self-contained copy with
`bin/llama-server.exe` and `models/…` works on any computer), and may use `~` or
`%USERPROFILE%`. Auto-detection searches PATH, the project folder, LM Studio /
Hugging Face / llama.cpp model caches, and folders named `llama*`, `poppler*` or `models`
near the top of every drive. llama-server builds are ranked by: standalone before copies
bundled in other apps → backend matching this computer's GPU (HIP/Vulkan for AMD,
CUDA for NVIDIA) → newest.

Diagnose a computer from the terminal: `python paths.py` (prints everything it finds).

## Pipeline (per page)

1. Render with Poppler at the DPI that gives 1288 px on the longest side (per page size),
   resize to exactly 1288 px, encode as PNG — as in the official olmOCR pipeline.
2. Prompt = official olmOCR 2 prompt (`build_no_anchoring_v4_yaml_prompt`).
   Optional **anchoring** (off by default — olmOCR 2 was trained without it) appends the
   PDF's embedded text (pypdf, approximate coordinates) between `RAW_TEXT_START/END`.
3. Inference on llama-server (OpenAI-compatible streaming API).
4. Validation: answers that were truncated (`finish_reason=length`), looped, or errored are
   retried with temperatures 0.1 → 1.0. If the YAML front matter says
   `is_rotation_valid: false`, the page is rotated counter-clockwise by
   `rotation_correction` and re-run (max 3 rotation retries).
5. Output: front matter removed, figures cropped by the model's coordinates (alt text kept).

## Output (inside the processed folder)

```
Markdown_Outputs_YYYY-MM-DD_HH-MM-SS/
├── <document>.md       # written as soon as all pages of that PDF finish
├── images/             # cropped figures
├── run_config.json     # every setting + the exact llama-server command line
└── run_log.jsonl       # one record per page: text, status (ok/partial/failed),
                        # tokens, time, attempts, rotation, finish_reason, errors
```

Failed pages are marked as failed (never saved as empty successful pages).

## Context and parallel slots

Each page needs up to `max_tokens` (8000) + ~2000 tokens (image + prompt). With
`--kv-unified` (on by default here) the context is shared by all slots, so use
`context ≥ slots × 10000` (default: 2 slots, 25 000). Without it llama-server splits the
context evenly between slots (25 000 / 4 = 6 250 per page → truncated pages). The Settings
tab warns when the values don't fit.

## Docker (optional)

A Linux container cannot start the Windows `llama-server.exe`, so in Docker the app does
not manage the server (`MANAGE_SERVER=false`). Start llama-server on the host with
`--host 0.0.0.0 --api-key <key>`, then `LLAMA_API_KEY=<key> docker compose up --build`.
The dashboard is bound to `127.0.0.1:8501`.

## Tests

```bash
pip install pytest
python -m pytest tests -q     # offline: a fake model replays scripted answers (needs Poppler)
```
