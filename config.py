"""Centralized application configuration.

settings.json (in the project folder) holds two sections:

    "shared":   run settings (sampling, max tokens, seed …) — identical on every
                computer, so experiments stay comparable;
    "machines": one profile per computer name with that computer's paths and
                hardware settings (GPU layers, context, parallel slots, port).

Paths are resolved with this precedence (see paths.py):
    environment variable  >  this computer's profile  >  auto-detection
"""
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import paths
from paths import PATH_FIELDS, PROJECT_DIR

SETTINGS_FILE = Path(os.getenv("SETTINGS_FILE", PROJECT_DIR / "settings.json"))

# Hardware-dependent → stored per computer
MACHINE_FIELDS = (
    "server_path", "model_path", "mmproj_path", "poppler_default_path", "data_dir",
    "server_port", "gpu_layers", "context_length", "parallel_slots", "kv_unified", "batch_size",
    "recent_folders", "engine",
)
# Run settings → shared by all computers
SHARED_FIELDS = (
    "max_tokens", "temperature", "top_p", "top_k", "repeat_penalty", "min_p", "seed",
    "model_name_hint", "language", "image_format", "image_quality", "temperature_by_attempt",
    "max_rotation_retries", "detect_repetition", "crop_figures",
)

# One-click profiles (Settings → Basic). Anything else = "custom".
PRESETS = {
    # Official olmOCR behaviour: lossless image, up to 8 attempts with rising temperature.
    "quality": {"image_format": "png", "temperature_by_attempt": (0.1, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9, 1.0),
                "max_rotation_retries": 3, "max_tokens": 8000, "detect_repetition": True},
    # Smaller JPEG payload, at most 2 attempts, shorter outputs.
    "fast": {"image_format": "jpeg", "image_quality": 85, "temperature_by_attempt": (0.1, 0.5),
             "max_rotation_retries": 1, "max_tokens": 6000, "detect_repetition": True},
    # Deterministic: temperature 0 + fixed seed, one attempt → identical output on re-runs.
    "reproducible": {"image_format": "png", "temperature_by_attempt": (0.0,), "max_rotation_retries": 3,
                     "max_tokens": 8000, "seed": 42, "detect_repetition": True},
}


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class AppConfig:
    """Single source of truth for all application settings."""

    # ── llama-server executable & model (no machine-specific defaults: they
    #    come from env vars, this computer's profile, or auto-detection) ─────
    server_path: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    # OCR model engine (see engines.py): "auto" = from the model file name, or
    # "olmocr" | "mineru" | "paddleocr_vl" | "glm_ocr"
    engine: str = "auto"
    # Auto-detection looks for GGUF files whose name contains this text
    # (empty = any supported OCR model: olmocr, mineru, paddleocr, glm-ocr).
    model_name_hint: str = ""
    # Interface language: "pt" (Português) or "en" (English)
    language: str = "pt"

    # ── Server binding ─────────────────────────────────────────────────────
    # 127.0.0.1 = only this computer can reach the model (documents never cross
    # the network). Set LLAMA_HOST=0.0.0.0 only if a Docker container must reach
    # it — and then also set LLAMA_API_KEY so other machines on the LAN can't use it.
    server_host: str = field(default_factory=lambda: os.getenv("LLAMA_HOST", "127.0.0.1"))
    server_port: int = 1234
    # Whether this app starts/stops llama-server itself. Must be False inside
    # Docker (a Linux container cannot launch the Windows llama-server.exe).
    manage_server: bool = field(default_factory=lambda: _env_bool("MANAGE_SERVER", True))
    auto_start: bool = True
    api_key: str = field(default_factory=lambda: os.getenv("LLAMA_API_KEY", ""))

    # ── API URL (container overrides this via env var) ─────────────────────
    api_url: str = field(default_factory=lambda: os.getenv(
        "API_URL", "http://127.0.0.1:1234/v1"
    ))
    api_timeout: float = 600.0

    # ── Hardware / Performance ─────────────────────────────────────────────
    gpu_layers: int = -1              # -ngl: -1 = offload ALL layers
    flash_attention: bool = True
    context_length: int = 25000       # -c (TOTAL, shared by all slots when kv_unified)
    # Pages processed at the same time (= llama-server slots). Each page needs
    # ~1.5k image tokens + prompt + up to max_tokens of output.
    parallel_slots: int = 2           # --parallel
    # Shared KV cache across slots. Without it, llama-server splits -c evenly
    # between slots (25000 / 4 slots = 6250 tokens per page → truncated pages).
    # llama-server only enables it automatically when --parallel is left on auto.
    kv_unified: bool = True           # --kv-unified
    batch_size: int = 2048            # -b (prompt eval batch)

    # ── Sampling defaults (sent per-request) ───────────────────────────────
    # 8000 = official olmOCR pipeline value; 3000 truncated dense pages.
    max_tokens: int = 8000
    temperature: float = 0.1
    top_p: float = 0.95
    top_k: int = 40
    # 1.0 = no penalty: penalties damage legitimately repetitive OCR output
    # (HTML table tags, digits). Loops are handled by temperature retries.
    repeat_penalty: float = 1.0
    min_p: float = 0.05
    seed: int = 42                    # fixed seed → reproducible runs (-1 = random)

    # ── OCR pipeline ───────────────────────────────────────────────────────
    data_dir: str = "data"            # relative paths are relative to the project folder
    # Document folders processed recently on this computer (History looks for runs there too)
    recent_folders: list = field(default_factory=list)
    poppler_default_path: str = ""    # empty = pdftoppm is on PATH
    default_dpi: int = 200            # minimum render DPI (image is then resized to 1288 px)
    min_dpi: int = 72
    max_dpi: int = 300
    image_format: str = "png"         # "png" (lossless, as in olmOCR) or "jpeg"
    image_quality: int = 90           # JPEG only
    output_folder_name: str = "Markdown_Outputs"
    images_folder_name: str = "images"

    # Anchoring OFF by default: the official olmOCR 2 pipeline sends the image
    # with the v4 YAML prompt only — the model was not trained with anchor text.
    use_anchoring: bool = False
    anchor_block_template: str = "\n\nRAW_TEXT_START\n{anchor_text}\nRAW_TEXT_END"

    # Retry policy — one attempt per entry (same schedule as official olmOCR).
    temperature_by_attempt: tuple = (0.1, 0.1, 0.2, 0.3, 0.5, 0.8, 0.9, 1.0)
    max_rotation_retries: int = 3
    detect_repetition: bool = True
    crop_figures: bool = True
    write_run_log: bool = True

    # Official olmOCR 2 prompt (build_no_anchoring_v4_yaml_prompt). The model
    # answers with YAML front matter (--- ... ---) followed by the page text.
    ocr_prompt_fallback: str = (
        "Attached is one page of a document that you must process. "
        "Just return the plain text representation of this document as if you were reading it naturally. "
        "Convert equations to LateX and tables to HTML.\n"
        "If there are any figures or charts, label them with the following markdown syntax "
        "![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
        "Return your output as markdown, with a front matter section on top specifying values "
        "for the primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters."
    )

    # Where each path's value came from: "env" | "profile" | "auto-detected" | "default" | "missing"
    path_sources: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.load_settings()
        self._apply_env_overrides()
        # "localhost" first resolves to IPv6 ::1 on Windows; llama-server/LM Studio listen on
        # IPv4 only, and each failed IPv6 attempt costs ~2 s before the IPv4 fallback.
        self.api_url = self.api_url.replace("://localhost:", "://127.0.0.1:")
        if not os.getenv("API_URL"):
            # The port is saved per computer; the URL must follow it after a restart
            self.api_url = f"http://127.0.0.1:{self.server_port}/v1"
        self.autodetect_missing(full_scan=False)   # fast checks only; the UI can run a full scan
        self._resolve_paths()

    # ── Path handling ──────────────────────────────────────────────────────

    @property
    def machine(self) -> str:
        return paths.machine_id()

    def _apply_env_overrides(self) -> None:
        for name, (env, _kind) in PATH_FIELDS.items():
            v = os.getenv(env)
            if v:
                setattr(self, name, v)
                self.path_sources[name] = "env"

    def _resolve_paths(self) -> None:
        for name in PATH_FIELDS:
            setattr(self, name, paths.resolve(getattr(self, name)))

    def path_ok(self, name: str) -> bool:
        if name == "poppler_default_path":
            return paths.poppler_ok(self.poppler_default_path)
        if name == "server_path":
            return paths.is_native_executable(paths.resolve(self.server_path))
        return paths.is_valid(PATH_FIELDS[name][1], getattr(self, name))

    def missing_paths(self) -> list[str]:
        """Required paths that don't exist on this computer."""
        req = ["server_path", "model_path", "mmproj_path", "poppler_default_path"] if self.manage_server \
            else ["poppler_default_path"]
        return [n for n in req if not self.path_ok(n)]

    def autodetect_missing(self, full_scan: bool = False) -> list[str]:
        """Fills invalid, non-env paths from auto-detection. Returns the names it filled."""
        filled = []

        def take(name: str, value: str) -> None:
            setattr(self, name, value)
            self.path_sources[name] = "auto-detected"
            filled.append(name)

        def needs(name: str) -> bool:
            return self.path_sources.get(name) != "env" and not self.path_ok(name)

        if self.manage_server and needs("server_path"):
            found = paths.find_llama_server(full_scan)
            if found:
                take("server_path", found[0])
        if self.manage_server and (needs("model_path") or needs("mmproj_path")):
            import engines
            hints = engines.ENGINES[self.engine].hints if self.engine in engines.ENGINES else self.detection_hints
            pairs = paths.find_model_pairs(hints, full_scan)
            if needs("model_path") and pairs:
                take("model_path", pairs[0].model)
            if needs("mmproj_path"):
                same = [p for p in pairs if p.model == self.model_path and p.mmproj]
                if same:
                    take("mmproj_path", same[0].mmproj)
        if needs("poppler_default_path"):
            found = paths.find_poppler(full_scan)
            if found:
                take("poppler_default_path", found[0])
        if not self.path_ok("data_dir") and self.path_sources.get("data_dir") != "env":
            try:
                Path(paths.resolve(self.data_dir or "data")).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        for name in PATH_FIELDS:
            self.path_sources.setdefault(name, "default" if self.path_ok(name) else "missing")
            if not self.path_ok(name) and self.path_sources[name] not in ("env",):
                self.path_sources[name] = "missing"
        self._resolve_paths()
        return filled

    # ── Derived values ─────────────────────────────────────────────────────

    @property
    def active_engine(self):
        import engines
        return engines.resolve(self.engine, self.model_path)

    @property
    def ocr_prompt(self) -> str:
        """Default prompt of the active engine (olmOCR: the official v4 YAML prompt)."""
        return self.active_engine.default_prompt

    @property
    def detection_hints(self) -> tuple:
        import engines
        return (self.model_name_hint.lower(),) if self.model_name_hint.strip() else engines.ALL_HINTS

    @property
    def model_name(self) -> str:
        """Model identifier recorded in logs (llama-server serves a single model)."""
        return Path(self.model_path).name if self.model_path else "unknown"

    def tokens_needed_per_page(self) -> int:
        """~1.5k image tokens (1288 px page) + ~0.5k prompt + max_tokens output."""
        return self.max_tokens + 2000

    def context_warning(self) -> str:
        """Returns a warning if the context cannot hold `parallel_slots` pages at once."""
        slots = max(1, self.parallel_slots)
        need = self.tokens_needed_per_page()
        per_slot = self.context_length if self.kv_unified else self.context_length // slots
        total_need = need * slots if self.kv_unified else need
        if (self.kv_unified and self.context_length < total_need) or (not self.kv_unified and per_slot < need):
            return (f"Context {self.context_length:,} is too small for {slots} parallel page(s): each page "
                    f"needs up to ~{need:,} tokens (max_tokens {self.max_tokens:,} + image + prompt). "
                    f"Use context ≥ {need * slots:,} or fewer parallel slots.")
        return ""

    # ── Server command ─────────────────────────────────────────────────────

    def get_server_command(self) -> list[str]:
        """Builds the llama-server CLI invocation list."""
        cmd = [
            self.server_path,
            "-m", self.model_path,
            "--host", self.server_host,
            "--port", str(self.server_port),
        ]
        if self.mmproj_path:
            cmd.extend(["--mmproj", self.mmproj_path])
        if self.gpu_layers is not None:
            cmd.extend(["-ngl", str(self.gpu_layers)])
        engine = self.active_engine
        flash = self.flash_attention if engine.flash_attention is None else engine.flash_attention
        cmd.extend(["--flash-attn", "on" if flash else "off"])
        if self.context_length > 0:
            cmd.extend(["-c", str(self.context_length)])
        if self.parallel_slots > 0:
            cmd.extend(["--parallel", str(self.parallel_slots)])
        if self.kv_unified:
            cmd.append("--kv-unified")
        if self.batch_size > 0:
            cmd.extend(["-b", str(self.batch_size)])
        if self.api_key:
            cmd.extend(["--api-key", self.api_key])
        import engines
        cmd.extend(engines.server_args(engine, self.model_path))   # e.g. GLM-OCR chat template
        return cmd

    # ── Persistence ────────────────────────────────────────────────────────

    @staticmethod
    def _read_file() -> dict:
        if not SETTINGS_FILE.exists():
            return {}
        try:
            # utf-8-sig: also accepts files saved "as UTF-8" by Notepad/PowerShell, which add a BOM
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8-sig"))
        except Exception as e:
            print(f"⚠️ Ignoring unreadable {SETTINGS_FILE}: {e}")
            return {}
        if "machines" not in data and "shared" not in data:
            # v1 (flat) file → migrate: paths/hardware belong to whichever computer opens it first
            data = {"version": 2,
                    "shared": {k: v for k, v in data.items() if k in SHARED_FIELDS},
                    "machines": {paths.machine_id(): {k: v for k, v in data.items() if k in MACHINE_FIELDS}}}
        return data

    def load_settings(self) -> None:
        data = self._read_file()
        for key, value in (data.get("shared") or {}).items():
            if key in SHARED_FIELDS:
                if key == "temperature_by_attempt" and isinstance(value, list):
                    value = tuple(float(v) for v in value) or (0.1,)
                if key == "model_name_hint" and str(value).lower() == "olmocr":
                    value = ""      # old default: would hide MinerU / PaddleOCR-VL / GLM-OCR from detection
                setattr(self, key, value)
        profile = (data.get("machines") or {}).get(paths.machine_id()) or {}
        for key, value in profile.items():
            if key in MACHINE_FIELDS:
                setattr(self, key, value)
                if key in PATH_FIELDS and value:
                    self.path_sources[key] = "profile"

    def save_settings(self) -> None:
        """Writes shared settings + THIS computer's profile; other computers' profiles are kept."""
        data = self._read_file() or {"version": 2}
        data["version"] = 2
        data["shared"] = {k: getattr(self, k) for k in SHARED_FIELDS}
        machines = data.setdefault("machines", {})
        profile = {}
        for k in MACHINE_FIELDS:
            v = getattr(self, k)
            if k in PATH_FIELDS:
                if self.path_sources.get(k) == "env":
                    continue                    # never bake env-var values into the file
                v = paths.portable(v)
            profile[k] = v
        machines[paths.machine_id()] = profile
        SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        for k in PATH_FIELDS:
            if self.path_sources.get(k) != "env":
                self.path_sources[k] = "profile" if self.path_ok(k) else "missing"

    def current_preset(self) -> str:
        """Name of the preset the current values match, or "custom"."""
        for name, values in PRESETS.items():
            if all((tuple(getattr(self, k)) if isinstance(v, tuple) else getattr(self, k)) == v
                   for k, v in values.items()):
                return name
        return "custom"

    def apply_preset(self, name: str) -> None:
        for k, v in PRESETS.get(name, {}).items():
            setattr(self, k, v)

    def known_machines(self) -> list[str]:
        return sorted((self._read_file().get("machines") or {}).keys())

    def as_dict(self) -> dict:
        d = asdict(self)
        if d.get("api_key"):
            d["api_key"] = "***"
        d["machine"] = self.machine
        return d


# Singleton
config = AppConfig()
