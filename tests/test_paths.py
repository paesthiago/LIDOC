"""Tests for per-computer path handling (paths.py + config profiles)."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as config_module  # noqa: E402
import paths  # noqa: E402
from config import AppConfig  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""


def fake_exe_bytes() -> bytes:
    """Smallest file that passes paths.is_native_executable on x64 Windows (MZ + PE header)."""
    head = bytearray(0x48)
    head[:2] = b"MZ"
    head[0x3C:0x40] = (0x40).to_bytes(4, "little")
    head[0x40:0x44] = b"PE\x00\x00"
    head[0x44:0x46] = (0x8664).to_bytes(2, "little")
    return bytes(head)


def touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(fake_exe_bytes() if p.suffix.lower() == ".exe" else b"x")
    return p


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated settings file, machine name and model dir; no inherited path env vars."""
    for var in ("LLAMA_SERVER_PATH", "LLAMA_MODEL_PATH", "LLAMA_MMPROJ_PATH", "POPPLER_PATH", "DATA_DIR",
                "MANAGE_SERVER"):
        monkeypatch.delenv(var, raising=False)
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(config_module, "SETTINGS_FILE", settings)
    monkeypatch.setenv("LIDOC_MACHINE", "PC-A")
    monkeypatch.setenv("LLAMA_MODELS_DIR", str(tmp_path / "models"))
    return tmp_path, settings


# ── paths.py ───────────────────────────────────────────────────────────────────

def test_relative_paths_are_project_relative_and_portable():
    rp = paths.resolve("models/x.gguf")
    assert Path(rp) == paths.PROJECT_DIR / "models" / "x.gguf"
    assert paths.portable(rp) == "models/x.gguf"
    outside = str(Path(paths.PROJECT_DIR).anchor) + "elsewhere"
    assert paths.portable(outside) == outside


def test_env_vars_and_home_are_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("MY_MODELS", str(tmp_path))
    assert paths.resolve("$MY_MODELS/a.gguf") == os.path.normpath(str(tmp_path / "a.gguf"))
    assert paths.resolve("~/a.gguf") == os.path.normpath(str(Path.home() / "a.gguf"))
    assert paths.resolve('"C:\\quoted path"') == os.path.normpath("C:\\quoted path") or os.name != "nt"


def test_model_pairs_prefer_q4km_and_f16_projector(env):
    tmp, _ = env
    d = tmp / "models" / "lmstudio-community" / "olmOCR-2-7B-1025-GGUF"
    touch(d / "olmOCR-2-7B-1025-Q8_0.gguf")
    touch(d / "olmOCR-2-7B-1025-Q4_K_M.gguf")
    touch(d / "mmproj-olmOCR-2-7B-1025-Q8_0.gguf")
    touch(d / "mmproj-olmOCR-2-7B-1025-F16.gguf")
    touch(tmp / "models" / "other" / "llama-3-8b-Q4_K_M.gguf")      # not olmOCR → ignored
    pairs = paths.find_model_pairs("olmocr")
    assert [Path(p.model).name for p in pairs] == ["olmOCR-2-7B-1025-Q4_K_M.gguf", "olmOCR-2-7B-1025-Q8_0.gguf"]
    assert Path(pairs[0].mmproj).name == "mmproj-olmOCR-2-7B-1025-F16.gguf"


def test_model_without_projector_is_flagged(env):
    tmp, _ = env
    touch(tmp / "models" / "x" / "olmOCR-2-7B-Q4_K_M.gguf")
    pairs = paths.find_model_pairs("olmocr")
    assert pairs and pairs[0].mmproj == "" and "no mmproj" in pairs[0].label


def test_server_and_poppler_found_on_path(env, monkeypatch):
    tmp, _ = env
    bindir = tmp / "bin"
    touch(bindir / f"llama-server{EXE}")
    touch(bindir / f"pdftoppm{EXE}")
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ.get("PATH", ""))
    assert any(Path(p).parent == bindir for p in paths.find_llama_server())
    assert str(bindir) in paths.find_poppler()


def test_server_ranking_prefers_standalone_matching_gpu_newest(monkeypatch):
    monkeypatch.setattr(paths, "_GPU_VENDOR", "amd")
    found = [
        r"C:\Users\x\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.67.0\llama-server.exe",
        r"D:\LLAMA\llama-b8400-bin-win-cuda-x64\llama-server.exe",
        r"D:\LLAMA\llama-b8200-bin-win-hip-radeon-x64\llama-server.exe",
        r"D:\LLAMA\llama-b8400-bin-win-hip-radeon-x64\llama-server.exe",
        r"D:\LLAMA\llama-b8400-bin-win-vulkan-x64\llama-server.exe",
    ]
    ranked = sorted(found, key=paths._server_rank)
    assert ranked[0].endswith(r"b8400-bin-win-hip-radeon-x64\llama-server.exe")
    assert ranked[1].endswith(r"b8200-bin-win-hip-radeon-x64\llama-server.exe")
    assert "vulkan-x64" in ranked[2] and ".lmstudio" in ranked[-1]
    assert paths.server_backend(ranked[0]) == "HIP/ROCm (AMD)"
    monkeypatch.setattr(paths, "_GPU_VENDOR", "nvidia")
    assert "cuda" in sorted(found, key=paths._server_rank)[0]


def test_bounded_walk_uses_folder_name_hints(tmp_path):
    deep = touch(tmp_path / "tools" / "poppler-25.12.0" / "Library" / "bin" / f"pdftoppm{EXE}")
    touch(tmp_path / "a" / "b" / "c" / "d" / f"pdftoppm{EXE}")         # deep, no hint → not reached
    found = [f for f in paths._walk(tmp_path, max_depth=1, hint=("poppler",), hint_depth=4)
             if f.name == f"pdftoppm{EXE}"]
    assert found == [deep]


# ── config profiles ────────────────────────────────────────────────────────────

def test_profiles_are_per_computer_and_shared_settings_are_shared(env, monkeypatch):
    tmp, settings = env
    model = touch(tmp / "models" / "olm" / "olmOCR-Q4_K_M.gguf")
    proj = touch(tmp / "models" / "olm" / "mmproj-F16.gguf")
    srv = touch(tmp / "srvA" / f"llama-server{EXE}")

    a = AppConfig()
    a.server_path, a.model_path, a.mmproj_path = str(srv), str(model), str(proj)
    a.context_length, a.temperature = 40000, 0.2
    a.save_settings()

    monkeypatch.setenv("LIDOC_MACHINE", "PC-B")
    monkeypatch.setenv("LLAMA_MODELS_DIR", str(tmp / "no-models-here"))
    b = AppConfig()
    assert b.server_path != str(srv) and b.context_length == 25000   # A's hardware/paths not applied
    assert b.temperature == 0.2                                      # shared run setting applied
    b.context_length = 12000
    b.save_settings()

    data = json.loads(settings.read_text(encoding="utf-8"))
    assert set(data["machines"]) == {"PC-A", "PC-B"}
    assert data["machines"]["PC-A"]["context_length"] == 40000      # A's profile kept
    monkeypatch.setenv("LIDOC_MACHINE", "PC-A")
    a2 = AppConfig()
    assert a2.model_path == str(model) and a2.path_sources["model_path"] == "profile"
    assert a2.missing_paths() == [] or a2.missing_paths() == ["poppler_default_path"]


def test_env_var_overrides_profile_and_is_not_saved(env, monkeypatch):
    tmp, settings = env
    m1 = touch(tmp / "m1" / "olmOCR-a.gguf")
    m2 = touch(tmp / "m2" / "olmOCR-b.gguf")
    a = AppConfig()
    a.model_path = str(m1)
    a.save_settings()
    monkeypatch.setenv("LLAMA_MODEL_PATH", str(m2))
    c = AppConfig()
    assert c.model_path == str(m2) and c.path_sources["model_path"] == "env"
    c.save_settings()
    saved = json.loads(settings.read_text(encoding="utf-8"))["machines"]["PC-A"]
    assert "model_path" not in saved or saved["model_path"] != str(m2)


def test_paths_inside_project_saved_relative(env):
    _, settings = env
    a = AppConfig()
    a.data_dir = str(paths.PROJECT_DIR / "data")
    a.save_settings()
    assert json.loads(settings.read_text(encoding="utf-8"))["machines"]["PC-A"]["data_dir"] == "data"


def test_autodetect_fills_missing_paths(env):
    tmp, _ = env
    d = tmp / "models" / "olmOCR-2-7B-1025-GGUF"
    model = touch(d / "olmOCR-2-7B-1025-Q4_K_M.gguf")
    proj = touch(d / "mmproj-olmOCR-2-7B-1025-F16.gguf")
    c = AppConfig()
    assert c.model_path == str(model) and c.mmproj_path == str(proj)
    assert c.path_sources["model_path"] == "auto-detected"


def test_settings_saved_with_bom_are_read(env):
    """Notepad / Windows PowerShell save 'UTF-8' with a BOM; that must not be ignored."""
    _, settings = env
    settings.write_bytes(b"\xef\xbb\xbf" + json.dumps(
        {"version": 2, "shared": {}, "machines": {"PC-A": {"server_port": 18555}}}).encode("utf-8"))
    assert AppConfig().server_port == 18555


def test_v1_flat_settings_file_is_migrated(env):
    tmp, settings = env
    model = touch(tmp / "old" / "olmOCR-old.gguf")
    settings.write_text(json.dumps({"model_path": str(model), "temperature": 0.3, "gpu_layers": 20}),
                        encoding="utf-8")
    c = AppConfig()
    assert c.model_path == str(model) and c.temperature == 0.3 and c.gpu_layers == 20


# ── executables must be real programs; %TEMP% is never scanned ─────────────────

@pytest.mark.skipif(os.name != "nt", reason="PE check only on Windows")
def test_placeholder_executables_are_rejected(tmp_path):
    junk = tmp_path / "llama-server.exe"
    junk.write_bytes(b"NEW")                        # what a test/aborted download leaves behind
    assert not paths.is_native_executable(str(junk))
    real = touch(tmp_path / "ok" / "llama-server.exe")
    assert paths.is_native_executable(str(real))
    arm = tmp_path / "arm" / "llama-server.exe"
    arm.parent.mkdir()
    arm.write_bytes(fake_exe_bytes()[:0x44] + (0x01C4).to_bytes(2, "little"))   # ARMv7 PE
    assert not paths.is_native_executable(str(arm))


def test_walk_skips_the_system_temp_folder(tmp_path, monkeypatch):
    fake_temp = tmp_path / "Temp"
    touch(fake_temp / "pytest-of-x" / "llama_test" / "llama-server.exe")
    touch(tmp_path / "tools" / "llama-b1" / "llama-server.exe")
    monkeypatch.setattr(paths.tempfile, "gettempdir", lambda: str(fake_temp))
    found = [f for f in paths._walk(tmp_path, 3, hint=("llama",)) if f.name == "llama-server.exe"]
    assert [f.parent.name for f in found] == ["llama-b1"]
