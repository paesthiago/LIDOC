"""Tool downloads (llama-server / Poppler): asset selection, safe extraction and a full
offline install from local file:// URLs."""
import hashlib
import time
import zipfile
from pathlib import Path

import pytest

import tool_catalog as tc


def _asset(name, size=10, digest=None):
    a = {"name": name, "size": size, "browser_download_url": f"https://example.invalid/{name}"}
    if digest:
        a["digest"] = digest
    return a


def _release(tag, *names, **kw):
    return {"tag_name": tag, "html_url": f"https://example.invalid/{tag}", "assets": [_asset(n) for n in names], **kw}


def test_recommended_backend_by_vendor():
    assert tc.recommended_backend("nvidia") == "cuda"
    for v in ("amd", "intel", "unknown", "apple"):
        assert tc.recommended_backend(v) == "vulkan"


def test_pick_assets_reads_sha256_digest():
    rel = {"assets": [_asset("Release-25.12.0-0.zip", 5, "sha256:ABCDEF")]}
    (a,) = tc.pick_assets(rel, (tc.POPPLER_ASSET,))
    assert a.name == "Release-25.12.0-0.zip" and a.sha256 == "abcdef" and a.size == 5
    assert tc.pick_assets({"assets": [_asset("other.zip")]}, (tc.POPPLER_ASSET,)) is None


def test_find_llama_skips_releases_without_the_windows_build():
    releases = [
        _release("v1.1.0", "source.tar.gz"),                                    # no Windows files
        _release("b12847", "llama-b12847-bin-win-vulkan-x64.zip", "llama-b12847-bin-win-cpu-x64.zip"),
        _release("b12846", "llama-b12846-bin-win-vulkan-x64.zip"),
    ]
    rel = tc.find_llama("vulkan", releases)
    assert rel.tag == "b12847" and rel.dest.name == "llama-vulkan" and len(rel.assets) == 1


def test_find_llama_cuda_needs_runtime_zip_too():
    main = "llama-b12847-bin-win-cuda-12.4-x64.zip"
    cudart = "cudart-llama-bin-win-cuda-12.4-x64.zip"
    releases = [_release("b12847", main), _release("b12846", main, cudart)]
    rel = tc.find_llama("cuda", releases)
    assert rel.tag == "b12846" and [a.name for a in rel.assets] == [main, cudart]
    with pytest.raises(LookupError):
        tc.find_llama("cuda", [_release("b1", main)])


def test_find_llama_skips_drafts_but_accepts_prereleases():
    # llama.cpp flags every build as a GitHub "pre-release"
    releases = [_release("b3", "llama-b3-bin-win-vulkan-x64.zip", draft=True),
                _release("b2", "llama-b2-bin-win-vulkan-x64.zip", prerelease=True),
                _release("b1", "llama-b1-bin-win-vulkan-x64.zip")]
    assert tc.find_llama("vulkan", releases).tag == "b2"


def test_find_poppler_uses_release_tag_as_folder():
    rel = tc.find_poppler(_release("v25.12.0-0", "Release-25.12.0-0.zip"))
    assert rel.tool_id == "poppler" and rel.dest.name == "v25.12.0-0"


def test_safe_extract_blocks_zip_slip(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        tc.safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def _zip(path: Path, files: dict):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def _wait(tool_id, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        j = tc.job(tool_id)
        if j and j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("install did not finish")


def _asset_for(zip_path: Path, digest=True):
    return tc.Asset(zip_path.name, zip_path.resolve().as_uri(), zip_path.stat().st_size,
                    hashlib.sha256(zip_path.read_bytes()).hexdigest() if digest else "")


def test_install_llama_end_to_end_replaces_old_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "IS_WINDOWS", True)
    monkeypatch.setattr(tc, "EXE", ".exe")
    src = tmp_path / "src"
    src.mkdir()
    main = _zip(src / "llama-b9-bin-win-vulkan-x64.zip", {"llama-server.exe": "NEW", "ggml.dll": "d"})
    dest = tmp_path / "bin" / "llama-vulkan"
    dest.mkdir(parents=True)
    (dest / "stale.dll").write_text("old")
    rel = tc.ToolRelease("llama-vulkan", "llama.cpp b9", "b9", "", [_asset_for(main)], dest)
    tc.start_install(rel)
    j = _wait("llama-vulkan")
    assert j["status"] == "done", j
    assert (dest / "llama-server.exe").read_text() == "NEW" and not (dest / "stale.dll").exists()
    assert tc.installed_path(rel) == str(dest / "llama-server.exe")
    assert not list((tmp_path / "bin").glob("*.new")) and not (tmp_path / "bin" / ".downloads" / main.name).exists()


def test_install_poppler_finds_pdftoppm(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "IS_WINDOWS", True)
    monkeypatch.setattr(tc, "EXE", ".exe")
    z = _zip(tmp_path / "Release-1.0.0-0.zip", {"poppler-1.0.0/Library/bin/pdftoppm.exe": "x"})
    rel = tc.ToolRelease("poppler", "Poppler", "v1.0.0-0", "", [_asset_for(z)], tmp_path / "poppler" / "v1.0.0-0")
    tc.start_install(rel)
    j = _wait("poppler")
    assert j["status"] == "done", j
    assert j["path"].replace("\\", "/").endswith("poppler-1.0.0/Library/bin")


def test_install_rejects_wrong_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "IS_WINDOWS", True)
    monkeypatch.setattr(tc, "EXE", ".exe")
    z = _zip(tmp_path / "llama-b8-bin-win-vulkan-x64.zip", {"llama-server.exe": "x"})
    a = tc.Asset(z.name, z.resolve().as_uri(), z.stat().st_size, "0" * 64)
    dest = tmp_path / "bin" / "llama-vulkan"
    rel = tc.ToolRelease("llama-vulkan", "x", "b8", "", [a], dest)
    tc.start_install(rel)
    j = _wait("llama-vulkan")
    assert j["status"] == "error" and "SHA-256" in j["error"]
    assert not dest.exists()


def test_install_fails_when_zip_has_no_server(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "IS_WINDOWS", True)
    monkeypatch.setattr(tc, "EXE", ".exe")
    z = _zip(tmp_path / "llama-b7-bin-win-vulkan-x64.zip", {"readme.txt": "x"})
    dest = tmp_path / "bin" / "llama-vulkan"
    rel = tc.ToolRelease("llama-vulkan", "x", "b7", "", [_asset_for(z)], dest)
    tc.start_install(rel)
    j = _wait("llama-vulkan")
    assert j["status"] == "error" and "llama-server" in j["error"]
    assert not dest.exists() and not (tmp_path / "bin" / "llama-vulkan.new").exists()
