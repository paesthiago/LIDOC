"""Model catalog: latest-version choice and resumable downloads (local fake Hugging Face)."""
import json
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_catalog as mc  # noqa: E402

# lastModified deliberately "wrong" (older versions edited later), as on the real Hub
REPOS = {
    "mradermacher": [("mradermacher/MinerU2.5-Pro-2604-1.2B-GGUF", "2026-10-31"),
                     ("mradermacher/MinerU2.5-Pro-2605-1.2B-GGUF", "2026-10-12"),
                     ("mradermacher/MinerU2.5-Flash-0.8B-GGUF", "2026-10-10"),
                     ("mradermacher/MinerU2.5-Pro-2604-1.2B-i1-GGUF", "2026-04-21"),
                     ("mradermacher/MinerU2.5-2509-1.2B-GGUF", "2025-09-29")],
    "PaddlePaddle": [("PaddlePaddle/PaddleOCR-VL-1.5", "2026-08-11"), ("PaddlePaddle/PaddleOCR-VL-1.6-GGUF", "2026-06-10"),
                     ("PaddlePaddle/PaddleOCR-VL-1.5-GGUF", "2026-05-29")],
    "lmstudio-community": [("lmstudio-community/olmOCR-2-7B-1025-GGUF", "2025-11-20"),
                           ("lmstudio-community/olmOCR-7B-0225-preview-GGUF", "2025-02-25")],
}
CONTENT = {"model.gguf": b"M" * 300_000, "mmproj.gguf": b"P" * 120_000}


def tree(repo: str) -> list:
    name = repo.split("/")[1].replace("-GGUF", "")
    if "olmOCR" in repo:
        files = [f"{name}-Q8_0.gguf", f"{name}-Q4_K_M.gguf", f"{name}-Q6_K.gguf", f"mmproj-{name}-F16.gguf"]
    elif "Paddle" in repo:
        files = [f"{name}.gguf", f"{name}-mmproj.gguf"]
    else:
        files = [f"{name}.Q4_K_M.gguf", f"{name}.Q8_0.gguf", f"{name}.mmproj-f16.gguf", f"{name}.mmproj-Q8_0.gguf"]
    return [{"type": "file", "path": f, "size": len(CONTENT["mmproj.gguf" if "mmproj" in f else "model.gguf"])}
            for f in files] + [{"type": "file", "path": "README.md", "size": 10}]


class FakeHub(BaseHTTPRequestHandler):
    fail_api = False
    served_ranges: list = []

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/models":
            if FakeHub.fail_api:
                return self._json({"error": "down"}, 500)
            q = urllib.parse.parse_qs(u.query)
            items = [{"id": r, "lastModified": d} for r, d in REPOS.get(q["author"][0], [])
                     if q["search"][0].lower() in r.lower()]
            return self._json(sorted(items, key=lambda i: i["lastModified"], reverse=True))
        if u.path.startswith("/api/models/") and u.path.endswith("/tree/main"):
            return self._json(tree(u.path[len("/api/models/"):-len("/tree/main")]))
        if "/resolve/main/" in u.path:
            name = urllib.parse.unquote(u.path.rsplit("/", 1)[1])
            body = CONTENT["mmproj.gguf" if "mmproj" in name else "model.gguf"]
            rng = self.headers.get("Range")
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            FakeHub.served_ranges.append((name, start))
            chunk = body[start:]
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self._json({}, 404)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(mc, "HF", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(mc, "MODELS_DIR", tmp_path / "models")
    FakeHub.fail_api, FakeHub.served_ranges = False, []
    yield srv
    srv.shutdown()


def test_latest_is_chosen_by_version_not_by_date(hub):
    cands, err = mc.find_latest("mineru")
    assert not err
    assert [c.repo.split("/")[1] for c in cands] == ["MinerU2.5-Pro-2605-1.2B-GGUF", "MinerU2.5-Pro-2604-1.2B-GGUF",
                                                     "MinerU2.5-2509-1.2B-GGUF", "MinerU2.5-Flash-0.8B-GGUF"]
    p, _ = mc.find_latest("paddleocr_vl")
    assert [c.repo for c in p] == ["PaddlePaddle/PaddleOCR-VL-1.6-GGUF", "PaddlePaddle/PaddleOCR-VL-1.5-GGUF"]
    o, _ = mc.find_latest("olmocr")
    assert [c.repo for c in o] == ["lmstudio-community/olmOCR-2-7B-1025-GGUF"]     # 0225-preview excluded (v1)


def test_preferred_files(hub):
    o = mc.find_latest("olmocr")[0][0]
    assert o.models[0][0].endswith("Q4_K_M.gguf") and o.mmprojs[0][0].endswith("F16.gguf")
    m = mc.find_latest("mineru")[0][0]
    assert m.models[0][0].endswith(".Q8_0.gguf") and m.mmprojs[0][0].endswith("mmproj-Q8_0.gguf")
    assert all("mmproj" not in f for f, _ in m.models) and "README.md" not in [f for f, _ in m.models]


def test_fallback_when_api_unreachable(hub):
    FakeHub.fail_api = True
    cands, err = mc.find_latest("glm_ocr")
    # fake hub has no ggml-org repos listed, but the tree endpoint still answers for the fallback
    assert [c.repo for c in cands] == ["ggml-org/GLM-OCR-GGUF"] and "HTTPError" in err


def _wait(eid: str, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = mc.job(eid)
        if j and j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("download did not finish")


def test_download_and_resume(hub):
    rf = mc.find_latest("mineru")[0][0]
    files = [rf.models[0], rf.mmprojs[0]]
    dest = mc.dest_dir(rf.repo)
    dest.mkdir(parents=True)
    (dest / (files[0][0] + ".part")).write_bytes(CONTENT["model.gguf"][:100_000])    # interrupted earlier
    mc.start_download("mineru", rf.repo, files)
    j = _wait("mineru")
    assert j["status"] == "done", j
    assert (dest / files[0][0]).read_bytes() == CONTENT["model.gguf"]
    assert (dest / files[1][0]).read_bytes() == CONTENT["mmproj.gguf"]
    assert (files[0][0], 100_000) in FakeHub.served_ranges                         # resumed with Range
    assert not list(dest.glob("*.part")) and all(mc.installed(rf.repo, n, s) for n, s in files)
    # second time: nothing is downloaded again
    FakeHub.served_ranges = []
    mc.start_download("mineru", rf.repo, files)
    assert _wait("mineru")["status"] == "done" and FakeHub.served_ranges == []


def test_size_mismatch_is_an_error(hub):
    rf = mc.find_latest("paddleocr_vl")[0][0]
    bad = [(rf.models[0][0], rf.models[0][1] + 5)]
    mc.start_download("paddleocr_vl", rf.repo, bad)
    j = _wait("paddleocr_vl")
    assert j["status"] == "error" and "bytes" in j["error"]


def test_not_enough_disk_space(hub, monkeypatch):
    monkeypatch.setattr(mc.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    mc.start_download("olmocr", "lmstudio-community/olmOCR-2-7B-1025-GGUF", [("x.gguf", 1_000_000)])
    j = mc.job("olmocr")
    assert j["status"] == "error" and "disk space" in j["error"]
