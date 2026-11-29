"""Server status detection: real llama-server vs. another program on the port."""
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as config_module  # noqa: E402
from config import config  # noqa: E402
from llama_service import LlamaService  # noqa: E402


def serve(code: int, body: dict):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def svc(monkeypatch):
    s = LlamaService()
    monkeypatch.setattr(config, "api_key", "")
    return s


def point_at(monkeypatch, port: int):
    monkeypatch.setattr(config, "api_url", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setattr(config, "server_port", port)


@pytest.mark.parametrize("code,body,expected", [
    (200, {"status": "ok"}, "online"),                                                  # llama-server ready
    (503, {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}, "loading"),
    (200, {"error": "Unexpected endpoint or method. (GET /health)"}, "conflict"),        # LM Studio's reply
    (404, {"detail": "Not Found"}, "conflict"),                                         # some other web app
])
def test_status_classification(svc, monkeypatch, code, body, expected):
    srv = serve(code, body)
    try:
        point_at(monkeypatch, srv.server_address[1])
        assert svc.status(fresh=True) == expected
        assert svc.is_running == (expected == "online")
        if expected == "conflict":
            assert svc.get_models() == []            # never offer another program's models
    finally:
        srv.shutdown()


def test_offline_when_nothing_listens(svc, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    point_at(monkeypatch, port)
    t0 = time.perf_counter()
    assert svc.status(fresh=True) == "offline"
    assert time.perf_counter() - t0 < 0.6            # fast probe (Windows retries refused SYNs ~1.5 s)


def test_status_is_cached_between_clicks(svc, monkeypatch):
    srv = serve(200, {"status": "ok"})
    point_at(monkeypatch, srv.server_address[1])
    assert svc.status(fresh=True) == "online"
    srv.shutdown()
    srv.server_close()
    assert svc.status() == "online"                  # within the TTL: no network call
    assert svc.status(fresh=True) == "offline"


def test_stop_external_server_reports_why(svc, monkeypatch):
    srv = serve(200, {"status": "ok"})
    try:
        point_at(monkeypatch, srv.server_address[1])
        assert not svc.owns_process
        assert svc.stop_server() is False and "outside" in (svc.error or "")
    finally:
        srv.shutdown()


def test_use_port_moves_api_url(svc, monkeypatch):
    point_at(monkeypatch, 1234)
    port = svc.find_free_port()
    svc.use_port(port)
    assert config.server_port == port and config.api_url == f"http://127.0.0.1:{port}/v1"


def test_localhost_is_rewritten_and_url_follows_saved_port(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setenv("LIDOC_MACHINE", "PORT-PC")
    monkeypatch.delenv("API_URL", raising=False)
    c = config_module.AppConfig()
    c.server_port = 8085
    c.save_settings()
    c2 = config_module.AppConfig()
    assert c2.api_url == "http://127.0.0.1:8085/v1"
    monkeypatch.setenv("API_URL", "http://localhost:9999/v1")
    assert config_module.AppConfig().api_url == "http://127.0.0.1:9999/v1"
