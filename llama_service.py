"""Service to manage llama-server (llama.cpp) subprocess lifecycle."""
import atexit
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import List, Optional

from config import config

# Windows flag to hide the console window spawned by Popen
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

def _kill_with_parent(proc: subprocess.Popen):
    """Windows: puts `proc` in a Job Object that is killed when THIS process ends.

    Without it, closing the console window of LIDOC.exe (or a crash) leaves
    llama-server running in the background, holding the GPU memory. atexit
    handlers don't run in those cases; the job handle is closed by the OS
    whatever happens. Returns the job handle (keep a reference) or None.
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount",
                                                         "OtherOperationCount", "ReadTransferCount",
                                                         "WriteTransferCount", "OtherTransferCount")]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):  # 9 = Extended
            return None
        if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
            return None
        return job
    except Exception as e:
        print(f"⚠️ Could not tie llama-server to this process: {e}")
        return None


# How long a health-check result is reused. Streamlit reruns the whole script on
# every interaction and several widgets ask for the status; without a cache an
# offline server cost a multi-second timeout per call.
_STATUS_TTL_SEC = 2.0
_OFFLINE_TTL_SEC = 10.0


class LlamaService:
    """Manages a native llama-server process.

    The server exposes an OpenAI-compatible HTTP API on the configured port.
    This class handles starting, stopping, health-checking, and log streaming.
    Designed as a module-level singleton for Streamlit's module-caching model
    (single local user).
    """

    def __init__(self):
        self._process: Optional[subprocess.Popen] = None
        self._we_started = False
        self._error: Optional[str] = None
        self._logs: list[str] = []
        self._log_lock = threading.Lock()
        self._log_thread: Optional[threading.Thread] = None
        self._status_cache: tuple[float, str] = (0.0, "offline")
        self._models_cache: tuple[float, list] = (0.0, [])
        self._owner_cache: tuple[float, int, str] = (0.0, 0, "")
        self._job = None  # Windows Job Object handle: llama-server dies with this process
        atexit.register(self._cleanup)

    # ── Status ─────────────────────────────────────────────────────────────

    @property
    def base_url(self) -> str:
        url = config.api_url.rstrip("/")
        return url[:-3] if url.endswith("/v1") else url

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}

    def status(self, fresh: bool = False) -> str:
        """Returns one of:
        "online"   llama-server answered /health with {"status": "ok"} (model loaded)
        "loading"  llama-server answered 503 (still loading the model)
        "conflict" something else answers on the port (e.g. LM Studio, which replies
                   200 with an error body to /health) — must NOT be used for OCR
        "offline"  nothing listening
        Results are reused for a couple of seconds (see _STATUS_TTL_SEC).
        """
        ts, cached = self._status_cache
        # "offline" is remembered longer: checking an empty port costs up to 0.3 s, and
        # starting the server from this app refreshes the status immediately anyway.
        ttl = _OFFLINE_TTL_SEC if cached == "offline" and ts else _STATUS_TTL_SEC
        if not fresh and time.time() - ts < ttl:
            return cached
        if not self._port_open():
            self._status_cache = (time.time(), "offline")
            return "offline"
        result = "offline"
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET", headers=self._headers())
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                try:
                    body = json.loads(resp.read(4096).decode("utf-8", "replace") or "{}")
                except ValueError:
                    body = {}
                result = "online" if isinstance(body, dict) and body.get("status") == "ok" else "conflict"
        except urllib.error.HTTPError as e:
            if e.code == 503:
                try:  # llama-server: {"error": {"code": 503, "message": "Loading model", ...}}
                    body = json.loads(e.read(4096).decode("utf-8", "replace") or "{}")
                    msg = str((body.get("error") or {}).get("message", "")).lower()
                except Exception:
                    msg = ""
                result = "loading" if ("loading" in msg or not msg) else "conflict"
            elif e.code in (401, 403) and config.api_key:
                result = "conflict"          # wrong API key / not our server
            else:
                result = "conflict"          # port answers, but not like llama-server
        except Exception:
            result = "offline"
        self._status_cache = (time.time(), result)
        return result

    def _port_open(self) -> bool:
        """Fast TCP probe. On Windows a refused connection is retried for ~1.5–2 s before
        failing, so without this an offline server made every page switch that slow.
        Local servers accept within milliseconds; remote/Docker hosts get a longer limit."""
        import socket
        from urllib.parse import urlparse
        u = urlparse(self.base_url)
        host, port = u.hostname or "127.0.0.1", u.port or 80
        limit = 0.3 if host in ("127.0.0.1", "localhost", "::1") else 1.0
        try:
            with socket.create_connection((host, port), timeout=limit):
                return True
        except OSError:
            return False

    @property
    def is_running(self) -> bool:
        """True when OUR kind of server (llama-server) is up AND the model is loaded."""
        return self.status() == "online"

    @property
    def owns_process(self) -> bool:
        """True if the running server was started by this app (so it can stop it)."""
        return self._process is not None and self._process.poll() is None

    def port_owner(self) -> str:
        """Program listening on the server port (cached for a minute; "" if free)."""
        ts, port, name = self._owner_cache
        if port == int(config.server_port) and time.time() - ts < 60:
            return name
        name = self._port_owner()
        self._owner_cache = (time.time(), int(config.server_port), name)
        return name

    @staticmethod
    def find_free_port(start: int = 8080, end: int = 8200) -> int:
        import socket
        for port in range(start, end):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.2)
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        raise RuntimeError("no free port")

    def use_port(self, port: int) -> None:
        """Switches the server port (and the local API URL) — e.g. away from LM Studio's 1234."""
        config.server_port = int(port)
        if self.base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            config.api_url = f"http://127.0.0.1:{port}/v1"
        self._status_cache = (0.0, "offline")
        self._models_cache = (0.0, [])
        self._owner_cache = (0.0, 0, "")

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def can_manage(self) -> bool:
        """Whether this app is allowed/able to launch llama-server itself."""
        return config.manage_server

    # ── Server lifecycle ───────────────────────────────────────────────────

    def start_server(self, timeout_sec: int = 180) -> bool:
        """Launches llama-server as a subprocess.

        Returns True if the server becomes healthy within `timeout_sec`.
        """
        if self.status(fresh=True) == "online":
            return True
        if not self.can_manage:
            self._error = ("This app is not managing llama-server (MANAGE_SERVER=false, e.g. in Docker). "
                           "Start llama-server on the host, then refresh.")
            return False
        for label, path in (("llama-server", config.server_path), ("Model", config.model_path),
                            ("Multimodal projector (mmproj)", config.mmproj_path)):
            if path and not os.path.exists(path):
                self._error = f"{label} not found at: {path} — fix it in the Settings tab."
                return False
        if not config.mmproj_path:
            self._error = "No mmproj file configured: without it llama-server cannot read page images."
            return False
        owner = self._port_owner()
        if owner:
            self._error = (f"Port {config.server_port} is already in use by {owner}, which is not a ready "
                           f"llama-server. Close it, or choose another port in Settings.")
            return False

        try:
            cmd = config.get_server_command()
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
            )
            self._job = _kill_with_parent(self._process)
            self._start_log_reader()

            # Wait for server readiness (model loading can be slow)
            deadline = time.time() + timeout_sec
            while time.time() < deadline:
                if self.status(fresh=True) == "online":
                    self._we_started = True
                    self._error = None
                    return True
                if self._process.poll() is not None:
                    tail = " | ".join(self.get_logs(last_n=5))
                    self._error = f"llama-server exited with code {self._process.returncode}. {tail}"
                    return False
                time.sleep(1)

            self._error = f"Startup timed out ({timeout_sec}s). Check the Server Logs tab."
            return False

        except FileNotFoundError:
            self._error = f"llama-server not found at: {config.server_path}"
            return False
        except Exception as e:
            self._error = f"Failed to start server: {e}"
            return False

    def _port_owner(self) -> str:
        """Name of the program listening on the server port ("" if the port is free)."""
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", int(config.server_port))) != 0:
                return ""
        name = "another program"
        if os.name == "nt":
            try:
                ps = (f"$c = Get-NetTCPConnection -LocalPort {int(config.server_port)} -State Listen "
                      "-ErrorAction SilentlyContinue | Select-Object -First 1; "
                      "if ($c) { (Get-Process -Id $c.OwningProcess).ProcessName }")
                r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                                   text=True, timeout=8, creationflags=CREATE_NO_WINDOW)
                if r.stdout.strip():
                    name = f"“{r.stdout.strip()}”"
            except Exception:
                pass
        return name

    def stop_server(self) -> bool:
        """Stops the server process started by this app."""
        try:
            if self._process:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                self._process = None
            elif self.status(fresh=True) != "offline":
                self._error = "llama-server was started outside this app; stop it where it was started."
                return False
            self._we_started = False
            self._error = None
            self._status_cache = (0.0, "offline")
            return True
        except Exception as e:
            self._error = f"Failed to stop: {e}"
            return False

    def get_models(self) -> List[str]:
        """Model IDs from /v1/models (only from a real llama-server; cached for 30 s)."""
        if self.status() not in ("online", "loading"):
            return []
        ts, cached = self._models_cache
        if cached and time.time() - ts < 30:
            return cached
        try:
            req = urllib.request.Request(f"{self.base_url}/v1/models", method="GET", headers=self._headers())
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("id", "") for m in data.get("data", [])]
        except Exception:
            models = []
        self._models_cache = (time.time(), models)
        return models

    # ── Log streaming ──────────────────────────────────────────────────────

    def get_logs(self, last_n: int = 50) -> list[str]:
        """Returns the last N log lines from the server stdout."""
        with self._log_lock:
            return list(self._logs[-last_n:])

    def _start_log_reader(self):
        """Spawns a daemon thread that reads stdout line-by-line."""
        with self._log_lock:
            self._logs.clear()
        self._log_thread = threading.Thread(
            target=self._read_stdout, args=(self._process,), daemon=True, name="llama-log-reader"
        )
        self._log_thread.start()

    def _read_stdout(self, proc: Optional[subprocess.Popen]):
        """Continuously reads lines from the subprocess stdout (exits with the process)."""
        if not proc or not proc.stdout:
            return
        try:
            for line in proc.stdout:
                with self._log_lock:
                    self._logs.append(line.rstrip("\n"))
                    if len(self._logs) > 2000:
                        self._logs = self._logs[-1500:]
        except Exception:
            pass

    # ── Cleanup ────────────────────────────────────────────────────────────

    def _cleanup(self):
        """Called at interpreter exit to stop any server we started."""
        if self._we_started:
            self.stop_server()


# Module-level singleton
llama_service = LlamaService()
