r"""Cloak helper: the laptop half. The phone sends a photo, this laptop protects it.

CLOAK HELPER PROTOCOL v1 (phone app <-> laptop server, home Wi-Fi only). THIS TEXT IS THE AUTHORITY: both halves must follow it to the letter.
Transport: HTTPS (TLS 1.2 or newer), port 8443 by default. The server certificate is self-signed, made on first start and kept. The phone trusts exactly that one certificate: it stores the SHA-256 of the certificate's DER bytes at pairing and afterwards accepts no other certificate. Host names are not checked (the laptop is reached by its IP address).
Bodies are JSON in UTF-8 unless stated. Every error is JSON {"error": "<short plain words>"} with a fitting status: 400 bad request, 401 missing or unknown token, 403 wrong pairing code or a request from another website, 404 unknown job, 409 not ready yet, 411 no Content-Length, 413 too large, 415 not a PNG or JPEG, 429 too many wrong codes, 503 busy.
A request from another website is refused on every path, before anything else is done with it (so it never uses up a pairing try). This holds for GET, POST and DELETE; any other method answers 404 and does nothing. The answer is 403 when it carries "Sec-Fetch-Site: cross-site" or "Sec-Fetch-Site: same-site", or an Origin header other than this server's own origin, which is https://<the laptop address the request came to>:<port> (without :<port> when the port is 443, as browsers write it). The phone app sends neither header. The server never sends Access-Control-Allow-Origin or any other CORS header.
  GET  /                 no auth -> 200 the page for the phone's browser (text/html)
  GET  /phone_page.js    no auth -> 200 that page's script (text/javascript). Both are read once at start and sent with Content-Security-Policy (default-src 'none'; script, style and connect from this server only; images from this server, blob: and data:), X-Content-Type-Options: nosniff, Referrer-Policy: no-referrer and Cache-Control: no-store. The page loads nothing from anywhere else, and uses only the paths in this text.
  GET  /hello            no auth -> 200 {"app":"cloak-helper","protocol":1,"name":"<laptop name>"}
  POST /pair             no auth, body {"code":"<6 digits>","device":"<phone name, at most 60 characters>"} -> 200 {"token":"<43 characters, base64url, from 32 random bytes>"}
                         The code is printed on the laptop, works once, lasts 10 minutes. 5 wrong tries throw it away: 429 from then on until a new code is made on the laptop. The server keeps only SHA-256(token), never the token.
  Everything below needs the header  Authorization: Bearer <token>
  POST /jobs?level=<clean|balanced|strong>   body = the photo as PNG or JPEG bytes; Content-Type image/png or image/jpeg; Content-Length required, at most 64 MB (67108864 bytes) -> 201 {"id":"<16 hex characters>"}
  GET  /levels           -> 200 {"levels":["clean","balanced","strong"]}  the levels this laptop can do, found out once at start. All three until that answer is there (it can take 90 seconds), or if the engine cannot say
  GET  /jobs             -> 200 {"jobs":[<job>, ...]}  only this phone's jobs, newest first
  GET  /jobs/<id>        -> 200 <job>
  GET  /jobs/<id>/result -> 200 the protected photo's bytes, Content-Type image/jpeg or image/png, Content-Length given; 409 while the job is not done
  DELETE /jobs/<id>      -> 204 (stops the job if it is running, removes its files). A phone can only see and delete its own jobs: another phone's job id answers 404.
  <job> = {"id":"..","state":"queued"|"working"|"done"|"failed","level":"clean"|"balanced"|"strong","position":<jobs ahead of it; 0 when working, done or failed>,"progress":<number 0..1>,"eta_seconds":<number or null>,"message":"<short plain words>","created":<unix seconds, integer>,"result_type":"image/jpeg"|"image/png"|null}

WORKER INTERFACE (laptop server -> the protection engine). The server runs ONE job at a time as a child process:
  <python> <worker script> --in <input photo path> --out <output path WITHOUT extension> --level <clean|balanced|strong> --progress <progress file path>
The worker writes the result as <out>.jpg or <out>.png, and while it works it rewrites the progress file atomically (write a temp file, then os.replace) with JSON {"progress":0..1,"eta_seconds":number or null,"message":"short plain words"}. Exit code 0 = done; anything else = failed, and the last non-empty line it wrote to stderr is the reason shown to the user. A real job takes one to two HOURS, so nothing may assume it is quick.
"""
import argparse
import hashlib
import hmac
import ipaddress
import json
import math
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MAX_UPLOAD = 64 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 12_000
MAX_REQUESTS = 8
MAX_WAITING = 20
CODE_LIFE = 600
CODE_TRIES = 5
KEEP_SECONDS = 7 * 24 * 3600
IDLE_TIMEOUT = 30        # one read or write may stay silent this long
HEADER_DEADLINE = 30     # TLS hello and request headers, all together
TRANSFER_DEADLINE = 1200  # a whole upload or download
CHUNK = 64 * 1024
LEVELS = ("clean", "balanced", "strong")
TYPES = {"jpg": "image/jpeg", "png": "image/png"}
ID_RE = re.compile(r"[0-9a-f]{16}")
JOB_PATH = re.compile(r"/jobs/([0-9a-f]{16})(/result)?")
PAGE_DIR = HERE
PAGE_FILES = {"/": ("phone_page.html", "text/html; charset=utf-8"),
              "/phone_page.js": ("phone_page.js", "text/javascript; charset=utf-8")}
PAGE_HEADERS = (
    ("Content-Security-Policy",
     "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
     "img-src 'self' blob: data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
)

warnings.simplefilter("ignore", Image.DecompressionBombWarning)


class Problem(Exception):
    """An error that goes back to the phone as JSON."""

    def __init__(self, status, words):
        super().__init__(words)
        self.status, self.words = status, words


class StartError(Exception):
    """The server cannot start; the message is for the owner."""


# ---------------------------------------------------------------- small helpers

_log_lines = queue.Queue()


def _log_printer():
    while True:
        line = _log_lines.get()
        try:
            print(line, flush=True)
        except Exception:
            pass


def log(line):
    # Printed by one side thread: clicking inside a Windows console pauses
    # printing, and that must not freeze the phone's requests.
    _log_lines.put(time.strftime("%H:%M:%S  ") + line)


threading.Thread(target=_log_printer, daemon=True).start()


def write_json(path, data):
    temp = path.with_name(path.name + "." + secrets.token_hex(4) + ".tmp")
    try:
        with open(temp, "w", encoding="utf-8") as f:
            f.write(json.dumps(data))
            f.flush()
            os.fsync(f.fileno())  # on the disk before the rename, or a power cut can leave it empty
        for attempt in range(20):
            try:
                os.replace(temp, path)
                return
            except PermissionError:  # Windows: someone is reading it right now
                if attempt == 19:
                    raise
                time.sleep(0.05)
    except OSError:
        temp.unlink(missing_ok=True)
        raise


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def clean_text(text, limit=200):
    return "".join(c for c in str(text) if c.isprintable()).strip()[:limit]


# ---------------------------------------------------------------- certificate

def find_openssl():
    for path in (r"C:\Program Files\Git\usr\bin\openssl.exe",
                 r"C:\Program Files\Git\mingw64\bin\openssl.exe"):
        if os.path.isfile(path):
            return path
    return shutil.which("openssl")


def lock_down(path):
    """Let only the owner read the key file."""
    try:
        os.chmod(path, 0o600)
        user = os.environ.get("USERNAME")
        if os.name == "nt" and user:
            domain = os.environ.get("USERDOMAIN")
            who = f"{domain}\\{user}" if domain else user
            subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"{who}:F"],
                           capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def ensure_certificate(state):
    cert, key = state / "cert.pem", state / "key.pem"
    if cert.is_file() and key.is_file():
        return cert, key
    openssl = find_openssl()
    if not openssl:
        raise StartError("I need the program 'openssl' to make the safety certificate, "
                         "and I cannot find it. It comes with Git for Windows.")
    new_cert, new_key = state / "cert.new", state / "key.new"
    new_key.write_bytes(b"")
    lock_down(new_key)
    done = subprocess.run(
        [openssl, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
         "-nodes", "-days", "3653", "-subj", "/CN=cloak-helper",
         "-keyout", str(new_key), "-out", str(new_cert)],
        capture_output=True, timeout=120)
    if done.returncode != 0 or not new_cert.is_file() or not new_key.stat().st_size:
        raise StartError("Making the safety certificate did not work.")
    os.replace(new_key, key)
    lock_down(key)
    os.replace(new_cert, cert)
    return cert, key


def fingerprint(cert):
    der = ssl.PEM_cert_to_DER_cert(cert.read_text(encoding="ascii"))
    short = hashlib.sha256(der).hexdigest()[:16].upper()
    return " ".join(short[i:i + 4] for i in range(0, 16, 4))


# ---------------------------------------------------------------- worker process

class Worker:
    """One running worker. On Windows it sits in a 'job object', so that it and
    anything it starts die with it, even if this server's window is just closed."""

    def __init__(self, command, cwd, error_log):
        self.group = None
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with open(error_log, "wb") as errors:
            self.proc = subprocess.Popen(
                command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=errors, creationflags=flags, start_new_session=os.name != "nt")
        if os.name == "nt":
            try:
                self.group = _kill_on_close_group(int(self.proc._handle))
            except OSError:
                self.group = None

    def stop(self):
        try:
            if os.name == "nt":
                self.proc.terminate()
            else:
                os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        except OSError:
            pass
        self.close()

    def close(self):
        """Also ends anything the worker left behind."""
        if self.group:
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32")
            kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.TerminateJobObject(self.group, 1)
            kernel.CloseHandle(self.group)
            self.group = None


def _kill_on_close_group(process_handle):
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    group = kernel.CreateJobObjectW(None, None)
    if not group:
        raise OSError("no job object")
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # kill everything when the handle closes
    if not (kernel.SetInformationJobObject(group, 9, ctypes.byref(info), ctypes.sizeof(info))
            and kernel.AssignProcessToJobObject(group, process_handle)):
        kernel.CloseHandle(group)
        raise OSError("job object refused")
    return group


def stay_awake(on):
    """Stop Windows from sleeping while there is work. Must be called by one and the same thread."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


# ---------------------------------------------------------------- phones, pairing, jobs

LEVEL_NAMES = {"clean": "Cleanest", "balanced": "Balanced", "strong": "Strongest"}  # as the phone calls them


def worker_levels(python, script):
    """The strength levels the worker can do right now (all of them if it cannot say)."""
    try:
        said = subprocess.run([str(python), str(script), "--levels"], capture_output=True, text=True,
                              timeout=90, stdin=subprocess.DEVNULL)
        found = json.loads(said.stdout.strip().splitlines()[-1])
        levels = tuple(level for level in LEVELS if level in found)
        return levels or tuple(LEVELS)
    except Exception:
        return tuple(LEVELS)


class App:
    def __init__(self, state, jobs, worker, python, name=None):
        self.levels = tuple(LEVELS)  # main() asks the worker; a level it cannot do is refused at upload
        self.state_dir, self.jobs_dir = Path(state).resolve(), Path(jobs).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.worker_script, self.python = Path(worker).resolve(), str(python)
        self.name = name or socket.gethostname()
        self.lock = threading.RLock()
        self.wake, self.stopping = threading.Event(), threading.Event()
        self.phones_file = self.state_dir / "phones.json"
        self.phones = self._load_phones()
        self.code, self.code_until, self.wrong, self.locked = None, 0.0, 0, False
        self.jobs, self.uploading, self.trash = {}, {}, set()
        self.running = None  # (job id, Worker)
        self.thread = None

    # ----- phones and pairing

    def _load_phones(self):
        if not self.phones_file.exists():
            return []
        try:
            phones = json.loads(self.phones_file.read_text(encoding="utf-8"))["phones"]
            assert all(isinstance(p["token_sha256"], str) and isinstance(p["device"], str) for p in phones)
            return phones
        except OSError:
            raise StartError(f"I cannot read the list of paired phones: {self.phones_file}\n"
                             "Close any program that has it open and start me again.")
        except Exception:
            raise StartError(f"The list of paired phones is damaged: {self.phones_file}\n"
                             "Delete that one file, start me again and pair your phone again. "
                             "Photos that were still on their way must then be sent again.")

    def new_code(self):
        with self.lock:
            self.code = f"{secrets.randbelow(1_000_000):06d}"
            self.code_until = time.monotonic() + CODE_LIFE
            self.wrong, self.locked = 0, False
            return self.code

    def pair(self, code, device):
        with self.lock:
            if self.locked:
                raise Problem(429, "Too many wrong codes. Make a new code on the laptop.")
            alive = self.code is not None and time.monotonic() < self.code_until
            right = hmac.compare_digest(code.encode(), (self.code if alive else "------").encode())
            if not (alive and right):
                if alive:
                    self.wrong += 1
                    if self.wrong >= CODE_TRIES:
                        self.code, self.locked = None, True
                raise Problem(403, "Wrong or old code. Check the laptop.")
            self.code = None
            token = secrets.token_urlsafe(32)
            phones = self.phones + [{"token_sha256": sha256_hex(token), "device": device,
                                     "added": int(time.time())}]
            write_json(self.phones_file, {"phones": phones})
            self.phones = phones
        log(f"A new phone is paired: {device}")
        return token

    def owner_of(self, token):
        digest, found = sha256_hex(token), None
        with self.lock:
            for phone in self.phones:
                if hmac.compare_digest(digest.encode(), phone["token_sha256"].encode()):
                    found = phone["token_sha256"]
        return found

    def forget(self, number):
        with self.lock:
            if not 1 <= number <= len(self.phones):
                return None
            phone = self.phones[number - 1]
            phones = self.phones[:number - 1] + self.phones[number:]
            write_json(self.phones_file, {"phones": phones})
            self.phones = phones
            for job_id in [i for i, j in self.jobs.items() if j["owner"] == phone["token_sha256"]]:
                self._remove(job_id)
        return phone["device"]

    # ----- jobs

    def folder(self, job_id):
        return self.jobs_dir / job_id  # job_id is always one we made and looked up

    def _save(self, job):
        try:
            write_json(self.folder(job["id"]) / "job.json", job)
        except OSError:
            log("Could not save a job's notes. Is the disk full?")

    def load_jobs(self):
        for folder in self.jobs_dir.iterdir():
            if not (folder.is_dir() and ID_RE.fullmatch(folder.name)):
                continue
            notes = folder / "job.json"
            if not notes.exists():  # a half-sent upload or a half-removed job
                shutil.rmtree(folder, ignore_errors=True)
                continue
            try:
                job = json.loads(notes.read_text(encoding="utf-8"))
                assert job["id"] == folder.name and job["level"] in LEVELS
                assert job["state"] in ("queued", "working", "done", "failed")
                assert job["input"] in ("input.png", "input.jpg")
                job["owner"], job["seq"], job["created"], job["message"], job["finished"], job["result_type"]
            except OSError:
                log("Could not read one job's notes. Skipped it for now.")
                continue
            except Exception:
                log("Skipped one damaged job folder.")
                # Nobody can reach its photo, so it goes once it is as old as a finished job may get.
                if time.time() - notes.stat().st_mtime > KEEP_SECONDS:
                    self._erase(folder)
                continue
            if job["state"] == "working":
                job.update(state="queued", message="Waiting for its turn.")
                self._save(job)
            self.jobs[job["id"]] = job
        # A job whose phone is no longer paired (the phone list was deleted and made
        # again, say) can never be fetched: it must not keep the laptop busy for
        # hours ahead of photos somebody is waiting for, and its photo must not stay.
        known = {phone["token_sha256"] for phone in self.phones}
        for job_id in [i for i, job in self.jobs.items() if job["owner"] not in known]:
            log("Removed a photo that belonged to a phone that is no longer paired.")
            self._remove(job_id)

    def _waiting(self, owner):
        queued = sum(1 for j in self.jobs.values() if j["owner"] == owner and j["state"] == "queued")
        return queued + self.uploading.get(owner, 0)

    def reserve(self, owner):
        with self.lock:
            if self._waiting(owner) >= MAX_WAITING:
                raise Problem(503, "Too many photos are waiting. Try later.")
            self.uploading[owner] = self.uploading.get(owner, 0) + 1

    def release(self, owner):
        with self.lock:
            self.uploading[owner] -= 1

    def new_folder(self):
        # The jobs folder may have gone since the start (tidied away while empty,
        # moved, deleted): make it again, or every upload from then on would fail.
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        while True:
            job_id = secrets.token_hex(8)
            try:
                self.folder(job_id).mkdir()
                return job_id
            except FileExistsError:
                pass

    def add_job(self, job_id, owner, level, input_name):
        job = {"id": job_id, "owner": owner, "level": level, "state": "queued", "input": input_name,
               "seq": time.time_ns(), "created": int(time.time()), "finished": None,
               "message": "Waiting for its turn.", "result_type": None}
        with self.lock:
            if not any(p["token_sha256"] == owner for p in self.phones):
                raise Problem(401, "This phone is not paired.")
            write_json(self.folder(job_id) / "job.json", job)
            self.jobs[job_id] = job
        self.wake.set()

    def _get(self, owner, job_id):
        job = self.jobs.get(job_id)
        if job is None or job["owner"] != owner:
            raise Problem(404, "No such job.")
        return job

    def _progress(self, job_id):
        try:
            with open(self.folder(job_id) / "progress.json", "rb") as f:
                data = json.loads(f.read(4096))
            number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            progress = data.get("progress")
            eta = data.get("eta_seconds")
            return (min(1.0, max(0.0, float(progress))) if number(progress) else 0.0,
                    max(0, eta) if number(eta) else None,
                    clean_text(data.get("message") or ""))
        except Exception:
            return None

    def _view(self, job):
        state, position, eta, message = job["state"], 0, None, job["message"]
        progress = 1.0 if state == "done" else 0.0
        if state == "queued":
            position = sum(1 for j in self.jobs.values() if j["state"] == "queued" and j["seq"] < job["seq"])
            position += 1 if self.running else 0
        elif state == "working":
            read = self._progress(job["id"])
            if read:
                job["_last"] = read
            progress, eta, said = job.get("_last", (0.0, None, ""))
            message = said or message
        return {"id": job["id"], "state": state, "level": job["level"], "position": position,
                "progress": progress, "eta_seconds": eta, "message": message,
                "created": job["created"], "result_type": job["result_type"]}

    def view(self, owner, job_id):
        with self.lock:
            return self._view(self._get(owner, job_id))

    def list_jobs(self, owner):
        with self.lock:
            mine = sorted((j for j in self.jobs.values() if j["owner"] == owner),
                          key=lambda j: j["seq"], reverse=True)
            return [self._view(j) for j in mine]

    def open_result(self, owner, job_id):
        with self.lock:
            job = self._get(owner, job_id)
            if job["state"] != "done":
                raise Problem(409, "Not ready yet.")
            ext = "jpg" if job["result_type"] == "image/jpeg" else "png"
            try:
                return open(self.folder(job_id) / f"result.{ext}", "rb"), job["result_type"]
            except OSError:
                raise Problem(404, "The finished photo is gone.")

    def delete(self, owner, job_id):
        with self.lock:
            self._get(owner, job_id)
            self._remove(job_id)
        self.wake.set()

    def _remove(self, job_id):
        self.jobs.pop(job_id, None)
        if self.running and self.running[0] == job_id:
            self.running[1].stop()
            self.running = None
        self._erase(self.folder(job_id))

    def _erase(self, folder):
        # job.json goes first, so a restart never brings the job back.
        try:
            (folder / "job.json").unlink(missing_ok=True)
        except OSError:
            pass
        for _ in range(20):  # Windows lets go of a stopped worker's files a moment late
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                return
            time.sleep(0.1)
        self.trash.add(folder)  # still in use (being downloaded?): try again later

    def empty_trash(self):
        with self.lock:
            for folder in list(self.trash):
                shutil.rmtree(folder, ignore_errors=True)
                if not folder.exists():
                    self.trash.discard(folder)

    def cleanup(self):
        with self.lock:
            limit = time.time() - KEEP_SECONDS
            for job_id in [i for i, j in self.jobs.items()
                           if j["state"] in ("done", "failed") and (j["finished"] or 0) < limit]:
                self._remove(job_id)
        self.empty_trash()

    # ----- the one-at-a-time worker

    def start(self):
        self.load_jobs()
        self.thread = threading.Thread(target=self._schedule, daemon=True)
        self.thread.start()

    def close(self):
        self.stopping.set()
        self.wake.set()
        if self.thread:
            self.thread.join(30)
        with self.lock:
            if self.running:
                job_id, worker = self.running
                worker.stop()
                self.running = None
                if job_id in self.jobs:
                    self.jobs[job_id].update(state="queued", message="Waiting for its turn.")
                    self._save(self.jobs[job_id])

    def _schedule(self):
        awake, next_cleanup = False, 0.0
        while not self.stopping.is_set():
            busy = False
            try:
                with self.lock:
                    if self.running and self.running[1].proc.poll() is not None:
                        self._finish()
                    if not self.running:
                        self._start_next()
                    busy = self.running is not None or any(j["state"] == "queued" for j in self.jobs.values())
                if busy != awake:
                    stay_awake(busy)
                    awake = busy
                self.empty_trash()
                if time.monotonic() >= next_cleanup:
                    self.cleanup()
                    next_cleanup = time.monotonic() + 60
            except Exception as error:
                log(f"Problem while handling jobs: {type(error).__name__}")
                self.stopping.wait(2)
            self.wake.wait(0.1 if busy else 1.0)
            self.wake.clear()
        if awake:
            stay_awake(False)

    def _start_next(self):
        waiting = [j for j in self.jobs.values() if j["state"] == "queued"]
        if not waiting:
            return
        job = min(waiting, key=lambda j: j["seq"])
        folder = self.folder(job["id"])
        try:
            for name in ("result.jpg", "result.png", "progress.json"):
                (folder / name).unlink(missing_ok=True)
            command = [self.python, str(self.worker_script), "--in", str(folder / job["input"]),
                       "--out", str(folder / "result"), "--level", job["level"],
                       "--progress", str(folder / "progress.json")]
            if not self.worker_script.is_file():
                raise OSError("no worker script")
            worker = Worker(command, str(self.worker_script.parent), folder / "worker_errors.txt")
        except OSError:
            job.update(state="failed", finished=time.time(),
                       message="The laptop could not start the photo program.")
            self._save(job)
            return
        self.running = (job["id"], worker)
        job.pop("_last", None)
        job.update(state="working", message="Working on your photo.")
        self._save(job)
        log("Started working on a photo.")

    def _finish(self):
        job_id, worker = self.running
        worker.close()
        self.running = None
        job = self.jobs.get(job_id)
        if job is None:
            return
        job.pop("_last", None)
        folder, code = self.folder(job_id), worker.proc.returncode
        results = [p for p in (folder / "result.jpg", folder / "result.png") if p.is_file()]
        if code == 0 and results:
            newest = max(results, key=lambda p: p.stat().st_mtime_ns)
            job.update(state="done", message="Your photo is ready.", result_type=TYPES[newest.suffix[1:]])
            log("A photo is ready.")
        else:
            reason = ""
            if code != 0:
                try:
                    with open(folder / "worker_errors.txt", "rb") as f:
                        f.seek(max(0, f.seek(0, os.SEEK_END) - 8192))
                        lines = f.read().decode("utf-8", "replace").splitlines()
                    reason = next((clean_text(x) for x in reversed(lines) if clean_text(x)), "")
                except OSError:
                    pass
            job.update(state="failed", message=reason or ("The laptop made no picture." if code == 0
                                                          else "The photo program stopped early."))
            log("A photo could not be protected.")
        job["finished"] = time.time()
        self._save(job)


# ---------------------------------------------------------------- web server

def check_picture(path):
    """Return 'png' or 'jpg'. Reads only the header, never the whole picture."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head == b"\x89PNG\r\n\x1a\n":
        kind = "png"
    elif head[:3] == b"\xff\xd8\xff":
        kind = "jpg"
    else:
        raise Problem(415, "That is not a PNG or JPEG photo.")
    try:
        with Image.open(path, formats=("PNG", "JPEG")) as picture:
            width, height = picture.size
    except Image.DecompressionBombError:
        raise Problem(413, "That photo has too many pixels.")
    except Exception:
        raise Problem(415, "That is not a PNG or JPEG photo.")
    if width * height > MAX_PIXELS or max(width, height) > MAX_SIDE:
        raise Problem(413, "That photo has too many pixels.")
    return kind


def load_page():
    """The browser page and its script: path -> (bytes, content type)."""
    page = {}
    for path, (name, content_type) in PAGE_FILES.items():
        file = PAGE_DIR / name
        try:
            body = file.read_bytes()
            body.decode("utf-8")
        except (OSError, UnicodeError):
            body = b""
        if not body:
            raise StartError(f"I cannot read a file of the phone's browser page: {file}\n"
                             "Put that file back next to me and start me again.")
        page[path] = (body, content_type)
    return page


class Deadline:
    """Cuts a connection that takes too long, however slowly it trickles."""

    def __init__(self, sock):
        self.sock, self.timer = sock, None

    def set(self, seconds):
        self.cancel()
        self.timer = threading.Timer(seconds, self._cut)
        self.timer.daemon = True
        self.timer.start()

    def _cut(self):
        try:
            socket.socket.shutdown(self.sock, socket.SHUT_RDWR)
        except OSError:
            pass

    def cancel(self):
        if self.timer:
            self.timer.cancel()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share the port

    def __init__(self, address, app, cert, key):
        self.app = app
        self.page = load_page()  # before the port is taken: a missing file stops the start
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.load_cert_chain(cert, key)
        self.slots = threading.BoundedSemaphore(MAX_REQUESTS)
        self.busy_slots = threading.BoundedSemaphore(4)  # for saying "busy" politely
        self.local = threading.local()
        super().__init__(address, Handler)

    def process_request(self, request, client_address):
        if self.slots.acquire(blocking=False):
            slot = self.slots
        elif self.busy_slots.acquire(blocking=False):
            slot = self.busy_slots
        else:
            self.shutdown_request(request)
            return
        threading.Thread(target=self._serve_one, args=(request, client_address, slot), daemon=True).start()

    def _serve_one(self, request, client_address, slot):
        deadline = None
        try:
            request.settimeout(IDLE_TIMEOUT)
            request = self.context.wrap_socket(request, server_side=True, do_handshake_on_connect=False)
            deadline = Deadline(request)
            deadline.set(HEADER_DEADLINE)
            request.do_handshake()
            self.local.deadline, self.local.busy = deadline, slot is self.busy_slots
            self.finish_request(request, client_address)
        except OSError:
            pass  # the other side went away, or did not speak TLS
        except Exception as error:
            log(f"Problem with a request: {type(error).__name__}")
        finally:
            if deadline:
                deadline.cancel()
            self.shutdown_request(request)
            slot.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = IDLE_TIMEOUT

    def parse_request(self):
        self.expects_continue = False
        self.answered = False
        self.unread = 0
        ok = super().parse_request()
        if ok:
            values = self.headers.get_all("Content-Length") or []
            if len(values) == 1 and re.fullmatch(r"[0-9]{1,15}", values[0].strip()):
                self.unread = int(values[0])
        return ok

    def handle_expect_100(self):
        self.expects_continue = True  # say "go on" only once the upload is accepted
        return True

    def do_GET(self):
        self.route()

    do_POST = do_DELETE = do_GET

    # ----- answers

    def send_bytes(self, status, body, content_type="application/json", extra=()):
        self.answered = True
        self.close_connection = True
        self.send_response(status)
        if status != 204:
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status, data):
        self.send_bytes(status, json.dumps(data).encode("utf-8"))

    def send_error(self, code, message=None, explain=None):
        status = 404 if code == 501 else 400
        self.send_json(status, {"error": "Not found." if status == 404 else "Bad request."})

    def version_string(self):
        return "cloak-helper"

    def log_message(self, *args):
        pass

    def log_request(self, code="-", size="-"):
        # Only known words are written: never a token, a code or a query string.
        path = getattr(self, "path", "").split("?", 1)[0]
        match = JOB_PATH.fullmatch(path)
        if match:
            path = "/jobs/<id>" + (match.group(2) or "")
        elif path not in ("/", "/phone_page.js", "/hello", "/pair", "/levels", "/jobs"):
            path = "(other)"
        method = self.command if getattr(self, "command", None) in ("GET", "POST", "DELETE") else "?"
        log(f"{self.client_address[0]}  {method} {path}  {int(code)}")

    def drain(self):
        """Read the rest of a refused upload, so the phone gets to see the answer."""
        left = min(self.unread, MAX_UPLOAD)
        if not left or self.expects_continue:
            return
        end = time.monotonic() + 10
        try:
            self.connection.settimeout(2)
            while left > 0 and time.monotonic() < end:
                got = self.rfile.read1(min(CHUNK, left))
                if not got:
                    break
                left -= len(got)
        except OSError:
            pass

    # ----- requests

    def route(self):
        try:
            self.refuse_other_websites()
            if self.server.local.busy:
                raise Problem(503, "The laptop is busy. Try again soon.")
            self.dispatch()
        except Problem as problem:
            self.send_json(problem.status, {"error": problem.words})
            self.drain()
        except OSError as error:
            if not self.answered and not isinstance(error, (ConnectionError, TimeoutError, ssl.SSLError)):
                self.send_json(503, {"error": "The laptop could not save or read a file."})
                self.drain()
            self.close_connection = True
        except Exception as error:
            log(f"Problem with a request: {type(error).__name__}")
            if not self.answered:
                self.send_json(500, {"error": "Something went wrong on the laptop."})
            self.close_connection = True

    def refuse_other_websites(self):
        """A browser says which website made it ask. The phone app sends neither header."""
        sites = self.headers.get_all("Sec-Fetch-Site") or []
        origins = self.headers.get_all("Origin") or []
        refused = any(site.strip().lower() in ("cross-site", "same-site") for site in sites)
        if origins and not refused:
            # The address the request really came to, not the Host header, which the asker chooses.
            host, port = self.connection.getsockname()[:2]
            own = f"https://{host}" + ("" if port == 443 else f":{port}")
            refused = any(origin.strip() != own for origin in origins)
        if refused:
            raise Problem(403, "Refused. Another website may not use this laptop. Type the laptop's "
                               "address numbers into the browser yourself.")

    def dispatch(self):
        app, method = self.server.app, self.command
        path, _, query = self.path.partition("?")
        if method == "GET" and path in self.server.page:
            body, content_type = self.server.page[path]
            return self.send_bytes(200, body, content_type, PAGE_HEADERS)
        if method == "GET" and path == "/levels":
            self.auth()
            return self.send_json(200, {"levels": list(app.levels)})
        if method == "GET" and path == "/hello":
            return self.send_json(200, {"app": "cloak-helper", "protocol": 1, "name": app.name})
        if method == "POST" and path == "/pair":
            return self.pair()
        match = JOB_PATH.fullmatch(path)
        if path == "/jobs" and method in ("GET", "POST"):
            owner = self.auth()
            if method == "POST":
                return self.upload(owner, query)
            return self.send_json(200, {"jobs": app.list_jobs(owner)})
        if match and method == "GET":
            owner = self.auth()
            if match.group(2):
                return self.result(owner, match.group(1))
            return self.send_json(200, app.view(owner, match.group(1)))
        if match and method == "DELETE" and not match.group(2):
            app.delete(self.auth(), match.group(1))
            return self.send_bytes(204, b"")
        raise Problem(404, "Not found.")

    def auth(self):
        match = re.fullmatch(r"Bearer ([A-Za-z0-9_-]{43})", self.headers.get("Authorization", ""))
        owner = self.server.app.owner_of(match.group(1)) if match else None
        if owner is None:
            raise Problem(401, "This phone is not paired.")
        return owner

    def length(self, limit):
        values = self.headers.get_all("Content-Length")
        if not values or self.headers.get("Transfer-Encoding"):
            raise Problem(411, "The phone did not say how big the data is.")
        if len(values) != 1 or not re.fullmatch(r"[0-9]{1,15}", values[0].strip()):
            raise Problem(400, "Bad request.")
        if int(values[0]) > limit:
            raise Problem(413, "That is too big.")
        return int(values[0])

    def body_chunks(self, length):
        if self.expects_continue:
            self.expects_continue = False
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        while length > 0:
            got = self.rfile.read1(min(CHUNK, length))
            if not got:
                raise Problem(400, "The data stopped half way.")
            length -= len(got)
            self.unread = length
            yield got

    def pair(self):
        body = b"".join(self.body_chunks(self.length(4096)))
        try:
            data = json.loads(body.decode("utf-8"))
            code, device = data["code"], data["device"]
            assert isinstance(code, str) and re.fullmatch(r"[0-9]{6}", code)
            assert isinstance(device, str) and len(device) <= 60
        except Exception:
            raise Problem(400, "Bad request.")
        self.send_json(200, {"token": self.server.app.pair(code, clean_text(device, 60) or "phone")})

    def upload(self, owner, query):
        app = self.server.app
        level = parse_qs(query).get("level", [])
        if len(level) != 1 or level[0] not in LEVELS:
            raise Problem(400, "Pick clean, balanced or strong.")
        if level[0] not in app.levels:
            can = " and ".join(LEVEL_NAMES[name] for name in app.levels)
            raise Problem(400, f"This laptop can only do {can} for now. Pick that.")
        length = self.length(MAX_UPLOAD)
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() not in TYPES.values():
            raise Problem(415, "That is not a PNG or JPEG photo.")
        app.reserve(owner)
        # Only a paired phone gets the long time limit; everyone else keeps the short one.
        self.server.local.deadline.set(TRANSFER_DEADLINE)
        folder, kept = None, False
        try:
            job_id = app.new_folder()
            folder = app.folder(job_id)
            part = folder / "input.part"
            with open(part, "wb") as f:
                for chunk in self.body_chunks(length):
                    f.write(chunk)
            input_name = "input." + check_picture(part)
            os.replace(part, folder / input_name)
            app.add_job(job_id, owner, level[0], input_name)
            kept = True
        finally:
            app.release(owner)
            if folder and not kept:
                shutil.rmtree(folder, ignore_errors=True)
        self.send_json(201, {"id": job_id})

    def result(self, owner, job_id):
        f, content_type = self.server.app.open_result(owner, job_id)
        with f:
            self.server.local.deadline.set(TRANSFER_DEADLINE)
            self.answered = True
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while chunk := f.read(CHUNK):
                self.wfile.write(chunk)


# ---------------------------------------------------------------- start and console

def home_address():
    """The laptop's address on the home network. No packet is sent anywhere."""
    def usable(text):
        try:
            ip = ipaddress.ip_address(text)
        except ValueError:
            return False
        return any(ip in ipaddress.ip_network(n) for n in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12"))

    if os.name == "nt":  # the adapter that has the way to the router
        try:
            text = subprocess.run(["route", "print", "-4", "0.0.0.0"], capture_output=True,
                                  timeout=15).stdout.decode("ascii", "replace")
            found = [(int(m[2]), m[1]) for m in re.findall(
                r"^\s*0\.0\.0\.0\s+0\.0\.0\.0\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", text, re.M)
                if usable(m[0]) and usable(m[1])]
            if found:
                return min(found)[1]
        except (OSError, subprocess.SubprocessError):
            pass
    for router in ("192.168.0.1", "192.168.1.1", "10.0.0.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((router, 9))  # for UDP this only picks a way, it sends nothing
                if usable(s.getsockname()[0]):
                    return s.getsockname()[0]
        except OSError:
            pass
    return None


def show_code(app):
    code = app.new_code()
    print(f"\nPairing code: {code}   (valid for 10 minutes, works once)\n", flush=True)


HELP = 'Type "code" for a new pairing code, "phones", "forget <number>" or "quit".'


def console(app):
    while True:
        try:
            words = input().split()
        except EOFError:  # no keyboard: keep serving until the window closes
            threading.Event().wait()
        if not words:
            continue
        command = words[0].lower()
        if command == "quit":
            return
        if command == "code":
            show_code(app)
        elif command == "phones":
            with app.lock:
                phones = list(app.phones)
            for number, phone in enumerate(phones, 1):
                when = time.strftime("%d %b %Y", time.localtime(phone.get("added", 0)))
                print(f"  {number}. {clean_text(phone['device'], 60)}  (paired {when})")
            if not phones:
                print("No phone is paired yet.")
        elif command == "forget" and len(words) == 2 and words[1].isdecimal():
            try:
                name = app.forget(int(words[1]))
            except OSError:  # an error here would stop the helper and the photo being worked on
                print("Could not save that, so the phone is still paired. Is the disk full?")
            else:
                print(f"Forgot {name} and removed its photos from the laptop." if name is not None
                      else 'No phone has that number. Type "phones" to see them.')
        else:
            print(HELP)
        sys.stdout.flush()


def main(argv=None):
    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    parser = argparse.ArgumentParser(description="The laptop helper for the phone app.")
    parser.add_argument("--host", help="the laptop's address on your Wi-Fi")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--worker", default=str(ROOT / "engine" / "protect_photo.py"))
    parser.add_argument("--python", default=str(venv_python))
    parser.add_argument("--state", default=str(HERE / "state"))
    parser.add_argument("--jobs", default=str(HERE / "jobs"))
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    app = server = None
    try:
        host = args.host or home_address()
        if not host or host == "0.0.0.0":
            raise StartError("I cannot find your home Wi-Fi address. Connect to Wi-Fi, "
                             "or start me with --host and the laptop's address.")
        app = App(args.state, args.jobs, args.worker, args.python)
        cert, key = ensure_certificate(app.state_dir)
        try:
            server = Server((host, args.port), app, cert, key)
        except ssl.SSLError:
            raise StartError(f"The safety certificate in {app.state_dir} is damaged.")
        except OSError:
            raise StartError("I cannot use that address and port. Is the helper already running?")
        app.start()
    except StartError as error:
        print(error)
        return 1

    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    print("Cloak helper is running. Keep this window open.\n")
    print(f"Type this into the phone:  {host}:{port}")
    print(f"Certificate check (the phone must show the same):  {fingerprint(cert)}")
    for path in (app.worker_script, Path(app.python)):
        if not path.is_file():
            print(f"Warning: this file is missing, so photos cannot be made yet: {path}")
    app.levels = worker_levels(app.python, app.worker_script)
    if len(app.levels) < len(LEVELS):
        can = " and ".join(LEVEL_NAMES[name] for name in app.levels)
        print(f"Note: for now this laptop can only do the level {can}. "
              "The others need the body-parts model, which is not installed yet.")
    show_code(app)
    print(HELP, flush=True)
    try:
        console(app)
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping...", flush=True)
        server.shutdown()
        server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
