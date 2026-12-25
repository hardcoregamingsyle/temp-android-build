"""Tests that act like the phone. Everything stays on 127.0.0.1 and in temporary folders."""
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import cloak_server as cs

HERE = Path(__file__).resolve().parent


def picture(kind, size=(32, 24)):
    out = io.BytesIO()
    Image.new("RGB", size, (200, 30, 90)).save(out, kind)
    return out.getvalue()


def alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value == 259


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cert_dir = Path(tempfile.mkdtemp())
        cls.cert, cls.key = cs.ensure_certificate(cls.cert_dir)
        der = ssl.PEM_cert_to_DER_cert(cls.cert.read_text())
        cls.pin = hashlib.sha256(der).digest()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.cert_dir, ignore_errors=True)

    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp, True)
        env = mock.patch.dict(os.environ, {"CLOAK_FAKE_SECONDS": "0.3", "CLOAK_FAKE_FAIL": "0",
                                           "CLOAK_FAKE_PIDFILE": str(self.temp / "pid")})
        env.start()
        self.addCleanup(env.stop)
        quiet = mock.patch.object(cs, "log", lambda line: self.lines.append(line))
        self.lines = []
        quiet.start()
        self.addCleanup(quiet.stop)
        self.start()
        self.addCleanup(self.stop)

    def start(self):
        self.app = cs.App(self.temp / "state", self.temp / "jobs", HERE / "fake_worker.py",
                          sys.executable, name="test-laptop")
        self.server = cs.Server(("127.0.0.1", 0), self.app, self.cert, self.key)
        self.app.start()
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def stop(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.app.close()
            self.thread.join(5)
            self.server = None

    # ----- the pretend phone

    def connect(self):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.load_verify_locations(self.cert)
        conn = http.client.HTTPSConnection("127.0.0.1", self.server.server_address[1],
                                           context=context, timeout=20)
        conn.connect()
        self.assertEqual(hashlib.sha256(conn.sock.getpeercert(True)).digest(), self.pin)
        return conn

    def call(self, method, path, body=None, token=None, headers=None):
        headers = dict(headers or {})
        if token:
            headers["Authorization"] = "Bearer " + token
        conn = self.connect()
        try:
            conn.request(method, path, body=body, headers=headers)
            answer = conn.getresponse()
            data = answer.read()
            if answer.getheader("Content-Type") == "application/json":
                data = json.loads(data)
                if answer.status >= 400:
                    self.assertEqual(list(data), ["error"])
            return answer.status, data
        finally:
            conn.close()

    def raw(self, method, path, headers):
        conn = self.connect()
        try:
            conn.putrequest(method, path)
            for name, value in headers.items():
                conn.putheader(name, value)
            conn.endheaders()
            answer = conn.getresponse()
            return answer.status, json.loads(answer.read())
        finally:
            conn.close()

    def pair(self, device="test phone", code=None):
        code = code or self.app.new_code()
        return self.call("POST", "/pair", json.dumps({"code": code, "device": device}))

    def token(self, device="test phone"):
        status, data = self.pair(device)
        self.assertEqual(status, 200)
        return data["token"]

    def upload(self, token, data=None, kind="image/png", level="balanced"):
        return self.call("POST", "/jobs?level=" + level, data or picture("PNG"), token,
                         {"Content-Type": kind})

    def job(self, token, data=None, **kw):
        status, answer = self.upload(token, data, **kw)
        self.assertEqual(status, 201, answer)
        return answer["id"]

    def wait(self, token, job_id, *states, seconds=90):  # generous: the laptop may be busy with long runs
        end = time.time() + seconds
        while time.time() < end:
            status, job = self.call("GET", "/jobs/" + job_id, token=token)
            self.assertEqual(status, 200)
            if job["state"] in states:
                return job
            time.sleep(0.05)
        self.fail(f"job never became {states}: {job}")

    def assert_goes_away(self, path):
        end = time.time() + 10
        while path.exists() and time.time() < end:
            time.sleep(0.05)
        self.assertFalse(path.exists(), list(path.rglob("*")))

    def worker_pid(self):
        end = time.time() + 10
        while time.time() < end:
            try:
                return int((self.temp / "pid").read_text())
            except (OSError, ValueError):
                time.sleep(0.05)
        self.fail("worker did not start")


class Tests(Base):
    def test_hello(self):
        self.assertEqual(self.call("GET", "/hello"),
                         (200, {"app": "cloak-helper", "protocol": 1, "name": "test-laptop"}))

    def test_pairing_and_code_reuse(self):
        code = self.app.new_code()
        wrong = "000000" if code != "000000" else "111111"
        self.assertEqual(self.pair(code=wrong)[0], 403)
        status, data = self.pair(code=code)
        self.assertEqual(status, 200)
        self.assertRegex(data["token"], r"^[A-Za-z0-9_-]{43}$")
        stored = (self.temp / "state" / "phones.json").read_text()
        self.assertNotIn(data["token"], stored)
        self.assertIn(hashlib.sha256(data["token"].encode()).hexdigest(), stored)
        self.assertEqual(self.pair(code=code)[0], 403)  # works once
        self.assertEqual(self.call("POST", "/pair", "{}")[0], 400)
        self.assertEqual(self.pair(device="x" * 61)[0], 400)

    def test_old_code(self):
        code = self.app.new_code()
        self.app.code_until = time.monotonic() - 1
        self.assertEqual(self.pair(code=code)[0], 403)

    def test_lockout(self):
        code = self.app.new_code()
        wrong = "000000" if code != "000000" else "111111"
        for _ in range(5):
            self.assertEqual(self.pair(code=wrong)[0], 403)
        self.assertEqual(self.pair(code=code)[0], 429)
        self.assertEqual(self.pair(code=wrong)[0], 429)
        self.assertEqual(self.pair(code=self.app.new_code())[0], 200)

    def test_token_needed(self):
        token = self.token()
        job_id = self.job(token)
        calls = [("POST", "/jobs?level=clean"), ("GET", "/jobs"), ("GET", "/jobs/" + job_id),
                 ("GET", f"/jobs/{job_id}/result"), ("DELETE", "/jobs/" + job_id)]
        for method, path in calls:
            for bad in (None, "A" * 43, "short"):
                body = picture("PNG") if method == "POST" else None
                self.assertEqual(self.call(method, path, body, bad)[0], 401, (method, path, bad))
        self.assertEqual(self.call("GET", "/jobs/" + job_id, token=token)[0], 200)
        self.assertNotIn(token, "".join(self.lines))
        self.assertNotIn("level=", "".join(self.lines))

    def test_png_and_jpeg_whole_way(self):
        os.environ["CLOAK_FAKE_SECONDS"] = "1.5"
        token = self.token()
        png, jpg = picture("PNG"), picture("JPEG")
        first = self.job(token, png)
        second = self.job(token, jpg, kind="image/jpeg", level="strong")
        job = self.wait(token, first, "working")
        self.assertEqual(job["position"], 0)
        waiting = self.call("GET", "/jobs/" + second, token=token)[1]
        self.assertEqual((waiting["state"], waiting["position"], waiting["result_type"]), ("queued", 1, None))
        self.assertEqual(self.call("GET", f"/jobs/{first}/result", token=token)[0], 409)
        self.assertEqual(self.call("GET", f"/jobs/{second}/result", token=token)[0], 409)
        listed = self.call("GET", "/jobs", token=token)[1]["jobs"]
        self.assertEqual([j["id"] for j in listed], [second, first])
        self.assertEqual(set(listed[0]), {"id", "state", "level", "position", "progress",
                                          "eta_seconds", "message", "created", "result_type"})
        for job_id, data, kind in ((first, png, "image/png"), (second, jpg, "image/jpeg")):
            done = self.wait(token, job_id, "done", "failed")
            self.assertEqual((done["state"], done["result_type"], done["progress"]), ("done", kind, 1.0))
            conn = self.connect()
            conn.request("GET", f"/jobs/{job_id}/result", headers={"Authorization": "Bearer " + token})
            answer = conn.getresponse()
            self.assertEqual(answer.getheader("Content-Type"), kind)
            self.assertEqual(answer.getheader("Content-Length"), str(len(data)))
            self.assertEqual(answer.read(), data)
            conn.close()

    def test_bad_uploads(self):
        token = self.token()
        self.assertEqual(self.upload(token, b"this is not a photo" * 100)[0], 415)
        self.assertEqual(self.upload(token, b"\x89PNG\r\n\x1a\nrubbish")[0], 415)
        self.assertEqual(self.upload(token, picture("GIF"))[0], 415)
        self.assertEqual(self.upload(token, kind="text/plain")[0], 415)
        self.assertEqual(self.upload(token, picture("PNG", (12001, 1)))[0], 413)
        self.assertEqual(self.upload(token, level="huge")[0], 400)
        auth = {"Authorization": "Bearer " + token, "Content-Type": "image/png"}
        self.assertEqual(self.raw("POST", "/jobs?level=clean", auth)[0], 411)
        too_long = dict(auth, **{"Content-Length": str(cs.MAX_UPLOAD + 1)})
        self.assertEqual(self.raw("POST", "/jobs?level=clean", too_long)[0], 413)
        self.assertEqual(list((self.temp / "jobs").iterdir()), [])

    def test_a_jobs_folder_that_went_missing_comes_back(self):
        token = self.token()
        shutil.rmtree(self.temp / "jobs")
        self.assertEqual(self.call("GET", "/jobs", token=token), (200, {"jobs": []}))
        self.wait(token, self.job(token), "done")
        self.assertTrue((self.temp / "jobs").is_dir())

    def test_too_many_waiting(self):
        os.environ["CLOAK_FAKE_SECONDS"] = "60"
        token = self.token()
        with mock.patch.object(cs, "MAX_WAITING", 2):
            self.wait(token, self.job(token), "working")
            self.job(token)
            self.job(token)
            self.assertEqual(self.upload(token)[0], 503)

    def test_busy(self):
        for _ in range(cs.MAX_REQUESTS):
            self.assertTrue(self.server.slots.acquire(blocking=False))
        try:
            self.assertEqual(self.call("GET", "/hello")[0], 503)
        finally:
            for _ in range(cs.MAX_REQUESTS):
                self.server.slots.release()

    def test_other_phone(self):
        mine, theirs = self.token("one"), self.token("two")
        job_id = self.job(mine)
        self.wait(mine, job_id, "done")
        self.assertEqual(self.call("GET", "/jobs", token=theirs), (200, {"jobs": []}))
        for method, path in (("GET", ""), ("GET", "/result"), ("DELETE", "")):
            self.assertEqual(self.call(method, f"/jobs/{job_id}{path}", token=theirs)[0], 404)
        self.assertEqual(self.call("GET", f"/jobs/{job_id}/result", token=mine)[0], 200)
        self.assertEqual(self.app.forget(1), "one")
        self.assertEqual(self.call("GET", "/jobs", token=mine)[0], 401)
        self.assert_goes_away(self.temp / "jobs" / job_id)

    def test_delete_running_job(self):
        os.environ["CLOAK_FAKE_SECONDS"] = "60"
        token = self.token()
        job_id = self.job(token)
        pid = self.worker_pid()
        self.assertTrue(alive(pid))
        self.assertEqual(self.call("DELETE", "/jobs/" + job_id, token=token), (204, b""))
        end = time.time() + 10
        while alive(pid) and time.time() < end:
            time.sleep(0.05)
        self.assertFalse(alive(pid))
        self.assert_goes_away(self.temp / "jobs" / job_id)
        self.assertEqual(self.call("GET", "/jobs/" + job_id, token=token)[0], 404)

    def test_failed_worker(self):
        os.environ["CLOAK_FAKE_FAIL"] = "1"
        token = self.token()
        job = self.wait(token, self.job(token), "failed", "done")
        self.assertEqual((job["state"], job["message"]), ("failed", "The pretend worker was told to fail."))
        self.assertEqual(self.call("GET", f"/jobs/{job['id']}/result", token=token)[0], 409)

    def test_restart(self):
        os.environ["CLOAK_FAKE_SECONDS"] = "60"
        token = self.token()
        first, second = self.job(token), self.job(token)
        self.wait(token, first, "working")
        pid = self.worker_pid()
        self.stop()
        self.assertFalse(alive(pid))
        for job_id in (first, second):
            notes = json.loads((self.temp / "jobs" / job_id / "job.json").read_text())
            self.assertEqual(notes["state"], "queued")
        os.environ["CLOAK_FAKE_SECONDS"] = "0.2"
        self.start()
        self.wait(token, first, "done")
        self.wait(token, second, "done")
        self.stop()
        self.start()
        self.assertEqual(self.call("GET", "/jobs/" + second, token=token)[1]["state"], "done")

    def test_jobs_of_a_phone_that_is_gone_are_removed_at_start(self):
        os.environ["CLOAK_FAKE_SECONDS"] = "60"
        token, other = self.token(), self.token()
        mine, theirs = self.job(token), self.job(other)
        self.stop()
        phones = self.temp / "state" / "phones.json"
        kept = json.loads(phones.read_text())
        kept["phones"] = [p for p in kept["phones"] if p["token_sha256"] == cs.hashlib.sha256(token.encode()).hexdigest()]
        self.assertEqual(len(kept["phones"]), 1)
        phones.write_text(json.dumps(kept))
        os.environ["CLOAK_FAKE_SECONDS"] = "0.2"
        self.start()
        self.assertFalse((self.temp / "jobs" / theirs).exists())
        self.assertEqual(self.call("GET", "/jobs/" + theirs, token=other)[0], 401)
        self.wait(token, mine, "done")

    def test_a_level_the_laptop_cannot_do_is_refused_in_plain_words(self):
        token = self.token()
        self.app.levels = ("strong",)
        status, data = self.upload(token, level="clean")
        self.assertEqual(status, 400)
        self.assertIn("Strongest", data["error"])
        self.assertEqual(self.call("GET", "/jobs", token=token)[1]["jobs"], [])
        self.assertEqual(self.upload(token, level="strong")[0], 201)

    def test_the_worker_is_asked_which_levels_it_can_do(self):
        python, worker = sys.executable, HERE / "fake_worker.py"
        self.assertEqual(cs.worker_levels(python, worker), ("clean", "balanced", "strong"))
        with mock.patch.dict(os.environ, {"CLOAK_FAKE_LEVELS": "strong"}):
            self.assertEqual(cs.worker_levels(python, worker), ("strong",))
        self.assertEqual(cs.worker_levels(python, HERE / "no_such_worker.py"), ("clean", "balanced", "strong"))

    def test_old_jobs_removed(self):
        token = self.token()
        job_id = self.job(token)
        self.wait(token, job_id, "done")
        self.app.jobs[job_id]["finished"] = time.time() - cs.KEEP_SECONDS - 5
        self.app.cleanup()
        self.assertEqual(self.call("GET", "/jobs/" + job_id, token=token)[0], 404)
        self.assertFalse((self.temp / "jobs" / job_id).exists())

    def test_forget_when_the_list_cannot_be_saved(self):
        token = self.token()
        printed = []
        with mock.patch.object(cs.os, "replace", side_effect=PermissionError), \
                mock.patch.object(cs.time, "sleep"), \
                mock.patch("builtins.input", side_effect=["forget 1", "quit"]), \
                mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            cs.console(self.app)  # must come back through "quit", not through the error
        self.assertIn("still paired", "".join(printed))
        self.assertEqual(self.call("GET", "/jobs", token=token)[0], 200)
        self.assertEqual(list((self.temp / "state").glob("*.tmp")), [])

    def test_notes_reach_the_disk_before_the_rename(self):
        steps, real_sync, real_replace = [], os.fsync, os.replace
        target = self.temp / "notes.json"

        def sync(number):
            steps.append(("sync", os.fstat(number).st_size))
            real_sync(number)

        def replace(a, b):
            steps.append(("replace", Path(a).stat().st_size))
            real_replace(a, b)

        with mock.patch.object(cs.os, "fsync", sync), mock.patch.object(cs.os, "replace", replace):
            cs.write_json(target, {"a": 1})
        size = len('{"a": 1}')
        self.assertEqual(steps, [("sync", size), ("replace", size)])
        with mock.patch.object(cs.os, "fsync", side_effect=OSError("disk full")):
            self.assertRaises(OSError, cs.write_json, target, {"a": 2})
        self.assertEqual(json.loads(target.read_text()), {"a": 1})
        self.assertEqual(list(self.temp.glob("*.tmp")), [])

    def test_damaged_phone_list_says_what_to_do(self):
        self.stop()
        (self.temp / "state" / "phones.json").write_bytes(b"\0" * 40)
        with self.assertRaisesRegex(cs.StartError, "Delete that one file"):
            cs.App(self.temp / "state", self.temp / "jobs", HERE / "fake_worker.py", sys.executable)

    def test_damaged_job_goes_when_old(self):
        self.stop()
        old, new = self.temp / "jobs" / ("a" * 16), self.temp / "jobs" / ("b" * 16)
        for folder in (old, new):
            folder.mkdir()
            (folder / "input.png").write_bytes(picture("PNG"))
            (folder / "job.json").write_bytes(b"\0" * 40)
        then = time.time() - cs.KEEP_SECONDS - 60
        os.utime(old / "job.json", (then, then))
        self.start()
        self.assertFalse(old.exists())
        self.assertTrue((new / "input.png").exists())

    def test_stranger_cannot_hold_a_place(self):
        with mock.patch.object(cs, "HEADER_DEADLINE", 1.5):
            for path, length in (("/pair", 4096), ("/jobs?level=clean", 100000)):
                conn = self.connect()
                self.addCleanup(conn.close)
                conn.putrequest("POST", path)
                conn.putheader("Content-Length", str(length))
                conn.endheaders()
                conn.sock.settimeout(0.2)
                start, cut = time.monotonic(), False
                while not cut and time.monotonic() - start < 8:
                    try:
                        conn.sock.send(b"x")  # one byte at a time, never silent for long
                        cut = not conn.sock.recv(4096)
                    except TimeoutError:
                        pass
                    except OSError:
                        cut = True
                self.assertTrue(cut, path)

    def test_paired_phone_may_be_slow(self):
        token = self.token()
        body = picture("PNG")
        with mock.patch.object(cs, "HEADER_DEADLINE", 1.0):
            conn = self.connect()
            self.addCleanup(conn.close)
            conn.putrequest("POST", "/jobs?level=clean")
            for name, value in (("Authorization", "Bearer " + token), ("Content-Type", "image/png"),
                                ("Content-Length", str(len(body)))):
                conn.putheader(name, value)
            conn.endheaders()
            conn.send(body[:10])
            time.sleep(2)
            conn.send(body[10:])
            answer = conn.getresponse()
            self.assertEqual(answer.status, 201)
            job_id = json.loads(answer.read())["id"]
        self.wait(token, job_id, "done")
        given, real = [], cs.Deadline.set

        def note(deadline, seconds):
            given.append(seconds)
            real(deadline, seconds)

        with mock.patch.object(cs.Deadline, "set", note):
            self.pair()
            self.call("GET", "/jobs", token=token)
            self.assertNotIn(cs.TRANSFER_DEADLINE, given)
            self.assertEqual(self.call("GET", f"/jobs/{job_id}/result", token=token)[0], 200)
            self.assertIn(cs.TRANSFER_DEADLINE, given)

    def test_strange_paths(self):
        token = self.token()
        secret = self.temp / "x"
        secret.write_text("keep me")
        before = sorted(p.name for p in self.temp.rglob("*"))
        for path in ("/jobs/../../x", "/jobs/..%2f..%2fx", "/jobs/ABCDEF0123456789", "/jobs/0123",
                     "/jobs/0123456789abcdef0", "/jobs/0123456789abcdeg", "/jobs/0123456789abcdef",
                     "/jobs/", "/state/key.pem", "//jobs//x", "/index.html", "/phone_page.html",
                     "/cloak_server.py", "/Levels", "/levels/"):
            for method in ("GET", "DELETE"):
                self.assertEqual(self.call(method, path, token=token)[0], 404, path)
        self.assertEqual(self.call("PUT", "/hello")[0], 404)
        # GET / is the browser page now; nothing else may be done with it.
        for method, path in (("DELETE", "/"), ("POST", "/"), ("POST", "/phone_page.js"), ("POST", "/levels")):
            self.assertEqual(self.call(method, path, token=token)[0], 404, (method, path))
        self.assertEqual(sorted(p.name for p in self.temp.rglob("*")), before)
        self.assertEqual(secret.read_text(), "keep me")


class BrowserPage(Base):
    def own_origin(self):
        return f"https://127.0.0.1:{self.server.server_address[1]}"

    def browser(self):
        return {"Origin": self.own_origin(), "Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"}

    def fetch(self, path, headers=None):
        conn = self.connect()
        try:
            conn.request("GET", path, headers=headers or {})
            answer = conn.getresponse()
            return answer.status, answer.headers, answer.read()
        finally:
            conn.close()

    def test_the_page_script_runs_a_whole_visit(self):
        """The real phone_page.js, run by Node with a stand-in page, against this helper:
        pair, pick a level, send a photo, wait, save, remove, be forgotten."""
        node = shutil.which("node")
        if not node:
            usual = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "nodejs" / "node.exe"
            node = str(usual) if usual.is_file() else None
        if not node:
            self.skipTest("Node.js is not installed, so the page's script cannot be run here")
        png, jpg = self.temp / "photo.png", self.temp / "photo.jpg"
        png.write_bytes(picture("PNG", (640, 480)))
        jpg.write_bytes(picture("JPEG", (640, 480)))
        done = subprocess.run([node, str(HERE / "phone_page_story.js"), str(HERE / "phone_page.js"),
                               str(HERE / "phone_page.html"), str(self.cert), self.app.new_code(),
                               str(png), str(jpg), "127.0.0.1", str(self.server.server_address[1])],
                              capture_output=True, text=True, timeout=900)
        if os.environ.get("CLOAK_SHOW_STORY"):  # set it to read every check the visit made
            print("\n" + done.stdout)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("checks passed", done.stdout)

    def test_page_and_script_are_served_with_safety_headers(self):
        for path, name, kind in (("/", "phone_page.html", "text/html; charset=utf-8"),
                                 ("/phone_page.js", "phone_page.js", "text/javascript; charset=utf-8")):
            for headers in ({}, {"Sec-Fetch-Site": "none"}, self.browser()):
                status, got, body = self.fetch(path, headers)
                self.assertEqual(status, 200, path)
                self.assertEqual(body, (HERE / name).read_bytes())
                self.assertEqual(got["Content-Type"], kind)
                self.assertEqual(got["Content-Length"], str(len(body)))
                self.assertEqual(got["X-Content-Type-Options"], "nosniff")
                self.assertEqual(got["Referrer-Policy"], "no-referrer")
                self.assertEqual(got["Cache-Control"], "no-store")
                self.assertIsNone(got["Access-Control-Allow-Origin"])
                policy = dict(part.strip().split(" ", 1) for part in got["Content-Security-Policy"].split(";"))
                self.assertEqual(policy, {
                    "default-src": "'none'", "script-src": "'self'", "style-src": "'self'",
                    "connect-src": "'self'", "img-src": "'self' blob: data:", "base-uri": "'none'",
                    "form-action": "'none'", "frame-ancestors": "'none'"})
        self.assertIn("GET /  200", "\n".join(self.lines))
        self.assertIn("GET /phone_page.js  200", "\n".join(self.lines))

    def test_page_source_is_self_contained(self):
        html = (HERE / "phone_page.html").read_text(encoding="utf-8")
        script = (HERE / "phone_page.js").read_text(encoding="utf-8")
        for text in (html, script):
            self.assertNotRegex(text, r"(?i)https?://")
        for tag in re.findall(r"(?is)<script\b([^>]*)>(.*?)</script>", html):
            self.assertIn("src=", tag[0])
            self.assertEqual(tag[1].strip(), "")
        self.assertEqual(len(re.findall(r"(?i)<script\b", html)), 1)
        self.assertNotRegex(html, r"(?i)<[^>]*\son[a-z]+\s*=")
        self.assertNotRegex(html, r"(?i)<style|\sstyle\s*=|javascript:")
        for target in re.findall(r'(?i)\b(?:src|href)\s*=\s*"([^"]*)"', html):
            self.assertIn(target, ("phone_page.js", "data:,"))
        self.assertNotRegex(script, r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(")

    def test_missing_or_empty_page_file_stops_the_start(self):
        folder = self.temp / "page"
        folder.mkdir()
        with mock.patch.object(cs, "PAGE_DIR", folder):
            with self.assertRaisesRegex(cs.StartError, "phone_page.html"):
                cs.Server(("127.0.0.1", 0), self.app, self.cert, self.key)
            (folder / "phone_page.html").write_text("<!doctype html>", encoding="utf-8")
            (folder / "phone_page.js").write_bytes(b"")
            with self.assertRaisesRegex(cs.StartError, "phone_page.js"):
                cs.Server(("127.0.0.1", 0), self.app, self.cert, self.key)
            printed = []
            with mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
                done = cs.main(["--host", "127.0.0.1", "--port", "0", "--state", str(self.temp / "s2"),
                                "--jobs", str(self.temp / "j2")])
            self.assertEqual(done, 1)
            self.assertIn("phone_page.js", "".join(printed))

    def test_levels_match_what_the_laptop_can_do(self):
        token = self.token()
        self.assertEqual(self.call("GET", "/levels")[0], 401)
        self.assertEqual(self.call("GET", "/levels", token="A" * 43)[0], 401)
        for levels in (("clean", "balanced", "strong"), ("strong",), ("clean", "balanced")):
            self.app.levels = levels
            self.assertEqual(self.call("GET", "/levels", token=token), (200, {"levels": list(levels)}))

    def test_all_levels_are_listed_until_the_worker_has_answered(self):
        # Nobody has asked the worker yet, as just after start.
        token = self.token()
        self.assertEqual(self.call("GET", "/levels", token=token),
                         (200, {"levels": ["clean", "balanced", "strong"]}))
        self.assertIn("All three until that answer is there", cs.__doc__)

    def test_own_origin_has_no_port_on_443(self):
        def refused(port, origin):
            headers = http.client.HTTPMessage()
            headers["Origin"] = origin
            asker = mock.Mock(headers=headers)
            asker.connection.getsockname.return_value = ("192.168.1.5", port)
            try:
                cs.Handler.refuse_other_websites(asker)
            except cs.Problem as problem:
                return problem.status
            return None

        self.assertIsNone(refused(443, "https://192.168.1.5"))
        self.assertEqual(refused(443, "https://192.168.1.5:443"), 403)
        self.assertIsNone(refused(8443, "https://192.168.1.5:8443"))
        self.assertEqual(refused(8443, "https://192.168.1.5"), 403)
        self.assertIn("without :<port> when the port is 443", cs.__doc__)

    def test_other_methods_from_other_websites_do_nothing(self):
        for method, path in (("OPTIONS", "/pair"), ("PUT", "/hello")):
            conn = self.connect()
            self.addCleanup(conn.close)
            conn.request(method, path, headers={"Sec-Fetch-Site": "cross-site"})
            answer = conn.getresponse()
            self.assertEqual((answer.status, json.loads(answer.read())), (404, {"error": "Not found."}))
            self.assertIsNone(answer.getheader("Access-Control-Allow-Origin"))
        self.assertIn("any other method answers 404", cs.__doc__)

    # The next tests read the script's text: there is no browser here to run it.
    def function(self, name):
        script = (HERE / "phone_page.js").read_text(encoding="utf-8")
        found = re.search(r"(?ms)^(?:async )?function %s\(.*?^\}" % name, script)
        self.assertIsNotNone(found, name)
        return found.group(0)

    def test_page_does_not_pair_twice_at_once(self):
        body = self.function("pair")
        guard = 'if ($("pairButton").disabled) return;'
        self.assertIn(guard, body)
        self.assertLess(body.index(guard), body.index('ask("POST", "/pair"'))

    def test_page_drops_the_trouble_banner_when_it_is_no_longer_paired(self):
        self.assertIn('netTrouble("")', self.function("lost"))

    def test_page_takes_no_new_photo_while_one_is_being_sent(self):
        body = self.function("send")
        before, after = body.split("} finally {")
        self.assertIn('$("photo").disabled = true;', before)
        self.assertIn('$("photo").disabled = false;', after)

    def test_page_has_a_large_photo_chooser(self):
        script = (HERE / "phone_page.js").read_text(encoding="utf-8")
        self.assertRegex(script, r"input\[type=file\] \{[^}]*padding: 12px")
        self.assertRegex(script, r"input\[type=file\]::file-selector-button \{[^}]*padding: 10px")

    def test_other_websites_are_refused_everywhere(self):
        token = self.token()
        job_id = self.job(token)
        self.wait(token, job_id, "done")
        code = self.app.new_code()
        wrong = "000000" if code != "000000" else "111111"
        own, port = self.own_origin(), self.server.server_address[1]
        bad = [{"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"},
               {"Sec-Fetch-Site": "cross-site", "Origin": own},
               {"Origin": "https://example.invalid"}, {"Origin": "null"},
               {"Origin": own.replace("https", "http")}, {"Origin": f"https://127.0.0.1:{port + 1}"},
               {"Origin": own + ".example.invalid"},
               {"Origin": "https://evil.invalid", "Host": "evil.invalid", "Sec-Fetch-Site": "same-origin"}]
        calls = [("GET", "/", None), ("GET", "/phone_page.js", None), ("GET", "/hello", None),
                 ("GET", "/levels", None), ("GET", "/jobs", None), ("GET", "/jobs/" + job_id, None),
                 ("GET", f"/jobs/{job_id}/result", None), ("DELETE", "/jobs/" + job_id, None),
                 ("POST", "/jobs?level=clean", picture("PNG")), ("GET", "/nothing", None),
                 ("POST", "/pair", json.dumps({"code": wrong, "device": "x"})),
                 ("POST", "/pair", json.dumps({"code": code, "device": "x"}))]
        for headers in bad:
            for method, path, body in calls:
                extra = dict(headers, **({"Content-Type": "image/png"} if "/jobs?" in path else {}))
                status, data = self.call(method, path, body, token, extra)
                self.assertEqual(status, 403, (method, path, headers))
                self.assertIn("Refused", data["error"])
        self.assertEqual((self.app.wrong, self.app.locked, self.app.code), (0, False, code))
        self.assertEqual(len(self.app.phones), 1)
        self.assertEqual(list(self.app.jobs), [job_id])
        self.assertEqual(self.pair(code=code)[0], 200)  # the code is still good

    def flow(self, headers):
        code = self.app.new_code()
        status, data = self.call("POST", "/pair", json.dumps({"code": code, "device": "Phone browser"}),
                                 headers=headers)
        self.assertEqual(status, 200, data)
        token = data["token"]
        photo = picture("PNG")
        status, data = self.call("POST", "/jobs?level=balanced", photo, token,
                                 dict(headers, **{"Content-Type": "image/png"}))
        self.assertEqual(status, 201, data)
        job_id = data["id"]
        self.wait(token, job_id, "done")
        status, data = self.call("GET", "/jobs", token=token, headers=headers)
        self.assertEqual((status, [j["id"] for j in data["jobs"]]), (200, [job_id]))
        self.assertEqual(self.call("GET", f"/jobs/{job_id}/result", token=token, headers=headers),
                         (200, photo))
        self.assertEqual(self.call("DELETE", "/jobs/" + job_id, token=token, headers=headers), (204, b""))
        self.assertEqual(self.call("GET", "/jobs", token=token, headers=headers), (200, {"jobs": []}))

    def test_whole_way_from_the_browser_page(self):
        self.flow(self.browser())

    def test_whole_way_as_the_app_does_it(self):
        self.flow({})

    def test_unknown_paths_still_answer_json(self):
        for headers in ({}, self.browser()):
            for path in ("/nothing", "/favicon.ico", "/phone_page.css"):
                self.assertEqual(self.call("GET", path, headers=headers), (404, {"error": "Not found."}))


class CommandLine(unittest.TestCase):
    def test_start_commands_quit(self):
        with tempfile.TemporaryDirectory() as temp:
            done = subprocess.run(
                [sys.executable, str(HERE / "cloak_server.py"), "--host", "127.0.0.1", "--port", "0",
                 "--worker", str(HERE / "fake_worker.py"), "--python", sys.executable,
                 "--state", temp + "/state", "--jobs", temp + "/jobs"],
                input="code\nphones\nforget 3\nnonsense\nquit\n", capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout.count("valid for 10 minutes"), 2)
            self.assertRegex(done.stdout, r"Type this into the phone:  127\.0\.0\.1:\d+")
            self.assertRegex(done.stdout, r"same\):  [0-9A-F]{4} [0-9A-F]{4} [0-9A-F]{4} [0-9A-F]{4}\n")
            self.assertIn("No phone is paired yet.", done.stdout)


if __name__ == "__main__":
    unittest.main()
