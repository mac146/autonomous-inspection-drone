"""Record an Android phone's camera and motion sensors over a USB cable.

    python phone/server.py          then open http://localhost:8780 in Chrome on the phone

The phone stands in for the drone: real blur, shake and sensor drift, for working on flight
without GPS. Everything goes through the cable to this computer and is saved in recordings/,
which git ignores. Nothing is sent to the internet.

A recording holds frames/<n>.jpg, frames.csv (n, seconds) and motion.csv (seconds,
acceleration with gravity in m/s^2, turn rate in rad/s). Both use the phone's own clock.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BODY, MIN_FREE = 4_000_000, 2_000_000_000
MOTION = ["seconds", "ax", "ay", "az", "gx", "gy", "gz"]


class Recording:
    def __init__(self, root):
        self.folder = Path(root) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        (self.folder / "frames").mkdir(parents=True)
        self.lock, self.frames, self.samples = threading.Lock(), 0, 0
        self.frame_file = open(self.folder / "frames.csv", "w", newline="")
        self.motion_file = open(self.folder / "motion.csv", "w", newline="")
        csv.writer(self.frame_file).writerow(["n", "seconds"])
        csv.writer(self.motion_file).writerow(MOTION)

    def add_frame(self, seconds, jpeg):
        if not jpeg.startswith(b"\xff\xd8") or not math.isfinite(seconds):
            raise ValueError("not a picture")
        with self.lock:
            n, self.frames = self.frames, self.frames + 1
            (self.folder / "frames" / f"{n:06d}.jpg").write_bytes(jpeg)
            csv.writer(self.frame_file).writerow([n, round(seconds, 4)])

    def add_motion(self, rows):
        rows = [[float(v) for v in row] for row in rows]
        if any(len(r) != len(MOTION) or not all(map(math.isfinite, r)) for r in rows):
            raise ValueError("bad sensor row")
        with self.lock:
            csv.writer(self.motion_file).writerows([round(v, 5) for v in r] for r in rows)
            self.samples += len(rows)

    def close(self, info):
        with self.lock:
            self.frame_file.close()
            self.motion_file.close()
        keep = {k: info[k] for k in ("width", "height", "note") if k in info}
        (self.folder / "info.json").write_text(json.dumps(
            {**keep, "frames": self.frames, "motion_samples": self.samples}, indent=1))


def make_handler(root, port):
    page = (Path(__file__).parent / "index.html").read_bytes()
    state = {"now": None}
    guard = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body=b"{}", kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _ours(self):
            return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")

        def do_GET(self):
            if self._ours() and self.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            self._send(404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            # The custom header keeps other websites open on the phone from writing here.
            # Read before refusing: Windows can cut the connection, answer and all, if data is left.
            body = self.rfile.read(size) if 0 <= size <= MAX_BODY else None
            if body is None or not self._ours() or self.headers.get("X-Phone") != "1":
                self.close_connection = True
                return self._send(403)
            try:
                with guard:
                    if self.path == "/start":
                        if shutil.disk_usage(Path(root).parent).free < MIN_FREE:
                            return self._send(507, b'{"error":"The laptop disk is almost full"}')
                        if state["now"]:
                            state["now"].close({})
                        state["now"] = Recording(root)
                        print("Recording", state["now"].folder, flush=True)
                        return self._send(200)
                    recording = state["now"]
                    if not recording:
                        return self._send(409)
                    if self.path == "/stop":
                        state["now"] = None
                        recording.close(json.loads(body or b"{}"))
                        print(f"Saved {recording.frames} pictures and {recording.samples} motion "
                              f"readings", flush=True)
                        return self._send(200, json.dumps({"frames": recording.frames,
                                                           "motion": recording.samples}).encode())
                if self.path == "/frame":
                    recording.add_frame(float(self.headers["X-Seconds"]), body)
                elif self.path == "/motion":
                    recording.add_motion(json.loads(body))
                else:
                    return self._send(404)
            except (ValueError, TypeError, KeyError):
                return self._send(400)
            self._send(200)
    return Handler


def connect_phone(port):
    """Let the phone reach this computer's port through the cable. Returns a problem or None."""
    adb = shutil.which("adb")
    if not adb:
        return "adb is not installed (Android platform tools)."
    listing = subprocess.run([adb, "devices"], capture_output=True, text=True).stdout
    phones = [line.split("\t") for line in listing.splitlines()[1:] if "\t" in line]
    if len(phones) > 1:              # over Wi-Fi one phone can be listed twice
        ready = [p[0] for p in phones if p[1] == "device"]
        serials = {subprocess.run([adb, "-s", name, "shell", "getprop", "ro.serialno"],
                                  capture_output=True, text=True).stdout.strip() for name in ready}
        if len(ready) == len(phones) and len(serials) == 1 and "" not in serials:
            phones = phones[:1]
    if not phones:
        return "No phone found. Plug it in, turn on USB debugging, and use a data cable."
    if len(phones) > 1:
        return "More than one phone is connected. Unplug all but one."
    if phones[0][1] != "device":
        return "The phone has not allowed this computer. Unlock it and tap Allow."
    done = subprocess.run([adb, "-s", phones[0][0], "reverse", f"tcp:{port}", f"tcp:{port}"],
                          capture_output=True, text=True)
    return None if done.returncode == 0 else done.stderr.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--out", default=str(ROOT / "recordings"))
    args = ap.parse_args()
    problem = connect_phone(args.port)
    if problem:
        sys.exit(problem)
    Path(args.out).mkdir(exist_ok=True)
    web = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.out, args.port))
    print(f"Ready. In Chrome on the phone, open:  http://localhost:{args.port}\n"
          "Press Ctrl+C here to stop.", flush=True)
    try:
        web.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        subprocess.run([shutil.which("adb"), "reverse", "--remove", f"tcp:{args.port}"],
                       capture_output=True)


if __name__ == "__main__":
    main()
