"""The phone recorder, driven over real HTTP as the phone's page does."""
import csv
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from phone import server
from phone.server import make_handler

JPEG = b"\xff\xd8" + b"x" * 50


@pytest.fixture
def phone(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MIN_FREE", 0)      # whatever this computer has left
    web = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = web.server_address[1]
    web.RequestHandlerClass = make_handler(tmp_path / "recordings", port)
    threading.Thread(target=web.serve_forever, daemon=True).start()

    def send(path, body=b"{}", **headers):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body,
                                         {"X-Phone": "1", **headers}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            return error.code, None
    send.folder = tmp_path / "recordings"
    yield send
    web.shutdown()
    web.server_close()


def test_records_pictures_and_motion_with_the_phones_times(phone):
    assert phone("/start")[0] == 200
    for k in range(3):
        assert phone("/frame", JPEG, **{"X-Seconds": str(10 + k / 12)})[0] == 200
    rows = [[10 + k / 60, 0.1, 9.8, 0.2, 0.0, 0.01, 0.0] for k in range(15)]
    assert phone("/motion", json.dumps(rows).encode())[0] == 200
    assert phone("/stop", b'{"width": 640, "height": 360}') == (200, {"frames": 3, "motion": 15})
    folder = next(phone.folder.iterdir())
    assert (folder / "frames" / "000002.jpg").read_bytes() == JPEG
    assert len(list(csv.reader(open(folder / "motion.csv")))) == 16
    assert json.loads((folder / "info.json").read_text())["width"] == 640


def test_refuses_bad_data_and_other_websites(phone):
    assert phone("/frame", JPEG, **{"X-Seconds": "1"})[0] == 409            # not recording
    phone("/start")
    assert phone("/frame", b"not a picture", **{"X-Seconds": "1"})[0] == 400
    assert phone("/frame", JPEG, **{"X-Seconds": "nan"})[0] == 400
    assert phone("/motion", b"[[1, 2]]")[0] == 400
    assert phone("/motion", b"[1, 2]")[0] == 400
    assert phone("/motion", b"[]", **{"X-Phone": "0"})[0] == 403
    assert phone("/motion", b"[]", Host="evil.example")[0] == 403


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("ahead_ms", [0, 831_626_440])
def test_page_puts_both_sensors_on_one_clock_and_warns(ahead_ms):
    """On a real Redmi Note 8 the motion sensors' clock was nine days ahead of the camera's."""
    here = Path(__file__).parent
    done = subprocess.run(["node", str(here / "phone_page.js"), str(here.parent / "phone/index.html"),
                           str(ahead_ms)], capture_output=True, text=True, timeout=60, check=True)
    page = json.loads(done.stdout)
    assert page["motion"] == pytest.approx(page["frames"], abs=0.1)
    assert page["fine"].startswith("Recording")
    assert page["flat"].startswith("Tilt the phone up")
    assert page["fast"].startswith("Too fast")


@pytest.mark.parametrize("serials, problem", [(("a", "a"), None), (("a", "b"), "More than one")])
def test_one_phone_listed_twice_is_one_phone(monkeypatch, serials, problem):
    names = dict(zip(("10.0.0.5:4000", "adb-x._adb-tls-connect._tcp"), serials))

    def run(command, **_):
        if command[1] == "devices":
            out = "List of devices attached\n" + "".join(f"{n}\tdevice\n" for n in names)
        else:
            out = names[command[2]] if "getprop" in command else ""
        return subprocess.CompletedProcess(command, 0, out, "")
    monkeypatch.setattr(server.shutil, "which", lambda _: "adb")
    monkeypatch.setattr(server.subprocess, "run", run)
    answer = server.connect_phone(8780)
    assert answer is None if problem is None else answer.startswith(problem)


def test_refuses_to_start_on_a_full_disk(phone, monkeypatch):
    monkeypatch.setattr(server, "MIN_FREE", 10 ** 18)
    assert phone("/start")[0] == 507
