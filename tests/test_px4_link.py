"""The link to PX4, without PX4. The real thing is tried by tests/stress_px4_wind.py."""
import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="PX4 is only run on Linux")
def test_px4_stops_saving_settings_before_any_is_changed(monkeypatch):
    """Otherwise a save during a wind change can freeze PX4 (see Px4Link._stop_saving)."""
    monkeypatch.setitem(sys.modules, "pymavlink", types.SimpleNamespace(mavutil=MagicMock()))
    monkeypatch.delitem(sys.modules, "simulation.cockpit.px4_link", raising=False)
    px4_link = importlib.import_module("simulation.cockpit.px4_link")
    monkeypatch.delitem(sys.modules, "simulation.cockpit.px4_link")   # not for other tests
    done = []
    monkeypatch.setattr(px4_link.subprocess, "run", lambda cmd, **_: done.append(cmd[1:]))
    link = px4_link.Px4Link.__new__(px4_link.Px4Link)
    link.instance, link.params, link.wind = 3, {"NAV_DLL_ACT": 0}, (4.0, 0.0)
    link.proc, link.link = MagicMock(), MagicMock(target_system=4)
    link.proc.poll.return_value = None
    link.estimate = link.truth = ((0, 0, 0), 0)
    link.set_param = lambda name, value: done.append(name)
    assert link.wait_ready(timeout=5)
    assert done == [["--instance", "3", "select"], "NAV_DLL_ACT", "SIH_WIND_N", "SIH_WIND_E"]


@pytest.mark.skipif(sys.platform != "linux", reason="PX4 is only run on Linux")
def test_the_true_height_stays_right_when_px4_moves_its_own_zero_in_flight(monkeypatch):
    """Seen after long flights: the drone was drawn under the pad it had landed on."""
    monkeypatch.setitem(sys.modules, "pymavlink", types.SimpleNamespace(mavutil=MagicMock()))
    monkeypatch.delitem(sys.modules, "simulation.cockpit.px4_link", raising=False)
    px4_link = importlib.import_module("simulation.cockpit.px4_link")
    monkeypatch.delitem(sys.modules, "simulation.cockpit.px4_link")
    mav = px4_link.mav
    mav.MAV_AUTOPILOT_PX4, mav.MAV_MODE_FLAG_SAFETY_ARMED = 12, 128
    link = px4_link.Px4Link.__new__(px4_link.Px4Link)
    link.lock, link._home, link._flown, link._running = MagicMock(), None, False, True

    def message(kind, **values):
        return types.SimpleNamespace(get_type=lambda: kind, **values)

    def origin(height):
        return message("GPS_GLOBAL_ORIGIN", latitude=0, longitude=0, altitude=height * 1000)

    def heartbeat(armed):
        return message("HEARTBEAT", autopilot=12, base_mode=128 * armed, custom_mode=0)

    def run(loop, source, messages):
        def receive(**_):
            link._running = len(messages) > 1
            return messages.pop(0)
        setattr(link, source, types.SimpleNamespace(recv_match=receive))
        link._running = True
        loop()
    ground = [message("HIL_STATE_QUATERNION", lat=0, lon=0, alt=100_000,
                      attitude_quaternion=(1, 0, 0, 0))]
    run(link._read_loop, "link", [origin(99.5), heartbeat(False), origin(100.0), heartbeat(True),
                                  origin(100.7), heartbeat(False), origin(100.8)])
    run(link._truth_loop, "truth_link", ground)
    assert link.truth[0] == pytest.approx((0, 0, 0))
