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
