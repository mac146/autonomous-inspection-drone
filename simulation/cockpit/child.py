"""Start helper programs that can never outlive us."""
from __future__ import annotations

import ctypes
import signal
import subprocess

_libc = ctypes.CDLL(None)
_PR_SET_PDEATHSIG = 1


def _die_with_parent():
    _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def start_child(command, **kwargs) -> subprocess.Popen:
    """Popen in its own process group; the kernel stops it if this program is killed."""
    return subprocess.Popen(command, start_new_session=True, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, preexec_fn=_die_with_parent, **kwargs)
