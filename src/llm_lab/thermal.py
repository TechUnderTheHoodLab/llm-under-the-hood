"""Pause between heavy steps so a fanless laptop does not throttle and skew the timings.

On macOS the CPU speed limit comes from ``pmset -g therm``. On other systems, or with
``LLM_LAB_REST=0``, every function here returns at once.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections.abc import Callable

REST_ENABLED = os.environ.get("LLM_LAB_REST", "1") != "0"


def hot() -> bool:
    """Return True when macOS reports thermal throttling (CPU speed limit below 100 % or a warning level)."""
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
    except OSError, subprocess.SubprocessError:
        return False
    limit = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    if limit and int(limit.group(1)) < 100:
        return True
    level = re.search(r"(?:thermal|performance) warning level\s*(?:is|=)?\s*(\d+)", out, re.I)
    return bool(level and int(level.group(1)) > 0)


def cool(rest: float, wait: float = 60, log: Callable[[str], None] = print) -> None:
    """Sleep ``rest`` seconds, then keep waiting in ``wait``-second steps while the machine is still throttled."""
    if not REST_ENABLED:
        return
    time.sleep(rest)
    while hot():
        log(f"  machine is throttled, waiting {wait:.0f} s")
        time.sleep(wait)
