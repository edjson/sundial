"""Read the Jetson's own power meter while something runs.

Every watt the module draws leaves it as heat, so the energy metered here is also the heater
energy it replaces. The meter covers the module only: the board around it (fan, SSD, USB, power
conversion) draws a few watts more, which would heat too but are not counted.
"""

import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

TOTAL = "VDD_IN"  # what the whole Orin Nano module draws; the other rails are parts of it


def parse(line):
    """The useful numbers in one line of tegrastats, whichever JetPack printed it.

    Power looks like "VDD_IN 5191mW/4800mW": now, then the average since tegrastats started.
    JetPack 7.2 adds a third value, the highest so far. GPU load is "GR3D_FREQ 99%", followed by
    its clock, "@[1007]", when run with sudo.
    """
    load = re.search(r"GR3D_FREQ (\d+)%", line)
    return {
        "milliwatts": {name: int(now) for name, now in re.findall(r"(\w+) (\d+)mW", line)},
        "celsius": {name: float(t) for name, t in re.findall(r"(\w+)@(-?[\d.]+)C", line)},
        "gpu_load": int(load[1]) if load else None,
    }


class Meter:
    """Turns a growing list of (time, watts) readings into watt-hours."""

    source = ""
    longest_gap = 2.0  # seconds without a reading before the energy can no longer be trusted

    def __init__(self):
        self.readings = []  # (time.monotonic(), watts, GPU load %, hottest sensor C)

    def watt_hours(self, start, end):
        """Energy drawn between two time.monotonic() moments."""
        self._wait_for(end)
        t, watts = np.array([r[:2] for r in self.readings], float).T
        first, last = max(np.searchsorted(t, start) - 1, 0), np.searchsorted(t, end)
        if np.diff(t[first : last + 1]).max(initial=0) > self.longest_gap:
            raise RuntimeError(f"{self.source} went silent for over {self.longest_gap} s")
        moments = np.concatenate([[start], t[(t > start) & (t < end)], [end]])
        level = np.interp(moments, t, watts)
        joules = np.sum((level[1:] + level[:-1]) / 2 * np.diff(moments))
        return float(joules) / 3600

    def _wait_for(self, moment):
        """Hold on until the readings have caught up with this moment."""
        give_up = time.monotonic() + 2 * self.longest_gap
        while not self.readings or self.readings[-1][0] < moment:
            if time.monotonic() > give_up:
                raise RuntimeError(f"{self.source} stopped sending readings")
            time.sleep(0.02)


class Tegrastats(Meter):
    source = f"tegrastats {TOTAL}"

    def __init__(self, interval_ms=200):
        super().__init__()
        # stdbuf makes sure each line arrives when it is printed, not in bursts.
        promptly = ["stdbuf", "-oL"] if shutil.which("stdbuf") else []
        self.command = [*promptly, "tegrastats", "--interval", str(interval_ms)]

    def __enter__(self):
        if not shutil.which("tegrastats"):
            sys.exit(
                "tegrastats not found: this has to run on the Jetson. To try sweep or night "
                "elsewhere, add --fake-watts 15; those results are marked as simulated."
            )
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True)
        printed = []
        while not self.readings and len(printed) < 5:  # warnings may come before the first reading
            printed.append(self.process.stdout.readline())
            self._note(printed[-1])
        if not self.readings:
            self.process.kill()
            sys.exit(f"tegrastats reports no {TOTAL} on this board. It printed: {''.join(printed)!r}")
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self.process.stdout:
            self._note(line)

    def _note(self, line):
        now, seen = time.monotonic(), parse(line)
        if TOTAL in seen["milliwatts"]:
            hottest = max(seen["celsius"].values(), default=None)
            self.readings.append((now, seen["milliwatts"][TOTAL] / 1000, seen["gpu_load"], hottest))

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()


class FakeMeter(Meter):
    """A made-up constant draw, for trying the code on a computer without a power meter."""

    source = "SIMULATED"

    def __init__(self, watts):
        super().__init__()
        self.watts = watts

    def __enter__(self):
        self.running = True
        self.readings.append((time.monotonic(), self.watts, None, None))
        threading.Thread(target=self._pretend, daemon=True).start()
        return self

    def _pretend(self):
        while self.running:
            time.sleep(0.05)
            self.readings.append((time.monotonic(), self.watts, None, None))

    def __exit__(self, *_):
        self.running = False
