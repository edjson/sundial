"""Switch the Jetson between its power modes with nvpmodel, and make sure the clocks followed."""

import re
import subprocess
import textwrap
import threading
import time
from pathlib import Path

CONFIG = Path("/etc/nvpmodel.conf")
IN_NAME_ONLY = "Reboot. If that does not help, see 'A power mode in name only' in README.md"


class NeedsReboot(Exception):
    pass


def available():
    """{"15W": 0, "25W": 1, ...}, read from the board because numbers differ between versions."""
    found = re.findall(r"^\s*<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=(\S+)\s*>", _config(), re.MULTILINE)
    return {name.removeprefix("MODE_"): int(number) for number, name in found}


def _config():
    return CONFIG.read_text() if CONFIG.exists() else ""


def _highest_limits():
    """{"GPU": (918000000, "25W"), ...}: for each part, the highest speed limit that any mode sets, and that mode."""
    highest, mode = {}, None
    for line in _config().splitlines():
        if named := re.match(r"\s*<\s*POWER_MODEL\s+ID=\d+\s+NAME=(\S+)\s*>", line):
            mode = named[1].removeprefix("MODE_")
        elif mode and (limit := re.match(r"\s*(\w+)\s+MAX_FREQ\s+(\d+)\s*$", line)) and not _unlimited(int(limit[2])):
            highest[limit[1]] = max(highest.get(limit[1], (0, "")), (int(limit[2]), mode))
    return highest


def _unlimited(limit):
    return limit == 0 or limit > 1e15  # two ways to write "as fast as it goes"


def current():
    """Name of the mode the board says it is in, or None if it will not say."""
    said = _run(["nvpmodel", "-q"])
    mode = re.search(r"NV Power Mode:\s*(\S+)", said)
    return mode[1].removeprefix("MODE_") if mode else None


def ask_password_once():
    """Changing modes needs sudo, which forgets the password after some minutes. Ask for it now and
    keep it fresh until the program ends, or a long sweep would stop halfway and wait for it."""
    if subprocess.run(["sudo", "-v"]).returncode:
        raise RuntimeError("Changing power modes needs sudo.")

    def refresh():
        while True:
            time.sleep(60)
            subprocess.run(["sudo", "-n", "-v"], capture_output=True)

    threading.Thread(target=refresh, daemon=True).start()


def switch(name):
    """Change mode and make sure the board really did."""
    if current() != name:
        command, said = _request(name)
        if current() != name:
            if "reboot" in said.lower():
                raise NeedsReboot(" ".join(command))
            raise RuntimeError(f"nvpmodel did not switch to {name}. It said: {said.strip() or 'nothing'}")
    if wrong := wrong_clocks():
        raise RuntimeError(f"The board says it is in {name}, but {'; '.join(wrong)}. {IN_NAME_ONLY}")


def restore(name):
    """Go back to the mode the board was found in. A board starts up in the mode it was left in, and
    JetPack 7.2.0 can crash when that is one with slower memory, like 15W."""
    if name in available() and current() != name:
        _request(name)
        print(f"\nThe board is back in {current()}.")


def _request(name):
    """Ask for a mode. Going in or out of 7W asks "DO YOU WANT TO REBOOT NOW?" and waits. Rebooting is
    the user's call, so answer no; nvpmodel then changes nothing."""
    command = ["sudo", "nvpmodel", "-m", str(available()[name])]
    return command, _run(command, answer="no\n")


def wrong_clocks():
    """Speed limits the board is not keeping, or will not show. nvpmodel can name a mode without having applied it."""
    said = _run(["nvpmodel", "-q", "--verbose"])
    found = re.findall(r"PARAM (\S+): ARG MAX_FREQ: PATH \S+: REAL_VAL: (\d+) CONF_VAL: (\d+)", said)
    limits = [(p, int(r), int(w)) for p, r, w in found if p.startswith(("GPU", "CPU", "EMC"))]  # EMC is the memory
    if not limits:
        said = textwrap.shorten(said, 150) or "nothing"
        return [f"the speed limits could not be read. nvpmodel -q --verbose said: {said}"]
    wrong, highest = [], _highest_limits()
    for part, real, wanted in limits:
        unit = 1e3 if part.startswith("CPU") else 1e6  # the CPU's are in kHz, the others in Hz
        if not _unlimited(wanted):
            if abs(real / wanted - 1) > 0.02:
                wrong.append(f"{part} runs up to {real / unit:.0f} MHz instead of {wanted / unit:.0f}")
        elif part in highest and not _unlimited(real):
            # A mode without a limit, like MAXN_SUPER, cannot be slower than one that has a limit.
            allowed, mode = highest[part]
            if real < 0.98 * allowed:
                wrong.append(f"{part} runs up to {real / unit:.0f} MHz, but {mode} allows {allowed / unit:.0f}")
    cache = re.search(r"ARG FBP_PG_MASK: PATH \S+: REAL_VAL: (\d+) CONF_VAL: (\d+)", said)
    if cache and cache[1] != cache[2]:
        wrong.append("the GPU has more cache switched on than this mode allows")
    return wrong


def throttle_count():
    """How often the board has slowed itself down since boot because it drew too much power."""
    counters = Path("/sys/class/hwmon").glob("hwmon*/oc*_event_cnt")
    return sum(int(c.read_text()) for c in counters)


def _run(command, answer=""):
    try:
        done = subprocess.run(command, input=answer, capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    return done.stdout + done.stderr
