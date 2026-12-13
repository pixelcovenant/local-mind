"""Switches training between full and light priority (owner, 2026-12-13).

Full mode (the default): training runs above background programs (Claude,
apps left open), using a high CPU and disk weight and normal priority.

Light mode: only while the owner is at the PC (the screen is not locked) and
other programs are using a real share of the processor. Training then drops to
the lowest weight and priority, so whatever the owner is doing comes first.
It returns to full mode once other programs have been quiet for a while, or
as soon as the screen locks.

Everything here works without root: the weights are changed on the training's
own systemd user unit, and the priority (nice) of every thread in that unit
is set directly, which an ordinary user may raise back to 0 on this system.

Python standard library only; the screen lock state is read with busctl.
"""

import os
import pathlib
import subprocess
import time

CGROUP_ROOT = pathlib.Path("/sys/fs/cgroup")
FULL = "full"
LIGHT = "light"


class PriorityMode:
    def __init__(self, settings: dict, log):
        self.settings = settings
        self.log = log
        self.cgroup_folder = own_cgroup_folder()
        self.unit_name = self.cgroup_folder.name
        self.runs_as_unit = self.unit_name.endswith(".service")
        if not self.runs_as_unit:
            log.write(f"not running as a systemd unit ({self.unit_name}); only thread priority will change")
        self.mode = None
        self.quiet_since = None
        self.screen_lock_error_reported = False
        self.last_sample = self.take_cpu_sample()

    def update(self) -> None:
        """Measures, decides and applies the mode. Called once per supervisor check."""
        other_share = self.other_programs_cpu_share()
        screen_locked = self.screen_is_locked()
        wanted = self.decide(screen_locked, other_share)
        if wanted != self.mode:
            reason = "screen locked" if screen_locked else f"other programs use {other_share:.0%} of the processor"
            self.log.write(f"priority: {wanted} mode ({reason})")
            self.apply_unit_weights(wanted)
            self.mode = wanted
        # Threads started since the last check inherit whatever priority their parent had, so
        # the priority is set again on every check rather than only when the mode changes.
        self.apply_thread_priority(self.mode)

    def decide(self, screen_locked: bool, other_share: float) -> str:
        if screen_locked:
            self.quiet_since = None
            return FULL
        if other_share >= self.settings["busy_other_programs_cpu_share"]:
            self.quiet_since = None
            return LIGHT
        if self.mode != LIGHT:
            return FULL
        self.quiet_since = self.quiet_since or time.monotonic()
        if time.monotonic() - self.quiet_since < self.settings["full_again_after_quiet_seconds"]:
            return LIGHT
        self.quiet_since = None
        return FULL

    def other_programs_cpu_share(self) -> float:
        """Share of all processor time, since the last call, used by programs outside training."""
        sample = self.take_cpu_sample()
        elapsed_seconds = sample["time"] - self.last_sample["time"]
        busy_seconds = sample["system_busy_seconds"] - self.last_sample["system_busy_seconds"]
        own_seconds = sample["own_seconds"] - self.last_sample["own_seconds"]
        self.last_sample = sample
        capacity_seconds = elapsed_seconds * os.cpu_count()
        if capacity_seconds <= 0:
            return 0.0
        return max(0.0, busy_seconds - own_seconds) / capacity_seconds

    def take_cpu_sample(self) -> dict:
        return {
            "time": time.monotonic(),
            "system_busy_seconds": system_busy_seconds(),
            "own_seconds": cgroup_cpu_seconds(self.cgroup_folder),
        }

    def screen_is_locked(self) -> bool:
        command = ["busctl", "--user", "call", "org.freedesktop.ScreenSaver", "/ScreenSaver",
                   "org.freedesktop.ScreenSaver", "GetActive"]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            # Without the lock state the safe guess is that the owner is present, so light mode
            # still protects whatever they are doing. Reported once, not on every check.
            if not self.screen_lock_error_reported:
                self.log.write(f"cannot read the screen lock state ({result.stderr.strip()}); assuming the owner is present")
                self.screen_lock_error_reported = True
            return False
        return result.stdout.strip() == "b true"

    def apply_unit_weights(self, mode: str) -> None:
        if not self.runs_as_unit:
            return
        cpu_weight = self.settings[f"{mode}_cpu_weight"]
        io_weight = self.settings[f"{mode}_io_weight"]
        subprocess.run(["systemctl", "--user", "set-property", "--runtime", self.unit_name,
                        f"CPUWeight={cpu_weight}", f"IOWeight={io_weight}"], check=True)

    def apply_thread_priority(self, mode: str) -> None:
        nice = self.settings[f"{mode}_nice"]
        for thread_id in cgroup_thread_ids(self.cgroup_folder):
            try:
                os.setpriority(os.PRIO_PROCESS, thread_id, nice)
            except ProcessLookupError:
                # The thread ended between listing and setting; nothing left to change.
                continue


def own_cgroup_folder() -> pathlib.Path:
    """The cgroup v2 folder this process runs in (the training unit when started by build.sh)."""
    line = pathlib.Path("/proc/self/cgroup").read_text().strip().splitlines()[0]
    relative_path = line.split("::", 1)[1]
    return CGROUP_ROOT / relative_path.lstrip("/")


def system_busy_seconds() -> float:
    """Processor time spent busy on all cores since boot, from /proc/stat."""
    fields = pathlib.Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    ticks = [int(value) for value in fields]
    idle_ticks = ticks[3] + ticks[4]  # idle and iowait
    # guest and guest_nice (the last two) are already counted inside user and nice.
    busy_ticks = sum(ticks[:8]) - idle_ticks
    return busy_ticks / os.sysconf("SC_CLK_TCK")


def cgroup_cpu_seconds(cgroup_folder: pathlib.Path) -> float:
    for line in (cgroup_folder / "cpu.stat").read_text().splitlines():
        name, value = line.split()
        if name == "usage_usec":
            return int(value) / 1_000_000
    raise RuntimeError(f"no usage_usec in {cgroup_folder / 'cpu.stat'}")


def cgroup_thread_ids(cgroup_folder: pathlib.Path) -> list:
    return [int(value) for value in (cgroup_folder / "cgroup.threads").read_text().split()]
