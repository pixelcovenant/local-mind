"""Runs untrusted Python (a model's code and the tests for it) inside bubblewrap.

What the code can reach: a read-only view of /usr (the system's programs and
libraries) and the dynamic linker cache, its own empty /tmp and home folder,
and nothing else: no network (every namespace is unshared), none of the
user's files, no /mnt. It gets a CPU-time, memory, file-size and process
limit, and the whole sandbox is killed after a wall-clock timeout.

The program is passed on stdin, so nothing from outside has to be mounted.
"""

import dataclasses
import os
import pathlib
import resource
import signal
import subprocess

BUBBLEWRAP = "/usr/bin/bwrap"
SANDBOX_HOME = "/home/sandbox"
MEGABYTE = 1024 * 1024


@dataclasses.dataclass
class SandboxResult:
    passed: bool
    exit_code: int
    timed_out: bool
    output: str


def run_python(program: str, settings: dict) -> SandboxResult:
    """Runs program with the sandbox's Python; passed means it exited with 0 in time."""
    command = bubblewrap_command(settings["python"])
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               preexec_fn=limit_resources_function(settings), start_new_session=True)
    timed_out = False
    try:
        output, _ = process.communicate(program.encode(), timeout=settings["wall_seconds"])
    except subprocess.TimeoutExpired:
        timed_out = True
        # The sandbox has its own session: kill everything in it, not just bwrap.
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
    kept_output = output[-settings["kept_output_bytes"]:].decode("utf-8", errors="replace")
    passed = process.returncode == 0 and not timed_out
    return SandboxResult(passed=passed, exit_code=process.returncode, timed_out=timed_out, output=kept_output)


def bubblewrap_command(python: str) -> list:
    return [
        BUBBLEWRAP,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/bin", "/sbin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib", "/lib64",
        "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--tmpfs", "/home",
        "--dir", SANDBOX_HOME,
        # The sandbox's own root (holding /etc and the mount points) is read-only too;
        # only the private /tmp and home stay writable.
        "--remount-ro", "/",
        "--chdir", SANDBOX_HOME,
        "--setenv", "HOME", SANDBOX_HOME,
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PATH", "/usr/bin",
        # -I: ignore environment and user site folders; -S: no site packages.
        python, "-I", "-S", "-",
    ]


def limit_resources_function(settings: dict):
    """The limits, applied in the child just before bwrap starts (children inherit them)."""
    cpu_seconds = settings["cpu_seconds"]
    memory_bytes = settings["memory_megabytes"] * MEGABYTE
    file_bytes = settings["largest_file_megabytes"] * MEGABYTE
    # The kernel counts processes per real user, inside the sandbox or not.
    process_limit = count_user_tasks() + settings["extra_processes"]

    def limit_resources():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
        resource.setrlimit(resource.RLIMIT_NPROC, (process_limit, process_limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return limit_resources


def count_user_tasks() -> int:
    """Threads and processes this user runs now (what RLIMIT_NPROC counts)."""
    user_id = os.getuid()
    count = 0
    for process_folder in pathlib.Path("/proc").iterdir():
        if not process_folder.name.isdigit():
            continue
        try:
            if process_folder.stat().st_uid != user_id:
                continue
            count += sum(1 for _ in (process_folder / "task").iterdir())
        except FileNotFoundError:
            # The process ended while being counted.
            continue
    return count
