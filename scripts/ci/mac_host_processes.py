"""Conservative process checks for the current Mac CI launchd job."""
import ctypes
import errno
from functools import lru_cache
import os
import re
import subprocess
import sys
import time


@lru_cache(maxsize=1)
def _proc_pidinfo():
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    function = libproc.proc_pidinfo
    function.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                         ctypes.c_void_p, ctypes.c_int)
    function.restype = ctypes.c_int
    return function


def _resource_coalition(pid):
    # XNU's PROC_PIDCOALITIONINFO (flavor 20) returns two coalition IDs and
    # three reserved uint64 fields. The resource ID is first. This API is
    # private, so an unexpected result must fail inspection closed.
    info = ctypes.create_string_buffer(5 * ctypes.sizeof(ctypes.c_uint64))
    ctypes.set_errno(0)
    size = _proc_pidinfo()(pid, 20, 0, info, len(info))
    if size <= 0 and ctypes.get_errno() == errno.ESRCH:
        return None  # The process exited during the ps snapshot.
    if size != len(info):
        raise OSError(ctypes.get_errno() or errno.EIO,
                      f"could not inspect process coalition for PID {pid}")
    coalition = ctypes.c_uint64.from_buffer_copy(info).value
    if coalition == 0:
        raise OSError(errno.EIO, f"missing resource coalition for PID {pid}")
    return coalition


def _launchd_services():
    # launchctl bootstrap creates a fresh coalition, so a PID-only census can
    # miss a service started by the step. Capture persistent service labels in
    # both domains available to this unprivileged runner.
    services = {}
    for domain in (f"gui/{os.getuid()}", f"user/{os.getuid()}"):
        result = subprocess.run(["/bin/launchctl", "print", domain],
                                capture_output=True, text=True, timeout=5)
        if result.returncode:
            raise RuntimeError(f"Could not inspect launchd services in {domain}: {result.stderr.strip()}")
        match = re.search(r"(?m)^\tservices = \{\n(.*?)^\t\}", result.stdout, re.DOTALL)
        if match is None:
            raise RuntimeError(f"Could not parse launchd services in {domain}")
        for line in match.group(1).splitlines():
            fields = line.split("\t")
            if len(fields) < 3 or not fields[-1].strip():
                raise RuntimeError(f"Could not parse launchd service in {domain}: {line}")
            label = fields[-1].strip()
            services[f"launchd:{domain}:{label}"] = label
    return services


def runner_processes():
    # A launchd job's resource coalition survives fork, exec and setsid, so it
    # includes detached CI children but excludes unrelated same-UID services.
    # Start time distinguishes reused process IDs. The Mac census covers all
    # real UIDs so a setuid descendant stays visible. Non-Mac test hosts
    # retain the previous UID check.
    coalition = _resource_coalition(os.getpid()) if sys.platform == "darwin" else None
    if sys.platform == "darwin" and not coalition:
        raise RuntimeError("Could not inspect CI process coalition")
    ps_scope = ["-A"] if sys.platform == "darwin" else ["-U", str(os.getuid())]
    with subprocess.Popen(
        ["/bin/ps", *ps_scope, "-o", "pid=,lstart="],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "LC_ALL": "C"},
    ) as probe:
        try:
            output, _ = probe.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            probe.kill()
            probe.communicate()
            raise
        if probe.returncode:
            raise RuntimeError("Could not inspect runner processes")
        processes = {}
        for line in output.splitlines():
            pid, started = line.split(maxsplit=1)
            pid = int(pid)
            if pid == probe.pid:
                continue
            if sys.platform == "darwin" and _resource_coalition(pid) != coalition:
                continue
            processes[pid] = started
        if os.getpid() not in processes:
            raise RuntimeError("Runner process snapshot is incomplete")
        if sys.platform == "darwin":
            processes.update(_launchd_services())
        return processes


def check_quiescence(before, *, settle_seconds=3):
    deadline = time.monotonic() + settle_seconds
    clean_samples = 0
    while clean_samples < 2:
        after = runner_processes()
        survivors = sorted((pid for pid, start in after.items() if before.get(pid) != start), key=str)
        if survivors:
            clean_samples = 0
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Runner processes remain after test failure: {survivors}")
        else:
            clean_samples += 1
        if clean_samples < 2:
            time.sleep(0.2)


