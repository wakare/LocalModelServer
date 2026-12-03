"""Bring the service back when it died or hung (2026-12-03).

On 2026-12-02 the service hung about 11 minutes after an idle unload, Windows closed it as "not
responding", and nothing started it again until someone noticed: it only starts at login. A
scheduled task now runs `LocalModelService.exe watchdog` every minute; each run is one check:

- no control.json: the service was stopped on purpose (dashboard「关闭服务」, `stop`) or never
  started, so nothing is done;
- control.json names a process that is gone: the service died, so it is started again;
- the process is there but /health has not answered for FAILS checks in a row: it hung, so its
  process tree (the model backend included) is killed and the service is started again.

Only events are written to watchdog.log, never the quiet checks.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

FAILS = 3  # checks in a row without an answer before a live process counts as hung
PROBE_TIMEOUT = 10  # seconds one /health may take
TASK_NAME = "LocalModelService Watchdog"
IMAGES = {"localmodelservice.exe", "python.exe", "pythonw.exe"}


def process_image(pid: int) -> str | None:
    """The executable file name of a running process, lower case, or None when it is not running."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return "python.exe"
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    handle = kernel.OpenProcess(0x1000 | 0x00100000, False, pid)
    if not handle:
        return None
    try:
        if kernel.WaitForSingleObject(handle, 0) == 0:  # signalled: it has exited
            return None
        size = wintypes.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return Path(buffer.value).name.lower()
    finally:
        kernel.CloseHandle(handle)


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            check=False,
        )
    else:
        with suppress(OSError):
            os.kill(pid, 9)


def check(
    service_dir: Path,
    *,
    probe: Callable[[], object],
    launch: Callable[[], object],
    image: Callable[[int], str | None] = process_image,
    kill: Callable[[int], None] = kill_tree,
    port_free: Callable[[], bool] = lambda: True,
) -> str:
    """One watchdog check; returns what it found ("stopped", "ok", "slow 1/3", "restarted: ...")."""
    control_path = service_dir / "control.json"
    state_path = service_dir / "watchdog.json"

    def failures(value: int | None = None) -> int:
        if value is None:
            try:
                return int(json.loads(state_path.read_text(encoding="utf-8")).get("failures", 0))
            except (OSError, ValueError, AttributeError):
                return 0
        if value:
            state_path.write_text(json.dumps({"failures": value}), encoding="utf-8")
        else:
            with suppress(FileNotFoundError):
                state_path.unlink()
        return value

    def log(message: str) -> None:
        with suppress(OSError), (service_dir / "watchdog.log").open("a", encoding="utf-8") as out:
            out.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")

    def restart(reason: str) -> str:
        with suppress(FileNotFoundError):
            control_path.unlink()
        failures(0)
        try:
            launch()
        except Exception as error:  # the next check tries again
            log(f"{reason}; start failed: {error}")
            return f"restart failed: {error}"
        log(f"{reason}; started again")
        return f"restarted: {reason}"

    try:
        control = json.loads(control_path.read_text(encoding="utf-8"))
        pid = int(control["pid"])
    except FileNotFoundError:
        failures(0)
        return "stopped"
    except (OSError, ValueError, KeyError, TypeError):
        return restart("control.json unreadable")
    name = image(pid)
    if name is None or (name and name not in IMAGES):
        return restart(f"process {pid} is gone")
    try:
        probe()
    except Exception as error:
        count = failures(failures() + 1)
        if count < FAILS:
            return f"slow {count}/{FAILS}: {error}"
        kill(pid)
        deadline = time.monotonic() + 20
        while not port_free() and time.monotonic() < deadline:
            time.sleep(0.5)
        return restart(f"process {pid} did not answer /health {count} times in a row ({error})")
    failures(0)
    return "ok"


def install_task(command: list[str], *, remove: bool = False) -> None:
    """Register (or remove) the per-minute scheduled task for the current user."""
    if os.name != "nt":
        raise ValueError("看门狗计划任务仅适用于 Windows")
    if remove:
        arguments = ["schtasks", "/Delete", "/F", "/TN", TASK_NAME]
    else:
        arguments = [
            "schtasks", "/Create", "/F", "/SC", "MINUTE", "/MO", "1", "/TN", TASK_NAME,
            "/TR", subprocess.list2cmdline(command),
        ]
    result = subprocess.run(
        arguments, capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW
    )
    if result.returncode != 0 and not (remove and "cannot find" in (result.stderr or "").lower()):
        raise RuntimeError(f"schtasks 失败：{(result.stderr or result.stdout).strip()}")
