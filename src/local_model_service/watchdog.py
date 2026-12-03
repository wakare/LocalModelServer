"""Bring the service back when it died or hung (2026-12-03).

On 2026-12-02 the service hung about 11 minutes after an idle unload, Windows closed it as "not
responding", and nothing started it again until someone noticed: it only starts at login. A
scheduled task now runs `LocalModelService.exe watchdog` every minute; each run is one check:

- no control.json: the service was stopped on purpose (dashboard「关闭服务」, `stop`) or never
  started, so nothing is done;
- control.json names a process that is gone: the service died, so it is started again;
- the process is there but /health has not answered for FAILS checks in a row: it hung, so its
  process tree (the model backend included) is killed and the service is started again.

A start that fails (2026-12-03: after a boot the model's drive was not at E:, so `serve` stopped
at "模型文件不存在") leaves {"pending": ...} in watchdog.json, and every later check tries again
until the service runs; without control.json such a failure looked like a stop on purpose and
nothing was retried. `serve` writes the same mark when it fails at start, so a failed start at
login is retried too.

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

    def state() -> dict:
        try:
            value = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def save(value: dict) -> None:
        if value:
            state_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        else:
            with suppress(FileNotFoundError):
                state_path.unlink()

    def failures(value: int | None = None) -> int:
        if value is None:
            try:
                return int(state().get("failures", 0))
            except (TypeError, ValueError):
                return 0
        save({"failures": value} if value else {})
        return value

    def log(message: str) -> None:
        with suppress(OSError), (service_dir / "watchdog.log").open("a", encoding="utf-8") as out:
            out.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")

    def restart(reason: str, retry: bool = False) -> str:
        with suppress(FileNotFoundError):
            control_path.unlink()
        try:
            launch()
        except Exception as error:  # pending: the next check tries again
            if not retry:  # one line per outage, not one a minute
                log(f"{reason}; start failed, retrying every minute: {error}")
            save({"pending": reason, "error": str(error)[:500]})
            return f"restart failed: {error}"
        save({})
        log(f"{reason}; started again")
        return f"restarted: {reason}"

    try:
        control = json.loads(control_path.read_text(encoding="utf-8"))
        pid = int(control["pid"])
    except FileNotFoundError:
        pending = state().get("pending")
        if pending:
            return restart(str(pending), retry=True)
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


def mark_failed_start(service_dir: Path, error: object) -> None:
    """`serve` could not start (no control.json was written): have the watchdog keep trying."""
    with suppress(OSError):
        (service_dir / "watchdog.json").write_text(
            json.dumps({"pending": "start failed", "error": str(error)[:500]}, ensure_ascii=False),
            encoding="utf-8",
        )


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
