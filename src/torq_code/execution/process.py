"""Centralized Windows-safe process execution management for TORQ CODE.

Permanently eliminates visible console host flashes (conhost.exe/cmd.exe/powershell.exe)
and redundant subprocess spawning by strictly enforcing Win32 STARTUPINFO SW_HIDE,
CREATE_NO_WINDOW, deterministic timeouts, safe I/O handling, and zero-subprocess
filesystem fallbacks.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


def get_windows_startupinfo() -> Optional[subprocess.STARTUPINFO]:
    """Build a Windows STARTUPINFO structure that strictly suppresses console windows."""
    if sys.platform != "win32":
        return None
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return startupinfo


def get_windows_creationflags(detached: bool = False) -> int:
    """Return appropriate Win32 process creation flags.

    CRITICAL Win32 RULE:
    Never combine CREATE_NO_WINDOW with DETACHED_PROCESS.
    Combining them triggers undefined console allocation behavior in Windows.
    """
    if sys.platform != "win32":
        return 0

    if detached:
        # For long-running daemons that should survive parent exit
        return subprocess.DETACHED_PROCESS
    # For child console utilities (git, docker, python, etc.) that must run silently
    return subprocess.CREATE_NO_WINDOW


def get_subprocess_kwargs(detached: bool = False) -> dict[str, Any]:
    """Return keyword arguments for standard subprocess.run / subprocess.Popen on Windows."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        si = get_windows_startupinfo()
        if si is not None:
            kwargs["startupinfo"] = si
        kwargs["creationflags"] = get_windows_creationflags(detached=detached)
    return kwargs


def get_async_subprocess_kwargs() -> dict[str, Any]:
    """Return keyword arguments for asyncio.create_subprocess_exec on Windows."""
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def run_command_safe(
    cmd: list[str],
    cwd: Optional[Union[str, Path]] = None,
    timeout: Optional[float] = 10.0,
    text: bool = True,
    capture_output: bool = True,
    env: Optional[dict[str, str]] = None,
    check: bool = False,
) -> subprocess.CompletedProcess:
    """Safely execute a synchronous command with complete Windows console suppression."""
    kwargs = get_subprocess_kwargs(detached=False)
    if capture_output:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE

    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        timeout=timeout,
        text=text,
        env=env,
        check=check,
        **kwargs,
    )


def popen_safe(
    cmd: list[str],
    cwd: Optional[Union[str, Path]] = None,
    stdout: Any = subprocess.DEVNULL,
    stderr: Any = subprocess.DEVNULL,
    stdin: Any = subprocess.DEVNULL,
    env: Optional[dict[str, str]] = None,
    detached: bool = False,
) -> subprocess.Popen:
    """Safely spawn a process with complete Windows console suppression."""
    kwargs = get_subprocess_kwargs(detached=detached)
    return subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=stdout,
        stderr=stderr,
        stdin=stdin,
        env=env,
        close_fds=True if sys.platform != "win32" else False,
        **kwargs,
    )


async def run_async_command_safe(
    *cmd: str,
    cwd: Optional[Union[str, Path]] = None,
    timeout: Optional[float] = 15.0,
    env: Optional[dict[str, str]] = None,
) -> tuple[int, str, str]:
    """Safely execute an asynchronous subprocess with complete Windows console suppression."""
    kwargs = get_async_subprocess_kwargs()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        **kwargs,
    )

    try:
        if timeout:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        else:
            stdout_b, stderr_b = await proc.communicate()
        return (
            proc.returncode if proc.returncode is not None else -1,
            stdout_b.decode("utf-8", errors="replace").strip(),
            stderr_b.decode("utf-8", errors="replace").strip(),
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        return (-1, "", f"Command timed out after {timeout} seconds")
    except Exception as e:
        return (-1, "", str(e))
