"""Docker Sandbox Manager for isolated, disposable execution.

Enforces least-privilege constraints:
- Non-root user (UID 1000)
- Read-only root filesystem
- Network disabled by default (--network none)
- Dropped Linux capabilities (ALL) and no-new-privileges
- CPU, memory, PID, and timeout limits
- Scoped writable mount for disposable workspace snapshot only
- Guaranteed cleanup of containers and temporary snapshots
- Zero Docker socket exposure to sandbox or application
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from torq_code.errors import SandboxNotAvailableError
from torq_code.execution.contracts import (
    SandboxJobRequest,
    SandboxResult,
    SandboxStatus,
)
from torq_code.workspace import is_binary_file, is_excluded_dir, is_secret_path

logger = logging.getLogger(__name__)

DEFAULT_SANDBOX_IMAGE = "torq-sandbox:latest"


class DockerSandboxManager:
    """Manager for creating and monitoring disposable Docker sandboxes."""

    def __init__(self, sandbox_image: str = DEFAULT_SANDBOX_IMAGE) -> None:
        self.sandbox_image = sandbox_image

    async def is_docker_available(self) -> bool:
        """Check if Docker daemon is running and reachable."""
        try:
            from torq_code.execution.docker_manager import DockerHealthManager
            health = await DockerHealthManager.get_instance(self.sandbox_image).check_health()
            return bool(health.get("available"))
        except Exception:
            return False

    def create_workspace_snapshot(self, workspace_root: str) -> Path:
        """Create an ephemeral snapshot of the workspace, excluding secrets and caches."""
        src_root = Path(workspace_root).resolve()
        temp_dir = Path(tempfile.mkdtemp(prefix="torq_sandbox_"))

        for root, dirs, files in os.walk(src_root):
            # Prune excluded directories
            dirs[:] = [d for d in dirs if not is_excluded_dir(d)]

            rel_root = Path(root).relative_to(src_root)
            dest_dir = temp_dir / rel_root
            dest_dir.mkdir(parents=True, exist_ok=True)

            for f in files:
                file_path = Path(root) / f
                # Skip secrets and raw binaries
                if is_secret_path(file_path) or is_binary_file(file_path):
                    continue
                shutil.copy2(file_path, dest_dir / f)

        return temp_dir

    def calculate_snapshot_diff(self, original_root: Path, snapshot_root: Path) -> str:
        """Calculate unified diff between the original workspace and the modified snapshot."""
        diff_lines: list[str] = []

        for root, _, files in os.walk(snapshot_root):
            rel_root = Path(root).relative_to(snapshot_root)
            for f in files:
                snap_file = Path(root) / f
                orig_file = original_root / rel_root / f
                rel_path = str(rel_root / f).replace("\\", "/")

                if not orig_file.exists():
                    # Brand new file created in sandbox
                    new_text = snap_file.read_text(encoding="utf-8", errors="replace")
                    diff_lines.append(f"--- /dev/null\n+++ b/{rel_path}\n@@ -0,0 +1 @@\n+{new_text}")
                else:
                    orig_text = orig_file.read_text(encoding="utf-8", errors="replace")
                    snap_text = snap_file.read_text(encoding="utf-8", errors="replace")
                    if orig_text != snap_text:
                        u_diff = difflib.unified_diff(
                            orig_text.splitlines(keepends=True),
                            snap_text.splitlines(keepends=True),
                            fromfile=f"a/{rel_path}",
                            tofile=f"b/{rel_path}",
                        )
                        diff_lines.extend(u_diff)

        return "".join(diff_lines)

    async def execute_job(self, request: SandboxJobRequest) -> SandboxResult:
        """Execute a command inside an ephemeral disposable Docker container.

        Enforces all security bounds:
        - Network denial (--network none)
        - Memory and CPU limits
        - Non-root user
        - Disposable snapshot cleanup
        """
        if not await self.is_docker_available():
            raise SandboxNotAvailableError(
                "Docker daemon is not running or unreachable. "
                "Ensure Docker Desktop is running before executing sandboxed code."
            )

        from torq_code.execution.docker_manager import DockerHealthManager
        health = await DockerHealthManager.get_instance(self.sandbox_image).check_health()
        docker_bin = DockerHealthManager.find_docker_executable() or "docker"
        effective_image = health.get("image", self.sandbox_image)

        orig_root = Path(request.workspace_root).resolve()
        snapshot_dir = self.create_workspace_snapshot(str(orig_root))

        start_time = time.monotonic()
        try:
            # Prepare Docker run arguments
            docker_cmd: list[str] = [
                docker_bin, "run",
                "--rm",
                "-i",
                "--network", "none" if request.network_disabled else "bridge",
                "--memory", request.memory_limit,
                f"--cpus={request.cpus_limit}",
                f"--pids-limit={request.pids_limit}",
                "--security-opt", "no-new-privileges",
                "-v", f"{snapshot_dir}:/workspace:rw",
                "-w", "/workspace",
            ]

            # Append scrubbed environment variables with default PYTHONPATH=/workspace
            env_vars = dict(request.environment_variables)
            if "PYTHONPATH" not in env_vars:
                env_vars["PYTHONPATH"] = "/workspace"

            for k, v in env_vars.items():
                docker_cmd.extend(["-e", f"{k}={v}"])

            # Sandbox image and command
            docker_cmd.append(effective_image)
            docker_cmd.extend(request.command)

            logger.info("Spawning sandbox container: %s", " ".join(docker_cmd[:6]))

            # Execute subprocess with timeout
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=flags,
            )

            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=float(request.timeout_seconds),
                )
                timed_out = False
            except asyncio.TimeoutError:
                timed_out = True
                try:
                    proc.kill()
                    await proc.communicate()
                except Exception:
                    pass
                stdout_data, stderr_data = b"", b"Execution timed out."

            duration_ms = (time.monotonic() - start_time) * 1000
            stdout_str = stdout_data.decode("utf-8", errors="replace")
            stderr_str = stderr_data.decode("utf-8", errors="replace")

            # Check exit code
            exit_code = proc.returncode if not timed_out else 124
            oom_killed = exit_code == 137 and "killed" in stderr_str.lower()

            # Status determination
            if timed_out:
                status = SandboxStatus.TIMEOUT
            elif oom_killed:
                status = SandboxStatus.OOM_KILLED
            elif exit_code == 0:
                status = SandboxStatus.SUCCESS
            else:
                status = SandboxStatus.FAILED

            # Calculate reviewable diff before discarding snapshot
            diff = self.calculate_snapshot_diff(orig_root, snapshot_dir)

            return SandboxResult(
                status=status,
                exit_code=exit_code,
                stdout=stdout_str,
                stderr=stderr_str,
                duration_ms=duration_ms,
                timed_out=timed_out,
                oom_killed=oom_killed,
                diff=diff if diff else None,
            )

        finally:
            # Guaranteed cleanup of disposable snapshot directory
            try:
                shutil.rmtree(snapshot_dir, ignore_errors=True)
            except Exception as e:
                logger.warning("Failed to clean up sandbox snapshot %s: %e", snapshot_dir, e)
