"""Docker Health and Runtime Manager for TORQ CODE Sandbox.

Provides proactive detection, health checks, context management, image verification,
and graceful background startup for Docker Desktop on Windows.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_SANDBOX_IMAGE = "torq-sandbox:latest"
FALLBACK_SANDBOX_IMAGE = "python:3.11-slim"


class DockerHealthManager:
    """Manages Docker engine availability, context health, and sandbox images."""

    _instance: Optional["DockerHealthManager"] = None

    def __init__(self, sandbox_image: str = DEFAULT_SANDBOX_IMAGE) -> None:
        self.sandbox_image = sandbox_image
        self._last_status: Optional[dict[str, Any]] = None
        self._last_check_time: float = 0.0
        self._cache_duration_sec: float = 5.0
        self._is_starting: bool = False
        self._lock = asyncio.Lock()

    @classmethod
    def get_instance(cls, sandbox_image: str = DEFAULT_SANDBOX_IMAGE) -> "DockerHealthManager":
        if cls._instance is None:
            cls._instance = cls(sandbox_image=sandbox_image)
        return cls._instance

    @staticmethod
    def find_docker_executable() -> Optional[str]:
        """Locate the docker CLI executable on system PATH or known paths."""
        on_path = shutil.which("docker")
        if on_path and Path(on_path).is_file():
            return on_path

        if sys.platform == "win32":
            candidates = [
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe",
                Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "Docker" / "Docker" / "resources" / "bin" / "docker.exe",
                Path(os.environ.get("ProgramW6432", "C:\\Program Files")) / "Docker" / "Docker" / "resources" / "bin" / "docker.exe",
            ]
            for c in candidates:
                if c.is_file():
                    return str(c)
        return None

    @staticmethod
    def find_docker_desktop_executable() -> Optional[str]:
        """Locate the Docker Desktop application executable on Windows."""
        if sys.platform != "win32":
            return None

        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "DockerDesktop" / "Docker Desktop.exe",
            Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "Docker" / "Docker" / "Docker Desktop.exe",
            Path(os.environ.get("ProgramW6432", "C:\\Program Files")) / "Docker" / "Docker" / "Docker Desktop.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
        return None

    def is_engine_reachable_sync(self) -> bool:
        """Synchronous check if Docker Engine is responding via Docker Python SDK."""
        try:
            import docker
            client = docker.from_env(timeout=2)
            return bool(client.ping())
        except Exception:
            return False

    def ensure_default_context_sync(self) -> bool:
        """Ensure active Docker context points to a working engine on Windows.

        If desktop-linux is pointing to an inactive pipe, switches to default context.
        """
        docker_bin = self.find_docker_executable() or "docker"
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            # Check current context
            res = subprocess.run(
                [docker_bin, "context", "show"],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=flags,
            )
            current_context = res.stdout.strip()

            # Test if docker info works on current context
            info_res = subprocess.run(
                [docker_bin, "info"],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=flags,
            )
            if info_res.returncode == 0:
                return True

            # If current context failed, test if default context works
            if current_context != "default":
                default_res = subprocess.run(
                    [docker_bin, "--context", "default", "info"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    creationflags=flags,
                )
                if default_res.returncode == 0:
                    subprocess.run(
                        [docker_bin, "context", "use", "default"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        creationflags=flags,
                    )
                    logger.info("Auto-switched Docker CLI context to 'default'")
                    return True
        except Exception as e:
            logger.debug("Failed context check: %s", e)
        return False

    async def check_health(self, force_refresh: bool = False) -> dict[str, Any]:
        """Perform comprehensive health check of Docker environment."""
        now = time.monotonic()
        if not force_refresh and self._last_status and (now - self._last_check_time < self._cache_duration_sec):
            return self._last_status

        docker_exe = self.find_docker_executable()
        desktop_exe = self.find_docker_desktop_executable()

        if not docker_exe and not desktop_exe:
            status = {
                "status": "not_installed",
                "available": False,
                "installed": False,
                "running": False,
                "engine_version": None,
                "image": self.sandbox_image,
                "image_available": False,
                "message": "Docker is not installed on this system.",
                "instruction": "Install Docker Desktop from https://www.docker.com/products/docker-desktop",
            }
            self._last_status = status
            self._last_check_time = now
            return status

        # Check if engine is reachable
        loop = asyncio.get_running_loop()
        engine_running = await loop.run_in_executor(None, self.is_engine_reachable_sync)

        # Context health check
        if engine_running:
            await loop.run_in_executor(None, self.ensure_default_context_sync)

        if not engine_running:
            status = {
                "status": "starting" if self._is_starting else "not_running",
                "available": False,
                "installed": True,
                "running": False,
                "engine_version": None,
                "image": self.sandbox_image,
                "image_available": False,
                "desktop_installed": bool(desktop_exe),
                "message": "Docker Desktop is starting..." if self._is_starting else "Docker Desktop is stopped.",
                "instruction": "Start Docker Desktop to enable isolated sandbox testing.",
            }
            self._last_status = status
            self._last_check_time = now
            return status

        # Engine is running, query version & sandbox image
        engine_version: Optional[str] = None
        image_exists = False
        try:
            import docker
            client = docker.from_env(timeout=3)
            ver_info = client.version()
            engine_version = ver_info.get("Version")
            
            # Check image
            try:
                client.images.get(self.sandbox_image)
                image_exists = True
            except Exception:
                image_exists = False
        except Exception:
            engine_version = "available"

        # If sandbox image is missing, check if python:3.11-slim or other fallback exists
        effective_image = self.sandbox_image
        if not image_exists:
            # Check fallback
            try:
                import docker
                client = docker.from_env(timeout=2)
                client.images.get(FALLBACK_SANDBOX_IMAGE)
                effective_image = FALLBACK_SANDBOX_IMAGE
                image_exists = True
            except Exception:
                image_exists = False

        status = {
            "status": "ready" if image_exists else "image_missing",
            "available": image_exists,
            "installed": True,
            "running": True,
            "engine_version": engine_version,
            "image": effective_image,
            "image_available": image_exists,
            "message": "Docker Sandbox operational" if image_exists else f"Sandbox image '{self.sandbox_image}' not found.",
            "instruction": "Sandbox ready for pytest and python compilation" if image_exists else "Run 'docker build' or pull sandbox image.",
        }

        self._last_status = status
        self._last_check_time = now
        return status

    async def try_start_docker_desktop(self, wait_seconds: float = 40.0) -> bool:
        """Attempt safe, non-blocking startup of Docker Desktop if installed but stopped."""
        desktop_exe = self.find_docker_desktop_executable()
        if not desktop_exe or not Path(desktop_exe).is_file():
            logger.warning("Docker Desktop executable not found for auto-start.")
            return False

        if self.is_engine_reachable_sync():
            return True

        async with self._lock:
            if self._is_starting:
                return False
            self._is_starting = True

        try:
            logger.info("Attempting background startup of Docker Desktop: %s", desktop_exe)
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW  # type: ignore

            subprocess.Popen(
                [desktop_exe],
                creationflags=creationflags,
                close_fds=True,
            )

            # Poll for engine readiness
            start_t = time.monotonic()
            loop = asyncio.get_running_loop()
            while time.monotonic() - start_t < wait_seconds:
                await asyncio.sleep(2.5)
                reachable = await loop.run_in_executor(None, self.is_engine_reachable_sync)
                if reachable:
                    await loop.run_in_executor(None, self.ensure_default_context_sync)
                    logger.info("Docker Desktop started successfully and is ready.")
                    return True

            logger.warning("Docker Desktop did not become ready within %s seconds.", wait_seconds)
            return False
        except Exception as e:
            logger.error("Failed to start Docker Desktop: %s", e)
            return False
        finally:
            self._is_starting = False
            await self.check_health(force_refresh=True)

    async def run_harmless_verification_job(self) -> tuple[bool, str]:
        """Execute a quick, non-destructive probe inside the sandbox container."""
        health = await self.check_health(force_refresh=True)
        if not health.get("available"):
            return False, health.get("message", "Sandbox not available")

        image = health.get("image", self.sandbox_image)
        docker_bin = self.find_docker_executable() or "docker"
        cmd = [
            docker_bin, "run", "--rm",
            "--network", "none",
            image,
            "python", "-c", "import sys; print(f'Python {sys.version.split()[0]} ready')"
        ]

        try:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=flags,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
            if proc.returncode == 0:
                return True, stdout.decode("utf-8", errors="replace").strip()
            return False, stderr.decode("utf-8", errors="replace").strip()
        except Exception as e:
            return False, str(e)
