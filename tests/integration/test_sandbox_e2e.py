"""End-to-End integration tests for Docker Sandbox isolation.

Verifies:
1. Live execution of Pytest and Python compile tools in torq-sandbox:latest.
2. Complete network denial (--network none).
3. Resource limits and timeout enforcement.
4. Host workspace immutability (host files unchanged after sandbox writes).
5. Ephemeral snapshot cleanup and diff generation.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import pytest

from torq_code.execution.contracts import SandboxJobRequest, SandboxStatus
from torq_code.execution.sandbox import DockerSandboxManager
from torq_code.tools.testing import RunPytestTool, RunPythonCompileTool


@pytest.fixture
def sandbox_mgr() -> DockerSandboxManager:
    return DockerSandboxManager(sandbox_image="torq-sandbox:latest")


@pytest.mark.asyncio
async def test_sandbox_run_pytest_e2e_pass(tmp_path: Path, sandbox_mgr: DockerSandboxManager) -> None:
    """Verifies that RunPytestTool runs real pytest in Docker container and passes."""
    if not await sandbox_mgr.is_docker_available():
        pytest.skip("Docker daemon not reachable")

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_sample.py"
    test_file.write_text("def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")

    tool = RunPytestTool(sandbox_manager=sandbox_mgr)
    result = await tool.execute({"test_path": "tests", "verbose": True}, str(tmp_path))

    assert result.success is True
    assert "1 passed" in result.output
    assert result.error is None


@pytest.mark.asyncio
async def test_sandbox_run_pytest_e2e_fail(tmp_path: Path, sandbox_mgr: DockerSandboxManager) -> None:
    """Verifies that RunPytestTool correctly captures test failures without throwing."""
    if not await sandbox_mgr.is_docker_available():
        pytest.skip("Docker daemon not reachable")

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_sample.py"
    test_file.write_text("def test_bad():\n    assert 1 + 1 == 3\n", encoding="utf-8")

    tool = RunPytestTool(sandbox_manager=sandbox_mgr)
    result = await tool.execute({"test_path": "tests", "verbose": True}, str(tmp_path))

    assert result.success is False
    assert "1 failed" in result.output or "FAILED" in result.output
    assert result.error is not None
    assert "exit code" in result.error


@pytest.mark.asyncio
async def test_sandbox_python_compile_e2e(tmp_path: Path, sandbox_mgr: DockerSandboxManager) -> None:
    """Verifies Python compile checks run cleanly in sandbox."""
    if not await sandbox_mgr.is_docker_available():
        pytest.skip("Docker daemon not reachable")

    good_file = tmp_path / "good.py"
    good_file.write_text("x = [i * 2 for i in range(10)]\n", encoding="utf-8")

    bad_file = tmp_path / "bad.py"
    bad_file.write_text("def syntax_error(:\n    pass\n", encoding="utf-8")

    tool = RunPythonCompileTool(sandbox_manager=sandbox_mgr)

    # Valid syntax
    res_good = await tool.execute({"path": "good.py"}, str(tmp_path))
    assert res_good.success is True
    assert "Syntax check passed" in res_good.output

    # Invalid syntax
    res_bad = await tool.execute({"path": "bad.py"}, str(tmp_path))
    assert res_bad.success is False
    assert "Syntax error in 'bad.py'" in (res_bad.error or "")


@pytest.mark.asyncio
async def test_sandbox_network_denial_e2e(tmp_path: Path, sandbox_mgr: DockerSandboxManager) -> None:
    """Verifies that sandboxed processes have zero external network access (--network none)."""
    if not await sandbox_mgr.is_docker_available():
        pytest.skip("Docker daemon not reachable")

    # Script tries to open socket connection to a public IP
    net_script = tmp_path / "try_network.py"
    net_script.write_text(
        "import socket\n"
        "try:\n"
        "    s = socket.create_connection(('8.8.8.8', 53), timeout=2)\n"
        "    print('CONNECTED')\n"
        "except OSError as e:\n"
        "    print('BLOCKED:', type(e).__name__)\n",
        encoding="utf-8",
    )

    request = SandboxJobRequest(
        command=["python", "try_network.py"],
        workspace_root=str(tmp_path),
        timeout_seconds=10,
        network_disabled=True,
    )
    result = await sandbox_mgr.execute_job(request)

    assert result.status == SandboxStatus.SUCCESS
    assert "BLOCKED:" in result.stdout
    assert "CONNECTED" not in result.stdout


@pytest.mark.asyncio
async def test_sandbox_timeout_enforcement_e2e(tmp_path: Path, sandbox_mgr: DockerSandboxManager) -> None:
    """Verifies that infinite loops or hung processes are terminated by sandbox timeout."""
    if not await sandbox_mgr.is_docker_available():
        pytest.skip("Docker daemon not reachable")

    loop_script = tmp_path / "infinite_loop.py"
    loop_script.write_text("import time\nwhile True:\n    time.sleep(0.1)\n", encoding="utf-8")

    request = SandboxJobRequest(
        command=["python", "infinite_loop.py"],
        workspace_root=str(tmp_path),
        timeout_seconds=2,
    )
    result = await sandbox_mgr.execute_job(request)

    assert result.status == SandboxStatus.TIMEOUT
    assert result.timed_out is True
    assert result.exit_code == 124


@pytest.mark.asyncio
async def test_sandbox_host_immutability_and_diff(tmp_path: Path, sandbox_mgr: DockerSandboxManager) -> None:
    """Verifies that writes inside the container mutate the snapshot, not the host workspace."""
    if not await sandbox_mgr.is_docker_available():
        pytest.skip("Docker daemon not reachable")

    original_file = tmp_path / "original.txt"
    original_file.write_text("original host content\n", encoding="utf-8")

    # Command mutates original.txt and creates created.txt inside the snapshot
    cmd = [
        "python", "-c",
        "with open('original.txt', 'w') as f: f.write('MODIFIED');\n"
        "with open('created.txt', 'w') as f: f.write('NEW_FILE');\n",
    ]
    request = SandboxJobRequest(
        command=cmd,
        workspace_root=str(tmp_path),
        timeout_seconds=15,
    )
    result = await sandbox_mgr.execute_job(request)

    assert result.status == SandboxStatus.SUCCESS
    assert result.diff is not None
    assert "created.txt" in result.diff
    assert "original.txt" in result.diff

    # CRITICAL: Verify host workspace files were NOT touched at all
    assert original_file.read_text(encoding="utf-8") == "original host content\n"
    assert not (tmp_path / "created.txt").exists()
