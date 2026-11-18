"""Unit tests for the TORQ CODE Web Dashboard."""

from pathlib import Path
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient

from torq_code.agent.state import RunPhase, RunState
from torq_code.config import Settings
from torq_code.ui.app import create_ui_app


@pytest.fixture
def test_client(tmp_path):
    (tmp_path / "hello.py").write_text("print('hello')", encoding="utf-8")
    app = create_ui_app(workspace_root=str(tmp_path), settings=Settings())
    return TestClient(app)


def test_ui_index_html(test_client):
    response = test_client.get("/")
    assert response.status_code == 200
    assert "TORQ" in response.text
    assert "CODE" in response.text


def test_ui_status_api(test_client):
    response = test_client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "workspace_root" in data
    assert "providers" in data
    assert "ollama" in data["providers"]


def test_ui_workspace_files_api(test_client):
    response = test_client.get("/api/workspace")
    assert response.status_code == 200
    data = response.json()
    assert "files" in data
    assert any("hello.py" in f for f in data["files"])


def test_ui_file_content_api(test_client):
    response = test_client.get("/api/file?path=hello.py")
    assert response.status_code == 200
    data = response.json()
    assert data["path"] == "hello.py"
    assert data["content"] == "print('hello')"


def test_ui_file_content_not_found(test_client):
    response = test_client.get("/api/file?path=nonexistent.py")
    assert response.status_code in (400, 404)


def test_ui_task_execution_api(test_client, tmp_path):
    # Mock AgentController.execute_task
    mock_state = RunState(
        task="Test web task",
        workspace_root=str(tmp_path),
        phase=RunPhase.COMPLETED,
        final_report="Web task completed successfully.",
    )

    with patch("torq_code.ui.app.AgentController.execute_task", new_callable=AsyncMock) as mock_exec:
        mock_exec.return_value = mock_state
        response = test_client.post(
            "/api/task",
            json={"task": "Test web task", "offline": True},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["phase"] == "completed"
        assert data["final_report"] == "Web task completed successfully."


def test_ui_task_execution_modes(test_client: TestClient, tmp_path: Path) -> None:
    """Verify that different execution modes are properly dispatched."""
    from torq_code.agent.memory import ExecutionMode

    for mode in [ExecutionMode.ASK, ExecutionMode.PLAN, ExecutionMode.AGENT]:
        mock_state = RunState(
            task="Mode test",
            workspace_root=str(tmp_path),
            mode=mode,
            phase=RunPhase.COMPLETED,
            final_report=f"Report for {mode.value}",
        )

        with patch("torq_code.ui.app.AgentController.execute_task", new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = mock_state
            res = test_client.post(
                "/api/task",
                json={"task": "Mode test", "mode": mode.value, "offline": True},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["mode"] == mode.value
            assert "working_memory" in data


def test_ui_html_contains_modes(test_client: TestClient) -> None:
    """Verify that HTML dashboard renders the 3 mode selector buttons."""
    res = test_client.get("/")
    assert res.status_code == 200
    assert "mode-ask-btn" in res.text
    assert "mode-plan-btn" in res.text
    assert "mode-agent-btn" in res.text
    assert "Working Memory" in res.text
