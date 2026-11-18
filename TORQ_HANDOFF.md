# TORQ CODE — Handoff Record

**Purpose:** Seamless continuation across assistant models (Claude Opus Thinking ↔ Gemini 3.8 Flash Medium) and sessions without loss of context.

---

## Quick Orientation
- **Operating Instructions:** `TORQ_CODE_ANTIGRAVITY_INITIALIZATION_MASTER_PROMPT_v4.md`
- **Execution Gates:** `TORQ_CODE_ANTIGRAVITY_EXECUTION_SEQUENCE.md`
- **Current State:** Read `TORQ_EXECUTION_STATE.md` before any code changes.
- **Verification Command:** `python -m pytest tests/ -v` (122 tests passing)
- **Git Remote:** `https://github.com/Kalaiselvan1702/TORQ-Code.git` (`main`)

---

## Key Architectural Principles & Non-Negotiables
1. **Model Cascade:** Gemini API (`gemini-3.8-flash`) → Groq Free-Tier (`openai/gpt-oss-120b`) → Local Ollama (`qwen2.5-coder:7b`).
2. **Zero Additional Cost:** Strictly Free-Tier only. Never enable paid billing, paid APIs, or paid overages.
3. **Privacy & Consent:** Default cloud context consent to disabled. Never transmit `.env`, secrets, or private keys.
4. **Execution Security:** Model-generated code and user test scripts must **never execute directly on the Windows host**. All validation runs route exclusively through `DockerSandboxManager` into `torq-sandbox:latest` with `--network none`, non-root user, and resource limits.
5. **Model-Directed Tool Selection:** The model chooses the tools; Python enforces validation, safety policy, and state transitions, but never hardcodes tool order.
6. **Windows 11 Compatibility:** Always ensure paths and console outputs are safe for Windows PowerShell/cmd.exe (handle charmap encoding, NTFS path resolution, line endings).

---

## Current Repository Structure
- `src/torq_code/config/`: Pydantic settings with secret masking and validation.
- `src/torq_code/errors.py`: Error taxonomy with failover eligibility tags.
- `src/torq_code/gateway/`: Provider-neutral contracts, ModelGateway, CircuitBreaker, ErrorClassifier.
- `src/torq_code/providers/`: Gemini, Groq, and Ollama provider adapters.
- `src/torq_code/workspace/`: Path traversal safety, secret exclusion, binary detection.
- `src/torq_code/tools/`:
  - `filesystem.py`: `list_files`, `get_project_structure`, `read_file`, `search_in_files`
  - `mutations.py`: `create_file`, `write_file`, `apply_patch` with unified diff preview
  - `testing.py`: `run_pytest`, `run_python_compile` (sandboxed in Docker)
- `src/torq_code/agent/`:
  - `action_protocol.py`: Tool call, clarification, approval, and final response parser
  - `state.py`: Run state, audit trail event ledger, disk persistence
  - `controller.py`: Model-directed agent loop with iteration bounds and repair mechanisms
- `src/torq_code/execution/`:
  - `contracts.py`: `SandboxJobRequest` & `SandboxResult`
  - `sandbox.py`: `DockerSandboxManager` (ephemeral snapshots, diffs, network denial)
- `src/torq_code/ui/`:
  - `app.py`: FastAPI server for Web Dashboard (`torq ui`)
  - `index.html`: Responsive Tailwind CSS dark-mode dashboard with file browser and cascade indicators
- `src/torq_code/cli/`: Typer CLI with `doctor`, `providers`, `config`, `init`, `run`, `chat`, `ui`.
- `docker/`: `sandbox.Dockerfile` for disposable sandbox image (`torq-sandbox:latest`).
- `Dockerfile` & `compose.yaml`: Multi-stage application container and docker-compose deployment.
- `.github/workflows/ci.yml`: GitHub Actions CI pipeline testing Python 3.11/3.12/3.13, Docker sandbox build, and full tests.
- `docs/ADR/`: Architectural Decision Records (ADR-001, ADR-002, ADR-003).
- `docs/DEFECT_REGISTER.md`: Tracked and resolved defects (DEF-001 through DEF-006).
- `tests/`: 116 Unit tests (`tests/unit/`) + 6 End-to-end Docker sandbox tests (`tests/integration/`).

---

## Docker Quick Reference
- **Check Docker:** `docker info`
- **Build Sandbox Image:** `docker build -t torq-sandbox:latest -f docker/sandbox.Dockerfile .`
- **Build Application Image:** `docker build -t torq-code:latest .`
- **Run Container CLI:** `docker run --rm torq-code:latest doctor`
- **Run Docker Compose:** `docker compose up --build`
