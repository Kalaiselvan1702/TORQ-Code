# TORQ CODE — Handoff Record

**Purpose:** Seamless continuation across assistant models (Claude Opus Thinking ↔ Gemini 3.8 Flash Medium) and sessions without loss of context.

---

## Quick Orientation
- **Operating Instructions:** `TORQ_CODE_ANTIGRAVITY_INITIALIZATION_MASTER_PROMPT_v4.md`
- **Execution Gates:** `TORQ_CODE_ANTIGRAVITY_EXECUTION_SEQUENCE.md`
- **Current State:** Read `TORQ_EXECUTION_STATE.md` before any code changes.
- **Verification Command:** `python -m pytest tests/unit -v`

---

## Key Architectural Principles & Non-Negotiables
1. **Model Cascade:** Gemini API (`gemini-3.8-flash`) → Groq Free-Tier (`openai/gpt-oss-120b`) → Local Ollama (`qwen2.5-coder:7b`).
2. **Zero Additional Cost:** Strictly Free-Tier only. Never enable paid billing, paid APIs, or paid overages.
3. **Privacy & Consent:** Default cloud context consent to disabled. Never transmit `.env`, secrets, or private keys.
4. **Execution Security:** Model-generated code and user test scripts must **never execute directly on the Windows host**. Execution remains disabled until Phase 5 Docker sandbox is validated.
5. **Model-Directed Tool Selection:** The model chooses the tools; Python enforces validation, safety policy, and state transitions, but never hardcodes tool order.
6. **Windows 11 Compatibility:** Always ensure paths and console outputs are safe for Windows PowerShell/cmd.exe (handle charmap encoding, NTFS path resolution, line endings).

---

## Current Repository Structure
- `src/torq_code/config/`: Pydantic settings with secret masking and validation.
- `src/torq_code/errors.py`: Error taxonomy with failover eligibility tags.
- `src/torq_code/gateway/`: Provider-neutral contracts, ModelGateway, CircuitBreaker, ErrorClassifier.
- `src/torq_code/providers/`: Gemini, Groq, and Ollama provider adapters.
- `src/torq_code/workspace/`: Path traversal safety, secret exclusion, binary detection.
- `src/torq_code/tools/`: Tool registry, base interfaces, read-only inspection tools (`list_files`, `get_project_structure`, `read_file`, `search_in_files`).
- `src/torq_code/cli/`: Typer CLI with `doctor`, `providers`, `config`, `init`, `run`, `chat`.
- `tests/unit/`: Comprehensive test suite (77 passing tests).

---

## Immediate Next Task
Continue Phase 1 (Local Development):
- Build `src/torq_code/agent/state.py` (Run state & Event ledger)
- Build `src/torq_code/agent/action_protocol.py` (Structured actions)
- Build `src/torq_code/tools/mutations.py` (Controlled file creation, modification, diff previews)
- Build `src/torq_code/agent/controller.py` (Bounded model-directed loop)
