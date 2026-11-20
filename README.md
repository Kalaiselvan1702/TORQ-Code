# TORQ CODE

TORQ CODE is a local-first, model-directed AI coding agent that accepts natural-language software engineering tasks, inspects authorized workspaces, plans work, dynamically selects tools, makes controlled code changes, captures real execution observations, and iterates toward verified results.

## Integrated Four-Model Architecture

TORQ CODE provides unified inference across four integrated models via a centralized `ModelRegistry` and provider-independent `ModelGateway`.

### Supported Models (Mandatory Selector Order)

| Order | Provider | Model Name | Identifier | Credential | Capabilities |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **1** | Groq | **Groq GPT-OSS 120B** | `openai/gpt-oss-120b` | `GROQ_API_KEY` | High-throughput cloud inference, native tool calling, coding |
| **2** | Groq | **Groq Qwen 3.8 27B** *(Preview)* | `qwen/qwen3.8-27b` | `GROQ_QWEN_API_KEY` | Dual-mode reasoning (`parsed`), multimodal (text + vision), 131K context, 16K output |
| **3** | Google Gemini | **Gemini 3.8 Flash** | `gemini-3.8-flash` | `GEMINI_API_KEY` | Frontier cloud reasoning, 1M context, native function calling |
| **4** | Ollama Local | **Ollama Qwen2.5-Coder 7B** | `qwen2.5-coder:7b` | *None (Local)* | Zero-egress local offline inference, schema-constrained actions |

### Dual Groq Credential Separation

Groq API keys are independently managed per model:
- `GROQ_API_KEY`: Used exclusively for `openai/gpt-oss-120b`.
- `GROQ_QWEN_API_KEY`: Used exclusively for `qwen/qwen3.8-27b`.

If `GROQ_QWEN_API_KEY` is not configured, Qwen is displayed in the selector as requiring configuration while Groq GPT-OSS, Gemini, and Ollama remain fully operational.

### Safety, Cost & API Usage Safeguards

- **Zero-Payment Constraint:** Operates within free-tier and rate limits.
- **Non-destructive Health Checks:** Model availability checks use metadata retrieval (`client.models.retrieve()`) with zero token generation.
- **Mocked Test Suite:** Integration tests run against mock adapters. Live Qwen tests are gated behind `TORQ_ENABLE_LIVE_GROQ_QWEN_TESTS=false`.
- **Reasoning Sanitization:** Internal chain-of-thought (`message.reasoning`) is parsed and isolated in execution diagnostics without polluting user-facing responses.
- **Immutable Model Identity:** Every execution record and session card permanently preserves requested provider/model and actual executing provider/model.
- **Sandboxed Execution:** Docker disposable containers for untrusted execution with host verification.
- **Human-in-the-Loop Approvals:** Explicit checkpoints for mutations and dangerous operations.

## Commands to Run

```bash
# Start the TORQ CODE UI Dashboard
python -m torq_code ui --port 8000

# Run all unit tests
pytest tests/unit -q
```
