# TORQ CODE

TORQ CODE is a local-first, model-directed AI coding agent that accepts natural-language software engineering tasks, inspects authorized workspaces, plans work, dynamically selects tools, makes controlled code changes, captures real execution observations, and iterates toward verified results.

## Core Runtime Cascade
1. **Google Gemini API** (`gemini-3.8-flash`) — Primary cloud model
2. **Groq API** (`openai/gpt-oss-120b`) — Secondary cloud fallback
3. **Local Ollama** (`qwen2.5-coder:7b`) — Tertiary offline fallback

## Safety & Boundaries
- Zero additional payment (free tier only)
- Opt-in cloud code context sharing with explicit disclosure
- Sandboxed execution (Docker disposable containers for untrusted execution)
- Human-in-the-loop approvals for destructive operations or file modifications
