"""
LLM abstraction layer — supports both Ollama (Minimax, Qwen, etc.) and Anthropic (Claude).

All callers use llm_chat() which returns a normalized response object with:
    resp.message.content     → str   (text output)
    resp.message.tool_calls  → list  (Ollama-style dicts, always)

This means agents/__init__.py and orchestrator.py need no logic changes —
just swap ollama.chat(...) for llm_chat(...).
"""
import json
import os

# ── Lazy singletons — only imported if the model needs them ───────────────────

_ollama_mod = None
_anthropic_client = None


def _get_ollama():
    global _ollama_mod
    if _ollama_mod is None:
        import ollama
        _ollama_mod = ollama
    return _ollama_mod


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Export it before using a Claude model:\n"
                "  export ANTHROPIC_API_KEY=sk-ant-..."
            )
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


def is_claude(model: str) -> bool:
    return model.startswith("claude-")


# ── Normalized response types ─────────────────────────────────────────────────

class _Msg:
    """Mimics ollama's message object so existing code needs no changes."""
    __slots__ = ("content", "tool_calls")

    def __init__(self, content: str, tool_calls: list):
        self.content    = content
        self.tool_calls = tool_calls

    # Allow dict-style access too (_get() in tools.py uses both)
    def get(self, key, default=None):
        return getattr(self, key, default)


class _Resp:
    """Mimics ollama's chat response object."""
    __slots__ = ("message",)

    def __init__(self, content: str, tool_calls: list):
        self.message = _Msg(content, tool_calls)


# ── Anthropic conversion helpers ──────────────────────────────────────────────

def _tools_to_anthropic(tools: list) -> list:
    """Convert Ollama/OpenAI tool schema → Anthropic tool schema."""
    out = []
    for t in (tools or []):
        fn = t.get("function", {})
        out.append({
            "name":         fn.get("name", ""),
            "description":  fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return out


def _messages_to_anthropic(messages: list) -> tuple:
    """
    Convert Ollama-style messages → (system_str, anthropic_messages).

    Handles:
    - system  → extracted as top-level system string
    - assistant with tool_calls → assistant with tool_use content blocks
    - tool result  messages → batched into user messages with tool_result blocks
    - plain user/assistant   → passed through
    """
    system_prompt = ""
    anthropic_msgs = []
    pending_tool_results = []

    def _flush():
        if pending_tool_results:
            anthropic_msgs.append({
                "role":    "user",
                "content": list(pending_tool_results),
            })
            pending_tool_results.clear()

    for msg in messages:
        role    = msg.get("role", "")
        content = msg.get("content", "") or ""

        if role == "system":
            system_prompt = content
            continue

        if role == "tool":
            pending_tool_results.append({
                "type":        "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content":     content,
            })
            continue

        # Anything that isn't a tool result → flush accumulated results first
        _flush()

        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            blocks = []
            if content:
                blocks.append({"type": "text", "text": content})
            for tc in tool_calls:
                fn   = tc.get("function", {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                blocks.append({
                    "type":  "tool_use",
                    "id":    tc.get("id", f"toolu_{len(blocks)}"),
                    "name":  fn.get("name", ""),
                    "input": args,
                })
            anthropic_msgs.append({"role": "assistant", "content": blocks or content})

        elif role == "user":
            if isinstance(content, list):
                anthropic_msgs.append({"role": "user", "content": content})
            else:
                anthropic_msgs.append({"role": "user", "content": content})

    _flush()
    return system_prompt, anthropic_msgs


def _anthropic_to_normalized(response) -> _Resp:
    """Convert Anthropic API response → normalized _Resp."""
    text_parts = []
    tool_calls = []

    for block in (response.content or []):
        btype = block.type if hasattr(block, "type") else block.get("type")
        if btype == "text":
            text_parts.append(block.text if hasattr(block, "text") else block.get("text", ""))
        elif btype == "tool_use":
            bid   = block.id   if hasattr(block, "id")   else block.get("id",   "")
            bname = block.name if hasattr(block, "name") else block.get("name", "")
            binp  = block.input if hasattr(block, "input") else block.get("input", {})
            tool_calls.append({
                "id":   bid,
                "type": "function",
                "function": {"name": bname, "arguments": binp},
            })

    return _Resp("".join(text_parts), tool_calls)


def _normalize_ollama_tool_calls(raw_calls: list) -> list:
    """Convert Ollama tool call objects (which may be non-dict) → plain dicts."""
    out = []
    for i, tc in enumerate(raw_calls or []):
        if isinstance(tc, dict):
            fn   = tc.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            tid  = tc.get("id") or f"call_{i}"
        else:
            # Ollama returns custom objects
            fn_obj = getattr(tc, "function", None) or {}
            name   = (fn_obj.get("name") if isinstance(fn_obj, dict)
                      else getattr(fn_obj, "name", ""))
            args   = (fn_obj.get("arguments", {}) if isinstance(fn_obj, dict)
                      else getattr(fn_obj, "arguments", {}))
            tid    = getattr(tc, "id", None) or f"call_{i}"

        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}

        out.append({
            "id":   tid,
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return out


# ── Public API ─────────────────────────────────────────────────────────────────

def llm_chat(model: str, messages: list, tools: list = None) -> _Resp:
    """
    Unified LLM chat call.

    Returns a _Resp whose .message.content and .message.tool_calls match the
    shape that orchestrator.py and agents/__init__.py already expect from
    ollama.chat(), so those files need no logic changes — only the import
    and the call site.

    Routing:
      claude-*  →  Anthropic SDK   (requires ANTHROPIC_API_KEY env var)
      anything else →  Ollama
    """
    if is_claude(model):
        client = _get_anthropic()
        system_str, anthropic_msgs = _messages_to_anthropic(messages)

        kwargs = {
            "model":      model,
            "max_tokens": 8096,
            "messages":   anthropic_msgs,
        }
        if system_str:
            kwargs["system"] = system_str
        if tools:
            kwargs["tools"] = _tools_to_anthropic(tools)

        response = client.messages.create(**kwargs)
        return _anthropic_to_normalized(response)

    else:
        oll  = _get_ollama()
        resp = oll.chat(model=model, messages=messages, tools=tools or [])

        msg         = resp.message if hasattr(resp, "message") else resp["message"]
        content     = (msg.content    if hasattr(msg, "content")    else msg.get("content",    "")) or ""
        raw_calls   = (msg.tool_calls if hasattr(msg, "tool_calls") else msg.get("tool_calls", [])) or []
        norm_calls  = _normalize_ollama_tool_calls(raw_calls)

        return _Resp(content, norm_calls)
