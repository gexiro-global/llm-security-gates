#!/usr/bin/env python3
"""LLM Guard runtime firewall -- an OpenAI-compatible reverse proxy.

Sits in front of any OpenAI-compatible chat backend (e.g. a local gateway on
``:4000``). It scans the *entire* inbound message set before forwarding and the
model reply before returning it, blocking either side on policy.

Environment:
    BACKEND_URL       upstream base (default http://127.0.0.1:4000/v1)
    BACKEND_API_KEY   bearer for upstream (optional)
    INPUT_SCANNERS    csv (default prompt_injection,secrets,invisible_text,ban_code)
    OUTPUT_SCANNERS   csv (default sensitive,malicious_urls)
    ALLOW_EMPTY_OUTPUT_SCANNERS
                      true only to explicitly disable output inspection
    GUARD_BLOCK_MODE   refuse | reject  (default refuse -> 200 OpenAI-style refusal)
    MAX_BODY_BYTES     maximum request body size in bytes (default 1048576)
    MAX_RESPONSE_BYTES maximum upstream response size in bytes (default 4194304)

Run:  uvicorn llm_security_gates.llmguard_proxy:app --host 127.0.0.1 --port 18091

Scanner construction (which pulls in the heavy ``llm-guard`` dependency) happens
in ``load_scanners`` at startup, so importing this module for testing does not
require the ML stack; tests inject fakes via ``set_scanners``.
"""
import json
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .llmguard_scan import (
    ScanConfigError, build_input_scanners, build_output_scanners,
    parse_scanner_names, scan_input, scan_output_text,
)

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:4000/v1").rstrip("/")
BACKEND_API_KEY = os.environ.get("BACKEND_API_KEY", "")
INPUT_SCANNERS = parse_scanner_names(os.environ.get(
    "INPUT_SCANNERS", "prompt_injection,secrets,invisible_text,ban_code"))
OUTPUT_SCANNERS = parse_scanner_names(os.environ.get(
    "OUTPUT_SCANNERS", "sensitive,malicious_urls"))
ALLOW_EMPTY_OUTPUT_SCANNERS = os.environ.get(
    "ALLOW_EMPTY_OUTPUT_SCANNERS", "").strip().lower() == "true"
BLOCK_MODE = os.environ.get("GUARD_BLOCK_MODE", "refuse")
UPSTREAM_TIMEOUT = float(os.environ.get("UPSTREAM_TIMEOUT", "120"))
_MAX_ENV_BYTES = 64 * 1024 * 1024


def _parse_positive_int_env(name: str, default: int, *, maximum: int = _MAX_ENV_BYTES) -> int:
    raw = os.environ.get(name)
    val = default if raw is None else int(raw)
    if val <= 0 or val > maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return val


MAX_BODY_BYTES = _parse_positive_int_env("MAX_BODY_BYTES", 1024 * 1024)
MAX_RESPONSE_BYTES = _parse_positive_int_env("MAX_RESPONSE_BYTES", 4 * 1024 * 1024)

_HANDLED_MESSAGE_KEYS = frozenset({
    "role", "content", "refusal", "reasoning_content", "name",
    "tool_calls", "function_call", "audio",
})
_ALLOWED_MESSAGE_ROLES = frozenset({
    "system", "developer", "user", "assistant", "tool", "function",
})
_HANDLED_TOP_KEYS = frozenset({"messages", "tools", "functions", "response_format"})
_SCALAR_ONLY_TOP_KEYS = frozenset({
    "stream", "temperature", "top_p", "n", "max_tokens", "max_completion_tokens",
    "presence_penalty", "frequency_penalty", "seed", "logprobs",
    "top_logprobs", "store", "parallel_tool_calls",
})
_HANDLED_CONTENT_PART_KEYS = frozenset({"type", "text"})
_HANDLED_UPSTREAM_MSG_KEYS = frozenset({
    "role", "content", "refusal", "reasoning_content",
    "audio", "tool_calls", "function_call",
})

_STATE = {"in": None, "out": None}


def set_scanners(input_scanners, output_scanners):
    """Inject scanner instances directly (used by tests to avoid the ML load)."""
    _STATE["in"] = input_scanners
    _STATE["out"] = output_scanners


def load_scanners():
    """Build the configured scanner sets (pulls in llm-guard). Idempotent.

    FAIL CLOSED: refuses to start with an empty scanner set unless output
    inspection was explicitly disabled.
    """
    if _STATE["in"] is not None and _STATE["out"] is not None:
        return
    if not INPUT_SCANNERS:
        raise ScanConfigError("INPUT_SCANNERS is empty; refusing to start an allow-all firewall")
    if not OUTPUT_SCANNERS and not ALLOW_EMPTY_OUTPUT_SCANNERS:
        raise ScanConfigError(
            "OUTPUT_SCANNERS is empty; set ALLOW_EMPTY_OUTPUT_SCANNERS=true "
            "to explicitly disable output inspection"
        )
    in_scanners, vault = build_input_scanners(INPUT_SCANNERS)
    _STATE["in"] = in_scanners
    _STATE["out"] = build_output_scanners(OUTPUT_SCANNERS, vault)


@asynccontextmanager
async def lifespan(_app):
    load_scanners()
    yield


app = FastAPI(title="llm-security-gates: llm-guard proxy", lifespan=lifespan)


def _refusal(reason, detail):
    body = {
        "id": "guard-block", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "content_filter",
                     "message": {"role": "assistant",
                                 "content": "[llm-security-gates] request blocked: " + reason}}],
        "guard": detail,
    }
    status = 200 if BLOCK_MODE == "refuse" else 403
    return JSONResponse(body, status_code=status)


def _message_text(content):
    """Extract scannable text from a message's content (str or parts list).

    OpenAI content may be a string or a list of parts. We concatenate every
    text part. Non-text parts (e.g. image_url) carry no scanner-readable text
    and are noted so a reviewer can see they were present but unscanned.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    out.append(part["text"])
                elif part.get("type") and part.get("type") != "text":
                    out.append(f"[non-text part: {part.get('type')}]")
                extra_part = {
                    k: v for k, v in part.items()
                    if k not in _HANDLED_CONTENT_PART_KEYS
                    or (k == "text" and not isinstance(v, str))
                }
                if extra_part:
                    out.append(_serialize_for_scan(extra_part))
            elif isinstance(part, str):
                out.append(part)
            else:
                out.append(_serialize_for_scan(part))
        return "\n".join(out)
    # Unknown shape: stringify so it is scanned rather than silently forwarded.
    return str(content)


def _last_user(messages):
    """Return the content text of the last user message, or '' (pure)."""
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return _message_text(m.get("content"))
    return ""


def collect_scan_text(messages):
    """Concatenate text from EVERY message in the request (pure).

    A reverse proxy re-receives the whole conversation from the client each
    turn, so every message -- including any `assistant`-role message the client
    supplies -- is attacker-controlled and must be scanned. Scanning only the
    last user message (or only non-assistant roles) let a caller hide an
    injection elsewhere in the payload and finish with benign text.
    """
    if messages is None:
        return ""
    if not isinstance(messages, list):
        return _serialize_for_scan(messages)
    parts = []
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role")
            if role is not None and not (isinstance(role, str) and role in _ALLOWED_MESSAGE_ROLES):
                parts.append(f"role: {_serialize_for_scan(role)}")
            for text_key in ("content", "refusal", "reasoning_content", "name"):
                val = _message_text(m.get(text_key))
                if val:
                    parts.append(val)
            for struct_key in ("tool_calls", "function_call", "audio"):
                struct_val = m.get(struct_key)
                if struct_val:
                    parts.append(_serialize_for_scan(struct_val))
            _append_unlisted_keys(m, _HANDLED_MESSAGE_KEYS, parts)
        else:
            parts.append(_serialize_for_scan(m))
    return "\n".join(p for p in parts if p)


_MAX_SCAN_DEPTH = 32
_MAX_SCAN_NODES = 4096
_MAX_SCAN_CHARS = 512_000


class _ScanDepthError(ValueError):
    pass


class _BodyTooLargeError(Exception):
    pass


class _UpstreamTooLargeError(Exception):
    pass


def _consume_budget(budget, chars: int = 0) -> None:
    budget[0] += 1
    budget[1] += chars
    if budget[0] > _MAX_SCAN_NODES or budget[1] > _MAX_SCAN_CHARS:
        raise _ScanDepthError("payload exceeds scan complexity limit")


def _append_unlisted_keys(obj, handled, parts):
    for extra_key in sorted(obj, key=str):
        if extra_key in handled:
            continue
        extra_val = obj[extra_key]
        if extra_val is not None:
            parts.append(f"{extra_key}: {_serialize_for_scan(extra_val)}")


def _append_unlisted_top_keys(payload, parts):
    for extra_key in sorted(payload, key=str):
        if extra_key in _HANDLED_TOP_KEYS:
            continue
        extra_val = payload[extra_key]
        if extra_val is None:
            continue
        if extra_key in _SCALAR_ONLY_TOP_KEYS and isinstance(extra_val, (bool, int, float)):
            continue
        if (
            extra_key == "model"
            and isinstance(extra_val, str)
            and len(extra_val) <= 128
            and not any(ch.isspace() for ch in extra_val)
        ):
            continue
        parts.append(f"{extra_key}: {_serialize_for_scan(extra_val)}")


async def _read_bounded_json(request: Request):
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_BODY_BYTES:
                raise _BodyTooLargeError()
        except ValueError:
            pass
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > MAX_BODY_BYTES:
            raise _BodyTooLargeError()
    return json.loads(buf.decode("utf-8"))


async def _read_bounded_upstream(response) -> bytes:
    headers = getattr(response, "headers", None)
    content_length = headers.get("content-length") if headers else None
    if content_length is not None:
        try:
            if int(content_length) > MAX_RESPONSE_BYTES:
                raise _UpstreamTooLargeError()
        except ValueError:
            pass
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > MAX_RESPONSE_BYTES:
            raise _UpstreamTooLargeError()
    return bytes(buf)


def _extract_fragments(value, depth: int = 0, _budget=None) -> list[str]:
    if depth > _MAX_SCAN_DEPTH:
        raise _ScanDepthError("payload nesting exceeds scan limit")
    budget = [0, 0] if _budget is None else _budget
    _consume_budget(budget)
    if value is None:
        return []
    if isinstance(value, str):
        _consume_budget(budget, len(value))
        fragments = [value]
        stripped = value.lstrip()
        if stripped[:1] in ("{", "[", '"'):
            try:
                nested = json.loads(value)
            except RecursionError as exc:
                raise _ScanDepthError("payload nesting exceeds scan limit") from exc
            except (ValueError, TypeError):
                nested = None
            if nested is not None and nested != value:
                fragments.extend(_extract_fragments(nested, depth + 1, budget))
        return fragments
    if isinstance(value, dict):
        out: list[str] = []
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            k_str = str(k)
            _consume_budget(budget, len(k_str))
            out.append(k_str)
            out.extend(_extract_fragments(v, depth + 1, budget))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_extract_fragments(item, depth + 1, budget))
        return out
    scalar = str(value)
    _consume_budget(budget, len(scalar))
    return [scalar]


def _serialize_for_scan(value) -> str:
    fragments = _extract_fragments(value)
    try:
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise _ScanDepthError("payload cannot be serialized safely") from exc
    return encoded + "\n" + "\n".join(fragments) if fragments else encoded


@app.post("/v1/chat/completions")
async def chat(request: Request):
    try:
        payload = await _read_bounded_json(request)
    except _BodyTooLargeError:
        return JSONResponse({"error": "request body exceeds maximum size"}, status_code=413)
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
        return JSONResponse({"error": "invalid JSON object payload"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "invalid JSON object payload"}, status_code=400)
    if payload.get("stream"):
        return JSONResponse({"error": "streaming is not supported by this proxy"},
                            status_code=400)

    messages = payload.get("messages")
    if messages is not None and not isinstance(messages, list):
        return JSONResponse({"error": "messages must be a list"}, status_code=400)
    try:
        scan_parts = [collect_scan_text(messages)]
        for key in ("tools", "functions", "response_format"):
            definition = payload.get(key)
            if definition:
                scan_parts.append(_serialize_for_scan(definition))
        _append_unlisted_top_keys(payload, scan_parts)
    except _ScanDepthError:
        return JSONResponse({"error": "payload nesting exceeds scan limit"}, status_code=400)
    scan_text = "\n".join(p for p in scan_parts if p)

    gin = scan_input(scan_text, _STATE["in"])
    if gin["blocked"]:
        return _refusal("input policy", gin)

    headers = {"Content-Type": "application/json"}
    if BACKEND_API_KEY:
        headers["Authorization"] = "Bearer " + BACKEND_API_KEY
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client:
            async with client.stream(
                "POST",
                BACKEND_URL + "/chat/completions",
                json=payload,
                headers=headers,
            ) as r:
                status_code = r.status_code
                raw_resp = await _read_bounded_upstream(r)
    except _UpstreamTooLargeError:
        return JSONResponse({"error": "upstream response exceeds maximum size"}, status_code=502)
    except httpx.TimeoutException:
        return JSONResponse({"error": "upstream timeout"}, status_code=504)
    except httpx.RequestError:
        return JSONResponse({"error": "upstream connection failed"}, status_code=502)
    upstream_ms = round((time.perf_counter() - t0) * 1000, 1)
    if status_code != 200:
        err_text = raw_resp[:500].decode("utf-8", errors="replace")
        return JSONResponse({"error": "upstream", "status": status_code, "body": err_text},
                            status_code=502)
    try:
        data = json.loads(raw_resp.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
        return JSONResponse({"error": "invalid upstream JSON"}, status_code=502)
    if not isinstance(data, dict):
        return JSONResponse({"error": "invalid upstream JSON"}, status_code=502)

    reply_parts = []
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            try:
                for text_key in ("content", "refusal", "reasoning_content"):
                    text_val = _message_text(message.get(text_key))
                    if text_val:
                        reply_parts.append(text_val)
                for struct_key in ("audio", "tool_calls", "function_call"):
                    struct_val = message.get(struct_key)
                    if struct_val:
                        reply_parts.append(_serialize_for_scan(struct_val))
                _append_unlisted_keys(message, _HANDLED_UPSTREAM_MSG_KEYS, reply_parts)
            except _ScanDepthError:
                return JSONResponse(
                    {"error": "upstream response nesting exceeds scan limit"},
                    status_code=502,
                )
    reply = "\n".join(reply_parts)

    gout = scan_output_text(
        scan_text, reply, _STATE["out"],
        allow_empty_output_scanners=ALLOW_EMPTY_OUTPUT_SCANNERS,
    )
    if gout["blocked"]:
        return _refusal("output policy", gout)

    data["guard"] = {"input": gin, "output": gout, "upstream_ms": upstream_ms}
    return JSONResponse(data)


@app.get("/healthz")
def health():
    return {"ok": True, "input_scanners": INPUT_SCANNERS, "output_scanners": OUTPUT_SCANNERS,
            "backend": BACKEND_URL, "block_mode": BLOCK_MODE,
            "loaded": _STATE["in"] is not None}
