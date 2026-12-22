"""Fuzzing harness for the runtime firewall proxy payload extractors."""

from __future__ import annotations

import json
import sys

from llm_security_gates.llmguard_proxy import (
    _ScanDepthError,
    _extract_fragments,
    _serialize_for_scan,
    collect_scan_text,
)


def fuzz_one_input(data: bytes) -> None:
    """Exercise fragment extraction and message scanning against arbitrary bytes."""
    text = data.decode("utf-8", errors="replace")
    try:
        _extract_fragments(text)
    except _ScanDepthError:
        pass

    try:
        parsed = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return

    try:
        _extract_fragments(parsed)
        _serialize_for_scan(parsed)
        if isinstance(parsed, list):
            collect_scan_text(parsed)
        elif isinstance(parsed, dict) and isinstance(parsed.get("messages"), list):
            collect_scan_text(parsed["messages"])
    except _ScanDepthError:
        pass


def main() -> None:  # pragma: no cover
    import atheris

    atheris.Setup(sys.argv, fuzz_one_input)
    atheris.Fuzz()


if __name__ == "__main__":  # pragma: no cover
    main()
