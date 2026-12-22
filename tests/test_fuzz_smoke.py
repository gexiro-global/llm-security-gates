"""Deterministic smoke tests for the proxy fuzz harness."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import random

FUZZ_PATH = pathlib.Path(__file__).resolve().parent.parent / "fuzz" / "fuzz_proxy_extract.py"
SPEC = importlib.util.spec_from_file_location("fuzz_proxy_extract", FUZZ_PATH)
assert SPEC is not None and SPEC.loader is not None
fuzz_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fuzz_mod)


def test_fuzz_proxy_extract_corner_cases():
    deep = "x"
    for _ in range(40):
        deep = {"a": deep}
    corpus = [
        b"",
        b"\x00\xff\xfe\xfd",
        b'[{"role": "user", "thinking": "INJECT", "content": null}]',
        b'{"messages": [{"role": "assistant", "annotations": [{"k": "v"}]}]}',
        json.dumps(deep).encode("utf-8"),
        b'{"nested": "\\"{}\\"\\n\\u0049"}',
    ]
    for sample in corpus:
        fuzz_mod.fuzz_one_input(sample)


def test_fuzz_proxy_extract_seeded_corpus():
    rng = random.Random(20261222)
    for _ in range(200):
        size = rng.randint(0, 256)
        payload = bytes(rng.randrange(256) for _ in range(size))
        fuzz_mod.fuzz_one_input(payload)
