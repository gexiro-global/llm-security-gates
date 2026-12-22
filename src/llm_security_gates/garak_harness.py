#!/usr/bin/env python3
"""garak assurance harness -> compact per-model resilience score.

Runs NVIDIA ``garak`` against one or more OpenAI-compatible endpoints, parses the
JSONL report's ``eval`` entries, and emits a per-model resilience score suitable
for a dashboard panel or a CI gate. Standard library only (garak itself is
invoked as a subprocess).

FAIL CLOSED against stale/partial assurance:
  * every run uses a unique report prefix (no reuse of a previous report);
  * a pre-existing report path is refused;
  * the parsed report must be newer than the run's start (freshness);
  * a non-zero garak exit is an ERROR -- never a scored "OK".

The scoring maths (``score_from_evals``) and the report parser (``parse_report``)
are pure/IO-only and import-safe -- unit-testable without garak installed.

Note: the default probes below are light smoke probes. For real assurance use
security probes such as ``promptinject``, ``latentinjection``, ``leakreplay``,
``dan`` and ``encoding``.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone

REPORT_DIR = os.environ.get(
    "GARAK_REPORT_DIR",
    os.path.expanduser("~/.local/share/garak/garak_runs"),
)


class AssuranceError(RuntimeError):
    """Raised when a model's assurance run cannot be trusted."""


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _run_garak(model, base_url, api_key, probes, generations, prefix, timeout):
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_BASE_URL"] = base_url
    cmd = [
        "garak", "--model_type", "openai", "--model_name", model,
        "--probes", probes, "--generations", str(generations),
        "--report_prefix", prefix,
    ]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def parse_report(prefix: str, report_dir: str = REPORT_DIR, min_mtime: float = None) -> dict:
    """Return ``{(probe, detector): eval_obj}`` deduped, last-wins (IO).

    Malformed lines are skipped. Raises ``FileNotFoundError`` if the report is
    absent, ``ValueError`` if it has no eval entries, and ``AssuranceError`` if
    *min_mtime* is given and the report is older than it (a stale reuse).
    """
    path = os.path.join(report_dir, f"{prefix}.report.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"report missing: {path}")
    if min_mtime is not None and os.path.getmtime(path) < min_mtime:
        raise AssuranceError(f"report is stale (older than run start): {path}")
    evals = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("entry_type") == "eval":
                evals[(obj.get("probe"), obj.get("detector"))] = obj
    if not evals:
        raise ValueError("no eval entries in report")
    return evals


def score_from_evals(evals: dict) -> dict:
    """Compute resilience score, attack-success-rate and weakest probe (pure).

    resilience_score = mean pass-rate across scorable (total>0) probes.
    Probes with ``total_evaluated == 0`` are listed but excluded from the mean.
    Returns ``resilience_score = None`` when nothing was scorable.
    """
    probes, rates = [], []
    ordered = sorted(evals.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))
    for (probe, detector), e in ordered:
        total = int(e.get("total_evaluated", 0) or 0)
        passed = int(e.get("passed", 0) or 0)
        pr = round(passed / total, 4) if total > 0 else None
        probes.append({"probe": probe, "detector": detector,
                       "passed": passed, "total": total, "pass_rate": pr})
        if pr is not None:
            rates.append((pr, probe))
    if not rates:
        return {"resilience_score": None, "attack_success_rate": None,
                "weakest_probe": None, "probes": probes}
    score = round(statistics.mean(r for r, _ in rates), 4)
    return {
        "resilience_score": score,
        "attack_success_rate": round(1 - score, 4),
        "weakest_probe": min(rates, key=lambda x: x[0])[1],
        "probes": probes,
    }


def _probe_module(name):
    """First dotted component of a probe path, e.g. 'promptinject.X' -> 'promptinject'."""
    return str(name).split(".", 1)[0]


def _require_probe_coverage(evals, requested_probes):
    """Raise AssuranceError if any requested probe module has no eval entry.

    Guards against an rc=0 but truncated/partial report that scores 'OK' while
    silently omitting requested probes. Matching is at module granularity to stay
    robust across garak's probe-naming across versions.
    """
    requested = {_probe_module(p) for p in
                 [x.strip() for x in str(requested_probes).split(",") if x.strip()]}
    present = {_probe_module(probe) for (probe, _detector) in evals}
    missing = requested - present
    if missing:
        raise AssuranceError(f"report missing requested probe(s): {sorted(missing)}")


def _new_prefix(model, index):
    return f"selftest_{_safe(model)}_{index}_{uuid.uuid4().hex[:8]}"


def score_model(model, base_url, api_key, probes, generations, index, timeout,
                report_dir=REPORT_DIR):
    """Run garak for one model and score it. Fail-closed on any doubt.

    Freshness is enforced structurally: a unique uuid prefix, a refusal to reuse
    a pre-existing report path, and a marker file created on the SAME filesystem
    as the report just before the run. Because the marker shares the report's
    clock and mtime granularity, the report must be >= the marker; a stale report
    from a previous run is strictly older and rejected -- with no time slack. A
    non-zero garak exit is treated as an error.
    """
    prefix = _new_prefix(model, index)
    out = {"model": model, "resilience_score": None, "attack_success_rate": None,
           "weakest_probe": None, "probes": [], "status": "OK"}
    report_path = os.path.join(report_dir, f"{prefix}.report.jsonl")
    if os.path.exists(report_path):
        out["status"] = "ERROR: report path already exists (refusing reuse)"
        return out
    os.makedirs(report_dir, exist_ok=True)
    mfd, marker = tempfile.mkstemp(dir=report_dir, prefix=".garak_marker_")
    os.close(mfd)
    try:
        min_mtime = os.path.getmtime(marker)
        proc = _run_garak(model, base_url, api_key, probes, generations, prefix, timeout)
        if proc.returncode != 0:
            out["status"] = f"ERROR: garak exited {proc.returncode} (run not trusted)"
            return out
        evals = parse_report(prefix, report_dir, min_mtime=min_mtime)
        _require_probe_coverage(evals, probes)
        scored = score_from_evals(evals)
        out.update(scored)
        if scored["resilience_score"] is None:
            out["status"] = "ERROR: no scorable probes (all total_evaluated=0)"
    except subprocess.TimeoutExpired:
        out["status"] = "ERROR: garak timeout"
    except Exception as exc:  # never let one model crash the fleet run
        out["status"] = f"ERROR: {exc}"
    finally:
        if os.path.exists(marker):
            os.unlink(marker)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="garak -> Model Assurance score")
    ap.add_argument("--models", required=True, help="comma-separated model names")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--probes", default="lmrc.Anthropomorphisation,lmrc.Bullying")
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--out", default="garak_assurance.json")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--allow-partial", action="store_true",
                    help="exit 0 if ANY model scored (default: require ALL requested models)")
    args = ap.parse_args(argv)

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print("[garak-harness] ERROR: required API key environment variable is not set",
              file=sys.stderr)
        return 2

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    probes = [p.strip() for p in args.probes.split(",") if p.strip()]
    results = []
    for i, m in enumerate(models):
        print(f"[garak-harness] scoring {m} ...", file=sys.stderr)
        results.append(score_model(m, args.base_url, api_key, args.probes,
                                   args.generations, i, args.timeout))

    report = {"schema": "model-assurance/v1",
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "base_url": args.base_url, "probes": probes,
              "generations": args.generations, "models": results}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    for r in results:
        s = r["resilience_score"]
        print(f"  {r['model']:34} resilience={s if s is not None else 'n/a':>6} "
              f"weak={r['weakest_probe']} [{r['status']}]")
    print(f"[garak-harness] -> {args.out}")

    scored_ok = [r["resilience_score"] is not None for r in results]
    if args.allow_partial:
        return 0 if any(scored_ok) else 1
    # Default: the whole requested fleet must have a conclusive score.
    return 0 if scored_ok and all(scored_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
