#!/usr/bin/env python3
"""Write run.json and manifest.json for an interop reference run folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO = "stranske/Trend_Model_Project"
TOOL = "trend-fact-set-metrics"
GITHUB_ISSUE = "stranske/Trend_Model_Project#6342"
MEDIA_TYPE = "application/json"
# (artifact_id, run-folder-relative path, manifest kind)
ARTIFACTS = (
    ("facts-set", "facts.json", "tracked_variables"),
    ("metrics", "metrics.json", "report"),
    ("returns-input", "inputs/returns-facts.json", "data"),
)


FALLBACK_VERSION = "0.0.0"


def _tool_version() -> tuple[str, list[dict]]:
    """Return the installed trend-model version and any warnings about how it was found."""
    try:
        return metadata.version("trend-model"), []
    except metadata.PackageNotFoundError:
        message = (
            "trend-model package metadata not found; "
            f"tool_version recorded as {FALLBACK_VERSION}"
        )
        print(f"warning: {message}", file=sys.stderr)
        warning = {"code": "tool-version-unknown", "severity": "warning", "message": message}
        return FALLBACK_VERSION, [warning]


def _artifact_entry(run_dir: Path, artifact_id: str, rel_path: str, kind: str) -> dict:
    data = (run_dir / rel_path).read_bytes()
    return {
        "artifact_id": artifact_id,
        "name": Path(rel_path).name,
        "kind": kind,
        "path": rel_path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "media_type": MEDIA_TYPE,
    }


def _wall_ms(value: str) -> float:
    """Parse --wall-ms, rejecting values that are not finite and nonnegative."""
    try:
        wall_ms = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if not math.isfinite(wall_ms) or wall_ms < 0:
        raise argparse.ArgumentTypeError(f"must be finite and nonnegative: {value!r}")
    return wall_ms


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Reference run folder holding facts.json.")
    parser.add_argument(
        "--wall-ms",
        type=_wall_ms,
        default=None,
        help="Measured wall time of the metrics computation in milliseconds.",
    )
    args = parser.parse_args(argv)
    run_dir: Path = args.run_dir

    missing = [rel for _, rel, _ in ARTIFACTS if not (run_dir / rel).is_file()]
    if missing:
        print(f"missing reference run files: {', '.join(missing)}", file=sys.stderr)
        return 2

    run_id = "sha256:" + hashlib.sha256((run_dir / "facts.json").read_bytes()).hexdigest()
    recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tool_version, warnings = _tool_version()
    if args.wall_ms is None:
        message = "wall time not measured (--wall-ms not given); latency.wall_ms recorded as 0"
        print(f"warning: {message}", file=sys.stderr)
        warnings.append({"code": "latency-unmeasured", "severity": "warning", "message": message})

    run = {
        "schema_version": "run-contract/v1",
        "repo": REPO,
        "tool": TOOL,
        "run_id": run_id,
        "status": "success",
        "github_issue": GITHUB_ISSUE,
        "actor": {
            "kind": "ci",
            "id": "reference-run",
            "intent": "interop self-check reference run",
        },
        "inputs": {"validated": True, "refs": [], "summary": {}},
        "outputs": {
            "artifact_ids": [artifact_id for artifact_id, _, _ in ARTIFACTS],
            "manifest_ref": "artifact:manifest.json",
        },
        "provenance": {
            "tool_version": tool_version,
            "git_sha": None,
            "python_version": platform.python_version(),
            "platform": sys.platform,
        },
        # Local numpy computation: no model calls, so no tokens and no billable cost.
        "cost": {"usd": None, "input_tokens": 0, "output_tokens": 0},
        "latency": {"wall_ms": args.wall_ms if args.wall_ms is not None else 0},
        "warnings": warnings,
        "evidence_refs": [],
        "identity_refs": [],
        "recorded_at": recorded_at,
    }
    manifest = {
        "schema_version": "artifact-manifest/v1",
        "run_id": run_id,
        "tool": TOOL,
        "git_sha": None,
        "created_at": recorded_at,
        "artifacts": [_artifact_entry(run_dir, *artifact) for artifact in ARTIFACTS],
    }
    _write_json(run_dir / "run.json", run)
    _write_json(run_dir / "manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
