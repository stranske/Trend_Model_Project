#!/usr/bin/env python3
"""Write run.json and manifest.json for an interop reference run folder."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def _tool_version() -> str:
    try:
        return metadata.version("trend-model")
    except metadata.PackageNotFoundError:
        return "0.0.0"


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


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Reference run folder holding facts.json.")
    args = parser.parse_args(argv)
    run_dir: Path = args.run_dir

    missing = [rel for _, rel, _ in ARTIFACTS if not (run_dir / rel).is_file()]
    if missing:
        print(f"missing reference run files: {', '.join(missing)}", file=sys.stderr)
        return 2

    run_id = "sha256:" + hashlib.sha256((run_dir / "facts.json").read_bytes()).hexdigest()
    recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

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
            "tool_version": _tool_version(),
            "git_sha": None,
            "python_version": platform.python_version(),
            "platform": sys.platform,
        },
        "warnings": [],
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
