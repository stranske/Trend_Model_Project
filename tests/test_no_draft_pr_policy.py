import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_DRAFT_PR_PHRASE = re.compile(
    r"\bdraft(?:[-\s]+)(?:prs?|pull(?:[-\s]+)requests?)\b",
    re.IGNORECASE,
)
_DRAFT_PR_ACTION = re.compile(
    r"\b(?:bootstrap|convert|create|file|keep|leave|make|mark|open|publish|"
    r"set|start|submit|turn|use|work(?:ing)?)\b",
    re.IGNORECASE,
)
_DRAFT_PR_NORMATIVE = re.compile(
    r"\b(?:allowed|default|enabled|must|required|should)\b",
    re.IGNORECASE,
)
_DRAFT_PR_PROHIBITION = re.compile(
    r"\b(?:do\s+not|does\s+not|must\s+not|never|no|not|should\s+not|without)\b",
    re.IGNORECASE,
)
_DRAFT_PR_FORBIDDEN = re.compile(
    r"\b(?:disabled|forbidden|not\s+allowed|prohibited)\b",
    re.IGNORECASE,
)


def _workflow_job_block(workflow: str, job: str) -> str:
    """Return one top-level GitHub Actions job block for topology assertions."""

    match = re.search(
        rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    return match.group(0) if match else ""


def _has_affirmative_draft_instruction(text: str) -> bool:
    """Return whether current guidance tells an operator to use a draft PR."""

    for line in text.splitlines():
        for match in _DRAFT_PR_PHRASE.finditer(line):
            before = line[max(0, match.start() - 100) : match.start()]
            after = line[match.end() : match.end() + 60]
            if before.rstrip().lower().endswith("non-"):
                continue
            if _DRAFT_PR_PROHIBITION.search(before) or _DRAFT_PR_FORBIDDEN.search(after):
                continue
            if _DRAFT_PR_ACTION.search(before) or _DRAFT_PR_NORMATIVE.search(after):
                return True
    return False


@pytest.mark.parametrize(
    "text",
    (
        "Open a draft PR.",
        "Open draft PRs for both fixes.",
        "Create draft pull requests.",
        "Submit draft-pull-requests for review.",
        "Draft PRs are required.",
    ),
)
def test_affirmative_draft_instruction_detector_rejects_creation_guidance(text: str) -> None:
    assert _has_affirmative_draft_instruction(text)


@pytest.mark.parametrize(
    "text",
    (
        "Do not create a draft PR.",
        "Never open draft PRs.",
        "Use a non-draft PR.",
        "Draft pull requests are prohibited.",
        "The workflow has no draft-PR input.",
    ),
)
def test_affirmative_draft_instruction_detector_accepts_prohibitions(text: str) -> None:
    assert not _has_affirmative_draft_instruction(text)


def test_retired_local_bootstrap_surfaces_stay_removed() -> None:
    retired_paths = (
        ".github/actions/codex-bootstrap-lite/action.yml",
        "scripts/verify_codex_bootstrap.py",
        "tests/scripts/test_verify_codex_bootstrap_timestamps.py",
        "tools/simulate_codex_bootstrap.py",
        "tests/test_simulate_codex_bootstrap.py",
        "docs/agent_codex_troubleshooting.md",
        "docs/codex-simulation.md",
        "docs/codex_bootstrap_verification.md",
    )

    assert not [path for path in retired_paths if (ROOT / path).exists()]


def test_repo_instructions_require_ready_for_review_pull_requests() -> None:
    agents = (ROOT / "Agents.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    facts = (ROOT / "docs/ops/codex-bootstrap-facts.md").read_text(encoding="utf-8")

    assert "verify `isDraft=false` before handoff" in agents
    assert "Open a draft PR early" not in contributing
    assert "do not use draft state" in contributing
    assert "Automation-created pull requests are opened ready for review" in facts


def test_active_intake_has_no_draft_control() -> None:
    intake = (ROOT / ".github/workflows/agents-issue-intake.yml").read_text(encoding="utf-8")

    assert "bridge_draft_pr" not in intake
    assert "agent_pr_draft" not in intake


def _assert_issue_intake_permissive_label_filter(intake: str, registry_path: Path) -> None:
    """Verify intake accepts digit agent labels, rejects metadata, and skips registry lookup."""

    if "agentKeyFromLabel" in intake:
        assert ".github/scripts/agent_registry.js" in intake
        assert re.search(
            r"const\s*\{[^}]*\bagentKeyFromLabel\b[^}]*\}\s*=\s*require\(registryPath\)",
            intake,
        )
        assert "labels.map(agentKeyFromLabel).find(Boolean)" in intake

        registry = registry_path.read_text(encoding="utf-8")
        assert "function agentKeyFromLabel(label)" in registry
        assert "normalizeLabel(label).match(/^agents?:([a-z0-9-]+)$/)" in registry

        node = shutil.which("node")
        assert node is not None, "Node.js is required to verify agent_registry.js"
        probe = """
const { agentKeyFromLabel } = require(process.argv[1]);
process.stdout.write(JSON.stringify({
  codex: agentKeyFromLabel('agent:codex'),
  digits: agentKeyFromLabel('agent:provider-2'),
  plural_upper: agentKeyFromLabel('Agents:Model-4o'),
  formatted: agentKeyFromLabel('agents:formatted'),
  keepalive: agentKeyFromLabel('agents:keepalive'),
  auto: agentKeyFromLabel('agent:auto'),
  retry: agentKeyFromLabel('agent:retry'),
  unrelated: agentKeyFromLabel('bug'),
  invalid: agentKeyFromLabel('agent:bad_name'),
}));
"""
        proc = subprocess.run(
            [node, "-e", probe, str(registry_path.resolve())],
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(proc.stdout) == {
            "codex": "codex",
            "digits": "provider-2",
            "plural_upper": "model-4o",
            "formatted": "",
            "keepalive": "",
            "auto": "",
            "retry": "",
            "unrelated": "",
            "invalid": "",
        }
    else:
        assert "l.match(/^agents?:([a-z0-9-]+)$/i)" in intake
        assert "!metadataLabels.has(suffix)" in intake


def test_issue_intake_docs_match_permissive_label_filter() -> None:
    intake = (ROOT / ".github/workflows/agents-issue-intake.yml").read_text(encoding="utf-8")
    registry_path = ROOT / ".github/scripts/agent_registry.js"
    system_docs = (ROOT / "docs/ci/WORKFLOW_SYSTEM.md").read_text(encoding="utf-8")
    normalized_docs = " ".join(system_docs.split())

    # The shared intake accepts digits in provider names as well as letters and hyphens.
    _assert_issue_intake_permissive_label_filter(intake, registry_path)
    assert "does not validate the suffix against the local agent registry" in normalized_docs
    assert "registered `agent:*`" not in system_docs
    assert "registered agent labels" not in system_docs


def test_issue_intake_permissive_label_filter_supports_delegated_registry_helper(
    tmp_path: Path,
) -> None:
    synced_intake = """
          sparse-checkout: |
            .github/scripts/agent_registry.js
          script: |
            const registryPath = './.github/scripts/agent_registry.js';
            if (eventName === 'issues') {
              const { agentKeyFromLabel, findIntakeHoldLabels } = require(registryPath);
              const agentKey = labels.map(agentKeyFromLabel).find(Boolean);
            }
    """
    synced_registry = """
'use strict';

function normalizeLabel(label) {
  if (!label) return '';
  if (typeof label === 'string') return label.trim().toLowerCase();
  if (typeof label === 'object' && typeof label.name === 'string') {
    return label.name.trim().toLowerCase();
  }
  return '';
}

const NON_AGENT_LABEL_SUFFIXES = new Set([
  'auto', 'needs-attention', 'rate-limited', 'retry',
  'keepalive', 'formatted', 'optimize', 'allow-change',
]);

function agentKeyFromLabel(label) {
  const match = normalizeLabel(label).match(/^agents?:([a-z0-9-]+)$/);
  if (!match || NON_AGENT_LABEL_SUFFIXES.has(match[1])) {
    return '';
  }
  return match[1];
}

module.exports = { agentKeyFromLabel };
"""
    registry_file = tmp_path / "agent_registry.js"
    registry_file.write_text(synced_registry, encoding="utf-8")

    _assert_issue_intake_permissive_label_filter(synced_intake, registry_file)

    registry_no_digits = tmp_path / "agent_registry_no_digits.js"
    registry_no_digits.write_text(
        synced_registry.replace("[a-z0-9-]+", "[a-z-]+"),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError):
        _assert_issue_intake_permissive_label_filter(synced_intake, registry_no_digits)

    registry_inverted_metadata = tmp_path / "agent_registry_inverted_metadata.js"
    registry_inverted_metadata.write_text(
        synced_registry.replace(
            "NON_AGENT_LABEL_SUFFIXES.has(match[1])",
            "!NON_AGENT_LABEL_SUFFIXES.has(match[1])",
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError):
        _assert_issue_intake_permissive_label_filter(synced_intake, registry_inverted_metadata)

    with pytest.raises(AssertionError):
        _assert_issue_intake_permissive_label_filter(
            synced_intake.replace("labels.map(agentKeyFromLabel).find(Boolean)", "''"),
            registry_file,
        )


def test_documented_agent_entrypoints_match_workflow_topology() -> None:
    workflows = ROOT / ".github" / "workflows"
    verifier_name = "agents-verify-to-new-pr.yml"
    verifier = (workflows / verifier_name).read_text(encoding="utf-8")
    retired = {
        "agents-auto-pilot.yml",
        "agents-71-codex-belt-dispatcher.yml",
        "agents-72-codex-belt-worker-dispatch.yml",
        "agents-72-codex-belt-worker.yml",
        "agents-73-codex-belt-conveyor.yml",
    }
    quick_start = (workflows / "README.md").read_text(encoding="utf-8")
    primary_table = quick_start.split("## Primary Entry Points", maxsplit=1)[1].split(
        "The old consumer orchestrator", maxsplit=1
    )[0]
    assert "shared opener and closer" in primary_table.lower()
    assert verifier_name in primary_table
    policy = (ROOT / "docs/AGENTS_POLICY.md").read_text(encoding="utf-8")
    assert f"`.github/workflows/{verifier_name}`" in policy
    assert all(name not in primary_table and name not in policy for name in retired)

    # Docs and the signed workflow delivery land in separate PRs. The installed
    # verifier determines which complete set of executable files belongs here.
    installed = {name for name in retired if (workflows / name).is_file()}
    if "workflow_id: 'agents-auto-pilot.yml'" in verifier:
        assert installed == retired
    else:
        assert ".rest.issues.create(" in verifier
        assert "labels: ['follow-up']" in verifier
        assert not installed


def test_current_operator_instructions_do_not_restore_retired_orchestrator() -> None:
    operator_docs = (
        "Agents.md",
        "CONTRIBUTING.md",
        "WORKFLOW_USER_GUIDE.md",
        ".github/workflows/README.md",
        "docs/AGENTS_POLICY.md",
        "docs/CI_SYSTEM_GUIDE.md",
        "docs/ci/AGENTS_POLICY.md",
        "docs/WORKFLOW_GUIDE.md",
        "docs/ci/WORKFLOWS.md",
        "docs/ci/WORKFLOW_SYSTEM.md",
        "docs/ci/ISSUE_FORMAT_GUIDE.md",
        "docs/ops/codex-bootstrap-facts.md",
        "docs/ops/template-setup.md",
        "docs/agent-automation.md",
        "docs/workflow-chatgpt-issue-sync.md",
        "docs/LABELS.md",
        "docs/prompts/library.md",
        "docs/ci_reuse.md",
        "docs/SETUP_CHECKLIST.md",
        "docs/keepalive/GoalsAndPlumbing.md",
        "docs/keepalive/Observability_Contract.md",
        "NEXT_STEPS_MONITORING.md",
        ".github/workflows/agents-verify-to-new-pr.yml",
    )

    retired_tokens = (
        "agents-70-orchestrator.yml",
        "reusable-16-agents.yml",
        "agents-63-issue-intake.yml",
        "bridge_draft_pr",
        "agent_pr_draft",
        "draft_pr",
        "agents-63",
        "Agents 63",
        "agents-pr-meta.yml",
        "agents-orchestrator.yml",
        "agents-moderate-connector.yml",
        "agents-keepalive-branch-sync.yml",
        "agents-keepalive-dispatch-handler.yml",
        "agents-debug-issue-event.yml",
        "PR Meta",
        "pr_meta_comment",
        "allow_replay",
        "raw.githubusercontent.com/stranske/Workflows/v1",
        "@v1",
        "agents-keepalive-loop.yml",
        "agents-pr-meta-v4.yml",
    )
    stale = []
    for relative in operator_docs:
        text = (ROOT / relative).read_text(encoding="utf-8")
        matches = [token for token in retired_tokens if token in text]
        if _has_affirmative_draft_instruction(text):
            matches.append("affirmative draft-PR instruction")
        if matches:
            stale.append((relative, matches))

    assert not stale, f"retired consumer automation remains in: {stale}"


def test_operator_docs_match_gate_followup_runner_and_retry_topology() -> None:
    workflow = (ROOT / ".github/workflows/agents-81-gate-followups.yml").read_text(encoding="utf-8")
    labels = (ROOT / "docs/LABELS.md").read_text(encoding="utf-8")
    monitoring = (ROOT / "NEXT_STEPS_MONITORING.md").read_text(encoding="utf-8")
    keepalive_contracts = (
        ROOT / "docs/keepalive/GoalsAndPlumbing.md",
        ROOT / "docs/keepalive/Observability_Contract.md",
    )

    assert "reusable-codex-run.yml@main" in workflow
    assert "reusable-claude-run.yml@main" in workflow
    # LABELS.md is published independently of the generated workflow delivery.
    # During that short staging window, prove both the documented destination
    # and the currently unavailable job; once delivery lands, require its
    # reusable-workflow binding instead of silently accepting a label name.
    staged_runners = (
        ("agent:cursor", "run-cursor", "reusable-cursor-run.yml@main"),
        ("agent:gemini", "run-gemini", "reusable-gemini-run.yml@main"),
    )
    for label, job, reusable in staged_runners:
        assert label in labels
        assert job in labels
        job_block = _workflow_job_block(workflow, job)
        if job_block:
            assert reusable in job_block
        else:
            assert f"{job}:" not in workflow

    assert "INPUT_FORCE_RETRY" in workflow
    assert "github.event.inputs.force_retry" in workflow
    assert "applying it alone does not set" in monitoring
    assert "-f force_retry=true" in monitoring
    for contract in keepalive_contracts:
        text = contract.read_text(encoding="utf-8")
        assert "agents-80-pr-event-hub.yml" in text, contract
        assert "agents-81-gate-followups.yml" in text, contract
        assert "agents-keepalive-sweep.yml" in text, contract

    retired_dispatch_targets = (
        "agents-keepalive-loop.yml",
        "agents-pr-meta-v4.yml",
    )
    stale_workflows = []
    for path in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
        text = path.read_text(encoding="utf-8")
        matches = [token for token in retired_dispatch_targets if token in text]
        if matches:
            stale_workflows.append((path.relative_to(ROOT).as_posix(), matches))

    assert not stale_workflows, f"retired dispatch targets remain in: {stale_workflows}"

    checklist = (ROOT / "docs/SETUP_CHECKLIST.md").read_text(encoding="utf-8")
    assert "Keepalive Sweep re-enters the Agents 81 evaluation" in checklist
    assert checklist.count("both `agent:codex` and `agents:keepalive` labels") == 2

    codeowners = (ROOT / ".github/CODEOWNERS").read_text(encoding="utf-8")
    assert "agents-70-orchestrator.yml" not in codeowners
    assert "/.github/workflows/agents-issue-intake.yml" in codeowners
