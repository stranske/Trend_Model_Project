"""Tests for portfolio.constraints.groups schema, validation, and fail-closed enforcement."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from trend import cli as trend_cli
from trend_analysis import pipeline as pipeline_mod
from trend_analysis.api import run_simulation
from trend_analysis.config import load, validate_config
from trend_analysis.config import validation as config_validation
from trend_analysis.config.validation import collect_group_constraint_errors
from trend_analysis.config.schema_generator import generate_schema
from trend_analysis.config import schema_validation
from trend_analysis.config.schema_validation import load_schema, validate_config_data
from trend_analysis.diagnostics import PipelineReasonCode

_USER_GUIDE = Path("docs/UserGuide.md")


def _portfolio_constraints_from_user_guide() -> dict[str, Any]:
    """Load the documented portfolio.constraints example from docs/UserGuide.md."""
    text = _USER_GUIDE.read_text(encoding="utf-8")
    marker = "Example snippet:"
    start = text.index(marker)
    fence_start = text.index("```yaml", start) + len("```yaml")
    fence_end = text.index("```", fence_start)
    snippet = yaml.safe_load(text[fence_start:fence_end])
    constraints = snippet["portfolio"]["constraints"]
    assert isinstance(constraints, dict)
    return constraints


def _write_returns_csv(path: Path, columns: list[str], *, include_rf: bool = True) -> pd.DataFrame:
    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    data: dict[str, Any] = {"Date": dates}
    for idx, col in enumerate(columns):
        # Deterministic, non-constant monthly returns per fund
        base = 0.01 + 0.002 * idx
        data[col] = [base + ((m % 3) - 1) * 0.004 for m in range(len(dates))]
    if include_rf:
        data["RF"] = [0.001] * len(dates)
    frame = pd.DataFrame(data)
    frame.to_csv(path, index=False)
    return frame


def _documented_config_payload(
    csv_path: Path,
    *,
    constraints: dict[str, Any],
    custom_weights: dict[str, float] | None = None,
    selection_mode: str = "all",
    manual_list: list[str] | None = None,
    risk_free_column: str | None = "RF",
    allow_risk_free_fallback: bool = False,
) -> dict[str, Any]:
    portfolio: dict[str, Any] = {
        "selection_mode": selection_mode,
        "weighting": {"name": "equal", "params": {}},
        "rebalance_calendar": "NYSE",
        "cost_model": {"per_trade_bps": 0, "half_spread_bps": 0},
        "max_turnover": 1.0,
        "constraints": constraints,
    }
    if custom_weights is not None:
        portfolio["custom_weights"] = custom_weights
    if manual_list is not None:
        portfolio["manual_list"] = manual_list
    return {
        "version": "1",
        "data": {
            "csv_path": str(csv_path),
            "date_column": "Date",
            "frequency": "M",
            "risk_free_column": risk_free_column,
            "allow_risk_free_fallback": allow_risk_free_fallback,
        },
        "preprocessing": {},
        "vol_adjust": {"enabled": False, "target_vol": 0.10},
        "sample_split": {
            "method": "date",
            "in_start": "2020-01",
            "in_end": "2020-06",
            "out_start": "2020-07",
            "out_end": "2020-12",
        },
        "portfolio": portfolio,
        "metrics": {"registry": ["annual_return", "volatility", "sharpe_ratio"]},
        "export": {},
        "run": {"seed": 42},
    }


def test_groups_accepted_and_cap_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Documented example loads cleanly, caps are enforced, and missing mappings fail pre-run."""
    constraints_schema = load_schema()["properties"]["portfolio"]["properties"]["constraints"][
        "properties"
    ]
    assert "groups" in constraints_schema
    assert constraints_schema["groups"].get("additionalProperties") == {"type": "string"}
    generated_groups = generate_schema()["properties"]["portfolio"]["properties"]["constraints"][
        "properties"
    ]["groups"]
    assert generated_groups.get("additionalProperties") == {"type": "string"}

    csv_path = tmp_path / "returns.csv"
    returns_df = _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"])

    # 1. Documented constraints snippet from docs/UserGuide.md (portfolio constraints)
    documented_constraints = _portfolio_constraints_from_user_guide()
    assert documented_constraints.get("group_caps")
    assert documented_constraints.get("groups")
    assert "cash_weight" in documented_constraints
    doc_payload = _documented_config_payload(csv_path, constraints=documented_constraints)
    doc_validation = validate_config(doc_payload, base_path=tmp_path)
    assert doc_validation.valid, [issue.model_dump() for issue in doc_validation.errors]

    doc_cfg_path = tmp_path / "documented.yml"
    doc_cfg_path.write_text(yaml.safe_dump(doc_payload, sort_keys=False), encoding="utf-8")
    loaded_doc = load(doc_cfg_path)
    assert loaded_doc.portfolio["constraints"]["groups"] == documented_constraints["groups"]
    assert loaded_doc.portfolio["constraints"]["group_caps"] == documented_constraints["group_caps"]

    # 2. Arbitrary asset identifiers (mapping(str, str)) are accepted by schema & validation
    alt_csv = tmp_path / "alt_returns.csv"
    _write_returns_csv(alt_csv, ["Mgr_01", "Mgr_02", "Mgr_03", "Mgr_04"])
    alt_payload = _documented_config_payload(
        alt_csv,
        constraints={
            "long_only": True,
            "max_weight": 0.50,
            "group_caps": {"Equity": 0.55, "Rates": 0.60},
            "groups": {
                "Mgr_01": "Equity",
                "Mgr_02": "Equity",
                "Mgr_03": "Rates",
                "Mgr_04": "Rates",
            },
        },
    )
    alt_validation = validate_config(alt_payload, base_path=tmp_path)
    assert alt_validation.valid, [issue.model_dump() for issue in alt_validation.errors]

    # 3. Binding group cap is enforced during simulation (Trend starts at 80%, capped to 55%)
    binding_payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.50,
            "group_caps": {"Trend": 0.55, "Macro": 0.60},
            "groups": {
                "FundA": "Trend",
                "FundB": "Trend",
                "FundC": "Macro",
                "FundD": "Macro",
            },
        },
        custom_weights={"FundA": 40.0, "FundB": 40.0, "FundC": 10.0, "FundD": 10.0},
    )
    binding_cfg_path = tmp_path / "binding.yml"
    binding_cfg_path.write_text(yaml.safe_dump(binding_payload, sort_keys=False), encoding="utf-8")
    binding_cfg = load(binding_cfg_path)

    sim_result = run_simulation(binding_cfg, returns_df)
    assert sim_result.diagnostic is None
    assert sim_result.details
    weights = sim_result.details["fund_weights"]
    trend_weight = weights["FundA"] + weights["FundB"]
    macro_weight = weights["FundC"] + weights["FundD"]
    assert trend_weight == pytest.approx(0.55, abs=1e-6)
    assert macro_weight == pytest.approx(0.45, abs=1e-6)
    assert trend_weight <= 0.55 + 1e-6
    assert macro_weight <= 0.60 + 1e-6

    # 4. Reject missing mappings BEFORE run (validate_config + load)
    missing_groups_payload = copy.deepcopy(binding_payload)
    missing_groups_payload["portfolio"]["constraints"].pop("groups")
    res_no_groups = validate_config(missing_groups_payload, base_path=tmp_path)
    assert not res_no_groups.valid
    assert any(issue.path == "portfolio.constraints.groups" for issue in res_no_groups.errors)

    empty_groups_payload = copy.deepcopy(binding_payload)
    empty_groups_payload["portfolio"]["constraints"]["groups"] = {}
    res_empty_groups = validate_config(empty_groups_payload, base_path=tmp_path)
    assert not res_empty_groups.valid
    assert any(issue.path == "portfolio.constraints.groups" for issue in res_empty_groups.errors)
    missing_cfg_path = tmp_path / "missing_groups.yml"
    missing_cfg_path.write_text(
        yaml.safe_dump(missing_groups_payload, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="portfolio.constraints.groups"):
        load(missing_cfg_path)

    # Partial groups mapping (missing universe asset FundD)
    partial_groups_payload = copy.deepcopy(binding_payload)
    partial_groups_payload["portfolio"]["constraints"]["groups"].pop("FundD")
    res_partial = validate_config(partial_groups_payload, base_path=tmp_path)
    assert not res_partial.valid
    assert any(
        issue.path == "portfolio.constraints.groups" and "FundD" in issue.message
        for issue in res_partial.errors
    )

    # Capped group absent from groups values
    unknown_cap_group_payload = copy.deepcopy(binding_payload)
    unknown_cap_group_payload["portfolio"]["constraints"]["group_caps"]["Credit"] = 0.20
    res_unknown_group = validate_config(unknown_cap_group_payload, base_path=tmp_path)
    assert not res_unknown_group.valid
    assert any(
        issue.path == "portfolio.constraints.group_caps.Credit"
        for issue in res_unknown_group.errors
    )

    # Mapped asset absent from universe
    unknown_asset_payload = copy.deepcopy(binding_payload)
    unknown_asset_payload["portfolio"]["constraints"]["groups"]["GhostFund"] = "Macro"
    res_unknown_asset = validate_config(unknown_asset_payload, base_path=tmp_path)
    assert not res_unknown_asset.valid
    assert any(
        issue.path == "portfolio.constraints.groups.GhostFund" for issue in res_unknown_asset.errors
    )

    # 5. Schema deliberate-break gate: without `groups` in schema, documented example fails pre-run.
    schema = load_schema()
    broken_schema = copy.deepcopy(schema)
    constraints_props = broken_schema["properties"]["portfolio"]["properties"]["constraints"][
        "properties"
    ]
    constraints_props.pop("groups")
    monkeypatch.setattr(config_validation, "load_schema", lambda: broken_schema)
    broken_result = validate_config(doc_payload, base_path=tmp_path)
    assert not broken_result.valid
    assert any(issue.path == "portfolio.constraints.groups" for issue in broken_result.errors)
    monkeypatch.setattr(config_validation, "load_schema", schema_validation.load_schema)
    assert validate_config(doc_payload, base_path=tmp_path).valid


def test_collect_group_constraint_errors_blank_group_name(tmp_path: Path) -> None:
    """load() uses collect_group_constraint_errors; blank group names must fail pre-run."""
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])
    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": "Trend", "FundB": "   "},
        },
    )
    issues = collect_group_constraint_errors(payload, base_path=tmp_path)
    assert any(issue.path == "portfolio.constraints.groups.FundB" for issue in issues)
    cfg_path = tmp_path / "blank_group.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.groups.FundB"):
        load(cfg_path)


def test_schema_declares_groups_as_string_mapping() -> None:
    generated = generate_schema()
    checked_in = load_schema()
    for schema in (generated, checked_in):
        groups_node = schema["properties"]["portfolio"]["properties"]["constraints"]["properties"][
            "groups"
        ]
        assert groups_node["additionalProperties"] == {"type": "string"}
        assert "object" in (
            groups_node["type"] if isinstance(groups_node["type"], list) else [groups_node["type"]]
        )

    valid_payload = {
        "portfolio": {
            "cost_model": {"per_trade_bps": 0, "half_spread_bps": 0},
            "constraints": {
                "group_caps": {"Alpha": 0.6, "Beta": 0.6},
                "groups": {"CustomAsset1": "Alpha", "CustomAsset2": "Beta"},
            },
        }
    }
    assert validate_config_data(valid_payload, checked_in) == []

    invalid_value_payload = {
        "portfolio": {
            "cost_model": {"per_trade_bps": 0, "half_spread_bps": 0},
            "constraints": {
                "groups": {"CustomAsset1": 123},
            },
        }
    }
    errors = validate_config_data(invalid_value_payload, checked_in)
    assert errors
    assert any("groups" in err for err in errors)


def test_pipeline_fails_closed_when_group_caps_cannot_be_applied(tmp_path: Path) -> None:
    csv_path = tmp_path / "returns.csv"
    returns_df = _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"])
    common_kwargs: dict[str, Any] = {
        "target_vol": None,
        "monthly_cost": 0.0,
        "risk_free_column": "RF",
        "allow_risk_free_fallback": False,
        "custom_weights": {"FundA": 40.0, "FundB": 40.0, "FundC": 10.0, "FundD": 10.0},
    }

    # Case 1: missing groups mapping entirely
    res_no_groups = pipeline_mod.run_analysis(
        returns_df,
        "2020-01",
        "2020-06",
        "2020-07",
        "2020-12",
        constraints={"group_caps": {"Trend": 0.55, "Macro": 0.60}},
        **common_kwargs,
    )
    assert res_no_groups.value is None
    assert res_no_groups.diagnostic is not None
    assert res_no_groups.diagnostic.reason_code == PipelineReasonCode.GROUP_CAPS_FAILED.value

    # Case 2: missing asset in groups mapping
    res_missing_asset = pipeline_mod.run_analysis(
        returns_df,
        "2020-01",
        "2020-06",
        "2020-07",
        "2020-12",
        constraints={
            "group_caps": {"Trend": 0.55, "Macro": 0.60},
            "groups": {"FundA": "Trend", "FundB": "Trend", "FundC": "Macro"},
        },
        **common_kwargs,
    )
    assert res_missing_asset.value is None
    assert res_missing_asset.diagnostic is not None
    assert res_missing_asset.diagnostic.reason_code == PipelineReasonCode.GROUP_CAPS_FAILED.value

    # Case 3: infeasible group caps (caps sum to 0.60 < 1.0)
    res_infeasible = pipeline_mod.run_analysis(
        returns_df,
        "2020-01",
        "2020-06",
        "2020-07",
        "2020-12",
        constraints={
            "group_caps": {"Trend": 0.30, "Macro": 0.30},
            "groups": {
                "FundA": "Trend",
                "FundB": "Trend",
                "FundC": "Macro",
                "FundD": "Macro",
            },
        },
        **common_kwargs,
    )
    assert res_infeasible.value is None
    assert res_infeasible.diagnostic is not None
    assert res_infeasible.diagnostic.reason_code == PipelineReasonCode.GROUP_CAPS_FAILED.value


def test_cli_demo_universe_accepts_groups_and_rejects_missing_mappings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #6365 reproduction on demo_returns.csv: schema accepts groups; missing mappings fail pre-run."""
    base = yaml.safe_load(Path("config/single_period.yml").read_text(encoding="utf-8"))
    demo_csv = Path("demo/demo_returns.csv").resolve()

    def write_cfg(*, with_groups: bool) -> Path:
        cfg = copy.deepcopy(base)
        cfg["data"]["csv_path"] = str(demo_csv)
        cfg["export"]["directory"] = str(tmp_path / "out")
        constraints: dict[str, Any] = {"long_only": True, "group_caps": {"A": 0.3, "B": 0.8}}
        if with_groups:
            constraints["groups"] = {f"Mgr_{i:02d}": "A" if i < 11 else "B" for i in range(1, 21)}
        cfg["portfolio"]["constraints"] = constraints
        path = tmp_path / ("with_groups.yml" if with_groups else "without_groups.yml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return path

    rc_ok = trend_cli.main(
        [
            "run",
            "-c",
            str(write_cfg(with_groups=True)),
            "--returns",
            str(demo_csv),
            "--no-structured-log",
        ]
    )
    assert rc_ok == 0
    capsys.readouterr()

    rc_missing = trend_cli.main(
        [
            "run",
            "-c",
            str(write_cfg(with_groups=False)),
            "--returns",
            str(demo_csv),
            "--no-structured-log",
        ]
    )
    assert rc_missing != 0
    err = capsys.readouterr().err
    assert "portfolio.constraints.groups" in err
    assert "falling back" not in err.lower()


def test_cli_fails_closed_for_missing_mapping_and_infeasible_group_caps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"])

    # Missing groups rejected before run
    missing_payload = _documented_config_payload(
        csv_path,
        constraints={"long_only": True, "group_caps": {"Trend": 0.55, "Macro": 0.60}},
    )
    missing_cfg = tmp_path / "cli_missing.yml"
    missing_cfg.write_text(yaml.safe_dump(missing_payload, sort_keys=False), encoding="utf-8")
    rc_missing = trend_cli.main(["run", "--config", str(missing_cfg), "--no-structured-log"])
    assert rc_missing != 0
    err_missing = capsys.readouterr().err
    assert "portfolio.constraints.groups" in err_missing

    # Runtime-infeasible group caps (sum < 1.0) exit non-zero instead of silent fallback
    infeasible_payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "group_caps": {"Trend": 0.30, "Macro": 0.30},
            "groups": {
                "FundA": "Trend",
                "FundB": "Trend",
                "FundC": "Macro",
                "FundD": "Macro",
            },
        },
    )
    infeasible_cfg = tmp_path / "cli_infeasible.yml"
    infeasible_cfg.write_text(yaml.safe_dump(infeasible_payload, sort_keys=False), encoding="utf-8")
    rc_infeasible = trend_cli.main(["run", "--config", str(infeasible_cfg), "--no-structured-log"])
    assert rc_infeasible != 0
    err_infeasible = capsys.readouterr().err
    assert "Group cap constraints could not be applied" in err_infeasible


def test_validation_respects_manual_selection_and_rf_fallback(tmp_path: Path) -> None:
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"], include_rf=True)

    # Manual selection only requires assets in manual_list to be mapped
    manual_payload = _documented_config_payload(
        csv_path,
        selection_mode="manual",
        manual_list=["FundA", "FundC"],
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60, "Macro": 0.60},
            "groups": {"FundA": "Trend", "FundC": "Macro"},
        },
    )
    res_manual = validate_config(manual_payload, base_path=tmp_path)
    assert res_manual.valid, [issue.model_dump() for issue in res_manual.errors]

    # Heuristic RF fallback with RF column present should not require RF in groups
    rf_fallback_payload = _documented_config_payload(
        csv_path,
        risk_free_column=None,
        allow_risk_free_fallback=True,
        constraints={
            "long_only": True,
            "max_weight": 0.50,
            "group_caps": {"Trend": 0.55, "Macro": 0.60},
            "groups": {
                "FundA": "Trend",
                "FundB": "Trend",
                "FundC": "Macro",
                "FundD": "Macro",
            },
        },
    )
    res_rf = validate_config(rf_fallback_payload, base_path=tmp_path)
    assert res_rf.valid, [issue.model_dump() for issue in res_rf.errors]


def test_validation_allows_groups_for_custom_weight_subset_only(tmp_path: Path) -> None:
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"], include_rf=True)

    custom_payload = _documented_config_payload(
        csv_path,
        custom_weights={"FundA": 50.0, "FundC": 50.0},
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60, "Macro": 0.60},
            "groups": {"FundA": "Trend", "FundC": "Macro"},
        },
    )
    res_custom = validate_config(custom_payload, base_path=tmp_path)
    assert res_custom.valid, [issue.model_dump() for issue in res_custom.errors]


def test_load_fails_closed_when_group_validator_import_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken validator import must never silently accept configured group constraints."""
    from trend_analysis.config import load_config

    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])
    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": "Trend"},  # FundB unmapped: must not slip through
        },
    )
    cfg_path = tmp_path / "cfg.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    # Sanity: with the validator available the config is rejected for the missing mapping.
    with pytest.raises(ValueError, match="portfolio.constraints.groups"):
        load(cfg_path)

    monkeypatch.delattr(config_validation, "collect_group_constraint_errors")
    with pytest.raises(ValueError, match="group constraint validation is unavailable"):
        load(cfg_path)
    with pytest.raises(ValueError, match="group constraint validation is unavailable"):
        load_config(payload)


@pytest.mark.parametrize("kind", ["empty", "undecodable"])
def test_malformed_csv_header_reports_issue_instead_of_skipping(tmp_path: Path, kind: str) -> None:
    csv_path = tmp_path / "returns.csv"
    if kind == "empty":
        csv_path.write_bytes(b"")
    else:
        csv_path.write_bytes(b"\xff\xfe\x00\xd8\xff\xff,\x80\x81\n1,2\n")
    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": "Trend"},
        },
    )
    issues = collect_group_constraint_errors(payload, base_path=tmp_path)
    assert [issue.path for issue in issues] == ["data.csv_path"]
    assert "Cannot read the configured CSV header" in issues[0].message


def test_missing_csv_still_defers_universe_checks(tmp_path: Path) -> None:
    payload = _documented_config_payload(
        tmp_path / "does_not_exist.csv",
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": "Trend"},
        },
    )
    assert collect_group_constraint_errors(payload, base_path=tmp_path) == []


def test_group_names_compared_exactly_but_blank_check_uses_stripped_text(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])

    def _payload(cap_name: str) -> dict[str, Any]:
        return _documented_config_payload(
            csv_path,
            constraints={
                "long_only": True,
                "max_weight": 0.60,
                "group_caps": {cap_name: 0.60},
                "groups": {"FundA": " Trend ", "FundB": " Trend "},
            },
        )

    matching = _payload(" Trend ")
    assert collect_group_constraint_errors(matching, base_path=tmp_path) == []
    cfg_path = tmp_path / "padded.yml"
    cfg_path.write_text(yaml.safe_dump(matching, sort_keys=False), encoding="utf-8")
    load(cfg_path)

    mismatched = _payload("Trend")
    issues = collect_group_constraint_errors(mismatched, base_path=tmp_path)
    assert any(issue.path == "portfolio.constraints.group_caps.Trend" for issue in issues)
    bad_path = tmp_path / "mismatch.yml"
    bad_path.write_text(yaml.safe_dump(mismatched, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.group_caps.Trend"):
        load(bad_path)


def test_validation_rejects_non_mapping_group_caps(tmp_path: Path) -> None:
    """Non-mapping group_caps (e.g., a list) must fail at load and validation time."""
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])

    # Test with list of dicts (common mistake)
    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": [{"Trend": 0.6}],
        },
    )
    issues = collect_group_constraint_errors(payload, base_path=tmp_path)
    assert len(issues) >= 1
    assert any(issue.path == "portfolio.constraints.group_caps" for issue in issues)
    assert any("mapping" in issue.message.lower() for issue in issues)

    cfg_path = tmp_path / "list_group_caps.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.group_caps"):
        load(cfg_path)

    # Test validate_config
    res = validate_config(payload, base_path=tmp_path)
    assert not res.valid
    assert any(issue.path == "portfolio.constraints.group_caps" for issue in res.errors)


def test_validation_rejects_non_mapping_groups(tmp_path: Path) -> None:
    """Non-mapping groups (e.g., a list) must fail at load and validation time."""
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])

    # Test with list (common mistake)
    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "groups": ["FundA"],
        },
    )
    issues = collect_group_constraint_errors(payload, base_path=tmp_path)
    assert len(issues) >= 1
    assert any(issue.path == "portfolio.constraints.groups" for issue in issues)
    assert any("mapping" in issue.message.lower() for issue in issues)

    cfg_path = tmp_path / "list_groups.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.groups"):
        load(cfg_path)

    # Test validate_config
    res = validate_config(payload, base_path=tmp_path)
    assert not res.valid
    assert any(issue.path == "portfolio.constraints.groups" for issue in res.errors)


def test_validation_rejects_non_string_groups_values(tmp_path: Path) -> None:
    """Non-string group values (e.g., integers) must fail at load and validation time."""
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])

    # Test with integer value
    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": 123, "FundB": "Trend"},
        },
    )
    issues = collect_group_constraint_errors(payload, base_path=tmp_path)
    assert len(issues) >= 1
    assert any(issue.path == "portfolio.constraints.groups.FundA" for issue in issues)
    assert any("string" in issue.message.lower() for issue in issues)

    cfg_path = tmp_path / "int_groups.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.groups.FundA"):
        load(cfg_path)

    # Test validate_config
    res = validate_config(payload, base_path=tmp_path)
    assert not res.valid
    assert any(issue.path == "portfolio.constraints.groups.FundA" for issue in res.errors)


def test_validation_rejects_blank_string_groups_values(tmp_path: Path) -> None:
    """Blank string group values must fail at load and validation time."""
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])

    payload = _documented_config_payload(
        csv_path,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": "   ", "FundB": "Trend"},
        },
    )
    issues = collect_group_constraint_errors(payload, base_path=tmp_path)
    assert len(issues) >= 1
    assert any(issue.path == "portfolio.constraints.groups.FundA" for issue in issues)

    cfg_path = tmp_path / "blank_groups.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.groups.FundA"):
        load(cfg_path)


def test_validation_rf_fallback_requires_all_non_rf_mapped(tmp_path: Path) -> None:
    """When allow_risk_free_fallback=True without risk_free_column, all non-RF-like assets must be mapped."""
    csv_path = tmp_path / "returns.csv"
    _write_returns_csv(csv_path, ["FundA", "FundB"])

    # Only FundA is mapped, FundB is not - this should fail
    # because there's no RF column and no RF-like column names
    payload = _documented_config_payload(
        csv_path,
        risk_free_column=None,
        allow_risk_free_fallback=True,
        constraints={
            "long_only": True,
            "max_weight": 0.60,
            "group_caps": {"Trend": 0.60},
            "groups": {"FundA": "Trend"},  # FundB is missing
        },
    )
    res = validate_config(payload, base_path=tmp_path)
    assert not res.valid
    assert any(
        issue.path == "portfolio.constraints.groups" and "FundB" in issue.message
        for issue in res.errors
    )

    cfg_path = tmp_path / "rf_fallback_unmapped.yml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.constraints.groups"):
        load(cfg_path)


def test_pipeline_fails_closed_non_mapping_group_caps(tmp_path: Path) -> None:
    """Pipeline must fail closed when group_caps is not a mapping."""
    csv_path = tmp_path / "returns.csv"
    returns_df = _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"])

    # Non-mapping group_caps (list of dicts)
    res = pipeline_mod.run_analysis(
        returns_df,
        "2020-01",
        "2020-06",
        "2020-07",
        "2020-12",
        constraints={"group_caps": [{"Trend": 0.6}]},
        target_vol=None,
        monthly_cost=0.0,
        risk_free_column="RF",
        allow_risk_free_fallback=False,
        custom_weights=None,
    )
    assert res.value is None
    assert res.diagnostic is not None
    assert res.diagnostic.reason_code == PipelineReasonCode.GROUP_CAPS_FAILED.value


def test_pipeline_fails_closed_non_mapping_groups(tmp_path: Path) -> None:
    """Pipeline must fail closed when groups is not a mapping."""
    csv_path = tmp_path / "returns.csv"
    returns_df = _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"])

    # Non-mapping groups (list)
    res = pipeline_mod.run_analysis(
        returns_df,
        "2020-01",
        "2020-06",
        "2020-07",
        "2020-12",
        constraints={
            "group_caps": {"Trend": 0.6},
            "groups": ["FundA", "FundB", "FundC", "FundD"],
        },
        target_vol=None,
        monthly_cost=0.0,
        risk_free_column="RF",
        allow_risk_free_fallback=False,
        custom_weights=None,
    )
    assert res.value is None
    assert res.diagnostic is not None
    assert res.diagnostic.reason_code == PipelineReasonCode.GROUP_CAPS_FAILED.value


def test_pipeline_fails_closed_non_string_groups_values(tmp_path: Path) -> None:
    """Pipeline must fail closed when groups contains non-string values."""
    csv_path = tmp_path / "returns.csv"
    returns_df = _write_returns_csv(csv_path, ["FundA", "FundB", "FundC", "FundD"])

    # groups with non-string value
    res = pipeline_mod.run_analysis(
        returns_df,
        "2020-01",
        "2020-06",
        "2020-07",
        "2020-12",
        constraints={
            "group_caps": {"Trend": 0.6},
            "groups": {"FundA": 123, "FundB": "Trend", "FundC": "Trend", "FundD": "Trend"},
        },
        target_vol=None,
        monthly_cost=0.0,
        risk_free_column="RF",
        allow_risk_free_fallback=False,
        custom_weights=None,
    )
    assert res.value is None
    assert res.diagnostic is not None
    assert res.diagnostic.reason_code == PipelineReasonCode.GROUP_CAPS_FAILED.value
