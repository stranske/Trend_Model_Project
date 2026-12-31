from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import trend.cli as cli
import trend.commands.nl as nl_owned
import trend.commands.report_export as owned
from trend.cli import (
    SCENARIO_WINDOWS,
    TrendCLIError,
    _adjust_for_scenario,
    _determine_seed,
    _resolve_returns_path,
    build_parser,
    main,
)
from trend.commands.nl import _confirm_risky_patch
from trend.reporting import generate_unified_report
from trend_analysis.api import RunResult
from trend_analysis.config.patch import ConfigPatch, PatchOperation
from trend_analysis.llm import ResultSummaryResponse


def _sample_result() -> RunResult:
    metrics = pd.DataFrame({"Sharpe": [0.82], "CAGR": [0.11]}, index=["FundA"])
    turnover = pd.Series(
        [0.18, 0.22, 0.2],
        index=pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"]),
    )
    final_weights = pd.Series({"FundA": 0.55, "FundB": 0.45})
    portfolio = pd.Series(
        [0.012, -0.004, 0.01],
        index=pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"]),
    )
    stats = SimpleNamespace(
        cagr=0.11,
        vol=0.08,
        sharpe=1.05,
        sortino=0.9,
        max_drawdown=-0.18,
        information_ratio=0.35,
    )
    details = {
        "out_user_stats": stats,
        "out_ew_stats": stats,
        "selected_funds": ["FundA", "FundB"],
        "risk_diagnostics": {
            "turnover": turnover,
            "final_weights": final_weights,
        },
    }
    result = RunResult(metrics=metrics, details=details, seed=13, environment={})
    setattr(result, "portfolio", portfolio)
    return result


def _sample_config() -> SimpleNamespace:
    return SimpleNamespace(
        sample_split={
            "in_start": "2020-01",
            "in_end": "2020-12",
            "out_start": "2021-01",
            "out_end": "2021-12",
        },
        vol_adjust={"target_vol": 0.15},
        portfolio={"selection_mode": "all", "weighting": {"name": "equal"}},
        run={},
        benchmarks={},
    )


def _risky_patch() -> ConfigPatch:
    return ConfigPatch(
        operations=[PatchOperation(op="remove", path="portfolio.constraints.max_weight")],
        summary="Remove the max_weight constraint.",
    )


def test_build_parser_contains_expected_subcommands() -> None:
    parser = build_parser()
    expected_subcommands = {"run", "report", "stress", "app", "check", "mc"}
    for subcommand in expected_subcommands:
        # Should not raise SystemExit
        try:
            argv = [subcommand]
            if subcommand == "mc":
                argv.extend(["viz", "--bundle", "bundle", "--out", "out", "--html"])
            args = parser.parse_args(argv)
        except SystemExit:
            assert False, f"Subcommand '{subcommand}' not recognized by parser"
        # The subcommand should be set in the namespace
        assert getattr(args, "subcommand", None) == subcommand


def test_mc_viz_parser_accepts_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "mc",
            "viz",
            "--bundle",
            "bundle_dir",
            "--out",
            "export_dir",
            "--charts",
            "fan,path_dist,risk_return",
            "--html",
            "--json",
            "--png",
        ]
    )

    assert args.subcommand == "mc"
    assert args.mc_command == "viz"
    assert args.bundle == "bundle_dir"
    assert args.out == Path("export_dir")
    assert args.charts == "fan,path_dist,risk_return"
    assert args.html is True
    assert args.json is True
    assert args.png is True


def test_mc_viz_parser_requires_out_flag() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["mc", "viz", "--bundle", "bundle_dir", "--html"])
    assert excinfo.value.code == 2


def test_mc_viz_requires_at_least_one_output_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["mc", "viz", "--bundle", "bundle_dir", "--out", "export_dir"])

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "requires at least one output flag" in err


def test_mc_viz_loads_summary_and_results_frames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,risk_return",
            "--html",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Loaded MC bundle frames" in out
    assert "summary_rows=1" in out
    assert "results_rows=2" in out
    assert (tmp_path / "exports" / "plots").is_dir()


def test_mc_viz_warns_when_nav_paths_missing_and_using_fallback_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,risk_return",
            "--json",
        ]
    )

    assert exit_code == 0
    err = capsys.readouterr().err
    err_lower = err.lower()
    assert "nav_paths.parquet" in err
    assert "fallback" in err_lower
    assert "less accurate" in err_lower
    assert "misleading" in err_lower


def test_mc_viz_errors_when_summary_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"path_id": [1], "terminal_nav": [101.0]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--json",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Missing required MC summary file" in err


def test_mc_viz_errors_when_results_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["vol"], "value": [0.09]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Missing required MC results file" in err


def test_mc_viz_errors_when_multiple_required_inputs_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--json",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Missing required MC input files" in err
    assert "summary" in err
    assert "results" in err


def test_mc_viz_errors_when_results_file_is_corrupted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["vol"], "value": [0.09]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    (bundle_dir / "results.json").write_text("{bad json", encoding="utf-8")

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Failed to read results data" in err


def test_mc_viz_errors_when_results_parquet_file_is_corrupted_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["vol"], "value": [0.09]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    (bundle_dir / "results.parquet").write_text("not parquet bytes", encoding="utf-8")

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "results.parquet" in err
    assert "corrupted or not a parquet file" in err
    assert "Traceback" not in err


def test_mc_viz_loads_optional_nav_paths_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )
    (bundle_dir / "nav_paths.parquet").write_text("placeholder", encoding="utf-8")

    import trend.mc.io as _mc_io

    monkeypatch.setattr(
        _mc_io.pd, "read_parquet", lambda _path: pd.DataFrame({"path_id": [1, 2, 3]})
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,risk_return",
            "--html",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "nav_paths_rows=3" in out


def test_mc_viz_errors_when_path_dist_requires_nav_paths_parquet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "path_dist",
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "nav_paths.parquet" in err
    assert "path_dist" in err


def test_mc_viz_loads_fold_nav_paths_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    (bundle_dir / "nav_paths_fold_2.parquet").write_text("placeholder", encoding="utf-8")

    import trend.mc.viz as _mc_viz

    monkeypatch.setattr(
        _mc_viz.pd,
        "read_parquet",
        lambda _path: pd.DataFrame({0: [1.0, 1.1], 1: [1.0, 0.9]}),
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "path_dist",
            "--fold",
            "2",
            "--json",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "nav_paths_rows=2" in out


def test_mc_viz_errors_when_fold_nav_paths_exist_but_no_selection_provided(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )
    (bundle_dir / "nav_paths_fold_1.parquet").write_text("placeholder", encoding="utf-8")

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "path_dist",
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "nav_paths.parquet" in err
    assert "nav_paths_fold_" in err
    assert "--fold" in err


def test_mc_viz_loads_nav_paths_override_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    nav_override = tmp_path / "override.parquet"
    nav_override.write_text("placeholder", encoding="utf-8")

    import trend.mc.viz as _mc_viz

    monkeypatch.setattr(
        _mc_viz.pd,
        "read_parquet",
        lambda _path: pd.DataFrame({0: [1.0, 1.1], 1: [1.0, 0.9]}),
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan",
            "--nav-paths",
            str(nav_override),
            "--json",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "nav_paths_rows=2" in out


def test_mc_viz_errors_when_nav_paths_override_is_not_parquet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    nav_override = tmp_path / "override.txt"
    nav_override.write_text("not parquet", encoding="utf-8")

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan",
            "--nav-paths",
            str(nav_override),
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "--nav-paths" in err
    assert "Only parquet" in err


@pytest.mark.parametrize("suffix", ("csv", "json"))
def test_mc_viz_errors_when_unsupported_nav_paths_format_detected_without_parquet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )
    if suffix == "csv":
        pd.DataFrame({"path_id": [1, 2], "terminal_nav": [100.0, 101.0]}).to_csv(
            bundle_dir / "nav_paths.csv", index=False
        )
    else:
        (bundle_dir / "nav_paths.json").write_text(
            '[{"path_id": 1, "terminal_nav": 100.0}]', encoding="utf-8"
        )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan",
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert f"nav_paths.{suffix}" in err
    assert f".{suffix}" in err
    assert "Only nav_paths.parquet is supported" in err


def test_mc_viz_errors_when_chart_identifier_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(tmp_path / "exports"),
            "--charts",
            "fan,unknown",
            "--html",
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Unsupported chart identifier" in err


def test_mc_viz_routes_selected_charts_and_exports_requested_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    call_order: list[str] = []

    def _builder(name: str):
        def _inner(
            _summary: pd.DataFrame, _results: pd.DataFrame, _nav: pd.DataFrame | None
        ) -> object:
            call_order.append(name)
            return object()

        return _inner

    import trend.mc.viz as _mc_viz

    monkeypatch.setattr(_mc_viz, "check_png_dependency", lambda: True)

    monkeypatch.setattr(
        _mc_viz,
        "_mc_chart_builders",
        lambda: {
            "fan": _builder("fan"),
            "path_dist": _builder("path_dist"),
            "risk_return": _builder("risk_return"),
        },
    )

    captured: dict[str, object] = {}

    def fake_save(
        charts: dict[str, object],
        destination: Path | str | None = None,
        *,
        include_json: bool = True,
        include_html: bool = True,
        include_png: bool = False,
        warnings: list[str] | None = None,
        **_kwargs: object,
    ) -> Path:
        assert destination is not None
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        captured["charts"] = list(charts.keys())
        captured["include_json"] = include_json
        captured["include_html"] = include_html
        captured["include_png"] = include_png
        with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in charts:
                if include_json:
                    archive.writestr(f"{name}.json", "{}")
                if include_html:
                    archive.writestr(f"{name}.html", "<html></html>")
                if include_png:
                    archive.writestr(f"{name}.png", b"PNG")
        if warnings is not None:
            warnings.append("stub warning")
        return dest_path

    from trend_analysis.monte_carlo import export_bundle as mc_export_bundle

    monkeypatch.setattr(mc_export_bundle, "save", fake_save)

    out_dir = tmp_path / "exports"
    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(out_dir),
            "--charts",
            "risk_return,fan",
            "--json",
            "--png",
        ]
    )

    assert exit_code == 0
    assert call_order == ["risk_return", "fan"]
    assert captured["charts"] == ["risk_return", "fan"]
    assert captured["include_json"] is True
    assert captured["include_html"] is False
    assert captured["include_png"] is True
    plots_dir = out_dir / "plots"
    assert plots_dir.is_dir()
    assert (plots_dir / "risk_return.json").exists()
    assert (plots_dir / "fan.json").exists()
    assert (plots_dir / "risk_return.png").exists()
    assert (plots_dir / "fan.png").exists()
    assert not (plots_dir / "risk_return.html").exists()


def test_mc_viz_renames_collision_without_overwriting_existing_plot_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pd.DataFrame({"metric": ["cagr"], "value": [0.12]}).to_csv(
        bundle_dir / "summary.csv", index=False
    )
    pd.DataFrame({"path_id": [1, 2], "terminal_nav": [112.0, 98.4]}).to_csv(
        bundle_dir / "results.csv", index=False
    )

    import trend.mc.viz as _mc_viz

    monkeypatch.setattr(
        _mc_viz,
        "_mc_chart_builders",
        lambda: {
            "fan": lambda *_args, **_kwargs: object(),
            "path_dist": lambda *_args, **_kwargs: object(),
            "risk_return": lambda *_args, **_kwargs: object(),
        },
    )

    def fake_save(
        charts: dict[str, object],
        destination: Path | str | None = None,
        *,
        include_json: bool = True,
        include_html: bool = True,
        include_png: bool = False,
        warnings: list[str] | None = None,
        **_kwargs: object,
    ) -> Path:
        assert destination is not None
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in charts:
                if include_json:
                    archive.writestr(f"{name}.json", '{"new": true}')
                if include_html:
                    archive.writestr(f"{name}.html", "<html></html>")
                if include_png:
                    archive.writestr(f"{name}.png", b"PNG")
        if warnings is not None:
            warnings.append("stub warning")
        return dest_path

    from trend_analysis.monte_carlo import export_bundle as mc_export_bundle

    monkeypatch.setattr(mc_export_bundle, "save", fake_save)

    out_dir = tmp_path / "exports"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    existing_file = plots_dir / "risk_return.json"
    existing_bytes = b'{"existing": true}'
    existing_file.write_bytes(existing_bytes)

    exit_code = main(
        [
            "mc",
            "viz",
            "--bundle",
            str(bundle_dir),
            "--out",
            str(out_dir),
            "--charts",
            "risk_return",
            "--json",
        ]
    )

    assert exit_code == 0
    assert existing_file.read_bytes() == existing_bytes
    assert (plots_dir / "risk_return-1.json").exists()
    err = capsys.readouterr().err
    assert "risk_return.json" in err
    assert "Renamed extracted 'risk_return.json' to 'risk_return-1.json'" in err


def test_explain_parser_accepts_output_option(tmp_path: Path) -> None:
    parser = build_parser()

    output_path = tmp_path / "explanations"
    args = parser.parse_args(
        [
            "explain",
            "--details",
            "details_run.json",
            "--output",
            str(output_path),
        ]
    )

    assert args.output == output_path


def test_explain_appends_diagnostics(monkeypatch, tmp_path: Path) -> None:
    details = {
        "out_user_stats": {"max_drawdown": -0.3},
        "fund_weights": {"FundA": 0.6, "FundB": 0.4},
    }
    details_path = tmp_path / "details_run.json"
    details_path.write_text(json.dumps(details), encoding="utf-8")

    response = ResultSummaryResponse(
        text="Max drawdown -0.3 [from out_user_stats].",
        trace_url=None,
    )

    class _StubChain:
        def __init__(self, response: ResultSummaryResponse) -> None:
            self.response = response
            self.last_payload: dict | None = None

        def run(self, **kwargs):
            self.last_payload = kwargs
            return self.response

    stub = _StubChain(response)

    monkeypatch.setattr(cli, "_build_result_chain", lambda provider=None: stub)
    monkeypatch.setattr(
        cli,
        "build_deterministic_feedback",
        lambda *_args, **_kwargs: "Deterministic diagnostics:\n- diag 1 [from details]",
    )

    exit_code = main(["explain", "--details", str(details_path)])

    assert exit_code == 0
    assert stub.last_payload is not None
    assert "Deterministic diagnostics" in stub.last_payload["analysis_output"]


def test_resolve_returns_path_uses_config_directory(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text("", encoding="utf-8")

    class DummyCfg:
        data = {"csv_path": "data/returns.csv"}

    resolved = _resolve_returns_path(cfg_path, DummyCfg(), None)
    assert resolved == (tmp_path / "data" / "returns.csv").resolve()


def test_resolve_returns_path_falls_back_to_parent_directory(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "demo.yml"
    cfg_path.write_text("", encoding="utf-8")

    data_dir = tmp_path / "demo"
    data_dir.mkdir()
    target = data_dir / "demo_returns.csv"
    target.write_text("Date,Mgr_01\n2020-01-31,0.01\n", encoding="utf-8")

    class DummyCfg:
        data = {"csv_path": "demo/demo_returns.csv"}

    resolved = _resolve_returns_path(cfg_path, DummyCfg(), None)
    assert resolved == target.resolve()


def test_resolve_returns_path_requires_csv(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text("", encoding="utf-8")

    class DummyCfg:
        data: dict[str, str] = {}

    with pytest.raises(TrendCLIError):
        _resolve_returns_path(cfg_path, DummyCfg(), None)


def test_determine_seed_precedence(monkeypatch) -> None:
    class DummyCfg:
        seed = 7

    cfg = DummyCfg()
    assert _determine_seed(cfg, 21) == 21
    monkeypatch.setenv("TREND_SEED", "33")
    cfg_env = DummyCfg()
    assert _determine_seed(cfg_env, None) == 33
    monkeypatch.delenv("TREND_SEED")
    cfg_default = DummyCfg()
    assert _determine_seed(cfg_default, None) == 7


def test_determine_seed_handles_invalid_env(monkeypatch) -> None:
    class DummyCfg:
        seed = 11

    cfg = DummyCfg()
    monkeypatch.setenv("TREND_SEED", "not-an-int")
    value = _determine_seed(cfg, None)

    assert value == 11
    assert cfg.seed == 11


def test_adjust_for_scenario_updates_sample_split() -> None:
    class DummyCfg:
        sample_split = {}

    cfg = DummyCfg()
    _adjust_for_scenario(cfg, "2008")
    assert cfg.sample_split["in_start"] == SCENARIO_WINDOWS["2008"][0][0]
    assert cfg.sample_split["out_end"] == SCENARIO_WINDOWS["2008"][1][1]


def test_main_run_invokes_pipeline(monkeypatch, tmp_path: Path) -> None:
    csv_path = tmp_path / "returns.csv"
    csv_path.write_text("Date,Mgr_01\n2020-01-31,0.01\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_ensure_dataframe(path: Path) -> pd.DataFrame:
        captured["returns_path"] = path
        return pd.DataFrame({"Date": ["2020-01-31"], "Mgr_01": [0.01]})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        captured["pipeline_args"] = kwargs
        return RunResult(pd.DataFrame(), {}, 42, {}), "run123", Path("log.json")

    monkeypatch.setattr("trend.cli._ensure_dataframe", fake_ensure_dataframe)
    config_obj = SimpleNamespace(
        sample_split={},
        vol_adjust={},
        portfolio={},
        run={},
        benchmarks={},
        export={},
    )
    monkeypatch.setattr(cli, "load_config", lambda path: config_obj)
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)

    exit_code = main(["run", "--config", "config/demo.yml", "--returns", str(csv_path)])

    assert exit_code == 0
    assert captured["returns_path"] == csv_path.resolve()
    pipeline_kwargs = captured["pipeline_args"]
    assert pipeline_kwargs["source_path"] == csv_path.resolve()
    assert pipeline_kwargs["structured_log"] is True


def test_main_run_without_structured_log(monkeypatch, tmp_path: Path, capsys) -> None:
    csv_path = tmp_path / "returns.csv"
    csv_path.write_text("Date,Mgr_01\n2020-01-31,0.01\n", encoding="utf-8")

    def fake_ensure_dataframe(path: Path) -> pd.DataFrame:
        assert path == csv_path.resolve()
        return pd.DataFrame({"Date": ["2020-01-31"], "Mgr_01": [0.01]})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        assert kwargs["structured_log"] is False
        return RunResult(pd.DataFrame(), {}, 42, {}), "runXYZ", None

    monkeypatch.setattr("trend.cli._ensure_dataframe", fake_ensure_dataframe)
    config_obj = SimpleNamespace(
        sample_split={},
        vol_adjust={},
        portfolio={},
        run={},
        benchmarks={},
        export={},
    )
    monkeypatch.setattr(cli, "load_config", lambda path: config_obj)
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)

    exit_code = main(
        [
            "run",
            "--config",
            "config/demo.yml",
            "--returns",
            str(csv_path),
            "--no-structured-log",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Structured log" not in out


def test_main_run_requires_config() -> None:
    exit_code = main(["run"])
    assert exit_code == 2


def test_main_report_uses_requested_directory(monkeypatch, tmp_path: Path) -> None:
    dummy_result = RunResult(pd.DataFrame(), {}, 42, {})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        return dummy_result, "runABC", None

    monkeypatch.setattr("trend.cli._ensure_dataframe", lambda _p: pd.DataFrame())
    config_obj = SimpleNamespace(
        sample_split={},
        vol_adjust={},
        portfolio={},
        run={},
        benchmarks={},
        export={},
    )
    monkeypatch.setattr(cli, "load_config", lambda path: config_obj)
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    recorded: dict[str, Path] = {}
    captured_report: dict[str, object] = {}

    def fake_write(out_dir: Path, *args, **kwargs) -> None:
        recorded["dir"] = out_dir

    monkeypatch.setattr("trend.cli._write_report_files", fake_write)
    monkeypatch.setattr(
        "trend.cli._resolve_returns_path",
        lambda *args, **kwargs: tmp_path / "returns.csv",
    )
    monkeypatch.setattr(
        "trend.cli.generate_unified_report",
        lambda *args, **kwargs: (
            captured_report.update(kwargs)
            or SimpleNamespace(html="<html>ok</html>", pdf_bytes=None, context={})
        ),
    )

    out_dir = tmp_path / "reports"
    exit_code = main(
        [
            "report",
            "--config",
            "config/demo.yml",
            "--out",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    assert recorded["dir"] == out_dir
    html_path = out_dir / "trend_report_runABC.html"
    assert html_path.read_text(encoding="utf-8") == "<html>ok</html>"
    assert captured_report["include_pdf"] is False
    assert captured_report["run_id"] == "runABC"


def test_main_report_supports_output_file_only(monkeypatch, tmp_path: Path) -> None:
    dummy_result = RunResult(pd.DataFrame(), {}, 42, {})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        return dummy_result, "xyz", None

    monkeypatch.setattr("trend.cli._ensure_dataframe", lambda _p: pd.DataFrame())
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr("trend.cli._write_report_files", lambda *a, **k: None)
    monkeypatch.setattr(
        "trend.cli._resolve_returns_path",
        lambda *args, **kwargs: tmp_path / "returns.csv",
    )
    monkeypatch.setattr(
        "trend.cli.generate_unified_report",
        lambda *a, **k: SimpleNamespace(html="<html>report</html>", pdf_bytes=None, context={}),
    )

    target = tmp_path / "custom-report.html"
    exit_code = main(
        [
            "report",
            "--config",
            "config/demo.yml",
            "--output",
            str(target),
        ]
    )

    assert exit_code == 0
    assert target.read_text(encoding="utf-8") == "<html>report</html>"


def test_main_report_writes_pdf_when_requested(monkeypatch, tmp_path: Path) -> None:
    dummy_result = RunResult(pd.DataFrame(), {}, 42, {})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        return dummy_result, "pdf001", None

    pdf_bytes = b"%PDF-1.4\n..."
    recorded: dict[str, object] = {}

    monkeypatch.setattr("trend.cli._ensure_dataframe", lambda _p: pd.DataFrame())
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr("trend.cli._write_report_files", lambda *a, **k: None)
    monkeypatch.setattr(
        "trend.cli._resolve_returns_path",
        lambda *args, **kwargs: tmp_path / "returns.csv",
    )

    def fake_generate_unified_report(*a, **k):
        recorded.update(k)
        return SimpleNamespace(html="<html>with-pdf</html>", pdf_bytes=pdf_bytes, context={})

    monkeypatch.setattr(
        "trend.cli.generate_unified_report",
        fake_generate_unified_report,
    )

    target = tmp_path / "report-output.html"
    exit_code = main(
        [
            "report",
            "--config",
            "config/demo.yml",
            "--output",
            str(target),
            "--pdf",
        ]
    )

    assert exit_code == 0
    assert target.read_text(encoding="utf-8") == "<html>with-pdf</html>"
    pdf_path = target.with_suffix(".pdf")
    assert pdf_path.read_bytes() == pdf_bytes
    assert recorded["include_pdf"] is True


def test_main_report_pdf_dependency_error(monkeypatch, tmp_path: Path, capsys) -> None:
    dummy_result = RunResult(pd.DataFrame(), {}, 42, {})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        return dummy_result, "pdf001", None

    monkeypatch.setattr("trend.cli._ensure_dataframe", lambda _p: pd.DataFrame())
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr("trend.cli._write_report_files", lambda *a, **k: None)
    monkeypatch.setattr(
        "trend.cli._resolve_returns_path",
        lambda *args, **kwargs: tmp_path / "returns.csv",
    )
    monkeypatch.setattr(
        "trend.cli.generate_unified_report",
        lambda *a, **k: SimpleNamespace(html="<html>ok</html>", pdf_bytes=None, context={}),
    )

    target = tmp_path / "report-output.html"
    exit_code = main(
        [
            "report",
            "--config",
            "config/demo.yml",
            "--output",
            str(target),
            "--pdf",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "PDF generation failed" in captured.err


def test_main_report_handles_runtime_error(monkeypatch, tmp_path: Path, capsys) -> None:
    dummy_result = RunResult(pd.DataFrame(), {}, 42, {})

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        return dummy_result, "err001", None

    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("Date,Value\n2020-01-31,0.1\n", encoding="utf-8")

    monkeypatch.setattr("trend.cli._ensure_dataframe", lambda _p: pd.DataFrame())
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr("trend.cli._write_report_files", lambda *a, **k: None)
    monkeypatch.setattr(
        "trend.cli._resolve_returns_path",
        lambda *args, **kwargs: returns_path,
    )

    def raise_generate(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("trend.cli.generate_unified_report", raise_generate)

    out_dir = tmp_path / "reports"
    exit_code = main(
        [
            "report",
            "--config",
            "config/demo.yml",
            "--out",
            str(out_dir),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "boom" in captured.err


def test_cli_report_matches_shared_generator(monkeypatch, tmp_path: Path) -> None:
    cli_result = _sample_result()
    cli_config = _sample_config()

    config_path = tmp_path / "config.yml"
    config_path.write_text("{}\n", encoding="utf-8")
    returns_path = tmp_path / "returns.csv"
    returns_path.write_text("Date,Value\n2021-01-31,0.01\n", encoding="utf-8")

    monkeypatch.setattr(
        "trend.cli._load_configuration",
        lambda path: (config_path.resolve(), cli_config),
    )
    monkeypatch.setattr(
        "trend.cli._resolve_returns_path",
        lambda *args, **kwargs: returns_path,
    )
    monkeypatch.setattr(
        "trend.cli._ensure_dataframe",
        lambda _p: pd.DataFrame({"Date": ["2021-01-31"], "Value": [0.01]}),
    )
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr("trend.cli._write_report_files", lambda *args, **kwargs: None)

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        return cli_result, "cli-run", None

    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)

    report_path = tmp_path / "report.html"
    exit_code = main(
        [
            "report",
            "--config",
            str(config_path),
            "--output",
            str(report_path),
        ]
    )

    assert exit_code == 0
    expected_artifacts = generate_unified_report(
        cli_result,
        cli_config,
        run_id="cli-run",
        include_pdf=False,
    )
    assert report_path.read_text(encoding="utf-8") == expected_artifacts.html


def test_main_report_requires_output_directory() -> None:
    exit_code = main(["report", "--config", "config/demo.yml"])
    assert exit_code == 2


def test_main_stress_passes_scenario(monkeypatch, tmp_path: Path) -> None:
    dummy_result = RunResult(pd.DataFrame(), {}, 42, {})

    captured: dict[str, object] = {}

    def fake_run_pipeline(*args, **kwargs):  # type: ignore[override]
        captured.update(kwargs)
        return dummy_result, "runXYZ", None

    monkeypatch.setattr("trend.cli._ensure_dataframe", lambda _p: pd.DataFrame())
    monkeypatch.setattr("trend.cli._run_pipeline", fake_run_pipeline)
    monkeypatch.setattr("trend.cli._print_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr("trend.cli._write_report_files", lambda *args, **kwargs: None)

    exit_code = main(
        [
            "stress",
            "--config",
            "config/demo.yml",
            "--scenario",
            "2008",
        ]
    )

    assert exit_code == 0
    assert captured["structured_log"] is False


def test_main_stress_requires_scenario() -> None:
    exit_code = main(["stress", "--config", "config/demo.yml"])
    assert exit_code == 2


def test_main_app_invokes_streamlit(monkeypatch) -> None:
    called: dict[str, int] = {}

    class DummyProcess:
        returncode = 0

    def fake_run(cmd: list[str]) -> DummyProcess:  # type: ignore[override]
        called["argc"] = len(cmd)
        return DummyProcess()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    exit_code = main(["app"])

    assert exit_code == 0
    assert called["argc"] == 3


def test_prepare_export_config_updates_structure(tmp_path: Path) -> None:
    cfg = SimpleNamespace(export={"directory": "old", "formats": ["csv"]})

    cli._prepare_export_config(cfg, tmp_path, ["json", "txt"])

    assert cfg.export["directory"] == str(tmp_path)
    assert cfg.export["formats"] == ["json", "txt"]


def test_ensure_dataframe_raises_when_missing(monkeypatch, tmp_path: Path) -> None:
    def raise_missing(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise FileNotFoundError("missing.csv")

    monkeypatch.setattr(cli, "load_csv", raise_missing)

    with pytest.raises(FileNotFoundError):
        cli._ensure_dataframe(tmp_path / "missing.csv")


def test_handle_exports_with_excel(monkeypatch, tmp_path: Path) -> None:
    metrics = pd.DataFrame({"value": [1.0]})
    details = {
        "portfolio_user_weight": pd.Series([0.5], name="portfolio"),
        "benchmarks": {"bench": pd.Series([1.0], name="bench")},
        "weights_user_weight": pd.Series([0.5], name="w"),
    }
    result = RunResult(metrics, details, 1, {})

    cfg = SimpleNamespace(
        export={"directory": str(tmp_path), "formats": ["xlsx", "json"]},
        sample_split={
            "in_start": "2020-01",
            "in_end": "2020-12",
            "out_start": "2021-01",
            "out_end": "2021-12",
        },
    )

    recorded: list[tuple[str, str]] = []

    monkeypatch.setattr(
        owned.export,
        "make_summary_formatter",
        lambda *_: "formatter",
    )
    monkeypatch.setattr(
        owned.export,
        "summary_frame_from_result",
        lambda *_: pd.DataFrame({"summary": [1]}),
    )

    def fake_export_to_excel(data, path, default_sheet_formatter):  # type: ignore[override]
        recorded.append(("excel", str(path)))

    def fake_export_data(data, path, formats):  # type: ignore[override]
        recorded.append(("data", str(path)))

    monkeypatch.setattr(owned.export, "export_to_excel", fake_export_to_excel)
    monkeypatch.setattr(owned.export, "export_data", fake_export_data)

    events: list[str] = []
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda *_args, **_kwargs: events.append("logged"),
    )

    owned._handle_exports(cfg, result, structured_log=True, run_id="run42")

    assert ("excel", str(tmp_path / "analysis.xlsx")) in recorded
    assert any(kind == "data" for kind, _ in recorded)
    assert events


def test_handle_exports_only_excel_format(monkeypatch, tmp_path: Path) -> None:
    metrics = pd.DataFrame({"value": [1.0]})
    result = RunResult(metrics, {"details": {}}, 1, {})
    cfg = SimpleNamespace(
        export={"directory": str(tmp_path), "formats": ["xlsx"]},
        sample_split={},
    )

    recorded: list[str] = []

    monkeypatch.setattr(owned.export, "make_summary_formatter", lambda *_: "fmt")
    monkeypatch.setattr(owned.export, "summary_frame_from_result", lambda *_: metrics)
    monkeypatch.setattr(
        owned.export,
        "export_to_excel",
        lambda data, path, default_sheet_formatter: recorded.append(str(path)),
    )
    monkeypatch.setattr(
        owned.export,
        "export_data",
        lambda *args, **kwargs: recorded.append("data-called"),
    )

    owned._handle_exports(cfg, result, structured_log=False, run_id="rid")

    assert recorded and all(
        entry.endswith("analysis.xlsx") for entry in recorded if entry != "data-called"
    )
    assert "data-called" not in recorded


def test_run_pipeline_sets_attributes(monkeypatch, tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        export={},
        sample_split={},
        run_id=None,
        portfolio={"cost_model": {"per_trade_bps": 5.0, "half_spread_bps": 0}},
    )
    returns = pd.DataFrame({"Date": ["2020-01-31"], "A": [0.1]})
    monkeypatch.chdir(tmp_path)

    metrics = pd.DataFrame({"value": [1.0]})
    details = {
        "portfolio_user_weight": {"series": [0.5]},
        "benchmarks": {"benchmark": pd.Series([0.1], name="bench")},
        "weights_user_weight": pd.Series([0.4], name="weights"),
    }
    run_result = RunResult(metrics, details, 7, {})

    monkeypatch.setattr(owned, "run_simulation", lambda *_: run_result)
    monkeypatch.setattr(
        owned.run_logging,
        "get_default_log_path",
        lambda run_id: tmp_path / f"{run_id}.json",
    )

    logs: list[str] = []
    monkeypatch.setattr(
        owned,
        "maybe_log_step",
        lambda *_args, **_kwargs: logs.append("logged"),
    )

    handled: list[str] = []
    monkeypatch.setattr(
        owned,
        "_handle_exports",
        lambda *_args, **_kwargs: handled.append("exports"),
    )

    bundles: list[Path] = []

    def fake_write_bundle(*args, **_kwargs):  # type: ignore[override]
        bundles.append(Path(args[3]))

    monkeypatch.setattr(owned, "_write_bundle", fake_write_bundle)
    monkeypatch.setattr(owned, "working_run_id", lambda *_args: "abcdef123456")

    result, run_id, log_path = owned._run_pipeline(
        cfg,
        returns,
        source_path=tmp_path / "returns.csv",
        log_file=None,
        structured_log=True,
        bundle=tmp_path / "bundle.zip",
    )

    assert isinstance(result, RunResult)
    assert run_id == "abcdef123456"
    assert log_path == tmp_path / "abcdef123456.json"
    assert hasattr(result, "portfolio")
    assert hasattr(result, "benchmark")
    assert hasattr(result, "weights")
    assert cfg.run_id == run_id
    assert logs
    assert handled
    assert bundles == [tmp_path / "bundle.zip"]


def test_run_pipeline_handles_non_dict_details(monkeypatch, tmp_path: Path) -> None:
    class FussyCfg:
        def __init__(self) -> None:
            object.__setattr__(self, "export", {})
            object.__setattr__(self, "sample_split", {})
            object.__setattr__(
                self,
                "portfolio",
                {"cost_model": {"per_trade_bps": 1.0, "half_spread_bps": 0}},
            )

        def __setattr__(self, name: str, value: object) -> None:
            if name == "run_id":
                raise RuntimeError("cannot set run_id")
            object.__setattr__(self, name, value)

    cfg = FussyCfg()
    returns = pd.DataFrame({"Date": ["2020-01-31"], "A": [0.1]})
    run_result = RunResult(pd.DataFrame(), "summary", 5, {})
    monkeypatch.chdir(tmp_path)

    events: list[str] = []

    def record_event(*args, **kwargs) -> None:
        events.append(args[2] if len(args) >= 3 else kwargs.get("event", ""))

    monkeypatch.setattr(owned, "run_simulation", lambda *_: run_result)
    monkeypatch.setattr(owned, "maybe_log_step", record_event)
    monkeypatch.setattr(owned, "_handle_exports", lambda *_a, **_k: None)

    result, run_id, log_path = owned._run_pipeline(
        cfg,
        returns,
        source_path=None,
        log_file=None,
        structured_log=False,
        bundle=None,
    )

    assert isinstance(result, RunResult)
    assert result.details == "summary"
    assert len(run_id) == 12
    assert log_path is None
    assert "summary_render" in events
    assert getattr(result, "portfolio", None) is None


def test_adjust_for_scenario_rejects_unknown() -> None:
    cfg = SimpleNamespace(sample_split={})

    with pytest.raises(TrendCLIError):
        _adjust_for_scenario(cfg, "unknown")


def test_prepare_export_config_partial_updates(tmp_path: Path) -> None:
    cfg = SimpleNamespace(export={"directory": "existing"})

    owned._prepare_export_config(cfg, None, ["csv"])

    assert cfg.export == {"directory": "existing", "formats": ["csv"]}

    owned._prepare_export_config(cfg, tmp_path, None)

    assert cfg.export == {"directory": str(tmp_path), "formats": ["csv"]}


def test_prepare_export_config_creates_export_attribute(tmp_path: Path) -> None:
    cfg = SimpleNamespace()

    owned._prepare_export_config(cfg, tmp_path, ["json"])

    assert cfg.export == {"directory": str(tmp_path), "formats": ["json"]}


def test_handle_exports_defaults_and_non_excel(monkeypatch, tmp_path: Path) -> None:
    cfg = SimpleNamespace(export={})
    metrics = pd.DataFrame({"value": [1.0]})
    result = RunResult(metrics, {"details": {}}, 1, {})

    monkeypatch.setattr(owned, "DEFAULT_OUTPUT_DIRECTORY", str(tmp_path / "exports"))
    monkeypatch.setattr(owned, "DEFAULT_OUTPUT_FORMATS", ("csv", "json"))

    recorded: dict[str, object] = {}

    def fake_export_data(data, path, formats):  # type: ignore[override]
        recorded["data"] = data
        recorded["path"] = path
        recorded["formats"] = tuple(formats)

    monkeypatch.setattr(owned.export, "export_data", fake_export_data)
    monkeypatch.setattr(owned.export, "make_summary_formatter", lambda *_: None)

    owned._handle_exports(cfg, result, structured_log=False, run_id="abc123")

    assert recorded["formats"] == ("csv", "json")
    assert Path(recorded["path"]) == tmp_path / "exports" / "analysis"


@pytest.mark.parametrize(
    "export_settings",
    [
        {"directory": "", "formats": ["csv"]},
        {"directory": "configured", "formats": []},
        {"directory": None, "formats": ["csv"]},
        {"directory": "configured", "formats": None},
    ],
)
def test_handle_exports_requires_both_directory_and_formats(monkeypatch, export_settings) -> None:
    cfg = SimpleNamespace(export=export_settings)
    result = RunResult(pd.DataFrame(), {}, 1, {})

    events: list[str] = []
    monkeypatch.setattr(owned, "maybe_log_step", lambda *a, **k: events.append("x"))

    owned._handle_exports(cfg, result, structured_log=True, run_id="rid")

    assert events == []


@pytest.mark.parametrize("supplied", ["directory", "formats"])
def test_handle_exports_partial_settings_preserve_supplied_value(monkeypatch, tmp_path, supplied):
    settings = {"directory": str(tmp_path / "configured"), "formats": ["json"]}
    cfg = SimpleNamespace(export={supplied: settings[supplied]})
    result = RunResult(pd.DataFrame({"value": [1.0]}), {}, 1, {})
    default_directory = tmp_path / "default"
    monkeypatch.setattr(owned, "DEFAULT_OUTPUT_DIRECTORY", str(default_directory))
    monkeypatch.setattr(owned, "DEFAULT_OUTPUT_FORMATS", ("csv",))
    recorded = {}

    def fake_export_data(data, path, formats):
        recorded.update(path=Path(path), formats=list(formats))

    monkeypatch.setattr(owned.export, "export_data", fake_export_data)
    owned._handle_exports(cfg, result, structured_log=False, run_id="partial")

    expected_directory = (
        Path(settings["directory"]) if supplied == "directory" else default_directory
    )
    assert recorded["path"] == expected_directory / "analysis"
    assert recorded["formats"] == (["csv"] if supplied == "directory" else ["json"])
    assert cfg.export == {supplied: settings[supplied]}


def test_write_bundle_appends_filename(monkeypatch, tmp_path: Path, capsys) -> None:
    cfg = SimpleNamespace(__dict__={"a": 1})
    result = RunResult(pd.DataFrame(), {}, 1, {})

    captured: dict[str, object] = {}

    def fake_export_bundle(res, path):  # type: ignore[override]
        captured["result"] = res
        captured["path"] = path

    from trend_analysis.export import bundle as export_bundle_mod

    monkeypatch.setattr(export_bundle_mod, "export_bundle", fake_export_bundle)
    monkeypatch.setattr(owned, "maybe_log_step", lambda *a, **k: None)

    bundle_dir = tmp_path / "artifacts"
    bundle_dir.mkdir()

    owned._write_bundle(cfg, result, tmp_path / "source.csv", bundle_dir, True, "run42")

    out = capsys.readouterr().out
    expected_path = (bundle_dir / "analysis_bundle.zip").resolve()
    assert f"Bundle written: {expected_path}" in out
    assert captured["path"] == expected_path
    assert getattr(result, "input_path") == tmp_path / "source.csv"
    assert getattr(result, "config") == cfg.__dict__


def test_write_bundle_accepts_explicit_file(monkeypatch, tmp_path: Path, capsys) -> None:
    cfg = SimpleNamespace(__dict__={"key": "value"})
    result = RunResult(pd.DataFrame(), {}, 1, {})

    recorded: dict[str, Path] = {}

    from trend_analysis.export import bundle as export_bundle_mod

    monkeypatch.setattr(
        export_bundle_mod,
        "export_bundle",
        lambda res, path: recorded.update(result=res, path=path),
    )
    monkeypatch.setattr(owned, "maybe_log_step", lambda *a, **k: None)

    bundle_file = tmp_path / "custom_bundle.zip"
    owned._write_bundle(cfg, result, None, bundle_file, False, "run00")

    out = capsys.readouterr().out
    assert f"Bundle written: {bundle_file.resolve()}" in out
    assert recorded["path"] == bundle_file.resolve()
    assert getattr(result, "config") == cfg.__dict__
    assert getattr(result, "input_path", None) is None


def test_print_summary_emits_cache_stats(monkeypatch, capsys) -> None:
    result = RunResult(pd.DataFrame(), {"details": {}}, 1, {})
    cfg = SimpleNamespace(sample_split={"in_start": "2020-01", "out_end": "2020-12"})

    monkeypatch.setattr(owned.export, "format_summary_text", lambda *a: "Summary text")
    monkeypatch.setattr(owned, "extract_cache_stats", lambda *_: {"hits": 3})

    owned._print_summary(cfg, result)

    out = capsys.readouterr().out
    assert "Summary text" in out
    assert "Cache statistics" in out


def test_print_summary_skips_empty_cache_stats(monkeypatch, capsys) -> None:
    result = RunResult(pd.DataFrame(), {"details": {}}, 1, {})
    cfg = SimpleNamespace(sample_split={})

    monkeypatch.setattr(owned.export, "format_summary_text", lambda *a: "Summary text")
    monkeypatch.setattr(owned, "extract_cache_stats", lambda *_: {})

    owned._print_summary(cfg, result)

    out = capsys.readouterr().out
    assert "Summary text" in out
    assert "Cache statistics" not in out


def test_write_report_files_creates_expected_outputs(monkeypatch, tmp_path: Path) -> None:
    metrics = pd.DataFrame({"value": [1.0]})
    result = RunResult(metrics, {"details": {}}, 1, {})
    cfg = SimpleNamespace(sample_split={})

    monkeypatch.setattr(owned.export, "format_summary_text", lambda *a: "Report summary")

    owned._write_report_files(tmp_path, cfg, result, run_id="run7")

    metrics_path = tmp_path / "metrics_run7.csv"
    summary_path = tmp_path / "summary_run7.txt"
    details_path = tmp_path / "details_run7.json"

    assert metrics_path.exists()
    assert summary_path.read_text(encoding="utf-8") == "Report summary"
    assert json.loads(details_path.read_text(encoding="utf-8")) == {"details": {}}


def test_resolve_report_output_path_with_directory(tmp_path: Path) -> None:
    out_dir = tmp_path / "reports"
    out_dir.mkdir()

    resolved = owned._resolve_report_output_path(str(out_dir), None, "run01")

    assert resolved == out_dir / "trend_report_run01.html"


def test_resolve_report_output_path_without_suffix(tmp_path: Path) -> None:
    target = tmp_path / "custom"

    resolved = owned._resolve_report_output_path(str(target), tmp_path, "run02")

    assert resolved == target / "trend_report_run02.html"


def test_confirm_risky_patch_requires_no_confirm_when_non_tty(monkeypatch) -> None:
    patch = _risky_patch()
    monkeypatch.setattr(nl_owned.sys.stdin, "isatty", lambda: False)

    with pytest.raises(TrendCLIError) as excinfo:
        _confirm_risky_patch(patch, no_confirm=False)

    assert "Risky changes detected" in str(excinfo.value)
    assert "--no-confirm" in str(excinfo.value)


def test_confirm_risky_patch_cancels_on_decline(monkeypatch) -> None:
    patch = _risky_patch()
    monkeypatch.setattr(nl_owned.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")

    with pytest.raises(TrendCLIError) as excinfo:
        _confirm_risky_patch(patch, no_confirm=False)

    assert "Update cancelled" in str(excinfo.value)


def test_confirm_risky_patch_skips_prompt_when_no_confirm(monkeypatch) -> None:
    patch = _risky_patch()
    monkeypatch.setattr(nl_owned.sys.stdin, "isatty", lambda: False)

    _confirm_risky_patch(patch, no_confirm=True)


def test_json_default_handles_known_types(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1]})
    series = df["a"]
    path = tmp_path / "file.txt"

    assert owned._json_default(df)["a"][0] == 1
    assert owned._json_default(series)[0] == 1
    assert owned._json_default(path) == str(path)

    with pytest.raises(TypeError):
        owned._json_default(123)


def test_main_handles_file_not_found(monkeypatch, tmp_path: Path, capsys) -> None:
    def fake_load_configuration(path: str):  # type: ignore[override]
        raise FileNotFoundError(path)

    monkeypatch.setattr(cli, "_load_configuration", fake_load_configuration)

    exit_code = cli.main(["run", "--config", str(tmp_path / "missing.yml")])

    assert exit_code == 2
    assert "Error:" in capsys.readouterr().err


def test_main_reports_unknown_command(monkeypatch, capsys) -> None:
    parser = SimpleNamespace(
        parse_known_args=lambda _argv: (
            SimpleNamespace(subcommand="mystery", config="cfg.yml"),
            [],
        )
    )

    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    monkeypatch.setattr(
        cli,
        "_load_configuration",
        lambda path: (Path(path), SimpleNamespace(data={"csv_path": "returns.csv"})),
    )
    monkeypatch.setattr(cli, "_resolve_returns_path", lambda *_args: Path("returns.csv"))
    monkeypatch.setattr(cli, "_ensure_dataframe", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(cli, "_determine_seed", lambda *_args: 0)

    exit_code = cli.main(["mystery", "--config", "cfg.yml"])

    assert exit_code == 2
    assert "Unknown command" in capsys.readouterr().err


def test_report_export_uses_effective_windows_for_demo_multi_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openpyxl

    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "demo.yml")
    df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, df)

    period_results = result.details["period_results"]
    expected_in_start = min(pd.Timestamp(p["period"][0]) for p in period_results).strftime("%Y-%m")
    expected_in_end = max(pd.Timestamp(p["period"][1]) for p in period_results).strftime("%Y-%m")
    expected_out_start = min(pd.Timestamp(p["period"][2]) for p in period_results).strftime("%Y-%m")
    expected_out_end = max(pd.Timestamp(p["period"][3]) for p in period_results).strftime("%Y-%m")

    summary_text = owned._summary_text(cfg, result.details)
    assert f"In:  {expected_in_start} → {expected_in_end}" in summary_text
    assert f"Out: {expected_out_start} → {expected_out_end}" in summary_text
    assert "Out: 2023-01" not in summary_text
    assert "In:  2015-01" not in summary_text

    cfg.export = {
        "directory": str(tmp_path),
        "formats": ["xlsx"],
        "filename": "demo_analysis",
    }
    owned._handle_exports(cfg, result, structured_log=False, run_id="demo-cli-win")

    wb = openpyxl.load_workbook(tmp_path / "demo_analysis.xlsx", data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == f"In:  {expected_in_start} → {expected_in_end}"
    assert ws["A3"].value == f"Out: {expected_out_start} → {expected_out_end}"
    assert "2023-01" not in str(ws["A3"].value)

    # Confirm report_export itself passes resolved multi-period bounds, not sample_split.
    captured: list[tuple[str, str, str, str]] = []
    monkeypatch.setattr(
        owned.export,
        "format_summary_text",
        lambda _details, in_s, in_e, out_s, out_e: (
            captured.append((in_s, in_e, out_s, out_e)) or "ok"
        ),
    )
    owned._summary_text(cfg, result.details)
    assert captured == [(expected_in_start, expected_in_end, expected_out_start, expected_out_end)]

    formatter_captured: list[tuple[str, str, str, str]] = []
    monkeypatch.setattr(
        owned.export,
        "make_summary_formatter",
        lambda _details, in_s, in_e, out_s, out_e: (
            formatter_captured.append((in_s, in_e, out_s, out_e)) or (lambda *_a: None)
        ),
    )
    monkeypatch.setattr(owned.export, "export_to_excel", lambda *_a, **_k: None)
    owned._handle_exports(cfg, result, structured_log=False, run_id="demo-cli-args")
    assert formatter_captured == [
        (expected_in_start, expected_in_end, expected_out_start, expected_out_end)
    ]


def test_report_export_preserves_sample_split_for_single_period(tmp_path: Path) -> None:
    import openpyxl

    from trend_analysis.api import run_simulation
    from trend_analysis.config import load_config
    from trend_analysis.data import load_csv

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "single_period.yml")
    df = load_csv(str(root / "demo" / "demo_returns.csv"))
    result = run_simulation(cfg, df)

    summary_text = owned._summary_text(cfg, result.details)
    assert "In:  2015-01 → 2022-12" in summary_text
    assert "Out: 2023-01 → 2024-12" in summary_text

    cfg.export = {
        "directory": str(tmp_path),
        "formats": ["xlsx"],
        "filename": "single_analysis",
    }
    owned._handle_exports(cfg, result, structured_log=False, run_id="single-cli-win")

    wb = openpyxl.load_workbook(tmp_path / "single_analysis.xlsx", data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == "In:  2015-01 → 2022-12"
    assert ws["A3"].value == "Out: 2023-01 → 2024-12"


def test_main_report_demo_multi_period_windows_across_html_text_and_workbook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import openpyxl

    monkeypatch.setenv("TREND_DISABLE_PERF_LOGS", "1")
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "report_out"
    html_path = tmp_path / "demo_report.html"

    exit_code = cli.main(
        [
            "report",
            "--config",
            str(root / "config" / "demo.yml"),
            "--returns",
            str(root / "demo" / "demo_returns.csv"),
            "--out",
            str(out_dir),
            "--output",
            str(html_path),
            "--formats",
            "xlsx",
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out

    details_files = list(out_dir.glob("details_*.json"))
    assert len(details_files) == 1
    details_payload = json.loads(details_files[0].read_text(encoding="utf-8"))
    period_results = details_payload["period_results"]
    assert len(period_results) == 4
    expected_in_start = min(pd.Timestamp(p["period"][0]) for p in period_results).strftime("%Y-%m")
    expected_in_end = max(pd.Timestamp(p["period"][1]) for p in period_results).strftime("%Y-%m")
    expected_out_start = min(pd.Timestamp(p["period"][2]) for p in period_results).strftime("%Y-%m")
    expected_out_end = max(pd.Timestamp(p["period"][3]) for p in period_results).strftime("%Y-%m")
    assert (expected_in_start, expected_in_end) == ("2018-01", "2023-12")
    assert (expected_out_start, expected_out_end) == ("2021-01", "2024-12")

    assert f"In:  {expected_in_start} → {expected_in_end}" in stdout
    assert f"Out: {expected_out_start} → {expected_out_end}" in stdout
    assert "Out: 2023-01" not in stdout
    assert "In:  2015-01" not in stdout

    html = html_path.read_text(encoding="utf-8")
    assert f"In-sample window</th><td>{expected_in_start} → {expected_in_end}</td>" in html
    assert f"Out-of-sample window</th><td>{expected_out_start} → {expected_out_end}</td>" in html
    assert "2023-01 → 2024-12" not in html
    assert "2015-01 → 2022-12" not in html

    summary_files = list(out_dir.glob("summary_*.txt"))
    assert len(summary_files) == 1
    summary_text = summary_files[0].read_text(encoding="utf-8")
    assert f"In:  {expected_in_start} → {expected_in_end}" in summary_text
    assert f"Out: {expected_out_start} → {expected_out_end}" in summary_text
    assert "Out: 2023-01" not in summary_text
    assert "In:  2015-01" not in summary_text

    wb = openpyxl.load_workbook(out_dir / "analysis.xlsx", data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == f"In:  {expected_in_start} → {expected_in_end}"
    assert ws["A3"].value == f"Out: {expected_out_start} → {expected_out_end}"
    assert "2023-01" not in str(ws["A3"].value)


def test_main_report_single_period_windows_across_html_text_and_workbook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import openpyxl

    monkeypatch.setenv("TREND_DISABLE_PERF_LOGS", "1")
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "single_report_out"
    html_path = tmp_path / "single_report.html"

    exit_code = cli.main(
        [
            "report",
            "--config",
            str(root / "config" / "single_period.yml"),
            "--returns",
            str(root / "demo" / "demo_returns.csv"),
            "--out",
            str(out_dir),
            "--output",
            str(html_path),
            "--formats",
            "xlsx",
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "In:  2015-01 → 2022-12" in stdout
    assert "Out: 2023-01 → 2024-12" in stdout

    html = html_path.read_text(encoding="utf-8")
    assert "In-sample window</th><td>2015-01 → 2022-12</td>" in html
    assert "Out-of-sample window</th><td>2023-01 → 2024-12</td>" in html

    summary_files = list(out_dir.glob("summary_*.txt"))
    assert len(summary_files) == 1
    summary_text = summary_files[0].read_text(encoding="utf-8")
    assert "In:  2015-01 → 2022-12" in summary_text
    assert "Out: 2023-01 → 2024-12" in summary_text

    wb = openpyxl.load_workbook(out_dir / "analysis.xlsx", data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == "In:  2015-01 → 2022-12"
    assert ws["A3"].value == "Out: 2023-01 → 2024-12"


def test_report_export_uses_result_period_results_fallback_without_mutating_details(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import openpyxl

    from trend_analysis.api import RunResult

    period_results = [
        {"period": ("2018-01-31", "2020-12-31", "2021-01-31", "2021-12-31")},
        {"period": ("2021-01-31", "2023-12-31", "2024-01-31", "2024-12-31")},
    ]
    result = RunResult(
        metrics=pd.DataFrame({"sharpe": [1.0]}, index=["Mgr_01"]),
        details={},
        seed=42,
        environment={},
        period_results=period_results,
        period_count=len(period_results),
    )
    cfg = SimpleNamespace(
        sample_split={
            "in_start": "2015-01",
            "in_end": "2022-12",
            "out_start": "2023-01",
            "out_end": "2024-12",
        },
        multi_period={"frequency": "ME", "start": "2018-01", "end": "2024-12"},
        export={
            "directory": str(tmp_path),
            "formats": ["xlsx"],
            "filename": "fallback_analysis",
        },
    )

    owned._print_summary(cfg, result)
    stdout = capsys.readouterr().out
    assert "In:  2018-01 → 2023-12" in stdout
    assert "Out: 2021-01 → 2024-12" in stdout
    assert "Out: 2023-01" not in stdout
    assert result.details == {}

    owned._write_report_files(tmp_path, cfg, result, run_id="fallback-win")
    summary_text = (tmp_path / "summary_fallback-win.txt").read_text(encoding="utf-8")
    assert "In:  2018-01 → 2023-12" in summary_text
    assert "Out: 2021-01 → 2024-12" in summary_text
    assert "Out: 2023-01" not in summary_text
    assert result.details == {}

    owned._handle_exports(cfg, result, structured_log=False, run_id="fallback-win")
    wb = openpyxl.load_workbook(tmp_path / "fallback_analysis.xlsx", data_only=True)
    ws = wb["summary"]
    assert ws["A2"].value == "In:  2018-01 → 2023-12"
    assert ws["A3"].value == "Out: 2021-01 → 2024-12"
    assert "2023-01" not in str(ws["A3"].value)
    assert result.details == {}
