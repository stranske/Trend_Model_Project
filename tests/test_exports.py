import json

import numpy as np
import pandas as pd
import pytest

import trend_analysis.export as export_module
from trend_analysis.export import (
    FORMATTERS_EXCEL,
    execution_metrics_frame,
    export_data,
    export_execution_metrics,
    export_to_excel,
    export_to_csv,
    export_to_json,
    manager_contrib_table,
    metrics_frame_for_export,
    register_formatter_excel,
    reset_formatters_excel,
)
from trend_analysis.stages.portfolio import _Stats


def test_metrics_frame_for_export_keeps_portfolio_row_labels():
    metrics = pd.DataFrame({"cagr": [0.1]}, index=["FundA"])
    ew = _Stats(0.11, 0.2, 1.0, 1.0, -0.1, 0.5)
    user = _Stats(0.15, 0.18, 1.2, 1.1, -0.08, 0.6)
    frame = metrics_frame_for_export(
        metrics,
        {"out_ew_stats": ew, "out_user_stats": user},
    )
    assert {"FundA", "equal_weight", "user_weight"}.issubset(set(frame.index))
    assert frame.loc["equal_weight", "cagr"] == pytest.approx(0.11)
    assert frame.loc["user_weight", "cagr"] == pytest.approx(0.15)


def test_metrics_export_includes_row_identifier(tmp_path):
    label_col = "fund"
    multi = pd.DataFrame(
        {"cagr": [0.1, 0.2], "sharpe": [1.0, 1.1]},
        index=pd.Index(["FundA", "FundB"], name=label_col),
    )
    export_data({"metrics": multi}, str(tmp_path / "multi"), formats=["csv", "json", "txt", "xlsx"])

    csv_df = pd.read_csv(tmp_path / "multi_metrics.csv")
    assert label_col in csv_df.columns
    assert list(csv_df[label_col]) == ["FundA", "FundB"]

    json_records = json.loads((tmp_path / "multi_metrics.json").read_text(encoding="utf-8"))
    assert [row[label_col] for row in json_records] == ["FundA", "FundB"]

    multi_txt = (tmp_path / "multi_metrics.txt").read_text(encoding="utf-8")
    assert "FundA" in multi_txt and "FundB" in multi_txt

    xlsx_df = pd.read_excel(tmp_path / "multi.xlsx", sheet_name="metrics")
    assert label_col in xlsx_df.columns
    assert list(xlsx_df[label_col]) == ["FundA", "FundB"]

    portfolio = pd.DataFrame(
        {"cagr": [0.15], "sharpe": [1.2]},
        index=pd.Index(["equal_weight"]),
    )
    export_data({"metrics": portfolio}, str(tmp_path / "single"), formats=["csv", "json", "txt"])

    csv_single = pd.read_csv(tmp_path / "single_metrics.csv")
    assert "name" in csv_single.columns
    assert csv_single["name"].iloc[0] == "equal_weight"

    json_single = json.loads((tmp_path / "single_metrics.json").read_text(encoding="utf-8"))
    assert json_single[0]["name"] == "equal_weight"

    single_txt = (tmp_path / "single_metrics.txt").read_text(encoding="utf-8")
    assert "equal_weight" in single_txt

    ew = _Stats(0.11, 0.2, 1.0, 1.0, -0.1, 0.5)
    user = _Stats(0.15, 0.18, 1.2, 1.1, -0.08, 0.6)
    combined = metrics_frame_for_export(
        multi,
        {"out_ew_stats": ew, "out_user_stats": user},
    )
    export_data({"metrics": combined}, str(tmp_path / "portfolio"), formats=["csv", "json"])

    csv_port = pd.read_csv(tmp_path / "portfolio_metrics.csv")
    assert list(csv_port["fund"]) == ["FundA", "FundB", "equal_weight", "user_weight"]

    json_port = json.loads((tmp_path / "portfolio_metrics.json").read_text(encoding="utf-8"))
    assert [row["fund"] for row in json_port] == [
        "FundA",
        "FundB",
        "equal_weight",
        "user_weight",
    ]


def test_metrics_frame_for_export_preserves_float_dtypes():
    metrics = pd.DataFrame(
        {"cagr": [0.1], "sharpe": [1.0]},
        index=pd.Index(["FundA"], name="fund"),
    )
    ew = _Stats(0.11, 0.2, 1.0, 1.0, -0.1, 0.5)
    frame = metrics_frame_for_export(metrics, {"out_ew_stats": ew})
    assert "equal_weight" in frame.index
    for col in frame.columns:
        assert pd.api.types.is_float_dtype(frame[col]), col
    assert frame.loc["equal_weight", "cagr"] == pytest.approx(0.11)


def test_metrics_export_handles_label_column_collisions(tmp_path):
    same = pd.DataFrame(
        {"fund": ["A", "B"], "cagr": [0.1, 0.2]},
        index=pd.Index(["A", "B"], name="fund"),
    )
    different = pd.DataFrame(
        {"fund": ["X", "Y"], "cagr": [0.1, 0.2]},
        index=pd.Index(["A", "B"], name="fund"),
    )
    unnamed = pd.DataFrame(
        {"name": ["X", "Y"], "cagr": [0.1, 0.2]},
        index=pd.Index(["A", "B"]),
    )
    export_data(
        {"metrics": same, "metrics_diff": different, "metrics_unnamed": unnamed},
        str(tmp_path / "coll"),
        formats=["csv", "json", "txt"],
    )

    same_csv = pd.read_csv(tmp_path / "coll_metrics.csv")
    assert list(same_csv.columns) == ["fund", "cagr"]
    assert list(same_csv["fund"]) == ["A", "B"]

    diff_csv = pd.read_csv(tmp_path / "coll_metrics_diff.csv")
    assert list(diff_csv.columns) == ["fund_index", "fund", "cagr"]
    assert list(diff_csv["fund_index"]) == ["A", "B"]
    assert list(diff_csv["fund"]) == ["X", "Y"]

    unnamed_csv = pd.read_csv(tmp_path / "coll_metrics_unnamed.csv")
    assert list(unnamed_csv.columns) == ["row_label", "name", "cagr"]
    assert list(unnamed_csv["row_label"]) == ["A", "B"]

    diff_json = json.loads((tmp_path / "coll_metrics_diff.json").read_text(encoding="utf-8"))
    assert [row["fund_index"] for row in diff_json] == ["A", "B"]
    assert [row["fund"] for row in diff_json] == ["X", "Y"]
    unnamed_json = json.loads((tmp_path / "coll_metrics_unnamed.json").read_text(encoding="utf-8"))
    assert [row["row_label"] for row in unnamed_json] == ["A", "B"]

    multi_same = pd.DataFrame(
        {"name": ["A|x", "B|y"], "cagr": [0.1, 0.2]},
        index=pd.MultiIndex.from_tuples([("A", "x"), ("B", "y")], names=["fund", "leg"]),
    )
    export_data({"metrics": multi_same}, str(tmp_path / "multi"), formats=["csv", "json"])
    multi_csv = pd.read_csv(tmp_path / "multi_metrics.csv")
    assert list(multi_csv.columns) == ["name", "cagr"]
    assert list(multi_csv["name"]) == ["A|x", "B|y"]
    multi_json = json.loads((tmp_path / "multi_metrics.json").read_text(encoding="utf-8"))
    assert [row["name"] for row in multi_json] == ["A|x", "B|y"]
    assert "row_label" not in multi_csv.columns


def test_non_metrics_frames_do_not_gain_row_label_column(tmp_path):
    returns = pd.DataFrame({"r": [0.1, 0.2]}, index=pd.Index(["d1", "d2"], name="date"))
    export_data({"returns": returns}, str(tmp_path / "ret"), formats=["csv", "json", "txt", "xlsx"])

    assert list(pd.read_csv(tmp_path / "ret_returns.csv").columns) == ["r"]
    records = json.loads((tmp_path / "ret_returns.json").read_text(encoding="utf-8"))
    assert list(records[0]) == ["r"]
    assert "date" not in (tmp_path / "ret_returns.txt").read_text(encoding="utf-8")
    assert list(pd.read_excel(tmp_path / "ret.xlsx", sheet_name="returns").columns) == ["r"]


def test_row_label_insertion_limited_to_metrics_keys(tmp_path):
    """Row-label columns are added only for ``metrics`` and ``metrics_*`` export keys."""
    fund_metrics = pd.DataFrame({"cagr": [0.1]}, index=pd.Index(["FundA"], name="fund"))
    returns = pd.DataFrame({"r": [0.2]}, index=pd.Index(["d1"], name="date"))
    export_data(
        {"metrics": fund_metrics, "metrics_phase": fund_metrics.copy(), "returns": returns},
        str(tmp_path / "scoped"),
        formats=["csv", "json"],
    )

    for key in ("metrics", "metrics_phase"):
        csv_df = pd.read_csv(tmp_path / f"scoped_{key}.csv")
        assert list(csv_df.columns) == ["fund", "cagr"]
        records = json.loads((tmp_path / f"scoped_{key}.json").read_text(encoding="utf-8"))
        assert list(records[0]) == ["fund", "cagr"]

    returns_csv = pd.read_csv(tmp_path / "scoped_returns.csv")
    assert list(returns_csv.columns) == ["r"]
    returns_json = json.loads((tmp_path / "scoped_returns.json").read_text(encoding="utf-8"))
    assert list(returns_json[0]) == ["r"]


def test_non_metrics_export_survives_index_column_name_collision(tmp_path):
    """Non-metrics keys must not run row-label insertion (index name == column name)."""
    frame = pd.DataFrame({"r": [1.0]}, index=pd.Index(["d"], name="r"))
    export_to_json({"returns": frame}, str(tmp_path / "x_exp"))
    records = json.loads((tmp_path / "x_exp_returns.json").read_text(encoding="utf-8"))
    assert records == [{"r": 1.0}]
    export_to_csv({"returns": frame}, str(tmp_path / "x_csv"))
    csv_df = pd.read_csv(tmp_path / "x_csv_returns.csv")
    assert list(csv_df.columns) == ["r"]
    assert csv_df["r"].iloc[0] == pytest.approx(1.0)
    export_module.export_to_txt({"returns": frame}, str(tmp_path / "x_txt"))
    txt = (tmp_path / "x_txt_returns.txt").read_text(encoding="utf-8")
    assert "d" not in txt.splitlines()[0]
    export_to_excel({"returns": frame}, str(tmp_path / "x_xlsx") + ".xlsx")
    xlsx_df = pd.read_excel(tmp_path / "x_xlsx.xlsx", sheet_name="returns")
    assert list(xlsx_df.columns) == ["r"]
    assert xlsx_df["r"].iloc[0] == pytest.approx(1.0)


def test_export_data(tmp_path):
    df1 = pd.DataFrame({"A": [1, 2]})
    df2 = pd.DataFrame({"B": [3, 4]})
    data = {"sheet1": df1, "sheet2": df2}
    out = tmp_path / "report"
    export_data(data, str(out), formats=["xlsx", "csv", "json", "txt"])

    assert (tmp_path / "report.xlsx").exists()
    assert (tmp_path / "report_sheet1.csv").exists()
    assert (tmp_path / "report_sheet2.csv").exists()
    assert (tmp_path / "report_sheet1.json").exists()
    assert (tmp_path / "report_sheet2.json").exists()
    assert (tmp_path / "report_sheet1.txt").exists()
    assert (tmp_path / "report_sheet2.txt").exists()

    read = pd.read_csv(tmp_path / "report_sheet1.csv")
    pd.testing.assert_frame_equal(read, df1)


def test_export_data_xlsx_format(tmp_path):
    df = pd.DataFrame({"A": [1]})
    data = {"sheet": df}
    out = tmp_path / "alias"
    export_data(data, str(out), formats=["xlsx"])
    assert (tmp_path / "alias.xlsx").exists()


def test_export_data_rejects_retired_excel_alias(tmp_path):
    with pytest.raises(ValueError, match="Unsupported format: excel"):
        export_data(
            {"sheet": pd.DataFrame({"A": [1]})},
            str(tmp_path / "retired"),
            formats=["excel"],
        )


def test_export_to_excel_formatters(tmp_path):
    reset_formatters_excel()

    calls: list[str] = []

    @register_formatter_excel("sheet1")
    def fmt1(ws, wb):
        calls.append("fmt1")

    def default(ws, wb):
        calls.append("default")

    df1 = pd.DataFrame({"A": [1]})
    df2 = pd.DataFrame({"B": [2]})
    summary = pd.DataFrame({"C": [3]})
    export_to_excel(
        {"sheet1": df1, "sheet2": df2, "summary": summary},
        str(tmp_path / "out.xlsx"),
        default_sheet_formatter=default,
    )

    # ``default_sheet_formatter`` is reserved for the narrative summary sheet only
    # so tabular exports such as ``data_quality`` keep plain DataFrame rendering.
    assert calls == ["fmt1", "default"]


def test_reset_formatters_excel():
    reset_formatters_excel()

    @register_formatter_excel("foo")
    def fmt(ws, wb):
        pass

    assert "foo" in FORMATTERS_EXCEL
    reset_formatters_excel()
    assert FORMATTERS_EXCEL == {}


def test_execution_metrics_frame_builds_labels_and_nan():
    results = [
        {
            "period": ("2024-01", "2024-06", "2024-07", "2024-12"),
            "turnover": 0.15,
            "transaction_cost": 0.002,
        },
        {
            "turnover": None,
        },
    ]

    frame = execution_metrics_frame(results)

    expected = pd.DataFrame(
        {
            "Period": ["2024-12", "period_2"],
            "Turnover": [0.15, np.nan],
            "Transaction Cost": [0.002, np.nan],
        }
    )

    pd.testing.assert_frame_equal(frame, expected)


def test_execution_metrics_frame_empty_results():
    frame = execution_metrics_frame([])
    assert frame.empty
    assert list(frame.columns) == ["Period", "Turnover", "Transaction Cost"]


def test_export_execution_metrics_delegates(monkeypatch):
    results_list = [
        {
            "period": ("2024-01", "2024-06", "2024-07", "2024-12"),
            "turnover": 0.1,
            "transaction_cost": 0.001,
        }
    ]
    captured: dict[str, object] = {}

    def fake_export_data(data, output_path, *, formats):
        captured["data"] = data
        captured["output_path"] = output_path
        captured["formats"] = tuple(formats)

    monkeypatch.setattr(export_module, "export_data", fake_export_data)

    export_execution_metrics((res for res in results_list), "out/report", formats=("csv", "json"))

    assert captured["output_path"] == "out/report"
    assert captured["formats"] == ("csv", "json")
    expected_df = execution_metrics_frame(results_list)
    actual_df = captured["data"]["execution_metrics"]
    assert isinstance(actual_df, pd.DataFrame)
    pd.testing.assert_frame_equal(actual_df, expected_df)


def test_manager_contrib_table_computes_participation():
    idx1 = pd.date_range("2024-01-31", periods=2, freq="ME")
    idx2 = pd.date_range("2024-03-31", periods=1, freq="ME")

    out1 = pd.DataFrame(
        {
            "FundA": [0.01, 0.02],
            "FundB": [0.005, 0.0],
            "FundSkip": [0.03, -0.01],
        },
        index=idx1,
    )
    out2 = pd.DataFrame(
        {
            "FundA": [0.015],
            "FundC": [0.04],
            "FundB": [0.02],
        },
        index=idx2,
    )

    results = [
        {
            "out_sample_scaled": out1,
            "fund_weights": {"FundA": 0.5, "FundB": 0.5, "FundSkip": 0.0},
        },
        {
            "out_sample_scaled": out2,
            "fund_weights": {"FundA": 0.6, "FundC": 0.4, "FundB": 0.0},
        },
    ]

    table = manager_contrib_table(results)

    assert list(table["Manager"]) == ["FundA", "FundC", "FundB"]

    expected_years = [3 / 12, 1 / 12, 2 / 12]
    assert table["Years"].tolist() == pytest.approx(expected_years)

    def cagr(values: list[float]) -> float:
        arr = np.array(values, dtype=float)
        gross = float(np.prod(1.0 + arr))
        periods = arr.size
        return gross ** (12.0 / periods) - 1.0

    expected_cagrs = [
        cagr([0.01, 0.02, 0.015]),
        cagr([0.04]),
        cagr([0.005, 0.0]),
    ]
    assert table["OOS CAGR"].tolist() == pytest.approx(expected_cagrs)

    # Compute contribution totals from test data to avoid magic numbers
    contrib_totals = {}
    for result in results:
        out_sample = result["out_sample_scaled"]
        weights = result["fund_weights"]
        for fund in out_sample.columns:
            contrib = (out_sample[fund] * weights.get(fund, 0.0)).sum()
            contrib_totals[fund] = contrib_totals.get(fund, 0.0) + contrib
    # Only include funds that appear in the output table
    contrib_totals = {k: contrib_totals[k] for k in ["FundA", "FundC", "FundB"]}
    total = sum(contrib_totals.values())
    expected_shares = [contrib_totals[name] / total for name in ["FundA", "FundC", "FundB"]]
    assert table["Contribution Share"].tolist() == pytest.approx(expected_shares)
    assert table["Contribution Share"].sum() == pytest.approx(1.0)


def test_manager_contrib_table_empty_results():
    table = manager_contrib_table([{"out_sample_scaled": pd.DataFrame(), "fund_weights": {}}])
    assert table.empty
    assert list(table.columns) == ["Manager", "Years", "OOS CAGR", "Contribution Share"]
