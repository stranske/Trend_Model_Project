import numpy as np
import pandas as pd
import pytest

from trend_analysis import metrics


def test_available_metrics_and_empty_like():
    assert "annual_return" in metrics.available_metrics()
    df = pd.DataFrame({"a": [0.1]})
    res = metrics._empty_like(df, "foo")
    assert isinstance(res, pd.Series)
    assert res.isna().all()


def test_check_shapes_mismatch():
    s = pd.Series([0.1, 0.2])
    df = pd.DataFrame({"a": [0.1, 0.2]})
    with pytest.raises(ValueError):
        metrics._check_shapes(df, s, "oops")


def test_max_drawdown_type_error():
    with pytest.raises(TypeError):
        metrics.max_drawdown([0.1, -0.1])  # type: ignore[arg-type]


@pytest.mark.parametrize("months", [7, 12])
@pytest.mark.parametrize("as_table", [False, True], ids=["series", "table"])
def test_ratio_of_constant_returns_is_empty(months: int, as_table: bool) -> None:
    constant = pd.Series(0.1, index=range(months))
    constant_issue = pd.Series(0.0178, index=range(months))
    offsets = np.arange(months, dtype=float)
    monthly_volatility = 0.0001
    low_volatility = pd.Series(0.01 + offsets * (monthly_volatility / offsets.std(ddof=1)))
    expected = ((1 + low_volatility).prod() ** (12 / months) - 1) / (
        monthly_volatility * np.sqrt(12)
    )

    if not as_table:
        assert np.isnan(metrics.sharpe_ratio(constant))
        assert np.isnan(metrics.sharpe_ratio(constant_issue))
        assert metrics.sharpe_ratio(low_volatility) == pytest.approx(expected)
        return

    table = pd.DataFrame(
        {
            "constant": constant,
            "constant_issue": constant_issue,
            "another_constant": constant * 7,
            "low_volatility": low_volatility,
        }
    )
    ratios = metrics.sharpe_ratio(table)
    assert isinstance(ratios, pd.Series)
    assert ratios[["constant", "constant_issue", "another_constant"]].isna().all()
    assert ratios["low_volatility"] == pytest.approx(expected)


def test_sortino_ratio_ignores_roundoff_in_downside_volatility() -> None:
    flat_downside = pd.Series([-0.1] * 7 + [0.01] * 5)
    varying_downside = pd.Series([-0.01, -0.0101] * 6)
    ratios = metrics.sortino_ratio(
        pd.DataFrame({"flat": flat_downside, "varying": varying_downside})
    )
    downside_volatility = varying_downside.std(ddof=1) * np.sqrt(12)
    expected = ((1 + varying_downside).prod() - 1) / downside_volatility

    assert np.isnan(metrics.sortino_ratio(flat_downside))
    assert metrics.sortino_ratio(varying_downside) == pytest.approx(expected)
    assert isinstance(ratios, pd.Series)
    assert np.isnan(ratios["flat"])
    assert ratios["varying"] == pytest.approx(expected)


def test_information_ratio_ignores_roundoff_in_tracking_error() -> None:
    flat_active = pd.Series(0.1, index=range(12))
    varying_active = pd.Series([1e-16, 2e-16] * 6)
    ratios = metrics.information_ratio(
        pd.DataFrame({"flat": flat_active, "varying": varying_active}), benchmark=0.0
    )
    expected = varying_active.mean() / varying_active.std(ddof=1) * np.sqrt(12)

    assert np.isnan(metrics.information_ratio(flat_active, benchmark=0.0))
    assert metrics.information_ratio(varying_active, benchmark=0.0) == pytest.approx(expected)
    assert isinstance(ratios, pd.Series)
    assert np.isnan(ratios["flat"])
    assert ratios["varying"] == pytest.approx(expected)


def test_ratios_ignore_subtraction_cancellation_roundoff() -> None:
    col = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    identical = pd.DataFrame({"a": col, "b": col, "c": col})

    assert np.isnan(metrics.sharpe_ratio(col, risk_free=col - 0.001))
    assert np.isnan(metrics.sortino_ratio(col, target=col + 0.001))
    assert np.isnan(metrics.information_ratio(col, benchmark=col - 0.001))

    ir_identical = metrics.information_ratio(identical)
    assert isinstance(ir_identical, pd.Series)
    assert ir_identical.isna().all()
    assert ir_identical.name == "information_ratio"


def test_information_ratio_edge_cases():
    short = pd.Series([0.1])
    assert np.isnan(metrics.information_ratio(short, benchmark=0.0))
    df = pd.DataFrame({"a": [0.02, 0.03], "b": [0.01, 0.02]})
    bench = pd.DataFrame({"m": [0.01, 0.01]})
    ir = metrics.information_ratio(df, bench)
    assert isinstance(ir, pd.Series) and set(ir.index) == {"a", "b"}
