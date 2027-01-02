from __future__ import annotations

from datetime import timezone

import pandas as pd
import pytest
from pandas.tseries.frequencies import to_offset

from data.contracts import (
    _first_cadence_gap,
    coerce_to_utc,
    mixed_frequency_error_message,
    validate_prices,
)


def _price_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    frame = pd.DataFrame({"price": [101.0 + i for i in range(len(index))]}, index=index)
    frame.attrs["market_data_mode"] = "price"
    return frame


def test_validate_prices_happy_path() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz=timezone.utc)
    frame = _price_frame(idx)
    validated = validate_prices(frame, freq="D")
    assert validated.index.tz is timezone.utc


def test_validate_prices_rejects_unsorted_index() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-03", tz=timezone.utc),
            pd.Timestamp("2024-01-01", tz=timezone.utc),
        ]
    )
    frame = _price_frame(idx)
    with pytest.raises(ValueError, match="sorted in ascending order"):
        validate_prices(frame)


def test_validate_prices_rejects_duplicates() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-01", tz=timezone.utc),
            pd.Timestamp("2024-01-01", tz=timezone.utc),
        ]
    )
    frame = _price_frame(idx)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_prices(frame)


def test_validate_prices_requires_timezone() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    frame = _price_frame(idx.tz_localize(None))
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_prices(frame)


def test_validate_prices_detects_mixed_frequency() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-01", tz=timezone.utc),
            pd.Timestamp("2024-01-02", tz=timezone.utc),
            pd.Timestamp("2024-01-04", tz=timezone.utc),
        ]
    )
    frame = _price_frame(idx)
    with pytest.raises(ValueError, match="mixed frequencies"):
        validate_prices(frame, freq="D")


@pytest.mark.parametrize(
    ("expected_freq", "dates", "missing_month"),
    [
        ("ME", ["2024-01-31", "2024-03-31", "2024-05-31"], "2024-02"),
        ("ME", ["2024-01-31", "2024-03-29", "2024-05-31"], "2024-02"),
        ("ME", ["2024-01-01", "2024-03-01", "2024-05-01"], "2024-02"),
        ("BME", ["2024-01-31", "2024-03-31", "2024-05-31"], "2024-02"),
        ("2ME", ["2024-01-31", "2024-05-31", "2024-09-30"], "2024-03"),
        ("2ME", ["2024-03-29", "2024-07-31", "2024-11-29"], "2024-05"),
        ("2BME", ["2024-04-30", "2024-08-31", "2024-12-31"], "2024-06"),
        ("M", ["2024-11-29", "2025-01-31", "2025-03-31"], "2024-12"),
    ],
    ids=[
        "calendar-month-end",
        "business-month-end",
        "calendar-month-start-observations",
        "business-month-end-expected",
        "two-month-cadence",
        "two-month-cadence-business-month-end",
        "two-business-month-cadence-calendar-month-end",
        "legacy-month-end-across-year-end",
    ],
)
def test_validate_prices_rejects_regular_gaps_in_monthly_data(
    expected_freq: str, dates: list[str], missing_month: str
) -> None:
    idx = pd.DatetimeIndex(dates, tz=timezone.utc)

    with pytest.raises(ValueError, match=rf"First gap at period {missing_month}") as exc:
        validate_prices(_price_frame(idx), freq=expected_freq)

    assert f"prior observation {idx[0].isoformat()}" in str(exc.value)
    assert f"next observation {idx[1].isoformat()}" in str(exc.value)


@pytest.mark.parametrize("observed_freq", ["2ME", "2BME"])
def test_validate_prices_accepts_matching_two_month_cadence(observed_freq: str) -> None:
    idx = pd.date_range("2024-01-31", periods=3, freq=observed_freq, tz=timezone.utc)
    frame = _price_frame(idx)

    assert validate_prices(frame, freq="2ME") is frame


@pytest.mark.parametrize("observed_freq", ["ME", "BME"])
def test_validate_prices_rejects_monthly_data_for_two_month_cadence(observed_freq: str) -> None:
    idx = pd.date_range("2024-01-31", periods=3, freq=observed_freq, tz=timezone.utc)

    with pytest.raises(ValueError, match=rf"expected frequency 2ME, observed {observed_freq}\."):
        validate_prices(_price_frame(idx), freq="2ME")


def test_mixed_frequency_error_names_gap_month() -> None:
    def monthly_frame(dates: list[str]) -> pd.DataFrame:
        idx = pd.DatetimeIndex([pd.Timestamp(value, tz=timezone.utc) for value in dates])
        return _price_frame(idx)

    with pytest.raises(ValueError, match=r"First gap at period 2024-02") as exc:
        validate_prices(
            monthly_frame(["2024-01-31", "2024-03-31", "2024-04-30"]),
            freq="ME",
        )
    single_gap_message = str(exc.value)
    assert "2024-01-31" in single_gap_message
    assert "2024-03-31" in single_gap_message

    with pytest.raises(ValueError, match=r"First gap at period 2024-03") as jump_exc:
        validate_prices(
            monthly_frame(["2024-01-31", "2024-02-29", "2024-05-31", "2024-06-30"]),
            freq="ME",
        )
    jump_message = str(jump_exc.value)
    assert "2024-02-29" in jump_message
    assert "2024-05-31" in jump_message


def test_mixed_frequency_error_names_gap_business_month_end() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp(value, tz=timezone.utc)
            for value in ["2024-01-31", "2024-02-29", "2024-03-29", "2024-05-31"]
        ]
    )
    me_offset = to_offset("ME")
    gap = _first_cadence_gap(idx, me_offset)
    assert gap is not None
    first_missing, _, _ = gap
    assert first_missing.strftime("%Y-%m") == "2024-04"

    with pytest.raises(ValueError, match=r"First gap at period 2024-04") as exc:
        validate_prices(_price_frame(idx), freq="ME")
    message = str(exc.value)
    assert "First gap at period 2024-03" not in message
    assert "2024-03-29" in message
    assert "2024-05-31" in message


@pytest.mark.parametrize(
    ("dates", "expected_gap_month", "expected_prior", "expected_nxt"),
    [
        (
            ["2024-01-31", "2024-02-29", "2024-04-29", "2024-05-31"],
            "2024-03",
            "2024-02-29",
            "2024-04-29",
        ),
        (
            ["2024-01-15", "2024-02-15", "2024-05-15"],
            "2024-03",
            "2024-02-15",
            "2024-05-15",
        ),
        (
            ["2024-01-31", "2024-02-29", "2024-03-29", "2024-05-31"],
            "2024-04",
            "2024-03-29",
            "2024-05-31",
        ),
    ],
)
def test_first_cadence_gap_monthly_uses_calendar_month_distance(
    dates: list[str],
    expected_gap_month: str,
    expected_prior: str,
    expected_nxt: str,
) -> None:
    idx = pd.DatetimeIndex([pd.Timestamp(value, tz=timezone.utc) for value in dates])
    me_offset = to_offset("ME")
    gap = _first_cadence_gap(idx, me_offset)
    assert gap is not None
    first_missing, prior, nxt = gap
    assert first_missing.strftime("%Y-%m") == expected_gap_month
    assert prior.strftime("%Y-%m-%d") == expected_prior
    assert nxt.strftime("%Y-%m-%d") == expected_nxt

    gap_message = mixed_frequency_error_message(idx, me_offset)
    assert f"First gap at period {expected_gap_month}" in gap_message

    with pytest.raises(ValueError, match=rf"First gap at period {expected_gap_month}"):
        validate_prices(_price_frame(idx), freq="ME")


def test_first_cadence_gap_monthly_no_gap_for_consecutive_off_anchor_months() -> None:
    """Calendar-month distance must not flag a gap when each month is present."""
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-31", tz=timezone.utc),
            pd.Timestamp("2024-02-29", tz=timezone.utc),
            pd.Timestamp("2024-03-29", tz=timezone.utc),
        ]
    )
    me_offset = to_offset("ME")
    assert _first_cadence_gap(idx, me_offset) is None
    validate_prices(_price_frame(idx), freq="ME")


def test_first_cadence_gap_monthly_detects_missing_december_across_year() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-10-31", tz=timezone.utc),
            pd.Timestamp("2024-11-30", tz=timezone.utc),
            pd.Timestamp("2025-01-31", tz=timezone.utc),
        ]
    )
    me_offset = to_offset("ME")
    gap = _first_cadence_gap(idx, me_offset)
    assert gap is not None
    first_missing, prior, nxt = gap
    assert first_missing.strftime("%Y-%m") == "2024-12"
    assert prior.strftime("%Y-%m-%d") == "2024-11-30"
    assert nxt.strftime("%Y-%m-%d") == "2025-01-31"

    gap_message = mixed_frequency_error_message(idx, me_offset)
    assert "First gap at period 2024-12" in gap_message

    with pytest.raises(ValueError, match=r"First gap at period 2024-12"):
        validate_prices(_price_frame(idx), freq="ME")


def test_mixed_frequency_error_names_gap_day() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-01", tz=timezone.utc),
            pd.Timestamp("2024-01-03", tz=timezone.utc),
            pd.Timestamp("2024-01-04", tz=timezone.utc),
        ]
    )
    frame = _price_frame(idx)

    with pytest.raises(ValueError, match=r"First gap at period 2024-01-02") as exc:
        validate_prices(frame, freq="D")

    message = str(exc.value)
    assert "2024-01-01" in message
    assert "2024-01-03" in message


def test_validate_prices_rejects_negative_prices() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="D", tz=timezone.utc)
    frame = _price_frame(idx)
    frame.iloc[1, 0] = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_prices(frame)


def test_validate_prices_ignores_returns_mode_for_negatives() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="D", tz=timezone.utc)
    frame = pd.DataFrame({"ret": [0.1, -0.2]}, index=idx)
    frame.attrs["market_data_mode"] = "returns"
    validate_prices(frame)


def test_coerce_to_utc_sets_index_and_column() -> None:
    frame = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "price": [101.0, 102.0],
        }
    )
    frame.attrs["market_data_mode"] = "price"
    coerced = coerce_to_utc(frame)
    assert isinstance(coerced.index, pd.DatetimeIndex)
    assert coerced.index.tz is timezone.utc
    assert str(coerced["Date"].dtype) == "datetime64[ns, UTC]"


def test_coerce_to_utc_converts_existing_timezones() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="D", tz="US/Eastern")
    frame = pd.DataFrame({"price": [1.0, 2.0]}, index=idx)
    frame.attrs["market_data_mode"] = "price"
    coerced = coerce_to_utc(frame)
    assert coerced.index.tz is timezone.utc
    assert coerced.index[0] == pd.Timestamp("2024-01-01 05:00:00+0000", tz=timezone.utc)


@pytest.mark.parametrize(
    ("expected_freq", "dates", "missing_month"),
    [
        ("2ME", ["2024-01-31", "2024-03-31", "2024-07-31"], "2024-05"),
        ("2ME", ["2024-01-31", "2024-03-29", "2024-07-31", "2024-09-30"], "2024-05"),
        ("2MS", ["2024-01-01", "2024-03-29", "2024-07-01", "2024-09-01"], "2024-05"),
        ("2BME", ["2024-06-30", "2024-08-31", "2024-12-31", "2025-02-28"], "2024-10"),
        ("2ME", ["2025-11-30", "2026-01-30", "2026-05-29", "2026-07-31"], "2026-03"),
        ("2ME", ["2024-09-30", "2024-11-29", "2025-03-31", "2025-05-30"], "2025-01"),
        ("3ME", ["2024-05-31", "2024-08-30", "2025-02-28", "2025-05-31"], "2024-11"),
        ("2M", ["2025-12-31", "2026-02-27", "2026-05-29", "2026-07-31"], "2026-04"),
    ],
    ids=[
        "aligned",
        "business-month-end",
        "month-start-cadence-with-off-anchor-observation",
        "calendar-month-end-after-business-anchor",
        "both-gap-neighbours-off-anchor",
        "year-rollover",
        "three-month-cadence",
        "legacy-two-month-cadence-one-month-late",
    ],
)
def test_validate_prices_multi_month_gap_detection(
    expected_freq: str, dates: list[str], missing_month: str
) -> None:
    idx = pd.DatetimeIndex(dates, tz=timezone.utc)

    with pytest.raises(ValueError, match=rf"First gap at period {missing_month}") as exc:
        validate_prices(_price_frame(idx), freq=expected_freq)

    assert f"prior observation {idx[1].isoformat()}" in str(exc.value)
    assert f"next observation {idx[2].isoformat()}" in str(exc.value)
