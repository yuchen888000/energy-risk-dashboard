"""Offline tests of the Power page's sentences and of the EUA carry over EEX's year-end pause (views/power.py, the
block between "# ─── Page sentences" and "# ─── End of page sentences ───", cut out and run on its own as
tests/test_power_timing.py does, so the page's own code is tested without network or Streamlit)."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import power_data  # noqa: E402

SRC = (ROOT / "views" / "power.py").read_text(encoding="utf-8")
assert "_EUA_MAX_AGE = 14 " in SRC
_ns = {"pd": pd, "np": np, "power_data": power_data, "_EUA_MAX_AGE": 14}
exec(SRC[SRC.index("# ─── Page sentences"):SRC.index("# ─── End of page sentences ───")], _ns)
T = pd.Timestamp
D = dt.date


# ─── Item 3: carbon carried over EEX's year-end pause ───
def _bdays(a, b):
    return pd.bdate_range(a, b)


def test_eua_carried_through_the_2026_pause_to_the_first_2027_auction():
    eua = pd.Series([81.81, 81.04, 80.86], index=pd.DatetimeIndex(["2026-12-10", "2026-12-11", "2026-12-14"]))
    days = _bdays("2026-12-15", "2027-01-08")
    vals, dates = _ns["_eua_for"](eua, days)
    through = days[days <= "2027-01-07"]
    assert (vals[through] == 80.86).all() and (dates[through] == T("2026-12-14")).all()
    # 8 Jan should use the 7 Jan auction; without it in the data, no carbon price (the two-week rule).
    assert np.isnan(vals[T("2027-01-08")])


def test_eua_two_week_rule_outside_the_pause():
    eua = pd.Series([70.0, 72.0], index=pd.DatetimeIndex(["2026-03-02", "2026-03-20"]))
    vals, _ = _ns["_eua_for"](eua, _bdays("2026-03-13", "2026-03-20"))
    assert vals[T("2026-03-16")] == 70.0 and np.isnan(vals[T("2026-03-17")])


def test_eua_past_pause_from_data():
    # 2025: last auction 15 Dec, first 2026 auction 7 Jan (EEX reports): 29 Dec to 7 Jan were dropped before.
    eua = pd.Series([75.0, 76.0, 77.0], index=pd.DatetimeIndex(["2025-12-15", "2026-01-07", "2026-01-08"]))
    vals, dates = _ns["_eua_for"](eua, _bdays("2025-12-29", "2026-01-09"))
    assert (vals[: "2026-01-07"] == 75.0).all() and vals[T("2026-01-08")] == 76.0 and vals[T("2026-01-09")] == 77.0


# ─── Item 10: date range messages ───
@pytest.mark.parametrize("start, end, words", [
    (D(2026, 12, 18), D(2026, 12, 1), "The start date is after the end date."),
    (D(2017, 1, 1), D(2019, 12, 31), "German power prices on this page start on 1 Jan 2020."),
    (D(2027, 1, 5), D(2027, 3, 1), "The start date is after today (20 Dec 2026), so there are no prices yet."),
])
def test_date_problem(start, end, words):
    msg = _ns["_date_problem"](start, end, D(2026, 12, 20), 2020)
    assert msg.startswith(words) and "unavailable" not in msg


def test_date_problem_none_for_a_normal_or_future_end_range():
    assert _ns["_date_problem"](D(2020, 1, 1), D(2026, 12, 20), D(2026, 12, 20), 2020) is None
    assert _ns["_date_problem"](D(2026, 1, 1), D(2027, 3, 1), D(2026, 12, 20), 2020) is None   # end clamped on page


# ─── Item 9: inputs older than the last weekday before delivery ───
def test_old_inputs_named():
    f = _ns["_old_inputs"]
    assert f(T("2026-12-18"), T("2026-12-14"), T("2026-12-18")) == ["the carbon price of Mon 14 Dec"]
    assert f(T("2026-12-16"), T("2026-12-14"), T("2026-12-17")) == ["the gas price of Wed 16 Dec",
                                                                      "the carbon price of Mon 14 Dec"]
    assert f(T("2026-10-22"), T("2026-10-22"), T("2026-10-22")) == []


# ─── Item 6: high or low ───
def test_where_sentence_high_against_year_low_against_month():
    others = pd.Series(np.r_[np.full(89, 10.0), np.full(11, 90.0)])
    s = _ns["_where_sentence"](47.77, others, pd.Series([100.0, 120.0]), "last 12 months")
    assert s == (" That is higher than on 89% of delivery days in the last 12 months but below the +110.00 €/MWh "
                 "average of the previous 30 calendar days.")


def test_where_sentence_low_and_below():
    s = _ns["_where_sentence"](-20.0, pd.Series([-30.0, 0.0, 10.0, 20.0]), pd.Series([5.0]), "selected range")
    assert s == (" That is lower than on 75% of delivery days in the selected range and below the +5.00 €/MWh "
                 "average of the previous 30 calendar days.")
    assert _ns["_where_sentence"](1.0, pd.Series(dtype=float), pd.Series([1.0]), "x") == ""


# ─── Item 5: why the peak block averages below baseload, by season ───
def test_peak_base_winter_names_morning_and_evening_not_solar_as_the_reason_now():
    s = _ns["_peak_base_sentence"](0.0, 0.60, "last 12 months")
    assert s.startswith("In the last 30 calendar days the peak block averaged below baseload on 0% of delivery "
                        "business days, in the last 12 months on 60%:")
    assert "morning and evening price peaks" in s and "That is why" not in s


def test_peak_base_summer_keeps_solar_reason():
    s = _ns["_peak_base_sentence"](0.95, 0.61, "last 12 months")
    assert s.endswith("That is why the flexible plant below can earn money when the peak spread is negative.")


# ─── Item 7: coal shares ───
def test_coal_sentence_last_30_days():
    mix = ({"gas": 0.2194, "lignite": 0.1603, "hard coal": 0.0871, "oil": 0.0062}, T("2026-11-18"), T("2026-12-17"))
    s = _ns["_coal_sentence"](mix)
    assert s.startswith("Coal: in the 30 calendar days to 17 Dec, lignite made 16% and hard coal 9% of Germany's public "
                        "net generation, gas 22%, oil under 1% (Energy-Charts).")
    assert "the gas spread is not the price-setter's margin" in s and "2026 to 16 Dec" not in s


def test_coal_sentence_falls_back_to_dated_figures():
    assert "in 2026 to 16 Dec, lignite made about 15%" in _ns["_coal_sentence"](None)


# ─── Item 4: gas-weighted price, by sign ───
def test_gas_weighted_winter():
    s = _ns["_gas_weighted_sentence"](5.29, -38.35)
    assert s.startswith("Yes: weighted by their output, the price gas plants got beat baseload but not the peak price, "
                        "so the peak spread overstates what an average gas plant earned.")
    assert _ns["_gas_peak_help"](-38.35).endswith("because they also run at night.")


def test_gas_weighted_summer():
    # 15 Jun to 15 Jul 2026 (audit r/39 #3): +54.3 against the peak average, +18.5 against baseload.
    s = _ns["_gas_weighted_sentence"](18.5, 54.3)
    assert "beat baseload and the peak price" in s and "understates" in s
    h = _ns["_gas_peak_help"](54.3)
    assert h.startswith("Average over") and "Positive:" in h and "night" not in h


def test_gas_weighted_below_baseload():
    assert _ns["_gas_weighted_sentence"](-2.0, -40.0).startswith(
        "Not on average: weighted by their output, the price gas plants got fell short of baseload and of the peak price")
