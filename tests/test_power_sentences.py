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
    assert s == ("The peak block averaged below baseload on 0% of delivery days in the last 30 days and 60% in the last "
                 "12 months: midday solar, spring to autumn. With little solar, as now, the flexible plant earns in the "
                 "morning and evening peaks.")


def test_peak_base_summer_keeps_solar_reason():
    s = _ns["_peak_base_sentence"](0.95, 0.61, "last 12 months")
    assert s.endswith("So the flexible plant can earn when the peak spread is negative.")


# ─── Item 7: coal shares, and the merit-order point instead of the old near-tautology (audit r/15 #2) ───
def test_coal_sentence_last_30_days():
    mix = ({"gas": 0.2194, "lignite": 0.1603, "hard coal": 0.0871, "oil": 0.0062}, T("2026-11-18"), T("2026-12-17"))
    s = _ns["_coal_sentence"](mix, 0.31)
    assert s.startswith("In the 30 days to 17 Dec, gas made 22% of Germany's public net generation, lignite 16%, hard "
                        "coal 9%, oil under 1% (Energy-Charts).")
    assert "In the last 30 days 31% of weekday delivery periods were priced below the gas plant's cost" in s
    assert "price-setter's margin" not in s and "2026 to 16 Dec" not in s and "coal price" not in s
    assert "below the gas plant's cost" not in _ns["_coal_sentence"](mix)   # no price data: no share


def test_coal_sentence_falls_back_to_dated_figures():
    assert "In 2026 to 16 Dec, gas made about 13% of Germany's public net generation, lignite about 15%" in \
        _ns["_coal_sentence"](None)


# ─── Reorder (REBRIEF R3): drivers, wind, summary, watch, quarter and gas-bill sentences ───
def test_driver_sentence_names_the_leg_that_moved():
    s = _ns["_driver_sentence"](125.4, 7.2, 0.55, 30)
    assert s == ("The spread follows the power price: over the last 30 day-on-day changes the peak power price moved by "
                 "125 €/MWh (standard deviation), the fuel cost by 7 and the carbon cost by 0.6.")
    assert _ns["_driver_sentence"](5.0, 9.0, 0.5, 30).startswith("The spread follows the gas price")


def test_wind_sentence_counts_moves_against_wind():
    # 16 Dec 2026 audit (r/15 #4): 03 Dec +519 with peak-hours wind 22.6 GW on 02 Dec and 1.8 GW on 03 Dec.
    wind = pd.Series({T("2026-12-02"): 22.6, T("2026-12-03"): 1.8, T("2026-11-11"): 4.5, T("2026-11-12"): 20.9})
    moves = [(T("2026-11-12"), T("2026-11-11"), -188.0), (T("2026-12-03"), T("2026-12-02"), 519.0)]
    s = _ns["_wind_sentence"](moves, wind)
    assert "12 Nov -188 €/MWh (4.5 to 20.9 GW), 03 Dec +519 €/MWh (22.6 to 1.8 GW)." in s
    assert s.endswith("Each time wind moved the other way: less wind, higher spread.")
    # A move without wind data is named as missing; fewer than two with data: no sentence.
    s2 = _ns["_wind_sentence"](moves + [(T("2026-12-21"), T("2026-12-18"), -100.0)], wind)
    assert s2.startswith("Its 3 largest moves") and "no wind data yet for 21 Dec" in s2
    assert _ns["_wind_sentence"](moves[:1], wind) == ""
    # Wind moving with the spread is not called "the other way".
    same = [(T("2026-11-12"), T("2026-11-11"), 188.0), (T("2026-12-03"), T("2026-12-02"), 519.0)]
    assert "In 1 of the 2, wind moved the other way" in _ns["_wind_sentence"](same, wind)
    # A change under 1 GW is not "the other way" (04 Dec 2026: 2.1 to 2.0 GW with -128 €/MWh).
    flat = pd.Series({T("2026-12-03"): 2.1, T("2026-12-04"): 2.0})
    s3 = _ns["_wind_sentence"](moves + [(T("2026-12-04"), T("2026-12-03"), -128.0)], pd.concat([wind.drop(T("2026-12-03")), flat]))
    assert "In 2 of the 3, wind moved the other way" in s3


def test_summary_is_built_from_the_figures():
    s = _ns["_summary"](T("2026-12-21"), True, 47.77, " That is higher than on 89% of delivery days.", 71.08, 250,
                        (110.65, T("2022-01-27"), T("2023-01-11")),
                        ["EEX auctions resume Thu 07 Jan 2027", "TTF Jan 27 expires Wed 30 Dec"])
    assert s == ("**Does a German gas plant cover its fuel and carbon cost on Mon 21 Dec?** Yes: over the peak block the "
                 "spread at 50% efficiency (HHV) is +47.77 €/MWh. That is higher than on 89% of delivery days. A 1-in-20 "
                 "day-on-day fall is 71.08 €/MWh over the last 250 changes and 110.65 in the worst 12 months since 2020 "
                 "(Jan 2022 to Jan 2023). Watch: EEX auctions resume Thu 07 Jan 2027; TTF Jan 27 expires Wed 30 Dec.")
    s = _ns["_summary"](T("2026-12-16"), False, -5.61, "", 71.08, 250, None, [])
    assert s.startswith("**Did a German gas plant cover its fuel and carbon cost on Wed 16 Dec?** No:")
    assert "was -5.61" in s and "worst 12 months" not in s and "Watch" not in s


def test_watch_items_dated():
    items = _ns["_watch_items"](D(2026, 12, 21), (T("2026-12-14"), T("2027-01-07")),
                                (T("2027-01-01"), T("2027-02-01"), -0.35, T("2026-12-18")), T("2026-12-30"),
                                T("2026-12-03"))
    assert [x[0] for x in items] == ["EEX auctions resume Thu 07 Jan 2027", "TTF Jan 27 expires Wed 30 Dec",
                                     "holiday demand and wind"]
    assert ("by then `TTF=F` moves to Feb 27 (0.35 €/MWh below it on 18 Dec), and on the switch day the fuel cost "
            "shifts by -0.70 €/MWh") in items[1][1]
    assert "as on 03 Dec" in items[2][1]
    # After the expiry and outside the pause and the holidays, nothing is left.
    assert _ns["_watch_items"](D(2027, 1, 12), None, (T("2027-01-01"), T("2027-02-01"), None, None), T("2026-12-30"),
                               None) == []


def test_below_cost_share_time_weighted():
    idx = pd.date_range("2026-12-14 00:00", periods=8, freq="15min", tz="Europe/Berlin")
    prices = pd.Series([100.0, 100.0, 200.0, 200.0, 200.0, 200.0, 50.0, 50.0], index=idx)
    cost = pd.Series([150.0], index=pd.DatetimeIndex(["2026-12-14"]))
    assert _ns["_below_cost_share"](prices, cost, pd.DatetimeIndex(["2026-12-14"])) == 0.5
    assert np.isnan(_ns["_below_cost_share"](prices, cost, pd.DatetimeIndex(["2026-12-15"])))


def test_quarter_sentence_and_gas_bill_compare():
    s = _ns["_quarter_sentence"](24.42e6, 57, 6.07e6, 12.39e6, 4.1, 3.6, 5.7)
    assert "This quarter to date (57 delivery days) it would have made €24.4m, against €6.1m to €12.4m in the full " \
           "quarters shown." in s
    assert s.endswith("roughly $3.6m to $5.7m a quarter in wear (NREL, 2011 dollars), before start fuel.")
    assert "quarter to date" not in _ns["_quarter_sentence"](None, 63, 6e6, 12e6, 4.1, 3.6, 5.7)
    c = _ns["_gas_bill_compare"](4.1e6, 3.66e6, T("2026-01-01"))
    assert c.startswith("That extra €4.1m compares with €3.7m, the flexible plant's upper-bound gross margin in "
                        "January 2026") and "112%" in c
    assert _ns["_gas_bill_compare"](4.1e6, None, T("2026-01-01")) == ""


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
