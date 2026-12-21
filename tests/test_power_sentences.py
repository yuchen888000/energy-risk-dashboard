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
import common  # noqa: E402

SRC = (ROOT / "views" / "power.py").read_text(encoding="utf-8")
assert "_EUA_MAX_AGE = 14 " in SRC
_ns = {"pd": pd, "np": np, "power_data": power_data, "common": common, "_EUA_MAX_AGE": 14}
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
    (D(2017, 1, 1), D(2019, 12, 31), "German power prices on this page start on 01 Jan 2020."),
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
def test_where_sentence_uses_the_median_and_names_the_highest_since():
    # 21 Dec 2026 (audit r5/14 #1, r5/20): +47.77, highest since 08 Dec (+139.01; 14 Dec was +47.59); the previous
    # 30 days' mean +109.86 was lifted by 03 to 07 Dec, the median was +57.44.
    idx = pd.bdate_range("2025-12-22", periods=100)
    vals = np.r_[np.full(89, 10.0), np.full(9, 90.0), 139.01, 47.59]
    others = pd.Series(vals, index=idx)
    prev30 = pd.Series([581.07, 452.77, 233.07, 57.44, 47.59, 5.69, 11.85])
    s = _ns["_where_sentence"](47.77, others, prev30, "last 12 months")
    assert s == (f" That is higher than on 90% of delivery business days in the last 12 months. It is the highest since "
                 f"{idx[-2]:%a %d %b} but below the +57.44 €/MWh median of the previous 30 calendar days.")
    assert "average" not in s


def test_where_sentence_low_and_below():
    others = pd.Series([-30.0, 0.0, 10.0, 20.0], index=pd.bdate_range("2026-12-14", periods=4))
    s = _ns["_where_sentence"](-20.0, others, pd.Series([5.0]), "selected range")
    assert s == (" That is lower than on 75% of delivery business days in the selected range. It is the lowest since Mon 14 Dec "
                 "and below the +5.00 €/MWh median of the previous 30 calendar days.")
    # Higher than every earlier day: the highest in the period.
    s2 = _ns["_where_sentence"](50.0, others, pd.Series(dtype=float), "selected range")
    assert s2.endswith("It is the highest in the selected range.")
    assert _ns["_where_sentence"](1.0, pd.Series(dtype=float), pd.Series([1.0]), "x") == ""


# ─── Item 5: why the peak block averages below baseload, by season ───
def test_peak_base_winter_names_morning_and_evening_not_solar_as_the_reason_now():
    s = _ns["_peak_base_sentence"](0.0, 0.60, "last 12 months")
    assert s == ("The peak block averaged below baseload on 0% of delivery business days in the last 30 days and 60% in the last "
                 "12 months: midday solar, spring to autumn. With little solar, as now, the flexible plant can still earn "
                 "on days with a negative peak spread, in the morning and evening peaks.")


def test_peak_base_summer_keeps_solar_reason():
    s = _ns["_peak_base_sentence"](0.95, 0.61, "last 12 months")
    assert s.endswith("So the flexible plant can earn when the peak spread is negative.")


# ─── Item 7: coal shares, and the merit-order point instead of the old near-tautology (audit r/15 #2) ───
def test_coal_sentence_last_30_days():
    mix = ({"gas": 0.2194, "lignite": 0.1603, "hard coal": 0.0871, "oil": 0.0062}, T("2026-11-18"), T("2026-12-17"))
    # 21 Dec 2026 (audit r5/26 #1, r5/20): gas plants did not stay off in the periods below the 50% plant's cost.
    b = dict(share=0.2996, share60=0.0744, gas_mean=10.719, gas_min=5.6562, wind_below=27.4956, wind_rest=16.8547)
    s = _ns["_coal_sentence"](mix, b)
    assert s.startswith("In the 30 days to 17 Dec, gas made 22% of Germany's public net generation, lignite 16%, hard "
                        "coal 9%, oil under 1% (Energy-Charts).")
    assert s.endswith(" In the last 30 days 30% of weekday delivery periods were priced below the cost at 50%, but "
                      "only 7% below the cost at 60%. In those periods wind averaged 27.5 GW (16.9 GW in the rest), and gas plants "
                      "still produced at least 5.7 GW.")
    assert "stay off" not in s and "price-setter's margin" not in s and "coal price" not in s
    assert "below the cost at 50%" not in _ns["_coal_sentence"](mix)   # no price data: no share
    # Wind not named when it was not at least 1 GW higher in those periods.
    s2 = _ns["_coal_sentence"](mix, dict(b, wind_below=17.0))
    assert "wind" not in s2.split("(Energy-Charts).")[1] and "In those periods gas plants still produced at least 5.7 GW." in s2


def test_below_cost_stats_from_periods():
    idx = pd.date_range("2026-12-14 00:00", periods=4, freq="15min", tz="Europe/Berlin")
    prices = pd.Series([100.0, 120.0, 200.0, 200.0], index=idx)
    cost = pd.Series([150.0], index=pd.DatetimeIndex(["2026-12-14"]))
    cost60 = pd.Series([110.0], index=pd.DatetimeIndex(["2026-12-14"]))
    gen = pd.DataFrame({"gas": [5000.0, 7000.0, 15000.0, 15000.0], "wind": [30000.0, 30000.0, 10000.0, 12000.0]},
                       index=idx)
    b = _ns["_below_cost_stats"](prices, cost, cost60, pd.DatetimeIndex(["2026-12-14"]), gen)
    assert b["share"] == 0.5 and b["share60"] == 0.25
    assert b["gas_mean"] == 6.0 and b["gas_min"] == 5.0 and b["wind_below"] == 30.0 and b["wind_rest"] == 11.0
    assert _ns["_below_cost_stats"](prices, cost, cost60, pd.DatetimeIndex(["2026-12-15"]), gen) is None


def test_coal_sentence_falls_back_to_dated_figures():
    assert "In 2026 to 16 Dec, gas made about 13% of Germany's public net generation, lignite about 15%" in \
        _ns["_coal_sentence"](None)


# ─── Reorder (REBRIEF R3): drivers, wind, summary, watch, quarter and gas-bill sentences ───
def test_driver_sentence_names_the_leg_that_moved():
    s = _ns["_driver_sentence"](125.4, 7.2, 0.55, 30)
    assert s == ("The spread follows the power price: in the last 30 day-on-day changes the standard deviation was "
                 "125 €/MWh for peak power, 7 for the fuel cost and 0.6 for the carbon cost.")
    assert _ns["_driver_sentence"](5.0, 9.0, 0.5, 30).startswith("The spread follows the fuel cost")


def test_wind_sentence_counts_moves_against_wind():
    # 16 Dec 2026 audit (r/15 #4): 03 Dec +519 with peak-hours wind 22.6 GW on 02 Dec and 1.8 GW on 03 Dec.
    wind = pd.Series({T("2026-12-02"): 22.6, T("2026-12-03"): 1.8, T("2026-11-11"): 4.5, T("2026-11-12"): 20.9})
    moves = [(T("2026-11-12"), T("2026-11-11"), -188.0), (T("2026-12-03"), T("2026-12-02"), 519.0)]
    s = _ns["_wind_sentence"](moves, wind)
    assert "12 Nov -188 €/MWh (4.5 to 20.9 GW), 03 Dec +519 €/MWh (22.6 to 1.8 GW)." in s
    assert s.endswith("Each time wind moved by 1 GW or more the other way: less wind, higher spread.")
    # A move without wind data is named as missing; fewer than two with data: no sentence.
    s2 = _ns["_wind_sentence"](moves + [(T("2026-12-21"), T("2026-12-18"), -100.0)], wind)
    assert s2.startswith("Its 3 largest moves") and "no wind data yet for 21 Dec" in s2
    assert _ns["_wind_sentence"](moves[:1], wind) == ""
    # Wind moving with the spread is not called "the other way".
    same = [(T("2026-11-12"), T("2026-11-11"), 188.0), (T("2026-12-03"), T("2026-12-02"), 519.0)]
    assert "In 1 of the 2, wind moved by 1 GW or more the other way" in _ns["_wind_sentence"](same, wind)
    # 21 Dec 2026 (audit r5/14 #4, r5/28 #2): 04 Dec -128 €/MWh with wind 1.8 to 2.1 GW is under the 1 GW threshold,
    # and it follows 03 Dec's +519: the page says both.
    w4 = pd.concat([wind, pd.Series({T("2026-12-04"): 2.1})])
    s3 = _ns["_wind_sentence"](moves + [(T("2026-12-04"), T("2026-12-03"), -128.0)], w4)
    assert "04 Dec -128 €/MWh (1.8 to 2.1 GW; after 03 Dec's rise)" in s3
    assert s3.endswith("In 2 of the 3, wind moved by 1 GW or more the other way: less wind, higher spread.")
    # A small wind change after a day that is not one of the moves: no "after".
    s4 = _ns["_wind_sentence"](moves[:1] + [(T("2026-12-04"), T("2026-12-03"), -128.0)], w4)
    assert "04 Dec -128 €/MWh (1.8 to 2.1 GW)" in s4


def test_last_change_sentence_by_leg():
    # 18 to 21 Dec 2026 (audit r5/11): +5.69 to +47.77; power +45.88, fuel cost +3.80, carbon unchanged.
    s = _ns["_last_change_sentence"](T("2026-12-18"), 45.881875, 3.800003, 0.0)
    assert s == ("Since Fri 18 Dec the peak spread rose by 42.08 €/MWh: +45.88 from power, -3.80 from the fuel cost, "
                 "the carbon cost unchanged.")
    assert "fell by 10.00" in _ns["_last_change_sentence"](T("2026-12-18"), -8.0, 2.0, 0.0)


def test_summary_is_built_from_the_figures():
    s = _ns["_summary"](T("2026-12-21"), True, 47.77, " That is higher than on 89% of delivery days.", 71.08, 250,
                        (110.65, T("2022-01-27"), T("2023-01-11")),
                        ["EEX auctions resume Thu 07 Jan 2027", "TTF Jan-27 expires Wed 30 Dec"])
    assert s == ("**Does a German gas plant cover its fuel and carbon cost on Mon 21 Dec?** Yes: over the peak block the "
                 "spread at 50% efficiency (HHV) is +47.77 €/MWh. That is higher than on 89% of delivery days. A 1-in-20 "
                 "day-on-day fall is 71.08 €/MWh over the last 250 changes and 110.65 in the worst 12 months since 2020 "
                 "(Jan 2022 to Jan 2023). To watch: EEX auctions resume Thu 07 Jan 2027; TTF Jan-27 expires Wed 30 Dec.")
    s = _ns["_summary"](T("2026-12-16"), False, -5.61, "", 71.08, 250, None, [])
    assert s.startswith("**Did a German gas plant cover its fuel and carbon cost on Wed 16 Dec?** No:")
    assert "was -5.61" in s and "worst 12 months" not in s and "Watch" not in s


def test_watch_items_dated():
    items = _ns["_watch_items"](D(2026, 12, 21), (T("2026-12-14"), T("2027-01-07")),
                                (T("2027-01-01"), T("2027-02-01"), -0.35, T("2026-12-18")), T("2026-12-30"),
                                T("2026-12-03"), 80.86, 0.18406 / 0.5)
    # The carbon pause is a data note: last, and not in the headline (no short form).
    assert [x[0] for x in items] == ["TTF Jan-27 expires Wed 30 Dec", "holiday demand and wind", None]
    assert ("by then `TTF=F` moves to Feb-27 (0.35 €/MWh below it on 18 Dec), and on the switch day the fuel cost "
            "shifts by -0.70 €/MWh") in items[0][1]
    assert "as on 03 Dec" in items[1][1]
    # The carbon pause is a data pause (audit r5/11, r5/21 #1), with the spread's sensitivity: 5 x 0.36812 = 1.84.
    assert items[2][1] == ("**Thu 07 Jan 2027**: EEX auctions resume. Until then the page holds carbon at the 14 Dec "
                           "auction price (80.86 €/t); EUA futures keep trading, and each +5 €/t on them takes 1.84 €/MWh "
                           "off the spread at 50%.")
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
    assert s.startswith("This quarter to date (57 delivery business days) the flexible plant would have made at most €24.4m, "
                        "against €6.1m to €12.4m in the full quarters shown.")
    assert "quarter to date" not in _ns["_quarter_sentence"](None, 63, 6e6, 12e6, 4.1, 3.6, 5.7)
    # The euros and the 2011 dollars are not compared without saying so (audit r5/11).
    assert "(NREL, 2011 dollars, not converted to euros)" in s
    # Like for like (audit r5/11, r5/20): the same gas and efficiency, in the spread's unit; no January 2026 margin.
    c = _ns["_gas_bill_compare"](87.02, 71.694, 0.5)
    assert c == "At the 95th percentile, the fuel cost of each MWh of power at 50% rises from 143.39 to 174.04 €/MWh."
    assert _ns["_gas_bill_compare"](70.0, 71.694, 0.5) == ""


# ─── Item 4: gas-weighted price, by sign ───
def test_gas_weighted_winter():
    s = _ns["_gas_weighted_sentence"](5.29, -38.35)
    # 21 Dec 2026 (audit r5/28 #3, r5/16 B3): 5 above baseload, 38 below the peak: not a plain "Yes".
    assert s == ("More than baseload, less than the peak: the peak spread overstates an average gas plant's margin by "
                 "about 38 €/MWh. ")
    assert _ns["_gas_peak_help"](-38.35).endswith("because they also run at night.")


def test_gas_weighted_summer():
    # 15 Jun to 15 Jul 2026 (audit r/39 #3): +54.3 against the peak average, +18.5 against baseload.
    s = _ns["_gas_weighted_sentence"](18.5, 54.3)
    assert s == "Yes: the peak spread understates an average gas plant's margin by about 54 €/MWh. "
    h = _ns["_gas_peak_help"](54.3)
    assert h.startswith("Average over") and "Positive:" in h and "night" not in h


def test_gas_weighted_below_baseload():
    assert _ns["_gas_weighted_sentence"](-2.0, -40.0).startswith(
        "No: the peak spread overstates")
    assert _ns["_gas_weighted_sentence"](-2.0, 40.0).startswith("Less than baseload, more than the peak:")


# ─── Round 5: the backtest and the gas-leg set-up ───
def test_backtest_sentence_flexible_plant_without_a_larger_stress_figure():
    # 21 Dec 2026 (audit r5/26 #3): the flexible plant's stress period is the last 250 changes themselves.
    s = _ns["_backtest_sentence"](20, 250, 20, 250, True, True, True)
    assert s == ("Backtest: 20 exceptions (a fall larger than the 1-in-20 fall) in the last 250 changes for the "
                 "spread and 20 of 250 for the flexible plant, against about 12 expected; it has run too small. For the spread the stress "
                 "figure below is the prudent one.")
    assert _ns["_backtest_sentence"](20, 250, 20, 250, True, True, False).endswith(
        "so the stress figures below are the prudent ones.")
    assert _ns["_backtest_sentence"](20, 250, 20, 250, True, False, False).endswith("; it has run too small.")
    assert _ns["_backtest_sentence"](12, 250, 11, 250, False, True, True).endswith("against about 12 expected.")


def test_hedge_sentence_power_sold_gas_leg_is_the_whole_exposure():
    # Audit r5/11, r5/14 #2, r5/28 #1, r5/36 B2: with the power sold, the correlation does not reduce the gas leg;
    # r5/26 #5: the 0.41 is day-ahead, not forward, power. 2026-12 audits r/06 B1, C2, r/09 B3, C5: one name for the
    # plant, the start point is the close, the carbon of the gas is given, and the Risk page's book is named.
    s = _ns["_hedge_sentence"](T("2027-01-01"), T("2027-01-01"), True, 5, T("2026-12-21"), False,
                               (0.4112, 36, T("2026-11-01"), ""), start="now, at the close of Fri 18 Dec",
                               carbon=(48779.58, 48779.58 * 80.86, T("2026-12-14")))
    assert s == ("The flexible plant (400 MW) has sold January power forward and buys the gas on TTF Jan-27, the front "
                 "month. What if it waits 5 business days instead of buying now, at the close of Fri 18 Dec? With its "
                 "power sold, its whole exposure is this gas and its carbon (48,780 t, €3.94m at the 14 Dec EUA auction "
                 "price). Below is the gas, the larger part. Once bought, both are the Risk page's book. "
                 "Only if it also waits to sell the power do power and gas partly offset (day-ahead peak power and TTF: "
                 "correlation 0.41, monthly changes, 36 months to Nov 2026). Forward power is not measured here.")
    assert "smaller" not in s and ";" not in s
    s2 = _ns["_hedge_sentence"](T("2027-02-01"), T("2027-02-01"), False, 5, T("2026-12-24"), True, (None, 10))
    assert "TTF Feb-27. What if" in s2 and "(a US holiday on which NYMEX publishes no settlement)" in s2
    assert s2.endswith("there are only 10 month-on-month changes of complete months, fewer than the 24 needed to show a "
                       "correlation.")


def test_power_page_age_limits_match_power_data():
    """The Power page's carry rules are the ones behind the plant's volume (power_data.plant_days)."""
    assert _ns["_EUA_MAX_AGE"] == power_data.EUA_MAX_AGE == 14 and power_data.TTF_MAX_AGE == 5


# ─── Round 5, item 11 (audit r5/33 #1): an old delivery day is written with its year and its age ───
def test_day_txt_year_outside_the_last_six_days():
    f = _ns["_day_txt"]
    assert f(T("2026-12-21"), D(2026, 12, 21)) == "Mon 21 Dec"
    assert f(T("2026-12-18"), D(2026, 12, 21)) == "Fri 18 Dec"
    assert f(T("2026-12-14"), D(2026, 12, 21)) == "Mon 14 Dec 2026"
    assert f(T("2025-12-31"), D(2026, 12, 21)) == "Wed 31 Dec 2025"
    assert f(T("2026-12-31"), D(2027, 1, 2)) == "Thu 31 Dec 2026"
    assert _ns["_year_txt"](T("2026-12-08"), D(2026, 12, 21)) == "Tue 08 Dec"
    assert _ns["_year_txt"](T("2025-12-29"), D(2026, 12, 21)) == "Mon 29 Dec 2025"


def test_stale_sentence_and_summary():
    assert _ns["_stale_sentence"](T("2026-12-18"), T("2026-12-21"), D(2026, 12, 21)) == ""
    st_ = _ns["_stale_sentence"](T("2026-12-14"), T("2026-12-21"), D(2026, 12, 21))
    assert st_ == (" The page's data end here, 5 business days before Mon 21 Dec: later days lack a power, gas or "
                   "carbon price.")
    s = _ns["_summary"](T("2025-12-31"), False, 6.86, "", 50.03, 250, None, [], "Wed 31 Dec 2025",
                        _ns["_stale_sentence"](T("2025-12-31"), T("2026-12-21"), D(2026, 12, 21)))
    assert s.startswith("**Did a German gas plant cover its fuel and carbon cost on Wed 31 Dec 2025?** Yes:")
    assert s.endswith("over the last 250 changes. The page's data end here, 253 business days before Mon 21 Dec: later "
                      "days lack a power, gas or carbon price.") and "Watch" not in s
