"""J2 (audit6 r/04, r/08, r/10): price labels of the single-commodity Risk sections."""
import pathlib

import numpy as np
import pandas as pd
import pytest

import common

SRC = (pathlib.Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
# Monday 21 Dec 2026, 10:30 Berlin: rows of 21 Dec are live, rows of Fri 18 Dec are closes.
NOW = pd.Timestamp("2026-12-21 09:30", tz="UTC")


def _curve(root, days, prices, use_common=False, common_px=None):
    sym = [f"{root}{c}27.NYM" for c in "FGHJ"[:len(days)]]
    df = pd.DataFrame({"Contract": sym,
                       "Delivery": [pd.Timestamp(f"2027-{i + 1:02d}-01") for i in range(len(days))],
                       "Price": prices, "Last trade": pd.to_datetime(days), "Note": "",
                       "Last hour": [pd.Timestamp(d) + pd.Timedelta(hours=10) for d in days]})
    if use_common:
        df = df.assign(**{"Latest price": df["Price"], "Price": common_px})
    return df


def test_diesel_table_splits_settlements_and_latest_prices():
    # 21 Dec 2026: Jan-27 and Feb-27 latest prices of 21 Dec, Mar-27 the settlement of 18 Dec (audit6 r/04 A1).
    c = _curve("HO", ["2026-12-21", "2026-12-21", "2026-12-18"], [3.3289, 3.3306, 2.9738])
    t = common.contracts_table(c, False, pd.Timestamp("2026-12-21"), "$/gallon", 4, now=NOW)
    assert list(t.columns[2:4]) == ["Settlement ($/gallon)", "Latest price ($/gallon)"]
    assert list(t["Latest price ($/gallon)"]) == ["3.3289", "3.3306", ""]
    assert list(t["Settlement ($/gallon)"]) == ["", "", "2.9738"]
    assert "Price date" in t and "Last trade" not in t and "Last hour traded (Berlin time)" in t


def test_one_kind_gives_one_column_and_close_for_crude():
    c = _curve("CL", ["2026-12-21", "2026-12-21"], [81.07, 80.46])
    t = common.contracts_table(c, False, pd.Timestamp("2026-12-21"), "$/barrel", 2, now=NOW)
    assert "Latest price ($/barrel)" in t and not any(k.startswith(("Close", "Settlement")) for k in t.columns)
    c = _curve("CL", ["2026-12-18", "2026-12-18"], [81.25, 80.69])
    t = common.contracts_table(c, False, pd.Timestamp("2026-12-18"), "$/barrel", 2, now=NOW)
    assert "Close ($/barrel)" in t and "Latest price ($/barrel)" not in t


def test_common_day_table_shows_later_prices_only():
    c = _curve("BZ", ["2026-12-21", "2026-12-18"], [89.49, 84.08], use_common=True, common_px=[90.02, 84.08])
    t = common.contracts_table(c, True, pd.Timestamp("2026-12-18"), "$/barrel", 2, now=NOW)
    assert list(t["Close 18 Dec ($/barrel)"]) == ["90.02", "84.08"]
    assert list(t["Latest price ($/barrel)"]) == ["89.49", ""]


def test_flagged_settled_row_is_named_as_its_column():
    c = _curve("HO", ["2026-12-21", "2026-12-18"], [3.3289, 2.9738])
    assert (1, "settlement of 18 Dec") in common.curve_flagged(c, now=NOW)
    c = _curve("BZ", ["2026-12-21", "2026-12-18"], [89.49, 84.08])
    assert (1, "close of 18 Dec") in common.curve_flagged(c, now=NOW)
    assert "(one price that day," in SRC and "one trade that day" not in SRC


def test_price_position_appends_a_later_day():
    # Brent: settled rows to 18 Dec (90.02), header latest price 89.49 of 21 Dec (audit6 r/04 A2).
    idx = pd.bdate_range("2025-09-01", "2026-12-18")
    s = pd.Series(np.linspace(60, 90.02, len(idx)), index=idx)
    pos = common.price_position(s, pd.Timestamp("2026-12-21"), last=89.49)
    assert pos["day"] == pd.Timestamp("2026-12-21") and pos["last"] == 89.49
    assert common.price_position_line(pos).startswith("Price on 21 Dec:")
    same = common.price_position(s, pd.Timestamp("2026-12-18"), last=90.5)
    assert same["day"] == pd.Timestamp("2026-12-18") and same["last"] == 90.5 and len(s) == len(idx)


def test_price_position_line_names_a_short_span():
    idx = pd.bdate_range("2026-09-29", "2026-12-18")
    s = pd.Series(np.linspace(100, 80, len(idx)), index=idx)
    s.iloc[-1] = 90.0
    line = common.price_position_line(common.price_position(s), since="Sep 2026")
    assert "below the high since Sep 2026 (" in line and "above the low since Sep 2026 (" in line
    assert "12-month" not in line


def test_milan_calendar_names_missing_carbon_days():
    assert common._series_calendar("CARB.MI") is common.MILAN_BDAYS
    gap = common._skipped_days([pd.Timestamp("2026-12-11"), pd.Timestamp("2026-12-21")], common.MILAN_BDAYS)
    assert gap == list(pd.bdate_range("2026-12-14", "2026-12-18"))
    # 24 to 26 Dec and 31 Dec, Good Friday and Easter Monday 2027 are closures, not missing rows.
    assert common._skipped_days([pd.Timestamp("2026-12-23"), pd.Timestamp("2026-12-28")], common.MILAN_BDAYS) == []
    assert common._skipped_days([pd.Timestamp("2027-03-25"), pd.Timestamp("2027-03-30")], common.MILAN_BDAYS) == []
    eve = pd.Timestamp("2026-12-21 18:30", tz="Europe/Berlin")
    note = common.last_value_note("CARB.MI", pd.Timestamp("2026-12-21").date(), pd.Timestamp("2026-12-17"), now=eve)
    assert note == " The last value is the close of 17 Dec: Yahoo Finance has no row for 18 Dec."
    assert common.price_kind("CARB.MI", pd.Timestamp("2026-12-21").date(), pd.Timestamp("2026-12-17"), now=eve) == "Close"


def test_risk_page_wording():
    assert "Reference level" not in SRC
    assert '"CL=F")' in SRC and "a WTI" in SRC          # WTI roll days in the VaR section (audit6 r/04 B1)
    assert "ICE Brent contract" not in SRC
    assert "The diesel crack spread is" in SRC and "The crack spread is" not in SRC
    assert "may already follow the next contract" in SRC and "shows the {_tr_m:%b-%y} contract" in SRC
    assert "front month {front['Delivery']:%b-%y} ({_fday:%d %b})" in SRC


def test_diesel_month_ago_one_value():
    # One month-ago crack value on the page: the same-contract one in the top box and the section line.
    assert "a month ago {_cr_brief['ago']:.2f}" in SRC and "a month ago {_cr_ago[1]" not in SRC
    assert "The chart line is front month minus front month." in SRC
