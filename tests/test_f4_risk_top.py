"""Offline tests of the top of the Risk page (workstream F4, 20 Dec 2026): events, price position, crack spread legs
and roll days, VaR without roll days, the forward curve a month ago, the copper header. No network."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

_COMS = common.build_commodities({"name": "EU Carbon ETC (CARB.MI, EUR)", "ticker": "CARB.L", "unit": "", "label": ""})
_SRC = (ROOT / "views" / "risk.py").read_text(encoding="utf-8")


def _events(name):
    block = _SRC[_SRC.index("macro_events = {"):_SRC.index('st.subheader("Price Trends')]
    ns = {"commodity": next(v for k, v in _COMS.items() if k.startswith(name)), "pd": pd}
    exec(block, ns)
    return ns


@pytest.mark.parametrize("name,has,hasnt", [
    ("Brent", {"2020-03-09", "2020-04-20", "2026-03-10", "2026-07-08", "2026-07-13", "2026-11-02"},
     {"2026-10-28", "2022-06-14", "2026-02-12", "2023-02-05"}),
    ("WTI", {"2020-03-09", "2020-04-20", "2026-11-02"}, {"2022-08-26", "2026-11-13"}),
    ("Diesel", {"2020-04-20", "2023-02-05", "2026-07-08"}, {"2026-10-28"}),
    ("TTF", {"2022-06-14", "2022-08-26", "2026-03-10", "2026-07-08", "2026-10-28", "2026-11-02"},
     {"2020-03-09", "2020-04-20", "2023-02-15", "2026-09-08", "2026-02-12"}),
    ("EU Carbon", {"2026-02-12", "2026-07-17", "2026-11-13"}, {"2026-11-12", "2026-07-08", "2022-08-26"}),
    ("Copper", {"2025-07-08", "2025-07-31", "2026-09-10"}, {"2026-07-08", "2020-03-09"}),
])
def test_events_in_their_group_only(name, has, hasnt):
    ev = _events(name)["macro_events"]
    assert has <= set(ev) and not (hasnt & set(ev))
    assert list(ev) == sorted(ev)


def test_event_names_come_from_the_page_group():
    ns = _events("Diesel")
    assert ns["_event_of"](pd.Timestamp("2026-07-08")) == ", Trump: US-Iran ceasefire is over; Russia bans diesel exports"
    assert ns["_event_of"](pd.Timestamp("2026-03-10")).startswith(", Trump: Iran war")
    cu = _events("Copper")
    assert cu["_event_of"](pd.Timestamp("2026-07-08")) == ""    # a diesel event is not copper's
    assert cu["_event_of"](pd.Timestamp("2025-07-31")).startswith(", refined copper")
    br = _events("Brent")
    assert br["_event_of"](pd.Timestamp("2026-09-08")) == ", US strikes Iranian tankers; Saudi pipeline hit 10 Sep"


def test_events_are_numbered_under_the_chart_not_written_on_it():
    block = _SRC[_SRC.index('st.subheader("Price Trends'):_SRC.index("# ─── Section 2a")]
    assert "ax.text(" not in block and "ax.annotate(str(_i)" in block and '"Events: "' in block


def test_without_roll_days():
    idx = pd.bdate_range("2026-01-01", periods=250)
    r = pd.Series(np.linspace(-0.05, 0.05, 250), index=idx)
    r.iloc[10] = -0.1452      # a roll-day gap
    ex, n, v = common.without_roll_days(r, pd.DatetimeIndex([idx[10]]))
    assert n == 1 and len(ex) == 249 and ex.min() > -0.06
    assert v == pytest.approx(np.percentile(ex, 1) * 100)
    assert v > np.percentile(r, 1) * 100      # leaving the gap out raises the VaR 99%
    assert common.without_roll_days(r, None) == (None, 0, None)
    assert common.without_roll_days(r, pd.DatetimeIndex([pd.Timestamp("2030-01-02")]))[2] is None


def test_crack_roll_days_hold_both_legs():
    days = pd.bdate_range("2026-01-26", "2026-04-03")
    got = set(common.crack_roll_days(days))
    # HO Feb-26 expired 30 Jan (Sprague, 2 Feb 2026), switch 2 Feb; Brent May-26 expired 31 Mar (settled 118.35, June
    # 103.97: thestar.com.my, 1 Apr 2026), switch 1 Apr.
    assert {pd.Timestamp("2026-01-30"), pd.Timestamp("2026-02-02"), pd.Timestamp("2026-03-31"),
            pd.Timestamp("2026-04-01")} <= got
    assert pd.Timestamp("2026-03-16") not in got


def test_crack_legs_on_the_rule_front():
    idx = pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-17"])
    batch = pd.DataFrame({"BZ=F": [83.17, 86.18, 89.66], "BZG27.NYM": [83.17, 86.18, 91.42],
                          "BZH27.NYM": [81.60, 84.60, 89.66]}, index=idx)
    out, fixed = common.on_rule_front(batch["BZ=F"], batch, "BZ=F")
    assert fixed == [pd.Timestamp("2026-12-17")] and out.loc["2026-12-17"] == 91.42
    assert out.loc["2026-12-16"] == 86.18
    # NY Harbor: HO=F showed Feb-27 on 18 Dec 2026 while Jan-27 traded until 31 Dec.
    idx = pd.to_datetime(["2026-12-17", "2026-12-18"])
    ho = pd.DataFrame({"HO=F": [3.3443, 3.3354], "HOF27.NYM": [3.3443, 3.3316], "HOG27.NYM": [3.3466, 3.3354]},
                      index=idx)
    out, fixed = common.on_rule_front(ho["HO=F"], ho, "HO=F")
    assert fixed == [pd.Timestamp("2026-12-18")] and out.loc["2026-12-18"] == 3.3316


def test_value_ago_and_price_position():
    idx = pd.bdate_range("2025-09-01", "2026-12-16")
    s = pd.Series(np.linspace(50, 100, len(idx)), index=idx)
    s.loc["2026-09-09"] = 150.0
    d, v = common.value_ago(s, pd.Timestamp("2026-12-16"))
    assert d == pd.Timestamp("2026-11-16") and v == s.loc["2026-11-16"]
    pos = common.price_position(s, pd.Timestamp("2026-12-16"), last=90.0)
    assert pos['last'] == 90.0 and pos['hi'] == 150.0 and pos['hi_day'] == pd.Timestamp("2026-09-09")
    q = s[(s.index >= "2025-10-01") & (s.index <= "2025-12-31")]
    assert pos['ref'] == pytest.approx(q.median())
    line = common.price_position_line(pos, 2, "the pre-war level")
    assert line.startswith("Price on 16 Dec: 40% below the 12-month high (150.00, 09 Sep 2026)")
    assert "above the pre-war level (median close of Oct to Dec 2025," in line
    cu = common.price_position_line(pos, 4, "the Oct to Dec 2025 level")
    assert "the Oct to Dec 2025 level (median close," in cu and "of Oct to Dec 2025, " not in cu
    assert common.price_position(s, pd.Timestamp("2025-12-01"))['ref'] is None   # quarter not complete


def test_copper_expiry_and_header_note():
    assert common.hg_expiry(pd.Timestamp("2026-12-01")) == pd.Timestamp("2026-12-29")   # 25 Dec a holiday
    idx = pd.to_datetime(["2026-12-16", "2026-12-17", "2026-12-18"])
    closes = pd.DataFrame({"HGZ26.CMX": [5.2225, 5.4115, 5.3830], "HGH27.CMX": [5.2930, 5.4810, 5.4500]}, index=idx)
    vols = pd.DataFrame({"HGZ26.CMX": [551, 681, 651], "HGH27.CMX": [40584, 39135, 28346]}, index=idx)
    # 18 Dec: Yahoo's HG=F shows Mar-27 while Dec-26 trades until 29 Dec.
    hg = pd.Series([5.2225, 5.4115, 5.4500], index=idx)
    n = common.hg_header_note(hg, closes, vols)
    assert n['shown'].month == 3 and n['prev_shown'].month == 12 and n['front'].month == 12
    assert float(n['own'].iloc[-1]) == 5.3830 and n['active'][0].month == 3
    # 16 Dec: HG=F shows Dec-26, in its delivery month; Mar-27 is the most active.
    n16 = common.hg_header_note(hg.iloc[:1].pipe(lambda x: pd.concat([pd.Series([5.2435], index=[pd.Timestamp("2026-12-15")]), x])),
                                closes, vols)
    assert n16['shown'].month == 12 and n16['active'] == (n16['active'][0], 5.2930)


def test_curve_month_ago_same_contracts():
    idx = pd.bdate_range("2026-11-10", "2026-12-16")
    closes = pd.DataFrame({"BZG27.NYM": np.linspace(90, 86.18, len(idx)), "BZH27.NYM": 80.0,
                           "BZF28.NYM": np.linspace(78, 74.47, len(idx))}, index=idx)
    closes.loc["2026-11-16", "BZF28.NYM"] = np.nan      # thin back month: the day before is used
    day, px = common.curve_month_ago(closes, list(closes.columns), pd.Timestamp("2026-12-16"))
    assert day == pd.Timestamp("2026-11-13") and px[0] == closes.at[day, "BZG27.NYM"] and len(px) == 3
    assert common.curve_month_ago(closes, list(closes.columns), pd.Timestamp("2026-11-20")) is None


def test_curve_plots_one_day_and_ttf_has_its_expiry():
    block = _SRC[_SRC.index("# ─── Section 2b"):_SRC.index("# ─── Section 3:")]
    assert "_use_common" in block and "'Price': curve['Common price']" in block
    assert 'fc1.caption(f"Front month {front[\'Delivery\']:%b-%y}: last trading day' in block
    assert "same two contracts" in block


def test_diesel_drawn_in_barrels_on_brent_axis():
    block = _SRC[_SRC.index('st.subheader("Price Trends'):_SRC.index("# ─── Section 2a")]
    assert 'common.GALLONS_PER_BARREL, "$/barrel"' in block and '_same_unit = f"({_px_unit})" in compare_label' in block


def test_cmo_and_methodology_wording():
    assert "is associated with shocks in other commodity markets" in _SRC
    assert "but industrial metals were" in _SRC and "net transmitters in all four." in _SRC
    assert "with a different group of commodities leading each time" not in _SRC
    # The gas and carbon book sizes each scenario by a dated move in the data: nothing borrowed from Brent ([B]).
    assert "sized from each instrument's worst 10 days" not in _SRC and "([B])" not in _SRC
    assert "([W], with its dates)" in _SRC
    assert "This page starts on 1 Sep 2021" not in common.CARBON_CANDIDATES[0]["note"]


def test_curve_one_day_rule():
    d16, d17 = pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-17")
    def _c(days):
        return pd.DataFrame({"Last trade": pd.to_datetime(days), "Common day": d16})
    assert common.curve_one_day(_c([d17, d16, d16, d17, d16, d16]))          # most behind: Brent 17 Dec
    assert common.curve_one_day(_c([d17, d17, d17, d16]))                    # the back end behind
    assert not common.curve_one_day(_c([d17, d17, d16, d17]))                # one thin contract inside: TTF Mar-27
    assert not common.curve_one_day(_c([d17, d17, d17]))
    assert not common.curve_one_day(_c([d17, d16]).assign(**{"Common day": pd.NaT}))
