"""Round 4, J3 (audits r6/03, r6/05, r6/06, r6/08): carbon statistics stop at the last close, the carbon answer names
an earlier large day and the days a change covers, Market CSV and AI-input names, Power wording and the carried
carbon price."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import power_data  # noqa: E402

T = pd.Timestamp
MARKET = (ROOT / "views" / "market.py").read_text(encoding="utf-8")
POWER = (ROOT / "views" / "power.py").read_text(encoding="utf-8")


def _func(src, name, extra):
    """Exec one top-level function of a page with the names it needs."""
    m = re.search(rf"^def {name}\(.*?(?=^\S)", src, re.S | re.M)
    ns = dict(extra)
    exec(m.group(0), ns)
    return ns[name]


# ─── Item 2: carbon statistics stop at the last close ───
def test_settled_only_drops_a_milan_session_row():
    s = pd.Series([26.03, 26.89, 27.02], index=pd.DatetimeIndex(["2026-12-11", "2026-12-17", "2026-12-21"]))
    during = T("2026-12-21 10:27", tz="Europe/Berlin")
    after = T("2026-12-21 18:00", tz="Europe/Berlin")
    assert list(common.settled_only(s, "CARB.MI", now=during).index) == list(s.index[:2])
    assert common.settled_only(s, "CARB.MI", now=after).equals(s)
    # A past row is a close at any time; other tickers are left as they were.
    assert common.settled_only(s[:2], "CARB.MI", now=during).equals(s[:2])
    assert common.settled_only(s, "TTF=F", now=during).equals(s)


def test_checks_caption_names_a_borsa_session_price():
    # market.py's _kind reads last_value_note: the CARB.MI sentence is about the Borsa Italiana session.
    note = common.last_value_note("CARB.MI", T("2026-12-21").date(), T("2026-12-21"),
                                  T("2026-12-21 10:27", tz="Europe/Berlin"))
    assert "Borsa Italiana session" in note
    assert ('"the last value is a price during today\'s Borsa Italiana session, not the close"\n'
            '         if "Borsa Italiana session" in _lv') in MARKET


def test_market_lead_names_a_latest_price():
    assert '_live = (", latest price" if common.price_kind(_tk, end_date, _header[\'day\']) == "Latest price" else "")' \
        in MARKET


# ─── Item 3: the carbon answer ───
def test_inside_sentence_names_an_earlier_day_beyond_the_band():
    covers = {T("2026-12-17"): "no trade on 16 Dec, so it covers 15 Dec to 17 Dec"}
    f = _func(MARKET, "inside_sentence", {"MOVE_LO_PCT": 1, "MOVE_HI_PCT": 99,
                                          "covers_words": lambda d: covers.get(d, "")})
    days = pd.DatetimeIndex(["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-21"])
    ch1 = pd.Series([0.3, -0.9, 0.0, 5.02, 0.48], index=days)
    c1 = dict(lo=-4.95, hi=4.74, latest=0.48)
    c5 = dict(lo=-10.37, hi=11.38, latest=3.80)
    assert f(ch1, c1, c5, days) == (" 17 Dec, inside these 5 days, rose 5.02%, beyond the 99th percentile of 1-day "
                                    "changes (+4.74%); no trade on 16 Dec, so it covers 15 Dec to 17 Dec.")
    # The last day is the 1-day change already judged; nothing inside the band; no 5-day change judged.
    assert f(ch1, c1, c5, days[-1:]) == ""
    assert f(ch1.where(ch1 < 4, 1.0), c1, c5, days) == ""
    assert f(ch1, c1, None, days) == ""
    # A fall names the 1st percentile.
    assert "fell 6.00%, beyond the 1st percentile of 1-day changes (-4.95%);" in f(
        ch1.where(ch1 < 4, -6.0), c1, c5, days)


def test_day_words_adds_the_covered_days_to_a_1_day_change():
    src = MARKET[MARKET.index("def day_words(day, n=1):"):]
    src = src[:src.index("\n\n\n")]
    ns = {"pd": pd, "common": common, "EVENTS": {}, "_ROLL_ROOT": "",
          "ref3y": {"rets": pd.Series([0.1, 5.02], index=pd.DatetimeIndex(["2026-12-15", "2026-12-17"]))},
          "covers_words": lambda d: "no trade on 16 Dec, so it covers 15 Dec to 17 Dec"}
    exec(src, ns)
    assert ns["day_words"](T("2026-12-17")) == " (no trade on 16 Dec, so it covers 15 Dec to 17 Dec)"
    assert ns["day_words"](T("2026-12-17"), 5) == ""


# ─── Item 4: CSV and names ───
def test_at_rank_reads_as_english():
    rank = {"rank_words": lambda c: c["w"]}
    f = _func(MARKET, "at_rank", rank)
    assert f({"w": "the lowest"}) == "is the lowest" and f({"w": "the highest"}) == "is the highest"
    assert f({"w": "below the 1st percentile"}) == "is below the 1st percentile"
    assert f({"w": "the 4th percentile"}) == "is at the 4th percentile"


def test_csv_price_column():
    f = _func(MARKET, "csv_price_column", {"common": common})
    assert f("TTF=F", "TTF Natural Gas", "€/MWh") == "TTF Natural Gas close (EUR/MWh)"
    assert f("BZ=F", "Brent Crude Oil", "$/barrel") == "Brent Crude Oil settlement ($/barrel)"
    assert f("HO=F", "Diesel (NY Harbor ULSD)", "$/gallon") == "Diesel (NY Harbor ULSD) settlement ($/gallon)"
    assert f("CARB.MI", "EU Carbon ETC", "EUR") == "EU Carbon ETC close (EUR)"


def test_market_names_in_csv_button_and_correlation():
    assert "Brent roll day (left out of the Large 1-day change and Large 5-day change checks)" in MARKET
    assert "f'30-day correlation of daily returns with {compare_name}'" in MARKET
    assert 'label=f"Download {selected_commodity} prices and checks data (CSV)"' in MARKET
    assert 'compare_name = compare_label.split(" (")[0]' in MARKET
    assert "Correlation with {compare_label}" not in MARKET
    assert "Brent Crude Oil ($/barrel)".split(" (")[0] == "Brent Crude Oil"


def test_ai_input_dates_and_past_firings_name_the_check():
    assert """today_date_str = f"{df_analysis.index[-1]:%d %b %Y}\"""" in MARKET
    assert """past_changes.append(f"Large {_lbl} change: fired on""" in MARKET


def test_level_facts_print_the_annualised_pair():
    ns = {"common": common, "pd": pd, "np": np, "VOL_LO_PCT": 5, "VOL_HI_PCT": 95, "ref_name": "the 3 years",
          "ref_short": "3-year", "corr_name": "the 3 years"}
    for name in ("_ann_pair", "_side", "level_facts"):
        m = re.search(rf"^def {name}\(.*?(?=^\S)", MARKET, re.S | re.M)
        exec(m.group(0), ns)
    # Carbon on 21 Dec 2026: 2.03% against a forecast of 1.99% daily, both 32% annualised.
    lines, _ = ns["level_facts"](2.03, 2.90, 1.05, 1.89, 2.02, 1.99, 1.30, 0.70)
    last = lines[-1]
    assert last == ("Current 30-day volatility 32.2% ann. (2.03% daily) is ABOVE the GARCH day-10 forecast 31.6% ann. "
                    "(1.99% daily).")
    assert lines[0].startswith("Current 30-day volatility 32% ann. (2.03% daily) is BELOW the Volatility spike check's "
                               "threshold 46% ann. (2.90% daily)")
    assert any(x.startswith("GARCH day-10 forecast 31.6% ann. (1.99% daily) is BELOW current GARCH volatility 32.1% "
                            "ann. (2.02% daily)") for x in lines)


def test_prose_volatility_and_iso_dates():
    assert common.fmt_vol(2.63) == "42% ann. (2.63% daily)"
    assert common.fmt_vol(2.63, prose=True) == "42% annualised (2.63% daily)"
    assert common.day_text("2026-12-11") == "11 Dec 2026" and common.day_text("n/a") == "n/a"


# ─── Items 5 and 6: Power wording and the carried carbon price ───
_ns = {"pd": pd, "np": np, "power_data": power_data, "_EUA_MAX_AGE": 14}
exec(POWER[POWER.index("# ─── Page sentences"):POWER.index("# ─── End of page sentences ───")], _ns)


def test_last_change_sentence_holds_carbon_at_the_auction():
    s = _ns["_last_change_sentence"](T("2026-12-18"), 45.88, 3.80, 0.0, carbon_held=T("2026-12-14"))
    assert s == ("Since Fri 18 Dec the peak spread rose by 42.08 €/MWh: +45.88 from power, -3.80 from the fuel cost, "
                 "the carbon cost held at the 14 Dec auction price.")
    # A new auction between the two days: the carbon leg is a number again.
    s = _ns["_last_change_sentence"](T("2026-12-11"), 1.0, 0.0, 0.5, carbon_held=None)
    assert s.endswith("-0.50 from the carbon cost.")


def test_watch_line_gives_the_carbon_move_since_the_auction():
    # CARB.MI closed 25.375 on 14 Dec and 26.89 on 17 Dec 2026 (r6/06 C1): +5.97%, about +4.83 €/t on 80.86 €/t,
    # which at 0.36812 tCO2 per MWh of power takes 1.78 €/MWh off the spread.
    move = (26.89 / 25.375 - 1, T("2026-12-14"), T("2026-12-17"))
    items = _ns["_watch_items"](pd.Timestamp("2026-12-21").date(), (T("2026-12-14"), T("2027-01-07")), None,
                                None, None, 80.86, 0.18406 / 0.5, move)
    assert items[-1][1] == ("**Thu 07 Jan 2027**: EEX auctions resume. Until then the page holds carbon at the 14 Dec "
                            "auction price (80.86 €/t); EUA futures keep trading. EU Carbon ETC (CARB.MI, EUR) rose "
                            "5.97% from its 14 Dec close to 17 Dec: on 80.86 €/t that is +4.83 €/t, which would take "
                            "1.78 €/MWh off the spread at 50% (each +5 €/t: 1.84 €/MWh).")
    # A fall adds to the spread; no move keeps the old sentence.
    fall = _ns["_carry_text"]((-0.02, T("2026-12-14"), T("2026-12-17")), 80.86, 0.36812)
    assert fall.endswith("which would add 0.60 €/MWh to the spread at 50%")
    assert _ns["_carry_text"](None, 80.86, 0.36812) == ""


def test_power_names():
    assert 'r2.metric(f"Standard deviation of the last 30 changes' in POWER
    assert '"EUA auction price (EUR/t)"' in POWER
    assert '_labels = [f"Q{p.quarter} {p.year}"' in POWER


def test_new_banned_variants_are_caught():
    import test_glossary as tg
    samples = ["Download X Risk Data (CSV)", "GARCH daily volatility now", "on 89% of delivery days",
               " From 2025Q4 prices", "price (EUR/tCO2)", "Volatility of the last 30 changes", "excl. LULUCF"]
    for s in samples:
        assert any(re.search(rx, s) for rx in tg.BANNED), s
    assert not any(re.search(rx, '"2025Q4"') for rx in tg.BANNED if "Q[1-4]" in rx)
