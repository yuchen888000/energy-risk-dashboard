"""Offline tests of the diesel (HO=F) and copper (HG=F) additions of 16 Dec 2026.

Run from the repository root with `python -m pytest tests/`. No network: prices are written in by hand.
"""
import ast
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import country_data  # noqa: E402

_COMS = common.build_commodities({"name": "EU Carbon ETC (CARB.L, USD)", "ticker": "CARB.L", "unit": "", "label": ""})


# NYMEX rule 150102.F: the last NYMEX business day of the month before delivery. Expiry days reported at the time:
# Nov 2022 contract 31 Oct 2022 (TAC Energy), May 2022 contract 29 Apr 2022 (fuelsmarketnews), Feb 2026 contract
# 30 Jan 2026 (Sprague, 2 Feb 2026). Holiday months: Good Friday 29 Mar 2024, Memorial Day 31 May 2021.
@pytest.mark.parametrize("delivery,expiry", [
    ("2022-11-01", "2022-10-31"), ("2022-05-01", "2022-04-29"), ("2026-02-01", "2026-01-30"),
    ("2024-04-01", "2024-03-28"), ("2021-06-01", "2021-05-28"), ("2027-01-01", "2026-12-31"),
    ("2026-12-01", "2026-11-30"),
])
def test_ho_expiry(delivery, expiry):
    assert common.contract_expiry("HO", pd.Timestamp(delivery)) == pd.Timestamp(expiry)


def test_ho_is_a_curve_root_with_every_table():
    root = common.CURVE_ROOTS["HO=F"][0]
    assert root == "HO" and common.CURVE_ROOTS["HO=F"][1] == "$/gallon"
    for table in (common._FRONT_AHEAD, common.EXPIRY_RULES, common.EXPIRY_CALENDARS, common._SERIES_CALENDARS,
                  common._CAL_WORDS):
        assert root in table
    assert common.front_by_rule("HO", pd.Timestamp("2026-12-16")) == pd.Timestamp("2027-01-01").date()
    assert common.contract_symbol("HO", pd.Timestamp("2027-01-01")) == "HOF27.NYM"


def test_ho_rule_roll_days():
    days = pd.bdate_range("2022-10-25", "2022-11-04")
    got = common.rule_roll_days("HO", days)
    assert sorted(got) == [pd.Timestamp("2022-10-31"), pd.Timestamp("2022-11-01")]
    assert all(exp == pd.Timestamp("2022-10-31") for _, exp in got.values())


def test_crack_spread_by_hand():
    # Settlements: 15 Dec 2026 HO Jan 27 3.1343, Brent 83.17 (CME, equal to Yahoo); 1 Nov 2022 HO Dec 22 3.6211
    # (Sprague 2 Nov 2022), Brent 94.65.
    ho = pd.Series([3.6211, 3.1343, 3.2], index=pd.to_datetime(["2022-11-01", "2026-12-15", "2026-12-16"]))
    bz = pd.Series([94.65, 83.17], index=pd.to_datetime(["2022-11-01", "2026-12-15"]))
    cr = common.crack_spread(ho, bz)
    assert list(cr.index) == list(pd.to_datetime(["2022-11-01", "2026-12-15"]))   # only days with both legs
    assert cr.loc["2026-12-15"] == pytest.approx(3.1343 * 42 - 83.17)
    assert round(cr.loc["2026-12-15"], 2) == 48.47
    assert round(cr.loc["2022-11-01"], 2) == 57.44


def test_new_commodities_and_comparison():
    d, c = _COMS["Diesel (NY Harbor ULSD)"], _COMS["Copper (COMEX)"]
    assert (d["ticker"], d["unit"], c["ticker"], c["unit"]) == ("HO=F", "$/gallon", "HG=F", "$/lb")
    for v in _COMS.values():
        for k in ("ticker", "unit", "color", "keywords", "news_query", "news_term"):
            assert k in v
    assert d["keep_us"] and c["keep_us"] and _COMS["WTI Crude Oil"]["keep_us"]
    assert not _COMS["Brent Crude Oil"].get("keep_us") and not _COMS["TTF Natural Gas"].get("keep_us")
    assert {t: v[0] for t, v in common.OIL_COMPARE.items()} == {"HO=F": "BZ=F", "HG=F": "BZ=F", "BZ=F": "CL=F",
                                                                "CL=F": "BZ=F"}


def test_book_still_four_commodities():
    tick = common.panel_tickers("EU Carbon ETC", "CARB.L")
    assert list(tick.values()) == ["TTF=F", "CL=F", "BZ=F", "CARB.L"]


def test_country_mode():
    assert country_data.dependency_key("Diesel (NY Harbor ULSD)") == "oil"
    assert country_data.dependency_key("Copper (COMEX)") is None
    assert country_data.dependency_key("Brent Crude Oil") == "oil"
    assert country_data.dependency_key("TTF Natural Gas") == "gas"
    assert country_data.dependency_key("EU Carbon ETC (CARB.L, USD)") == "carbon"


def test_copper_shows_settlements_only(monkeypatch):
    idx = pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-16"])
    batch = pd.DataFrame({"HG=F": [5.235, 5.2435, 5.3355], "HO=F": [3.1581, 3.1343, 3.2558]}, index=idx)
    monkeypatch.setattr(common, "shared_download", lambda t, s: batch)
    monkeypatch.setattr(common, "futures_row_state",
                        lambda day, now=None: "live" if pd.Timestamp(day) >= pd.Timestamp("2026-12-16") else "close")
    hg = common._raw_close("HG=F", "2026-12-01", "2026-12-31")
    ho = common._raw_close("HO=F", "2026-12-01", "2026-12-31")
    # The live row of 16 Dec is left out for both: during US trading Yahoo's live row follows a later contract.
    assert hg.index[-1] == pd.Timestamp("2026-12-15")
    assert ho.index[-1] == pd.Timestamp("2026-12-15")


def test_watch_lines_are_dated():
    import datetime as dt
    for t in ("HO=F", "HG=F"):
        assert common.watch_line(t, today=dt.date(2026, 12, 20)).startswith("To watch (checked 20 Dec 2026): ")
    assert common.watch_line("XX=F") == ""


def test_ai_naming_rule_covers_the_new_names():
    src = (ROOT / "views" / "market.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", "") == "US_CONTRACT_NAMES" for t in n.targets))
    keys = {k.value for k in names.keys}
    assert keys == {"Diesel (NY Harbor ULSD)", "Copper (COMEX)"} <= set(_COMS)


def test_misnamed_ai_sentences_are_dropped():
    src = (ROOT / "views" / "market.py").read_text(encoding="utf-8")
    block = src[src.index("# The two US contracts must not be called"):src.index("# No parameter starts")]
    ns = {"re": __import__("re")}
    exec(block, ns)
    text = "Volatility is 41% annualised. European diesel remains tight. The VaR 99% is -4.8%."
    kept, dropped = ns["drop_misnamed_sentences"](text, "Diesel (NY Harbor ULSD)")
    assert dropped == ["European diesel remains tight."] and "41%" in kept and "-4.8%" in kept
    kept, dropped = ns["drop_misnamed_sentences"]("LME copper fell. COMEX copper rose.", "Copper (COMEX)")
    assert dropped == ["LME copper fell."] and kept == "COMEX copper rose."
    assert ns["drop_misnamed_sentences"]("European diesel x.", "Brent Crude Oil") == ("European diesel x.", [])


def test_event_groups_on_the_risk_page():
    src = (ROOT / "views" / "risk.py").read_text(encoding="utf-8")
    block = src[src.index("macro_events = {"):src.index('st.subheader("Price Trends')]
    for name in ("Diesel (NY Harbor ULSD)", "Copper (COMEX)", "Brent Crude Oil"):
        ns = {"commodity": _COMS[name]}
        exec(block, ns)
        ev = ns["macro_events"]
        if name == "Copper (COMEX)":
            assert set(ev) == {"2025-07-08", "2025-07-31", "2026-09-10"}
        elif name == "Diesel (NY Harbor ULSD)":
            assert "2023-02-05" in ev and "2026-04-08" in ev and "2021-07-14" not in ev and "2024-01-01" not in ev
            assert list(ev) == sorted(ev)
        else:   # Brent: the oil events and the tanker strikes, not the carbon-market dates or the diesel ones
            assert {"2026-04-08", "2026-09-08", "2022-12-05"} <= set(ev)
            assert not {"2021-07-14", "2024-01-01", "2026-01-01", "2023-02-05"} & set(ev)
            assert "diesel" not in ev["2026-07-08"]   # the oil label, not the diesel group's
    for name, has, hasnt in (("TTF Natural Gas", "2022-09-26", "2022-12-05"),
                             ("EU Carbon ETC", "2023-04-18", "2026-09-08")):
        com = next(v for k, v in _COMS.items() if k.startswith(name.split()[0]))
        ns = {"commodity": com}
        exec(block, ns)
        assert has in ns["macro_events"] and hasnt not in ns["macro_events"]


def test_compute_core_uses_settled_rows_only(monkeypatch):
    idx = pd.bdate_range("2026-09-01", "2026-12-16")
    hg = pd.Series([5.0 + 0.001 * i for i in range(len(idx))], index=idx)
    hg.iloc[-1] = 5.5   # the live row of 16 Dec, another contract
    bz = pd.Series([80.0 + 0.01 * i for i in range(len(idx))], index=idx)
    batch = pd.DataFrame({"HG=F": hg, "BZ=F": bz})
    monkeypatch.setattr(common, "_download_batch", lambda t, f, d: batch)
    monkeypatch.setattr(common, "shared_download", lambda t, s: batch)
    monkeypatch.setattr(common, "futures_row_state",
                        lambda day, now=None: "live" if pd.Timestamp(day) >= pd.Timestamp("2026-12-16") else "close")
    core = common.compute_core.__wrapped__("HG=F", "BZ=F", pd.Timestamp("2026-09-01").date(),
                                           pd.Timestamp("2026-12-16").date()) \
        if hasattr(common.compute_core, "__wrapped__") else \
        common.compute_core("HG=F", "BZ=F", pd.Timestamp("2026-09-01").date(), pd.Timestamp("2026-12-16").date())
    assert core['df_analysis']['Price'].dropna().index[-1] == pd.Timestamp("2026-12-15")


def test_ho_contracts_one_tick_apart_match_only_one():
    days = pd.to_datetime(["2026-12-14", "2026-12-15"])
    batch = pd.DataFrame({"HO=F": [3.1581, 3.1343], "HOF27.NYM": [3.1581, 3.1343],
                          "HOG27.NYM": [3.1582, 3.1344]}, index=days)
    assert common.match_front_contract(batch, "HO=F", days[0]) == "HOF27.NYM"


@pytest.mark.parametrize("day,front", [("2026-11-25", "2026-11-01"), ("2026-11-27", "2026-12-01"),
                                       ("2026-12-15", "2026-12-01"), ("2026-12-29", "2026-12-01"),
                                       ("2026-12-30", "2027-01-01")])
def test_hg_front_delivery(day, front):
    # COMEX 111102.E: third last business day of the contract month (Thanksgiving 26 Nov 2026 is a CME holiday).
    assert common.hg_front_delivery(pd.Timestamp(day)) == pd.Timestamp(front)


def test_exception_cluster_text():
    src = (ROOT / "views" / "risk.py").read_text(encoding="utf-8")
    block = src[src.index("def _exception_cluster"):src.index("def _backtest_rows")]
    ns = {"pd": pd}
    exec(block, ns)
    idx = pd.bdate_range("2026-01-01", "2026-12-15")
    bt = pd.DataFrame({"Exc95": False}, index=idx)
    for d in ["2026-02-10", "2026-03-02", "2026-03-05", "2026-03-20", "2026-04-07", "2026-09-01"]:
        bt.loc[d, "Exc95"] = True
    assert ns["_exception_cluster"](bt, "Exc95") == " (5 of the 6 exceptions in Feb to Apr 2026)"
    # Across a year end both years are named; an edge month without exceptions is not.
    bt2 = pd.DataFrame({"Exc95": False}, index=pd.bdate_range("2025-10-01", "2026-06-30"))
    for d in ["2025-12-10", "2025-12-11", "2026-01-05", "2026-01-20", "2026-05-01"]:
        bt2.loc[d, "Exc95"] = True
    assert ns["_exception_cluster"](bt2, "Exc95") == " (4 of the 5 exceptions in Dec 2025 to Jan 2026)"
    # Fewer than half in any three months: nothing.
    bt3 = pd.DataFrame({"Exc95": False}, index=pd.bdate_range("2026-01-01", "2026-12-15"))
    for d in ["2026-01-05", "2026-04-06", "2026-07-06", "2026-10-05"]:
        bt3.loc[d, "Exc95"] = True
    assert ns["_exception_cluster"](bt3, "Exc95") == ""


def test_copper_is_off_the_selector():
    import pathlib
    assert "Copper (COMEX)" in common.RETIRED
    assert "common.RETIRED" in (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text()
