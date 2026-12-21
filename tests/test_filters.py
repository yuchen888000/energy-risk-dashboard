"""Offline test of the headline filter in views/market.py (is_relevant).

Run from the repository root with `python -m pytest tests/`. The page itself is not executed (it downloads
prices and calls Streamlit): the block is cut out of the page source and run on its own, so the test uses
the page's own code and needs no network.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "views" / "market.py").read_text(encoding="utf-8")


def _block(start, end):
    return SRC[SRC.index(start):SRC.index(end)]


_filt = {"re": re}
exec(_block("# ─── Headline relevance ───", "# With an end date in the past, every headline"), _filt)
sys.path.insert(0, str(ROOT))
import common  # noqa: E402  (no download at import)

_COMS = common.build_commodities({"name": "EU Carbon ETC (CARB.MI, EUR)", "ticker": "CARB.L", "unit": "", "label": ""})
_KW = {k: _filt["_word_pattern"](v["keywords"]) for k, v in _COMS.items()}

FILTER_CASES = [
    ("WTI Crude Oil", "Tank barrel production returns to UK after 20 years", False, False),
    ("Brent Crude Oil", "Tank barrel production returns to UK after 20 years", False, False),
    ("Brent Crude Oil", "Brent rises above $95 a barrel as Hormuz traffic slows", False, True),
    ("WTI Crude Oil", "Prices top $100 per barrel for first time since March", False, True),
    ("TTF Natural Gas", "3 European Gas Stocks Investors Should Watch As Energy Costs Stay High", True, False),
    ("TTF Natural Gas", "European gas prices rise as Norwegian outage cuts supply", True, True),
    ("WTI Crude Oil", "EIA reports surprise draw in US crude inventories at Cushing", False, True),
    ("WTI Crude Oil", "US gas prices at the pump fall, AAA says", False, False),
    ("Brent Crude Oil", "EIA reports surprise draw in US crude inventories", False, False),
    ("Brent Crude Oil", "Shell shares jump as oil majors rally", False, False),
    # "gas stocks" are inventories here, not shares
    ("TTF Natural Gas", "Top 3 reasons European gas stocks are falling faster than expected", True, True),
    ("TTF Natural Gas", "Germany's 5 largest gas stocks sites near 80% full", True, True),
    ("TTF Natural Gas", "Top 5 gas stocks to buy as Europe heads into winter", True, False),
    ("TTF Natural Gas", "5 dividend stocks for a European gas winter", True, False),
    # Diesel and copper (added 16 Dec 2026): US contracts, so US stories are kept; inventory headlines are not share
    # tips; "crack down" is not a crack spread.
    ("Diesel (NY Harbor ULSD)", "US distillate stocks fall to lowest since 2005", False, True),
    ("Diesel (NY Harbor ULSD)", "New York Harbor diesel futures jump as EIA shows distillate draw", False, True),
    ("Diesel (NY Harbor ULSD)", "European gasoil stocks fall as Russian exports stay low", False, True),
    ("Diesel (NY Harbor ULSD)", "Police crack down on fuel theft at depot", False, False),
    ("Diesel (NY Harbor ULSD)", "Two refineries restart after outages", False, True),
    ("Copper (COMEX)", "LME copper stocks fall to two-year low", False, True),
    ("Copper (COMEX)", "Trump exempts refined copper from 50% tariff", False, True),
    ("Copper (COMEX)", "Copper miners' shares jump as stocks rally", False, False),
    ("Brent Crude Oil", "Nigerian palm oil firm posts record profit as crude prices rise", False, False),
    ("Brent Crude Oil", "OPEC Fund approves new loans for Africa", False, False),
    ("Copper (COMEX)", "Police arrest three over copper cable theft", False, False),
    ("Diesel (NY Harbor ULSD)", "Diesel thieves target farm tanks", False, False),
    ("Diesel (NY Harbor ULSD)", "Japan fines oil firms over diesel price cartel", False, False),
    # Kept: theft or smuggling as market news.
    ("Brent Crude Oil", "Nigeria loses 100,000 barrels a day of crude to theft", False, True),
    ("Diesel (NY Harbor ULSD)", "Iran fuel smuggling cuts diesel exports", False, True),
    ("Copper (COMEX)", "Copper stocks rally on Fed cut hopes", False, False),
    ("Copper (COMEX)", "Gold hits record on COMEX as LME nickel slides", False, False),
    ("Copper (COMEX)", "Battery maker expands cathode plant in Hungary", False, False),
    # The metal-warehouse words keep a stock headline only when it is about copper.
    ("Brent Crude Oil", "Energy stocks rally as Brent climbs and LME nickel hits record tonnes", False, False),
    ("Diesel (NY Harbor ULSD)", "Russian refining sinks as drone strikes hit plants", False, True),
]


@pytest.mark.parametrize("name,headline,gas,want", FILTER_CASES)
def test_headline_filter(name, headline, gas, want):
    keep_us = bool(_COMS[name].get("keep_us"))
    assert _filt["is_relevant"](headline, _KW[name], gas=gas, keep_us=keep_us) == want, \
        _filt["drop_reason"](headline, _KW[name], gas, keep_us)


# Stock picks with "gas stocks" or "oil stocks" (round 3 of 2026-10-23): a recommendation signal ("stocks for",
# "dividend", "to buy", "to watch", "top N ... stocks") without a storage signal is a stock pick; with a storage
# signal ("full", "storage", "injection" ...) the headline is about inventories and is kept.
STOCK_TIP_CASES = [
    ("Top 5 Gas Stocks for 2026", True),
    ("Top 10 oil stocks for dividends", True),
    ("Top 3 reasons European gas stocks are falling faster than expected", False),
    ("Germany's 5 largest gas stocks sites near 80% full", False),
    ("Top 5 gas stocks to buy as Europe heads into winter", True),
    ("Top 10 gas stocks: storage injections slow as sites near full", False),
    # equity-market stories that mention oil in passing (GDELT, 2026-10-24)
    ("Sharp drops for AI stocks overwhelm markets worldwide as oil prices jump", True),
    ("Wall Street loses ground under pressure from rising oil prices, more swings for Big Tech stocks", True),
    ("Oil prices jump as Hormuz traffic slows", False),
    ("Sensex, Nifty extend losses as crude surges to USD 114, all sectors close in red", True),
    ("Bullion extends losing streak to third day as crude tops $115 per barrel", True),
    ("Defiance Oil Enhanced Options Income ETF (USOY) To Go Ex-Dividend on October 22nd", True),
    ("Indian markets snap 1-week rally following surge in crude, FII outflows", True),
    ("Global Market: European stocks edge lower as Kering slumps, oil prices rise", True),
    ("European gas stocks fall to a five-year low for the time of year", False),
    ("Gas storage stocks close the week 2% lower", False),
    # crypto, single-share technicals and equity flows (audit 2026-10-25, WTI and Brent lists)
    ("With Oil Prices Rising, Bitcoin Remains Stuck Below $85,000. Here Why Im Still Buying Bitcoin Right Now.", True),
    ("UK Oil & Gas (LON: UKOG) Share Price Crosses Above Fifty Day Moving Average", True),
    ("FPIs withdraw Rs 48,056 cr from equities in Oct so far amid elevated crude oil prices", True),
    ("Fed policy, Q2 earnings, crude oil prices among key market triggers next week", True),
    ("Crude oil near $120, to intensify headwinds for economy", False),
    ("U.S. naval blockade threatens to end Iran oil revenues by December", False),
]


@pytest.mark.parametrize("headline,want", STOCK_TIP_CASES)
def test_stock_tip(headline, want):
    assert _filt["is_stock_tip"](headline) == want


@pytest.mark.parametrize("name,headline,want", [
    ("TTF Natural Gas", "Top 5 Gas Stocks for 2026", False),
    ("Brent Crude Oil", "Top 10 oil stocks for dividends", False),
    ("WTI Crude Oil", "Top 10 oil stocks for dividends", False),
])
def test_stock_picks_dropped(name, headline, want):
    keep_us = bool(_COMS[name].get("keep_us"))
    gas = _COMS[name]["ticker"] == "TTF=F"
    assert _filt["is_relevant"](headline, _KW[name], gas=gas, keep_us=keep_us) == want
    assert _filt["drop_reason"](headline, _KW[name], gas, keep_us) == "share tip or stock story"


def test_sports_and_off_topic_headlines_left_out():
    assert not _filt["is_relevant"]("Yankees sign LHP Brent Suter, re-sign LHP Tim Hill", _KW["Brent Crude Oil"])
    carbon = next(k for k, v in _COMS.items() if v["ticker"] == "CARB.L")
    assert not _filt["is_relevant"]("Nutrien NextGen Leader award won by carbon innovator Carli Davis", _KW[carbon])
    assert _filt["is_relevant"]("Ten EU countries support ETS2 discussions", _KW[carbon])
    assert _filt["is_relevant"]("EU carbon price falls 6% as auction supply rises", _KW[carbon])
