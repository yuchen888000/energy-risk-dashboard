"""Offline tests of the Market page changes of 20 Dec 2026 (views/market.py, news_data.py): headline filter on real
headlines, the "about the market" rule for showing the list, the 1-day and 5-day change checks, the flat-GARCH rule,
the Risk page's event names, the default country, and the headline fetcher's failure memory and saved answers."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import news_data  # noqa: E402

SRC = (ROOT / "views" / "market.py").read_text(encoding="utf-8")
_filt = {"re": re}
exec(SRC[SRC.index("# ─── Headline relevance ───"):SRC.index("# With an end date in the past, every headline")], _filt)
_chg = {"np": np, "pd": pd, "Path": Path, "common": common, "MOVE_LO_PCT": 1, "MOVE_HI_PCT": 99,
        "NEAR_SHARE": float(re.search(r"^NEAR_SHARE = ([0-9.]+)", SRC, re.M).group(1))}
exec(SRC[SRC.index("# ─── Large changes ───"):SRC.index("# ─── End of large changes ───")], _chg)
_COMS = common.build_commodities({"name": "EU Carbon ETC (CARB.MI, EUR)", "ticker": "CARB.L", "unit": "", "label": ""})
_KW = {k: _filt["_word_pattern"](v["keywords"]) for k, v in _COMS.items()}


def _kept(name, headline):
    com = _COMS[name]
    gas = com["ticker"] == "TTF=F"
    ok = _filt["is_relevant"](headline, _KW[name], gas=gas, keep_us=bool(com.get("keep_us")))
    return ok and (not gas or _filt["is_european_gas"](headline))


# Real headlines (GDELT 16 Dec 2026, oilprice.com 16 Dec 2026, Trading Economics 17 Dec 2026) and the audit's test
# sentences for OPEC as "the oil cartel" (r/32, r/39).
@pytest.mark.parametrize("name,headline,want", [
    ("Brent Crude Oil", "OPEC+ cartel agrees to pause production hikes", True),
    ("Brent Crude Oil", "Oil cartel OPEC+ holds policy steady", True),
    ("WTI Crude Oil", "Oil prices rise as OPEC cartel signals deeper cuts", True),
    ("Diesel (NY Harbor ULSD)", "Japan fines oil firms over diesel price cartel", False),
    ("WTI Crude Oil", "District Metals Corp.: District Completes Phase I Drill Program at Viken Property in Sweden, "
                      "Continuing to Intersect Thick Alum Shale", False),
    ("WTI Crude Oil", "US shale output hits record as rigs climb", True),
    ("Copper (COMEX)", "Copper Rebounds as Tech Stocks Rally", True),
    ("Copper (COMEX)", "Copper stocks rally on Fed cut hopes", False),
    ("Brent Crude Oil", "US sanctions tankers smuggling Iranian oil to China", True),
    ("Brent Crude Oil", "Shell declares force majeure on Nigerian crude exports after pipeline theft", True),
    ("TTF Natural Gas", "Qatar Restarts All Undamaged LNG Production Units", True),
    ("TTF Natural Gas", "Second Qatari LNG Tanker Attacked in a Week as Gulf Shipping Risks Mount", True),
    ("TTF Natural Gas", "QatarEnergy Signals LNG Supply Recovery in 2027", True),
    ("Diesel (NY Harbor ULSD)", "Govt cuts petrol price by Rs5; diesel by Rs4 per litre", False),
    ("Diesel (NY Harbor ULSD)", "Police crack down on fuel theft at depot", False),
])
def test_filter_on_real_headlines(name, headline, want):
    assert _kept(name, headline) == want, _filt["drop_reason"](headline, _KW[name], name.startswith("TTF"), True)


def test_crime_rule_keeps_force_majeure_and_tanker_smuggling():
    crime = "not about the market (another oil, the OPEC Fund, a theft or a cartel)"
    for h in ("Shell declares force majeure on Bonny Light after pipeline theft",
              "Iran seizes foreign tanker for smuggling fuel in the Gulf"):
        assert _filt["drop_reason"](h, _KW["Brent Crude Oil"]) != crime


def test_list_shown_only_with_three_market_headlines():
    # Diesel's kept headlines of 16 Dec 2026: one about the market.
    diesel = ["USDA $8 billion diesel aid for farmers to come in February, farm chief says",
              "Ampol sick of waiting for certainty: $3b biofuel refinery paused",
              "Russian refining sinks to post-Soviet lows"]
    assert not _filt["usable_list"]([{"title": t} for t in diesel])
    wti = ["Oil nears US$88 as Gulf tanker attacks spread",
           "Oil prices extend gains as Middle East tanker attacks fan supply concerns",
           "US Crude Oil Inventories Drop Despite Expected Build"]
    assert _filt["usable_list"]([{"title": t} for t in wti])


def _rets(n=760, seed=1):
    idx = pd.bdate_range("2023-12-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0, 0.02, n), index=idx)


def test_change_check_both_directions():
    r = _rets()
    ch1 = _chg["n_day_changes"](r, 1)
    assert np.allclose(ch1.values, r.values * 100)
    c = _chg["change_check"](ch1, float(ch1.max()) + 1, r.index[-252])
    assert c["fires"] and c["above"] == 0 and _chg["rank_words"](c) == "the highest"
    c = _chg["change_check"](ch1, float(ch1.min()) - 1, r.index[-252])
    assert c["fires"] and _chg["rank_words"](c) == "the lowest"
    c = _chg["change_check"](ch1, float(np.median(ch1)), r.index[-252])
    assert not c["fires"] and _chg["rank_words"](c) == "the 50th percentile"
    assert c["n_days"] == 252 and len(c["beyond"]) == int(((ch1[-252:] < c["lo"]) | (ch1[-252:] > c["hi"])).sum())


def test_five_day_changes_compound_and_skip_rolls():
    r = _rets()
    ch5 = _chg["n_day_changes"](r, 5)
    assert abs(ch5.iloc[-1] - ((1 + r.iloc[-5:]).prod() - 1) * 100) < 1e-9
    skip = pd.DatetimeIndex([r.index[-3]])
    assert r.index[-1] not in _chg["n_day_changes"](r, 5, skip).index
    assert r.index[-6] in _chg["n_day_changes"](r, 5, skip).index


def test_unusual_sentence():
    r = _rets()
    ch1, ch5 = _chg["n_day_changes"](r, 1), _chg["n_day_changes"](r, 5)
    c1 = _chg["change_check"](ch1, float(ch1.min()) - 1, r.index[-252])
    c5 = _chg["change_check"](ch5, float(np.median(ch5)), r.index[-252])
    s = _chg["unusual_sentence"](c1, c5, "the 3 years to 16 Dec 2026")
    assert s.startswith("**Is this move unusual? Yes, the 1-day change.** The 1-day change (")
    assert "is the lowest of 1-day changes" in s and "is at the lowest" not in s and "5-day change" in s and "1st or 99th percentile" in s
    assert not re.search("[\u2013\u2014]", s)
    c1 = _chg["change_check"](ch1, float(np.median(ch1)), r.index[-252])
    assert "Is this move unusual? No.**" in _chg["unusual_sentence"](c1, c5, "x")


def test_flat_garch_rule():
    assert _chg["garch_is_flat"]({"params": {"alpha[1]": 0.0}})
    assert not _chg["garch_is_flat"]({"params": {"alpha[1]": 0.06}})
    assert not _chg["garch_is_flat"](None)


def test_events_are_the_risk_page_events():
    ev = _chg["risk_page_events"](_COMS["WTI Crude Oil"])
    assert ev[pd.Timestamp("2026-04-08")] == "US-Iran ceasefire (announced 07 Apr)"
    assert pd.Timestamp("2025-07-08") not in ev        # a copper event is not on the oil pages
    assert pd.Timestamp("2025-07-08") in _chg["risk_page_events"](_COMS["Copper (COMEX)"])


def test_market_page_wiring():
    assert 'DEFAULT_COUNTRY = "Germany"' in SRC and "_ranked_latest" not in SRC
    assert "not on diesel alone" in SRC
    # The Risk page's GARCH is fitted as views/risk.py fits it.
    assert "common.fit_garch(returns_clean, avg_vol)" in SRC
    assert "common.fit_garch(returns_clean, avg_vol)" in (ROOT / "views" / "risk.py").read_text(encoding="utf-8")
    # Headlines are filled after the checks: both GDELT calls come after the checks table.
    assert SRC.index("st.dataframe(check_tbl") < SRC.index("news_box:\n    news_rows = render_recent_news()")
    # The per-country headline block is gone (no content in 24 fetches of two audits, r/27).
    assert "render_country_news" not in SRC
    # Page order (rx-R2): conclusion with "To watch" first, then the checks, the headlines' place, and the country
    # exposure folded at the bottom, before the export.
    order = [SRC.index("conclusion_box = st.container()"),
             SRC.index("common.watch_line(commodity['ticker'])"),
             SRC.index('st.subheader("Statistical Checks")'),
             SRC.index("news_box = st.container()"),
             SRC.index('with st.expander(f"Who is exposed:'),
             SRC.index('st.subheader("Export Data")')]
    assert order == sorted(order)
    assert SRC.index("conclusion_box = st.container()") < SRC.index("common.show_price_header(")
    # "To watch" is checked today, so it is not shown next to prices of an end date in the past.
    assert '_watch = "" if _past_end else common.watch_line(commodity[\'ticker\'])' in SRC
    # Without an API key the AI block is left out; the headline heading only comes with a list.
    assert "AI summary not enabled" not in SRC
    assert "2x" not in SRC.split("# 4 and 5. Large 1-day")[1].split("check_tbl")[0]


class _Resp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text


def test_failure_remembered_for_ten_minutes():
    calls = []

    def get(url, params=None, timeout=None):
        calls.append(1)
        raise news_data.requests.Timeout()
    news_data._last_call[0] = -1e9
    with pytest.raises(news_data.NewsError, match="did not answer within 10 seconds"):
        news_data.fetch("q", 7, get=get, sleep=lambda s: None, clock=lambda: 1000.0)
    with pytest.raises(news_data.NewsError, match="did not answer within 10 seconds"):
        news_data.fetch("q", 7, get=get, sleep=lambda s: None, clock=lambda: 1000.0 + 599)
    assert len(calls) == 1                               # the second call did not ask GDELT
    out = news_data.fetch("q", 7, get=lambda *a, **k: _Resp(200, "{}"), sleep=lambda s: None,
                          clock=lambda: 1000.0 + 601)
    assert out == []


def test_last_good_survives_a_restart():
    arts = ('{"articles": [{"url": "https://r.com/a", "title": "Europe gas prices rise", '
            '"seendate": "20261219T101500Z", "domain": "r.com"}]}')
    news_data._last_call[0] = -1e9
    out = news_data.fetch("q2", 7, get=lambda *a, **k: _Resp(200, arts), sleep=lambda s: None, clock=lambda: 0.0)
    assert news_data.LAST_GOOD_FILE.exists()
    news_data._last_good.clear()                         # a new server process
    fetched_at, saved = news_data.last_good("q2", 7, now=out[0]["seen"] + pd.Timedelta(hours=2))
    assert saved == out and fetched_at.tzinfo is not None
