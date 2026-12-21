"""Round 4, H3: carbon named by its euro line everywhere, 1-day changes across a day without a trade, a futures row
with no trade yet, the date-range messages, the flat GARCH caption and the Power page's missing EEX file."""
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import power_data  # noqa: E402

T = pd.Timestamp
D = dt.date
RISK = (ROOT / "views" / "risk.py").read_text(encoding="utf-8")
MARKET = (ROOT / "views" / "market.py").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")


# ─── 1 and 2. One carbon name ───

def test_carbon_selector_and_pages_use_the_euro_line_name():
    etc = common.CARBON_CANDIDATES[0]
    coms = common.build_commodities(etc)
    assert "EU Carbon ETC (CARB.MI, EUR)" in coms and "EU Carbon ETC (CARB.L, USD)" not in coms
    assert "CARB.L, USD" not in APP and "`{common.eur_line(_first['ticker'])}`" in APP
    # Both pages take the selected name and the comparison name from the label, so they cannot drift apart.
    assert "selected_commodity = CARBON_LABEL" in RISK and "compare_label = CARBON_LABEL" in RISK
    assert "selected_commodity = ctx.carbon['label']" in MARKET and "compare_label = ctx.carbon['label']" in MARKET
    # The visible Risk caption no longer names the USD line; its help note does.
    cap = RISK[RISK.index("if _EUR_LINE:\n    st.caption("):RISK.index("elif ctx.is_carbon or")]
    assert "so its moves carry no EUR/USD" in cap and "The \"\n" not in cap


def test_risk_correlation_matrix_reads_carbon_on_its_euro_line():
    # The 4x4 matrix went with the oil positions (round 4 book); the book's correlation line reads its own returns,
    # whose carbon position is the euro line.
    assert "common.returns_panel(start_date, end_date, CARBON_SHORT, common.eur_line(CARBON_TICKER))" not in RISK
    assert "Correlation of the two positions' daily returns" in RISK


# ─── 3. A 1-day change from a day without a trade ───

_DAYS = pd.DatetimeIndex(["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"])
_CARB = pd.Series([26.03, 25.375, 25.605, 25.605, 26.89], index=_DAYS)   # CARB.MI on Yahoo, 21 Dec 2026
_VOL = pd.Series([129, 291, 279, 0, 218], index=_DAYS, dtype=float)


def test_untraded_base_finds_16_dec():
    span = common.untraded_base(_CARB, _VOL)
    assert span == (T("2026-12-15"), [T("2026-12-16")])
    assert common.untraded_words(span, _DAYS[-1]) == "no trade on 16 Dec, so it covers 15 Dec to 17 Dec"
    assert round((26.89 / 25.605 - 1) * 100, 2) == 5.02
    assert common.untraded_base(_CARB, _VOL.where(_VOL > 0, 5)) is None   # every day traded
    assert common.untraded_base(_CARB, None) is None                       # no volume known: nothing said
    two = _VOL.copy()
    two[T("2026-12-15")] = 0
    assert common.untraded_words(common.untraded_base(_CARB, two), _DAYS[-1]) == \
        "no trade on 15 Dec, 16 Dec, so it covers 14 Dec to 17 Dec"


def test_unusual_sentence_names_the_span():
    m = re.search(r"^def unusual_sentence\(.*?(?=^\S)", MARKET, re.S | re.M)
    ns = {"MOVE_LO_PCT": 1, "MOVE_HI_PCT": 99, "NEAR_SHARE": 0.10,
          "near_line": lambda c, share=0.10: abs(c['latest'] - c['hi']) <= share * abs(c['hi']),
          "rank_words": lambda c: "above the 99th percentile", "at_rank": lambda c: "is above the 99th percentile"}
    exec(m.group(0), ns)
    c1 = dict(lo=-4.95, hi=4.74, latest=5.02, fires=True)
    s = ns["unusual_sentence"](c1, None, "the 3 years to 17 Dec 2026", "",
                               "no trade on 16 Dec, so it covers 15 Dec to 17 Dec")
    assert "The 1-day change (+5.02%, no trade on 16 Dec, so it covers 15 Dec to 17 Dec) is above" in s


def test_missing_milan_row_is_named():
    p = pd.Series([26.89, 26.90], index=pd.DatetimeIndex(["2026-12-17", "2026-12-21"]))   # no 18 Dec row on Yahoo
    span = common.missing_rows_span(p)
    assert common.untraded_words(span, T("2026-12-21")) == "no row for 18 Dec, so it covers 17 Dec to 21 Dec"
    # A weekend, or Christmas and Good Friday closures, are not named.
    assert common.missing_rows_span(pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-12-18", "2026-12-21"]))) is None
    assert common.missing_rows_span(pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-12-23", "2026-12-28"]))) is None
    assert common.missing_rows_span(pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2027-03-25", "2027-03-30"]))) is None


# ─── 3 and 4. The price header ───

class _Col:
    def __init__(self, out):
        self.out = out

    def metric(self, label, value, *a, help=None, **k):
        self.out.append((label, value, help))


def _run_header(monkeypatch, ticker, batch, state='live'):
    import streamlit as st
    metrics, captions = [], []
    monkeypatch.setattr(common, "shared_download", lambda t, s: batch)
    monkeypatch.setattr(common, "last_trade_on", lambda t, d: None)
    monkeypatch.setattr(common, "last_value_note", lambda *a, **k: "")
    monkeypatch.setattr(common, "futures_row_state", lambda d, now=None: state)
    monkeypatch.setattr(st, "columns", lambda n: [_Col(metrics) for _ in range(n)])
    monkeypatch.setattr(st, "caption", lambda body, *a, **k: captions.append(body + " " + (k.get("help") or "")))
    monkeypatch.setattr(st, "markdown", lambda *a, **k: None)
    core = {"df_analysis": pd.DataFrame({"Price": batch[ticker]}), "rolls": None, "var_99": None}
    common.show_price_header(core, ticker, "X", "$/barrel", batch.index[-1].date(), batch.index[0])
    return metrics, " ".join(captions), core


def _brent(vol_last):
    days = pd.DatetimeIndex(["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18",
                             "2026-12-21"])
    b = pd.DataFrame({"BZ=F": [84.77, 84.78, 83.17, 86.18, 89.66, 90.02, 90.02]}, index=days)
    b.attrs["volume"] = pd.Series([1.0, 2, 3, 4, 5, 6, vol_last], index=days)
    return b


def test_brent_row_with_no_trade_yet_is_left_out(monkeypatch):
    for vol in (0.0, np.nan):
        metrics, caps, core = _run_header(monkeypatch, "BZ=F", _brent(vol))
        assert metrics[0][0].endswith("(18 Dec)") and metrics[1][:2] == ("1-day change to 18 Dec (from 17 Dec)", "+0.40%")
        assert "21 Dec row repeats 18 Dec with no volume, so it is left out: no trade yet" in caps
        assert core["header_moves"]["day"] == T("2026-12-18")


def test_brent_row_kept_when_traded_or_settled(monkeypatch):
    metrics, caps, _ = _run_header(monkeypatch, "BZ=F", _brent(3612.0))
    assert metrics[0][0].endswith("(21 Dec)") and "no trade yet" not in caps
    metrics, caps, _ = _run_header(monkeypatch, "BZ=F", _brent(0.0), state='close')   # a settlement that repeats
    assert metrics[0][0].endswith("(21 Dec)")


def test_carbon_header_help_says_the_change_spans_two_days(monkeypatch):
    b = pd.DataFrame({"CARB.MI": _CARB.values}, index=_DAYS)
    b.attrs["volume"] = _VOL
    metrics, _, core = _run_header(monkeypatch, "CARB.MI", b)
    assert metrics[1] == ("1-day change to 17 Dec (from 16 Dec)", "+5.02%",
                          "Yahoo Finance shows no trade on 16 Dec, so it covers 15 Dec to 17 Dec.")
    assert core["header_moves"]["span_1"] == (T("2026-12-15"), [T("2026-12-16")])


# ─── 5. Date ranges ───

def _status(monkeypatch, first, last, rows):
    monkeypatch.setattr(common, "series_status", lambda t, s, e: dict(
        state=('after' if first > T(e) else 'before' if last < T(s) else 'short' if rows < 31 else 'ok'),
        rows=rows, first=first, last=last))


def test_range_messages(monkeypatch):
    today = D(2026, 12, 21)
    msg = common.range_message
    assert msg("TTF=F", "TTF", D(2026, 12, 1), D(2026, 11, 1), today) == \
        "The start date is after the end date. Choose a start date before the end date."
    assert msg("TTF=F", "TTF", D(2027, 1, 5), D(2027, 2, 1), today).startswith(
        "The start date is after today (21 Dec 2026), so there are no prices yet.")
    _status(monkeypatch, T("2017-10-23"), T("2026-12-18"), 0)
    assert msg("TTF=F", "TTF", D(2017, 1, 1), D(2017, 4, 30), today) == (
        "No figures for TTF: its prices start on 23 Oct 2017, after the end date. Choose a later end date.")
    _status(monkeypatch, T("2017-01-03"), T("2026-12-18"), 29)
    m = msg("CL=F", "WTI", D(2026, 11, 9), D(2026, 12, 18), today)   # 40 calendar days, 29 trading days
    assert m == ("No figures for WTI: 29 trading days with a price from 09 Nov 2026 to 18 Dec 2026, and at least 30 "
                 "are needed. Choose an earlier start date.")
    assert "at least 30 days" not in m
    _status(monkeypatch, T("2021-09-01"), T("2026-12-18"), 20)
    assert msg("CARB.MI", "EU Carbon ETC (CARB.MI, EUR)", D(2021, 8, 1), D(2021, 9, 28), today).endswith(
        "Its prices start on 01 Sep 2021, so choose a later end date.")


def test_thirty_trading_days_are_enough(monkeypatch):
    # 40 calendar days (9 Nov to 18 Dec 2026) with 30 trading days: compute_core gives figures, so no page refuses
    # the range.
    days = pd.bdate_range("2026-11-09", periods=30)
    assert (days[-1] - days[0]).days + 1 == 40
    batch = pd.DataFrame({"X": np.linspace(50, 60, 30) + np.sin(np.arange(30))}, index=days)
    monkeypatch.setattr(common, "_download_batch", lambda t, f, d: batch.rename(columns={"X": t}))
    monkeypatch.setattr(common, "load_close", lambda t, s, e: batch["X"].rename(t))
    monkeypatch.setattr(common, "corr_roll_days", lambda *a, **k: [])
    monkeypatch.setattr(common, "_raw_close", lambda t, s, e: batch["X"])
    core = common.compute_core.__wrapped__("CARB.MI", "TTF=F", days[0].date(), days[-1].date())
    assert core is not None and core["latest_vol"] is not None
    assert common.CORE_MIN_ROWS == 30


# ─── 6. GARCH with alpha near 0 ───

def test_flat_garch_caption_on_the_risk_page():
    assert "The fit found no volatility clustering in this range" in RISK
    blk = RISK[RISK.index("# alpha near 0"):RISK.index("fig_garch, (ax_cv, ax_fc)")]
    assert "params['alpha[1]'] < common.GARCH_MIN_ALPHA" in blk and "abs(_d10 / current_cond_vol - 1) < 0.01" in blk
    assert "GARCH_MIN_ALPHA = common.GARCH_MIN_ALPHA" in MARKET


# ─── 7. EEX's file for the new year not yet online ───

def _http_error(code, url):
    r = requests.Response()
    r.status_code, r.url = code, url
    return requests.HTTPError(f"{code}", response=r)


def test_eex_pending_year_is_returned_and_named(monkeypatch):
    def fetch(year):
        if year == 2027:
            raise _http_error(404, power_data.EEX_URL.format(year=2027))
        return pd.Series([81.04, 80.86], index=pd.DatetimeIndex(["2026-12-11", "2026-12-14"]))
    monkeypatch.setattr(power_data, "fetch_eex_year", fetch)
    s, errors = power_data.load_eua_auctions(D(2026, 12, 1), D(2027, 1, 12), today=D(2027, 1, 12))
    assert errors == [] and s.attrs["pending"] == [(2027, D(2027, 1, 7))]
    src = (ROOT / "views" / "power.py").read_text(encoding="utf-8")
    ns = {"pd": pd, "np": np, "power_data": power_data, "_EUA_MAX_AGE": 14}
    exec(src[src.index("# ─── Page sentences"):src.index("# ─── End of page sentences ───")], ns)
    # The page stops at 7 Jan, the end of EEX's year-end pause; today is Tue 12 Jan 2027.
    out = ns["_stale_sentence"](T("2027-01-07"), T("2027-01-12"), D(2027, 1, 12), s.attrs["pending"])
    assert out == (" The page's data end here, 3 business days before Tue 12 Jan: EEX's 2027 EUA auction file is "
                   "not online yet (first auction Thu 07 Jan), so later days have no EUA auction price.")
    # Without a pending file the generic reason stays.
    assert ns["_stale_sentence"](T("2027-01-07"), T("2027-01-12"), D(2027, 1, 12)).endswith(
        "later days lack a power, gas or carbon price.")
