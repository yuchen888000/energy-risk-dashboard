"""Shared configuration, data loading and cached risk calculations.

Every page imports this module, so the carbon benchmark, the commodity list and the
core risk numbers (volatility, VaR, GARCH, stress period) are defined and computed in one
place. The heavy calculations are wrapped in st.cache_data, so a page that needs a
number another page already computed gets it from the cache.
"""
import re
import datetime as dt
import io
import os
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from arch import arch_model
from arch.univariate import GARCH, StudentsT, ZeroMean
from scipy.stats import chi2, norm

# ─── Carbon Benchmark Resolution ───
# KEUA (KraneShares European Carbon Allowance ETF) stopped trading on NYSE Arca at the close of 13 March 2026 and
# was liquidated on 20 March 2026 (OCC information memo #58438, 27 Feb 2026), so the original EUA proxy no longer
# returns data. We probe a cascade of candidates
# at runtime and label the dashboard from whichever one actually resolves, so the
# stated benchmark can never drift from the series being plotted.
CARBON_CANDIDATES = [
    {
        "ticker": "CARB.L",   # the ETC's key in this code; every page reads its euro line, eur_line(): CARB.MI
        "label": "EU Carbon ETC (CARB.MI, EUR)",
        "short": "EU Carbon ETC",
        "name": "EU Carbon ETC (CARB.MI, EUR)",
        "unit": "ETC price, EUR (tracks EUA futures)",
        "pure_eu": True,
        "note": ("WisdomTree Carbon ETC (ISIN JE00BP2PWW32), read on its euro line on Borsa Italiana (CARB.MI). "
                 "CARB.L, the ETC's USD line on the LSE, carries EUR/USD in every move, so the platform reads carbon "
                 "on the euro line. The ETC tracks ICE EUA futures, but the quote is an ETC share price, not €/t, so "
                 "its returns also carry roll yield and fees. Its series here starts on 01 Sep 2021: WisdomTree gives "
                 "24 Aug 2021 as the ETC's inception date, so Yahoo Finance's earlier rows are not this ETC."),
    },
    {
        "ticker": "KRBN",
        "label": "Global Carbon (KRBN, EUA-weighted)",
        "short": "Global Carbon",
        "name": "Global Carbon (KRBN, EUA-weighted)",
        "unit": "ETF price, USD",
        "pure_eu": False,
        "note": ("KraneShares Global Carbon Strategy ETF. EUA carries the dominant index weight, "
                 "but California (CCA), RGGI, UK (UKA) and Washington (WCA) allowances are also "
                 "included: a correlated proxy for EU carbon, not a pure EUA price."),
    },
    {
        "ticker": "ICLN",
        "label": "Clean Energy Proxy (ICLN)",
        "short": "Clean Energy Proxy",
        "name": "Clean Energy Proxy (ICLN)",
        "unit": "ETF price, USD",
        "pure_eu": False,
        "note": ("Clean-energy equity ETF. This is NOT a carbon allowance price; it is a "
                 "last-resort proxy used only when no carbon instrument resolves."),
    },
]



# How long a fallback carbon benchmark (KRBN, ICLN) is kept before CARB.MI is tried again. CARB.MI itself is kept for
# an hour, like every other download; one empty answer from Yahoo must not switch every visitor to a proxy for an
# hour (20 Dec 2026 fault test, r2/43 #4).
CARBON_RECHECK_SECONDS = 300


class _CarbonFallback(Exception):
    """Raised inside _carbon_primary so that a fallback is never stored in its one-hour cache."""


@st.cache_data(ttl=CARBON_RECHECK_SECONDS, show_spinner="Resolving carbon benchmark...")
def _probe_carbon():
    """The first carbon candidate that yfinance can actually serve, probed on the line the pages read (the ETC's euro
    line, CARB.MI, is asked twice before a proxy is used)."""
    probe_start = (pd.Timestamp.today() - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
    for i, cand in enumerate(CARBON_CANDIDATES):
        for _try in range(2 if i == 0 else 1):
            try:
                probe = yf.download(eur_line(cand["ticker"]), start=probe_start, progress=False)
                if probe is not None and not probe.empty and probe["Close"].squeeze().notna().sum() > 30:
                    return cand
            except Exception:
                pass
    return CARBON_CANDIDATES[-1]


@st.cache_data(ttl=3600, show_spinner=False)
def _carbon_primary():
    """The EU Carbon ETC when Yahoo serves its euro line (CARB.MI), cached for an hour; raises _CarbonFallback
    otherwise (not cached)."""
    cand = _probe_carbon()
    if cand["ticker"] != CARBON_CANDIDATES[0]["ticker"]:
        raise _CarbonFallback
    return cand


def resolve_carbon_benchmark():
    """Return the first carbon candidate that yfinance can actually serve. The EU Carbon ETC is kept for an hour; a
    fallback (KRBN, ICLN) only for CARBON_RECHECK_SECONDS, after which CARB.MI is tried again."""
    try:
        return _carbon_primary()
    except _CarbonFallback:
        return _probe_carbon()


def carbon_fallback_line(carbon):
    """One line for the page when the carbon benchmark is not the EU Carbon ETC, else ''."""
    first = CARBON_CANDIDATES[0]
    if carbon["ticker"] == first["ticker"]:
        return ""
    what = ("a clean-energy equity fund, not a carbon price" if carbon["ticker"] == "ICLN"
            else "not a pure EU carbon price")
    line = eur_line(first["ticker"])
    return (f"⚠️ Yahoo Finance returned no `{line}` prices ({first['label']}), so carbon on this page is "
            f"{carbon['label']}, {what}. `{line}` is tried again every "
            f"{CARBON_RECHECK_SECONDS // 60} minutes.")



# The carbon selector's name before Dec 2026: a saved selection or link with it stays on carbon.
OLD_CARBON_NAMES = ("EU Carbon ETC (CARB.L, USD)",)


OIL_BARREL_TERMS = ['a barrel', 'per barrel', 'barrels a day', 'barrels per day', 'bpd']


# Commodities kept in build_commodities for their helpers and tests but not offered on the pages.
RETIRED = ("Copper (COMEX)",)


def build_commodities(carbon):
    """Commodity definitions. The carbon entry follows whichever benchmark resolved."""
    return {
        "TTF Natural Gas": {
            "ticker": "TTF=F",
            "unit": "€/MWh",
            "color": "steelblue",
            "keywords": ['gas', 'TTF', 'LNG', 'pipeline', 'natural gas', 'methane'],
            # GDELT search for the headline list: any of these phrases, which the page's own keyword filter then
            # narrows (news_data.gdelt_query). Single words under three letters are rejected by GDELT.
            "news_query": '("natural gas" OR LNG OR "gas price" OR "gas storage" OR TTF) (Europe OR European OR Dutch OR Germany OR Britain)',
            "news_term": "gas",   # one word for the per-country search
            "events": "gas",
        },
        "WTI Crude Oil": {
            "ticker": "CL=F",
            "unit": "$/barrel",
            "color": "saddlebrown",
            # "barrel" alone also matches stories such as "Tank barrel production returns to UK", so it counts
            # only as an oil-price unit ("a barrel", "per barrel", "barrels a day").
            "keywords": ['oil', 'crude', 'WTI', 'OPEC', 'petroleum', 'refinery', 'Cushing', 'shale'] + OIL_BARREL_TERMS,
            # US benchmark terms (Cushing, "US crude", shale) so the list is not the same as Brent's.
            "news_query": '("crude oil" OR "oil price" OR WTI OR "oil market" OR OPEC OR Cushing OR "US crude" OR shale)',
            "news_term": "oil",
            "keep_us": True,     # a NYMEX contract: US inventory and production stories are kept
            "events": "oil",
        },
        "Brent Crude Oil": {
            "ticker": "BZ=F",
            "unit": "$/barrel",
            "color": "darkred",
            "keywords": ['oil', 'crude', 'Brent', 'OPEC', 'petroleum', 'North Sea'] + OIL_BARREL_TERMS,
            "news_query": '(Brent OR "crude oil" OR "oil price" OR "oil market" OR OPEC)',
            "news_term": "oil",
            "events": "oil",
        },
        # NYMEX NY Harbor ULSD (HO=F): a US contract in $/gallon, the free daily diesel price on Yahoo Finance. It is
        # not ICE Low Sulphur Gasoil, the European benchmark, which has no free daily series (checked 16 Dec 2026).
        "Diesel (NY Harbor ULSD)": {
            "ticker": "HO=F",
            "unit": "$/gallon",
            "color": "darkorange",
            # "refinery" does not match "refineries" (_word_pattern adds only s or es), so both are listed; "crack
            # spread", not "crack", which also matches "crack down".
            "keywords": ['diesel', 'distillate', 'distillates', 'gasoil', 'gas oil', 'heating oil', 'ULSD',
                         'refinery', 'refineries', 'refining', 'refiner', 'refiners', 'crack spread'],
            "news_query": '(diesel OR distillate OR gasoil OR "heating oil" OR ULSD) (price OR prices OR futures OR market OR exports OR stocks)',
            "news_term": "diesel",
            "keep_us": True,     # a US contract: EIA stocks and New York Harbor stories are kept
            "events": "diesel",
        },
        carbon["name"]: {
            "ticker": carbon["ticker"],
            "unit": carbon["unit"],
            "color": "seagreen",
            # EU carbon market terms only: "carbon" or "emission" alone let in voluntary-credit stories from
            # Indonesia or Uganda and an award for a "carbon innovator" (24 Nov 2026).
            "keywords": ['ETS', 'EU ETS', 'EUA', 'CBAM', 'emissions trading', 'carbon price', 'carbon market',
                         'carbon permit', 'carbon allowance', 'emission allowance', 'carbon border',
                         'market stability reserve'],
            "news_query": '("EU ETS" OR "carbon price" OR "carbon market" OR "emissions trading" OR "carbon allowance" OR "market stability reserve")',
            "news_term": "carbon",
            "events": "carbon",
        },
        # COMEX copper (HG=F), $/lb. Not LME copper: LME prices may not be shown on a public website without an LME
        # licence (LME data distribution page, read 16 Dec 2026).
        # Retired from the selector on 21 Dec 2026: on this platform copper had no question of its own to answer (its
        # real story, the US tariff and the COMEX premium over LME, needs LME prices, which may not be shown
        # publicly). The entry stays so its helpers and tests keep working; RETIRED keeps it off the pages.
        "Copper (COMEX)": {
            "ticker": "HG=F",
            "unit": "$/lb",
            "color": "chocolate",
            # Only "copper": COMEX, LME, smelter and cathode also let gold, aluminium, nickel and battery stories in.
            "keywords": ['copper'],
            "news_query": '(copper OR COMEX OR LME) (price OR prices OR tariff OR tariffs OR futures OR market OR stocks)',
            "news_term": "copper",
            "keep_us": True,     # US tariff stories move COMEX copper
            "events": "copper",
        },
    }


DEFAULT_START = dt.date(2020, 1, 1)
# Diesel and copper are compared with Brent (diesel's daily correlation with Brent since 2017 is about 0.77, with
# the carbon series about 0.07). The oil benchmarks are compared with each other (16 Dec 2026 audit: Brent's daily correlation with the carbon series
# is about 0.02, with WTI about 0.94). TTF is compared with carbon, carbon with TTF.
OIL_COMPARE = {"HO=F": ("BZ=F", "Brent Crude Oil ($/barrel)"), "HG=F": ("BZ=F", "Brent Crude Oil ($/barrel)"),
               "BZ=F": ("CL=F", "WTI Crude Oil ($/barrel)"), "CL=F": ("BZ=F", "Brent Crude Oil ($/barrel)")}
# Tickers shown from settlements only. During US trading Yahoo's latest HG=F row follows the most active contract
# (Mar 27 on 16 Dec 2026) while its settled rows follow the front month (Dec 26), so a live row next to a settled one
# would give a 1-day change between two contracts (+1.84% on 16 Dec against +0.24% and +0.46% for the two contracts).
# HO=F does the same: its live row follows the next contract (HOG27 on 16 Dec 2026) while every settled row since
# 2017 follows the front month by the exchange rule (equal to EIA's NYMEX ULSD contract 1 on all 1,819 common days to
# Apr 2024), so the live row would show a roll that the settlement then undoes.
SETTLED_ONLY = ("HG=F", "HO=F")
# Tickers whose statistics (30-day volatility, percentile, pre-war multiple, VaR, GARCH, the Market page's checks,
# correlations, the book) use settled rows only: SETTLED_ONLY and the two crude benchmarks. A live WTI or Brent row
# is often the next contract (BZ=F and CL=F on 17 Dec 2026) and, at 13:30 Berlin that day, pushed the 4 Nov returns
# out of the window: 39% against 46% (Brent) and 45% (WTI) from settlements (audits r/16, r/18, r/33). For BZ=F
# and CL=F the page header keeps the live price (compute_core's header_price).
STATS_SETTLED_ONLY = SETTLED_ONLY + ("BZ=F", "CL=F")
# Decimals of the header price where two would hide the exchange's tick (HO 0.0001 $/gal, HG 0.0005 $/lb).
PRICE_DECIMALS = {"HO=F": 4, "HG=F": 4}


def berlin_today():
    """Today's date in Berlin. The default end date and the Power page's "is it today" checks use it, so the
    page agrees with the power market's calendar day whatever time zone the server runs in."""
    return pd.Timestamp.now(tz="Europe/Berlin").date()


def context(warn_carbon=True):
    """Everything a page needs to know about the current selection.

    The commodity selector and date inputs live in app.py (keys: commodity,
    start_date, end_date), so the choice carries across pages. When the carbon benchmark is a fallback
    (carbon_fallback_line), the page shows one warning line, unless `warn_carbon` is False (the Power page, which
    prices carbon from EEX). A carbon selection made under another benchmark stays on carbon.
    """
    carbon = resolve_carbon_benchmark()
    commodities = build_commodities(carbon)
    name = st.session_state.get("commodity")
    if name in RETIRED:
        name = None
    if name not in commodities and (name in {c["name"] for c in CARBON_CANDIDATES} or name in OLD_CARBON_NAMES):
        name = carbon["name"]
    if name not in commodities:
        name = next(iter(commodities))
    _fb = carbon_fallback_line(carbon)
    if _fb and warn_carbon:
        st.warning(_fb)
    commodity = commodities[name]
    is_carbon = commodity["ticker"] == carbon["ticker"]
    return SimpleNamespace(
        carbon=carbon,
        commodities=commodities,
        selected_commodity=name,
        commodity=commodity,
        is_carbon=is_carbon,
        compare_ticker=("TTF=F" if is_carbon else OIL_COMPARE[commodity["ticker"]][0]
                        if commodity["ticker"] in OIL_COMPARE else carbon["ticker"]),
        compare_label=("TTF Natural Gas (€/MWh)" if is_carbon else OIL_COMPARE[commodity["ticker"]][1]
                       if commodity["ticker"] in OIL_COMPARE else carbon["label"]),
        start_date=st.session_state.get("start_date", DEFAULT_START),
        end_date=st.session_state.get("end_date", berlin_today()),
    )


# ─── Data Download (cached) ───
CORE_MIN_ROWS = 30   # prices compute_core needs in the range (the Risk and Market pages' figures)
STALE_RUN = 5   # this many identical consecutive closes = a stale feed (suspension, no trading)


_DATA_START = dt.date(2017, 1, 1)   # every price series is downloaded once from here and sliced


def _batch_contracts(ticker, today):
    """Monthly contracts downloaded with a continuous future, for the roll check: from two months before the
    month of `today` to five months after it (contracts that have expired come back empty from Yahoo)."""
    if ticker not in CURVE_ROOTS:
        return []
    root = CURVE_ROOTS[ticker][0]
    months = pd.period_range(pd.Timestamp(today).to_period('M') - 2, pd.Timestamp(today).to_period('M') + 5,
                             freq='M')
    return [f"{root}{MONTH_CODES[p.month - 1]}{p.year % 100:02d}.NYM" for p in months]


# Yahoo's CARB.L reaches back to 4 Jan 2010, but WisdomTree's factsheet gives the ETC's inception as 24 Aug 2021
# (Inception Date 24/08/2021, factsheet dated 30 Oct 2026). Yahoo repeats 15.4525 from 10 Jun 2020 to 31 Aug 2021,
# then 24.59 on 1 Sep; the rows before 10 Jun 2020 are the earlier WisdomTree Carbon (ISIN JE00B3CG6315), closed in
# June 2020. Earlier rows are not this product. CARB.MI is the euro line of the same ETC (ISIN JE00BP2PWW32) on Borsa
# Italiana; Yahoo's first row is 2 Sep 2021.
_SERIES_FIRST_DAY = {"CARB.L": pd.Timestamp("2021-09-01"), "CARB.MI": pd.Timestamp("2021-09-01")}
_MIN_BATCH_ROWS = 250   # fewer rows than this for a series reaching back years means the download came back cut short
# Saved copy of a series, used only when Yahoo returns too little of it (TTF=F from 1 Nov 2026 on the hosted app).
_SAVED_COPIES = {"TTF=F": os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ttf_saved.csv")}


# The same file on GitHub. The daily job (.github/workflows/refresh-ttf.yml) commits to the repository, but a
# running app keeps the file it was deployed with until it is rebooted, so on 4 Nov 2026 the hosted app still read
# a copy ending 30 Oct. The app therefore asks for the latest file first and falls back on its own.
_SAVED_URLS = {"TTF=F": "https://raw.githubusercontent.com/yuchen888000/energy-risk-dashboard/main/data/ttf_saved.csv"}


def _read_saved(ticker):
    """The saved copy of `ticker`: the file on GitHub if it reaches at least as far as the deployed one, otherwise
    the deployed one."""
    local = pd.read_csv(_SAVED_COPIES[ticker], index_col=0, parse_dates=True)
    try:
        r = requests.get(_SAVED_URLS[ticker], timeout=15)
        r.raise_for_status()
        remote = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
        if (remote[ticker].notna().sum() >= local[ticker].notna().sum()
                and remote[ticker].dropna().index.max() >= local[ticker].dropna().index.max()):
            print(f"[saved copy] {ticker} from GitHub: {_coverage(remote[ticker])}", flush=True)
            return remote
    except Exception as e:
        print(f"[saved copy] {ticker} GitHub file not used: {e!r}", flush=True)
    print(f"[saved copy] {ticker} deployed file: {_coverage(local[ticker])}", flush=True)
    return local


def _series_calendar(ticker):
    """The business days of a series, for finding days Yahoo left out: NYMEX for the futures, London for an ETC on
    the London Stock Exchange, Borsa Italiana for one on Borsa Italiana (CARB.MI, audit6 r/10 B2). None for anything
    else."""
    return (NYMEX_BDAYS if ticker.endswith("=F") else LONDON_BDAYS if ticker.endswith(".L")
            else MILAN_BDAYS if ticker.endswith(".MI") else None)


def _skipped_days(days, cal):
    """Business days of `cal` strictly between consecutive dates of `days`, as a list of Timestamps."""
    out = []
    for a, b in zip(days[:-1], days[1:]):
        rng = pd.date_range(pd.Timestamp(a) + pd.Timedelta(days=1), pd.Timestamp(b) - pd.Timedelta(days=1), freq="D")
        out += [d for d in rng if np.is_busday(d.date(), busdaycal=cal)]
    return out


def _coverage(series):
    """Rows with a price and first and last date of a downloaded series, for the app log."""
    s = series.dropna()
    return f"{len(s)} rows, {s.index.min()} to {s.index.max()}" if len(s) else "0 rows"


@st.cache_data(ttl=3600, show_spinner="Fetching market data...")
def _download_batch(ticker, first, today):
    """Daily closes from `first` to `today` exactly as downloaded: one column for `ticker` and, for a continuous
    front-month future (TTF=F, CL=F, BZ=F), one column for each monthly contract of _batch_contracts. Empty if
    unavailable.

    One download per ticker is shared by every calculation (volatility, percentiles, thresholds, VaR and the
    contract roll check), so they all use the same last price: during and after the trading session the latest
    row keeps changing (after the settlement it can be a price from the evening electronic session), and two
    separate downloads a minute apart could disagree. yfinance treats `end` as exclusive, so one day is added.
    """
    tickers = [ticker] + _batch_contracts(ticker, today)
    try:
        data = yf.download(tickers if len(tickers) > 1 else ticker, start=first,
                           end=pd.Timestamp(today) + pd.Timedelta(days=1), progress=False)
    except Exception as e:
        print(f"[download] {ticker} failed: {e!r}", flush=True)
        data = None
    if data is not None and not data.empty:
        # Yahoo can repeat its last row (21 Dec 2026 fault test, audit r5/33 B3): with two rows of one date the Power
        # page stopped on "The truth value of a Series is ambiguous" and the Risk book on "cannot reindex on an axis
        # with duplicate labels". One row per date is kept, the last. (A second row of the same day at another time
        # of day is handled where the rows are matched to dates.)
        data = data[~data.index.duplicated(keep="last")]
    close = None
    if data is not None and not data.empty and 'Close' in data:
        close = data['Close']
        if isinstance(close, pd.Series):
            close = close.to_frame(ticker)
    if close is None or ticker not in close:
        # Nothing for the series. A series with a saved copy goes on with an empty frame and is filled from the copy
        # below (20 Dec 2026 fault test: an empty answer from Yahoo stopped the Power page before the copy was read).
        if ticker not in _SAVED_COPIES:
            return pd.DataFrame()
        close, data = pd.DataFrame(columns=tickers, index=pd.DatetimeIndex([]), dtype=float), None
    # Days Yahoo shows no trades among the last 30 rows with a price: a close on such a day is not a traded price.
    zero_volume, volume = None, None
    try:
        _vol = data['Volume'] if data is not None else None
        _vol = _vol[ticker] if isinstance(_vol, pd.DataFrame) else _vol
        volume = _vol.reindex(close[ticker].dropna().index)
        _vol = volume.tail(30)
        zero_volume = (int((_vol == 0).sum()), len(_vol))
    except Exception:
        pass
    print(f"[download] {ticker} batch: {_coverage(close[ticker])}; all columns {close.notna().sum().to_dict()}", flush=True)
    # A batch download can return far too few rows for the continuous series while the other columns look fine.
    # Ask for it alone before giving up on the series.
    if close[ticker].notna().sum() < _MIN_BATCH_ROWS and len(tickers) > 1:
        try:
            alone = yf.download(ticker, start=first, end=pd.Timestamp(today) + pd.Timedelta(days=1), progress=False)['Close']
            alone = alone[ticker] if isinstance(alone, pd.DataFrame) else alone
            print(f"[download] {ticker} alone: {_coverage(alone)}", flush=True)
            if alone.notna().sum() > close[ticker].notna().sum():
                close = close.reindex(close.index.union(alone.index))
                close[ticker] = alone.reindex(close.index)
        except Exception as e:
            print(f"[download] {ticker} alone failed: {e!r}", flush=True)
    # Still too short: use the saved copy of the same series, and the download only for days after the copy ends.
    saved_to = None
    if close[ticker].notna().sum() < _MIN_BATCH_ROWS and ticker in _SAVED_COPIES:
        saved = _read_saved(ticker)
        saved = saved[(saved.index >= pd.Timestamp(first)) & (saved.index <= pd.Timestamp(today))]
        saved_to = saved[ticker].dropna().index.max()
        # Up to the copy's last day every column comes from the copy, so the series and the monthly contracts
        # stay from one download (a contract price from another download would look like a roll).
        later = close[close.index > saved_to]
        # Live prices are used only if no business day is missing between the copy and them: joined across a gap,
        # the first live price would read as a one-day return (-18.20% on 4 Nov 2026, three trading days of moves).
        _live = later[ticker].dropna()
        _live = _live[_live.index.dayofweek < 5]
        cut = None
        cal = _series_calendar(ticker)
        if cal is not None and len(_live):
            _days = [saved_to] + list(_live.index)
            for _i, (_a, _b) in enumerate(zip(_days[:-1], _days[1:])):
                _miss = _skipped_days([_a, _b], cal)
                if _miss:
                    cut = dict(skipped=_miss, dropped=len(_days) - 1 - _i, last_used=_a)
                    later = later[later.index <= _a]
                    print(f"[download] {ticker} live prices cut: no row for {_miss}", flush=True)
                    break
        close = pd.concat([saved.reindex(columns=close.columns), later]).sort_index()
        print(f"[download] {ticker} filled from saved copy: {_coverage(close[ticker])}", flush=True)
    if ticker in _SERIES_FIRST_DAY:
        close = close[close.index >= _SERIES_FIRST_DAY[ticker]]
    # Yahoo sometimes adds a Saturday or Sunday row with an intraday price from the Sunday
    # evening session (e.g. CL=F, BZ=F). It is not a settlement, so weekend rows are dropped.
    close = close[close.index.dayofweek < 5]
    out = close[close[ticker].notna()].astype(float)
    if saved_to is not None:
        out.attrs["saved_to"] = saved_to
        out.attrs["cut"] = cut
    out.attrs["fetched_at"] = pd.Timestamp.now(tz="Europe/Berlin")
    cal = _series_calendar(ticker)
    if cal is not None and len(out):
        # Also the business days between the last row and today: a price missing at the end moves no return, but the
        # reader should know the latest price is older than it looks.
        out.attrs["skipped"] = _skipped_days(list(out.index[-11:]) + [pd.Timestamp(today)], cal)
    out.attrs["zero_volume"] = zero_volume
    out.attrs["volume"] = volume   # daily volume of the continuous series, so a past end date gets its own counts
    return out


def _empty_close():
    """An empty close series on a date index. An empty Series has a RangeIndex, which cannot be compared with a date
    (TypeError in _slice when Yahoo returned nothing for EURUSD=X or CARB.MI, 20 Dec 2026 fault test)."""
    return pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def _column(batch, name):
    """Column `name` of a shared download (_download_batch), empty if absent, without the download's attrs. The
    attrs hold a volume Series, and pandas compares attrs when it combines series: concatenating two such columns
    raised "The truth value of a Series is ambiguous" (book of WTI and Brent only, 20 Dec 2026 input test)."""
    if name not in batch:
        return _empty_close()
    col = batch[name].copy()
    col.attrs = {}
    return col


def _download_close(ticker, first, today):
    """The continuous series of the shared download (_download_batch), empty if unavailable."""
    return _column(_download_batch(ticker, first, today), ticker)


def _slice(close, start, end):
    if not len(close):
        return _empty_close()
    return close[(close.index >= pd.Timestamp(start)) & (close.index <= pd.Timestamp(end))]


def _download_day():
    """The `today` of the shared download (_download_batch): the Berlin date (berlin_today), the same day the
    default end date and the Power page use. shared_download and compute_core both call this, so they always
    hit the same cached download, whatever time zone the server runs in."""
    return berlin_today()


def shared_download(ticker, start):
    """The shared download (_download_batch) that load_close(ticker, start, ...) reads: the continuous series
    and, for TTF=F, CL=F and BZ=F, the monthly contracts of _batch_contracts. A page that needs a monthly
    contract next to the continuous series calls this, so both come from the same download."""
    return _download_batch(ticker, min(pd.Timestamp(start).date(), _DATA_START), _download_day())


def show_saved_copy_note(start):
    """Say so on the page when the TTF prices include the saved copy."""
    attrs = shared_download("TTF=F", start).attrs
    saved_to = attrs.get("saved_to")
    if saved_to is not None:
        st.caption(f"Yahoo Finance is returning only part of the TTF history (`TTF=F`) to this app. Prices up to "
                   f"{saved_to:%d %b %Y} come from a saved copy of the same series; any later prices are live.")
    cut = attrs.get("cut")
    if cut:
        _no_row = ", ".join(f"{d:%d %b}" for d in cut["skipped"])
        st.warning(f"TTF data stop at {cut['last_used']:%d %b %Y}: Yahoo Finance has no price for {_no_row}, and the "
                   f"saved copy does not reach those days. The {cut['dropped']} later "
                   f"price{'s are' if cut['dropped'] != 1 else ' is'} not used, because a return across the missing "
                   "days would read as a one-day move.")


def roll_adjusted_garch(returns, rolls, ref):
    """fit_garch with each identified roll day's return replaced by the new contract's own return. `rolls` is
    window_rolls' list of (date, contract, series return, new contract return)."""
    r = returns.copy()
    for t, _m, _cr, nr in rolls:
        if t in r.index:
            r.loc[t] = nr
    return fit_garch(r, ref)


def show_skipped_days_note(ticker, start, end=None):
    """Say so when Yahoo left out a business day among the latest rows: the return on the next row then covers
    more than one day. Only days up to the page's end date: a page dated 30 Nov 2025 says nothing about a day
    missing in Nov 2026."""
    skipped = shared_download(ticker, start).attrs.get("skipped")
    if skipped and end is not None:
        skipped = [d for d in skipped if pd.Timestamp(d) <= pd.Timestamp(end)]
    if skipped:
        _no_row = ", ".join(f"{d:%d %b %Y}" for d in skipped)
        st.warning(f"Yahoo Finance has no `{ticker}` price for {_no_row}. A return on the row after a missing day "
                   "covers more than one day.")


_ZERO_VOLUME_NOTE = {"CARB.L", "CARB.MI"}   # thinly traded: say when the latest day has no trade


def untraded_last_row(price, volume):
    """True when the last row of `price` repeats the row before it and Yahoo shows no volume for it (0 or none):
    a row opened before the first trade (BZ=F on Mon 21 Dec 2026 at 07:34 Berlin: 90.02, Friday's price)."""
    p = pd.Series(price, dtype=float).dropna()
    if len(p) < 2 or p.iloc[-1] != p.iloc[-2]:
        return False
    v = volume.get(p.index[-1]) if volume is not None else None
    return v is None or pd.isna(v) or float(v) == 0


def untraded_base(price, volume):
    """(last traded day, days without a trade) behind the 1-day change of `price`, when the row it starts from and
    any rows just before it have zero volume, else None. CARB.MI's +5.02% on 17 Dec 2026 starts from 16 Dec, a row
    with no trade that repeats 15 Dec's close, so it covers 16 and 17 Dec."""
    p = pd.Series(price, dtype=float).dropna()
    if volume is None or len(p) < 3:
        return None
    no_trade = []
    for d in reversed(p.index[:-1]):
        v = volume.get(d)
        if v is None or pd.isna(v) or float(v) != 0:
            return (d, list(reversed(no_trade))) if no_trade else None
        no_trade.append(d)
    return None


def untraded_words(span, last_day):
    """'no trade on 16 Dec, so it covers 15 Dec to 17 Dec' for untraded_base's or missing_rows_span's result."""
    d0, days = span[0], span[1]
    missing = span[2] if len(span) > 2 else []
    _d = lambda xs: ", ".join(f"{d:%d %b}" for d in xs)
    parts = ([f"no trade on {_d(days)}"] if days else []) + ([f"no row for {_d(missing)}"] if missing else [])
    return f"{' and '.join(parts)}, so it covers {d0:%d %b} to {pd.Timestamp(last_day):%d %b}"


def _milan_closed(d):
    """Days Borsa Italiana is closed or may close, so a missing row on them is not named: 1 Jan, Good Friday, Easter
    Monday, 1 May and 24 to 26 and 31 Dec (borsaitaliana.it lists 1 Jan, Good Friday and Easter Monday for 2027,
    read 21 Dec 2026; the others are left out to stay silent rather than wrong)."""
    from dateutil.easter import easter
    d = pd.Timestamp(d).date()
    e = easter(d.year)
    return ((d.month, d.day) in {(1, 1), (5, 1), (12, 24), (12, 25), (12, 26), (12, 31)}
            or d in (e - dt.timedelta(days=2), e + dt.timedelta(days=1)))


def missing_rows_span(price):
    """For a Borsa Italiana line (CARB.MI), the weekdays between the last two rows of `price` that have no row on
    Yahoo Finance, as untraded_words' span (base day, [], missing days), else None. CARB.MI had no row for Fri
    18 Dec 2026, so its change to 21 Dec covers two trading days."""
    p = pd.Series(price, dtype=float).dropna()
    if len(p) < 2:
        return None
    a, b = p.index[-2], p.index[-1]
    gap = [d for d in pd.bdate_range(a + pd.Timedelta(days=1), b - pd.Timedelta(days=1)) if not _milan_closed(d)]
    return (a, [], gap) if gap else None


def header_contract(ticker, start, last_day, today=None):
    """The front contract by the exchange expiry rule (front_by_rule) on `last_day`, for the price header.

    Yahoo's continuous series can move to the next contract a few days before the front one stops trading (BZ=F
    showed Brent Feb 27 on 24 Nov 2026, while Jan 27 traded until 30 Nov). Returns dict(symbol, delivery,
    expiry, tracked, own), where `tracked` is the contract the continuous series shows on `last_day`
    (match_front_contract, None if no single match) and `own` the front contract's own closes up to `last_day`
    from the same download (empty if Yahoo has none). None for a ticker without monthly contracts.

    `today` (a date, given only when the page shows the latest data): when that front contract stopped trading before
    `today`, the next contract is the front month now, and its own closes are used when it has one on `last_day`;
    `expired` then gives (delivery, last trading day) of the contract that stopped. From 1 to 5 Jan 2027 the diesel
    header showed the final settlement of Jan-27, expired on 31 Dec, while the crack and the curve used Feb-27
    (2026-12 audit r/32)."""
    if ticker not in CURVE_ROOTS:
        return None
    root = CURVE_ROOTS[ticker][0]
    d = pd.Timestamp(last_day).normalize()
    delivery = front_by_rule(root, d)
    if delivery is None:
        return None
    batch = shared_download(ticker, start)

    def _own(s):
        o = _column(batch, s).dropna()
        return o[o.index <= d]   # an empty RangeIndex would not compare with a date (past end dates, 24 Nov 2026)
    expiry = contract_expiry(root, pd.Timestamp(delivery))
    sym, own, expired = contract_symbol(root, delivery), None, None
    own = _own(sym)
    if today is not None and expiry is not None and expiry.normalize() < pd.Timestamp(today).normalize():
        nxt = front_by_rule(root, expiry.normalize() + pd.Timedelta(days=1))
        n_own = _own(contract_symbol(root, nxt)) if nxt is not None else None
        if n_own is not None and len(n_own) >= 2 and n_own.index[-1] == d:
            expired = (pd.Timestamp(delivery), expiry)
            delivery, sym, own = nxt, contract_symbol(root, nxt), n_own
            expiry = contract_expiry(root, pd.Timestamp(nxt))
    tracked = match_front_contract(batch, ticker, d) if len(batch) and d in batch.index else None
    return dict(symbol=sym, delivery=delivery, expiry=expiry, tracked=tracked, own=own, expired=expired)


FOLD_LIMIT = 300   # a note longer than this shows its first sentences; the full note is in its "?" tooltip
FOLD_SHOW = 240    # characters of whole sentences kept in view


def fold_caption(body, unsafe_allow_html=False, fold=True, **kw):
    """st.caption for the page notes, kept short: a note over FOLD_LIMIT characters shows its first whole sentences
    up to about FOLD_SHOW characters, and the full note is in the "?" tooltip next to it, so nothing is removed.
    HTML notes, notes with fold=False (the ones a reader must see whole) and notes that would hide less than 80
    characters are shown whole."""
    text = str(body)
    if not fold or unsafe_allow_html or len(text) <= FOLD_LIMIT or kw.get("help"):
        return st.caption(body, unsafe_allow_html=unsafe_allow_html, **kw)
    cut = None
    for m in re.finditer(r"(?<=\.)\s+(?=[A-Z`(\"\[])", text):   # after a full stop only, never after a label
        head = text[:m.start()]
        if (m.start() >= 40 and head.count("(") == head.count(")")
                and (cut is None or m.start() <= FOLD_SHOW)):
            cut = m
        if m.start() > FOLD_SHOW:
            break
    if cut is None or len(text) - cut.end() < 80:
        return st.caption(body, **kw)
    return st.caption(text[:cut.start()], help=text, **kw)


def series_return_phrase(ticker, start, rc, px):
    """The last daily return of the page series `px` (the continuous series behind the volatility, VaR and GARCH),
    worded so it cannot be read as the header's 1-day change when the two differ: on a day the series switched
    contract, or when the series shows another contract than the header. TTF on 24 Nov 2026: `TTF=F` +0.75% (Dec 26
    on 23 Nov to Jan 27 on 24 Nov) while the header gives Dec 26's own +1.66%."""
    px = px.dropna()
    d = px.index[-1]
    out = f"{(float(px.iloc[-1]) / float(px.iloc[-2]) - 1) * 100:+.2f}% on {d:%d %b}"
    if ticker not in CURVE_ROOTS:
        return out
    root = CURVE_ROOTS[ticker][0]
    for t, m, _, nr in (rc or {}).get('rolls') or []:
        if pd.Timestamp(t).normalize() == pd.Timestamp(d).normalize():
            return (out + f" in `{ticker}`, which switched to the {_contract_month(m, root)} contract that day, so it "
                    f"includes the price gap between two contracts, while that contract itself moved {nr * 100:+.2f}%")
    try:
        hc = header_contract(ticker, start, d)
    except Exception:
        hc = None
    if hc is not None and hc["tracked"] is not None and hc["tracked"] != hc["symbol"]:
        return (out + f" in `{ticker}`, which shows the {contract_delivery(hc['tracked'], root):%b-%y} contract, "
                f"not the {hc['delivery']:%b-%y} front month in the price header")
    return out


def pct_change_defined(last, before):
    """% change from `before` to `last`, or None when either is at or below zero: a % change is not defined there
    (WTI: 18.27 on 17 Apr 2020, -37.63 on 20 Apr, 10.01 on 21 Apr; 17 to 21 Apr read "fell 45.21%" while the price
    rose on the day; audit r2/42). simple_returns applies the same rule to every statistic."""
    return (last / before - 1) * 100 if last > 0 and before > 0 else None


def show_price_header(core, ticker, name, unit, end_date, start):
    """The latest price and its moves at the top of the Risk and Market pages. Without them a reader cannot see a
    large move or a wrong price: the statistics below are percentiles and thresholds.

    For TTF, WTI and Brent the figures are those of the front contract by the exchange expiry rule
    (header_contract). When Yahoo's continuous series has already moved to the next contract, the front
    contract's own closes are used, so the 1-day and 5-day changes are moves of one contract and not the price
    gap between two."""
    # compute_core's header_price: the statistics' prices plus WTI's and Brent's live row and any price at or
    # below zero (the statistics use settlements only and leave non-positive prices out).
    price = core.get('header_price', core['df_analysis']['Price']).dropna()
    if len(price) < 2:
        return
    _today_ny = new_york_today() if pd.Timestamp(end_date).date() >= berlin_today() else None
    # A futures row not yet settled that repeats the day before with no volume has had no trade yet: the header
    # stays on the day before, as the statistics and the Risk page's price line do (BZ=F on Mon 21 Dec 2026, 07:34).
    _untraded = None
    if ticker.endswith("=F") and futures_row_state(price.index[-1]) != 'close':
        _d = price.index[-1]
        _hc0 = header_contract(ticker, start, _d, today=_today_ny)
        _own0 = _hc0["own"] if _hc0 is not None else None
        _shown = (_own0, None) if _own0 is not None and len(_own0) >= 2 and _own0.index[-1] == _d else \
            (price, shared_download(ticker, start).attrs.get("volume"))
        if untraded_last_row(*_shown):
            _untraded = (_d, _shown[0].index[-2])
            price = price.iloc[:-1]
            if len(price) < 2:
                return
    last_day = price.index[-1]
    _unit = (unit if ticker in CURVE_ROOTS or ticker in SETTLED_ONLY else "EUR" if ticker.endswith(".MI")
             else "USD")
    _dec = PRICE_DECIMALS.get(ticker, 2)
    hc = header_contract(ticker, start, last_day, today=_today_ny)
    root = CURVE_ROOTS[ticker][0] if ticker in CURVE_ROOTS else None
    # Which contract the figures are, and a note when that is not what Yahoo's continuous series shows:
    #  - the series shows the rule's front contract: its prices, labelled with that contract;
    #  - it shows another contract (or none can be matched) and the front contract has its own close on the last
    #    day: the front contract's own closes;
    #  - otherwise the series' prices, labelled with the contract it shows, or with no contract when none matches.
    own_used, early_note, shown_sym = False, "", None
    if hc is not None:
        t, front = hc["tracked"], hc["symbol"]
        _fm = f"{hc['delivery']:%b-%y}"
        own_ok = len(hc["own"]) >= 2 and hc["own"].index[-1] == last_day
        if t == front and own_ok:
            # The series shows the front contract, but on a roll day (or with a roll in the last 5 days) its 1-day and
            # 5-day changes would splice two contracts (Brent on 2 Nov 2026: -10.94% against Jan 27's own -7.63%).
            # The contract's own closes give moves of the contract the label names.
            price, own_used, shown_sym = hc["own"], True, front
        elif t == front:
            shown_sym = front
        elif own_ok and hc.get("expired"):
            price, own_used, shown_sym = hc["own"], True, front
        elif own_ok:
            price, own_used, shown_sym = hc["own"], True, front
            early_note = (f"Yahoo Finance's continuous series (`{ticker}`) shows the "
                          f"{contract_delivery(t, root):%b-%y} contract on {last_day:%d %b}, while the front month by "
                          f"the exchange expiry rule is {_fm}, trading until {hc['expiry']:%d %b}. "
                          if t is not None else "") + f"The figures above are the {_fm} contract's own prices."
        elif t is not None:
            shown_sym = t
            _ol = (f" Its last price on Yahoo Finance is {float(hc['own'].iloc[-1]):.2f} on "
                   f"{hc['own'].index[-1]:%d %b}." if len(hc["own"]) else "")
            early_note = (f"The figures above are the {contract_delivery(t, root):%b-%y} contract, which Yahoo "
                          f"Finance's continuous series (`{ticker}`) shows on {last_day:%d %b}. The front month by the "
                          f"exchange expiry rule is {_fm}, trading until {hc['expiry']:%d %b}, and it has no price on "
                          f"Yahoo Finance for {last_day:%d %b}.{_ol}")
    if hc is not None and hc.get("expired") and shown_sym == hc["symbol"]:
        # The contract of the last close stopped trading on that day: name the one that is the front month now.
        _ex_d, _ex_e = hc["expired"]
        _since = pd.Timestamp(np.busday_offset(_ex_e.date(), 1, busdaycal=EXPIRY_CALENDARS[root]))
        early_note = (f"{_ex_d:%b-%y} stopped trading on {_ex_e:%d %b}. The figures above are the "
                      f"{hc['delivery']:%b-%y} contract's own prices, the front month since {_since:%d %b}.")
    _hg_month, _hg_note, _hg_own = None, "", ""
    if ticker == "HG=F":
        # Copper: the contract Yahoo's settled row shows (it moved to the most active contract before the front one
        # stopped trading on 18 Dec 2026), the front month in its delivery month, and the most active contract.
        _hi = hg_header_note(price, *hg_contracts(berlin_today()))
        _hg_month = _hi['shown'] or _hi['front']
        _sym = f"HG{MONTH_CODES[_hg_month.month - 1]}{_hg_month.year % 100:02d}.CMX" if _hg_month else None
        _c = hg_contracts(berlin_today())[0]
        if _hi['shown'] and _hi['prev_shown'] != _hi['shown'] and _sym in _c:
            _own = _c[_sym].dropna()
            _own = _own[_own.index <= last_day]
            if len(_own) >= 2 and _own.index[-1] == last_day:
                price, own_used = _own, True   # the shown contract's own moves, not the gap between two contracts
                _hg_own = f" The changes above are the {_hi['shown']:%b-%y} contract's own."
        _f = _hi['front']
        if _f is not None and _hi['shown'] and _hi['shown'] != _f and len(_hi['own']) and _hi['own'].index[-1] == last_day:
            _hg_note = (f"Yahoo Finance's series shows the {_hi['shown']:%b-%y} contract on {last_day:%d %b}; the front "
                        f"month, {_f:%b-%y}, is in its delivery month, trades until {hg_expiry(_f):%d %b} and settled "
                        f"{float(_hi['own'].iloc[-1]):.4f}." + _hg_own)
        elif _f is not None and _f.month == last_day.month and _f.year == last_day.year:
            _hg_note = (f"{_f:%b-%y} is in its delivery month (trading until {hg_expiry(_f):%d %b})"
                        + (f"; the most active contract, {_hi['active'][0]:%b-%y}, settled {_hi['active'][1]:.4f}."
                           if _hi['active'] and _hi['active'][0] != _f else "."))
    last = float(price.iloc[-1])
    ret_1 = pct_change_defined(last, float(price.iloc[-2]))
    ret_5 = pct_change_defined(last, float(price.iloc[-6])) if len(price) >= 6 else None
    _nonpos = [d for d in price.index[-6:] if float(price.loc[d]) <= 0]
    _kind = price_kind(ticker, end_date, last_day)
    _label = (f"{_kind}, {contract_delivery(shown_sym, root):%b-%y} contract ({last_day:%d %b})" if shown_sym
              else f"{_kind}, {_hg_month:%b-%y} contract ({last_day:%d %b})" if _hg_month
              else f"{_kind} ({last_day:%d %b})")
    # The 1-day change from a row without a trade covers more than one day (volume of the series shown only).
    _span1 = None if own_used or _hg_own else untraded_base(price, shared_download(ticker, start).attrs.get("volume"))
    if _span1 is None and ticker.endswith(".MI"):
        _span1 = missing_rows_span(price)
    c1, c2, c3 = st.columns(3)
    c1.metric(_label, f"{last:.{_dec}f} {_unit}")
    c2.metric(f"1-day change to {last_day:%d %b} (from {price.index[-2]:%d %b})", "n/a" if ret_1 is None else f"{ret_1:+.2f}%",
              help=(f"Yahoo Finance shows {untraded_words(_span1, last_day)}." if _span1 else None))
    if len(price) >= 6:
        c3.metric(f"5-day change to {last_day:%d %b} (from {price.index[-6]:%d %b})", "n/a" if ret_5 is None else f"{ret_5:+.2f}%")
    rc = core.get('rolls')
    rolls = [pd.Timestamp(r[0]) for r in rc['rolls']] if rc and rc.get('rolls') else []
    if own_used:
        # One contract's own closes: no roll inside them. When the series switched to this contract within the
        # 5 days, say that the changes are the contract's own and not those of the series.
        _sw = [d for d in rolls if len(price) >= 6 and d > price.index[-6]] if not early_note else []
        if _sw:
            early_note = (f"Yahoo Finance's continuous series (`{ticker}`) switched to the "
                          f"{contract_delivery(shown_sym, root):%b-%y} contract on {_sw[-1]:%d %b}. The changes above "
                          "are that contract's own, not the series', which includes the price gap between two "
                          "contracts.")
        rolls = []
    # Brent switches by the ICE rule on days the roll check cannot always identify once the old contract is gone
    # from Yahoo (1 Dec 2025: BZ=F moved from Jan 26 to Feb 26, so its -0.05% is not the market's +1.27%).
    if ticker == "BZ=F" and not own_used and len(price) >= 7:
        rolls = sorted(set(rolls) | set(brent_roll_days(price.index[-7:])))
    in_5 = [d for d in rolls if len(price) >= 6 and d > price.index[-6]]
    # The two changes as shown, for the Market page's "Is this move unusual?" line (None: not shown).
    core['header_moves'] = dict(day=last_day, ret_1=ret_1, roll_1=last_day in rolls, roll_5=bool(in_5), price=price,
                                span_1=_span1,
                                ret_5=(last / float(price.iloc[-6]) - 1) * 100 if len(price) >= 6 else None)
    bits = [b for b in (early_note, _hg_note) if b]
    if _untraded:
        bits.append(f"Yahoo Finance's {_untraded[0]:%d %b} row repeats {_untraded[1]:%d %b} with no volume, so it is "
                    "left out: no trade yet.")
    if _nonpos and (ret_1 is None or ret_5 is None):
        bits.append(f"{name} settled at {float(price.loc[_nonpos[-1]]):.2f} on {_nonpos[-1]:%d %b %Y}: a % change "
                    "from or to a price at or below zero is not defined.")
    if last_day in rolls and not early_note:
        bits.append(f"{last_day:%d %b} is a contract roll day, so part of the 1-day change is the price gap between "
                    "two contracts.")
    elif in_5:
        _own = ""
        try:
            _c = shared_download(ticker, start)[rc['rolls'][-1][1]].dropna()
            _c = _c[_c.index <= last_day]
            if price.index[-6] in _c.index:
                _own = (f" The {contract_delivery(rc['rolls'][-1][1], CURVE_ROOTS[ticker][0]):%b-%y} contract itself "
                        f"moved {(float(_c.iloc[-1]) / float(_c.loc[price.index[-6]]) - 1) * 100:+.2f}%.")
        except Exception:
            pass
        bits.append(f"The 5-day change includes the contract roll of {in_5[-1]:%d %b}.{_own}")
    note = last_value_note(ticker, end_date, last_day).strip()
    if note:
        bits.append(note)
    if ticker in SETTLED_ONLY:
        bits.append(f"Settlements only, the latest of {last_day:%d %b}: during US trading Yahoo Finance's series quotes "
                    "a later contract, and until New York midnight it writes the evening session into the day's row, "
                    "so a day's row is used once it is final.")
    # The hourly bars are the continuous series', which can move to the next contract before its daily close does
    # (BZ=F on 23 Nov 2026: hourly 86.72 for Feb 27, daily 89.37 for Jan 27). The last trade is shown only when its
    # price is closest to the contract the figures above are.
    _lt = (None if (own_used and hc is not None and hc["tracked"] != shown_sym) or ticker in SETTLED_ONLY
           else last_trade_on(ticker, last_day))
    if _lt is not None and shown_sym is not None:
        _b = shared_download(ticker, start)
        if last_day in _b.index:
            _q = {c: float(_b.at[last_day, c]) for c in _b.columns
                  if c != ticker and pd.notna(_b.at[last_day, c])}
            if _q and min(_q, key=lambda c: abs(_q[c] - _lt[1])) != shown_sym:
                _lt = None
    # Volume up to the page's last day, not the latest download's last 30 rows: on 7 Mar 2022 CARB.L traded 15,130
    # shares and no day of the 30 before had zero volume, while the latest 30 rows (Nov 2026) have 16.
    _vol = shared_download(ticker, start).attrs.get("volume")
    _vol = _vol[_vol.index <= last_day] if _vol is not None else None
    _day_vol = (float(_vol.loc[last_day]) if _vol is not None and last_day in _vol.index
                and pd.notna(_vol.loc[last_day]) else None)
    if _lt is None and ticker in _ZERO_VOLUME_NOTE and (_day_vol == 0 if _day_vol is not None
                                                        else last_day == shared_download(ticker, start).index.max()):
        bits.append(f"Yahoo Finance shows no trade on {last_day:%d %b}, so this price is not a traded price.")
    if _lt is not None:
        _gap = (_lt[1] / last - 1) * 100
        bits.append(f"Last trade on Yahoo Finance: {_lt[1]:.2f} in the hour from {_lt[0]:%H:%M} Berlin time"
                    + (f", {_gap:+.1f}% from the price above, which is the day's "
                       + ("settlement." if ticker.endswith("=F") and futures_row_state(last_day) == 'close' else "row.")
                       if abs(_gap) >= 1 else "."))
    # Thin trading gets its own line, which is never shortened. It makes no claim about the 30-day volatility:
    # CARB.L had no trade on 17 of the 30 days to 17 Dec 2026, yet its 30-day volatility (33.1%) matched the traded
    # euro line's (33.2%) (audits r/05, r/10, r/13).
    _zv = ((int((_vol.tail(30) == 0).sum()), len(_vol.tail(30))) if _vol is not None and len(_vol)
           else shared_download(ticker, start).attrs.get("zero_volume"))
    _zv_line = (f"⚠️ Yahoo Finance shows no trades on {_zv[0]} of the last {_zv[1]} days with a price, so a close on "
                "those days is not a traded price."
                if _zv and _zv[1] and _zv[0] / _zv[1] >= 0.1 else "")
    fetched = shared_download(ticker, start).attrs.get("fetched_at")
    if fetched is not None and pd.Timestamp(end_date).date() >= berlin_today():
        bits.append(f"Yahoo Finance prices fetched at {fetched:%H:%M} Berlin time on {fetched:%d %b}.")
    if bits:
        fold_caption(" ".join(bits))
    if _zv_line:
        fold_caption(_zv_line, fold=False)
    var_99 = core.get('var_99')
    if var_99 is not None and ret_1 is not None and ret_1 < var_99 and last_day not in rolls:
        st.markdown(f"⚠️ **{name} fell {abs(ret_1):.2f}% on {last_day:%d %b}**, more than its 1-day VaR 99% of "
                    f"{abs(var_99):.2f}% (last {core['var_days']} trading days).")
    # `tracked`: the contract Yahoo's continuous series shows on `day` (header_contract), so the forward curve's
    # front tile can say what the header caption says (2026-12 audit6 r/04 C2).
    return dict(last=last, day=last_day, tracked=hc["tracked"] if hc is not None else None)


def _raw_close(ticker, start, end):
    """Daily closes from `start` to `end` (both included), cut from the one shared download."""
    return _slice(settled_only(_column(shared_download(ticker, start), ticker), ticker), start, end)


def settled_only(close, ticker, now=None):
    """`close` without its rows that are not yet a settlement (futures_row_state), for the tickers in
    STATS_SETTLED_ONLY; unchanged for the others. _raw_close and compute_core both call it, so every figure of the
    page uses the same rows. A Borsa Italiana row (CARB.MI) of today during the session (milan_session_row) is left
    out the same way: the statistics stop at the last close, as oil's stop at the last settlement, while the page
    header still shows that row as the latest price (compute_core's header_price)."""
    if ticker.endswith(".MI"):
        _lv = close.last_valid_index()
        return close.drop(_lv) if _lv is not None and milan_session_row(_lv, now) else close
    if ticker not in STATS_SETTLED_ONLY:
        return close
    close = close.dropna()
    while len(close) and futures_row_state(close.index[-1]) != 'close':
        close = close.iloc[:-1]
    return close


def _stale_mask(close):
    """True on the repeated days of any run of STALE_RUN or more identical closes.

    The first day of a run is a real traded price and is kept; the repeats after it are
    not market data (e.g. CARB.L was suspended from June 2020 to August 2021 and the
    feed repeated the last price).
    """
    if close.empty:
        return pd.Series(False, index=close.index)
    same = close.eq(close.shift())
    run_id = (~same).cumsum()
    run_len = close.groupby(run_id).transform('size')
    return same & (run_len >= STALE_RUN)


@st.cache_data(ttl=3600)
def stale_periods(ticker, start, end):
    """(first, last) dates of every excluded stale run in a ticker's series."""
    close = _raw_close(ticker, start, end)
    mask = _stale_mask(close)
    if not mask.any():
        return []
    run_id = (~mask).cumsum()[mask]
    return [(g.index[0].date(), g.index[-1].date()) for _, g in run_id.groupby(run_id)]


def load_close(ticker, start, end):
    """Daily closes with stale repeats set to NaN.

    The dates stay in the index, so a return computed with pct_change(fill_method=None)
    is NaN across the gap instead of one fake return spanning the whole suspension.
    """
    close = _raw_close(ticker, start, end)
    return close.mask(_stale_mask(close))


def break_gaps(series, max_gap_days=7):
    """For line charts: insert a NaN wherever two observations are more than `max_gap_days`
    apart, so the chart shows the gap (e.g. CARB.L's stale 2020-21 period) instead of a
    straight line drawn across it. Weekends and single holidays are left joined."""
    s = series.dropna()
    if len(s) < 2:
        return s
    gaps = s.index.to_series().diff() > pd.Timedelta(days=max_gap_days)
    if not gaps.any():
        return s
    breaks = pd.Series(np.nan, index=s.index[gaps.values] - pd.Timedelta(days=1))
    return pd.concat([s, breaks]).sort_index()


def simple_returns(close):
    """Daily simple returns on the series' own trading days; NaN after a gap or a
    non-positive price (WTI settled negative on 2020-04-20)."""
    return close.where(close > 0).pct_change(fill_method=None)


VOL_DAYS, VOL_MIN = 30, 20   # 30-day volatility: a window of 30 trading days, at least 20 returns in it


def rolling_vol(close):
    """The one definition of 30-day volatility (daily, %) behind every figure on the Risk and Market pages: the
    standard deviation of simple daily returns over the last VOL_DAYS rows of the series' own trading days, given
    only when at least VOL_MIN of those rows have a return.

    `close` is the series on its own trading days with stale repeats set to NaN and the rows kept (load_close).
    A stale run therefore stays inside the window as rows without a return, so a window never reaches back
    across a suspension to fill itself up: after CARB.L's 2020-21 suspension the first figure comes once 20
    returns after the gap exist. compute_core (the page series, the latest figure and the selected-range
    average), the percentile history (vol_context), the Market page's check window (three_year_reference) and
    the GARCH reference all take their 30-day volatility from here; vol_gap explains a missing latest figure."""
    return simple_returns(close).rolling(VOL_DAYS, min_periods=VOL_MIN).std() * 100


def rolling_corr(close, compare, exclude=None):
    """The one definition of 30-day correlation behind every figure on the Risk and Market pages: the Pearson
    correlation of simple daily returns of `close` and `compare` over the last VOL_DAYS rows of `close`'s own
    trading days, given only when at least VOL_MIN of those rows have a return in both series. The same window
    rule as rolling_vol.

    `close` and `compare` are each on their own trading days with stale repeats set to NaN and the rows kept
    (load_close). The returns of `compare` are taken on its own days and placed on the rows of `close`, so a stale
    run or a non-positive price of either series stays inside the window as rows without a pair: a window never
    reaches back across a suspension of the commodity itself (CARB.L in 2020-21 on the carbon page) to fill
    itself up. compute_core (the page line, the latest figure) and three_year_reference (the Market page's
    check window) both take their 30-day correlation from here; corr_gap explains a missing latest figure.

    `exclude`: days left out as rows without a pair (corr_roll_days: the contract roll days of two oil futures)."""
    pairs = pd.DataFrame({'R': simple_returns(close),
                          'CR': simple_returns(compare).reindex(close.index)})
    if exclude is not None and len(exclude):
        pairs.loc[pairs.index.isin(exclude), 'CR'] = np.nan
    return pairs['R'].rolling(VOL_DAYS, min_periods=VOL_MIN).corr(pairs['CR'])


# Oil futures whose continuous series switches contract on days an exchange rule gives (brent_roll_days,
# rule_roll_days), so a correlation between two of them can leave those days out.
_ROLL_RULE_ROOT = {"BZ=F": "BZ", "CL=F": "CL", "HO=F": "HO"}


def corr_roll_days(ticker, compare_ticker, index, compare_index):
    """Days left out of the correlation of two oil futures (Brent, WTI, NY Harbor ULSD): each leg's contract roll
    days by the exchange rule (Brent: brent_roll_days; WTI and ULSD: rule_roll_days, the last trading day and the
    day after), found on that leg's own trading days. The two series switch contract on different days (Brent
    near the start of the month, WTI around the 20th), so a roll day's return holds the gap between two contracts
    on one leg only: on 1 Dec 2026 Brent -0.91% (roll), WTI +4.87%. With them, the Brent-WTI 30-day correlation to
    16 Dec 2026 was 0.89; without them 0.97 (audits r/09, r/33, r/39). Empty for any other pair."""
    if ticker not in _ROLL_RULE_ROOT or compare_ticker not in _ROLL_RULE_ROOT or ticker == compare_ticker:
        return pd.DatetimeIndex([])
    days = set()
    for t, idx in ((ticker, index), (compare_ticker, compare_index)):
        idx = pd.DatetimeIndex(idx)
        if not len(idx):
            continue
        days |= (set(pd.DatetimeIndex(brent_roll_days(idx)).normalize()) if t == "BZ=F"
                 else set(rule_roll_days(_ROLL_RULE_ROOT[t], idx)))
    return pd.DatetimeIndex(sorted(days))


# ─── Core Calculations ───
VAR_WINDOW = 250     # trading days behind the headline VaR and Expected Shortfall


def _var_es(returns):
    """Historical VaR 95%, VaR 99% and ES 97.5% of daily returns, in % (losses negative).

    Quantiles use numpy's default linear interpolation between the two nearest days. ES is
    the mean of the returns at or below the 2.5% quantile (7 of 250 days, about 2.8%).
    """
    q95, q99, q975 = np.percentile(returns, [5, 1, 2.5])
    return q95 * 100, q99 * 100, returns[returns <= q975].mean() * 100


@st.cache_data(ttl=3600, show_spinner="Computing risk metrics...")
def compute_core(ticker, compare_ticker, start, end):
    """Returns, rolling volatility/correlation, VaR, the volatility context (pre-war multiple, percentile since
    the start of the data), the 3-year reference window of the Market page's checks and the contract roll check
    of the latest 30-day window.

    Everything about `ticker` comes from one read of its shared download (_download_batch), inside this one
    cached result, so the percentile, the pre-war multiple, the 3-year reference, VaR and the roll check can
    never come from two different downloads, even after the download cache expires. Returns None when fewer
    than 30 overlapping observations are available. `latest_vol` is the 30-day volatility (rolling_vol) of the
    last day with a price (`vol_asof`); it is None when that day's window (`vol_window`, its last VOL_DAYS
    returns on the series' own trading days) holds fewer than VOL_MIN returns, and `vol_gap` then gives the count
    and the stale runs in the window, so the pages can say why instead of showing an older figure. `latest_corr`
    and `corr_gap` say the same of the 30-day correlation with the comparison series (rolling_corr): the figure of
    `vol_asof`, or None with the count of days with both returns in the window and the stale runs of either series.
    """
    today = _download_day()
    batch = _download_batch(ticker, min(pd.Timestamp(start).date(), _DATA_START), today)
    full = _column(batch, ticker)
    raw = settled_only(full, ticker)
    price = _slice(raw, start, end)
    price = price.mask(_stale_mask(price))
    # The page header's prices: the live row too for WTI and Brent (STATS_SETTLED_ONLY minus SETTLED_ONLY), and
    # prices at or below zero (WTI settled -37.63 on 20 Apr 2020), which the statistics leave out.
    header_price = _slice(raw if ticker in SETTLED_ONLY else full, start, end)
    header_price = header_price.mask(_stale_mask(header_price)).dropna()
    compare = load_close(compare_ticker, start, end)
    # Contract roll days of either leg when both are oil futures: left out of every correlation of this pair.
    _long_from = min(pd.Timestamp(start).date(), _CONTEXT_START)
    corr_excl = corr_roll_days(ticker, compare_ticker, _slice(raw, _long_from, end).index,
                               _raw_close(compare_ticker, _long_from, end).index)
    df = pd.DataFrame({
        'Price': price,
        'Compare': compare,
        # Returns on each series' own trading days, so a stale gap or a non-positive
        # price gives NaN instead of a return that spans the gap.
        'Returns': simple_returns(price),
        'Compare_Returns': simple_returns(compare),
    }).dropna(subset=['Price'])
    if len(corr_excl):
        df.loc[df.index.isin(corr_excl), 'Compare_Returns'] = np.nan
    has_compare = df['Compare'].notna().sum() > 30

    # Percentage returns are undefined across a sign change in the price level.
    # WTI (CL=F) settled negative on 2020-04-20, so non-positive prices are excluded.
    # Only the commodity's own price decides which days are kept: a gap in the comparison
    # series (CARB.L was stale from June 2020 to August 2021) must not remove days from the
    # commodity's volatility and VaR. The comparison is simply missing on those days.
    df_analysis = df[df['Price'] > 0].copy()
    df_analysis['Compare'] = df_analysis['Compare'].where(df_analysis['Compare'] > 0)
    if len(df_analysis) < CORE_MIN_ROWS:
        return None

    # 30-day volatility on the commodity's own trading days, stale days kept as rows without a return
    # (rolling_vol), then read on the days with a price.
    own_vol = rolling_vol(price)
    df_analysis['Volatility'] = own_vol.reindex(df_analysis.index)

    # 30-day correlation of returns (not price levels, to avoid spurious correlation), on the same rows and with
    # the same window rule as the volatility (rolling_corr), then read on the days with a price.
    own_corr = rolling_corr(price, compare, corr_excl)
    df_analysis['Rolling Correlation'] = own_corr.reindex(df_analysis.index)

    # The latest figure is the one of the last day with a price. When that day's 30-day window holds fewer than
    # VOL_MIN returns (after a suspension), there is no latest figure: an older one is not shown in its place.
    vol_asof = df_analysis.index[-1]
    latest_vol = df_analysis['Volatility'].iloc[-1]
    latest_vol = None if pd.isna(latest_vol) else float(latest_vol)
    window_returns = simple_returns(price).loc[:vol_asof].tail(VOL_DAYS)
    # The same for the correlation: the pairs of returns in the last VOL_DAYS rows up to vol_asof.
    latest_corr = df_analysis['Rolling Correlation'].iloc[-1]
    latest_corr = None if pd.isna(latest_corr) else float(latest_corr)
    corr_window = pd.DataFrame({'R': window_returns,
                                'CR': simple_returns(compare).reindex(window_returns.index)})
    corr_window = corr_window[~corr_window.index.isin(corr_excl)].dropna()
    avg_vol = df_analysis['Volatility'].dropna().mean()

    returns_clean = df_analysis['Returns'].dropna()
    # Headline VaR / ES from the last VAR_WINDOW trading days; full-period figures alongside.
    var_returns = returns_clean.tail(VAR_WINDOW)
    var_95, var_99, es_975 = _var_es(var_returns)
    var_95_full, var_99_full, es_975_full = _var_es(returns_clean)

    returns_corr = df_analysis[['Returns', 'Compare_Returns']].dropna()
    overall_corr = returns_corr['Returns'].corr(returns_corr['Compare_Returns'])

    # 30-day volatility since the start of the data (2017) up to today, from the same download: the source of
    # the percentile and the pre-war multiple (vol_context cuts it at the end date).
    hist = _slice(raw, _CONTEXT_START, today)
    hist_vol = rolling_vol(hist.mask(_stale_mask(hist))).dropna()
    # The Market page's 3-year check window ends on the end date, never later, and comes from this same download
    # (the comparison series from its own shared download, the one `compare` above is cut from).
    ref_price = _slice(raw, _CONTEXT_START, end)
    ref_mask = _stale_mask(ref_price)
    # load_close, written out so the stale days of the comparison are known too.
    cmp_raw = _raw_close(compare_ticker, min(pd.Timestamp(start).date(), _CONTEXT_START), end)
    cmp_mask = _stale_mask(cmp_raw)
    ref3y = three_year_reference(ref_price.mask(ref_mask), cmp_raw.mask(cmp_mask), df_analysis,
                                 stale=(ticker, ref_mask), compare_stale=(compare_ticker, cmp_mask),
                                 exclude=corr_excl)

    vol_gap = None
    if latest_vol is None:
        first = window_returns.index[0]
        runs = [(t, a, b) for t, a, b in _stale_runs([(ticker, ref_mask)], ref_mask.index[0], vol_asof)
                if b >= first]
        vol_gap = dict(n=int(window_returns.notna().sum()), need=VOL_MIN, days=len(window_returns), stale=runs)
    corr_gap = None
    if latest_corr is None and has_compare and len(window_returns):
        first = window_returns.index[0]
        runs = sorted([(t, a, b) for t, a, b in _stale_runs([(ticker, ref_mask), (compare_ticker, cmp_mask)],
                                                            ref_mask.index[0], vol_asof) if b >= first],
                      key=lambda r: r[2])
        # A stale run of the comparison that lasts up to the commodity's last price has not ended.
        _cmp_rows = cmp_mask.index[cmp_mask.index <= vol_asof]
        ongoing = bool(runs) and runs[-1][0] == compare_ticker and len(_cmp_rows) > 0 and runs[-1][2] == _cmp_rows[-1]
        corr_gap = dict(n=len(corr_window), need=VOL_MIN, days=len(window_returns), stale=runs, ongoing=ongoing)
    return dict(
        ticker=ticker,
        df_analysis=df_analysis, has_compare=has_compare,
        latest_vol=latest_vol, avg_vol=avg_vol, vol_asof=vol_asof, vol_window=window_returns, vol_gap=vol_gap,
        latest_corr=latest_corr, corr_gap=corr_gap,
        returns_clean=returns_clean, var_95=var_95, var_99=var_99, es_975=es_975,
        var_days=len(var_returns), var_95_full=var_95_full, var_99_full=var_99_full,
        es_975_full=es_975_full,
        overall_corr=overall_corr,
        ref3y=ref3y,
        vol_ctx=vol_context(hist_vol, vol_asof, latest_vol) if latest_vol is not None else None,
        rolls=window_rolls(ticker, batch, window_returns) if latest_vol is not None else None,
        last_download=raw.index[-1] if len(raw) else None,
        header_price=header_price,
        # Days in the selected range with a price at or below zero: no % return starts or ends on them.
        nonpos_days=list(header_price.index[header_price <= 0]),
        # Roll days left out of the correlation (corr_roll_days): in the selected range, and in the latest 30-day
        # window, so the page can say how many.
        corr_roll_days=[d for d in corr_excl if df_analysis.index[0] <= d <= df_analysis.index[-1]],
        corr_window_roll_days=[d for d in corr_excl if len(window_returns) and
                               window_returns.index[0] <= d <= window_returns.index[-1]],
    )


# ─── GARCH(1,1) ───
@st.cache_data(ttl=3600, show_spinner="Fitting GARCH model...")
def garch_drift_explains(now, d1, d10, long_run):
    """True when the move of the GARCH forecast from `now` to day 10 can be put down to the pull towards the long-run
    level: the path goes the same way from now and from day 1, and the long-run level lies on that side of both.
    A small or large last return moves day 1 first: on 18 Dec 2026 Brent fell from 46% now to 43% on day 1 and
    then rose towards its long-run 44%, so "falls because the long-run level is below today's" was wrong
    (2026-12 audits r/27, r/29)."""
    if long_run is None or now <= 0 or abs(d10 / now - 1) < 0.05:
        return False
    up = d10 > now
    return (long_run > now) == up and (long_run > d1) == up and (d10 > d1) == up


def fit_garch(returns_clean, ref_vol):
    """Fit GARCH(1,1) on daily % returns and forecast 10 days ahead. `ref_vol` is the page's reference level,
    an average 30-day volatility (daily, %) from rolling_vol: the Risk page's selected-range average, the Market
    page's check-window average. It only decides whether the GARCH long-run level is shown.

    Returns None if the fit fails (e.g. too short a window).
    """
    garch_returns = returns_clean.dropna() * 100
    try:
        # Student-t shocks: daily energy returns are fat-tailed, a normal distribution
        # understates how often large moves happen.
        model = arch_model(garch_returns, vol='Garch', p=1, q=1, dist='t', rescale=False)
        result = model.fit(disp='off')
        forecast = result.forecast(horizon=10)
    except Exception:
        return None
    forecast_vol = np.sqrt(forecast.variance.iloc[-1])

    # ── Bootstrap 90% CI for GARCH(1,1) 10-day forecast ─────────────────────
    # Resample standardised residuals (ẑ_t = ε_t / σ_t) from the fitted model.
    # For each draw, propagate the GARCH recursion forward 10 steps to obtain a
    # distribution of forecast volatilities; take the 5th / 95th percentiles.
    _N_BOOT   = 500
    _std_z    = (result.resid / result.conditional_volatility).dropna().values
    _omega_b  = result.params['omega']
    _alpha_b  = result.params['alpha[1]']
    _beta_b   = result.params['beta[1]']
    _s2_init  = float(result.conditional_volatility.iloc[-1] ** 2)
    _e2_init  = float(result.resid.iloc[-1] ** 2)   # last shock, net of the fitted mean

    _boot_vols = np.zeros((_N_BOOT, 10))
    _rng = np.random.default_rng(42)
    for _b in range(_N_BOOT):
        _z  = _rng.choice(_std_z, size=10, replace=True)
        _s2 = _s2_init
        _e2 = _e2_init
        for _h in range(10):
            _s2 = _omega_b + _alpha_b * _e2 + _beta_b * _s2
            _boot_vols[_b, _h] = np.sqrt(max(_s2, 1e-8))  # guard against numerical zero
            _e2 = _s2 * _z[_h] ** 2
    # ─────────────────────────────────────────────────────────────────────────

    # Long-run (unconditional) volatility the forecast reverts to: sqrt(ω / (1 − α − β)).
    # Undefined when α + β ≥ 1, since shocks then never fade.
    persistence = _alpha_b + _beta_b
    garch_long_run = float(np.sqrt(_omega_b / (1 - persistence))) if persistence < 1 else None
    # With α + β close to 1 (TTF, Brent and carbon all sit at 0.98 to 0.99) the formula divides
    # by almost zero: small changes in the fit move it a lot, and it can flip between sensible
    # and absurd from one day to the next. So the reference level for comparisons is always the
    # page's average 30-day volatility (`ref_vol`, rolling_vol, not a second definition here); the GARCH
    # value is shown for information only, and only when it is stable (α + β < 0.98 and within 1.5x
    # that average).
    sample_avg_vol = float(ref_vol)
    garch_long_run_ok = (garch_long_run is not None and persistence < 0.98
                         and garch_long_run <= 1.5 * sample_avg_vol)

    return dict(
        params={k: float(result.params[k]) for k in ('omega', 'alpha[1]', 'beta[1]')},
        long_run_vol=sample_avg_vol,         # pages display core['avg_vol'] as the reference
        garch_long_run=garch_long_run,       # √(ω / (1 − α − β)), information only
        garch_long_run_ok=garch_long_run_ok,
        persistence=float(persistence),
        sample_avg_vol=sample_avg_vol,
        nu=float(result.params['nu']) if 'nu' in result.params else None,
        loglikelihood=float(result.loglikelihood),
        conditional_volatility=result.conditional_volatility,
        # conditional_volatility is already a volatility series, no need for sqrt(x**2)
        current_cond_vol=float(result.conditional_volatility.iloc[-1]),
        forecast_vol=forecast_vol.values,
        # Daily volatility forecast for day 5 and day 10 ahead (not holding-period volatility).
        forecast_5d=float(forecast_vol.iloc[4]),
        forecast_10d=float(forecast_vol.iloc[9]),
        # Volatility of the 10-day holding-period return: sqrt of the sum of the 10 daily
        # forecast variances (returns are close to uncorrelated from day to day).
        forecast_cum_10d=float(np.sqrt(forecast.variance.iloc[-1].iloc[:10].sum())),
        ci_lo=np.percentile(_boot_vols, 5, axis=0),
        ci_hi=np.percentile(_boot_vols, 95, axis=0),
    )


# ─── Volatility reference windows ───
# The volatility heading compares today's 30-day volatility with two references that do not roll with the
# market: the pre-war quarter (a calm baseline) and the commodity's whole history since the start of the data
# (its percentile). A rolling 3-year Normal / Elevated / Extreme label was dropped: its cut-offs had no
# industry source and its thresholds moved with the market (low after calm years, high after a crisis).
# The Market page's statistical checks still ask "unusual compared with the last 3 years?", so the 3-year
# window below is kept for them only.
CHECK_WINDOW = 750               # trading days, about 3 years: the Market page's check window
_MIN_HISTORY = 250
ANNUAL = np.sqrt(252)   # daily volatility x sqrt(252) = annualised volatility


def _stale_runs(stales, first, last):
    """[(ticker, first day, last day)] of every run of stale repeats between `first` and `last`, from `stales`
    ((ticker, _stale_mask of its close) pairs; None is skipped)."""
    out = []
    for item in stales:
        if item is None:
            continue
        ticker, mask = item
        m = mask[(mask.index >= first) & (mask.index <= last)]
        if not m.any():
            continue
        run_id = (~m).cumsum()[m]
        out += [(ticker, g.index[0], g.index[-1]) for _, g in run_id.groupby(run_id)]
    return out


def _long_span(first, last):
    """True when a window of CHECK_WINDOW trading days spans more than 3 years and 30 days, i.e. days without a
    price (a suspension masked as stale) pushed its start back."""
    return pd.Timestamp(first) < pd.Timestamp(last) - pd.DateOffset(years=3) - pd.Timedelta(days=30)


def three_year_reference(price, compare, fallback, stale=None, compare_stale=None, exclude=None):
    """The reference window of the Market page's statistical checks: the last CHECK_WINDOW trading days up to
    the end date of the selected range, never later. A past end date is judged against the 3 years before it,
    with no data from after it.

    `price` is the commodity's close from compute_core's download (the only caller) from the start of the data
    to the end date, stale repeats masked (rows kept); `compare` the comparison series over the same span. The
    definitions are compute_core's: simple returns on each series' own trading days, non-positive prices
    dropped, 30-day volatility from rolling_vol (the same figure on the same day as the page's latest value and
    the percentile history) and 30-day correlation from rolling_corr, both read on the days with a price. Returns dict(vol, corr, rets, start, end, n, mean, std, fallback, rows, days,
    short): the last CHECK_WINDOW values of 30-day volatility (daily, %) and of the 30-day correlation of
    returns up to the last day with a price (`end`), and the daily returns from the window's first day to `end`
    (for the 3-year VaR99, the GARCH fit and the counts of days fired); `mean` (of vol) is the GARCH check's
    reference level; `days` are the days with a price from `start` to `end` and `rows` their number, which is
    larger than `n` when some of them have no 30-day volatility (the first days after a suspension); `short` is
    True when the history up to the end date has fewer than CHECK_WINDOW values. If it has fewer than
    _MIN_HISTORY, the selected range (`fallback`, compute_core's df_analysis) is used instead and `fallback` is
    True.

    Stale repeats have no return, so where a series was suspended the CHECK_WINDOW values reach back further
    than 3 years (CARB.L to 2 Apr 2024: from Dec 2019, across its 2020-21 suspension). `long` is True when
    the volatility window spans more than 3 years and 30 days, and `stale` then lists the stale runs inside it
    ((ticker, first, last), from the argument `stale`, (ticker, stale mask of `price`)); `corr_start`,
    `corr_end`, `corr_long` and `corr_stale` say the same of the correlation window, which also loses the stale
    days of the comparison series (`compare_stale`). `corr_own` is True when the correlation window's first day,
    last day or number of values differs from the volatility window's (its values, not its rows), so the page
    names it separately. `exclude`: days left out of the correlation, as in rolling_corr.
    """
    df = pd.DataFrame({'Price': price, 'R': simple_returns(price), 'V': rolling_vol(price),
                       'C': rolling_corr(price, compare, exclude)}).dropna(subset=['Price'])
    df = df[df['Price'] > 0]
    vol = df['V'].dropna().tail(CHECK_WINDOW)
    corr = df['C'].dropna().tail(CHECK_WINDOW)
    rets = df['R'].dropna()
    used_fallback = len(vol) < _MIN_HISTORY
    if used_fallback:
        vol, corr = fallback['Volatility'].dropna(), fallback['Rolling Correlation'].dropna()
        rets = fallback['Returns'].dropna()
        days = fallback.index[fallback.index >= vol.index[0]]
    else:
        rets = rets.loc[vol.index[0]:]
        days = df.index[df.index >= vol.index[0]]
    out = dict(vol=vol, corr=corr, rets=rets, start=vol.index[0], end=days[-1], n=len(vol),
               mean=float(vol.mean()), std=float(vol.std()), fallback=used_fallback,
               rows=len(days), days=days, short=(not used_fallback and len(vol) < CHECK_WINDOW),
               long=False, stale=[], corr_start=None, corr_end=None, corr_long=False, corr_stale=[],
               corr_own=False)
    if not used_fallback:
        out.update(long=_long_span(out['start'], out['end']))
        if out['long']:
            out['stale'] = _stale_runs([stale], out['start'], out['end'])
    if len(corr):
        out.update(corr_start=corr.index[0], corr_end=corr.index[-1])
        if not used_fallback:
            # The correlation window is named on its own whenever its first day, last day or number of values
            # differs from the volatility window's (TTF to 30 Jun 2020: 605 values from 09 Jan 2018 to 24 Jun 2020,
            # after CARB.L went stale on 11 Jun, against 656 volatility values from 20 Nov 2017 to 30 Jun 2020).
            out['corr_own'] = (corr.index[0] != vol.index[0] or corr.index[-1] != vol.index[-1]
                               or len(corr) != len(vol))
            out['corr_long'] = _long_span(corr.index[0], corr.index[-1])
            if out['corr_long']:
                out['corr_stale'] = _stale_runs([stale, compare_stale], corr.index[0], corr.index[-1])
    return out


# Fixed pre-war reference: the last full quarter before the US-Israeli strikes on Iran on 28 Feb 2026.
# A fixed window, like the fixed event dates of the historical scenarios, so the reference does not
# drift with the date range; a percentile alone cannot say "twice as volatile as before the war".
PREWAR_START, PREWAR_END = pd.Timestamp("2025-10-01"), pd.Timestamp("2025-12-31")
_CONTEXT_START = dt.date(2017, 1, 1)


@st.cache_data(ttl=3600, show_spinner=False)
def vol_context(hist_vol, as_of, vol_now):
    """Where `vol_now` (30-day volatility of daily returns, %) sits against the commodity's own history
    up to `as_of`: its percentile rank since the start of the data (Jan 2017, or later where the series starts
    later; TTF=F starts in Oct 2017) and the ratio to the median 30-day volatility of the pre-war quarter
    (Oct to Dec 2025). `hist_vol` is the 30-day volatility from compute_core's download (simple returns, 30-day
    window, stale repeats excluded). The pre-war median is given only when `as_of` is on or after 31 Dec 2025:
    before that the quarter is not complete, and a median of part of it would be labelled as the whole
    quarter."""
    vol = hist_vol[hist_vol.index <= pd.Timestamp(as_of)]
    if len(vol) < 250:
        return None
    # Share of the history strictly below vol_now. Both sides are rounded to 10 decimals first: today's
    # volatility is computed on two paths (compute_core's window and the history here) that can differ by
    # ~1e-14, which would otherwise count today itself as "below today" on some days and not on others.
    h = np.sort(np.round(vol.values, 10))
    now = round(float(vol_now), 10)
    complete = pd.Timestamp(as_of) >= PREWAR_END
    prewar = vol[(vol.index >= PREWAR_START) & (vol.index <= PREWAR_END)]
    pre_med = float(prewar.median()) if complete and len(prewar) >= 20 else None
    return dict(p_all=100.0 * np.searchsorted(h, now, side='left') / len(h), top_all=bool(now >= h.max()),
                all_start=vol.index[0], prewar_incomplete=not complete,
                prewar_median=pre_med, prewar_ratio=(vol_now / pre_med) if pre_med else None)


def day_text(value):
    """An ISO date ("2026-12-11", as Eurostat gives it) written as the pages write dates ("11 Dec 2026"); the value
    unchanged when it is not a date. ISO dates stay only in CSV files (glossary: dates)."""
    d = pd.to_datetime(value, errors='coerce')
    return value if pd.isna(d) else f"{d:%d %b %Y}"


def fmt_vol(daily, decimals=0, prose=False):
    """A daily volatility (%) written the one way the pages use: annualised first, daily in brackets. "ann." in
    tiles, tables and the AI input; `prose` writes "annualised" for a sentence (glossary: volatility words)."""
    return f"{daily * ANNUAL:.{decimals}f}% {'annualised' if prose else 'ann.'} ({daily:.2f}% daily)"


def _ordinal(x):
    n = int(round(x))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


_WAR_START = pd.Timestamp("2026-03-01")
# Oil's 2020 crash, named in the volatility history from March 2020 (WTI and Brent only).
_CRASH_START = pd.Timestamp("2020-03-01")
_OIL_TICKERS = ('CL=F', 'BZ=F', 'HO=F')   # HO=F: -18.1% on 21 Apr 2020, its second largest daily fall since 2017
# Not an energy price: its volatility is not named after the war, and its history is named by its own shock (copper's
# highest 30-day volatility since 2017 is 80% annualised on 5 Aug 2025, after the US tariff moves of July 2025).
_NOT_ENERGY = ('HG=F',)
# A settled continuous close and a single-contract close are the same quote. Half a tick for HO (tick 0.0001 $/gal),
# so two HO contracts one tick apart cannot both match.
_PRICE_TOL = 1e-4
_PRICE_TOL_ROOT = {"HO": 5e-5}
# The download's last day can be a live price, and Yahoo updates the continuous row and the contract rows at
# slightly different moments (on 20 Oct 2026, 00:16 UTC: CL=F 98.09, CLZ26 98.10). On that day the closest
# contract is taken if it is within 0.05% and every other contract is at least 0.05 percentage points farther.
_LAST_TOL = 5e-4
# A continuous front-month series on a given day follows a contract delivering a fixed number of months later:
# TTF and WTI 1 or 2 (the next month, or the one after once the next has expired), Brent 2 or 3 (two months
# ahead, three after the December expiry moved before New Year). Only those contracts are compared, so a
# back-month contract that happens to close at the same price is never taken as the front.
# NY Harbor ULSD (HO) stops trading on the last business day of the month before delivery, so on any day the front
# contract delivers next month, and the one after that once Yahoo has moved its series early.
_FRONT_AHEAD = {"TTF": (1, 2), "CL": (1, 2), "BZ": (2, 3), "HO": (1, 2)}


def match_front_contract(batch, ticker, day):
    """The monthly contract whose close in the shared download (_download_batch) equals the continuous
    series' close on `day`, or None. Only contracts that can be the front month on that day are compared
    (_FRONT_AHEAD). On the download's last day, which can be a live price, the closest contract counts if it is
    within _LAST_TOL and every other contract is at least _LAST_TOL farther; on earlier days the closes must
    agree within _PRICE_TOL and exactly one contract may match. window_rolls and front_month_contract both use
    this rule."""
    if ticker not in CURVE_ROOTS or ticker not in batch or day not in batch.index:
        return None
    cont = batch.at[day, ticker]
    if pd.isna(cont):
        return None
    root = CURVE_ROOTS[ticker][0]
    lo, hi = _FRONT_AHEAD[root]
    m0 = day.year * 12 + day.month
    quotes = {}
    for s in batch.columns:
        if s == ticker:
            continue
        d = contract_delivery(s, root)
        if lo <= d.year * 12 + d.month - m0 <= hi and pd.notna(batch.at[day, s]):
            quotes[s] = batch.at[day, s]
    if day == batch[ticker].dropna().index[-1]:
        gaps = sorted((abs(q / cont - 1), s) for s, q in quotes.items())
        ok = gaps and gaps[0][0] < _LAST_TOL and all(g >= gaps[0][0] + _LAST_TOL for g, _ in gaps[1:])
        return gaps[0][1] if ok else None
    tol = _PRICE_TOL_ROOT.get(root, _PRICE_TOL)
    hits = [s for s, q in quotes.items() if abs(q - cont) < tol]
    return hits[0] if len(hits) == 1 else None


def window_rolls(ticker, batch, window_returns):
    """Contract rolls of a continuous front-month future (TTF=F, CL=F, BZ=F) inside a volatility window.

    `window_returns` are the daily returns behind the latest 30-day volatility and `batch` is the shared
    download (_download_batch): the continuous series and the individual monthly contracts from one download,
    the same one behind the volatility. Each day is matched to the one contract whose
    close equals the continuous close (on the download's last day, which can be a live price, the closest
    contract within _LAST_TOL when all others are at least _LAST_TOL farther). Only contracts that can be the
    front month on that day are compared (_FRONT_AHEAD). A return day is a roll day when the
    continuous close equals contract
    M on that day but did not equal M's close on the day before; its return then contains the gap between two
    contracts, and M's own return that day replaces it. A day is not identified when the continuous close
    matches no single contract on Yahoo Finance (expired contracts are no longer listed) or M has no close on
    the day before; nothing is guessed for those days. For Brent the ICE rule (brent_roll_days) is the page's
    roll calendar, so an unmatched Brent day counts as a roll day only if the rule makes it one.

    Returns None for a ticker without monthly contracts, else dict(rolls, unknown, rule_only, adjusted_vol):
    rolls = [(date, new contract symbol, continuous return, new contract return)], unknown = unidentified
    return days, rule_only = Brent rule days with no contract price to adjust, adjusted_vol = 30-day
    volatility (daily, %) with the new contract's return on the roll days (None if there is no roll)."""
    if ticker not in CURVE_ROOTS or ticker not in batch:
        return None
    r = window_returns.dropna()
    if r.empty:
        return None
    first, last = r.index[0], r.index[-1]
    data = batch[(batch.index >= first - pd.Timedelta(days=14)) & (batch.index <= last)]
    cont = data[ticker].dropna()

    def match(day):
        return match_front_contract(batch, ticker, day)

    rule = set(brent_roll_days(cont.index)) if ticker == "BZ=F" and len(cont) else set()
    rolls, unknown, rule_only = [], [], []
    adj = r.copy()
    for t in r.index:
        pos = cont.index.get_indexer([t])[0]
        m = match(t) if pos > 0 else None
        if m is not None:
            p = cont.index[pos - 1]
            if match(p) == m:
                continue                                  # same contract on both days: no roll
            m_prev = data.at[p, m]
            if pd.notna(m_prev) and abs(m_prev - cont[p]) >= _PRICE_TOL:
                new_ret = data.at[t, m] / m_prev - 1
                rolls.append((t, m, float(r[t]), float(new_ret)))
                adj[t] = new_ret
                continue
        if ticker == "BZ=F":
            if t in rule:
                rule_only.append(t)
            continue                                      # Brent: not a rule day, so not a roll day
        unknown.append(t)
    return dict(rolls=rolls, unknown=unknown, rule_only=rule_only,
                adjusted_vol=float(adj.std() * 100) if rolls else None)


def _contract_month(sym, root):
    code = sym[len(root)]
    return f"{dt.date(2000 + int(sym[len(root) + 1:len(root) + 3]), MONTH_CODES.index(code) + 1, 1):%b-%y}"


def _day_ranges(days, index):
    """Consecutive runs of `days` within `index`, written '08 Sep to 22 Sep 2026' or '19 Oct 2026'; two runs are
    joined with 'and', three or more with commas and 'and' before the last ('02 Feb 2026 and 02 Mar 2026')."""
    pos = sorted(index.get_indexer(days))
    runs, start = [], pos[0]
    for a, b in zip(pos, pos[1:] + [None]):
        if b != a + 1:
            runs.append((index[start], index[a]))
            start = b
    parts = [f"{a:%d %b %Y}" if a == b else
             (f"{a:%d %b} to {b:%d %b %Y}" if a.year == b.year else f"{a:%d %b %Y} to {b:%d %b %Y}")
             for a, b in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def contract_delivery(sym, root):
    """Delivery month (first day) of a monthly contract symbol such as CLZ26.NYM."""
    return dt.date(2000 + int(sym[len(root) + 1:len(root) + 3]), MONTH_CODES.index(sym[len(root)]) + 1, 1)


def rule_roll_days(root, days):
    """For WTI (CL), Dutch TTF (TTF) and NY Harbor ULSD (HO): the days among `days` that are a front contract's last trading day by the
    exchange rule (contract_expiry) or the series' next trading day (_SERIES_CALENDARS: NYMEX business days, so a
    UK-only holiday, on which TTF=F has a price, is not skipped), as {day: (delivery month,
    last trading day)}. Yahoo's continuous series switches contract on or near the expiry, so these are the days
    on which a roll is possible when the roll check (window_rolls) cannot match a contract; they are candidates,
    not identified roll days. Brent has its own rule calendar (brent_roll_days). Empty for other roots."""
    if root not in ("CL", "TTF", "HO") or len(days) == 0:
        return {}
    days = pd.DatetimeIndex(days).normalize()
    cal = _SERIES_CALENDARS[root]
    out = {}
    lo, hi = days.min().to_period('M'), days.max().to_period('M') + 3
    for m in pd.period_range(lo, hi, freq='M'):
        exp = contract_expiry(root, m.to_timestamp())
        nxt = pd.Timestamp(np.busday_offset(exp.date(), 1, busdaycal=cal))
        for d in (exp.normalize(), nxt.normalize()):
            if d in days:
                out[d] = (m.to_timestamp(), exp)
    return out


def roll_sentence(ticker, rc, window_returns, level_name="the Q4 2025 level"):
    """The line under the volatility heading when the 30-day window contains contract roll days, or ''.
    `rc` is compute_core's window_rolls result for `window_returns`. `level_name` is vol_summary's name for the
    Oct to Dec 2025 reference, so the page uses one name for it."""
    if rc is None or not (rc['rolls'] or rc['unknown'] or rc['rule_only']):
        return ""
    root = CURVE_ROOTS[ticker][0]
    idx = window_returns.dropna().index
    parts = []
    if rc['rolls']:
        # A roll found on a row that is not yet a settlement (futures_row_state) is read from a price that can
        # still change, and Yahoo can rewrite the row, so the day says so.
        days = [f"{t:%d %b %Y} ({ticker} {cr * 100:+.2f}%, the {_contract_month(m, root)} contract it switched to "
                f"{nr * 100:+.2f}%"
                + (f"; read from the latest price of {t:%d %b}, which can still change"
                   if futures_row_state(t) != 'close' else "") + ")"
                for t, m, cr, nr in rc['rolls']]
        parts.append(f"Contract roll days in this 30-day window: {' and '.join(days)}. On a roll day the "
                     "series' return includes the price gap between two contracts. With the new contract's own "
                     f"return on {'that day' if len(days) == 1 else 'those days'}, the 30-day volatility is "
                     f"{rc['adjusted_vol'] * ANNUAL:.0f}% annualised ({rc['adjusted_vol']:.2f}% daily).")
    if rc['rule_only']:
        parts.append(f"{_day_ranges(rc['rule_only'], idx)} {'is a roll day' if len(rc['rule_only']) == 1 else 'are roll days'} "
                     "by the NYMEX Brent rule, but the series' close matches no single monthly contract on Yahoo "
                     "Finance, so no adjusted figure is given.")
    if rc['unknown']:
        cand = roll_candidates(root, rc)
        if root in ("CL", "TTF", "HO") and rc['rolls'] and not cand:
            # The month's roll is identified and no other expiry by the exchange rule falls in these days:
            # state the fact rather than leave an open doubt.
            parts.append(f"For {_day_ranges(rc['unknown'], idx)} the roll check cannot compare the close with the "
                         "expiring contract, which Yahoo Finance no longer lists; by the exchange rule the only "
                         "switch due in or just after those days is the roll identified above.")
        else:
            parts.append(f"Roll days not identified for {_day_ranges(rc['unknown'], idx)}: the series' close matches "
                         "no single monthly contract on Yahoo Finance (expired contracts are no longer listed), so a "
                         "roll on those days is neither ruled out nor adjusted.")
        if cand:
            parts.append(rule_roll_sentence(cand))
    if rc['rolls']:
        parts.append(f"The heading, the percentile and the multiple of {level_name} use the unadjusted figure, because "
                     "the history they are compared with contains roll days too.")
    return " ".join(parts)


def roll_candidates(root, rc):
    """rule_roll_days for the unidentified days of a roll check, without contracts whose roll was identified (on
    their expiry or the day after): {day: (delivery month, last trading day)}."""
    if rc is None or not rc.get('unknown'):
        return {}
    cand = rule_roll_days(root, rc['unknown'])
    found = {pd.Timestamp(t).normalize() for t, _, _, _ in rc['rolls']}
    cal = _SERIES_CALENDARS.get(root)
    return {d: (m, exp) for d, (m, exp) in cand.items()
            if not ({exp.normalize(), pd.Timestamp(np.busday_offset(exp.date(), 1, busdaycal=cal))} & found)}


def roll_line(ticker, rc):
    """The one short line on the page under the volatility heading (Risk and Market): the identified roll days, the
    contract switched to, the 30-day volatility with the new contract's own return, and a likely roll the check could
    not identify (by the exchange rule), which the adjusted figure still contains. '' when there is nothing to say.
    The full breakdown is roll_sentence, which the pages fold."""
    if rc is None or ticker not in CURVE_ROOTS:
        return ""
    root = CURVE_ROOTS[ticker][0]
    def _early(t, m):
        # Yahoo can move its series to the next contract before the old one stops trading (Brent on 3 Dec 2026:
        # BZ=F moved to Mar 27 while Feb 27 trades until 30 Dec). Say so: that day is not an exchange roll.
        try:
            prev = pd.Timestamp(contract_delivery(m, root)) - pd.DateOffset(months=1)
            exp = contract_expiry(root, prev)
        except Exception:
            return ""
        return (f", which `{ticker}` switched to before the {prev:%b-%y} contract stops trading on {exp:%d %b}"
                if pd.Timestamp(t).normalize() < pd.Timestamp(exp).normalize() else "")
    bits = [f"{pd.Timestamp(t):%d %b %Y} (to the {_contract_month(m, root)} contract{_early(t, m)}"
            + (", read from the latest price" if futures_row_state(t) != 'close' else "") + ")"
            for t, m, _, _ in rc.get('rolls') or []]
    cand = roll_candidates(root, rc) if root in ("CL", "TTF", "HO") else {}
    by_exp = {}
    for d, (m, exp) in sorted(cand.items()):
        by_exp.setdefault(exp, []).append(d)
    likely = [" or ".join(f"{d:%d %b %Y}" for d in ds) for ds in by_exp.values()]
    out = ""
    if bits:
        out = (("Contract roll days in the 30-day window: " if len(bits) > 1 else
                "Contract roll day in the 30-day window: ") + " and ".join(bits))
        if rc.get('adjusted_vol') is not None:
            out += (f". With the new contract's own return on {'that day' if len(bits) == 1 else 'those days'}, the "
                    f"30-day volatility is {fmt_vol(rc['adjusted_vol'], prose=True)}")
    if likely:
        # One likely roll: "a roll on 22 Sep or 23 Sep 2026 is likely ..."; two expiries in the window:
        # "rolls on 20 Mar or 23 Mar 2020 and on 22 Apr 2020 are likely ...".
        _one = len(likely) == 1
        _adj = bits and rc.get('adjusted_vol') is not None
        out += (("; " if out else "")
                + (f"a roll on {likely[0]} is likely" if _one else
                   "rolls on " + " and on ".join(likely) + " are likely")
                + " by the exchange rule but not identified"
                + ((", so the adjusted figure still contains " + ("it" if _one else "them")) if _adj
                   else (", so it is not adjusted" if _one else ", so they are not adjusted")))
    return (out[0].upper() + out[1:] + ".") if out else ""


def rule_roll_sentence(cand):
    """'By the exchange rule ...' for rule_roll_days' candidates: which contract stopped trading when, and that the
    day may be a roll day (not verified)."""
    by_exp = {}
    for d, (m, exp) in sorted(cand.items()):
        by_exp.setdefault((m, exp), []).append(d)
    bits = [f"the {m:%b-%y} contract's last trading day was {exp:%d %b %Y}, so the series may have switched "
            "contract on " + " or ".join(f"{d:%d %b %Y}" for d in ds)
            for (m, exp), ds in by_exp.items()]
    return ("By the exchange rule, " + "; ".join(bits) + " (not verified: the expired contract is no longer listed "
            "on Yahoo Finance, so its close cannot be compared).")


def _gap_sentence(what, counted, g, as_of):
    """'No 30-day <what> on <day>: ...' from a vol_gap or corr_gap of compute_core (count, window, stale runs)."""
    as_of = pd.Timestamp(as_of)
    count = f"{g['n']} of the {g['need']} {counted} needed in the last {g['days']} trading days"
    if g['stale']:
        t, a, b = g['stale'][-1]
        if g.get('ongoing'):
            return (f"No 30-day {what} on {as_of:%d %b %Y}: the {t} prices from {a:%d %b %Y} are stale "
                    f"({count}).")
        return (f"No 30-day {what} on {as_of:%d %b %Y}: not enough prices since the stale {t} prices of "
                f"{a:%d %b %Y} to {b:%d %b %Y} ended ({count}).")
    return f"No 30-day {what} on {as_of:%d %b %Y}: not enough prices ({count})."


def vol_gap_sentence(core):
    """Why there is no latest 30-day volatility (compute_core's vol_gap), or '' when there is one. The count, the
    window and the stale run come from the data."""
    g = core.get('vol_gap')
    return _gap_sentence("volatility", "returns", g, core['vol_asof']) if g else ""


def corr_gap_sentence(core):
    """Why there is no latest 30-day correlation (compute_core's corr_gap), or '' when there is one, in the words
    of vol_gap_sentence. Written here once for the Risk and Market pages."""
    g = core.get('corr_gap')
    return _gap_sentence("correlation", "days with both returns", g, core['vol_asof']) if g else ""


# The US-Israeli strikes on Iran that started the war. Before this date the AI input names neither the war
# nor the strikes, and calls the fixed reference quarter by its months only ("the Oct to Dec 2025 level").
_STRIKES = pd.Timestamp("2026-02-28")
# The page's one name for the fixed reference quarter (Oct to Dec 2025, the last full quarter before the strikes).
Q4_LEVEL = "the Q4 2025 level"


def vol_summary(core, name=None, with_roll=False, past_end=False, today=None):
    """The single source of every volatility statement on the Risk and Market pages and in the AI input.

    Everything comes from `core` (compute_core): the latest 30-day volatility, its multiple of the pre-war
    level, its percentile since the start of the data and the roll check, all from one download. Neither
    reference rolls with the market: the pre-war quarter is fixed and the percentile uses the whole history.
    Returns dict(headline, headline2, roll, detail, tile, ctx, ai, prewar_ai): `headline` and `headline2` are
    the two lines of the large neutral heading, `roll` the line on contract roll days in the 30-day window (only
    with `with_roll`), `detail` the paragraph under it, `tile` the value for a metric tile. With `past_end` (the
    end date chosen is before today) the percentile names the end date. When the last day with a price has no
    30-day volatility (vol_gap), the heading says so and why, and no figure is given.

    `ai` is the same statement for the AI input, which is written as of the data date: when that date is before
    the strikes of 28 Feb 2026 it names neither the strikes nor a war (the reference quarter is "the Oct to Dec
    2025 level"), and when the quarter is not complete by then it leaves the quarter out altogether. The page
    keeps its own wording ("no pre-war reference"). `prewar_ai` is the reference's name for the prompt ('' when
    there is none). `today` (default berlin_today(), the date the default end date uses) only decides whether the
    latest figure is today's: when the last 30-day volatility is of an earlier day (TTF and carbon most mornings),
    the percentile sentence names its date."""
    as_of = pd.Timestamp(core['vol_asof'])
    ctx = core['vol_ctx']
    window_returns = core['vol_window']
    rc = core['rolls']
    lead = f"{name + ' ' if name else ''}30-day volatility"
    if core['latest_vol'] is None:
        why = vol_gap_sentence(core)
        return dict(ctx=None, tile="n/a", roll="", headline=f"{lead}: not available", headline2=why, detail="",
                    ai=f"{lead}: not available. {why}", prewar_ai="")
    vol_now = float(core['latest_vol'])
    out = dict(ctx=ctx, tile=fmt_vol(vol_now, 0),
               roll=(roll_sentence(core['ticker'], rc, window_returns, Q4_LEVEL) if with_roll else ""),
               headline=f"{lead}: {vol_now * ANNUAL:.0f}% annualised ({vol_now:.2f}% daily)")
    if ctx is None:
        out.update(headline2="", detail="", ai=out['headline'], prewar_ai="", level_name=Q4_LEVEL,
                   has_multiple=False)
        return out
    # Copper's volatility is compared with the same quarter, named by its dates: the war is not its reference.
    before_strikes = as_of < _STRIKES or core['ticker'] in _NOT_ENERGY
    r = ctx['prewar_ratio']
    out['has_multiple'] = r is not None
    # The page and the AI input name the quarter "the Q4 2025 level" (Q4_LEVEL), a name that cannot be read as
    # before Russia's invasion of Ukraine (2026-12 audits r/01, r/05, r/31, r/36) and names no later event for an
    # end date before the strikes.
    level = level_ai = "its " + Q4_LEVEL.removeprefix("the ")
    out['level_name'] = Q4_LEVEL
    if r is None:
        compare, compare_ai = (("no comparison with the Q4 2025 level", None) if before_strikes
                               else ("no Q4 2025 reference", "no Q4 2025 reference"))
    elif r >= 1.1:
        compare, compare_ai = f"{r:.2f}x {level}", f"{r:.2f}x {level_ai}"
    elif r >= 0.9:
        compare, compare_ai = f"close to {level} ({r:.2f}x)", f"close to {level_ai} ({r:.2f}x)"
    else:
        compare, compare_ai = f"below {level} ({r:.2f}x)", f"below {level_ai} ({r:.2f}x)"
    span = f"since {ctx['all_start']:%b %Y}" + (f" (to {as_of:%d %b %Y})" if past_end else "")
    pct = f"highest {span}" if ctx['top_all'] else f"{_ordinal(ctx['p_all'])} percentile {span}"
    # A roll day in the 30-day window lifts or lowers the large figures; say so in the heading itself.
    _n_rolls = len(rc['rolls']) if with_roll and rc is not None and rc['rolls'] else 0
    roll_flag = ("" if not _n_rolls else " · includes a contract roll day (see the details below)" if _n_rolls == 1
                 else f" · includes {_n_rolls} contract roll days (see the details below)")
    out['headline2'] = f"{compare} · {pct}{roll_flag}"
    headline2_ai = (f"{compare_ai} · " if compare_ai else "") + pct + roll_flag
    detail, detail_ai = "", ""
    if ctx['prewar_median'] is not None:
        _lvl = f"{ctx['prewar_median'] * ANNUAL:.0f}% annualised ({ctx['prewar_median']:.2f}% daily)"
        # The latest 30-day window can lie partly inside the reference quarter (end dates up to early 2026).
        _first = pd.Timestamp(window_returns.index[0]) if len(window_returns) else as_of
        _overlap = ("; the latest 30-day window overlaps that quarter, so the multiple partly compares the "
                    "quarter with itself" if _first <= PREWAR_END else "")
        detail_ai += (f"Q4 2025 level: {_lvl}, the median of Oct to Dec 2025"
                      + ("" if before_strikes else ", the last full quarter before the 2026 Iran war, which began with the US-Israeli strikes on Iran (28 Feb 2026)")
                      + f"{_overlap}. ")
        detail += detail_ai
    elif ctx['prewar_incomplete']:
        detail += f"No comparison with the Q4 2025 level: that quarter is not complete by {as_of:%d %b %Y}. "
    # Name only the episodes that lie inside the history up to the end date (the war began with the strikes of
    # 28 Feb 2026, _WAR_START is the first day of the month after).
    # For oil the largest 30-day volatility in the history is the 2020 crash (Brent 141% annualised on
    # 21 Apr 2020, WTI higher), not the 2021-22 crisis, so it is named for WTI and Brent.
    events = []
    if core['ticker'] in _NOT_ENERGY:
        if as_of >= pd.Timestamp("2025-08-01"):
            events.append("the 2025 US copper tariff shock")
    elif core['ticker'] in _OIL_TICKERS:
        if as_of >= pd.Timestamp("2021-01-01"):
            events.append("the 2020 crash")
        elif as_of >= _CRASH_START:
            events.append(f"the 2020 crash up to {as_of:%b %Y}")
    if core['ticker'] in _NOT_ENERGY:
        pass
    elif as_of >= pd.Timestamp("2023-01-01"):
        events.append("the 2021-22 crisis")
    elif as_of >= pd.Timestamp("2021-01-01"):
        events.append(f"the 2021-22 crisis up to {as_of:%b %Y}")
    if as_of >= _WAR_START and core['ticker'] not in _NOT_ENERGY:
        events.append("the 2026 Iran war")
    # Whose figure the percentile ranks: with a past end date the span already names the date; otherwise the
    # latest figure is today's only when it is of today's date.
    today = pd.Timestamp(berlin_today() if today is None else today).normalize()
    whose = ("the latest figure" if past_end else
             f"the latest figure ({as_of:%d %b})" if as_of.normalize() < today else "today's figure")
    listed = (", ".join(events[:-1]) + " and " + events[-1]) if len(events) > 1 else "".join(events)
    ranks = (f"The percentile ranks {whose} among every 30-day volatility {span}"
             + (f", a history that includes {listed}" if events else "")
             + "; it does not move with a rolling window.")
    out['detail'] = detail + ranks
    out['ai'] = (f"{out['headline']}; {headline2_ai.replace(' (see the details below)', '')}. {detail_ai + ranks}"
                 + (f" {out['roll']}" if out['roll'] else ""))
    out['prewar_ai'] = ("" if r is None else
                        "the Q4 2025 level (Oct to Dec 2025)" if before_strikes else
                        "the Q4 2025 level (Oct to Dec 2025, before the Iran war)")
    return out


NEW_YORK = ZoneInfo("America/New_York")


def new_york_today(now=None):
    """Today's date in New York (midnight-normalised Timestamp). `now` is a time (any time zone; naive means UTC),
    so the rules below can be tested without the clock."""
    now = pd.Timestamp.now(tz=NEW_YORK) if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    return pd.Timestamp(now.tz_convert(NEW_YORK).date())


def futures_live_from(now=None):
    """The earliest row date of a NYMEX future (TTF=F, CL=F, BZ=F and their monthly contracts) that is not yet
    treated as a close (futures_row_state): the day before today's New York date when that day is Monday to
    Thursday, else today's New York date itself. A Friday row is a close from Saturday: CME Globex trades these
    contracts from Sunday to Friday, 18:00 to 17:00 ET the next day, so nothing trades from Friday 17:00 to
    Sunday 18:00 and no evening session is written into Friday's row after Friday ends in New York."""
    today = new_york_today(now)
    before = today - pd.Timedelta(days=1)
    return before if before.dayofweek <= 3 else today


def futures_row_state(day, now=None):
    """What a futures row dated `day` holds, by today's New York date (new_york_today):
    'live'      the row is of today's New York date or later: the current session or, after the settlement, the
                evening electronic session, not the settlement.
    'unsettled' the row is of the day before today's New York date and that day is Monday to Thursday
                (futures_live_from): it may not yet be the settlement. Yahoo Finance writes the evening session into the day's row until New York midnight
                and can rewrite it afterwards (at 03:17 UTC on 23 October 2026, 23:17 on 22 October in New York, the
                22 October rows of the December WTI and Brent contracts were 100.14 and 113.81 against settlements
                of 99.47 and 113.17, reported by The Nation (Thailand) on 23 October 2026; after New York midnight
                Yahoo showed 99.47 and 113.17 and opened 23 October rows for the evening session, but that was seen
                on three downloads only, so the page does not say either way).
    'close'     an older row: a full New York day has passed after it, or it is of a Friday and today's New York
                date is Saturday or later (CME Globex: Sunday to Friday, 18:00 to 17:00 ET the next day, so there
                is no session from Friday 17:00 to Sunday 18:00; a new row opened by the Sunday evening session is
                of today's New York date or later and so is 'live').
    The Risk page's forward curve, its "Data up to" line and last_value_note all use this, so the label is
    decided in one place."""
    d = pd.Timestamp(day).normalize()
    if d >= new_york_today(now):
        return 'live'
    if d < futures_live_from(now):
        return 'close'
    # From 05:00 New York the day before's row is the settlement: Yahoo rewrites it after New York midnight (TTF on 5 Nov
    # 2026: 88.08 by 04:55 New York, and CME's page implies a settlement of 88.082; WTI and Brent on 23 Oct 2026).
    _ny = pd.Timestamp.now(tz=NEW_YORK) if now is None else pd.Timestamp(now)
    _ny = (_ny.tz_localize("UTC") if _ny.tzinfo is None else _ny).tz_convert(NEW_YORK)
    return 'close' if _ny.hour >= SETTLED_FROM_HOUR else 'unsettled'


# The wording of the three states, written once (futures_row_state).
_LIVE_WHY = ("the current session or the evening electronic session after the settlement, not the settlement")
_UNSETTLED_WHY = ("Yahoo Finance writes the evening session into the day's row until New York midnight and can "
                  "rewrite it afterwards")


def futures_curve_words(trades, front_day, settled, now=None):
    """The forward curve's wording for its contracts' last rows (`trades`, the dates of 'Last trade', shown as
    "Price date") and the
    front contract's (`front_day`): dict(state, title, hover, caption). `title` is the phrase on the prices in
    the chart title, with `settled` (their dates as written there): 'latest prices 22 Oct 2026', 'prices of
    22 Oct 2026 (may not yet be settlements)' or 'latest closes 22 Oct 2026'; `hover` the help of the front-back
    spread when both ends are of `front_day`; `caption` the clause on prices in the caption. The state is the one
    of the latest row (futures_row_state)."""
    days = sorted({pd.Timestamp(t).normalize() for t in trades})
    states = {futures_row_state(t, now) for t in days}
    state = futures_row_state(days[-1], now)
    front_state = futures_row_state(front_day, now)
    fd = f"{pd.Timestamp(front_day):%d %b}"
    title = {'live': f"latest prices {settled}", 'unsettled': f"prices of {settled} (may not yet be settlements)",
             'close': f"latest closes {settled}"}[state]
    # Contracts from different days: name the days whose rows may not yet be settlements, so a title over
    # "22 Oct to 23 Oct" does not call every price the latest one.
    unsettled = [t for t in days if futures_row_state(t, now) == 'unsettled']
    if unsettled and len(states) > 1:
        ud = ", ".join(f"{t:%d %b}" for t in unsettled)
        title = (f"latest prices {settled} ({ud} prices may not yet be settlements)" if state == 'live'
                 else f"prices of {settled} ({ud} prices may not yet be settlements)")
    hover = {'live': f"Latest prices of {fd} (the last row can be the evening electronic session after the "
                     "settlement, not the settlement).",
             'unsettled': f"Prices of {fd}, which may not yet be settlements: {_UNSETTLED_WHY}.",
             'close': f"Both closes of {fd}."}[front_state]
    if state == 'close':
        caption = ("at its latest close (for a finished day normally the settlement), so prices can be from "
                   "different days (see Price date). ")
    else:
        parts = []
        if 'live' in states:
            parts.append(f"a row of {new_york_today(now):%d %b} can be {_LIVE_WHY}, so the curve can change within "
                         "the hour")
        if 'unsettled' in states:
            parts.append(f"a row of {futures_live_from(now):%d %b} may not yet be the settlement ({_UNSETTLED_WHY})")
        caption = ("at its " + ("latest price" if state == 'live' else "last price") + ": " + "; ".join(parts)
                   + ". Prices can be from different days (see Price date). ")
    return dict(state=state, title=title, hover=hover, caption=caption)


def ttf_row_late(ttf_last, bz_close, now=None):
    """The day of the latest NYMEX Brent (BZ=F) row dated before today's New York date when it is later than
    TTF=F's last row `ttf_last`, else None: then Yahoo's TTF=F row for that day is late, not a holiday (both follow
    the NYMEX trading calendar). A BZ=F row of today's New York date is not compared: after New York midnight
    Yahoo opens it for the evening session that has just started, before TTF has traded that day."""
    days = pd.DatetimeIndex(bz_close.dropna().index).normalize()
    days = days[days < new_york_today(now)]
    if len(days) and days.max() > pd.Timestamp(ttf_last).normalize():
        return days.max()
    return None


def last_value_note(ticker, end_date, last_day, now=None):
    """The sentence on the last price of `ticker`, whose last row is `last_day`. For a future, by
    futures_row_state: 'live', the value is the latest price, which can be the evening electronic session after
    the settlement; 'unsettled', it may not yet be the settlement; 'close', ''. For the carbon ETC and other
    non-futures: a note on the latest close (for CARB.L, during the London session, that it may be an intraday
    price, london_session_row), or '' when the end date is more than three days before today in
    Berlin (berlin_today, the date the default end date uses). The Risk and Market pages both call this, so the
    note is written in one place."""
    if ticker.endswith("=F"):
        state = futures_row_state(last_day, now)
        if state == 'live':
            return (f" The last value, of {pd.Timestamp(last_day):%d %b}, is the latest price: it can be "
                    f"{_LIVE_WHY}, so it can change within the hour.")
        if state == 'unsettled':
            return (f" The last value, of {pd.Timestamp(last_day):%d %b}, may not yet be the settlement: "
                    f"{_UNSETTLED_WHY}.")
        return ""
    _today = (berlin_today() if now is None else
              (pd.Timestamp(now) if pd.Timestamp(now).tzinfo else pd.Timestamp(now).tz_localize("UTC"))
              .tz_convert("Europe/Berlin").date())
    if (pd.Timestamp(_today) - pd.Timestamp(end_date)).days > 3:
        return ""
    if ticker.endswith(".L"):
        if london_session_row(last_day, now):
            return (f" The last value, of {pd.Timestamp(last_day):%d %b}, may be a price during today's London "
                    "session rather than the close (the London Stock Exchange trades from 08:00 to 16:30 London "
                    "time), so it can change within the hour.")
        return " The last value is the latest close on Yahoo Finance (London Stock Exchange)."
    if ticker.endswith(".MI") and milan_session_row(last_day, now):
        return (f" The last value, of {pd.Timestamp(last_day):%d %b}, is a price during today's Borsa Italiana "
                "session (09:04 to 17:30 Berlin time, closing auction to 17:35), not the close, so it can change "
                "within the hour.")
    if ticker.endswith(".MI"):
        # "Latest close" only when no Borsa Italiana business day is missing after it (audit6 r/10 B2).
        _gap = _skipped_days([pd.Timestamp(last_day), min(pd.Timestamp(_today),
                                                          pd.Timestamp(end_date) + pd.Timedelta(days=1))],
                             MILAN_BDAYS)
        if _gap:
            return (f" The last value is the close of {pd.Timestamp(last_day):%d %b}: Yahoo Finance has no row for "
                    + ", ".join(f"{d:%d %b}" for d in _gap) + ".")
    return " The last value is the latest close."


def milan_session_row(day, now=None):
    """True when a Borsa Italiana row dated `day` (the carbon ETC's euro line, CARB.MI) is of today's date and it is
    before 17:45 Berlin time: ETFplus trades continuously from 09:04 to 17:30 with a closing auction to 17:35
    (borsaitaliana.it, ETC and ETN trading and orders, read 21 Dec 2026; Milan and Berlin share a time zone), so
    Yahoo's row for today is an intraday price until the close is in. 17:45 leaves time for Yahoo's update."""
    now = pd.Timestamp.now(tz="Europe/Berlin") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    b = now.tz_convert("Europe/Berlin")
    return pd.Timestamp(day).normalize() == pd.Timestamp(b.date()) and (b.hour, b.minute) < (17, 45)


def price_kind(ticker, end_date, last_day, now=None):
    """The label of the last price (Lead decision 5, 21 Dec 2026): "Settlement" for a settled-only series, "Close"
    for a finished day, "Latest price" only for a session not yet closed (a futures row that is 'live' or
    'unsettled', a carbon ETC row during its exchange session)."""
    if ticker in SETTLED_ONLY:
        return "Settlement"
    note = last_value_note(ticker, end_date, last_day, now)
    # A session not yet closed: a futures row that is live or may not be settled, an ETC row during its session.
    return ("Latest price" if any(k in note for k in ("latest price", "may not yet be", "during today's"))
            else "Close")


LONDON = ZoneInfo("Europe/London")


def london_session_row(day, now=None):
    """True when a London Stock Exchange row dated `day` (the carbon ETC, CARB.L) is of today's London date and it
    is before 17:00 London time: the exchange trades from 08:00 to 16:30 (londonstockexchange.com FAQs, read
    2026-10-23), so Yahoo's row for today can be an intraday price until the close is in. 17:00 leaves time for
    the closing auction and Yahoo's update; the page says "may be". `now` as in new_york_today."""
    now = pd.Timestamp.now(tz=LONDON) if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    ln = now.tz_convert(LONDON)
    return pd.Timestamp(day).normalize() == pd.Timestamp(ln.date()) and ln.hour < 17


# ─── Diesel crack spread and dated watch lines (diesel and copper, added 16 Dec 2026) ───
GALLONS_PER_BARREL = 42   # NYMEX HO: 42,000 gallons per 1,000-barrel contract (CME contract specifications)


def crack_spread(ho, bz):
    """Diesel crack spread in $/barrel: NY Harbor ULSD (HO=F, $/gallon) x 42 minus Brent futures (BZ=F, $/barrel),
    one barrel against one, on the days both have a close. Both are Yahoo's front-month series, so on a day both
    switch contract (they mostly expire on the same day, the last business day of a month) the change includes
    both price gaps."""
    both = pd.concat([pd.Series(ho, dtype=float).rename('HO'), pd.Series(bz, dtype=float).rename('BZ')],
                     axis=1, sort=True).dropna()
    return (both['HO'] * GALLONS_PER_BARREL - both['BZ']).rename('Crack')


def on_rule_front(close, batch, ticker):
    """`close` (a continuous series such as BZ=F or HO=F) with each day on which the series already shows a later
    contract than the front month by the exchange rule (match_front_contract against front_by_rule) replaced by the
    front contract's own close from the same download (`batch`, shared_download(ticker, ...)). BZ=F moved to Mar 27
    on 17 Dec 2026 while Feb 27 traded until 30 Dec, and HO=F to Feb 27 on 18 Dec while Jan 27 traded until 31 Dec:
    a crack spread of the two series would then mix delivery months. Days the batch cannot match (older than its
    monthly contracts) are left as they are. Returns (series, replaced days)."""
    out = pd.Series(close, dtype=float).copy()
    replaced = []
    if batch is None or ticker not in batch or ticker not in CURVE_ROOTS:
        return out, replaced
    root = CURVE_ROOTS[ticker][0]
    have = [c for c in batch.columns if c != ticker]
    first = batch[have].dropna(how='all').index.min() if have else pd.NaT
    if pd.isna(first):
        return out, replaced
    for d in out.index[out.index >= first]:
        if d not in batch.index:
            continue
        sym = match_front_contract(batch, ticker, d)
        front = front_by_rule(root, d)
        rule = contract_symbol(root, front) if front is not None else None
        if sym is not None and rule is not None and sym != rule and rule in batch and pd.notna(batch.at[d, rule]):
            out[d] = float(batch.at[d, rule])
            replaced.append(d)
    return out, replaced


def crack_roll_days(index):
    """Days of a crack-spread series on which a leg's continuous series can splice two contracts: a NY Harbor ULSD or
    ICE Brent contract's last trading day (an expiring contract can be squeezed: Brent May 26 settled 118.35 on
    31 Mar 2026 while June was 103.97) and the first trading day after it, when the series moves to the next contract
    (HO=F 1 Nov 2022: -13.6%, the December contract -1.4%)."""
    idx = pd.DatetimeIndex(index)
    if len(idx) == 0:
        return idx
    norm = idx.normalize()
    out = set(rule_roll_days("HO", idx))
    for m in pd.period_range(idx.min().to_period('M'), idx.max().to_period('M') + 3, freq='M'):
        exp = contract_expiry("BZ", m.to_timestamp()).normalize()
        pos = norm.searchsorted(exp, side='left')
        if pos < len(idx) and norm[pos] == exp:
            out.add(norm[pos])
    out |= set(brent_roll_days(idx).normalize())
    return idx[norm.isin(list(out))]


def large_roll_moves(series, roll_days, q=95):
    """The roll days on which `series` (a level, such as the crack spread) moved by more than the `q`-th percentile of
    its absolute daily changes on the other days: the only roll days worth marking on a chart. A leg rolls almost
    every month, so marking every roll day covers the line with dots (2026-12 audit r/35)."""
    s = pd.Series(series, dtype=float).dropna()
    ch = s.diff().abs().dropna()
    roll = ch.index.normalize().isin(pd.DatetimeIndex(roll_days).normalize())
    if roll.all() or not roll.any():
        return pd.DatetimeIndex([])
    cut = float(np.percentile(ch[~roll], q))
    return pd.DatetimeIndex(ch.index[roll & (ch.values > cut)])


def without_roll_days(returns, roll_days, min_days=100):
    """(returns without `roll_days`, how many were left out, VaR 99% of the rest in %) for the VaR section; the VaR is
    None when no roll day is in `returns` or fewer than `min_days` remain, and everything is (None, 0, None) without
    roll days. Same quantile rule as the headline VaR (np.percentile, linear interpolation)."""
    if roll_days is None:
        return None, 0, None
    r = pd.Series(returns).dropna()
    ex = r[~r.index.normalize().isin(pd.DatetimeIndex(roll_days).normalize())]
    n = len(r) - len(ex)
    return ex, n, (float(np.percentile(ex, 1) * 100) if n and len(ex) >= min_days else None)


def brent_wti_spread(end):
    """Brent minus WTI of the same delivery month, the month of Brent's front contract by the exchange rule (WTI
    still trades it), from the monthly contracts of the shared downloads: dict(month, day, level, bz, cl), with the
    front-month series' spread (BZ=F minus CL=F, whose delivery months can differ by one) for the history: `now`,
    its percentile `pct` since `start` and the median `q4` of Oct to Dec 2025. None without both contracts. Rows
    that are not yet a settlement (futures_row_state) are left out. On 18 Dec 2026: Feb-27 90.02 - 80.69 = 9.33
    (2026-12 audits r/02, r/03, r/29)."""
    end = pd.Timestamp(end)
    bz, cl = shared_download("BZ=F", _DATA_START), shared_download("CL=F", _DATA_START)
    if bz is None or cl is None or not len(bz) or not len(cl):
        return None
    day0 = min(bz.index.max(), cl.index.max(), end)
    m = front_by_rule("BZ", day0)
    if m is None:
        return None
    sb, sc = contract_symbol("BZ", m), contract_symbol("CL", m)
    if sb not in bz or sc not in cl:
        return None
    both = pd.concat([bz[sb].rename("bz"), cl[sc].rename("cl")], axis=1).dropna()
    both = both[(both.index <= end) & [futures_row_state(d) == 'close' for d in both.index]]
    if both.empty:
        return None
    day = both.index[-1]
    hist = (load_close("BZ=F", _DATA_START, day) - load_close("CL=F", _DATA_START, day)).dropna()
    if len(hist) < 250:
        return None
    q = hist[(hist.index >= PREWAR_START) & (hist.index <= PREWAR_END)]
    now = float(hist.iloc[-1])
    return dict(month=pd.Timestamp(m), day=day, bz=float(both.iloc[-1]["bz"]), cl=float(both.iloc[-1]["cl"]),
                level=float(both.iloc[-1]["bz"] - both.iloc[-1]["cl"]), now=now, now_day=hist.index[-1],
                pct=float((hist < now).mean() * 100), start=hist.index[0],
                q4=float(q.median()) if len(q) >= 40 and day > PREWAR_END else None)


def value_ago(series, day, months=1):
    """(date, value) of `series` on the last day at or before `day` minus `months`, or None."""
    s = pd.Series(series).dropna()
    past = s[s.index <= pd.Timestamp(day) - pd.DateOffset(months=months)]
    return (past.index[-1], float(past.iloc[-1])) if len(past) else None


def price_position(close, last_day=None, last=None):
    """Where the latest close sits: dict(last, day, hi, hi_day, lo, lo_day over the 12 months to `last_day`, ref = the
    median close of Oct to Dec 2025, the quarter the volatility heading uses as its reference), or None with under 2
    closes. `ref` is None before that quarter is complete or with under 40 closes in it. The continuous series is
    used, so a level of months ago can be another contract (a winter TTF contract against a summer one)."""
    s = pd.Series(close, dtype=float).dropna()
    s = s[s > 0]
    if last_day is not None:
        s = s[s.index <= pd.Timestamp(last_day)]
    if len(s) < 2:
        return None
    # The price header's figure (`last`, of `last_day`): on the same day it replaces the series' row (a front
    # contract's own close); on a later day (WTI and Brent: a latest price of 21 Dec 2026 after the settled row of
    # 18 Dec) it is added as that day's row, so the line names the day of the price it uses (2026-12 audit6 r/04 A2).
    if last is not None:
        if last_day is not None and pd.Timestamp(last_day).normalize() > s.index[-1].normalize():
            s = pd.concat([s, pd.Series([float(last)], index=[pd.Timestamp(last_day)])])
        else:
            s.iloc[-1] = float(last)
    day = s.index[-1]
    yr = s[s.index > day - pd.DateOffset(years=1)]
    q = s[(s.index >= PREWAR_START) & (s.index <= PREWAR_END)]
    return dict(last=float(s.iloc[-1]), day=day, hi=float(yr.max()), hi_day=yr.idxmax(), lo=float(yr.min()),
                lo_day=yr.idxmin(), ref=float(q.median()) if day > PREWAR_END and len(q) >= 40 else None)


def price_position_line(pos, dec=2, level_name="the Q4 2025 level", since=None):
    """'Price: x% below the 12-month high (h, dd Mon yy), y% above the low (l, dd Mon yy), z% above the pre-war level
    (median close of Oct to Dec 2025, r).' `level_name` is the volatility heading's name for that quarter
    (vol_summary), so the page uses one name for it. `since` (a 'Sep 2026'), when the prices start less than a year
    back: the high and the low are then named 'the high since Sep 2026' and 'the low since Sep 2026', as the top
    box names them (audit6 r/10 B3: a 60-row download)."""
    if pos is None:
        return ""
    _hi = "the 12-month high" if since is None else f"the high since {since}"
    _lo = "the low" if since is None else f"the low since {since}"

    def _pct(a, b):
        return (a / b - 1) * 100
    parts = [("at its 12-month high" if since is None else f"at {_hi}") if pos['last'] >= pos['hi'] else
             f"{abs(_pct(pos['last'], pos['hi'])):.0f}% below {_hi} ({pos['hi']:.{dec}f}, "
             f"{pos['hi_day']:%d %b %Y})",
             ("at its 12-month low" if since is None else f"at {_lo}") if pos['last'] <= pos['lo'] else
             f"{_pct(pos['last'], pos['lo']):.0f}% above {_lo} ({pos['lo']:.{dec}f}, {pos['lo_day']:%d %b %Y})"]
    if pos['ref'] is not None:
        _w = _pct(pos['last'], pos['ref'])
        _what = ("median close" if "Oct to Dec 2025" in level_name or "Q4 2025" in level_name
                 else "median close of Oct to Dec 2025")
        parts.append(f"{abs(_w):.0f}% {'above' if _w >= 0 else 'below'} {level_name} ({_what}, {pos['ref']:.{dec}f})")
    return f"Price on {pos['day']:%d %b}: " + ", ".join(parts) + "."


# "To watch" per commodity: an automatic number line first (watch_data: EIA weekly stocks for WTI and diesel, GIE
# AGSI+ EU gas storage for TTF), then at most one dated manual policy line, then one direction sentence.
#   number: (date checked, last day it is shown, the numbers as typed from the source): the dated fallback shown when
#           the automatic number fails or (TTF) no AGSI+ key is set; written by the same function as the automatic
#           line, so both read alike. After its last day the calendar line of watch_fallback takes its place.
#   policy: [(date checked, last day it is shown, text, direction sentence while it is shown)]: the first one still
#           within its last day is shown. tests/test_watch.py fails once one is past its last day.
#   so:     the direction sentence when no policy line is shown.
# Every fact was checked against the source in the comment above its line, on its checked date.
WATCH = {
    # GIE AGSI+ (agsi.gie.eu, EU, read 20 Dec 2026 and again 21 Dec 2026): 55.73% full at the end of gas day 19 Dec
    # 2026, 64.52% at the end of gas day 30 Nov 2026 (both "estimated"), 67.51% at the end of gas day 19 Dec 2025
    # ("confirmed"; Data Overview, EU, 15 to 20 Dec 2025, read 21 Dec 2026), so the dated line has the year-ago level
    # the automatic line gives (audit r6/07 B2). GIE asks to be named as the source. EU ban on Russian LNG: Council
    # press release of 26 Jan 2026 (Regulation phasing out Russian gas imports): a full LNG ban from the start of 2027.
    "TTF=F": {
        "number": (dt.date(2026, 12, 21), dt.date(2026, 12, 31),
                   {"day": dt.date(2026, 12, 19), "full": 55.73,
                    "cmp": [(dt.date(2026, 11, 30), 64.52), (dt.date(2025, 12, 19), 67.51)]}),
        "policy": [(dt.date(2026, 12, 20), dt.date(2026, 12, 31),
                    "The EU ban on all Russian LNG imports applies from 01 Jan 2027.",
                    "Faster storage draws or fewer LNG cargoes lift TTF.")],
        "so": "Faster storage draws lift TTF."},
    # IEA Oil Market Report of 11 Dec 2026 (iea.org/reports/oil-market-report-december-2026, opened 21 Dec 2026):
    # "Gulf oil exports to world markets decreased by nearly 1 mb/d to 17.8 mb/d, putting them 28% below pre-war
    # levels." IEA release schedule (iea.org, OMR product page): next report Wednesday 20 Jan 2027 (IEA_OMR_NEXT).
    "BZ=F": {
        "number": None,
        "policy": [(dt.date(2026, 12, 21), dt.date(2027, 1, 20),
                    "Gulf oil exports fell by nearly 1 mb/d in November to 17.8 mb/d, 28% below the IEA's pre-war "
                    "baseline (IEA Oil Market Report, 11 Dec). The next Oil Market Report is on 20 Jan 2027.",
                    "A faster Gulf recovery adds supply and weighs on Brent.")],
        "so": ""},
    # EIA weekly series WCESTUS1 (commercial crude stocks excluding SPR): 424.555m barrels on 4 Dec, 422.481m on
    # 11 Dec 2026; the series page (eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WCESTUS1&f=W, opened 21 Dec 2026)
    # gives "Release Date: 12/16/2026, Next Release Date: 12/23/2026". Five-year average of EIA's weeks for the week
    # to 11 Dec (10 Dec 2021 to 12 Dec 2025) from the same series: 427.7m (watch_data.five_year_average). EIA schedule
    # (eia.gov/petroleum/supply/weekly/schedule.php, opened 21 Dec 2026): Wednesdays 10:30 New York time (16:30
    # Berlin), no exception in December 2026. The page reads the same series itself (watch_data); this dated copy is
    # the fallback and ends on the day of the next release. After that release's time it says the new week is due
    # and when the report after it comes (_number_sentence), so it never gives a past time as the next release.
    "CL=F": {
        "number": (dt.date(2026, 12, 21), dt.date(2026, 12, 23),
                   {"week": dt.date(2026, 12, 11), "value": 422481.0, "change": 422481.0 - 424555.0,
                    "avg5": 427700.0, "release": dt.date(2026, 12, 16)}),
        "policy": [],
        "so": "Lower stocks lift WTI."},
    # EIA weekly series WDISTUS1 (distillate fuel oil stocks): 112.703m barrels on 4 Dec, 113.340m on 11 Dec 2026,
    # release 16 Dec, next 23 Dec (series page as for WCESTUS1, opened 21 Dec 2026); five-year average as for crude:
    # 118.8m. Russia: gCaptain/Bloomberg, 31 Oct 2026 ("a general ban on diesel exports by producers until the end of
    # January", exemptions for certain suppliers, about 2.15m t planned for November); Enerdata, 4 Nov 2026 (decree
    # to 31 Jan 2027 inclusive, exemptions). Direction: S&P Global, 14 Jul 2026, European diesel margins "ballooned"
    # after the full ban of 8 Jul and US exports "will also drive crack strength"; S&P Global, 15 Oct 2026, Russian
    # exports' return "could bring some relief" to Europe. All opened 21 Dec 2026. The ban is on exports by producers
    # and has exemptions, so the line says so, not "most diesel exports" (audit r6/07 C3).
    "HO=F": {
        "number": (dt.date(2026, 12, 21), dt.date(2026, 12, 23),
                   {"week": dt.date(2026, 12, 11), "value": 113340.0, "change": 113340.0 - 112703.0,
                    "avg5": 118800.0, "release": dt.date(2026, 12, 16)}),
        "policy": [(dt.date(2026, 12, 21), dt.date(2027, 1, 31),
                    "Russia bans producers' diesel exports to 31 Jan 2027, with exemptions.",
                    "Lower stocks lift diesel; the ban's end weighs on the diesel crack spread.")],
        "so": "Lower stocks lift diesel."},
    # EEX auction calendars (eex.com, read 20 Dec 2026): 2026 calendar of 24 Nov 2026, last EU auction 14 Dec
    # (2,845,500), EU auctions of 2,791,500 to 3,492,000 in December; 2027 ETS1 calendar of 30 Sep 2026, first EU
    # auction Thu 7 Jan 2027 (2,215,500). 14 Dec clearing price 80.86 EUR/t: EEX auction report (power_data). ETS
    # reform: S&P Global, 14 Dec 2026 (opened 21 Dec 2026): ministers failed to agree on 12 Dec; Parliament "already
    # postponed its own plenary vote on the reforms to January or February"; S&P Global, 9 Dec 2026: "the vote is
    # expected at the January or February plenary". The vote line ends on 14 Jan 2027, before a January plenary
    # could have voted, so it is checked again then. The auction line gives no direction (audit r6/03 B3): the
    # restart adds supply after the pause, but each EU auction is a fifth smaller than December's, and no source on
    # the price effect of the 2027 restart was found (searched 21 Dec 2026). EEX also runs Germany's and Poland's
    # auctions, of other sizes, hence "each EU auction" (audit r6/03 C4).
    "CARB.L": {
        "number": None,
        "policy": [(dt.date(2026, 12, 21), dt.date(2027, 1, 7),
                    "EEX's EUA auctions resume on Thu 07 Jan 2027 after a pause since 14 Dec (cleared at "
                    "80.86 €/t). Each EU auction is 2.2m EUAs, against 2.8m to 3.5m in December.",
                    ""),
                   (dt.date(2026, 12, 21), dt.date(2027, 1, 14),
                    "Parliament's vote on the ETS reform is expected in Jan or Feb 2027 (S&P Global, 14 Dec).",
                    "A reform that tightens supply would lift EUA prices.")],
        "so": ""},
    # Proclamation of 30 Jul 2025 (govinfo DCPD-202500810): 15% on refined copper from 1 Jan 2027, 30% from 1 Jan 2028.
    # Reuters via AJOT, 10 Sep 2026: the plan had stalled. Federal Register API (federalregister.gov, 20 Dec 2026): no
    # presidential document on copper published since 1 Nov 2026 and none on public inspection. COMEX against LME:
    # no public LME price to cite, so the line gives no premium.
    "HG=F": {
        "number": None,
        "policy": [(dt.date(2026, 12, 20), dt.date(2026, 12, 31),
                    "whether the US imposes a duty on refined copper from 01 Jan 2027: 15%, then 30% from 2028, under "
                    "the July 2025 proclamation. A September report said the plan had stalled, and no proclamation "
                    "had appeared in the Federal Register by 20 Dec.",
                    "A duty would lift COMEX against LME.")],
        "so": ""},
}


def hg_front_delivery(day):
    """Delivery month (first day) of the COMEX copper front contract on `day`: trading ends on the third last business
    day of the contract month (COMEX rule 111102.E), so the front is the current month's contract up to that day and
    next month's after it. Yahoo's settled HG=F rows follow it (HGX26 to 25 Nov 2026, HGZ26 from 27 Nov; checked
    against the single-contract closes)."""
    d = pd.Timestamp(day).normalize()
    m = d.to_period('M').to_timestamp()
    return m if d <= hg_expiry(m) else (m + pd.DateOffset(months=1))


def hg_expiry(delivery):
    """Last trading day of a COMEX copper contract: the third last business day of its delivery month (rule 111102.E)."""
    m = pd.Timestamp(delivery).to_period('M').to_timestamp()
    last = np.busday_offset((m + pd.offsets.MonthEnd(0)).date(), 0, roll='backward', busdaycal=NYMEX_BDAYS)
    return pd.Timestamp(np.busday_offset(last, -2, busdaycal=NYMEX_BDAYS))


@st.cache_data(ttl=3600, show_spinner=False)
def hg_contracts(today):
    """Closes and volumes of the COMEX copper monthly contracts from this month to five months ahead (HGZ26.CMX, ...),
    weekend rows dropped, as (closes, volumes); two empty frames when Yahoo gives nothing."""
    t = pd.Timestamp(today)
    syms = [f"HG{MONTH_CODES[p.month - 1]}{p.year % 100:02d}.CMX"
            for p in pd.period_range(t.to_period('M'), t.to_period('M') + 5, freq='M')]
    try:
        d = yf.download(syms, start=t - pd.Timedelta(days=21), progress=False)
        c, v = d['Close'], d['Volume']
        keep = c.index.dayofweek < 5
        return c[keep], v[keep]
    except Exception as e:
        print(f"[copper contracts] {e!r}", flush=True)
        return pd.DataFrame(), pd.DataFrame()


def hg_header_note(hg, closes, volumes):
    """What the copper header needs beyond the rule's front month, from the contracts' own closes (hg_contracts):
    dict(shown = delivery month of the contract whose close equals HG=F's on the last day (None if none or several),
    prev_shown = the same for the day before, front = the front month by COMEX rule 111102.E, own = that contract's
    closes, active = (delivery month, close) of the contract with the largest volume on the last day). Yahoo's settled
    HG=F rows followed Dec 26 to 17 Dec 2026 and Mar 27, the most active contract, on 18 Dec, while Dec 26 traded
    until 29 Dec: the label and the 1-day change must then name the contract shown."""
    hg = pd.Series(hg, dtype=float).dropna()
    out = dict(shown=None, prev_shown=None, front=None, own=pd.Series(dtype=float), active=None)
    if len(hg) < 2:
        return out
    day, prev = hg.index[-1], hg.index[-2]
    out['front'] = pd.Timestamp(hg_front_delivery(day)).date()

    def _month(sym):
        return dt.date(2000 + int(sym[3:5]), MONTH_CODES.index(sym[2]) + 1, 1)

    def _match(d):
        if closes is None or d not in closes.index:
            return None
        hits = [c for c in closes.columns if pd.notna(closes.at[d, c]) and abs(closes.at[d, c] - hg[d]) < 5e-5]
        return _month(hits[0]) if len(hits) == 1 else None
    out['shown'], out['prev_shown'] = _match(day), _match(prev)
    if closes is not None and len(closes.columns):
        fsym = f"HG{MONTH_CODES[out['front'].month - 1]}{out['front'].year % 100:02d}.CMX"
        if fsym in closes:
            out['own'] = closes[fsym].dropna()
            out['own'] = out['own'][out['own'].index <= day]
        if volumes is not None and day in volumes.index and volumes.loc[day].notna().any():
            a = volumes.loc[day].idxmax()
            if pd.notna(closes.at[day, a]):
                out['active'] = (_month(a), float(closes.at[day, a]))
    return out


# EIA's Weekly Petroleum Status Report: Wednesdays 10:30 New York time, except the weeks the schedule lists
# (eia.gov/petroleum/supply/weekly/schedule.php, opened 21 Dec 2026): data week ending (a Friday) -> release day and
# New York time. No exception is listed for December 2026. Add the next year's exceptions when EIA publishes them.
EIA_WPSR_EXCEPTIONS = {
    dt.date(2027, 1, 15): (dt.date(2027, 1, 21), 12, 0),    # Martin Luther King Jr. Day
    dt.date(2027, 2, 12): (dt.date(2027, 2, 18), 12, 0),    # Presidents' Day
    dt.date(2027, 5, 28): (dt.date(2027, 6, 3), 12, 0),     # Memorial Day
    dt.date(2027, 7, 2): (dt.date(2027, 7, 8), 12, 0),      # Independence Day
    dt.date(2027, 9, 3): (dt.date(2027, 9, 9), 12, 0),      # Labor Day
    dt.date(2027, 10, 8): (dt.date(2027, 10, 14), 12, 0),   # Columbus Day
    dt.date(2028, 1, 14): (dt.date(2028, 1, 20), 12, 0),    # Martin Luther King Jr. Day
}
# IEA Oil Market Report: the next issue after 11 Dec 2026 (IEA OMR product page and its events page, read 20 Dec 2026).
IEA_OMR_NEXT = dt.date(2027, 1, 20)


def eia_next_release(now=None):
    """The next EIA Weekly Petroleum Status Report as a Berlin datetime: the first release at or after `now` (a Berlin
    datetime; a plain date means the start of that day, so a release later that day counts as next). Wednesdays
    10:30 New York time, or the schedule's exception (EIA_WPSR_EXCEPTIONS); New York and Berlin change clocks on
    different days, so the Berlin time is converted for each date (16:30, 15:30 in late March and early November)."""
    ny, berlin = ZoneInfo("America/New_York"), ZoneInfo("Europe/Berlin")
    if now is None:
        now = pd.Timestamp.now(tz=berlin).to_pydatetime()
    elif not isinstance(now, dt.datetime):
        now = dt.datetime(now.year, now.month, now.day, tzinfo=berlin)
    d = now.date() - dt.timedelta(days=14)
    friday = d + dt.timedelta(days=(4 - d.weekday()) % 7)
    for _ in range(60):
        day, hh, mm = EIA_WPSR_EXCEPTIONS.get(friday, (friday + dt.timedelta(days=5), 10, 30))
        t = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=ny).astimezone(berlin)
        if t >= now:
            return t
        friday += dt.timedelta(days=7)
    return None


def _calendar_number(ticker, now=None):
    """The number line's place when neither the automatic nor the dated number can be shown: where and when the next
    figure comes out, from a publication calendar, so it cannot go stale. '' for a commodity without a number line."""
    if ticker in ("CL=F", "HO=F"):
        t = eia_next_release(now)
        if t is None:
            return ""
        what = "commercial crude" if ticker == "CL=F" else "distillate"
        return f"The US EIA's weekly {what} stocks; the next report is out on {t:%a %d %b %Y} at {t:%H:%M} Berlin time."
    if ticker == "TTF=F":
        return "EU gas storage, which GIE AGSI+ publishes for each gas day (agsi.gie.eu)."
    return ""


def watch_fallback(ticker, now=None):
    """A "to watch" line that cannot go stale, computed from a publication calendar, for when the number and policy
    lines of WATCH are both missing or past their last day (audit r/32: from 30 Dec diesel and WTI, from 1 Jan TTF,
    had nothing to watch). '' when there is none. `now` as eia_next_release."""
    today = (now.date() if isinstance(now, dt.datetime) else now) or berlin_today()
    number = _calendar_number(ticker, now)
    if number:
        return f"{number} {WATCH[ticker]['so']}"
    if ticker == "BZ=F":
        return ("Gulf oil exports in the IEA's monthly Oil Market Report"
                + (f", next out on {IEA_OMR_NEXT:%d %b %Y}" if today <= IEA_OMR_NEXT else "") + " (iea.org). A "
                "faster Gulf recovery adds supply and weighs on Brent.")
    if ticker == "CARB.L":
        import power_data   # no import cycle: power_data does not import common
        for last, first in power_data.EEX_YEAR_END_PAUSE.values():
            if last < today <= first:
                return (f"EEX's EUA auctions, paused since {last:%d %b}, resume on {first:%a %d %b %Y}, "
                        "so supply returns.")
        return "The results of EEX's EUA auctions, which EEX publishes after each auction (eex.com)."
    return ""


def watch_auto(ticker, now=None):
    """The automatic numbers for `ticker` (watch_data), or None: no automatic source, no AGSI+ key, or any failure.
    The EIA fetch is cached per release: the cache key changes at each release time, and in the 3 hours after one
    it changes every 30 minutes, so a week EIA posts a few minutes late is still picked up soon."""
    try:
        import watch_data
        berlin = ZoneInfo("Europe/Berlin")
        now = now or pd.Timestamp.now(tz=berlin).to_pydatetime()
        if ticker in watch_data.EIA_SERIES:
            nxt, last = eia_next_release(now), eia_next_release(now - dt.timedelta(days=7))
            slot = nxt.isoformat() if nxt else "none"
            if last is not None and dt.timedelta(0) <= now - last < dt.timedelta(hours=3):
                slot += f"/{int(now.timestamp() // 1800)}"
            return watch_data.eia_numbers(ticker, slot)
        if ticker == "TTF=F":
            return watch_data.agsi_numbers(now.date())
    except Exception:
        return None
    return None


def _number_sentence(ticker, n, now):
    """The number line from automatic or dated numbers, or '' when they are too old to show: EIA stocks once the
    release after theirs is more than a day past (the page then shows the dated or calendar line), AGSI+ storage
    when its gas day is more than 7 days before `now` (a Berlin datetime). Once the release after the EIA week's
    time has passed, the line says the new week is due and gives the report after it, not a past "next" time."""
    import watch_data
    today = now.date()
    if ticker in watch_data.EIA_SERIES:
        release = n.get("release") or n["week"] + dt.timedelta(days=5)
        nxt = eia_next_release(release + dt.timedelta(days=1))
        if nxt is None or today > nxt.date() + dt.timedelta(days=1):
            return ""
        following = eia_next_release(nxt + dt.timedelta(minutes=1)) if now >= nxt else None
        return watch_data.eia_sentence(watch_data.EIA_SERIES[ticker][1], n, nxt, following)
    if ticker == "TTF=F":
        if (today - n["day"]).days > 7:
            return ""
        return watch_data.agsi_sentence(n)
    return ""


def watch_line(ticker, today=None, auto=None):
    """'To watch: <number line> <policy line> <direction>' for `ticker` (now in Berlin by default; `today` is a date,
    meaning the start of that day in Berlin, or a Berlin datetime):
    1. the number line: automatic (watch_auto, only when `today` is not given, or from `auto`), else the dated
       number of WATCH while within its last day, else the calendar line (_calendar_number);
    2. the first policy line of WATCH still within its last day, if any;
    3. that policy line's direction sentence, or the commodity's own.
    '(checked <date>)' follows 'To watch' when the line opens with a hand-checked sentence (the dated number, or a
    policy line with no number line; the earliest checked date). When the number line is automatic or the calendar
    line, which carry their own dates, the check date follows the policy sentence it belongs to instead (audit
    r6/07 B3). With neither a number nor a policy line, watch_fallback; '' when there is nothing.
    The carbon ETC's euro line (CARB.MI, which the Market page reads) gets the ETC's line."""
    ticker = {eur: usd for usd, eur in BOOK_EUR_LINE.items()}.get(ticker, ticker)
    if ticker not in WATCH:
        return ""
    w = WATCH[ticker]
    live = today is None
    berlin = ZoneInfo("Europe/Berlin")
    if isinstance(today, dt.datetime):
        now = today
    else:
        day = today or berlin_today()
        now = pd.Timestamp.now(tz=berlin).to_pydatetime() if live else None
        if now is None or now.date() != day:          # a given date (or a test's) means the start of that day
            now = dt.datetime(day.year, day.month, day.day, tzinfo=berlin)
    today = now.date()
    if auto is None and live:
        auto = watch_auto(ticker)
    number, number_checked = "", None
    if auto:
        number = _number_sentence(ticker, auto, now)
    if not number and w["number"] and today <= w["number"][1]:
        number = _number_sentence(ticker, w["number"][2], now)
        if number:
            number_checked = w["number"][0]
    policy = next((p for p in w["policy"] if today <= p[1]), None)
    if not policy and not number:
        fb = watch_fallback(ticker, None if live else now)
        return f"To watch: {fb}" if fb else ""
    if not number:
        number = _calendar_number(ticker, None if live else now)
    pol, head = (policy[2] if policy else ""), "To watch:"
    if number_checked or (policy and not number):
        head = f"To watch (checked {min(d for d in (number_checked, policy and policy[0]) if d):%d %b %Y}):"
    elif policy:
        pol = f"{pol[:-1] if pol.endswith('.') else pol} (checked {policy[0]:%d %b %Y})."
    text = " ".join(x for x in (number, pol, policy[3] if policy else w["so"]) if x)
    return f"{head} {text}"


# ─── Cross-commodity returns (correlation matrix, portfolio VaR, positions) ───
def panel_tickers(carbon_short, carbon_ticker):
    """Column name -> Yahoo ticker of returns_panel, so a page can go back from a position to its prices."""
    return {"TTF Natural Gas": "TTF=F", "WTI Crude Oil": "CL=F", "Brent Crude Oil": "BZ=F", carbon_short: carbon_ticker}


@st.cache_data(ttl=3600, show_spinner="Computing cross-commodity returns...")
def returns_panel(start, end, carbon_short, carbon_ticker):
    """Daily returns of TTF, WTI, Brent and carbon, one column each (not NaN-aligned).

    Callers drop NaNs over the columns they use, so a short carbon history does not
    truncate a calculation that does not involve carbon.
    """
    tickers = panel_tickers(carbon_short, carbon_ticker)
    returns = {}
    for name, ticker in tickers.items():
        close = load_close(ticker, start, end)
        if len(close) > 30:
            # WTI (CL=F) settled negative on 2020-04-20; percentage returns are
            # undefined across a sign change, so those observations are excluded.
            returns[name] = simple_returns(one_per_day(close))
    if len(returns) < 2:
        return None
    return pd.DataFrame(returns)


# ─── Position risk: € VaR / ES, VaR backtest ───
# Conventions: P&L in €, VaR and ES reported as positive loss amounts.
def book_pnl(returns, positions):
    """Daily € P&L of static positions: sum of (€ notional × daily return)."""
    cols = list(positions)
    return (returns[cols] * pd.Series(positions)).sum(axis=1)


def hist_var(pnl, conf):
    """Historical-simulation VaR at confidence `conf`, as a positive € loss."""
    return -np.percentile(pnl, (1 - conf) * 100)


def hist_es(pnl, conf):
    """Expected Shortfall: average loss on the days at or beyond the VaR quantile."""
    q = np.percentile(pnl, (1 - conf) * 100)
    return -pnl[pnl <= q].mean()


def var_backtest(pnl, window=250, test_days=250, confs=(0.95, 0.99)):
    """Rolling historical VaR computed from the previous `window` days only (no look-ahead),
    compared with the realised P&L over the last `test_days` days."""
    out = pd.DataFrame({'PnL': pnl})
    for c in confs:
        out[f'VaR{int(c * 100)}'] = -pnl.rolling(window).quantile(1 - c).shift(1)
        out[f'Exc{int(c * 100)}'] = out['PnL'] < -out[f'VaR{int(c * 100)}']
    return out.dropna().tail(test_days)


STRESS_WINDOW = 250      # common trading days in a candidate stress period (about 12 months)
STRESS_MAX_SPAN = 400    # calendar days those 250 days may span at most (12 months plus holiday slack)
STRESS_FROM = dt.date(2017, 1, 1)


@st.cache_data(ttl=3600, show_spinner="Searching for the stress period...")
def stress_period(panel, positions, window=STRESS_WINDOW, max_span=STRESS_MAX_SPAN):
    """The 12-month stress period of today's book and its VaR and ES, after the Basel method (BCBS d457,
    MAR33.7): the window of past data in which the current positions lose the most, equally weighted.

    `panel` holds the daily returns of the instruments (returns_panel, from STRESS_FROM to the end date) and
    `positions` maps instrument to € notional. Only days on which every instrument held has a return count, as
    for the book VaR above. A candidate is `window` such consecutive days spanning at most `max_span` calendar
    days: 250 common days of instruments on different holiday calendars normally span 360 to 380 days, while a long gap
    (a suspension or sparse prices) makes the span far
    longer, so such a stretch cannot be passed off as 12 months. The stress period is the candidate with the
    largest ES 97.5% (same definition as hist_es). The ES of 250 days depends on its worst 7 days only, so
    neighbouring windows containing the same worst days share the largest ES exactly; the latest of them is
    taken (Basel asks for the stress period to be refreshed at least quarterly, and the latest moves least when
    it is).

    Returns None when no candidate qualifies, else dict(start, end, ties, first_tie_end, var95, var99, es975,
    search_from, search_to, var95_ties, n_tail), losses as positive €. The tied windows share the worst 7 days,
    so their ES and VaR 99% (between the 3rd and 4th worst day) are the same, but VaR 95% (between the 13th and
    14th worst) can differ: var95_ties is its (lowest, highest) over the tied windows. n_tail is the number of
    days the ES averages.
    """
    cols = list(positions)
    sub = panel[cols].dropna()
    if len(sub) < window:
        return None
    pnl = (sub * pd.Series(positions)).sum(axis=1)
    idx = sub.index

    def es(w):
        q = np.percentile(w, 2.5)
        return -w[w <= q].mean()

    found = _stress_search(pnl.values, idx, es, window, max_span)
    if found is None:
        return None
    ties = found['ties']
    k = int(ties[-1])
    w = pnl.iloc[k - window + 1:k + 1]
    tie_var95 = [float(hist_var(pnl.iloc[int(t) - window + 1:int(t) + 1], 0.95)) for t in ties]
    return dict(start=w.index[0], end=w.index[-1], ties=len(ties), first_tie_end=idx[int(ties[0])],
                var95=float(hist_var(w, 0.95)), var99=float(hist_var(w, 0.99)), es975=float(hist_es(w, 0.975)),
                search_from=idx[0], search_to=idx[-1], var95_ties=(min(tie_var95), max(tie_var95)),
                n_tail=int((w <= np.percentile(w, 2.5)).sum()))


def _stress_search(values, index, score, window=STRESS_WINDOW, max_span=STRESS_MAX_SPAN):
    """The window search behind stress_period and stress_period_fall, written once: every run of `window`
    consecutive observations spanning at most `max_span` calendar days is scored with `score` (larger = more
    stressed). Scores within 1e-9 (relative) of the largest count as tied. Returns None when no run qualifies,
    else dict(scores = score by window end position (NaN where the span is too long), top, ties = end positions of
    the tied windows, in date order)."""
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return None
    span = np.full(len(values), np.inf)
    span[window - 1:] = (index[window - 1:] - index[:len(index) - window + 1]).days
    scores = np.full(len(values), np.nan)
    for k in np.where(span <= max_span)[0]:
        scores[k] = score(values[k - window + 1:k + 1])
    if np.all(np.isnan(scores)):
        return None
    top = float(np.nanmax(scores))
    ties = np.where(scores >= top - 1e-9 * max(abs(top), 1.0))[0]
    return dict(scores=scores, top=top, ties=ties)


@st.cache_data(ttl=3600, show_spinner="Searching for the stress period...")
def stress_period_fall(changes, window=STRESS_WINDOW, max_span=STRESS_MAX_SPAN):
    """Stress period of a series of day-on-day changes that can be negative (the Power page's spread in €/MWh
    and the flexible plant's daily margin in €), by the same rule as stress_period: the run of `window`
    consecutive changes, spanning at most `max_span` calendar days, with the largest 1-in-20 fall (the 5th
    percentile of the changes, numpy's default linear interpolation, shown as a positive number), the latest of
    tied runs. `changes` runs from the start of the data to the end date chosen, so nothing after the end date
    is searched. The 5th percentile of 250 changes depends only on the 13th and 14th largest falls, so
    neighbouring windows containing the same falls tie exactly.

    Returns None when no run qualifies, else dict(start, end, fall, ties, first_tie_end, search_from, search_to,
    runner_up): runner_up is None or dict(fall, n, first_end, last_end) for the next-highest value, so the page
    can say when a window far from the stress period comes close."""
    s = changes.dropna()
    idx = s.index
    found = _stress_search(s.values, idx, lambda w: -np.percentile(w, 5), window, max_span)
    if found is None:
        return None
    scores, top, ties = found['scores'], found['top'], found['ties']
    k = int(ties[-1])
    w = s.iloc[k - window + 1:k + 1]
    rest = np.where(scores < top - 1e-9 * max(abs(top), 1.0), scores, np.nan)
    runner = None
    if not np.all(np.isnan(rest)):
        r2 = float(np.nanmax(rest))
        r2k = np.where(np.abs(rest - r2) <= 1e-9 * max(abs(r2), 1.0))[0]
        runner = dict(fall=r2, n=len(r2k), first_end=idx[int(r2k[0])], last_end=idx[int(r2k[-1])])
    return dict(start=w.index[0], end=w.index[-1], fall=top, ties=len(ties), first_tie_end=idx[int(ties[0])],
                search_from=idx[0], search_to=idx[-1], runner_up=runner)


def kupiec_pof(n, x, p):
    """Kupiec proportion-of-failures test.

    n observations, x exceptions, p expected exception rate (0.01 for 99% VaR).
    Returns (likelihood ratio, p-value); LR ~ chi-squared with 1 degree of freedom.
    """
    phat = x / n
    ll_null = (n - x) * np.log(1 - p) + x * np.log(p)
    ll_alt = ((n - x) * np.log(1 - phat) if x < n else 0.0) + (x * np.log(phat) if x > 0 else 0.0)
    lr = -2 * (ll_null - ll_alt)
    return lr, 1 - chi2.cdf(lr, df=1)


def basel_zone(exceptions, n=250):
    """Basel traffic light for 99% VaR over 250 days: green 0-4, yellow 5-9, red 10+.

    The Basel zones (BCBS 1996) are defined for a 250-day backtest only. Scaling the
    thresholds by n / 250 is not the Basel method, so for fewer days None is returned
    and the page says there are not enough days.
    """
    if n < 250:
        return None
    if exceptions <= 4:
        return 'Green'
    if exceptions <= 9:
        return 'Yellow'
    return 'Red'


# ─── Price range over a short horizon (risk of waiting) ───
GARCH_SEED = 42   # seed of the simulated shocks in garch_price_range


@st.cache_data(ttl=3600, show_spinner="Simulating price paths...")
def garch_price_range(close, horizon=5, simulations=10000, conf=0.90, drop=None):
    """Range of the price `horizon` business days ahead from a GARCH(1,1) fit.

    Fitted on daily log returns with zero mean (no view on direction) and Student-t
    shocks (fat tails). Simulated paths give, for each day ahead, the lower, median
    and upper percentile of the price. Returns None if the fit fails.

    The shocks are drawn from a Student-t distribution seeded with GARCH_SEED, so the same prices give the
    same range on every run. (arch 8.0 uses forecast(random_state=...) only for bootstrap forecasts, not for
    method='simulation', so the seed has to be given to the distribution.) The fit is the same as
    arch_model(..., mean='Zero', vol='GARCH', p=1, q=1, dist='t').

    `drop`: days whose returns are left out of the fit (the Power page's check of a contract roll day among the
    last returns); the paths still start from the last price. None leaves every return in.
    """
    close = close.where(close > 0)
    # Log returns on the series' own days; NaN across a stale gap rather than one jump.
    log_ret = (100 * np.log(close).diff()).dropna()
    if drop is not None:
        log_ret = log_ret.drop(pd.DatetimeIndex(list(drop)), errors='ignore')
    close = close.dropna()
    try:
        res = ZeroMean(log_ret, volatility=GARCH(p=1, q=1), distribution=StudentsT(seed=GARCH_SEED),
                       rescale=False).fit(disp='off')
        fc = res.forecast(horizon=horizon, method='simulation', simulations=simulations, reindex=False)
    except Exception:
        return None
    cum = np.cumsum(fc.simulations.values[-1], axis=1) / 100   # (simulations, horizon)
    paths = close.iloc[-1] * np.exp(cum)
    tail = (1 - conf) / 2 * 100
    return dict(
        price_now=float(close.iloc[-1]),
        date=close.index[-1],
        lo=np.percentile(paths, tail, axis=0),
        median=np.percentile(paths, 50, axis=0),
        hi=np.percentile(paths, 100 - tail, axis=0),
        horizon_vol=float(np.std(cum[:, -1]) * 100),   # % std of the horizon log return
        params={k: float(v) for k, v in res.params.items()},
    )


def brent_roll_days(index):
    """Days on which Yahoo's continuous Brent series (BZ=F) switches contract by the ICE rule: the first day of
    `index` after each Brent contract's last trading day (contract_expiry("BZ", ...): the last London business
    day of the second month before delivery, one London business day earlier in December). Normally that is
    the first trading day of a month; when the month's last weekday is an English bank holiday (31 Aug 2026)
    the contract stops on the business day before it and BZ=F, which follows NYMEX and trades that day, switches
    on the holiday itself; for the February contract, which stops one day earlier, it is the last trading day
    of December, so there is no roll on the first trading day of January. The first day of the series is
    skipped (it may be mid-month). Yahoo's actual switch day can differ (brent_roll_set).
    """
    if len(index) == 0:
        return index[:0]
    idx = pd.DatetimeIndex(index)
    norm = idx.normalize()
    out = []
    for m in pd.period_range((idx.min() - pd.DateOffset(months=1)).to_period('M') + 2,
                             idx.max().to_period('M') + 3, freq='M'):
        exp = contract_expiry("BZ", m.to_timestamp()).normalize()
        pos = norm.searchsorted(exp, side='right')
        if 0 < pos < len(idx):
            out.append(pos)
    return idx[sorted(set(out))]


def brent_roll_set(index, rc=None):
    """Brent roll days for `index`: the rule days (brent_roll_days) corrected by the roll check (`rc`, a
    window_rolls result for the latest 30-day window). A day the roll check identifies as a roll is a roll day,
    and the rule day of the same switch (the first day after the expiry of the contract before the new one) is
    dropped when it is a different day, because the series had already switched: on 23 Oct 2026 BZ=F followed
    the January 2027 contract a week before the December contract's last trading day (30 Oct), so 23 Oct is the
    roll day and 2 Nov is not. Outside the 30-day window only the rule days are known."""
    idx = pd.DatetimeIndex(index)
    days = set(brent_roll_days(idx))
    for t, m, _, _ in (rc.get('rolls') or [] if rc else []):
        t = pd.Timestamp(t)
        if t not in idx:
            continue
        prev = contract_delivery(m, "BZ") - pd.DateOffset(months=1)
        exp = contract_expiry("BZ", prev).normalize()
        pos = idx.normalize().searchsorted(exp, side='right')
        if pos < len(idx) and idx[pos] != t:
            days.discard(idx[pos])
        days.add(t)
    return pd.DatetimeIndex(sorted(days))


def ttf_expiry_days(index):
    """Trading days in `index` that are, or follow, a TTF front-month expiry.

    TTF=F and the curve are NYMEX Dutch TTF futures: trading stops on the second London business day before
    the first calendar day of the delivery month, or the first earlier day that is both a London and a NYMEX
    business day (CME rule 1159102.E); ICE Endex TTF, the European benchmark, stops two UK business days
    before the delivery month, normally the same day. The expiry comes from contract_expiry("TTF", ...), the
    one place the rule is written, on the exchange calendars (EXPIRY_CALENDARS); the day after is the next NYMEX
    business day. Yahoo's continuous TTF=F may switch contract on either of these days, so a large move on
    them can be partly the gap between two contracts.
    """
    if len(index) == 0:
        return index
    out = set()
    months = pd.period_range(index.min().to_period('M'), index.max().to_period('M') + 1, freq='M')
    for m in months:
        expiry = contract_expiry("TTF", m.to_timestamp())
        nxt = pd.Timestamp(np.busday_offset(expiry.date(), 1, busdaycal=NYMEX_BDAYS))
        out.update([expiry.normalize(), nxt.normalize()])
    idx_norm = index.normalize()
    return index[idx_norm.isin(list(out))]


# ─── Which monthly contract a continuous front-month series is tracking ───
def contract_symbol(root, delivery):
    """Yahoo Finance symbol of a NYMEX monthly contract, e.g. ("TTF", 2026-12-01) -> TTFZ26.NYM."""
    d = pd.Timestamp(delivery)
    return f"{root}{MONTH_CODES[d.month - 1]}{d.year % 100:02d}.NYM"


def front_by_rule(root, day):
    """Delivery month (dt.date, first day) of the front contract on `day` by the exchange expiry rule: the
    earliest delivery month whose last trading day (contract_expiry) is not before `day`."""
    d = pd.Timestamp(day).normalize()
    for k in range(0, 4):
        delivery = (d.to_period('M') + k).to_timestamp()
        if not contract_expired(root, delivery, d):
            return delivery.date()
    return None


def front_month_contract(continuous, day):
    """The monthly contract that `continuous` (TTF=F, CL=F or BZ=F) tracked on `day`.

    Read from the shared download (_download_batch), the same one load_close uses, so the continuous price and
    the contract prices come from one download and nothing is downloaded again. The contract is the one whose
    close matches the continuous close on that day (match_front_contract: the same rule and tolerances as the
    Risk page's roll check). When none matches (Yahoo has dropped expired contracts, the date is older than the
    contracts downloaded, or a live price moved between rows), the delivery month comes from the exchange
    expiry rule (front_by_rule) instead, and `matched` is False so the page can say so.

    Returns dict(delivery=dt.date, symbol=str, matched=bool).
    """
    root = CURVE_ROOTS[continuous][0]
    d = pd.Timestamp(day).normalize()
    batch = shared_download(continuous, _DATA_START)
    sym = match_front_contract(batch, continuous, d) if len(batch) else None
    if sym is not None:
        return dict(delivery=contract_delivery(sym, root), symbol=sym, matched=True)
    delivery = front_by_rule(root, d)
    return dict(delivery=delivery, symbol=contract_symbol(root, delivery), matched=False)


# ─── Forward curves from individual monthly futures on Yahoo Finance ───
MONTH_CODES = "FGHJKMNQUVXZ"
# Continuous ticker → (monthly contract root on NYMEX, unit). EU carbon has no monthly
# contracts on Yahoo Finance: EUA futures are annual December contracts on ICE Endex.
CURVE_ROOTS = {"CL=F": ("CL", "$/barrel"), "BZ=F": ("BZ", "$/barrel"), "TTF=F": ("TTF", "€/MWh"),
               "HO=F": ("HO", "$/gallon")}
CURVE_FRESH_DAYS = 5     # a contract needs a close within this many trading days
SETTLED_FROM_HOUR = 5    # New York hour from which the day before's row is treated as the settlement
CURVE_ASYNC_HOURS = 2    # a contract last traded this many hours before the latest one is flagged on the curve
CURVE_ONE_PRICE = "one price that day"
CURVE_SAVED = "from the saved copy"


@st.cache_data(ttl=3600, show_spinner="Fetching monthly futures contracts...")
def _curve_download(symbols, start):
    """Daily Close, High and Low of the monthly contracts `symbols` (a tuple) from `start`, as yf.download gives
    them; an empty DataFrame if the download fails."""
    try:
        data = yf.download(list(symbols), start=start, progress=False)
    except Exception as e:
        print(f"[curve] download failed: {e!r}", flush=True)
        return pd.DataFrame()
    return data if data is not None else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def _hourly_bars(symbols):
    """Yahoo's hourly Close and Volume of the last 5 days for `symbols` (a tuple): dict(close, volume) of
    DataFrames with one column per symbol, Berlin time; empty frames if the download fails."""
    try:
        data = yf.download(list(symbols), period="5d", interval="1h", progress=False)
        close, vol = data['Close'], data['Volume']
        if isinstance(close, pd.Series):
            close, vol = close.to_frame(symbols[0]), vol.to_frame(symbols[0])
        close.index = close.index.tz_convert("Europe/Berlin")
        vol.index = vol.index.tz_convert("Europe/Berlin")
        return dict(close=close, volume=vol)
    except Exception as e:
        print(f"[curve] hourly download failed: {e!r}", flush=True)
        return dict(close=pd.DataFrame(), volume=pd.DataFrame())


def _traded_bars(hourly, sym):
    """Hourly closes of `sym` with volume above zero: a zero-volume bar is a quote, not a trade (_bars_with_volume)."""
    close, vol = hourly['close'], hourly['volume']
    if sym not in close or sym not in vol:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="Europe/Berlin"))
    return close[sym][vol[sym] > 0].dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def _saved_for_curve(ticker):
    """The saved copy (_read_saved) for the curve, read once an hour."""
    return _read_saved(ticker)


def forward_curve(root, n=12, today=None):
    """Latest daily closes of the next `n` monthly contracts, e.g. CLX26.NYM, CLZ26.NYM, ...

    Symbols are generated from the current month onwards (with spares for contracts
    that have already expired) and downloaded in one batch (_curve_download). The contracts that the page
    header's shared download (shared_download of the continuous series, _batch_contracts) also holds are taken
    from that download, so the header and the curve show one price for one contract on one page: two downloads,
    each cached for an hour, gave WTI Jan 27 80.59 in the header and 80.56 on the curve (audits r/21, r/38,
    r2/45). This function is therefore not cached itself; its downloads are. A contract is kept if
      1. it has a close within the last CURVE_FRESH_DAYS trading days of the batch (the
         dates on which any contract traded), so stale contracts drop out while a
         contract that missed only the latest day stays; and
      2. its last trading day by contract_expiry is not earlier than the batch's last
         trading day (trading_days[-1]). Yahoo keeps listing a contract for some days
         after it expires (CLX26 on 21 Oct 2026, the day after its last trading day), and
         without this rule it would stay on the curve as the front month. A contract on
         its last trading day is kept.
    contract_expiry uses exchange calendars (EXPIRY_CALENDARS); a closure missing from them (an
    unscheduled one, such as a national day of mourning) could still make an expiry one day late. As a
    safeguard for the first row only: the first contract is also dropped when it has no
    price on the batch's last trading day, a later contract has one, and its last trading
    day by the rule is that day or the next business day.
    A contract's price is its latest daily close on Yahoo Finance (for a finished day
    normally the settlement; on a trading day the latest price). Weekend rows (Sunday
    evening session) are dropped. Nothing is interpolated: missing contracts are simply
    absent. Returns a DataFrame with Contract, Delivery, Price and Last trade, sorted by
    delivery month.
    """
    today = today or _download_day()
    symbols = {}
    for k in range(n + 3):
        month_index = today.month - 1 + k
        year, month = today.year + month_index // 12, month_index % 12 + 1
        symbols[f"{root}{MONTH_CODES[month - 1]}{year % 100:02d}.NYM"] = dt.date(year, month, 1)

    empty = pd.DataFrame(columns=['Contract', 'Delivery', 'Price', 'Last trade', 'Last hour', 'Front since', 'Note'])
    # 45 days: the front and back contracts' closes of about a month ago, for the spread a month ago.
    _from = today - dt.timedelta(days=45)
    data = _curve_download(tuple(symbols), _from)
    # One row per date, the last: Yahoo can repeat its last row, and a repeated date made `s.index[-1] in
    # highs.index` below a Series ("The truth value of a Series is ambiguous", fault test yf_duplast, r/33).
    if data is not None and not data.empty:
        data = data[~data.index.duplicated(keep='last')]
    if data is not None and not data.empty and 'Close' in data:
        closes = data['Close']
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(list(symbols)[0])
    else:
        data, closes = pd.DataFrame(), pd.DataFrame(columns=list(symbols), index=pd.DatetimeIndex([]), dtype=float)
    # The contracts the header's download also has: from that download (see the docstring).
    _cont = next((t for t, (r, _) in CURVE_ROOTS.items() if r == root), None)
    try:
        _batch = shared_download(_cont, _DATA_START) if _cont else pd.DataFrame()
    except Exception as e:
        print(f"[curve] shared download not used: {e!r}", flush=True)
        _batch = pd.DataFrame()
    _shared = [c for c in symbols if c in _batch and _batch[c].notna().any()]
    if _shared:
        _b = _batch[_shared]
        _b = _b[_b.index >= pd.Timestamp(_from)]
        _b = _b[~_b.index.duplicated(keep='last')]
        closes = closes.reindex(index=closes.index.union(_b.index),
                                columns=list(dict.fromkeys(list(closes.columns) + _shared)))
        # The shared download's price wherever it has the row; the curve's own only for a day it lacks (it keeps
        # rows where the continuous series has a price, and TTF=F's row can be late while the contracts have one).
        for c in _shared:
            closes[c] = _b[c].reindex(closes.index).combine_first(closes[c])
    # Same rule as _raw_close: a Saturday or Sunday row is an intraday price from the
    # Sunday evening session, not a daily close.
    closes = closes[closes.index.dayofweek < 5]

    highs = data['High'] if 'High' in data else None
    lows = data['Low'] if 'Low' in data else None
    _saved_to = _batch.attrs.get("saved_to") if len(_batch) else None
    _own = data['Close'] if 'Close' in data else pd.DataFrame()
    rows = []
    for sym in closes.columns:
        s = closes[sym].dropna()
        if not s.empty and sym in symbols:
            _one = (isinstance(highs, pd.DataFrame) and isinstance(lows, pd.DataFrame)
                    and sym in highs and sym in lows and s.index[-1] in highs.index
                    and highs.loc[s.index[-1], sym] == lows.loc[s.index[-1], sym])
            # A contract that only the saved copy behind the shared download has (TTF, see below).
            _from_copy = (_saved_to is not None and sym in _shared and s.index[-1] <= _saved_to
                          and not (isinstance(_own, pd.DataFrame) and sym in _own and _own[sym].notna().any()))
            rows.append({'Contract': sym, 'Delivery': symbols[sym], 'Price': float(s.iloc[-1]),
                         'Last trade': s.index[-1],
                         'Note': CURVE_SAVED if _from_copy else CURVE_ONE_PRICE if _one else ""})
    # Yahoo sometimes leaves a TTF contract out of the answer to the hosted app (Feb 27 on 4 Nov 2026 while another
    # environment had it). The saved copy keeps the contract's last price, with its date and a note.
    _saved_ticker = next((t for t, (r, _) in CURVE_ROOTS.items() if r == root and t in _SAVED_COPIES), None)
    if _saved_ticker:
        _have = {r['Contract'] for r in rows}
        try:
            _saved = _saved_for_curve(_saved_ticker)
            for sym in symbols:
                if sym not in _have and sym in _saved:
                    s = _saved[sym].dropna()
                    if not s.empty:
                        rows.append({'Contract': sym, 'Delivery': symbols[sym], 'Price': float(s.iloc[-1]),
                                     'Last trade': s.index[-1], 'Note': CURVE_SAVED})
        except Exception as e:
            print(f"[curve] saved copy not used: {e!r}", flush=True)
    if not rows:
        return empty
    df = pd.DataFrame(rows)
    trading_days = closes.dropna(how='all').index
    if not len(trading_days):
        return empty
    last_day = trading_days[-1]
    cutoff = trading_days[-min(CURVE_FRESH_DAYS, len(trading_days))]
    df = df[df['Last trade'] >= cutoff]
    # Expired by the latest data day or by today's New York date: from 1 Jan 2027 the curve's last data day is still
    # 31 Dec, the last trading day of NY Harbor ULSD Jan-27, but that contract no longer trades (2026-12 audit r/32).
    _as_of = max(pd.Timestamp(last_day).normalize(), new_york_today())
    df = df[~df['Delivery'].map(lambda d: contract_expired(root, d, _as_of))]
    df = df.sort_values('Delivery').reset_index(drop=True)
    if len(df) > 1:
        # Safeguard for an expiry moved earlier by a holiday (see the docstring).
        priced = closes.loc[last_day].notna()
        first_exp = contract_expiry(root, df.loc[0, 'Delivery'])
        if (not bool(priced.get(df.loc[0, 'Contract'], False))
                and any(bool(priced.get(c, False)) for c in df['Contract'].iloc[1:])
                and first_exp is not None
                and 0 <= int(np.busday_count(last_day.date(), first_exp.date())) <= 1):
            df = df.iloc[1:]
    df = df.head(n).reset_index(drop=True)
    # The latest day on which every contract kept has a close, and each contract's close that day: a spread between
    # two contracts is taken from one day (16 Dec 2026 audit: Brent front of 16 Dec against a back month of 15 Dec
    # gave +13.14 $/barrel, +9.85 on one day).
    df['Common day'], df['Common price'] = pd.NaT, np.nan
    if len(df):
        _have = closes[[c for c in df['Contract'] if c in closes]].dropna()
        if len(_have) and _have.shape[1] == len(df) and _have.index[-1] >= cutoff:
            _cd = _have.index[-1]
            df['Common day'] = _cd
            df['Common price'] = [float(_have.at[_cd, c]) for c in df['Contract']]
    df['Ago day'], df['Ago price'] = pd.NaT, np.nan
    if len(df) >= 2:
        # A month before the day the curve is drawn on: the common day when the page draws it (curve_one_day),
        # else the latest prices' day (diesel on 21 Dec 2026: a spread of 21 Dec against 18 Nov, audit6 r/04 C3).
        _ref = df['Common day'].iloc[0] if curve_one_day(df) else df['Last trade'].max()
        _ago = curve_month_ago(closes, list(df['Contract']), _ref)
        if _ago is not None:
            df['Ago day'], df['Ago price'] = _ago[0], _ago[1]
    df['Last hour'] = _last_hours(list(df['Contract']))
    df['Front since'] = _front_move_since(df)
    return df


def first_month_against(front, second, back, tol=0.0005):
    """'contango' or 'backwardation' when the first-month spread (front minus second contract) has the opposite sign
    of the front-to-last spread and is at least `tol` of the front price, else ''. A label from the two ends alone can
    hide the prompt end: on 18 Dec 2026 NY Harbor ULSD was backwardated over the year (Jan-27 3.3316, Dec-27
    2.9358) while Feb-27 (3.3354) stood above Jan-27 (2026-12 audit r/38)."""
    m1, fb = front - second, front - back
    if abs(m1) < tol * abs(front) or m1 == 0 or fb == 0 or np.sign(m1) == np.sign(fb):
        return ""
    return "contango" if m1 < 0 else "backwardation"


def curve_one_day(curve):
    """True when the curve should be drawn from the closes of its 'Common day' (the last day every contract has one):
    the contracts' latest prices are from different days and at least half of them, or the front or the last
    contract, are behind the latest day (Brent on 17 Dec 2026: 8 of 12 of 16 Dec, which drew May 27 below Jun 27).
    A single thin contract behind (TTF Mar 27 on 18 Dec 2026, one trade on 16 Dec) does not pull the whole curve back
    two days; it is drawn hollow instead (curve_flagged)."""
    if not len(curve) or 'Common day' not in curve or pd.isna(curve['Common day'].iloc[0]):
        return False
    behind = curve['Last trade'].dt.normalize() < curve['Last trade'].max().normalize()
    return bool(behind.any()) and (behind.mean() >= 0.5 or bool(behind.iloc[0]) or bool(behind.iloc[-1]))


def curve_month_ago(closes, contracts, ref, max_gap_days=7):
    """(day, [close of each of `contracts` that day, NaN if none]) for the last day at or before `ref` minus one month
    on which the first and the last of `contracts` both have a close, or None when there is no such day within
    `max_gap_days` of it. The same pair of contracts as today's front-back spread, so a change in the spread is a
    change in the curve, not a change of contracts (Brent Feb 27 minus Jan 28: 12.79 on 16 Nov, 11.71 on 16 Dec 2026)."""
    ends = [contracts[0], contracts[-1]]
    if closes is None or not all(c in closes for c in ends):
        return None
    target = pd.Timestamp(ref) - pd.DateOffset(months=1)
    both = closes[ends].dropna()
    both = both[both.index <= target]
    if not len(both) or (target - both.index[-1]).days > max_gap_days:
        return None
    day = both.index[-1]
    return day, [float(closes.at[day, c]) if c in closes and pd.notna(closes.at[day, c]) else np.nan
                 for c in contracts]


def _front_move_since(df):
    """For each contract, how far the front month has moved since that contract's last traded hour, in %: the size
    of the timing gap on the curve (NaN when unknown). Only bars with volume count (_traded_bars)."""
    out = [np.nan] * len(df)
    if not len(df):
        return out
    try:
        bars = _traded_bars(_hourly_bars(tuple(df['Contract'])), df['Contract'].iloc[0])
        for i, h in enumerate(df['Last hour']):
            if pd.notna(h) and len(bars):
                then = bars[bars.index <= h]
                if len(then):
                    out[i] = (float(bars.iloc[-1]) / float(then.iloc[-1]) - 1) * 100
    except Exception as e:
        print(f"[curve] front month hours failed: {e!r}", flush=True)
    return out


def _last_hours(symbols):
    """The start of the last hour each contract traded, Berlin time (NaT if Yahoo gives none). The daily rows have
    only a date, and two contracts of one date can be hours apart (TTF Dec 26 at 18:09 UTC and Jan 27 at 10:26 UTC on
    4 Nov 2026), which looks like a curve shape. Only bars with volume above zero count: Yahoo also writes
    zero-volume quote bars (Brent Jul 27 at 03:00 Berlin on 17 Dec 2026, a contract whose last trade was on 16 Dec;
    audit r2/49)."""
    out = pd.Series(pd.NaT, index=symbols, dtype="datetime64[ns, Europe/Berlin]")
    if not len(symbols):
        return list(out)
    hourly = _hourly_bars(tuple(symbols))
    for sym in symbols:
        s = _traded_bars(hourly, sym)
        if len(s):
            out[sym] = s.index[-1]
    return list(out)


def _bars_with_volume(ticker, interval):
    """Closes of Yahoo's intraday bars with volume above zero, Berlin time. A zero-volume bar is a quote, not a trade
    (CARB.L at 13:00 on 4 Nov 2026 and TTF=F at 11:55 on 5 Nov 2026)."""
    data = yf.download(ticker, period="5d", interval=interval, progress=False)
    close, vol = data['Close'].squeeze(), data['Volume'].squeeze()
    out = close[vol > 0].dropna()
    out.index = out.index.tz_convert("Europe/Berlin")
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def last_trade_on(ticker, day):
    """(start of the last hour with a trade on `day`, its last price), Berlin time, or None. Yahoo's daily row can differ
    from it (TTF on 4 Nov 2026: row 88.08, the settlement CME's page implies, and last trade 85.03)."""
    try:
        bars = _bars_with_volume(ticker, "1h")
        bars = bars[bars.index.date == pd.Timestamp(day).date()]
        if len(bars):
            return bars.index[-1], float(bars.iloc[-1])
    except Exception as e:
        print(f"[last trade] {ticker}: {e!r}", flush=True)
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def last_trade_before(ticker, when):
    """(time, price) of the last 5-minute bar with a trade before `when` (Berlin time, tz-aware), same day, or None.
    Yahoo keeps 5-minute bars for about 60 days."""
    try:
        bars = _bars_with_volume(ticker, "5m")
        bars = bars[(bars.index < when) & (bars.index.normalize() == when.normalize())]
        if len(bars):
            return bars.index[-1], float(bars.iloc[-1])
    except Exception as e:
        print(f"[last trade before] {ticker}: {e!r}", flush=True)
    return None


def curve_flagged(curve, now=None):
    """Contracts on the curve whose price is not comparable with the front month's: priced more than
    CURVE_ASYNC_HOURS earlier, or a single price that day, or from the saved copy. A list of (position, reason)."""
    out = []
    if not len(curve):
        return out
    hours = curve['Last hour'] if 'Last hour' in curve else pd.Series([pd.NaT] * len(curve))
    hours = hours.reset_index(drop=True)
    ref = hours.dropna().max() if hours.notna().any() else pd.NaT
    for i, row in curve.reset_index(drop=True).iterrows():
        why = []
        # A settled row is the exchange's price, not a last trade, so its last hour and a single trade do not matter
        # (Brent Jul 27 on 5 Nov 2026: point 84.04, the settlement; last trade 90.42).
        settled = futures_row_state(row['Last trade'], now) == 'close'
        if row.get('Note') and not (settled and row['Note'] == CURVE_ONE_PRICE):
            why.append(row['Note'])
        if settled:
            # Named as the Contracts-used column names it: a settlement for a settled-only root, else a close.
            if row['Last trade'].normalize() < curve['Last trade'].max().normalize():
                why.append(f"{close_word_of(row['Contract'])} of {row['Last trade']:%d %b}")
            if why:
                out.append((i, ", ".join(why)))
            continue
        h = hours.iloc[i]
        if pd.notna(h) and pd.notna(ref) and (ref - h) > pd.Timedelta(hours=CURVE_ASYNC_HOURS):
            _moved = row.get('Front since')
            why.append(f"last traded in the hour from {h:%d %b %H:%M} Berlin time"
                       + (f", the front month has moved {_moved:+.1f}% since" if pd.notna(_moved) else ""))
        elif pd.isna(h) and pd.notna(ref) and row['Last trade'].normalize() < ref.tz_localize(None).normalize():
            why.append(f"latest price of {row['Last trade']:%d %b}")
        if why:
            out.append((i, ", ".join(why)))
    return out


def close_word_of(contract):
    """'settlement' for a monthly contract of a settled-only series (NY Harbor ULSD, HO...NYM), else 'close': the
    word of a finished day's price (Lead decision 5), for the forward curve's notes and Contracts-used columns."""
    roots = {CURVE_ROOTS[t][0] for t in SETTLED_ONLY if t in CURVE_ROOTS}
    return "settlement" if any(str(contract).startswith(r) for r in roots) else "close"


def contracts_table(curve, use_common, plot_day, unit, dec, now=None):
    """The Risk page's "Contracts used" table of the forward curve `curve` (forward_curve). Each price sits under the
    name of what it is, by its row's state (futures_row_state, Lead decision 5): "<Close or Settlement> (unit)" for a
    finished day ("Settlement" for a settled-only root, close_word_of), "Latest price (unit)" for a row not yet
    finished; a curve whose rows mix the two gets both columns, each row filled in one (NY Harbor ULSD on 21 Dec
    2026: 11 latest prices of 21 Dec and the Nov-27 settlement of 18 Dec, audit6 r/04 A1, r/08 A1). When the curve
    is drawn on one common day (`use_common`), its prices come first under "<kind> <day> (unit)" and a contract's
    later price, if any, follows in the same two columns. "Price date" is the date of Yahoo Finance's last daily
    row, which can carry no trade; "Last hour traded (Berlin time)" is the last hour with one (audit6 r/04 B3)."""
    close_w = close_word_of(curve['Contract'].iloc[0]).capitalize() if len(curve) else "Close"

    def kind(day):
        return close_w if futures_row_state(day, now) == 'close' else "Latest price"

    fmt = (lambda v: f"{v:.{dec}f}")
    out = pd.DataFrame({'Contract': curve['Contract'],
                        'Delivery': curve['Delivery'].map(lambda d: f"{pd.Timestamp(d):%b-%y}")})
    latest = curve['Latest price'] if use_common and 'Latest price' in curve else curve['Price']
    if use_common:
        out[f"{kind(plot_day)} {pd.Timestamp(plot_day):%d %b} ({unit})"] = curve['Price'].map(fmt)
        later = curve['Last trade'].dt.normalize() > pd.Timestamp(plot_day).normalize()
    else:
        later = pd.Series(True, index=curve.index)
    kinds = [kind(d) for d in curve['Last trade']]
    for k in (close_w, "Latest price"):
        col = [fmt(v) if l and kk == k else "" for v, l, kk in zip(latest, later, kinds)]
        if any(col):
            out[f"{k} ({unit})"] = col
    out['Price date'] = curve['Last trade'].dt.strftime('%d %b %Y')
    out['Note'] = curve['Note'] if 'Note' in curve else ""
    out['Last hour traded (Berlin time)'] = (curve['Last hour'].map(lambda t: f"{t:%d %b %H:%M}" if pd.notna(t)
                                                                    else "n/a")
                                             if 'Last hour' in curve else "n/a")
    return out.reset_index(drop=True)


EXPIRY_RULES = {
    "CL": "NYMEX WTI: 3 NYMEX business days before the 25th of the month before delivery, 4 if the 25th is not a "
          "business day",
    "BZ": "Brent: last London business day of the second month before delivery, one business day earlier in "
          "December",
    "HO": "NY Harbor ULSD: last NYMEX business day of the month before delivery",
    # CME rule 1159102.E (see ttf_expiry_days), normally the same day as ICE Endex TTF.
    "TTF": "NYMEX Dutch TTF: second London business day before the delivery month, or the first earlier day that "
           "is also a NYMEX business day",
}

# Exchange calendars for the expiry rules (the `holidays` package): London business days are England's bank
# holidays (ICE Brent, NYMEX BZ and the London leg of NYMEX Dutch TTF count London business days). NYMEX
# business days are the days CME publishes settlement prices: the package's CME calendar ("XCME") lists only the
# days Globex is closed all day, so the US holidays on which CME trades but publishes no settlement are added
# from its NYSE calendar (Martin Luther King Jr. Day, Washington's Birthday, Memorial Day, Juneteenth, Labor Day
# and the Friday before a Saturday 4 July; CME's Juneteenth 2026 settlement notice says no settlement prices for
# NYMEX that day, cmegroup.com holiday calendar, read 2026-10-23), and the days XCME lists on which NYMEX energy
# traded and settled are removed (_NYMEX_OPEN). Checked on 2026-10-23 against Yahoo Finance's CL=F, BZ=F and
# TTF=F rows: from 2007 every listed holiday has no row, apart from two holidays with a row (Thanksgiving 2023
# and 4 July 2025; also Labor Day 2006, before 2007), and every other weekday has a row, apart from gaps in Yahoo's data; before 2007 the NYMEX floor also
# closed on some days after Thanksgiving and before or after Christmas, which are not modelled. Against CME's
# published last trading days for every contract listed on 2026-10-23 (CME product calendars 425 WTI, 424
# Brent Last Day Financial and 8378 Dutch TTF: 124 contracts to Feb 2037, 100 to Mar 2035 and 122 to Dec 2036):
# all equal. Past contracts: WTI June 2020 stopped trading on Tue 19 May 2020 (The Energy Year, 19 May 2020), as the
# rule gives with Memorial Day (25 May 2020) not a business day.
_CAL_YEARS = range(2000, 2041)
_NYSE_NO_SETTLEMENT = {"Martin Luther King Jr. Day", "Washington's Birthday", "Memorial Day",
                       "Juneteenth National Independence Day", "Juneteenth National Independence Day (observed)",
                       "Labor Day", "Independence Day (observed)"}
# Days of mourning or closure in XCME on which NYMEX energy traded and settled: 14 Sep 2001 (NYMEX reopened after
# 11 September in a shortened session; Yahoo CL=F has a price), 2 Jan 2007 (Ford; CL=F has a price) and 9 Jan 2025 (Carter; CME notice of
# 30 Dec 2024: normal trading hours for energy; CL=F, BZ=F and TTF=F have prices).
_NYMEX_OPEN = {dt.date(2001, 9, 14), dt.date(2007, 1, 2), dt.date(2025, 1, 9)}
_LONDON_HOLIDAYS = set(holidays.UK(subdiv="ENG", years=_CAL_YEARS).keys())
_NYMEX_HOLIDAYS = ((set(holidays.financial_holidays("XCME", years=_CAL_YEARS).keys())
                    | {d for d, name in holidays.financial_holidays("NYSE", years=_CAL_YEARS).items()
                       if name in _NYSE_NO_SETTLEMENT})
                   - _NYMEX_OPEN)
# Guard: the NYSE holidays are picked by name, so a `holidays` release that renamed them would silently drop
# them; these known no-settlement days must be in the set (requirements.txt also pins the version).
for _d in (dt.date(2026, 1, 19), dt.date(2026, 2, 16), dt.date(2026, 5, 25), dt.date(2026, 6, 19),
           dt.date(2026, 7, 3), dt.date(2026, 9, 7)):
    if _d not in _NYMEX_HOLIDAYS:
        _NYMEX_HOLIDAYS = _NYMEX_HOLIDAYS | {d for d in holidays.financial_holidays("NYSE", years=_CAL_YEARS)
                                             if d.weekday() < 5} - _NYMEX_OPEN
        break
LONDON_BDAYS = np.busdaycalendar(holidays=sorted(_LONDON_HOLIDAYS))
NYMEX_BDAYS = np.busdaycalendar(holidays=sorted(_NYMEX_HOLIDAYS))
# Borsa Italiana: weekdays without the days _milan_closed lists (1 Jan, Good Friday, Easter Monday, 1 May, 24 to 26
# and 31 Dec), so a missing CARB.MI row is named as TTF's and CARB.L's are (audit6 r/10 B2).
MILAN_BDAYS = np.busdaycalendar(holidays=sorted(
    d.date() for d in pd.bdate_range("2000-01-01", "2040-12-31") if _milan_closed(d)))
_LONDON_NYMEX_BDAYS = np.busdaycalendar(holidays=sorted(_LONDON_HOLIDAYS | _NYMEX_HOLIDAYS))
EXPIRY_CALENDARS = {"CL": NYMEX_BDAYS, "BZ": LONDON_BDAYS, "TTF": _LONDON_NYMEX_BDAYS, "HO": NYMEX_BDAYS}
# The calendar of the continuous series' own trading days, for the day after an expiry (rule_roll_days):
# TTF=F follows NYMEX and has prices on UK-only holidays, so its next day is a NYMEX business day.
_SERIES_CALENDARS = {"CL": NYMEX_BDAYS, "TTF": NYMEX_BDAYS, "HO": NYMEX_BDAYS}
# How the pages describe the calendars behind an expiry date, per root.
_CAL_WORDS = {"CL": "the US holidays on which CME publishes no settlement prices",
              "HO": "the US holidays on which CME publishes no settlement prices",
              "BZ": "England's bank holidays (London business days)",
              "TTF": "England's bank holidays and the US holidays on which CME publishes no settlement prices"}


# The last contract month CME listed on 23 Oct 2026 in each product calendar the rule was checked against
# (425 WTI CLX26 to CLG37, 124 contracts; 424 Brent Last Day Financial BZZ26 to BZH35, 100; 8378 Dutch TTF Nov 2026
# to Dec 2036, 122).
_CME_CHECKED_TO = {"CL": "February 2037", "BZ": "March 2035", "TTF": "December 2036"}


def expiry_cal_note(root):
    """'exchange holidays from ..., checked against ...' for `root`: what the expiry date's calendar is and how
    far it was checked against the exchange's published dates."""
    note = f"exchange holidays from {_CAL_WORDS.get(root, 'weekdays only')}"
    if root in _CME_CHECKED_TO:
        note += ("; the rule gives CME's published last trading day for every contract CME listed in October 2026 "
                 f"(to {_CME_CHECKED_TO[root]})")
    return note


def contract_expiry(root, delivery):
    """Last trading day of a WTI (CL), Brent (BZ) or Dutch TTF (TTF) monthly contract, on the exchange
    calendars above (England's bank holidays for London business days, CME's holidays for NYMEX business days).
    This is the only place the expiry rules are written: the forward curve, the front-month label and
    ttf_expiry_days all call it.

    WTI (CME rule 200102.F): trading ends 3 business days before the 25th calendar day of the month before
    the delivery month; if the 25th is not a business day, 4 business days before it (3 before the business day
    preceding it). Brent (ICE rule, which NYMEX BZ follows, 698102.E): the last London business day of the
    second month before delivery, moved one business day earlier when that month is December. Dutch TTF (CME
    rule 1159102.E, NYMEX contract used by TTF=F and the curve): the second London business day before the first
    calendar day of the delivery month; if that day is not a NYMEX business day, the first earlier day that is
    both (ICE Endex TTF: two UK business days before the delivery month, normally the same day). None for other
    roots. Checked against CME's published calendars (see EXPIRY_CALENDARS)."""
    d = pd.Timestamp(delivery)
    if root == "TTF":
        first = d.replace(day=1).date()
        day = np.busday_offset(first, -2, roll='forward', busdaycal=LONDON_BDAYS)
        if not np.is_busday(day, busdaycal=NYMEX_BDAYS):
            day = np.busday_offset(day, 0, roll='backward', busdaycal=_LONDON_NYMEX_BDAYS)
        return pd.Timestamp(day)
    if root == "HO":
        # NYMEX rule 150102.F: trading ends after the last business day of the month preceding the delivery month.
        last = (d.replace(day=1) - pd.Timedelta(days=1)).date()
        return pd.Timestamp(np.busday_offset(last, 0, roll='backward', busdaycal=NYMEX_BDAYS))
    if root == "CL":
        d25 = (d - pd.DateOffset(months=1)).replace(day=25).date()
        if np.is_busday(d25, busdaycal=NYMEX_BDAYS):
            return pd.Timestamp(np.busday_offset(d25, -3, busdaycal=NYMEX_BDAYS))
        prev = np.busday_offset(d25, 0, roll='backward', busdaycal=NYMEX_BDAYS)
        return pd.Timestamp(np.busday_offset(prev, -3, busdaycal=NYMEX_BDAYS))
    if root == "BZ" and d < pd.Timestamp("2016-03-01"):
        # ICE's rule before the March 2016 contract: the London business day before the 15th calendar day before
        # the delivery month; when that 15th day is not a business day, the business day before the last business
        # day before it (Nov 2008 contract: 15th day 17 Oct, last trading day Thu 16 Oct 2008).
        d15 = (d.replace(day=1) - pd.Timedelta(days=15)).date()
        if np.is_busday(d15, busdaycal=LONDON_BDAYS):
            return pd.Timestamp(np.busday_offset(d15, -1, busdaycal=LONDON_BDAYS))
        prev = np.busday_offset(d15, 0, roll='backward', busdaycal=LONDON_BDAYS)
        return pd.Timestamp(np.busday_offset(prev, -1, busdaycal=LONDON_BDAYS))
    if root == "BZ":
        m2 = d - pd.DateOffset(months=2)
        last = np.busday_offset((m2 + pd.offsets.MonthEnd(0)).date(), 0, roll='backward', busdaycal=LONDON_BDAYS)
        return pd.Timestamp(np.busday_offset(last, -1, busdaycal=LONDON_BDAYS) if m2.month == 12 else last)
    return None


def nymex_days_after(day, n):
    """The n-th NYMEX business day after `day` (NYMEX_BDAYS). `day` can itself be a NYMEX holiday on which Yahoo
    has a TTF=F row (Thanksgiving 2023, 4 July 2025): it is counted from, not refused, so the 5th day after
    Fri 4 Jul 2025 is Fri 11 Jul."""
    return pd.Timestamp(np.busday_offset(pd.Timestamp(day).date(), n, roll='backward', busdaycal=NYMEX_BDAYS))


def nymex_path_days(start, n):
    """`start` and the n NYMEX business days after it: the dates of a simulated price path (nymex_days_after)."""
    return pd.DatetimeIndex([pd.Timestamp(start).normalize()] + [nymex_days_after(start, k) for k in range(1, n + 1)])


def ice_endex_ttf_expiry(delivery):
    """Last trading day of the ICE Endex Dutch TTF monthly contract: two UK business days before the first
    calendar day of the delivery month (ICE Endex TTF contract specifications, ProductSpec_27996665, page 2),
    on England's bank holidays (UK business days are taken as England's bank holidays; ICE Endex's own definition
    of a UK Business Day, which could include Scottish or Northern Irish holidays, has not been checked).
    contract_expiry("TTF", ...) moves the NYMEX contract earlier when that day is not
    a NYMEX business day (Jun 2022: ICE Mon 30 May, NYMEX Fri 27 May, Memorial Day)."""
    first = pd.Timestamp(delivery).replace(day=1).date()
    return pd.Timestamp(np.busday_offset(first, -2, roll='forward', busdaycal=LONDON_BDAYS))


def exchange_busday_count(root, start, end):
    """Business days from `start` (included) to `end` (excluded) on the calendar of `root`'s expiry rule
    (EXPIRY_CALENDARS); weekdays only for other roots."""
    cal = EXPIRY_CALENDARS.get(root)
    if cal is None:
        return int(np.busday_count(pd.Timestamp(start).date(), pd.Timestamp(end).date()))
    return int(np.busday_count(pd.Timestamp(start).date(), pd.Timestamp(end).date(), busdaycal=cal))


def contract_expired(root, delivery, as_of):
    """True when the contract's last trading day (contract_expiry) is earlier than `as_of`. A contract on its
    last trading day is not expired. False when the root has no rule."""
    expiry = contract_expiry(root, delivery)
    return expiry is not None and expiry.normalize() < pd.Timestamp(as_of).normalize()


def gas_season(delivery):
    """Gas-year season of a delivery month: Winter = Oct to Mar, Summer = Apr to Sep."""
    y = delivery.year % 100
    if delivery.month >= 10:
        return f"Winter {y:02d}/{(y + 1) % 100:02d}"
    if delivery.month <= 3:
        return f"Winter {(y - 1) % 100:02d}/{y:02d}"
    return f"Summer {y:02d}"


# A GARCH fit with alpha below this barely reacts to new returns: its forecast is flat (the Market page's checks
# show n/a, the Risk page says why the line is flat; audit r/34 #5).
GARCH_MIN_ALPHA = 0.01


# ─── Stress tests of the Risk page's book (spec 2026-11-23, third version) ───
# The book is in euros. Brent and WTI are futures quoted in USD: a position's euro P&L on a day is
# w x r_USD x X(t-1) / X(t), with X the EUR/USD close (dollars per euro) on the instrument's own trading days, so the
# exchange rate enters only through the day's P&L. EU Carbon ETC is taken from its euro line (CARB.MI, the same ETC as
# CARB.L, ISIN JE00BP2PWW32), so no conversion is needed. A USD fund (the carbon proxies KRBN and ICLN) is converted in
# full: (1 + r_USD) x X(t-1) / X(t) - 1. TTF is quoted in euros. A day without a EUR/USD close gives no return for a
# USD instrument; nothing is carried forward.
FX_TICKER = "EURUSD=X"
BOOK_EUR_LINE = {"CARB.L": "CARB.MI"}
# The Risk page's book: a European utility's gas and carbon purchase book. It has sold power forward from a gas plant
# and bought the gas (TTF futures) and the carbon for it (EU Carbon ETC, on its euro line) with futures. Only the two
# purchase legs are in the book; the power sold is not.
BOOK_GAS = "TTF Natural Gas"
# Emission intensity of natural gas in tCO2 per MWh of gas, on the higher heating value basis TTF is quoted in. The
# Power page's carbon cost per MWh (views/power.py GAS_EF, with its derivation) and the book's carbon tonnes per MWh of
# gas bought both use this one value.
GAS_EF = 0.18406
USD_FUTURES = ("BZ=F", "CL=F")
USD_FUNDS = ("CARB.L", "KRBN", "ICLN")
LONG_FROM = dt.date(2007, 7, 30)   # Brent's first Yahoo row: the long history for the 2008 scenario and the 10-day moves
LONG_TICKERS = ("BZ=F", "CL=F")
Z95 = float(norm.ppf(0.95))
TEN_DAYS = 10            # the Basel base horizon (MAR33.4) used by the hypothetical scenarios and the reverse stress test
TEN_DAY_SPAN = 18        # calendar days that 10 trading days may span at most, against suspensions: two weekends and
                         # two weekday holidays (16 dropped TTF's 18 Feb to 7 Mar 2022 run, which spans the 21 Feb
                         # US holiday, so the worst rise read +169% instead of +208%)
SCENARIO_DAYS = 30       # a scenario window ends at the extreme close within this many trading days of its first day


def eur_line(ticker):
    """The euro line of the carbon ETC (CARB.L, USD on the LSE -> CARB.MI, EUR on Borsa Italiana, the same ETC), else
    `ticker`. The book already uses it; the single-commodity carbon figures (price change, volatility, VaR) should
    too: on 16 Dec 2026 two thirds of CARB.L's +0.24% was EUR/USD, and CARB.L had no trade on 16 of the last 30 days
    against 2 for CARB.MI (audits r/05, r/11, r/40)."""
    return BOOK_EUR_LINE.get(ticker, ticker)


def quote_kind(ticker):
    """How a series' daily return becomes a euro P&L per euro of notional: 'eur', 'usd_future' or 'usd_fund'."""
    if ticker in USD_FUTURES:
        return "usd_future"
    if ticker in USD_FUNDS:
        return "usd_fund"
    return "eur"


def book_panel_tickers(carbon_short, carbon_ticker):
    """Column name -> Yahoo ticker of the book's two legs: TTF and the carbon benchmark, EU Carbon ETC on its euro
    line (CARB.MI)."""
    return {BOOK_GAS: "TTF=F", carbon_short: BOOK_EUR_LINE.get(carbon_ticker, carbon_ticker)}


def book_day_sentence(prices, day):
    """Why the book's date can differ from a price header on the same page (coordinator note, 21 Dec 2026): the book
    is valued on `day`, the last day every position has a price, while a header shows its own series' last day.
    `prices` maps position name -> price series. For each later day on which some position has a price and another
    has none, names the position without one: "The book is valued on 17 Dec 2026, the last day every position has
    a price: EU Carbon ETC has none for 18 Dec, TTF Natural Gas none for 21 Dec." '' when no position has a later
    price."""
    day = pd.Timestamp(day).normalize()
    idx = {k: pd.DatetimeIndex(pd.Series(v, dtype=float).dropna().index).normalize() for k, v in prices.items()}
    later = sorted({d for ix in idx.values() for d in ix if d > day})
    later = [d for d in later if not all(d in ix for ix in idx.values())]
    if not later:
        return ""

    def _days(ds):
        ws = [f"{d:%d %b}" for d in ds]
        return ws[0] if len(ws) == 1 else ", ".join(ws[:-1]) + " and " + ws[-1]
    miss = {k: [d for d in later if d not in ix] for k, ix in idx.items()}
    order = sorted((k for k in miss if miss[k]), key=lambda k: miss[k][0])
    parts = [f"{k} {'has none' if i == 0 else 'none'} for {_days(miss[k])}" for i, k in enumerate(order)]
    return f"The book is valued on {day:%d %b %Y}, the last day every position has a price: {', '.join(parts)}."


def book_sizes(gas_eur, gas_price, eua_price, carbon_short, ef=None):
    """The book's two positions from the gas bought: `gas_eur` euros of TTF at `gas_price` (EUR/MWh) is gas_eur /
    gas_price MWh; the carbon for it is MWh x GAS_EF tonnes, bought for tonnes x `eua_price` (EUR/t) euros in EU Carbon
    ETC, whose price follows EUA futures. dict(positions = name -> euro notional, mwh, tonnes), or None without a
    positive gas or EUA price."""
    ef = GAS_EF if ef is None else ef
    if not gas_price or not eua_price or gas_price <= 0 or eua_price <= 0 or pd.isna(gas_price) or pd.isna(eua_price):
        return None
    mwh = gas_eur / gas_price
    tonnes = mwh * ef
    return dict(positions={BOOK_GAS: float(gas_eur), carbon_short: float(tonnes * eua_price)}, mwh=float(mwh),
                tonnes=float(tonnes))


# ─── The plant and its hedge: one definition for the Power page's gas purchase and the Risk page's book (2026-12
# audits r/06 B1, r/09 B3). The flexible plant (400 MW, 50% efficiency HHV) has sold power forward for the delivery
# month of the front TTF contract (the next one when the front stops trading within PLANT_WAIT_DAYS NYMEX business
# days). It burns gas only in the periods priced above its cost, so the month's gas is its average run hours of the
# last PLANT_RUN_DAYS delivery business days, on every business day of that month, divided by the efficiency. The
# carbon for that gas is MWh x GAS_EF tonnes. ───
PLANT_NOUN = "flexible plant"
PLANT_NAME = f"the {PLANT_NOUN}"
PLANT_MW = 400
PLANT_EFF = 0.50          # higher heating value basis, as TTF is quoted (views/power.py EFFICIENCY)
PLANT_RUN_DAYS = 30       # delivery business days behind the plant's average run hours
PLANT_WAIT_DAYS = 5       # the Power page's wait before buying, in NYMEX business days
# Example limits of the book, one rule tied to its size: the VaR 95% limit (1-day) is 10% of the book's gross
# notional at the plant's volume, rounded to €0.1m, and the 10-day loss limit five times that (the ratio of the
# earlier €1.5m and €7.5m). Set before the figures, not to reach a verdict.
BOOK_VAR_LIMIT_SHARE = 0.10
BOOK_LOSS_LIMIT_MULTIPLE = 5


def plant_delivery_month(ttf_last_date, end_date, wait_days=PLANT_WAIT_DAYS):
    """Delivery month (dt.date, first day) of the plant's power sale and gas purchase: the front TTF contract by the
    exchange rule on `ttf_last_date`, or, when it stops trading before the wait day (`wait_days` NYMEX business days
    after the decision day, the end date or the last TTF day if later), the next contract still trading then."""
    decide = max(pd.Timestamp(np.busday_offset(pd.Timestamp(end_date).date(), 0, roll="backward",
                                               busdaycal=NYMEX_BDAYS)), pd.Timestamp(ttf_last_date).normalize())
    wait_day = nymex_days_after(decide, wait_days)
    front = front_by_rule("TTF", ttf_last_date)
    if front is None or not contract_expired("TTF", front, wait_day):
        return front
    nxt = pd.Timestamp(front) + pd.DateOffset(months=1)
    while contract_expired("TTF", nxt, wait_day):
        nxt += pd.DateOffset(months=1)
    return nxt.date()


def plant_volume(run_h, delivery_month):
    """The plant's gas for `delivery_month`: PLANT_MW x `run_h` hours a day x the month's business days (Monday to
    Friday) / PLANT_EFF, in MWh, and its carbon, MWh x GAS_EF tonnes. dict(mwh, tonnes, run_h, n_bdays,
    delivery_month), or None without run hours."""
    if run_h is None or pd.isna(run_h) or delivery_month is None:
        return None
    first = np.datetime64(pd.Timestamp(delivery_month).date())
    n_days = pd.Timestamp(delivery_month).days_in_month
    n_bdays = int(np.is_busday(np.arange(first, first + np.timedelta64(n_days, "D"))).sum())
    mwh = PLANT_MW * float(run_h) * n_bdays / PLANT_EFF
    return dict(mwh=mwh, tonnes=mwh * GAS_EF, run_h=float(run_h), n_bdays=n_bdays,
                delivery_month=pd.Timestamp(delivery_month).date())


def plant_hedge(end_date, today=None):
    """plant_volume for the plant on `end_date`, from the same data the Power page uses: German day-ahead prices
    (to tomorrow when the end date is today, as the Power page), TTF=F and the EEX EUA auctions, through
    power_data.plant_days. dict as plant_volume plus `last_day` (the last delivery day used), or dict(error=...)."""
    import power_data   # power_data does not import common, so this is not circular
    today = today or berlin_today()
    end = min(pd.Timestamp(end_date).date(), today)
    power_end = end + dt.timedelta(days=1) if end >= today else end
    start = end - dt.timedelta(days=90)
    prices, _, p_err = power_data.load_power(start, power_end)
    if prices.empty:
        return dict(error="German power prices could not be loaded" + (f" ({'; '.join(p_err)})" if p_err else ""))
    ttf = load_close("TTF=F", start - dt.timedelta(days=10), end).dropna()
    eua, e_err = power_data.load_eua_auctions(start - dt.timedelta(days=30), end)
    if ttf.empty or eua.empty:
        return dict(error="TTF has no prices" if ttf.empty else
                    "EEX gave no auction prices" + (f" ({'; '.join(e_err)})" if e_err else ""))
    df, _ = power_data.plant_days(prices, ttf, eua, PLANT_EFF, GAS_EF)
    if len(df) < PLANT_RUN_DAYS:
        return dict(error=f"fewer than {PLANT_RUN_DAYS} delivery business days with power, TTF and EUA prices")
    out = plant_volume(df["Run hours"].tail(PLANT_RUN_DAYS).mean(), plant_delivery_month(ttf.index[-1], end))
    if out is None:
        return dict(error="no delivery month for TTF")
    out["last_day"] = df.index[-1]
    return out


def front_month_note(delivery, day, later_months=4, lookback=120):
    """One clause on the contract behind the book's gas (2026-12 audit r/01 B3): the book prices it on the front-month
    series TTF=F; how a later month moved against it on the same days (the contract `later_months` after
    `delivery`, last `lookback` days on which both have a return, from the shared download). The direction words come
    from that comparison; with too few days no comparison is given."""
    if delivery is None:
        return ""
    delivery = pd.Timestamp(delivery)
    front = front_by_rule("TTF", day)
    later = (delivery + pd.DateOffset(months=later_months)).date()
    sym = contract_symbol("TTF", later)
    batch = shared_download("TTF=F", pd.Timestamp(day) - pd.Timedelta(days=400))
    cmp, less = "", None
    if sym in batch and "TTF=F" in batch:
        cols = {}
        for c in ("TTF=F", sym):
            x = batch[c].dropna()
            x = x[x.index <= pd.Timestamp(day)]
            cols[c] = simple_returns(x.mask(_stale_mask(x)))
        b = pd.DataFrame(cols).dropna().tail(lookback)
        if len(b) >= lookback:
            v_f, v_l = (b[c].std() * ANNUAL * 100 for c in ("TTF=F", sym))
            less = v_l < v_f
            cmp = f" ({later:%b-%y} {v_l:.0f}% annualised, TTF=F {v_f:.0f}%, last {len(b)} common days)"
    if front is not None and pd.Timestamp(front) == delivery:
        return (f"{delivery:%B %Y} is the front month now, priced by TTF=F."
                + (f" Later months move {'less' if less else 'more'}{cmp}." if less is not None else "") + " ")
    return (f"The gas is for {delivery:%B %Y}, but the book prices it on the front-month series TTF=F"
            + (f", which moves {'more' if less else 'less'} than a later month{cmp}, so the figures are on the "
               f"{'high' if less else 'low'} side" if less is not None else "") + ". ")


def book_limits(gross_eur):
    """The book's example limits from its gross notional (BOOK_VAR_LIMIT_SHARE, BOOK_LOSS_LIMIT_MULTIPLE): (VaR 95%
    limit, 10-day loss limit) in €m, the first rounded to €0.1m (at least 0.1)."""
    var_m = max(0.1, round(BOOK_VAR_LIMIT_SHARE * gross_eur / 1e6, 1))
    return var_m, round(BOOK_LOSS_LIMIT_MULTIPLE * var_m, 1)


def pair_corr_last(pairs, n=VOL_DAYS):
    """The one window for the 30-day correlation of the book's two positions wherever the pair is shown (TTF Natural
    Gas and EU Carbon ETC, 2026-12 audits r/02 B2, r/03 B2, r/08 B6): the last `n` common trading days, ending on the
    last day both have a price. `pairs` holds the two series' daily returns, each on its own trading days, on the
    days both have one. dict(value, first, last, n) or None with fewer than `n` such days."""
    p = pd.DataFrame(pairs).dropna()
    if len(p) < n:
        return None
    w = p.tail(n)
    return dict(value=float(w.iloc[:, 0].corr(w.iloc[:, 1])), first=w.index[0], last=w.index[-1], n=n)


def one_per_day(s):
    """`s` with one row per date, the last: Yahoo can repeat its last row, and a repeated date stops every reindex
    where the book combines series ("cannot reindex on an axis with duplicate labels", 2026-12 audit r/33). The
    download itself is deduplicated in _download_batch on another branch; this guards the book's own joins."""
    return s if s is None or s.index.is_unique else s[~s.index.duplicated(keep='last')]


def eur_returns(close, kind, fx=None):
    """Daily euro P&L per euro of notional on the series' own trading days. `close` as load_close (stale repeats NaN,
    rows kept), `fx` the EUR/USD close. NaN where the return or a EUR/USD close of the day or the day before is
    missing."""
    close, fx = one_per_day(close), one_per_day(fx)
    r = simple_returns(close)
    if kind == "eur":
        return r
    x = fx.reindex(close.index)
    f = x.shift(1) / x
    return r * f if kind == "usd_future" else (1 + r) * f - 1


@st.cache_data(ttl=3600, show_spinner="Computing book returns in euros...")
def book_returns_panel(start, end, carbon_short, carbon_ticker):
    """Daily euro P&L per euro of notional of the book's legs (TTF and carbon), one column each (not NaN-aligned),
    as returns_panel. EUR/USD is read only for a USD leg (a carbon proxy fund). None when a leg has no usable
    series (missing_book_legs names it)."""
    tickers = book_panel_tickers(carbon_short, carbon_ticker)
    fx = (load_close(FX_TICKER, start, end) if any(quote_kind(t) != "eur" for t in tickers.values()) else None)
    out = {}
    for name, ticker in tickers.items():
        close = load_close(ticker, start, end)
        if close.notna().sum() > 30 and (quote_kind(ticker) == "eur" or fx.notna().sum() >= 30):
            out[name] = eur_returns(close, quote_kind(ticker), fx)
    return pd.DataFrame(out) if len(out) == len(tickers) else None


MIN_ROWS = 31   # prices a series needs in the range before its returns are used (book_returns_panel, compute_core)


def series_status(ticker, start, end):
    """Why a series has too few prices for a page, so the page can say so instead of failing or dropping it.
    dict(state, rows, first, last): `rows` prices from `start` to `end`; `first` and `last` the first and last
    price of the whole download (None when there is none). `state`:
      'failed'  Yahoo Finance returned no prices for the ticker (download failed or empty);
      'after'   the series' first price is after `end` (EU Carbon ETC before 1 Sep 2021);
      'before'  its last price is before `start`;
      'short'   fewer than MIN_ROWS prices from `start` to `end` (a short or reversed range);
      'ok'      otherwise."""
    allp = _column(shared_download(ticker, start), ticker).dropna()
    rows = int(load_close(ticker, start, end).notna().sum()) if len(allp) else 0
    first = allp.index[0] if len(allp) else None
    last = allp.index[-1] if len(allp) else None
    if not len(allp):
        state = 'failed'
    elif first > pd.Timestamp(end):
        state = 'after'
    elif last < pd.Timestamp(start):
        state = 'before'
    elif rows < MIN_ROWS:
        state = 'short'
    else:
        state = 'ok'
    return dict(state=state, rows=rows, first=first, last=last)


def status_reason(st_):
    """series_status in a few words, for a page line: 'Yahoo Finance returned no prices', 'no prices before
    02 Sep 2021', 'no prices after 05 Jan 2026', 'only 12 prices in the selected range', or ''."""
    return {'failed': "Yahoo Finance returned no prices",
            'after': f"no prices before {st_['first']:%d %b %Y}" if st_['first'] is not None else "",
            'before': f"no prices after {st_['last']:%d %b %Y}" if st_['last'] is not None else "",
            'short': f"only {st_['rows']} prices in the selected range",
            'ok': ""}[st_['state']]


def range_message(ticker, name, start, end, today=None):
    """Why the Risk or Market page has no figures for `ticker` from `start` to `end`, one line each (audit r/34 #4:
    a reversed range, a start after today and TTF in Jan to Apr 2017 all read "at least 30 days of data required")."""
    today = berlin_today() if today is None else pd.Timestamp(today).date()
    s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if s > e:
        return "The start date is after the end date. Choose a start date before the end date."
    if s > today:
        return f"The start date is after today ({today:%d %b %Y}), so there are no prices yet. Choose an earlier one."
    st_ = series_status(ticker, start, end)
    if st_['state'] == 'failed':
        return f"No figures for {name}: Yahoo Finance returned no prices. Try again later."
    if st_['state'] == 'after':
        return (f"No figures for {name}: its prices start on {st_['first']:%d %b %Y}, after the end date. Choose a "
                "later end date.")
    if st_['state'] == 'before':
        return (f"No figures for {name}: its last price is of {st_['last']:%d %b %Y}, before the start date. Choose "
                "an earlier start date.")
    late_first = st_['first'] is not None and st_['first'] > pd.Timestamp(s)
    hint = (f" Its prices start on {st_['first']:%d %b %Y}, so choose a later end date." if late_first else
            " The range is longer, so the download came back short: try again later." if (e - s).days > 60 else
            " Choose an earlier start date.")
    return (f"No figures for {name}: {st_['rows']} trading days with a price from {s:%d %b %Y} to {e:%d %b %Y}, and "
            f"at least {CORE_MIN_ROWS} are needed." + hint)


def missing_book_legs(start, end, positions, carbon_short, carbon_ticker):
    """The held legs that book_returns_panel cannot use, so the page can name them instead of dropping them
    silently (r2/43 #2: with BZ=F empty, the Brent position left the book and the page still said WITHIN LIMIT).
    `positions` maps the book's names (book_panel_tickers) to € notionals; legs at zero are not checked.
    A list of dict(name, ticker, position, reason), in the book's order; empty when every held leg has data. A
    USD leg also needs EUR/USD (FX_TICKER); without it every USD leg is listed with that reason."""
    tickers = book_panel_tickers(carbon_short, carbon_ticker)
    fx_ok = (not any(quote_kind(t) != "eur" for t in tickers.values())
             or load_close(FX_TICKER, start, end).notna().sum() >= 30)
    out = []
    for name, ticker in tickers.items():
        pos = float(positions.get(name, 0.0) or 0.0)
        if not pos:
            continue
        stt = series_status(ticker, start, end)
        if load_close(ticker, start, end).notna().sum() <= 30:
            reason = status_reason(stt) or f"only {stt['rows']} prices in the selected range"
        elif quote_kind(ticker) != "eur" and not fx_ok:
            reason = f"no EUR/USD rate ({FX_TICKER}) to convert it to euros"
        else:
            continue
        out.append(dict(name=name, ticker=ticker, position=pos, reason=reason))
    return out


def long_close(ticker, end):
    """Closes for the scenario replay and the 10-day moves: Brent and WTI from LONG_FROM (one extra download each,
    cached like every other), every other series from the start of the data."""
    return load_close(ticker, LONG_FROM if ticker in LONG_TICKERS else _DATA_START, end)


# Parametric comparison of correlations (spec section 2.3): same volatilities, only the correlation matrix changes.
def param_var(w, sigma, corr, z=Z95):
    """Normal parametric VaR with zero mean: z x sqrt(w' D C D w), D = diag(sigma)."""
    x = np.asarray(w, float) * np.asarray(sigma, float)
    return float(z * np.sqrt(max(float(x @ np.asarray(corr, float) @ x), 0.0)))


def no_div_var(w, sigma, z=Z95):
    """The parametric VaR with every correlation at its adverse extreme: z x sum |w_i| sigma_i."""
    return float(z * np.sum(np.abs(np.asarray(w, float)) * np.asarray(sigma, float)))


def nearest_corr(a, tol=1e-12, max_iter=2000):
    """Nearest correlation matrix in the Frobenius norm (Higham 2002, alternating projections with Dykstra's
    correction): symmetric, unit diagonal, eigenvalues at least zero up to rounding (about -1e-12)."""
    y = np.array(a, dtype=float)
    y = (y + y.T) / 2
    ds = np.zeros_like(y)
    for _ in range(max_iter):
        r = y - ds
        vals, vecs = np.linalg.eigh(r)
        x = (vecs * np.clip(vals, 0, None)) @ vecs.T
        ds = x - r
        y_new = x.copy()
        np.fill_diagonal(y_new, 1.0)
        done = np.linalg.norm(y_new - y, 'fro') <= tol * max(1.0, np.linalg.norm(y, 'fro'))
        y = y_new
        if done:
            break
    return (y + y.T) / 2


PSD_TOL = -1e-10


def frtb_corr(c, scenario):
    """The FRTB high or low correlation scenario (MAR21.6) of a correlation matrix: high = 1.25 rho capped at 1
    (and floored at -1, which MAR21.6 does not need because its rho are regulatory parameters), low =
    max(2 rho - 1, 0.75 rho). Returns (matrix, repaired): a matrix with an eigenvalue below PSD_TOL is replaced by
    its nearest correlation matrix."""
    c = np.asarray(c, float)
    off = ~np.eye(len(c), dtype=bool)
    m = c.copy()
    if scenario == "high":
        m[off] = np.clip(1.25 * c[off], -1.0, 1.0)
    elif scenario == "low":
        m[off] = np.maximum(2 * c[off] - 1, 0.75 * c[off])
    else:
        raise ValueError(scenario)
    repaired = bool(np.linalg.eigvalsh(m).min() < PSD_TOL)
    return (nearest_corr(m) if repaired else m), repaired


def pair_deltas(w, sigma, c_new, c_old):
    """Variance change of each pair i < j when the correlation matrix changes: 2 w_i w_j s_i s_j (rho_new - rho_old).
    Summed over the pairs it equals (VaR_new^2 - VaR_old^2) / z^2."""
    w, s = np.asarray(w, float), np.asarray(sigma, float)
    n = len(w)
    return {(i, j): float(2 * w[i] * w[j] * s[i] * s[j] * (c_new[i][j] - c_old[i][j]))
            for i in range(n) for j in range(i + 1, n)}


def diversification_check(rets, positions, stress=None, window=VAR_WINDOW, short=VOL_DAYS, n_hist=CHECK_WINDOW,
                          min_hist=_MIN_HISTORY):
    """The diversification alert of the Risk page (spec section 2, as decided on 23 Nov 2026).

    `rets` are the euro daily returns of the instruments held, on the days on which all of them have a return
    (book_returns_panel from STRESS_FROM, dropna), `positions` maps instrument to euro notional, `stress` is
    stress_period's dict or None. Volatilities and the 250-day correlations come from the last `window` rows (the
    rows of the page's historical VaR), the 30-day correlations from the last `short` rows of the same table.

    The history behind the thresholds: for each of the last `n_hist` rows (the Market page's CHECK_WINDOW), the
    ratio V30 / V250 - 1 with that day's own 250-day volatilities and its own 30-row and 250-row correlations, and
    each pair's 30-row correlation; today's values are the last ones. WARNING when today's ratio is above its 95th
    percentile; a pair is outside when its 30-day correlation is above its 95th or below its 5th percentile, and
    adverse when that side raises the book's variance (same-sign positions above, opposite-sign below). CAUTION when
    WARNING is off and a pair is adverse. With fewer than `min_hist` values nothing is judged.

    Returns None for fewer than two positions or fewer than `window` rows."""
    names = list(positions)
    if len(names) < 2:
        return None
    sub = rets[names].dropna()
    X, idx = sub.values, sub.index
    n = len(X)
    if n < window:
        return None
    w = np.array([positions[k] for k in names], float)
    sigma = X[-window:].std(axis=0, ddof=1)
    c250 = np.corrcoef(X[-window:], rowvar=False)
    c30 = np.corrcoef(X[-short:], rowvar=False)
    v250, v30, vnodiv = param_var(w, sigma, c250), param_var(w, sigma, c30), no_div_var(w, sigma)
    hi, hi_fix = frtb_corr(c250, "high")
    lo, lo_fix = frtb_corr(c250, "low")
    frtb = {"high": param_var(w, sigma, hi), "250-day": v250, "low": param_var(w, sigma, lo)}
    frtb_which = max(frtb, key=frtb.get)
    k = min(n_hist, n - window + 1)
    pairs_ij = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    ratios = np.empty(k)
    pair_hist = {p: np.empty(k) for p in pairs_ij}
    for m, t in enumerate(range(n - k, n)):
        blk = X[t - window + 1:t + 1]
        ca = np.corrcoef(blk, rowvar=False)
        cb = np.corrcoef(X[t - short + 1:t + 1], rowvar=False)
        s_t = blk.std(axis=0, ddof=1)
        base = param_var(w, s_t, ca)
        ratios[m] = param_var(w, s_t, cb) / base - 1 if base > 0 else np.nan
        for p in pairs_ij:
            pair_hist[p][m] = cb[p]
    judged = k >= min_hist
    ratio = v30 / v250 - 1
    p95 = float(np.nanpercentile(ratios, 95))
    deltas = pair_deltas(w, sigma, c30, c250)
    pairs = []
    for (i, j) in pairs_ij:
        lo_p, hi_p = (float(v) for v in np.nanpercentile(pair_hist[(i, j)], [5, 95]))
        r30, r250 = float(c30[i, j]), float(c250[i, j])
        side = "above" if r30 > hi_p else "below" if r30 < lo_p else None
        same = w[i] * w[j] > 0
        adverse = side is not None and ((side == "above") == same)
        c_pair = c250.copy()
        c_pair[i, j] = c_pair[j, i] = r30
        if np.linalg.eigvalsh(c_pair).min() < PSD_TOL:
            c_pair = nearest_corr(c_pair)
        pairs.append(dict(a=names[i], b=names[j], rho30=r30, rho250=r250, lo=lo_p, hi=hi_p, side=side, n=k,
                          same_sign=bool(same), adverse=bool(adverse), delta=deltas[(i, j)],
                          v_pair=param_var(w, sigma, c_pair)))
    pairs.sort(key=lambda p: -p["delta"])
    warning = bool(judged and ratio > p95)
    watch = bool(judged and not warning and any(p["adverse"] for p in pairs))
    out = dict(names=names, sigma=sigma, c250=c250, c30=c30, v250=v250, v30=v30, vnodiv=vnodiv, ratio=ratio,
               p95=p95, n_hist=k, judged=judged, hist_start=idx[n - k], hist_end=idx[-1], warning=warning,
               watch=watch, pairs=pairs, frtb=frtb, frtb_which=frtb_which, frtb_repaired=hi_fix or lo_fix,
               vstress=None, stress_repaired=False, asof=idx[-1])
    if stress is not None:
        blk = sub.loc[stress["start"]:stress["end"]].values
        if len(blk) > len(names) + 1:
            cs = np.corrcoef(blk, rowvar=False)
            if np.linalg.eigvalsh(cs).min() < PSD_TOL:
                cs, out["stress_repaired"] = nearest_corr(cs), True
            out["vstress"] = param_var(w, sigma, cs)
    return out


def hist_diversification(rets, positions, conf=0.95):
    """Historical diversification benefit on a block of daily returns: sum of standalone VaRs minus the book VaR,
    and the book VaR, both as positive euros."""
    alone = sum(hist_var(rets[k] * v, conf) for k, v in positions.items())
    book = hist_var(book_pnl(rets, positions), conf)
    return alone - book, book, alone


def var_scale_to_pass(bt, conf=0.95, alpha=0.05):
    """The smallest factor by which every day's VaR in the backtest `bt` (var_backtest) must be multiplied for the
    Kupiec test at `conf` to accept it (p-value at least `alpha`), or None when it already passes or cannot. A day
    is an exception when its loss is larger than the scaled VaR, so the factor is the (x+1)-th largest ratio of
    loss to VaR, x being the most exceptions Kupiec accepts."""
    c = f"VaR{int(conf * 100)}"
    n = len(bt)
    if n == 0 or (bt[c] <= 0).any():
        return None
    x_now = int((bt["PnL"] < -bt[c]).sum())
    if kupiec_pof(n, x_now, 1 - conf)[1] >= alpha:
        return None
    ok = [x for x in range(0, n + 1) if x <= n * (1 - conf) * 2 and kupiec_pof(n, x, 1 - conf)[1] >= alpha]
    if not ok or x_now < min(ok):
        return None
    ratio = np.sort((-bt["PnL"] / bt[c]).values)[::-1]
    return float(ratio[max(ok)])


def var_scale_to_count(bt, x, conf=0.95):
    """The smallest factor by which every day's VaR in `bt` must be multiplied to leave at most `x` exceptions (the
    (x+1)-th largest ratio of loss to VaR), or None. var_scale_to_pass gives the factor at which Kupiec stops
    rejecting, which can still leave far more exceptions than expected (1.09 times: 19 against 12.5, 2026-12 audits
    r/19, r/31); this one gives the factor that brings them down to the expected count."""
    c = f"VaR{int(conf * 100)}"
    if len(bt) == 0 or (bt[c] <= 0).any() or x < 0:
        return None
    ratio = np.sort((-bt["PnL"] / bt[c]).values)[::-1]
    if int((ratio > 1).sum()) <= x or x >= len(ratio):
        return None
    return float(ratio[x])


def kupiec_accepts(n, p, alpha=0.05):
    """(lowest, highest) exception count in `n` days that Kupiec's test at level `alpha` accepts for probability `p`.
    On 60 days at 5% it accepts 1 to 6: a count in that range says little either way (2026-12 audits r/18, r/25)."""
    ok = [x for x in range(n + 1) if kupiec_pof(n, x, p)[1] >= alpha]
    return (min(ok), max(ok)) if ok else (None, None)


def roll_exceptions(bt, roll_days, col="Exc95", conf=0.95):
    """Backtest exceptions that fall on contract roll days: dict(on_roll, n, x, p) with the count on roll days and the
    backtest without those days (n days, x exceptions, Kupiec p-value), or None when no roll day is in the backtest."""
    if roll_days is None or len(bt) == 0:
        return None
    on = bt.index.normalize().isin(pd.DatetimeIndex(roll_days).normalize())
    if not on.any():
        return None
    rest = bt[~on]
    x = int(rest[col].sum())
    return dict(on_roll=int(bt[col][on].sum()), n=len(rest), x=x, p=kupiec_pof(len(rest), x, 1 - conf)[1])


def legs_without_data(positions, available):
    """Positions held (non-zero) whose instrument has no data in the book panel: a limit verdict without them
    would judge a different book."""
    return [k for k, v in positions.items() if v and k not in set(available)]


# Historical scenarios (spec section 3): fixed quantities, euro P&L.
def scenario_end(close, first, days=SCENARIO_DAYS, low=True):
    """The window rule of the scenarios: the first day is `first` (day 1), and the window ends on the lowest (or
    highest) close within the series' first `days` rows from it. Ties go to the earliest day."""
    s = close.dropna()
    s = s[s.index >= pd.Timestamp(first)].iloc[:days]
    if s.empty:
        return None
    return s.idxmin() if low else s.idxmax()


def replay_fixed(closes, kinds, fx, positions, first, last, min_cover=0.7, max_base_gap=10):
    """Replay static positions through one past window with fixed quantities.

    `closes` maps instrument to its closes (load_close or long_close, own trading days), `kinds` to quote_kind,
    `fx` is the EUR/USD close. Each position's quantity is set at the last close before `first` (within
    `max_base_gap` calendar days, else the instrument has no data) from its euro notional, and held to the close of
    `last`. Daily euro P&L per euro of notional: price change / base price for euro series; for USD futures the
    day's USD price change converted at that day's EUR/USD (days without a EUR/USD close are skipped and their
    price change falls into the next day with one, so the total is unchanged); for a USD fund the change of the
    euro value of the holding. A price at or below zero needs no special case: P&L is quantity x price change.

    An instrument with prices on fewer than `min_cover` of the window's trading days (the days on which any
    instrument has a price) has no data. Returns dict(days, base, end, inst, missing_held, book, worst_day,
    worst_pnl); inst[name] is None or dict(ret, pnl, pos, daily)."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    wins = {k: c.dropna()[(c.dropna().index >= first) & (c.dropna().index <= last)] for k, c in closes.items()}
    union = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in wins.values()]))) if wins else pd.DatetimeIndex([])
    out = {"days": len(union), "base": None, "end": union.max() if len(union) else None, "inst": {}}
    bases = []
    for name, close in closes.items():
        c = close.dropna()
        before, win = c[c.index < first], wins[name]
        kind = kinds[name]
        if (before.empty or win.empty or len(win) < min_cover * len(union) or before.iloc[-1] <= 0
                or (first - before.index[-1]).days > max_base_gap):
            out["inst"][name] = None
            continue
        d0, p0 = before.index[-1], float(before.iloc[-1])
        path = pd.concat([pd.Series([p0], index=[d0]), win])
        if kind == "eur":
            value = path / p0
            daily = value.diff().iloc[1:]
        else:
            x = fx.reindex(path.index)
            if pd.isna(x.iloc[0]):
                out["inst"][name] = None
                continue
            keep = x.notna()
            path, x = path[keep], x[keep]
            if kind == "usd_future":
                daily = (path.diff() / p0 * x.iloc[0] / x).iloc[1:]
            else:
                value = (path / x) / (p0 / x.iloc[0])
                daily = value.diff().iloc[1:]
        pos = positions.get(name, 0.0)
        ret = float(daily.sum())
        out["inst"][name] = {"ret": ret, "pnl": pos * ret, "pos": pos, "daily": daily}
        bases.append(d0)
    if bases:
        out["base"] = max(bases)
    held = [k for k, v in positions.items() if v]
    out["missing_held"] = [k for k in held if out["inst"].get(k) is None]
    if held and not out["missing_held"]:
        # Plain Series: pandas 3 compares the attrs of the parts when it concatenates, and load_close keeps a
        # Series in attrs["volume"], which raised "truth value of a Series is ambiguous" for a WTI and Brent book
        # (fuzz audit r2/44).
        daily = pd.concat([pd.Series((out["inst"][k]["daily"] * positions[k]).to_numpy(),
                                     index=out["inst"][k]["daily"].index) for k in held],
                          axis=1).fillna(0).sum(axis=1)
        out["book"] = float(daily.sum())
        out["worst_day"], out["worst_pnl"] = daily.idxmin(), float(daily.min())
    return out


def replay_cap(closes, kinds, fx, positions, first, last, rule_close, days=SCENARIO_DAYS, extra=SCENARIO_DAYS):
    """For a window that ends by the scenario rule (scenario_end on `rule_close`), whether the rule's cap ends it:
    its last day is the `days`-th close of `rule_close` from `first`, so the fall may not be over (2026-12 audit r/02
    B1: TTF kept falling after 10 Oct 2022). Returns None when the cap does not bind, else dict(low_day, pnl): the day
    within the next `extra` closes of `rule_close` on which the book, held on, would have lost most (replay_fixed
    to that day), or low_day None when no such day has a book P&L."""
    s = rule_close.dropna()
    s = s[s.index >= pd.Timestamp(first)]
    if len(s) < days or s.index[days - 1] != pd.Timestamp(last):
        return None
    best = None
    for d in s.index[days:days + extra]:
        r = replay_fixed(closes, kinds, fx, positions, first, d)
        if "book" in r and (best is None or r["book"] < best[1]):
            best = (d, r["book"])
    return dict(low_day=best[0] if best else None, pnl=best[1] if best else None)


def rule_days(rule_close, first, last):
    """Trading days of a replay window on the calendar of its rule (`rule_close`, TTF for the book): the days the
    window rule counts, from `first` to `last` inclusive."""
    s = rule_close.dropna()
    return int(((s.index >= pd.Timestamp(first)) & (s.index <= pd.Timestamp(last))).sum())


def conditional_moves(cov, names, core):
    """Moves of the other factors given the core factors' moves: E[r_o | r_c = s_c] = S_oc S_cc^-1 s_c (zero
    mean). `cov` over `names` (any horizon: the ratio does not depend on it), `core` maps name to move."""
    cov = np.asarray(cov, float)
    c = [names.index(k) for k in core]
    o = [i for i in range(len(names)) if i not in c]
    out = {names[i]: float(core[names[i]]) for i in c}
    if o:
        s = np.array([core[names[i]] for i in c], float)
        m = cov[np.ix_(o, c)] @ np.linalg.solve(cov[np.ix_(c, c)], s)
        out.update({names[i]: float(v) for i, v in zip(o, m)})
    return out


def estimate_missing(daily, observed, missing, min_rows=VAR_WINDOW):
    """Estimate of a missing leg's move over a scenario window from the observed legs' moves: the conditional mean
    with the daily covariance over the longest history in which the missing leg and the observed legs all have a
    return. `daily` holds euro daily returns, `observed` maps name to window move. None with fewer than
    `min_rows` common days."""
    cols = [missing] + list(observed)
    sub = daily[cols].dropna()
    if len(sub) < min_rows:
        return None
    move = conditional_moves(sub.cov().values, cols, observed)[missing]
    return dict(ret=move, start=sub.index[0], end=sub.index[-1], n=len(sub))


# Hypothetical scenarios (spec section 4) and the reverse stress test (section 5).
def ten_day_moves(close, kind, fx=None, days=TEN_DAYS, max_span=TEN_DAY_SPAN):
    """Euro P&L per euro of notional over every run of `days` consecutive rows of the series' own trading days
    (overlapping, MAR33.4), indexed by the last day. A run counts only when all its `days` + 1 closes are present
    and above zero (and, for a USD series, every day has a EUR/USD close) and it spans at most `max_span` calendar
    days. Futures: sum of daily price changes converted at each day's EUR/USD, on the quantity of the first close.
    Funds and euro series: change of the euro value."""
    p = one_per_day(close).astype(float)
    idx, P = p.index, p.values
    n = len(P)
    if n <= days:
        return pd.Series(dtype=float)
    X = np.ones(n) if kind == "eur" else one_per_day(fx).reindex(idx).values.astype(float)
    ok = ~np.isnan(P) & ~np.isnan(X) & (np.nan_to_num(P, nan=-1.0) > 0)
    cum_ok = np.concatenate([[0], np.cumsum(ok)])
    s_i = np.arange(0, n - days)
    e_i = s_i + days
    full = (cum_ok[e_i + 1] - cum_ok[s_i]) == days + 1
    span = (idx[e_i] - idx[s_i]).days <= max_span
    valid = full & np.asarray(span)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "eur":
            r = P[e_i] / P[s_i] - 1
        elif kind == "usd_fund":
            r = (P[e_i] / X[e_i]) / (P[s_i] / X[s_i]) - 1
        else:
            d = np.diff(P, prepend=np.nan) / X
            cum = np.cumsum(np.where(np.isnan(d), 0.0, d))
            r = (cum[e_i] - cum[s_i]) * X[s_i] / P[s_i]
    return pd.Series(np.where(valid, r, np.nan), index=idx[e_i]).dropna()


def table_config(df):
    """Number formats for a Section 5 table, kept as numbers so that sorting by a column stays numeric: columns in
    euro millions ("(€m)" in the name) with two decimals, whole-number columns with none. Position columns keep
    Streamlit's default, which shows the position as entered. Returns name -> st.column_config.NumberColumn."""
    import streamlit as st
    cfg = {}
    for c in df.columns:
        col = df[c]
        if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
            continue
        name = str(c)
        if name.startswith("Position"):
            continue
        vals = col.dropna()
        if "(€m)" in name:
            cfg[c] = st.column_config.NumberColumn(format="%.2f")
        elif len(vals) and (vals == vals.round()).all():
            cfg[c] = st.column_config.NumberColumn(format="%d")
    return cfg


def show_table(df):
    """Show a Section 5 table: missing values as empty cells (placeholder, Streamlit 1.52 and later), numbers
    kept as numbers with the formats of table_config."""
    import streamlit as st
    st.dataframe(df, width="stretch", column_config=table_config(df), placeholder="")


RISE_FROM_PCTL = 10   # a [W] rise counts only from a start close above this percentile of the series' closes


def ten_day_summary(close, kind, fx=None):
    """Worst 10-day rise and fall of one series with their end days, the daily volatility of its euro returns over
    the whole history, the standardised sizes k = |move| / (sigma x sqrt(10)), and the 99th and 1st percentiles of
    the 10-day moves. None without 10-day moves.

    The worst rise counts only runs that start from a close above the RISE_FROM_PCTL-th percentile of the series'
    positive closes: a rise in per cent from a depressed price (Brent +60.1% from 19.33 dollars on 21 Apr 2020)
    is not a move of the same size at today's price (2026-12 audits r/29, r/30). `up_start` and `up_from` give the
    start day and close of the worst rise, `up_floor` the percentile. When no run starts above it, all runs count."""
    mv = ten_day_moves(close, kind, fx)
    if mv.empty:
        return None
    _c = close.astype(float)
    _pos = _c.index.get_indexer(mv.index) - TEN_DAYS
    _from = pd.Series(_c.values[_pos], index=mv.index)
    _floor = float(np.percentile(_c[_c > 0].dropna(), RISE_FROM_PCTL))
    _rise = mv[_from > _floor]
    if _rise.empty:
        _rise = mv
    er = eur_returns(close, kind, fx)
    sigma = float(er.std())
    sq = sigma * np.sqrt(TEN_DAYS)
    # The same runs measured as sums of daily euro returns, the measure of joint_ten_day and the reverse stress
    # test, so that a reverse stress leg is compared with history in its own measure (beyond_history).
    # Runs that span a close at or below zero are dropped, as in ten_day_moves (the returns of that day and the
    # next are missing, and joining the days around them would count a run that crosses it).
    # The start of a run is the close before its first return in the original series (not the previous return
    # kept), so a run that begins just after a gap is not mistaken for one that crosses it.
    prev_row = pd.Series(close.index[:-1], index=close.index[1:])
    er = er.dropna()
    nonpos = list(close[close <= 0].index)
    sums = er.rolling(TEN_DAYS).sum().iloc[TEN_DAYS - 1:]
    if len(er) >= TEN_DAYS:
        starts = pd.DatetimeIndex(prev_row.reindex(er.index[:len(er) - TEN_DAYS + 1]).values)
        keep = np.asarray((sums.index - starts).days <= TEN_DAY_SPAN)
        for d in nonpos:
            keep &= ~((np.asarray(starts) < np.datetime64(d)) & (np.asarray(sums.index) >= np.datetime64(d)))
        sums = sums[keep]
    _ue = _rise.idxmax()
    out = dict(up=float(_rise.max()), up_end=_ue, up_start=_c.index[_c.index.get_loc(_ue) - TEN_DAYS],
               up_from=float(_from[_ue]), up_floor=_floor,
               down=float(mv.min()), down_end=mv.idxmin(),
               down_start=_c.index[_c.index.get_loc(mv.idxmin()) - TEN_DAYS], sigma=sigma,
               k_up=float(_rise.max()) / sq, k_down=abs(float(mv.min())) / sq,
               p99=float(np.percentile(mv, 99)), p1=float(np.percentile(mv, 1)),
               first=close.dropna().index[0], last=close.dropna().index[-1], n=len(mv),
               nonpos=nonpos)
    if len(sums):
        out.update(sum_up=float(sums.max()), sum_up_end=sums.idxmax(), sum_down=float(sums.min()),
                   sum_down_end=sums.idxmin())
    return out


def severity_shocks(summ, short, ref="Brent Crude Oil"):
    """Shock sizes per instrument and direction: the worst 10-day move ('W'); for a short-history instrument, the
    larger of its own and the reference's standardised size times its own 10-day volatility ('B', borrowed).
    A borrowed fall of 100% or more would need a price at or below zero, so the own worst fall is kept instead and
    the instrument is listed in `capped`. Without `ref` in `summ` nothing is borrowed: every shock is the
    instrument's own worst move (the gas and carbon book, whose scenario numbers each come from a dated window).
    Returns (name -> dict(up=(move, tag), down=(move, tag)), capped)."""
    r = summ.get(ref)
    out, capped = {}, []
    for name, s in summ.items():
        sq = s["sigma"] * np.sqrt(TEN_DAYS)
        up, down = (s["up"], "W"), (s["down"], "W")
        if name in short and r is not None:
            if r["k_up"] * sq > abs(s["up"]):
                up = (r["k_up"] * sq, "B")
            if r["k_down"] * sq > abs(s["down"]):
                if r["k_down"] * sq >= 1:
                    capped.append(name)
                else:
                    down = (-r["k_down"] * sq, "B")
        # The instrument's own worst moves, kept for the caps on [C] moves and for the TTF and Brent scenario,
        # which is sized by each leg's own worst real 10-day move, never a borrowed one.
        out[name] = dict(up=up, down=down, own=(s["down"], s["up"]))
    return out, capped


def worst_joint_window(closes, kinds, fx, positions, core):
    """The worst real 10-day window for the book's core legs moving together in the given directions (`core`: name ->
    'up' or 'down'), with fixed quantities: on the trading days all core legs have a close, every run of 10 such
    days (ten_day_moves) whose moves all have the given signs, and of those the one with the largest loss
    sum(position x move). Each leg's own worst move can come from another year (TTF -57.6% to 21 Mar 2022, Brent
    +60.1% to 5 May 2020): stacked, they size a move that never happened (2026-12 audit r/19). Returns dict(moves,
    start, end, pnl, n) or None when no window has those signs."""
    names = list(core)
    if any(k not in closes or k not in positions for k in names):
        return None
    df = pd.concat({k: closes[k] for k in names}, axis=1).dropna()
    df = df[(df > 0).all(axis=1)]
    if len(df) <= TEN_DAYS:
        return None
    mv = pd.concat({k: ten_day_moves(df[k], kinds[k], fx) for k in names}, axis=1).dropna()
    ok = np.ones(len(mv), bool)
    for k, d in core.items():
        ok &= (mv[k] > 0).values if d == "up" else (mv[k] < 0).values
    mv = mv[ok]
    if mv.empty:
        return None
    pnl = sum(positions[k] * mv[k] for k in names)
    end = pnl.idxmin()
    return dict(moves={k: float(mv.at[end, k]) for k in names}, end=end,
                start=df.index[df.index.get_loc(end) - TEN_DAYS], pnl=float(pnl.min()), n=len(mv))


def reverse_stress(cov, w, loss):
    """The most plausible scenario (smallest Mahalanobis distance under `cov`) in which the linear book `w` loses
    `loss`: r* = -loss x S w / (w' S w), distance d* = loss / sqrt(w' S w), P&L by leg w_i r*_i (sums to -loss)."""
    cov, w = np.asarray(cov, float), np.asarray(w, float)
    sw = cov @ w
    var = float(w @ sw)
    r = -loss * sw / var
    return dict(r=r, d=loss / np.sqrt(var), pnl=w * r, sigma=np.sqrt(var), w=w, loss=loss)


def reverse_pick(revs, names, summ):
    """Which of several reverse stress moves (label -> reverse_stress dict, one per covariance) the page shows: the
    one worse for the book, read as the move that stays nearest the data, i.e. whose largest ratio of a leg's move to
    that leg's own worst 10-day move in the same direction (ten_day_summary) is smallest. A move that needs a price
    below zero is never preferred. With the stress period's covariance alone, carbon rose as TTF fell 76%
    (in 2021-22 gas rose as carbon fell); with the last 3 years' it falls 20% while TTF falls 72% (2026-12 audit
    r/19). The first label wins a tie, and when no leg has a worst move to compare with."""
    def score(rv):
        if (np.asarray(rv["r"]) <= -1).any():
            return np.inf
        out = 0.0
        for k, r in zip(names, rv["r"]):
            s = (summ or {}).get(k)
            if s:
                w = s["down"] if r < 0 else s["up"]
                if w:
                    out = max(out, abs(r / w))
        return out
    labels = list(revs)
    return min(labels, key=lambda k: (score(revs[k]), labels.index(k)))


def joint_ten_day(rets, days=TEN_DAYS, max_span=TEN_DAY_SPAN):
    """Joint 10-day moves of the book's instruments: sums of `days` consecutive rows of daily euro returns on the
    days all of them have a return, spanning at most `max_span` calendar days from the day before the first row."""
    sub = rets.dropna()
    if len(sub) <= days:
        return pd.DataFrame(columns=rets.columns)
    sums = sub.rolling(days).sum().iloc[days:]
    starts = sub.index[:-days]
    ok = np.asarray((sums.index - starts).days <= max_span)
    return sums[ok]


def joint_moves_beyond(rets, closes, positions, cov, d, loss_limit, days=TEN_DAYS, max_span=TEN_DAY_SPAN):
    """The joint 10-day moves in the data (joint_ten_day on `rets`) whose Mahalanobis distance under `cov` is larger
    than `d`, the reverse stress move's: how many, and how many of them lose `loss_limit` or more with fixed
    quantities (positions x price change from the close before the first day to the last day, `closes` in euros).
    dict(n_far, n_total, n_over, worst) with `worst` the largest such loss (0 when none loses)."""
    names = list(positions)
    sub = rets[names].dropna()
    if len(sub) <= days:
        return dict(n_far=0, n_total=0, n_over=0, worst=0.0)
    sums = sub.rolling(days).sum().iloc[days:]
    starts = sub.index[:-days]
    ok = np.asarray((sums.index - starts).days <= max_span)
    sums, starts = sums[ok], starts[ok]
    dist = mahalanobis(sums.values, cov)
    far = dist > d
    losses = []
    for s0, s1 in zip(starts[far], sums.index[far]):
        pnl = 0.0
        for k in names:
            c = closes[k]
            p0, p1 = c.get(s0), c.get(s1)
            if p0 is None or p1 is None or pd.isna(p0) or pd.isna(p1) or p0 <= 0:
                pnl = np.nan
                break
            pnl += positions[k] * (p1 / p0 - 1)
        losses.append(-pnl)
    losses = np.array([x for x in losses if not pd.isna(x)])
    return dict(n_far=int(far.sum()), n_total=len(dist), n_over=int((losses >= loss_limit).sum()),
                worst=float(max(losses.max(), 0.0)) if len(losses) else 0.0)


def mahalanobis(moves, cov):
    """Distance sqrt(r' S^-1 r) of each row of `moves`."""
    m = np.asarray(moves, float)
    sol = np.linalg.solve(np.asarray(cov, float), m.T).T
    return np.sqrt(np.einsum("ij,ij->i", m, sol))


# Page text of the stress tests, written here so the tests can check it (no forecasts, no dashes, no semicolons).
def eur_m(x, sign=True):
    """Euros in millions with the sign before the euro sign: +€1.20m, -€0.45m."""
    s = ("-" if x < 0 else "+" if sign else "")
    return f"{s}€{abs(x) / 1e6:,.2f}m"


def pct(x):
    """A move as a signed percentage, with one decimal when it rounds to 0% (no "-0%")."""
    return f"{x:+.0%}" if abs(x) >= 0.005 else f"{x:+.1%}"


def _side_words(same_sign):
    return "higher" if same_sign else "lower"


def _pos_word(v):
    return "long" if v > 0 else "short"


def pair_sentence(p, positions):
    """One pair of the diversification alert, with its actual position directions."""
    out = (f"{p['a']} and {p['b']}: 30-day correlation {p['rho30']:.2f} against {p['rho250']:.2f} over 250 days")
    if p["side"]:
        out += f", {p['side']} its range over the past {p.get('n', 750)} trading days ({p['lo']:.2f} to {p['hi']:.2f})"
    out += (f". With {p['a']} {_pos_word(positions[p['a']])} and {p['b']} {_pos_word(positions[p['b']])}, a "
            f"{_side_words(p['same_sign'])} correlation raises the book's VaR.")
    return out


def diversification_box(dc, positions):
    """(kind, text) of the alert box: kind is 'warning', 'caution' or None."""
    if dc is None or not dc["judged"]:
        return None, ""
    if dc["warning"]:
        top = dc["pairs"][0]
        others = [p for p in dc["pairs"][1:] if p["adverse"]]
        text = (f"⚠️ Diversification is unusually weak for this book. With the last 30 days' correlations and the last 250 "
                f"days' volatilities, the book's parametric VaR 95% is €{dc['v30'] / 1e6:,.2f}m, "
                f"{dc['ratio']:+.1%} against €{dc['v250'] / 1e6:,.2f}m with the 250-day correlations. The gap is "
                f"above its 95th percentile over the past {dc['n_hist']} trading days ({dc['p95']:+.1%}). Largest "
                f"contributor: {pair_sentence(top, positions)}")
        if others:
            text += " Also outside its range on the side that raises the book's VaR: " + " ".join(
                pair_sentence(p, positions) for p in others)
        text += " The historical VaR above uses the 250-day correlations."
        return "warning", text
    if dc["watch"]:
        bits = []
        for p in [p for p in dc["pairs"] if p["adverse"]]:
            bits.append(f"{p['a']} ({_pos_word(positions[p['a']])}) and {p['b']} ({_pos_word(positions[p['b']])}): "
                        f"30-day correlation {p['rho30']:.2f}, {p['side']} its range over the past {p.get('n', 750)} trading "
                        f"days ({p['lo']:.2f} to {p['hi']:.2f}). With only this pair at its 30-day correlation, the book's parametric VaR 95% "
                        f"is €{p['v_pair'] / 1e6:,.3f}m, against €{dc['v250'] / 1e6:,.3f}m with the 250-day "
                        "correlations.")
        return "caution", "🔵 CAUTION: " + " ".join(bits)
    return None, ""


def favourable_pairs_sentence(dc, positions):
    """Pairs outside their range on the side that lowers the book's VaR (no alert)."""
    fav = [p for p in dc["pairs"] if p["side"] and not p["adverse"]] if dc else []
    if not fav:
        return ""
    return " ".join(f"{p['a']} and {p['b']}: 30-day correlation {p['rho30']:.2f}, {p['side']} its range over the past "
                    f"{p.get('n', 750)} trading days ({p['lo']:.2f} to {p['hi']:.2f}). With {p['a']} {_pos_word(positions[p['a']])} and {p['b']} "
                    f"{_pos_word(positions[p['b']])}, this side lowers the book's VaR, so it helps diversification."
                    for p in fav)


def beyond_history(names, moves, summ):
    """The legs of a reverse stress move larger than the instrument's own worst 10-day move in the same direction
    (ten_day_summary: `down` and `up`, price changes with a fixed quantity). The Mahalanobis distance counts a rise
    and a fall of the same size alike, so it cannot tell whether a fall this large has happened. With fixed
    quantities a leg loses w x r, so losing the limit along r needs a price change of r: the fixed-quantity worst
    moves are the right comparison. Returns a list of (name, move, worst, worst_end)."""
    out = []
    for k, r in zip(names, moves):
        s = (summ or {}).get(k)
        if not s:
            continue
        if r < 0 and r < s["down"]:
            out.append((k, r, s["down"], s["down_end"]))
        elif r > 0 and r > s["up"]:
            out.append((k, r, s["up"], s["up_end"]))
    return out


def _nonpos_note(names, summ):
    """Half a sentence naming the closes at or below zero whose 10-day runs are not counted, or ""."""
    bits = [f"{k} on " + " and ".join(f"{d:%d %b %Y}" for d in (summ or {})[k]["nonpos"][:3])
            for k in names if (summ or {}).get(k) and (summ or {})[k].get("nonpos")]
    return (" 10-day runs that include a close at or below zero (" + ", ".join(bits) + ") are not counted, so "
            "the worst moves shown leave them out.") if bits else ""


# Units of the price each position is quoted in, written after the number as in the price tiles (CARB.MI, the euro
# line of EU Carbon ETC, is a price per ETC share in EUR).
PRICE_UNITS = {"TTF Natural Gas": "€/MWh", "Brent Crude Oil": "$/barrel", "WTI Crude Oil": "$/barrel"}


def price_text(name, p):
    return f"{p:,.2f} {PRICE_UNITS.get(name, 'EUR')}"


def reverse_short_leg(names, rev):
    """When the most plausible reverse stress move needs a price below zero, a book with a short leg can still lose the
    limit: its largest short leg rising alone by loss / |position|, the other legs unchanged (WTI +10, Brent -10:
    Brent +75% loses €7.5m, 2026-12 audit r/34). Returns reverse_stress's dict with that move (`alone` names the
    leg, no distance), or None for a book without a short leg."""
    w = np.asarray(rev["w"], float)
    shorts = [i for i in range(len(w)) if w[i] < 0]
    if not shorts:
        return None
    i = min(shorts, key=lambda j: w[j])
    r = np.zeros(len(w))
    r[i] = rev["loss"] / -w[i]
    return dict(rev, r=r, pnl=w * r, alone=names[i], d=None)


def reverse_unreachable(names, rev, summ=None):
    """One or two sentences when the reverse stress move cannot happen with fixed quantities (a leg would fall by 100%
    or more, a price at or below zero), else "". A long-only book smaller than the loss can never lose it. A book
    with a short leg always can, by a large enough rise of that leg (reverse_short_leg): that move is given instead,
    and whether it is beyond the leg's worst 10-day rise in the data (`summ`)."""
    w, loss = np.asarray(rev["w"], float), rev["loss"]
    if (w >= 0).all() and w.sum() < loss:
        return (f"The book is long only, €{w.sum() / 1e6:,.1f}m in all, so with fixed quantities no move reaches the "
                f"€{loss / 1e6:,.1f}m 10-day loss limit.")
    below = [k for k, r in zip(names, rev["r"]) if r <= -1]
    if below:
        out = (f"Along the most plausible direction, losing €{loss / 1e6:,.1f}m needs {', '.join(below)} to fall by "
               "100% or more, which no price can do with fixed quantities.")
        alt = reverse_short_leg(names, rev)
        if alt is not None:
            k = alt["alone"]
            r = float(alt["r"][names.index(k)])
            out += f" The short {k} position loses it alone if {k} rises {pct(r)}, the other positions unchanged."
            s = (summ or {}).get(k)
            if s:
                out += (f" That is beyond its worst 10-day rise in the data ({s['up']:+.1%})." if r > s["up"] else
                        f" That is within its worst 10-day rise in the data ({s['up']:+.1%}).")
        return out
    return ""


def reverse_rows(names, rev, prices, summ, as_of=None):
    """Table of the reverse stress test: each leg's price, the price after the move (fixed quantity: the move is
    the price change), the move, the leg's own worst 10-day move in the same direction and its P&L. `prices` maps
    name to the last price of the book."""
    rows = []
    col = f"Price on {as_of:%d %b %Y}" if as_of is not None else "Price"
    for k, r, p in zip(names, rev["r"], rev["pnl"]):
        s, p0 = (summ or {}).get(k), (prices or {}).get(k)
        w = ((f"{s['down']:+.1%} (ending {s['down_end']:%d %b %Y})" if r < 0 else
              f"{s['up']:+.1%} (ending {s['up_end']:%d %b %Y})") if s else "")
        rows.append({"Instrument": k, col: price_text(k, p0) if p0 is not None else "",
                     "After the move, about": price_text(k, p0 * (1 + r)) if p0 is not None else "",
                     "Move over 10 days": f"{r:+.1%}", "Worst 10-day move in the data, same direction": w,
                     "P&L (€m)": round(p / 1e6, 2)})
    return rows


def reverse_sentence(names, rev, prices=None, summ=None):
    """The reverse stress test in one or two sentences, led by the price level of the leg that loses most."""
    out = reverse_unreachable(names, rev, summ)
    if out:
        return out
    loss = rev["loss"]
    order = sorted(range(len(names)), key=lambda i: rev["pnl"][i])
    legs = [i for i in order if i == order[0] or abs(rev["r"][i]) >= 0.10]
    bits = []
    for i in legs:
        k, r, p0 = names[i], rev["r"][i], (prices or {}).get(names[i])
        bits.append(f"{k} from {price_text(k, p0)} to about {price_text(k, p0 * (1 + r))} ({pct(r)})"
                    if p0 is not None else f"{k} {r:+.1%}")
    out = (f"Reverse stress test: with fixed quantities, losing €{loss / 1e6:,.1f}m in 10 days takes "
           + ", with ".join(bits) + ".")
    over = beyond_history([names[i] for i in legs], [rev["r"][i] for i in legs], summ)
    if over:
        out += " " + " ".join(f"{k} goes beyond its worst 10-day {'fall' if r < 0 else 'rise'} in the data "
                              f"({w:+.1%}, ending {e:%d %b %Y})." for k, r, w, e in over)
    elif summ and all(names[i] in summ for i in legs):
        if len(legs) == 1:
            r, sm = rev["r"][legs[0]], summ[names[legs[0]]]
            out += (f" That is within its worst 10-day {'fall' if r < 0 else 'rise'} in the data "
                    f"({sm['down'] if r < 0 else sm['up']:+.1%}).")
        else:
            out += " Each of these is within its worst 10-day move in the data."
    if (np.asarray(rev["w"], float) >= 0).all():
        out += " The book is long only, so only falls can reach the 10-day loss limit: a rise is a gain."
    return out


def distance_contradicts(names, rev, summ):
    """True when a leg is beyond its own worst 10-day move while the Mahalanobis distance is below the 99th
    percentile of the joint moves in the data: the two then read in opposite ways (the distance is measured on
    sums of daily returns and is symmetric), so the page leaves the distance out."""
    return bool(beyond_history(names, rev["r"], summ)) and rev.get("d99") is not None and rev["d"] < rev["d99"]


def summary_lines(worst, n_left_out, loss_limit, placeholder, rev, names, dmax, dmax_end, summ=None, prices=None,
                  replay=None, proxy=None):
    """The lines of the stress-test summary. `worst` is the worst 10-day scenario, dict(name, type, horizon, pnl,
    days), or None; `replay` the worst replayed historical window, dict(name, pnl, days, cap), or None (`cap`:
    replay_cap's dict when the window rule's cap ends it). `n_left_out` the historical scenarios left out, as a list of
    their names (named on the page) or a count, `rev` is reverse_stress's dict for `names` or None, `summ` the
    ten_day_summary of each instrument (for beyond_history), `prices` the last price of each position (for the price
    levels of the reverse stress test). `proxy`: the text saying a position is priced by a proxy fund that the
    stress tests leave out; then no line sets a loss against the 10-day loss limit (2026-12 audit r/10 B1).

    Only a 10-day loss is compared with the 10-day loss limit (not with the 1-day VaR limit, 2026-12 audits r/15,
    r/31, r/36): a replayed window of another length is given as its own loss over its own days, with no share of
    the limit (r5: a 31-day loss read as a share of the 10-day limit). A `worst` that is not a 10-day scenario is
    treated as `replay`. With both a 10-day scenario and a reverse stress move, a last line says how the two fit
    together."""
    if worst is not None and (worst.get("type") == "historical" or worst.get("days", TEN_DAYS) != TEN_DAYS):
        replay, worst = replay or worst, None
    lines = [proxy] if proxy else []
    left = list(n_left_out) if isinstance(n_left_out, (list, tuple)) else None
    n_left = len(left) if left is not None else n_left_out
    left_txt = (f" {n_left} historical scenario{'s are' if n_left != 1 else ' is'} left out because a held position "
                "has no data in the window" + (f": {', '.join(left)}" if left else "") + ".") if n_left else ""
    if worst is not None:
        gap = -worst["pnl"] - loss_limit
        lines.append(f"Worst 10-day scenario: {worst['name']} ({worst['type']}), book P&L {eur_m(worst['pnl'])}"
                     + ("." if proxy else
                        f", {max(-worst['pnl'], 0) / loss_limit:.0%} of the 10-day loss limit (€{loss_limit / 1e6:,.1f}m"
                        + (", example values" if placeholder else "") + ")"
                        + (f", above it by €{gap / 1e6:,.2f}m." if gap > 0 else ".")))
    if replay is not None:
        cap = replay.get("cap")
        lines.append(f"Worst replayed window: {replay['name']}, book P&L {eur_m(replay['pnl'])} over "
                     f"{replay['days']} TTF trading days"
                     + (f", where the window rule's {SCENARIO_DAYS}-day cap ends it, not TTF's low" if cap else "")
                     + ". It is not compared with the 10-day loss limit, which is for 10 days." + left_txt)
    elif left_txt:
        lines.append(left_txt.strip())
    if rev is not None:
        lines.append(reverse_sentence(names, rev, prices, summ))
        if worst is not None and not proxy and not reverse_unreachable(names, rev) and summ:
            over = beyond_history(names, rev["r"], summ)
            above = -worst["pnl"] > loss_limit
            what = (" and ".join(f"a {k} {'fall' if r < 0 else 'rise'}" for k, r, _, _ in over)
                    + f" larger than any 10-day {'fall' if over and over[0][1] < 0 else 'move'} in the data"
                    if over else "")
            lines.append(
                ("So the 10-day loss limit is reached only with the scenario's combination of moves. Along the "
                 f"positions' usual co-movement it takes {what}." if above and over else
                 "Both agree: moves of a size the data has seen can reach the 10-day loss limit." if above else
                 f"Both agree: no 10-day scenario reaches the 10-day loss limit, and the reverse test needs {what}."
                 if over else
                 "The 10-day scenarios stay within the 10-day loss limit, but the reverse test reaches it with moves "
                 "the data has seen, combined in a way no scenario covers."))
    return lines


MIN_STRESS_ROWS = 200   # returns an instrument needs in the stress period before its covariance is used


def narratives(carbon_short, carbon_ok, held=None, positions=None):
    """The narrative scenario of the gas and carbon purchase book: TTF and carbon moving against the book together
    (falling, for a book that bought both), sized by the worst real 10-day window in which they did (`own`: the moves
    come from worst_joint_window, tagged [J]). Only when both legs are held and carbon is EU Carbon ETC (a proxy fund
    is not an allowance price). Each leg's own worst fall is a single-factor row already, and the two can come from
    different windows, so stacking them is only a bound (the row's `bound`)."""
    pos = positions or {}
    g, c = pos.get(BOOK_GAS, 0), pos.get(carbon_short, 0)
    if not (carbon_ok and g and c) or (held is not None and not {BOOK_GAS, carbon_short} <= set(held)):
        return []
    name = (f"{BOOK_GAS} and {carbon_short} " + ("fall" if g > 0 and c > 0 else "rise" if g < 0 and c < 0 else
                                                 "move against the book"))
    return [dict(name=name, own=True, core={BOOK_GAS: "down" if g > 0 else "up",
                                            carbon_short: "down" if c > 0 else "up"})]


def _own(shock):
    """(own worst fall, own worst rise) of a severity_shocks entry, or its shocks where it has no own moves."""
    return shock.get("own", (shock["down"][0], shock["up"][0]))


def _capped_moves(mv, core, shocks):
    """Conditional-mean moves cut to each instrument's own worst 10-day move in the same direction: name ->
    (move, tag), tag 'C', or 'W' where the cut applies."""
    out = {}
    for k, m in mv.items():
        if k in core:
            continue
        lo, hi = _own(shocks[k]) if k in shocks else (-np.inf, np.inf)
        out[k] = (lo, "W") if m < lo else (hi, "W") if m > hi else (m, "C")
    return out


def hypothetical_rows(shocks, stress_rets, positions, carbon_short, carbon_ok, recent_rets=None, joint=None):
    """Rows of the hypothetical-scenario table (spec 4.4 and 4.5). `shocks` from severity_shocks, `stress_rets` the
    euro daily returns of the stress period (all instruments, not NaN-aligned), `recent_rets` the same for the
    last 3 years, `positions` the euro notionals.

    Single-factor rows: one held instrument moves by its shock, the others by zero, only in the direction that loses
    (a long leg's fall, a short leg's rise): a gain row says nothing about what can hurt the book. Narrative rows: the core
    factors move by their shocks and every other held instrument by its conditional mean given them [C], with a
    daily covariance x 10 (zero mean), cut to the instrument's own worst 10-day move in the same direction. The
    conditional mean is computed with the stress period's covariance and with the last 3 years', and the row
    keeps the one worse for the book (`cov`: 'stress' or 'recent'): the stress period alone can give signs
    against common sense (in 2021-22 gas rose as carbon fell). A narrative whose instruments have fewer than
    MIN_STRESS_ROWS returns in the stress period is not computed, and left out when none of those is held. Each
    row: dict(name, type, moves = name -> (move, tag), pnl, missing, cov).

    The book's narrative ("TTF Natural Gas and EU Carbon ETC fall", narratives) moves its two core legs by one real window,
    `joint` (worst_joint_window: name -> move), tagged 'J'; its row also carries `bound`, the P&L with each core leg
    at its own worst move, a bound only, since those moves can come from different windows. Without `joint` the row
    is not computed."""
    held = [k for k, v in positions.items() if v]
    rows = []
    for k in held:
        if k not in shocks:
            continue
        for d in ("up", "down"):
            mv, tag = shocks[k][d]
            if positions[k] * mv >= 0:
                continue
            rows.append(dict(name=f"{k} {'rise' if d == 'up' else 'fall'}", type="single factor",
                             moves={k: (mv, tag)}, pnl=positions[k] * mv, missing=[], cov=None))
    for nar in narratives(carbon_short, carbon_ok, held, positions):
        needed = list(dict.fromkeys(list(nar["core"]) + held))
        short_cols = [k for k in needed if k not in stress_rets or stress_rets[k].notna().sum() < MIN_STRESS_ROWS
                      or k not in shocks and k in nar["core"]]
        if short_cols:
            # A row for a scenario that moves only instruments not held, and cannot be computed, says nothing.
            if any(k in held for k in short_cols):
                rows.append(dict(name=nar["name"], type="narrative", moves={}, pnl=None, missing=short_cols,
                                 cov=None))
            continue
        stacked = None
        if nar.get("own"):
            if not joint or any(k not in joint for k in nar["core"]):
                continue
            core = {k: float(joint[k]) for k in nar["core"]}
            core_tags = {k: "J" for k in core}
            stacked = {k: _own(shocks[k])[0 if d == "down" else 1] for k, d in nar["core"].items()}
        else:
            core = {k: shocks[k][d][0] for k, d in nar["core"].items()}
            core_tags = {k: shocks[k][d][1] for k, d in nar["core"].items()}
        best = None
        for label, rets in (("stress", stress_rets), ("recent", recent_rets)):
            if rets is None or any(k not in rets for k in needed):
                continue
            blk = rets[needed].dropna()
            if label == "recent" and len(blk) < MIN_STRESS_ROWS:
                continue
            cov10 = blk.cov().values * TEN_DAYS
            mv = conditional_moves(cov10, needed, core)
            moves = {k: (core[k], core_tags[k]) for k in core}
            moves.update(_capped_moves(mv, core, shocks))
            pnl = sum(positions[k] * moves[k][0] for k in held)
            if best is None or pnl < best["pnl"]:
                best = dict(name=nar["name"], type="narrative", moves=moves, pnl=pnl, missing=[], cov=label)
                if stacked is not None:
                    sm = dict(_capped_moves(conditional_moves(cov10, needed, stacked), stacked, shocks),
                              **{k: (v, "W") for k, v in stacked.items()})
                    best["bound"] = sum(positions[k] * sm[k][0] for k in held)
        rows.append(best)
    return rows
