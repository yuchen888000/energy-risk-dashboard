"""Power and EUA data for the Power page.

- German/Luxembourg day-ahead prices from the ENTSO-E Transparency Platform (document
  A44), kept at their original resolution (hourly, 15-minute since 1 Oct 2025) so the
  page can compute baseload, peak and hour-by-hour spreads. ENTSO-E publishes two price
  series for DE-LU: sequence 1 is the 12:00 Single Day-Ahead Coupling auction (the German
  day-ahead price), sequence 2 is EXAA's separate 10:15 auction. Only sequence 1 is used.
  If ENTSO-E cannot be reached, or no API token is configured, the same prices are taken
  from the Energy-Charts API (Fraunhofer ISE, data from Bundesnetzagentur / SMARD).
- EUA prices in €/t from EEX's yearly primary-auction reports.

Energy-Charts rate-limits (HTTP 429), so power requests are spaced out and retried
with backoff. Completed past years never change and are cached for 30 days; only
the current year is refetched every hour. EEX fetches are cached for an hour. A failed
year is not requested again for RETRY_AFTER seconds.
Loaders return what they could get plus a list of problems, so the page can warn
instead of failing.
"""
import datetime as dt
import io
import os
import re
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import streamlit as st

_HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36'}
POWER_URL = "https://api.energy-charts.info/price"
PUBLIC_POWER_URL = "https://api.energy-charts.info/public_power"
ENTSOE_URL = "https://web-api.tp.entsoe.eu/api"
ENTSOE_DE_LU = "10Y1001A1001A82H"      # EIC code of the DE-LU bidding zone
_ENTSOE_NS = {"n": "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"}
_RESOLUTION = {"PT15M": "15min", "PT30M": "30min", "PT60M": "60min"}
EEX_URL = ("https://public.eex-group.com/eex/eua-auction-report/"
           "emission-spot-primary-market-auction-report-{year}-data.xlsx")
FIRST_YEAR = 2020

_MIN_GAP = 1.5           # seconds between Energy-Charts requests
_RETRIES = 4             # retries after a 429, waiting 2, 4, 8, 16 s (or Retry-After)
_TIMEOUT_RETRIES = 2     # retries after a timeout or dropped connection
_MAX_WAIT = 30
_last_request = 0.0


def _get_power(params, url=POWER_URL):
    """GET an Energy-Charts endpoint, spacing requests and backing off on 429 and timeouts."""
    global _last_request
    for attempt in range(_RETRIES + 1):
        gap = _MIN_GAP - (time.monotonic() - _last_request)
        if gap > 0:
            time.sleep(gap)
        try:
            r = requests.get(url, params=params, headers=_HEADERS, timeout=60)
        except (requests.Timeout, requests.ConnectionError):
            # A slow or dropped response is retried up to twice (so a page load waits at most a
            # few minutes), then the year is reported as missing, as before.
            _last_request = time.monotonic()
            if attempt >= _TIMEOUT_RETRIES:
                raise
            time.sleep(min(2 ** (attempt + 1), _MAX_WAIT))
            continue
        _last_request = time.monotonic()
        if r.status_code != 429 or attempt == _RETRIES:
            break
        try:
            wait = float(r.headers.get("Retry-After", ""))
        except ValueError:
            wait = 2 ** (attempt + 1)
        time.sleep(min(max(wait, 1), _MAX_WAIT))
    if r.status_code == 429:
        raise RuntimeError(f"Energy-Charts rate limit (HTTP 429), still refused after {_RETRIES} retries")
    r.raise_for_status()
    return r.json()


def plain_error(e, secret=None):
    """A failed request in words fit for the page: the HTTP status or the kind of failure, never a URL or its query
    string. requests puts the full URL in its messages ("503 Server Error ... for url: ...?securityToken=..."), and the
    ENTSO-E URL carries the API token, so the message text itself is never shown (audit r2/48 A1)."""
    if isinstance(e, requests.HTTPError) and e.response is not None:
        text = f"HTTP {e.response.status_code}"
    elif isinstance(e, requests.Timeout):
        text = "no answer in time"
    elif isinstance(e, requests.ConnectionError):
        text = "connection failed"
    else:
        text = str(e)
    if secret:
        text = text.replace(secret, "***")
    text = re.sub(r"\S*://\S*", "", text)          # any URL
    text = re.sub(r"\S*\?\S*=\S*", "", text)       # any leftover query string
    return re.sub(r"\s+", " ", text).strip(" :;,") or type(e).__name__


def _berlin_today():
    return pd.Timestamp.now(tz="Europe/Berlin").date()


def _fetch_energy_charts_year(year, bzn):
    """Day-ahead prices (€/MWh) for one calendar year from Energy-Charts, as (Series, source).

    The Series is indexed by the start of each delivery period in Berlin time: hourly,
    or 15-minute since the day-ahead market moved to 15-minute products on 1 Oct 2025.
    The request brackets the year by one day on each side, then keeps the Berlin
    calendar days of `year`, so no period is lost to UTC/CET boundaries.
    """
    params = {"bzn": bzn, "start": f"{year - 1}-12-31", "end": f"{year + 1}-01-01"}
    js = _get_power(params)
    prices = js.get("price", js.get("data"))
    if not js.get("unix_seconds") or prices is None:
        raise ValueError(f"unexpected response fields: {sorted(js)}")
    s = pd.Series(pd.to_numeric(pd.Series(prices), errors="coerce").values,
                  index=pd.to_datetime(js["unix_seconds"], unit="s", utc=True).tz_convert("Europe/Berlin"))
    s = s[s.index.year == year].dropna()
    s = s[~s.index.duplicated()].sort_index()
    if s.empty:
        raise ValueError("no prices returned")
    licence = js.get("license_info", "")
    return s, f"Energy-Charts API (Fraunhofer ISE). {licence}".strip()


def _entsoe_token():
    """The ENTSO-E API token from Streamlit secrets or the environment, or None."""
    try:
        token = st.secrets.get("ENTSOE_TOKEN")
    except Exception:          # no secrets file at all
        token = None
    return token or os.environ.get("ENTSOE_TOKEN") or None


def _parse_entsoe_a44(xml_bytes):
    """Sequence-1 day-ahead prices from an ENTSO-E A44 document, indexed in UTC.

    Each TimeSeries carries a classification sequence: 1 is the SDAC auction, 2 is EXAA's
    10:15 auction (both published for DE-LU). A series without a sequence tag is taken as
    the only one. Curve type A03 omits a point when the price repeats the previous one, so
    missing positions are filled forward within each period.
    """
    root = ET.fromstring(xml_bytes)
    if not root.tag.endswith("Publication_MarketDocument"):
        reason = root.find(".//{*}Reason/{*}text")
        raise ValueError(reason.text if reason is not None else f"unexpected document {root.tag}")
    parts = []
    for ts in root.findall("n:TimeSeries", _ENTSOE_NS):
        seq = ts.find("n:classificationSequence_AttributeInstanceComponent.position", _ENTSOE_NS)
        if seq is not None and seq.text.strip() != "1":
            continue
        for period in ts.findall("n:Period", _ENTSOE_NS):
            res = period.find("n:resolution", _ENTSOE_NS).text.strip()
            if res not in _RESOLUTION:
                raise ValueError(f"unexpected resolution {res}")
            start = pd.Timestamp(period.find("n:timeInterval/n:start", _ENTSOE_NS).text)
            end = pd.Timestamp(period.find("n:timeInterval/n:end", _ENTSOE_NS).text)
            idx = pd.date_range(start, end, freq=_RESOLUTION[res], inclusive="left")
            values = pd.Series(float("nan"), index=range(1, len(idx) + 1))
            for pt in period.findall("n:Point", _ENTSOE_NS):
                values[int(pt.find("n:position", _ENTSOE_NS).text)] = float(
                    pt.find("n:price.amount", _ENTSOE_NS).text)
            parts.append(pd.Series(values.ffill().values, index=idx))
    if not parts:
        raise ValueError("no sequence-1 price series in the response")
    return pd.concat(parts).sort_index()


def _fetch_entsoe_year(year, token):
    """Day-ahead prices (€/MWh) for one Berlin calendar year from ENTSO-E, as (Series, source)."""
    # 23:00 UTC on 31 Dec is midnight in Berlin (CET, UTC+1), so this covers the Berlin year.
    params = {"securityToken": token, "documentType": "A44",
              "in_Domain": ENTSOE_DE_LU, "out_Domain": ENTSOE_DE_LU,
              "periodStart": f"{year - 1}12312300", "periodEnd": f"{year}12312300"}
    r = requests.get(ENTSOE_URL, params=params, headers=_HEADERS, timeout=120)
    if r.status_code == 401:
        raise RuntimeError("ENTSO-E rejected the API token (HTTP 401)")
    r.raise_for_status()
    s = _parse_entsoe_a44(r.content).tz_convert("Europe/Berlin")
    s = s[s.index.year == year].dropna()
    s = s[~s.index.duplicated()].sort_index()
    if s.empty:
        raise ValueError("no prices returned")
    return s, "ENTSO-E Transparency Platform, day-ahead prices (SDAC, sequence 1)"


def _fetch_power_year(year, bzn):
    """One year of DE-LU prices: ENTSO-E first, Energy-Charts if that fails.

    Returns (Series, source text, note). The note says why the fallback was used, or is empty.
    """
    token = _entsoe_token()
    note = ""
    if token and bzn == "DE-LU":
        try:
            s, source = _fetch_entsoe_year(year, token)
            return s, source, note
        except Exception as e:
            note = f"ENTSO-E unavailable ({plain_error(e, token)}); Energy-Charts used instead"
    else:
        note = "ENTSO-E not used in this deployment"
    s, source = _fetch_energy_charts_year(year, bzn)
    return s, source, note


# Errors are not cached, so a year that failed is retried on the next run.
# `version` is part of the cache key: bump it when the returned data changes shape, so
# an old cached result is never reused.
_CACHE_VERSION = 3


@st.cache_data(ttl=dt.timedelta(days=30), show_spinner=False)
def _fetch_past_year(year, bzn, version):
    return _fetch_power_year(year, bzn)


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_current_year(year, bzn, version):
    return _fetch_power_year(year, bzn)


def fetch_power_year(year, bzn="DE-LU"):
    """One year of day-ahead prices: long cache for completed years, hourly for the current one. A failure is
    raised again without a request for RETRY_AFTER seconds."""
    e = _recent_failure(("power", year, bzn))
    if e is not None:
        raise e
    this_year = pd.Timestamp.now(tz="Europe/Berlin").year
    try:
        return (_fetch_past_year if year < this_year else _fetch_current_year)(year, bzn, _CACHE_VERSION)
    except Exception as e:
        _failed[("power", year, bzn)] = (time.time(), e)
        raise


def load_power(start, end, today=None):
    """DE-LU day-ahead prices per delivery period between start and end (Berlin dates).

    Returns (prices, sources, errors). `sources` maps each loaded year to its source text
    (and the reason if Energy-Charts replaced ENTSO-E). A year that still fails after
    retries is reported in the error list, in plain words (plain_error); the years that
    loaded are returned. A year after today's Berlin year has no prices yet: on 31 Dec the
    range reaches into it (tomorrow's prices), and its failure is not reported (audit r2/41 #1).
    """
    this_year = (today or _berlin_today()).year
    parts, errors, sources = [], [], {}
    for year in range(max(start.year, FIRST_YEAR), end.year + 1):
        try:
            prices, source, note = fetch_power_year(year)
            parts.append(prices)
            sources[year] = f"{source} ({note})" if note else source
        except Exception as e:
            if year <= this_year:
                errors.append(f"{year}: {plain_error(e)}")
    if not parts:
        return pd.Series(dtype=float), sources, errors
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    days = s.index.tz_localize(None).normalize()   # Berlin calendar day
    return s[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))], sources, errors


PEAK_START, PEAK_END = 8, 20   # peak block: Monday to Friday, 08:00 to 20:00 Berlin time


def period_hours(prices):
    """Length of each delivery period in hours (1 before 1 Oct 2025, 0.25 after)."""
    idx = prices.index.to_series()
    step = (idx.shift(-1) - idx).dt.total_seconds() / 3600
    # The last period of each gap (end of data, missing hours) takes the previous length.
    step = step.where((step > 0) & (step <= 1)).ffill().bfill()
    return step.fillna(1.0)


def is_peak(index):
    """True for delivery periods in the peak block (weekdays, 08:00 to 20:00)."""
    return (index.dayofweek < 5) & (index.hour >= PEAK_START) & (index.hour < PEAK_END)


def daily_base_peak(prices):
    """Per Berlin calendar day: baseload (all periods) and peak (weekday 08:00 to 20:00) averages.

    Both are time-weighted, so hourly and 15-minute days are treated alike. Peak is
    missing on weekends.
    """
    h = period_hours(prices)
    day = prices.index.tz_localize(None).normalize()   # Berlin calendar day
    w = prices * h
    base = w.groupby(day).sum() / h.groupby(day).sum()
    pk = is_peak(prices.index)
    peak = w[pk].groupby(day[pk]).sum() / h[pk].groupby(day[pk]).sum()
    out = pd.DataFrame({"Base": base, "Peak": peak})
    out.index = pd.to_datetime(out.index)
    return out


def flexible_run(prices, cost_per_day):
    """A plant that runs only in the periods where the power price is above its cost.

    `cost_per_day` is the fuel plus carbon cost in €/MWh of power for each day (index:
    dates). Returns, per day, the hours it would run, its average clean spark spread
    over those hours (€/MWh), and how many separate times it would start up that day.
    Days with no profitable period get 0 hours and no spread.
    """
    day = prices.index.tz_localize(None).normalize()   # Berlin calendar day
    cost = pd.Series(cost_per_day.reindex(day).values, index=prices.index)
    keep = cost.notna()
    prices, cost, day = prices[keep], cost[keep], day[keep.values]
    h = period_hours(prices)
    spread = prices - cost
    run = spread > 0
    hours = h.where(run, 0.0).groupby(day).sum()
    margin = (spread * h).where(run, 0.0).groupby(day).sum()   # €/MW for the day
    # A start is a period where the plant runs and was off in the period before. The period
    # before 00:00 is the last one of the previous day if that day is in the data (contiguous);
    # after a gap (e.g. Monday after a weekend left out) the plant counts as off.
    idx = prices.index.to_series()
    contiguous = (idx - idx.shift(1)) <= pd.Timedelta(hours=1)
    was_on = (run.shift(1, fill_value=False).astype(bool) & contiguous.values)
    starts = (run & ~was_on).groupby(day).sum()
    out = pd.DataFrame({"Run hours": hours, "Run spread": margin / hours.where(hours > 0),
                        "Starts": starts})
    out.index = pd.to_datetime(out.index)
    return out


# A source that failed is left alone for RETRY_AFTER seconds, so a hanging EEX or Energy-Charts cannot hold every
# rerun of a page (the Risk page now fetches both to size its book; 2026-12 audit r/10 C4). st.cache_data does not
# keep errors, so the failure is remembered here, as watch_data does.
RETRY_AFTER = 300
_failed = {}   # (source, year) -> (time of the failure, the exception)


def _recent_failure(key):
    f = _failed.get(key)
    return f[1] if f is not None and time.time() - f[0] < RETRY_AFTER else None


def fetch_eex_year(year):
    """EUA primary-auction clearing prices (€/tCO2) for one year, one value per auction day. A failure is raised
    again without a request for RETRY_AFTER seconds."""
    e = _recent_failure(("eex", year))
    if e is not None:
        raise e
    try:
        return _fetch_eex_year(year)
    except Exception as e:
        _failed[("eex", year)] = (time.time(), e)
        raise


EEX_TIMEOUT = (10, 30)   # seconds to connect, then to read: the file is under 1 MB


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_eex_year(year):
    # EEX sometimes drops the connection mid-download (3 Dec 2026, the 2023 file: "Connection reset by peer"):
    # one more try before the page reports the year as missing.
    for _try in range(2):
        try:
            r = requests.get(EEX_URL.format(year=year), headers=_HEADERS, timeout=EEX_TIMEOUT)
            r.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout):
            if _try == 1:
                raise
            time.sleep(2)
    raw = pd.read_excel(io.BytesIO(r.content), header=None, engine="openpyxl")

    # The report opens with title rows; the header row has a "Date" cell and an "Auction Price" cell.
    header_row = None
    for i in range(min(len(raw), 30)):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
        if "date" in cells and any("auction price" in c for c in cells):
            header_row = i
            break
    if header_row is None:
        raise ValueError("header row with 'Date' and 'Auction Price' not found")

    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_row]]
    date_col = next(c for c in df.columns if c.lower() == "date")
    price_col = next(c for c in df.columns if "auction price" in c.lower())

    # Keep general EUA auctions (contract code T3PA). Aviation allowances (EUAA, code EAA3)
    # are auctioned separately and clear at different prices, so they are dropped, whichever
    # of the two names the file uses.
    contract_col = next((c for c in df.columns if c.lower() == "contract"), None)
    if contract_col is not None:
        contracts = df[contract_col].astype(str).str.strip().str.upper()
        df = df[~(contracts.str.contains("EAA", regex=False) | contracts.str.contains("EUAA", regex=False))]

    dates = pd.to_datetime(df[date_col], format="mixed", dayfirst=True, errors="coerce")
    prices = pd.to_numeric(df[price_col], errors="coerce")
    s = pd.Series(prices.values, index=dates.values).dropna()
    s = s[s.index.notna()]
    if s.empty:
        raise ValueError("no auction prices parsed")
    # Guard in case two general auctions ever clear on the same day: average them.
    return s.groupby(level=0).mean()


# EEX's year-end auction pause, from the EEX auction calendars: (last auction of the year, first of the next).
# 2026: last auction Mon 14 Dec 2026 (EEX Auction Calendar 24.11.2026, page 10: no auction from 15 Dec 2026 to
# 1 Jan 2027); first 2027 auction Thu 7 Jan 2027 (EEX ETS1 Auction Calendar 2027, 30.9.2026, pages 2 and 12; the
# German auctions start on Fri 8 Jan). Both opened 20 Dec 2026. Earlier pauses come from the auction data itself.
# Add next year's pair each December: without it the page carries the December price for two weeks only.
# 2025: last auction Mon 15 Dec 2025, first 2026 auction Wed 7 Jan 2026 (EEX's 2025 and 2026 auction reports).
EEX_YEAR_END_PAUSE = {2025: (dt.date(2025, 12, 15), dt.date(2026, 1, 7)),
                      2026: (dt.date(2026, 12, 14), dt.date(2027, 1, 7))}


def _first_auction(year):
    """The first EEX auction of `year`, if the pause table has it."""
    pause = EEX_YEAR_END_PAUSE.get(year - 1)
    return pause[1] if pause else None


def load_eua_auctions(start, end, today=None):
    """Daily EUA auction prices between start and end, fetched year by year.

    EEX publishes a year's report only once that year's auctions have started, so from 1 Jan to its first auction
    the current year's file is missing (HTTP 404, 20 Dec 2026 for 2027). That is not reported as an error, nor is
    a year after today's (audit r2/41 #2, r2/46). A 404 a week after the first auction is reported, in plain words.
    The current year's missing file is listed as (year, first auction) in the result's attrs["pending"].
    """
    today = today or _berlin_today()
    parts, errors, pending = [], [], []
    for year in range(max(start.year, FIRST_YEAR), end.year + 1):
        try:
            parts.append(fetch_eex_year(year))
        except Exception as e:
            first = _first_auction(year) or dt.date(year, 1, 15)
            not_yet = (year > today.year or
                       (year == today.year and isinstance(e, requests.HTTPError) and e.response is not None
                        and e.response.status_code == 404 and today < first + dt.timedelta(days=7)))
            if not_yet and year == today.year:
                pending.append((year, first))   # the page says why its data stop (attrs["pending"])
            if not not_yet:
                is_404 = isinstance(e, requests.HTTPError) and e.response is not None and e.response.status_code == 404
                # Two months after the year's first auction a 404 means the report file could not be found, not that
                # it is not out yet (audit r5/33 #1: "has not published its 2026 report" on 21 Dec 2026).
                late = year < today.year or today >= first + dt.timedelta(days=60)
                errors.append(f"{year}: " + (("EEX's report file was not found (HTTP 404)" if late else
                                              f"EEX has not published its {year} report") if is_404 else plain_error(e)))
    if not parts:
        return pd.Series(dtype=float), errors
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    out = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))].copy()
    out.attrs["pending"] = pending
    return out, errors


def year_end_pause(auctions, last):
    """(last, resume) if `last` is the last EEX auction before a year-end pause, else None.

    The pause runs from the last December auction to the first January auction: from the data when the January
    auction is in it, otherwise from EEX_YEAR_END_PAUSE (the published calendar)."""
    last = pd.Timestamp(last).normalize()
    if last.month != 12:
        return None
    later = auctions.index[auctions.index > last]
    if len(later):
        nxt = pd.Timestamp(later[0]).normalize()
        return (last, nxt) if (nxt.year == last.year + 1 and nxt.month == 1) else None
    pause = EEX_YEAR_END_PAUSE.get(last.year)
    if pause and pd.Timestamp(pause[0]) == last:
        return last, pd.Timestamp(pause[1])
    return None


# ─── The plant's delivery days: prices, costs and the flexible plant's run (the Power page's frame and the volume of
# the plant's hedge, common.plant_hedge, both come from here) ───
TTF_MAX_AGE = 5    # calendar days: a TTF settlement older than this is not used
EUA_MAX_AGE = 14   # calendar days: an auction price is carried forward at most two weeks


def last_before(series, days, max_age_days):
    """For each day, the last value of `series` dated strictly before it, and that value's date.

    Values older than `max_age_days` calendar days are not used (left missing)."""
    s = series.dropna().sort_index()
    pos = s.index.searchsorted(days, side="left") - 1
    ok = pos >= 0
    vals = pd.Series(float("nan"), index=days)
    dates = pd.Series(pd.NaT, index=days, dtype="datetime64[ns]")
    vals[ok] = s.values[pos[ok]]
    dates[ok] = s.index[pos[ok]]
    too_old = (days.to_series() - dates) > pd.Timedelta(days=max_age_days)
    return vals.mask(too_old), dates.mask(too_old)


def eua_for(eua, days, max_age=EUA_MAX_AGE):
    """For each delivery day, the last EUA auction before it and its date: at most two weeks old, except over EEX's
    year-end pause, when the last December auction is carried to the first one in January (year_end_pause).
    With the two-week rule alone, delivery days from 29 Dec to 7 Jan had no carbon price, so the page left them out
    and its headline stopped at 28 Dec (audit r/13 #1, r/14 #9, r/30 #5)."""
    vals, dates = last_before(eua, days, 366)
    pause_end = pd.Series(pd.NaT, index=days, dtype="datetime64[ns]")
    for d in dates[dates.dt.month == 12].unique():
        yp = year_end_pause(eua, d)
        if yp:
            pause_end[dates == d] = yp[1]
    on_days = days.to_series()
    ok = ((on_days - dates) <= pd.Timedelta(days=max_age)) | (on_days <= pause_end)
    return vals.where(ok), dates.where(ok)


def plant_days(prices, ttf, eua, efficiency, ef, ttf_max_age=TTF_MAX_AGE, eua_max_age=EUA_MAX_AGE):
    """Per delivery business day with power, TTF and EUA prices: the peak and baseload price, TTF and EUA matched to
    the day (and their dates), the fuel and carbon cost per MWh of power at `efficiency` (`ef` tCO2 per MWh of
    gas), and the flexible plant's run (flexible_run: hours above cost, spread in them, starts). Returns (frame,
    cost per day); an empty frame when no day has all three prices."""
    daily = daily_base_peak(prices)
    days = daily.index[daily.index.dayofweek < 5]
    df = pd.DataFrame(index=days)
    df["Power peak"] = daily["Peak"].reindex(days)
    df["Power base"] = daily["Base"].reindex(days)
    df["TTF"], df["TTF date"] = last_before(ttf, days, ttf_max_age)
    df["EUA"], df["EUA date"] = eua_for(eua, days, eua_max_age)
    df = df.dropna(subset=["Power peak", "Power base", "TTF", "EUA"])
    if df.empty:
        return df, pd.Series(dtype=float)
    df["Fuel cost"] = df["TTF"] / efficiency
    df["Carbon cost"] = ef / efficiency * df["EUA"]
    cost = df["Fuel cost"] + df["Carbon cost"]
    flex = flexible_run(prices, cost)
    for c in ("Run hours", "Run spread", "Starts"):
        df[c] = flex[c].reindex(df.index)
    return df, cost


# ─── Generation (Energy-Charts public_power, public net generation) ───
GEN_TYPES = {"Fossil gas": "gas", "Fossil brown coal / lignite": "lignite", "Fossil hard coal": "hard coal",
             "Fossil oil": "oil"}
# Rows of the response that are not generation: their sum with the others would not be public net generation. With
# these left out, the shares match Energy-Charts' own (1 Jan to 16 Dec 2026: lignite 15.2%, hard coal 6.6%, gas 13.3%,
# oil 0.6%, the figures of the 16 Dec 2026 audit; checked 20 Dec 2026).
_NOT_GENERATION = {"Hydro pumped storage consumption", "Cross border electricity trading", "Load", "Residual load",
                   "Renewable share of load", "Renewable share of generation"}
# Wind output, onshore plus offshore (Energy-Charts names, checked 21 Dec 2026), for the drivers of the spread's moves.
WIND_TYPES = ("Wind onshore", "Wind offshore")
_GEN_VERSION = 3   # cache key: version 1 cached the gas series alone, version 2 had no wind column


def _fetch_generation_year(year):
    """German public net generation (MW) per period for one Berlin year: gas, lignite, hard coal, oil and the total."""
    params = {"country": "de", "start": f"{year - 1}-12-31", "end": f"{year + 1}-01-01"}
    js = _get_power(params, url=PUBLIC_POWER_URL)
    types = {t.get("name"): t.get("data") for t in js.get("production_types", [])}
    if not js.get("unix_seconds") or "Fossil gas" not in types:
        raise ValueError("no 'Fossil gas' series in the response")
    idx = pd.to_datetime(js["unix_seconds"], unit="s", utc=True).tz_convert("Europe/Berlin")
    raw = pd.DataFrame({k: pd.to_numeric(pd.Series(v), errors="coerce").values for k, v in types.items()
                        if k not in _NOT_GENERATION and v is not None}, index=idx)
    out = raw[[k for k in GEN_TYPES if k in raw]].rename(columns=GEN_TYPES)
    _w = [k for k in WIND_TYPES if k in raw]
    out["wind"] = raw[_w].sum(axis=1, min_count=1) if _w else float("nan")
    out["total"] = raw.sum(axis=1, min_count=1)
    out = out[out.index.year == year].dropna(subset=["gas"])
    out = out[~out.index.duplicated()].sort_index()
    if out.empty:
        raise ValueError("no generation data returned")
    return out


@st.cache_data(ttl=dt.timedelta(days=30), show_spinner=False)
def _gen_past_year(year, version):
    return _fetch_generation_year(year)


@st.cache_data(ttl=3600, show_spinner=False)
def _gen_current_year(year, version):
    return _fetch_generation_year(year)


def load_generation(start, end, today=None):
    """German public net generation per period between start and end (Berlin dates), with errors (plain words).
    Columns: gas, lignite, hard coal, oil (MW) and total (all generation types, MW)."""
    this_year = (today or _berlin_today()).year
    parts, errors = [], []
    for year in range(max(start.year, FIRST_YEAR), end.year + 1):
        try:
            f = _gen_past_year if year < this_year else _gen_current_year
            parts.append(f(year, _GEN_VERSION))
        except Exception as e:
            if year <= this_year:
                errors.append(f"{year}: {plain_error(e)}")
    if not parts:
        return pd.DataFrame(columns=[*GEN_TYPES.values(), "wind", "total"], dtype=float), errors
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    days = s.index.tz_localize(None).normalize()
    return s[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))], errors


def load_gas_generation(start, end, today=None):
    """German gas-fired generation per period between start and end (Berlin dates), with errors."""
    gen, errors = load_generation(start, end, today)
    return gen["gas"].dropna(), errors


def _complete_days(index, have):
    """Berlin days of `index` with at least 98% of their quarter-hours in `have` (a day has 92, 96 or 100)."""
    day = index.tz_localize(None).normalize()
    n = pd.Series(have, index=index).groupby(day).sum()
    days = pd.DatetimeIndex(n.index)
    expected = pd.Series([(pd.Timestamp(d + pd.Timedelta(days=1), tz="Europe/Berlin")
                           - pd.Timestamp(d, tz="Europe/Berlin")) / pd.Timedelta(minutes=15) for d in days],
                         index=n.index)
    return n.index[n >= 0.98 * expected]


def generation_shares(gen, window_days=30):
    """Shares of public net generation over the last `window_days` calendar days that end with the last complete
    day of data (today's generation comes with a lag). Returns (shares by type, first day, last day), or None."""
    if gen.empty:
        return None
    ok = gen[["gas", "total"]].notna().all(axis=1) & (gen["total"] > 0)
    full = _complete_days(gen.index, ok.values)
    if not len(full):
        return None
    last = pd.Timestamp(full[-1])
    first = last - pd.Timedelta(days=window_days - 1)
    day = gen.index.tz_localize(None).normalize()
    w = gen[(day >= first) & (day <= last) & ok.values]
    shares = {k: w[k].sum() / w["total"].sum() for k in GEN_TYPES.values() if k in w}
    return shares, first, last


def peak_wind(gen):
    """Average German wind output (onshore plus offshore, GW) over the peak block (weekdays 08:00 to 20:00) of each
    Berlin day with complete wind data; empty without a wind column."""
    if gen.empty or "wind" not in gen:
        return pd.Series(dtype=float)
    w = gen["wind"]
    ok = w.notna()
    full = set(_complete_days(gen.index, ok.values))
    pk = is_peak(gen.index) & ok.values
    day = gen.index.tz_localize(None).normalize()
    out = (w[pk].groupby(day[pk]).mean() / 1000.0)
    out = out[out.index.isin(full)]
    out.index = pd.to_datetime(out.index)
    return out


def gas_weighted_price(prices, gas_mw):
    """Per Berlin day, the day-ahead price weighted by German gas-fired output.

    This is the gas-output-weighted day-ahead price (a capture price) of public-supply gas
    plants; it is not what plants actually sold at, since most output is hedged ahead.
    Generation is reported per 15 minutes; before 1 Oct 2025 the price is hourly, so each
    hourly price applies to its four quarter-hours.
    """
    if prices.empty or gas_mw.empty:
        return pd.Series(dtype=float)
    price_at_gen = prices.sort_index().reindex(gas_mw.index, method="ffill", limit=3)
    ok = price_at_gen.notna() & gas_mw.notna() & (gas_mw > 0)
    day = gas_mw.index.tz_localize(None).normalize()
    num = (price_at_gen * gas_mw).where(ok, 0.0).groupby(day).sum()
    den = gas_mw.where(ok, 0.0).groupby(day).sum()
    # Only complete days: today's generation is published with a lag, and a part day would
    # miss the evening peak. A Berlin day has 92, 96 or 100 quarter-hours (clock changes).
    complete = pd.Series(den.index.isin(_complete_days(gas_mw.index, ok.values)), index=den.index)
    out = (num / den.where(den > 0))[complete]
    out.index = pd.to_datetime(out.index)
    return out.dropna()
