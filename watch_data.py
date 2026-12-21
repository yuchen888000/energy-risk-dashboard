"""The automatic numbers of the "To watch" lines (common.watch_line): EIA's weekly US stocks for WTI and diesel, and
GIE AGSI+ EU gas storage for TTF. Each fetch is cached for a few hours and never raises: on any failure it returns
None and the page falls back to the dated manual line, then to the calendar line (common.watch_line).

EIA: the weekly series pages on eia.gov (dnav LeafHandler), which need no key: WCESTUS1 (US commercial crude stocks,
excluding the SPR) and WDISTUS1 (US distillate stocks), in thousand barrels, with EIA's "Release Date" on the page.
The EIA API v2 needs a key and is not used. Checked from this machine on 21 Dec 2026: both pages answer with the full
weekly history (last week 11 Dec 2026, release 16 Dec, next release 23 Dec); the CSV tables on ir.eia.gov answered
403 ("outside of a release window"), and eia.gov answered 403 to a browser User-Agent without browser headers, so
requests' own User-Agent is sent.

GIE AGSI+: https://agsi.gie.eu/api?type=eu with the key in the "x-key" header (GIE API User Manual v013 of 06 Mar 2025,
www.gie.eu/transparency-platform/GIE_API_documentation_v013.pdf, the version agsi.gie.eu links to on 21 Dec 2026:
section 6.4 for the call and the header, section 2.3 for the AGSI fields gasDayStart, full and status). Without a key
the API answers {"error": "access denied", "message": "Invalid or missing API key", "data": []}. The key is read from
st.secrets["AGSI_API_KEY"] and is never shown or logged."""
import datetime as dt
import re
import time

import pandas as pd
import requests
import streamlit as st

EIA_LEAF_URL = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s={sid}&f=W"
# Ticker -> (EIA series, the stocks' name on the page).
EIA_SERIES = {"CL=F": ("WCESTUS1", "commercial crude"), "HO=F": ("WDISTUS1", "distillate")}
AGSI_URL = "https://agsi.gie.eu/api"
CACHE_TTL = 3 * 3600          # seconds a good answer is kept
RETRY_AFTER = 600             # seconds a failed source is left alone, so a down source does not slow every page
TIMEOUT = 8
_failed = {}                  # source -> time of its last failure


# ─── EIA weekly stocks ───
def parse_eia_leaf(html):
    """(weekly values in thousand barrels as a date-indexed Series, release date or None) from an EIA dnav weekly
    series page: rows 'YYYY-Mon' with up to five (MM/DD end date, value) pairs, and 'Release Date: MM/DD/YYYY'.
    Cells without a number ('-', 'NA', 'W') are skipped. Raises ValueError when no value is found."""
    vals = {}
    for year, rest in re.findall(r"<td class='B6'>(?:&nbsp;|\s)*(\d{4})-\w{3}\s*</td>(.*?)</tr>", html, re.S):
        for day, value in re.findall(r"<td class='B5'>([^<]*)</td>\s*<td class='B3'>([^<]*)</td>", rest):
            day = day.replace("&nbsp;", "").strip()
            value = value.replace("&nbsp;", "").replace(",", "").strip()
            if not re.fullmatch(r"\d\d/\d\d", day) or not re.fullmatch(r"-?\d+(\.\d+)?", value):
                continue
            mm, dd = map(int, day.split("/"))
            vals[dt.date(int(year), mm, dd)] = float(value)
    if not vals:
        raise ValueError("no weekly values on the EIA page")
    m = re.search(r"(?<!Next )Release Date:\s*(\d\d)/(\d\d)/(\d{4})", html)
    release = dt.date(int(m.group(3)), int(m.group(1)), int(m.group(2))) if m else None
    return pd.Series(vals).sort_index(), release


# EIA's five-year average for week i: the weeks i-52, i-104, i-157, i-209 and i-261 of the weekly series (Weekly
# Petroleum Status Report, Statistical Methodology, "Five-Year Average and Range": a one-week correction for years 3,
# 4 and 5). Picking the week nearest the same calendar date gives a different year-3 week for every week ending
# 05 Mar 2027 to 25 Feb 2028 (audit r6/07 C1).
EIA_FIVE_YEAR_LAGS = (52, 104, 157, 209, 261)


def five_year_average(s, day, lags=EIA_FIVE_YEAR_LAGS):
    """EIA's five-year average for the week ending `day` (EIA_FIVE_YEAR_LAGS). The weekly series has no gaps, so week
    i-k ends exactly 7*k days before `day`; each week is looked up by that date (for the week to 11 Dec 2026:
    12 Dec 2025, 13 Dec 2024, 08 Dec 2023, 09 Dec 2022, 10 Dec 2021). None when one of those weeks is missing."""
    vals = pd.Series(s.values, index=pd.DatetimeIndex(s.index)).dropna()
    picks = []
    for k in lags:
        week = pd.Timestamp(day) - pd.Timedelta(weeks=k)
        if week not in vals.index:
            return None
        picks.append(float(vals[week]))
    return sum(picks) / len(picks)


def eia_stock_numbers(s, release):
    """The latest week, its value, the change on the week before and the five-year average (thousand barrels), and
    EIA's release date. The week before must be 7 days earlier, else the change is None."""
    s = s.dropna()
    week = s.index[-1]
    prev = s.index[-2] if len(s) > 1 else None
    change = float(s.iloc[-1] - s.iloc[-2]) if prev is not None and (week - prev).days == 7 else None
    return {"week": week, "value": float(s.iloc[-1]), "change": change, "avg5": five_year_average(s, week),
            "release": release}


def eia_sentence(what, n, next_release, following=None):
    """'US distillate stocks were 113.3m barrels in the week to 11 Dec (US EIA), up 0.6m, 5% below the five-year
    average. Released 16 Dec; next Wed 23 Dec, 16:30 Berlin time.' from eia_stock_numbers (or the same numbers typed from the
    source for the dated line) and the next release as a Berlin datetime. `following` (the release after
    `next_release`) means next_release has passed without the new week on the page: the release dates then read
    'The 23 Dec report is not in; next 30 Dec.', never a "next" time in the past (audit r6/07 C2), in as many
    words as the usual dates, so the block stays within its length."""
    parts = [f"US {what} stocks were {n['value'] / 1e3:.1f}m barrels in the week to {n['week']:%d %b} (US EIA)"]
    if n.get("change") is not None:
        c = n["change"] / 1e3
        parts.append("unchanged on the week" if round(c, 1) == 0 else f"{'up' if c > 0 else 'down'} {abs(c):.1f}m")
    if n.get("avg5"):
        p = (n["value"] / n["avg5"] - 1) * 100
        parts.append("in line with the five-year average" if round(p) == 0
                     else f"{abs(p):.0f}% {'above' if p > 0 else 'below'} the five-year average")
    text = ", ".join(parts) + "."
    if next_release is not None and following is not None:
        return text + f" The {next_release:%d %b} report is not in; next {following:%d %b}."
    when = []
    if n.get("release"):
        when.append(f"Released {n['release']:%d %b}")
    if next_release is not None:
        when.append(f"next {next_release:%a %d %b}, {next_release:%H:%M} Berlin time")
    return text + (" " + "; ".join(when) + "." if when else "")


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _eia_page(sid, slot):
    """The EIA series page. `slot` only splits the cache: it changes after each release time, so a new week is
    fetched soon after EIA publishes it (common.watch_line). Raises on failure, so a failure is not cached."""
    r = requests.get(EIA_LEAF_URL.format(sid=sid), timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


def _skip(source):
    t = _failed.get(source)
    return t is not None and time.time() - t < RETRY_AFTER


def eia_numbers(ticker, slot):
    """eia_stock_numbers for `ticker` from the live EIA page, or None on any failure (no exception)."""
    if ticker not in EIA_SERIES:
        return None
    sid = EIA_SERIES[ticker][0]
    if _skip(sid):
        return None
    try:
        return eia_stock_numbers(*parse_eia_leaf(_eia_page(sid, slot)))
    except Exception:
        _failed[sid] = time.time()
        return None


# ─── GIE AGSI+ EU gas storage ───
def agsi_key():
    """The AGSI+ API key from Streamlit secrets, or None. Never shown."""
    try:
        return st.secrets.get("AGSI_API_KEY") or None
    except Exception:          # no secrets file at all
        return None


def parse_agsi(js):
    """{gas day: % full} from an AGSI+ answer, for rows with a number in 'full' and a status other than 'N' (no
    data). Raises ValueError on an error answer (e.g. a missing or wrong key) or when no row has a number."""
    if not isinstance(js, dict) or js.get("error"):
        raise ValueError("AGSI+ error answer")
    out = {}
    for row in js.get("data") or []:
        try:
            full = float(row.get("full"))
            day = dt.date.fromisoformat(str(row.get("gasDayStart"))[:10])
        except (TypeError, ValueError):
            continue
        if str(row.get("status", "")).upper() == "N":
            continue
        out[day] = full
    if not out:
        raise ValueError("no storage level in the AGSI+ answer")
    return out


def _month_before(day):
    """The same day a month earlier, the month's last day when it has fewer days (31 Mar -> 28 Feb)."""
    first = day.replace(day=1) - dt.timedelta(days=1)
    return first.replace(day=min(day.day, first.day))


def _year_before(day):
    try:
        return day.replace(year=day.year - 1)
    except ValueError:
        return day.replace(year=day.year - 1, day=28)


def agsi_storage_numbers(recent, year_ago=None):
    """{'day', 'full', 'cmp': [(day, full), ...]} from parse_agsi answers: the latest gas day, the same day a month
    earlier (or the nearest earlier day within 3 days), and the same day a year earlier when `year_ago` holds it."""
    day = max(recent)
    out = {"day": day, "full": recent[day], "cmp": []}
    for want, src in ((_month_before(day), recent), (_year_before(day), year_ago or {})):
        for back in range(4):
            d = want - dt.timedelta(days=back)
            if d in src:
                out["cmp"].append((d, src[d]))
                break
    return out


def agsi_sentence(n):
    """'EU gas storage was 55.7% full on 19 Dec, down from 64.5% on 19 Nov; a year earlier it was 70.1% (GIE AGSI+).'
    Down or up is computed from the two numbers as shown (one decimal)."""
    text = f"EU gas storage was {n['full']:.1f}% full on {n['day']:%d %b}"
    for d, v in n.get("cmp", []):
        if (n["day"] - d).days > 300:
            text += f"; a year earlier it was {v:.1f}%"
        else:
            now, then = round(n["full"], 1), round(v, 1)
            text += (f", the same as on {d:%d %b}" if now == then
                     else f", {'down' if now < then else 'up'} from {v:.1f}% on {d:%d %b}")
    return text + " (GIE AGSI+)."


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _agsi_get(params, slot):
    """One AGSI+ call (params as a tuple of pairs). The key is read here, never passed or cached as an argument.
    Raises on failure, so a failure is not cached."""
    key = agsi_key()
    if not key:
        raise ValueError("no AGSI+ key")
    r = requests.get(AGSI_URL, params=dict(params), headers={"x-key": key}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def agsi_numbers(today):
    """agsi_storage_numbers from the live API, or None without a key or on any failure (no exception). The year-ago
    level is optional: if only that call fails, the line keeps the month comparison."""
    if not agsi_key() or _skip("agsi"):
        return None
    slot = today.isoformat()
    try:
        recent = parse_agsi(_agsi_get((("type", "eu"), ("size", 40)), slot))
    except Exception:
        _failed["agsi"] = time.time()
        return None
    try:
        yb = _year_before(max(recent))
        year_ago = parse_agsi(_agsi_get((("type", "eu"), ("from", (yb - dt.timedelta(days=3)).isoformat()),
                                         ("to", yb.isoformat()), ("size", 10)), slot))
    except Exception:
        year_ago = None
    return agsi_storage_numbers(recent, year_ago)
