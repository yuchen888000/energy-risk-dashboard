"""Headlines for the Market page from the GDELT DOC 2.0 API (https://www.gdeltproject.org/).

Why GDELT: its datasets are "available for unlimited and unrestricted use for any academic, commercial, or
governmental use of any kind without fee", provided that "any use or redistribution of the data must include a
citation to the GDELT Project and a link to this website (https://www.gdeltproject.org/)" (GDELT "About" page,
read 2026-10-23). The page cites it under each news section. Google News and Bing News RSS feeds carry a
copyright line that allows them only in a personal feed reader for personal, non-commercial use, and the BBC
terms (section 15) do not allow taking metadata out of its feeds, so none of them is used.

GDELT allows one request every 5 seconds per address and answers HTTP 429 above that. A request waits for the
gap, a 429 is retried once, and every failure raises NewsError with the reason, so the page can say why no
headline came back. A failure is remembered for FAIL_CACHE_S, so the page does not wait for GDELT again on every
click. The last successful answer per query is kept (last_good), in memory and in LAST_GOOD_FILE (not in git), so a
refused request can fall back to headlines fetched earlier, labelled with their time, also after a restart.
"""
import html
import json
import os
import re
import threading
import time
from pathlib import Path

import pandas as pd
import requests

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_CAP = 250            # the API returns at most this many articles per query (MAXRECORDS)
MIN_GAP_S = 5.5            # GDELT: "Please limit requests to one every 5 seconds"
RETRY_WAITS_S = (6.0,)   # wait before a second try after HTTP 429 (one retry: three tries of 30 s kept the Market page waiting two minutes, 16 Dec 2026)
TIMEOUT_S = 10             # seconds; the page shows its statistics first, but a reader still waits for the headlines
FAIL_CACHE_S = 600         # a failed query is not asked again for 10 minutes

_lock = threading.Lock()
_last_call = [0.0]

# The last answer GDELT gave for each (query, days), kept for the life of the server process, shared by all
# visitors. When GDELT later refuses (HTTP 429, no answer), the page can show these with the time they were
# fetched instead of no headline at all. Older than LAST_GOOD_MAX_AGE they are not used.
LAST_GOOD_MAX_AGE = pd.Timedelta(hours=24)
LAST_GOOD_FILE = Path(__file__).resolve().parent / "data" / "news_last_good.json"   # in .gitignore
_last_good = {}
_failed = {}               # (query, days) -> (clock time, message) of the last failure


def _key(query, days):
    return f"{int(days)}|{query}"


def _read_file():
    """The saved answers as {(query, days): (fetched_at, articles)}; {} when the file is missing or unreadable."""
    try:
        raw = json.loads(LAST_GOOD_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for k, v in raw.items():
        try:
            days, query = k.split("|", 1)
            arts = [{**a, "seen": pd.Timestamp(a["seen"])} for a in v["articles"]]
            out[(query, int(days))] = (pd.Timestamp(v["fetched_at"]), arts)
        except (KeyError, ValueError, TypeError):
            continue
    return out


def _save(query, days, fetched_at, arts):
    """Keep this answer in memory and in LAST_GOOD_FILE (best effort: a read-only disk only loses the file)."""
    _last_good[(query, int(days))] = (fetched_at, arts)
    try:
        saved = {_key(q, d): {"fetched_at": t.isoformat(), "articles": [{**a, "seen": a["seen"].isoformat()} for a in x]}
                 for (q, d), (t, x) in {**_read_file(), (query, int(days)): (fetched_at, arts)}.items()}
        LAST_GOOD_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = LAST_GOOD_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved), encoding="utf-8")
        os.replace(tmp, LAST_GOOD_FILE)
    except OSError:
        pass


def last_good(query, days, now=None):
    """(fetched_at UTC Timestamp, articles still inside the `days` window) from the last successful fetch of this
    query (this process, else LAST_GOOD_FILE), or None when there is none or it is older than LAST_GOOD_MAX_AGE."""
    hit = _last_good.get((query, int(days))) or _read_file().get((query, int(days)))
    if hit is None:
        return None
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    fetched_at, arts = hit
    if now - fetched_at > LAST_GOOD_MAX_AGE:
        return None
    cutoff = now - pd.Timedelta(days=int(days))
    return fetched_at, [a for a in arts if a["seen"] >= cutoff]


class NewsError(RuntimeError):
    """No headlines from GDELT this time; the message says why, in words for the page."""


def term(t):
    """A search term as GDELT expects it: a phrase of several words in quotes, one word as it is."""
    t = t.strip()
    return f'"{t}"' if " " in t else t


def build_query(*terms):
    """All terms must appear (GDELT joins terms with AND); English-language sources only.
    GDELT rejects a single search word of fewer than three letters, so pass "EU ETS", not "EU"."""
    return " ".join(term(t) for t in terms if t.strip()) + " sourcelang:english"


def gdelt_query(expr):
    """A ready GDELT expression (OR groups in brackets, groups joined by AND), English-language sources only."""
    return f"{expr.strip()} sourcelang:english"


def _clean_title(t):
    """GDELT tokenises titles: it puts spaces around punctuation ("$30 . 01", "25 %", "year - end", "Pact : Algeria")
    and keeps the site name the publisher appends ("... | Hellenic Shipping News Worldwide") or puts in front
    ("Baystreet . ca - ..."). Those are undone, so the headline reads as published and the same story from two
    sites is recognised as one."""
    t = re.sub(r"\s+", " ", html.unescape(t or "")).strip()
    t = re.sub(r"(\d) \. (\d)", r"\1.\2", t)                # 30 . 01 -> 30.01
    t = re.sub(r"\b([A-Z]) \. (?=[A-Z] \.|[A-Z]\b)", r"\1.", t)  # "U . S . Crude" -> "U.S. Crude"
    t = re.sub(r"\b([A-Z]) \. (?=[A-Z][a-z])", r"\1. ", t)
    t = re.sub(r"\b([A-Z]\.[A-Z]) \.", r"\1.", t)              # "U.S . naval" (left by the rules above) -> "U.S. naval"
    t = re.sub(r"(\d) %", r"\1%", t)                         # 25 % -> 25%
    t = re.sub(r" ([,:;!?])", r"\1", t)                      # "Natgas , Henry" -> "Natgas, Henry"
    t = re.sub(r"\b(\d{1,3}), (\d{3})(?!\d)", r"\1,\2", t)    # "Rs 48 , 056" -> "Rs 48,056" (thousands)
    t = re.sub(r"(\w) \. (?=[A-Z])", r"\1. ", t)               # "$85,000 . Here" -> "$85,000. Here"
    t = re.sub(r" \.$", ".", t)                              # a full stop at the end
    t = re.sub(r"\( ", "(", t)                               # "( LON: UKOG )" -> "(LON: UKOG)"
    t = re.sub(r" \)", ")", t)
    t = re.sub(r"(\d) / ([A-Za-z])", r"\1/\2", t)             # "USD 112 / tonne" -> "USD 112/tonne"
    # "year - end", "low - carbon", "war - driven" -> one hyphenated word. Only when one side is a part that
    # forms compounds, so a dash between two clauses ("prices rise - analysts warn") keeps its spaces.
    _c = ("low|high|year|half|short|long|mid|non|pre|post|re|co|multi|cross|gas|coal|oil|state|market|export"
          "|driven|led|backed|based|related|linked|owned|run|fired|term|end|start|over|under|sized|scale|free"
          "|wide|intensive|heavy|light|day|ahead|month|week|time|hour|front|side|cycle|carbon|energy|price"
          "|barrel|tonne|bbl|cooled|cooling|powered|fuelled|fueled|rich|poor|only|per|era|style|like|plus")
    t = re.sub(rf"(?<=[A-Za-z]) - (?=(?:{_c})\b)", "-", t, flags=re.I)
    # Not before the word that names who said it ("... to Turkmen gas - expert", "... - analysts", "... - minister"):
    # that dash separates the headline from its source, so it keeps its spaces.
    _who = r"(?:experts?|analysts?|officials?|ministers?|minister|sources?|reports?|study|survey|poll|data|CEO|says?)\b"
    t = re.sub(rf"\b({_c}) - (?=[A-Za-z])(?!{_who})", r"\1-", t, flags=re.I)
    # "4 - month high", "1 - week rally": a number, a period word, then a noun.
    t = re.sub(r"(\d) - (?=(?:month|week|year|day|hour|per|barrel|tonne)\b)", r"\1-", t, flags=re.I)
    t = re.sub(r"^[A-Za-z0-9-]+ \. [a-z]{2,6} - ", "", t)    # "Baystreet . ca - Japan ..." -> "Japan ..."
    if " | " in t:                                          # "... | Site Name": keep the headline part
        head, tail = t.rsplit(" | ", 1)
        if len(tail.split()) <= 6 and len(head) >= 20:
            t = head
    return t.strip()


# Sites left out of every headline list: known for publishing false stories, so a risk reader stops trusting
# the list when one appears (naturalnews.com was among the TTF headlines on 24 Nov 2026).
BLOCKED_DOMAINS = ("naturalnews.com", "infowars.com", "beforeitsnews.com")


def is_blocked_domain(domain):
    """True for a domain in BLOCKED_DOMAINS or a subdomain of one."""
    d = (domain or "").lower().strip().rstrip(".")
    return any(d == b or d.endswith("." + b) for b in BLOCKED_DOMAINS)


def _parse(text):
    """JSON of an artlist answer. GDELT sometimes leaves raw control characters inside titles, which strict
    JSON rejects: they are replaced by spaces and the text parsed again."""
    try:
        return json.loads(text)
    except ValueError:
        return json.loads(re.sub(r"[\x00-\x1f]", " ", text))


def _fail(key, message, clock):
    _failed[key] = (clock(), message)
    return NewsError(message)


def fetch(query, days, get=requests.get, sleep=time.sleep, clock=time.monotonic):
    """Articles matching `query` that GDELT saw in the last `days` days, newest first, at most GDELT_CAP.
    Returns a list of dicts: title, url, domain (the publisher's site), country (GDELT's source country),
    seen (pandas Timestamp, UTC: when GDELT first saw the article, close to but not always its publication
    time). An empty list means GDELT answered and found nothing. Raises NewsError when GDELT does not answer,
    is still rate-limited after one retry, or answers with an error text, and for FAIL_CACHE_S after that without
    asking again."""
    key = (query, int(days))
    if key in _failed and clock() - _failed[key][0] < FAIL_CACHE_S:
        raise NewsError(_failed[key][1])
    params = {"query": query, "mode": "artlist", "format": "json", "maxrecords": str(GDELT_CAP),
              "timespan": f"{int(days)}d", "sort": "datedesc"}
    resp = None
    for attempt in range(len(RETRY_WAITS_S) + 1):
        with _lock:
            wait = MIN_GAP_S - (clock() - _last_call[0])
            if wait > 0:
                sleep(wait)
            try:
                resp = get(GDELT_URL, params=params, timeout=TIMEOUT_S)
            except requests.Timeout as e:
                raise _fail(key, f"GDELT did not answer within {TIMEOUT_S} seconds", clock) from e
            except requests.RequestException as e:
                raise _fail(key, "GDELT could not be reached", clock) from e
            finally:
                _last_call[0] = clock()
        if resp.status_code != 429:
            break
        if attempt < len(RETRY_WAITS_S):
            sleep(RETRY_WAITS_S[attempt])
    if resp.status_code == 429:
        raise _fail(key, "GDELT limited the request rate", clock)
    if resp.status_code != 200:
        raise _fail(key, f"GDELT answered with an error (HTTP {resp.status_code})", clock)
    body = resp.text.strip()
    if body in ("", "{}"):
        _failed.pop(key, None)
        return []          # GDELT found nothing
    if not body.startswith("{"):
        # Errors come back as plain text with status 200 ("The specified phrase is too short.").
        raise _fail(key, f"GDELT returned an error message: {body[:120]}", clock)
    try:
        data = _parse(body)
    except ValueError as e:
        raise _fail(key, "GDELT returned text that is not valid JSON", clock) from e
    out = []
    for a in data.get("articles") or []:
        title = _clean_title(a.get("title"))
        try:
            seen = pd.to_datetime(a.get("seendate", ""), format="%Y%m%dT%H%M%SZ").tz_localize("UTC")
        except (ValueError, TypeError):
            continue
        if not title or is_blocked_domain(a.get("domain", "")):
            continue
        out.append({"title": title, "url": a.get("url", ""), "domain": a.get("domain", ""),
                    "country": a.get("sourcecountry", ""), "seen": seen})
    _failed.pop(key, None)
    _save(query, days, pd.Timestamp.now(tz="UTC"), out)
    return out
