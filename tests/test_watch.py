"""The "To watch" lines (common.WATCH, common.watch_line, watch_data): an automatic number line (EIA weekly stocks for
WTI and diesel, GIE AGSI+ EU gas storage for TTF), at most one dated policy line, one direction sentence. Dated lines
are hidden after their last day and this file fails once a shown-by-default dated line is past it, so a stale fact
is updated or removed instead of staying on the page. No test here reaches the network: the fetches are replaced."""
import datetime as dt
import json
import re
import sys
import zoneinfo
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import watch_data  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
BERLIN = zoneinfo.ZoneInfo("Europe/Berlin")
TICKERS = ("TTF=F", "BZ=F", "CL=F", "HO=F", "CARB.L", "HG=F")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Every fetch fails unless a test replaces it; no cached answer or failure carries over between tests."""
    def _refuse(*a, **k):
        raise requests.ConnectionError("no network in tests")
    monkeypatch.setattr(watch_data.requests, "get", _refuse)
    monkeypatch.setattr(watch_data, "_failed", {})
    watch_data._eia_page.clear()
    watch_data._agsi_get.clear()


def _leaf(sid):
    return (DATA / f"eia_leaf_{sid}.html").read_text(encoding="utf-8")


def _json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _body(line):
    return line.split(": ", 1)[1]


def _words(line):
    """The words of a line's text. '(checked <date>)' is left out wherever it stands: it used to stand after
    'To watch', outside the text, and now follows the policy sentence when the number line is automatic (B3)."""
    return re.sub(r" \(checked \d\d \w{3} \d{4}\)", "", _body(line)).split()


# ─── Expiry ───
def _dated_lines():
    """(ticker, kind, last day) of every dated line that can show by default. The EIA number lines are left out:
    the page reads the same figures itself, the dated copy only stands in when that fetch fails, and after its last
    day the calendar line takes its place. The TTF storage line stays in: it is what shows until an AGSI+ key is set."""
    for t, w in common.WATCH.items():
        if w["number"] and t not in watch_data.EIA_SERIES:
            yield t, "number", w["number"][1]
        for p in w["policy"]:
            yield t, "policy", p[1]


def test_no_watch_line_is_past_its_last_day():
    today = pd.Timestamp.now(tz="Europe/Berlin").date()
    stale = [(t, kind, last) for t, kind, last in _dated_lines() if today > last]
    assert not stale, f"To-watch lines past their last day, update or remove them in common.WATCH: {stale}"


def test_expiry_check_still_sees_the_manual_lines():
    kinds = {(t, k) for t, k, _ in _dated_lines()}
    assert {("TTF=F", "number"), ("TTF=F", "policy"), ("HO=F", "policy"), ("BZ=F", "policy"),
            ("CARB.L", "policy"), ("HG=F", "policy")} <= kinds
    assert ("CL=F", "number") not in kinds and ("HO=F", "number") not in kinds


def test_watch_entries_are_well_formed():
    assert set(TICKERS) <= set(common.WATCH)
    for t, w in common.WATCH.items():
        assert set(w) == {"number", "policy", "so"}, t
        if w["number"]:
            checked, last, numbers = w["number"]
            assert isinstance(checked, dt.date) and isinstance(last, dt.date) and checked <= last, t
            assert isinstance(numbers, dict), t
        for checked, last, text, so in w["policy"]:
            assert isinstance(checked, dt.date) and isinstance(last, dt.date) and checked <= last, t
            for s in (text, so):
                assert not re.search("[\u2013\u2014]", s), t          # no en or em dashes on the page
                assert not re.search(r"(?<!\d)\d (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b", s), (t, s)


@pytest.mark.parametrize("day", [dt.date(2026, 12, 21), dt.date(2026, 12, 24), dt.date(2027, 1, 8)])
def test_every_block_is_short_and_has_no_dashes(day):
    lines = [common.watch_line(t, today=day) for t in TICKERS]
    lines += [common.watch_line("CL=F", today=day, auto=_eia("WCESTUS1")),
              common.watch_line("HO=F", today=day, auto=_eia("WDISTUS1")),
              common.watch_line("TTF=F", today=day, auto=_agsi())]
    for line in filter(None, lines):
        assert len(_words(line)) <= 55, line
        assert not re.search("[\u2013\u2014]", line)


def test_watch_line_hidden_after_its_last_day():
    checked, last, _ = common.WATCH["CL=F"]["number"]
    on = common.watch_line("CL=F", today=last)
    assert on.startswith(f"To watch (checked {checked:%d %b %Y}): US commercial crude stocks were 422.5m barrels")
    # After its last day the calendar line takes its place (audit r/32): never the dated numbers, never empty.
    after = common.watch_line("CL=F", today=last + dt.timedelta(days=1))
    assert after.startswith("To watch: The US EIA's weekly commercial crude stocks") and "422.5m" not in after
    assert common.watch_line("NOPE", today=last) == ""


# ─── EIA: parsing the series pages ───
def _eia(sid):
    return watch_data.eia_stock_numbers(*watch_data.parse_eia_leaf(_leaf(sid)))


def test_parse_eia_leaf_crude_and_distillate():
    s, release = watch_data.parse_eia_leaf(_leaf("WCESTUS1"))
    assert release == dt.date(2026, 12, 16)                       # not the "Next Release Date" (23 Dec)
    assert s.index[-1] == dt.date(2026, 12, 11) and s.iloc[-1] == 422481 and s.loc[dt.date(2026, 12, 4)] == 424555
    n = _eia("WCESTUS1")
    assert (n["week"], n["value"], n["change"]) == (dt.date(2026, 12, 11), 422481, -2074)
    assert round(n["avg5"] / 1e3, 1) == 427.7                      # EIA's weeks i-52 ... i-261 (10 Dec 2021 to 12 Dec 2025)
    d = _eia("WDISTUS1")
    assert (d["value"], d["change"], round(d["avg5"] / 1e3, 1)) == (113340, 637, 118.8)


def test_eia_sentences_from_the_pages():
    nxt = common.eia_next_release(dt.date(2026, 12, 17))
    assert watch_data.eia_sentence("commercial crude", _eia("WCESTUS1"), nxt) == (
        "US commercial crude stocks were 422.5m barrels in the week to 11 Dec (US EIA), down 2.1m, 1% below the "
        "five-year average. Released 16 Dec; next Wed 23 Dec, 16:30 Berlin time.")
    assert watch_data.eia_sentence("distillate", _eia("WDISTUS1"), nxt) == (
        "US distillate stocks were 113.3m barrels in the week to 11 Dec (US EIA), up 0.6m, 5% below the five-year "
        "average. Released 16 Dec; next Wed 23 Dec, 16:30 Berlin time.")


def test_dated_eia_lines_read_like_the_automatic_ones():
    # The dated copies hold the same numbers as the 16 Dec pages, so the page reads the same whichever is shown.
    day = dt.date(2026, 12, 21)
    for t, sid in (("CL=F", "WCESTUS1"), ("HO=F", "WDISTUS1")):
        assert _words(common.watch_line(t, today=day)) == _words(common.watch_line(t, today=day, auto=_eia(sid)))


def test_parse_eia_leaf_skips_withheld_and_empty_cells():
    html = ("<td class='B6'>&nbsp;&nbsp;2026-Dec</td> <td class='B5'>12/04&nbsp;</td> <td class='B3'>1,000&nbsp;</td> "
            "<td class='B5'>12/11&nbsp;</td> <td class='B3'>W&nbsp;</td> <td class='B5'>&nbsp;</td> "
            "<td class='B3'>&nbsp;</td> </tr> <td class='F2'>Release Date: 12/16/2026</td>")
    s, release = watch_data.parse_eia_leaf(html)
    assert list(s.index) == [dt.date(2026, 12, 4)] and release == dt.date(2026, 12, 16)
    with pytest.raises(ValueError):
        watch_data.parse_eia_leaf("<html>Access Denied</html>")


@pytest.mark.parametrize("value, change, avg5, want", [
    (100_000, 2_000, 90_000, "up 2.0m, 11% above the five-year average"),
    (100_000, -30, 100_200, "unchanged on the week, in line with the five-year average"),
    (100_000, -1_500, 104_000, "down 1.5m, 4% below the five-year average"),
])
def test_eia_sentence_directions(value, change, avg5, want):
    n = {"week": dt.date(2026, 12, 11), "value": value, "change": change, "avg5": avg5, "release": None}
    assert want in watch_data.eia_sentence("distillate", n, None)


def test_five_year_average_needs_every_year():
    s = pd.Series({dt.date(2025, 12, 12): 1.0, dt.date(2024, 12, 13): 1.0, dt.date(2026, 12, 11): 1.0})
    assert watch_data.five_year_average(s, dt.date(2026, 12, 11)) is None


# ─── EIA: the page path, failures and stale weeks ───
def test_live_eia_line_and_its_fallbacks(monkeypatch):
    monkeypatch.setattr(common, "berlin_today", lambda: dt.date(2026, 12, 21))
    pages = {"WCESTUS1": _leaf("WCESTUS1"), "WDISTUS1": _leaf("WDISTUS1")}

    class R:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    monkeypatch.setattr(watch_data.requests, "get", lambda url, **k: R(pages[re.search(r"s=(\w+)", url)[1]]))
    line = common.watch_line("CL=F")
    # Automatic: no "(checked ...)", its dates come from EIA.
    assert line.startswith("To watch: US commercial crude stocks were 422.5m barrels") and line.endswith(
        "Lower stocks lift WTI.")
    ho = common.watch_line("HO=F")
    # Automatic numbers with a dated policy line: the check date follows the policy sentence it belongs to (B3).
    assert ho.startswith("To watch: US distillate stocks were 113.3m barrels")
    assert ("Russia bans producers' diesel exports to 31 Jan 2027, with exemptions (checked 21 Dec 2026). Lower "
            "stocks lift diesel;") in ho
    # A failing fetch: the dated line, then (past its last day) the calendar line. Never an exception.
    watch_data._eia_page.clear()
    monkeypatch.setattr(watch_data.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout()))
    assert watch_data.eia_numbers("CL=F", "x") is None and "WCESTUS1" in watch_data._failed
    assert common.watch_line("CL=F").startswith("To watch (checked 21 Dec 2026): US commercial crude stocks")
    monkeypatch.setattr(common, "berlin_today", lambda: dt.date(2026, 12, 28))
    assert common.watch_line("CL=F").startswith("To watch: The US EIA's weekly commercial crude stocks; the next")


def test_a_failed_source_is_left_alone_for_a_while(monkeypatch):
    calls = []
    monkeypatch.setattr(watch_data.requests, "get", lambda *a, **k: calls.append(1) or (_ for _ in ()).throw(
        requests.ConnectionError()))
    assert watch_data.eia_numbers("HO=F", "a") is None and watch_data.eia_numbers("HO=F", "b") is None
    assert len(calls) == 1


def test_stale_eia_week_is_not_shown():
    n = _eia("WCESTUS1")                         # released 16 Dec; the next release is 23 Dec
    on_time = common.watch_line("CL=F", today=dt.date(2026, 12, 24), auto=n)
    # The day after the 23 Dec release with the 11 Dec week still the latest: no past "next" time (C2).
    assert "422.5m" in on_time and "The 23 Dec report is not in; next 30 Dec." in on_time
    assert "next Wed 23 Dec" not in on_time
    late = common.watch_line("CL=F", today=dt.date(2026, 12, 25), auto=n)
    assert "422.5m" not in late and late.startswith("To watch: The US EIA's weekly commercial crude stocks")


def test_eia_cache_slot_changes_at_each_release():
    seen = []
    orig = watch_data.eia_numbers
    try:
        watch_data.eia_numbers = lambda t, slot: seen.append(slot)
        common.watch_auto("CL=F", dt.datetime(2026, 12, 23, 16, 0, tzinfo=BERLIN))
        common.watch_auto("CL=F", dt.datetime(2026, 12, 23, 16, 45, tzinfo=BERLIN))
        common.watch_auto("CL=F", dt.datetime(2026, 12, 23, 17, 20, tzinfo=BERLIN))
        common.watch_auto("CL=F", dt.datetime(2026, 12, 24, 12, 0, tzinfo=BERLIN))
        common.watch_auto("CL=F", dt.datetime(2026, 12, 25, 12, 0, tzinfo=BERLIN))
    finally:
        watch_data.eia_numbers = orig
    assert seen[0].startswith("2026-12-23T16:30") and seen[1] != seen[0] and seen[2] != seen[1]
    assert seen[3] == seen[4] == "2026-12-30T16:30:00+01:00"


# ─── GIE AGSI+ ───
def _agsi():
    return watch_data.agsi_storage_numbers(watch_data.parse_agsi(_json("agsi_eu_recent.json")),
                                           watch_data.parse_agsi(_json("agsi_eu_year_ago.json")))


def test_parse_agsi_sample():
    recent = watch_data.parse_agsi(_json("agsi_eu_recent.json"))
    assert max(recent) == dt.date(2026, 12, 19) and recent[max(recent)] == 55.73 and len(recent) == 40
    n = _agsi()
    assert n["day"] == dt.date(2026, 12, 19) and n["full"] == 55.73
    assert n["cmp"][0][0] == dt.date(2026, 11, 19) and n["cmp"][1] == (dt.date(2025, 12, 19), 70.12)
    assert watch_data.agsi_sentence(n) == ("EU gas storage was 55.7% full on 19 Dec, down from 66.7% on 19 Nov; a "
                                           "year earlier it was 70.1% (GIE AGSI+).")


def test_parse_agsi_error_answers():
    with pytest.raises(ValueError):
        watch_data.parse_agsi(_json("agsi_no_key.json"))          # the API's answer without a key
    with pytest.raises(ValueError):
        watch_data.parse_agsi({"data": [{"gasDayStart": "2026-12-19", "full": "", "status": "N"}]})
    assert watch_data.parse_agsi({"data": [{"gasDayStart": "2026-12-19", "full": 55.0, "status": "N"},
                                           {"gasDayStart": "2026-12-18", "full": "56.10", "status": "E"}]}) == {
        dt.date(2026, 12, 18): 56.1}


def test_agsi_sentence_direction_from_the_numbers():
    up = {"day": dt.date(2026, 4, 30), "full": 40.0, "cmp": [(dt.date(2026, 3, 30), 35.0)]}
    assert "up from 35.0% on 30 Mar" in watch_data.agsi_sentence(up)
    assert watch_data._month_before(dt.date(2026, 3, 31)) == dt.date(2026, 2, 28)


def test_no_key_shows_the_dated_storage_line(monkeypatch):
    # No secrets file in tests: no key, no call, the dated TTF line as before.
    assert watch_data.agsi_key() is None and watch_data.agsi_numbers(dt.date(2026, 12, 21)) is None
    monkeypatch.setattr(common, "berlin_today", lambda: dt.date(2026, 12, 21))
    # The dated line compares with the same day a year earlier too (B2: 67.51% on gas day 19 Dec 2025, AGSI+).
    assert common.watch_line("TTF=F") == (
        "To watch (checked 20 Dec 2026): EU gas storage was 55.7% full on 19 Dec, down from 64.5% on 30 Nov; a year "
        "earlier it was 67.5% (GIE AGSI+). The EU ban on all Russian LNG imports applies from 01 Jan 2027. Faster "
        "storage draws or fewer LNG cargoes lift TTF.")


def test_with_a_key_the_storage_line_is_automatic(monkeypatch):
    sent = []
    answers = [_json("agsi_eu_recent.json"), _json("agsi_eu_year_ago.json")]

    class R:
        def __init__(self, js):
            self.js = js

        def raise_for_status(self):
            pass

        def json(self):
            return self.js

    def get(url, params=None, headers=None, timeout=None):
        sent.append((url, params, headers))
        return R(answers[len(sent) - 1])

    monkeypatch.setattr(watch_data, "agsi_key", lambda: "test-key-not-real")
    monkeypatch.setattr(watch_data.requests, "get", get)
    monkeypatch.setattr(common, "berlin_today", lambda: dt.date(2026, 12, 21))
    monkeypatch.setattr(common, "watch_auto", lambda t, now=None: watch_data.agsi_numbers(dt.date(2026, 12, 21))
                        if t == "TTF=F" else None)
    line = common.watch_line("TTF=F")
    assert line == ("To watch: EU gas storage was 55.7% full on 19 Dec, down from 66.7% on 19 Nov; a year earlier it "
                    "was 70.1% (GIE AGSI+). The EU ban on all Russian LNG imports applies from 01 Jan 2027 (checked "
                    "20 Dec 2026). Faster storage draws or fewer LNG cargoes lift TTF.")
    assert sent[0] == ("https://agsi.gie.eu/api", {"type": "eu", "size": 40}, {"x-key": "test-key-not-real"})
    assert sent[1][1] == {"type": "eu", "from": "2025-12-16", "to": "2025-12-19", "size": 10}


def test_agsi_failure_falls_back(monkeypatch):
    monkeypatch.setattr(watch_data, "agsi_key", lambda: "test-key-not-real")
    assert watch_data.agsi_numbers(dt.date(2026, 12, 21)) is None and "agsi" in watch_data._failed
    # A week-old gas day is not shown as the latest.
    old = dict(_agsi(), day=dt.date(2026, 12, 10))
    assert "GIE AGSI+). The EU ban" in common.watch_line("TTF=F", today=dt.date(2026, 12, 21), auto=old)
    assert "on 10 Dec" not in common.watch_line("TTF=F", today=dt.date(2026, 12, 21), auto=old)


# ─── Policy lines, directions and the calendar ───
def test_directions():
    so = {t: [p[3] for p in w["policy"]] + [w["so"]] for t, w in common.WATCH.items()}
    assert "Faster storage draws lift TTF." in so["TTF=F"]                 # draws empty storage: bullish gas
    assert "Lower stocks lift WTI." in so["CL=F"]
    assert any(s.startswith("Lower stocks lift diesel") and "end weighs on the diesel crack spread" in s
               for s in so["HO=F"])
    # The auction restart has no sourced direction (audit r6/03 B3): no direction sentence, only the facts.
    assert so["CARB.L"][0] == ""
    eex = common.watch_line("CARB.L", today=dt.date(2026, 12, 21))
    assert eex == ("To watch (checked 21 Dec 2026): EEX's EUA auctions resume on Thu 07 Jan 2027 after a pause since "
                   "14 Dec (cleared at 80.86 €/t). Each EU auction is 2.2m EUAs, against 2.8m to 3.5m in December.")
    assert "adds supply and weighs on Brent" in so["BZ=F"][0]


def test_at_most_one_policy_line_carbon_moves_on():
    eex = common.watch_line("CARB.L", today=dt.date(2027, 1, 7))
    assert "EUA auctions resume on Thu 07 Jan 2027" in eex and "ETS reform" not in eex
    vote = common.watch_line("CARB.L", today=dt.date(2027, 1, 8))
    assert vote.startswith("To watch (checked 21 Dec 2026): Parliament's vote on the ETS reform") and "EEX" not in vote
    assert common.watch_line("CARB.L", today=dt.date(2027, 1, 15)).startswith("To watch: The results of EEX's")


def test_carbon_euro_line_gets_the_carbon_line():
    # The Market page reads carbon from the ETC's euro line (CARB.MI) and showed no "To watch" (e1383dd).
    day = dt.date(2026, 12, 21)
    assert common.watch_line("CARB.MI", today=day) == common.watch_line("CARB.L", today=day) != ""


def test_brent_line_names_the_iea_baseline():
    text = common.WATCH["BZ=F"]["policy"][0][2]
    assert "nearly 1 mb/d" in text and "IEA's pre-war baseline" in text and "their pre-war level" not in text


def test_eia_next_release_calendar():
    t = common.eia_next_release(dt.date(2026, 12, 24))
    assert (t.date(), t.strftime("%H:%M")) == (dt.date(2026, 12, 30), "16:30")
    # On a release day before 16:30 that day's report is next; after it, the following week's.
    assert common.eia_next_release(dt.datetime(2026, 12, 30, 9, 0, tzinfo=BERLIN)).date() == dt.date(2026, 12, 30)
    assert common.eia_next_release(dt.datetime(2026, 12, 30, 17, 0, tzinfo=BERLIN)).date() == dt.date(2027, 1, 6)
    # The schedule's exceptions: Thursday 21 Jan 2027 at 12:00 New York, 18:00 Berlin (Martin Luther King Jr. Day).
    t = common.eia_next_release(dt.date(2027, 1, 20))
    assert (t.date(), t.strftime("%H:%M")) == (dt.date(2027, 1, 21), "18:00")
    # New York is already on summer time on 17 Mar 2027 and Berlin not yet: 10:30 New York is 15:30 Berlin.
    assert common.eia_next_release(dt.date(2027, 3, 17)).strftime("%H:%M") == "15:30"


@pytest.mark.parametrize("day", [dt.date(2026, 12, 24), dt.date(2026, 12, 30), dt.date(2027, 1, 2)])
def test_fallback_lines_on_fixed_dates(day):
    for t in ("CL=F", "HO=F", "TTF=F", "BZ=F", "CARB.L"):
        line = common.watch_line(t, today=day)
        assert line.startswith("To watch"), (t, day)
        assert not re.search("[\u2013\u2014]", line)
    eia = common.watch_line("CL=F", today=day)
    want = {dt.date(2026, 12, 24): "Wed 30 Dec 2026", dt.date(2026, 12, 30): "Wed 30 Dec 2026",
            dt.date(2027, 1, 2): "Wed 06 Jan 2027"}[day]
    assert eia.startswith("To watch: ") and want in eia and "16:30 Berlin time" in eia
    ho = common.watch_line("HO=F", today=day)
    assert "distillate" in ho and want in ho and "Russia bans producers' diesel exports" in ho
    # The calendar line carries its own dates: the check date follows the policy sentence, not "To watch" (B3).
    assert ho.startswith("To watch: The US EIA's") and "with exemptions (checked 21 Dec 2026)." in ho
    if day > dt.date(2026, 12, 31):
        assert common.watch_line("TTF=F", today=day) == ("To watch: EU gas storage, which GIE AGSI+ publishes for each "
                                                         "gas day (agsi.gie.eu). Faster storage draws lift TTF.")
    # Carbon and Brent keep their dated lines on these days; their fallbacks after them.
    assert common.watch_line("CARB.L", today=day).startswith("To watch (checked")
    assert common.watch_line("BZ=F", today=day).startswith("To watch (checked")


def test_carbon_and_brent_fallbacks():
    assert "resume on Thu 07 Jan 2027" in common.watch_fallback("CARB.L", dt.date(2027, 1, 5))
    assert "next out on 20 Jan 2027" in common.watch_fallback("BZ=F", dt.date(2027, 1, 19))
    assert common.watch_line("BZ=F", today=dt.date(2027, 1, 21)) == (
        "To watch: Gulf oil exports in the IEA's monthly Oil Market Report (iea.org). A faster Gulf recovery adds "
        "supply and weighs on Brent.")
    assert common.watch_fallback("HG=F", dt.date(2027, 1, 5)) == ""


# ─── Round 6 audit 07: check date placement (B3), EIA's five-year weeks (C1), a passed release time (C2) ───
def test_check_date_stands_next_to_the_hand_checked_sentence():
    day = dt.date(2026, 12, 21)
    # Dated numbers: the check date stays in front of them.
    assert common.watch_line("HO=F", today=day).startswith("To watch (checked 21 Dec 2026): US distillate stocks")
    assert common.watch_line("TTF=F", today=day).startswith("To watch (checked 20 Dec 2026): EU gas storage")
    # Automatic numbers: "To watch:" is bare, the date follows the policy sentence; once only.
    ho = common.watch_line("HO=F", today=day, auto=_eia("WDISTUS1"))
    ttf = common.watch_line("TTF=F", today=day, auto=_agsi())
    for line, policy in ((ho, "with exemptions (checked 21 Dec 2026)."), (ttf, "01 Jan 2027 (checked 20 Dec 2026).")):
        assert line.startswith("To watch: ") and policy in line and line.count("(checked") == 1
    # No number line: the policy sentence opens the line and keeps the date in front.
    assert common.watch_line("BZ=F", today=day).startswith("To watch (checked 21 Dec 2026): Gulf oil exports")
    assert common.watch_line("CARB.L", today=day).startswith("To watch (checked 21 Dec 2026): EEX's EUA auctions")
    # A line with no hand-checked fact carries no check date.
    assert "(checked" not in common.watch_line("CL=F", today=day, auto=_eia("WCESTUS1"))


def _weekly(first, last):
    """A synthetic weekly series (Fridays), each value its own date's ordinal, so every pick can be traced."""
    days = pd.date_range(first, last, freq="W-FRI")
    return pd.Series([float(d.toordinal()) for d in days], index=[d.date() for d in days])


def _nearest_same_date(s, day):
    """The rule five_year_average used before round 6: the week nearest the same calendar date, five years back."""
    idx = pd.DatetimeIndex(s.index)
    picks = []
    for k in range(1, 6):
        try:
            target = pd.Timestamp(day.replace(year=day.year - k))
        except ValueError:
            target = pd.Timestamp(day.replace(year=day.year - k, day=28))
        picks.append(float(s.iloc[abs(idx - target).argmin()]))
    return sum(picks) / 5


def test_five_year_average_uses_eia_week_offsets():
    s = _weekly("2018-01-05", "2028-12-29")
    # Weeks ending 05 Mar 2027 to 25 Feb 2028 (52 weeks): year 3 is week i-157, not the week nearest the date.
    weeks = [d for d in s.index if dt.date(2027, 3, 5) <= d <= dt.date(2028, 2, 25)]
    assert len(weeks) == 52
    for day in weeks:
        want = [day - dt.timedelta(weeks=k) for k in (52, 104, 157, 209, 261)]
        assert watch_data.five_year_average(s, day) == sum(d.toordinal() for d in want) / 5, day
        assert watch_data.five_year_average(s, day) != _nearest_same_date(s, day), day
    # Around that span both rules agree, as for the week to 11 Dec 2026 (the page's current numbers).
    for day in (dt.date(2026, 12, 11), dt.date(2027, 2, 26), dt.date(2028, 3, 3)):
        assert watch_data.five_year_average(s, day) == _nearest_same_date(s, day), day
    # The picks for the week to 11 Dec 2026, as in EIA's own set: 12 Dec 2025 ... 10 Dec 2021.
    picks = [dt.date(2026, 12, 11) - dt.timedelta(weeks=k) for k in watch_data.EIA_FIVE_YEAR_LAGS]
    assert picks == [dt.date(2025, 12, 12), dt.date(2024, 12, 13), dt.date(2023, 12, 8), dt.date(2022, 12, 9),
                     dt.date(2021, 12, 10)]


def test_passed_release_time_is_not_given_as_next():
    berlin = BERLIN
    before = common.watch_line("CL=F", today=dt.datetime(2026, 12, 23, 16, 0, tzinfo=berlin))
    assert "Released 16 Dec; next Wed 23 Dec, 16:30 Berlin time." in before
    # After 16:30 on release day, the fetch failing: the dated line says the report is not in and gives the next.
    after = common.watch_line("CL=F", today=dt.datetime(2026, 12, 23, 17, 0, tzinfo=berlin))
    assert "422.5m" in after and "The 23 Dec report is not in; next 30 Dec." in after
    assert "next Wed 23 Dec" not in after and "16:30" not in after
    # The same with automatic numbers that still hold the old week, and across a holiday release (Thu 21 Jan, 18:00).
    old = dict(_eia("WCESTUS1"), week=dt.date(2027, 1, 8), release=dt.date(2027, 1, 13))
    at = common.watch_line("CL=F", today=dt.datetime(2027, 1, 21, 17, 0, tzinfo=berlin), auto=old)
    assert "next Thu 21 Jan, 18:00 Berlin time" in at
    late = common.watch_line("CL=F", today=dt.datetime(2027, 1, 21, 18, 30, tzinfo=berlin), auto=old)
    assert "The 21 Jan report is not in; next 27 Jan." in late
