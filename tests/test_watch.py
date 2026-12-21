"""The dated "To watch" lines (common.WATCH): every entry has a checked date and a last day, is hidden after it, and
this test fails once an entry is past its last day, so a stale fact is updated or removed instead of staying on the
page."""
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def test_no_watch_entry_is_past_its_last_day():
    today = pd.Timestamp.now(tz="Europe/Berlin").date()
    stale = {t: last for t, (_, last, _) in common.WATCH.items() if today > last}
    assert not stale, f"To-watch lines past their last day, update or remove them in common.WATCH: {stale}"


def test_watch_entries_are_well_formed():
    assert {"TTF=F", "BZ=F", "CL=F", "HO=F", "CARB.L", "HG=F"} <= set(common.WATCH)
    for t, (checked, last, text) in common.WATCH.items():
        assert isinstance(checked, dt.date) and isinstance(last, dt.date) and checked <= last, t
        assert not re.search("[\u2013\u2014]", text), t          # no en or em dashes on the page
        assert len(text.split()) <= 50, t


def test_watch_line_hidden_after_its_last_day():
    checked, last, text = common.WATCH["CL=F"]
    assert common.watch_line("CL=F", today=last) == f"To watch (checked {checked:%d %b %Y}): {text}"
    # After its last day the computed line takes its place (audit r/32): never the dated text, never empty.
    after = common.watch_line("CL=F", today=last + dt.timedelta(days=1))
    assert after.startswith("To watch: ") and text not in after
    assert common.watch_line("NOPE", today=last) == ""


def test_eia_and_omr_lines_end_on_the_next_release():
    # The dated EIA lines must not outlive the next report (23 Dec 2026), whose date they name.
    for t in ("CL=F", "HO=F"):
        checked, last, text = common.WATCH[t]
        assert last == dt.date(2026, 12, 23) and "Released 16 Dec" in text and "Wed 23 Dec" in text
    assert "nearly 1 mb/d" in common.WATCH["BZ=F"][2]
    assert "Jan or Feb 2027" in common.WATCH["CARB.L"][2] and "supply returns" in common.WATCH["CARB.L"][2]
    assert "quotas" in common.WATCH["HO=F"][2] and "weigh on them" in common.WATCH["HO=F"][2]


def test_eia_next_release_calendar():
    import zoneinfo
    b = zoneinfo.ZoneInfo("Europe/Berlin")
    t = common.eia_next_release(dt.date(2026, 12, 24))
    assert (t.date(), t.strftime("%H:%M")) == (dt.date(2026, 12, 30), "16:30")
    # On a release day before 16:30 that day's report is next; after it, the following week's.
    assert common.eia_next_release(dt.datetime(2026, 12, 30, 9, 0, tzinfo=b)).date() == dt.date(2026, 12, 30)
    assert common.eia_next_release(dt.datetime(2026, 12, 30, 17, 0, tzinfo=b)).date() == dt.date(2027, 1, 6)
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
    if day > dt.date(2026, 12, 23):
        eia = common.watch_line("CL=F", today=day)
        want = {dt.date(2026, 12, 24): "Wed 30 Dec 2026", dt.date(2026, 12, 30): "Wed 30 Dec 2026",
                dt.date(2027, 1, 2): "Wed 06 Jan 2027"}[day]
        assert eia.startswith("To watch: ") and want in eia and "16:30 Berlin" in eia
        assert "distillate" in common.watch_line("HO=F", today=day)
    if day > dt.date(2026, 12, 31):
        assert common.watch_line("TTF=F", today=day) == ("To watch: EU gas storage, which GIE AGSI+ publishes for each "
                                                         "gas day (agsi.gie.eu). Faster storage draws lift TTF.")
    # Carbon and Brent keep their dated lines on these days; their fallbacks after them.
    assert common.watch_line("CARB.L", today=day).startswith("To watch (checked")
    assert common.watch_line("BZ=F", today=day).startswith("To watch (checked")


def test_carbon_and_brent_fallbacks():
    assert "resume on Thu 07 Jan 2027" in common.watch_fallback("CARB.L", dt.date(2027, 1, 5))
    assert common.watch_line("CARB.L", today=dt.date(2027, 1, 8)).startswith("To watch: The results of EEX's")
    assert "next out on 20 Jan 2027" in common.watch_fallback("BZ=F", dt.date(2027, 1, 19))
    assert common.watch_line("BZ=F", today=dt.date(2027, 1, 21)) == (
        "To watch: Gulf oil exports in the IEA's monthly Oil Market Report (iea.org). A faster Gulf recovery adds "
        "supply and weighs on Brent.")
    assert common.watch_fallback("HG=F", dt.date(2027, 1, 5)) == ""
