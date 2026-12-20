"""The dated "To watch" lines (common.WATCH): every entry has a checked date and a last day, is hidden after it, and
this test fails once an entry is past its last day, so a stale fact is updated or removed instead of staying on the
page."""
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd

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
    assert common.watch_line("CL=F", today=last + dt.timedelta(days=1)) == ""
    assert common.watch_line("NOPE", today=last) == ""
