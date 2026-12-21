"""One thing, one name (GLOSSARY.md, Rachel: never two names for one thing). Scans the string literals of the page
code for variants the glossary replaced, so a later edit cannot bring one back. Comments and docstrings are not
page text and are skipped; f-strings are read as written in the source, placeholders included."""
import io
import re
import tokenize
from pathlib import Path

import pandas as pd

import common

ROOT = Path(__file__).resolve().parent.parent
FILES = sorted((ROOT / "views").glob("*.py")) + [ROOT / "common.py", ROOT / "power_data.py", ROOT / "app.py"]

_MON = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
# Variant -> why it is banned (the canonical name).
BANNED = {
    r"pre-war level": "the Q4 2025 level (the IEA's own figure is 'the IEA's pre-war baseline')",
    r"pre-Iran-war": "the Q4 2025 level",
    r"before the strikes": "before the Iran war",
    r"/bbl\b": "$/barrel",
    r"\b(?!20\d\d )\d+ dollars\b": "$/barrel or $35; '2011 dollars' only for NREL's cost base",
    r"Basel traffic light": "Basel green / yellow / red zone",
    r"\bbreached\b|one-day breaches|Past breaches|past-breaches": "exception (a day beyond VaR); firing (a check)",
    r"Reject \(miscalibrated\)|'Accept'|\"Accept\"": "Rejects / Does not reject",
    r"Kupiec accepts|not enough to reject": "Kupiec does not reject (accepts a to b)",
    r"🔵 WATCH|'WATCH'": "CAUTION (the only watch is 'To watch')",
    r"\bpct\)": "percentile",
    r"3-year mean": "3-year average",
    r"Daily vol forecast|GARCH volatility now|holding-period vol\b": "GARCH day-10 forecast, current GARCH volatility",
    r"Average Volatility|sample average 30-day": "average 30-day volatility over the selected range",
    r"Correlation vs |comparison asset": "Correlation with <commodity>, the comparison commodity",
    r"Volatility Spike|Unusual Calm|GARCH Forecast More|Correlation Outside|Large \{_lbl\} Change": "check names",
    r"AI (risk )?interpretation": "AI summary of the statistics",
    r"Daily_Return": "Daily return (%)",
    r"Qatar halts LNG; IRGC": "IRGC official: Hormuz closed; Qatar halts LNG",
    r"\"Ceasefire over": "Trump: US-Iran ceasefire is over",
    r"Brent − WTI|Front − ": "Brent minus WTI, Front minus 12th month",
    r"A US crack\b|from the crack and": "the diesel crack spread",
    r"carbon EEX auction|EU allowance auction": "EUA auction price",
    r"Gas-weighted day-ahead|gas-weighted price is": "gas-output-weighted price",
    r"\d0% plant's": "the cost at 50%",
    r"(?<!lean )(?<!German )spark spread": "clean spark spread",
    r"1-in-20 move": "1-in-20 fall",
    r"was exceeded on": "exceptions",
    r"\bthe last price\b": "the close of <date> / the price of <date>",
    r"% on the day|% over 5 days": "1-day change, 5-day change",
    r"Jan-27 future|\} future \(": "TTF Jan-27",
    r"(?<!To )\bWatch: ": "To watch:",
    r"Last hour traded \(Berlin\)|\d UTC\b|\(UTC\)": "Berlin time",
    r"Yahoo's": "Yahoo Finance's",
    r"loses? the (10-day )?loss limit|is lost only|loss limit, lost by": "reaches the 10-day loss limit",
    rf"(?<![\d:.,{{])\b[1-9] ({_MON})\b": "two-digit day (07 Jan 2027)",
    # Round 4 J3 (audit r6/05, r6/08): Market CSV and AI input names, Power units and day names.
    r"Risk Data|daily-loss check": "the Market page's own name; Large 1-day change and Large 5-day change checks",
    r"GARCH daily volatility now|day 10 ahead|selected-period average|current GARCH daily volatility":
        "current GARCH volatility, GARCH day-10 forecast, average 30-day volatility over the selected range",
    r"\bdelivery days\b": "delivery business days (the Power page leaves weekends out)",
    r"[^\"'\d]20\d\dQ[1-4]\b": "Q4 2025",
    r"€/tCO2|EUR/tCO2": "€/t (CSV: EUR/t)",
    r"Volatility of the last 30": "Standard deviation of the last 30 changes (a €/MWh figure, not a volatility)",
    r"excl\. LULUCF|per euro of GDP": "excluding land use; per million euro of GDP",
    r"€\{[^}]*\}/(MWh|t)\b|€\d[\d,.]*/(MWh|t)\b": "number then unit: 69.79 €/MWh",
}


def _literals(path):
    """(line, text) of every string literal in `path` that is not a docstring. An f-string is returned as one piece
    of source text, from its opening quote to its closing one."""
    src = path.read_text(encoding="utf-8")
    offset, pos = {}, 0   # line number -> offset of its first character in src
    for n, ln in enumerate(src.splitlines(keepends=True), start=1):
        offset[n] = pos
        pos += len(ln)
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    out, prev, i = [], None, 0
    fstart = getattr(tokenize, "FSTRING_START", None)
    fend = getattr(tokenize, "FSTRING_END", None)
    while i < len(toks):
        t = toks[i]
        if t.type == tokenize.STRING:
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            doc = ((prev is None or prev.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE))
                   and nxt is not None and nxt.type == tokenize.NEWLINE)
            if not doc:
                out.append((t.start[0], t.string))
        elif fstart is not None and t.type == fstart:
            depth, j = 1, i + 1
            while depth and j < len(toks):
                depth += (toks[j].type == fstart) - (toks[j].type == fend)
                j += 1
            end = toks[j - 1].end
            out.append((t.start[0], src[offset[t.start[0]] + t.start[1]:offset[end[0]] + end[1]]))
            prev = toks[j - 1]
            i = j
            continue
        if t.type not in (tokenize.COMMENT, tokenize.NL):
            prev = t
        i += 1
    return out


def test_no_banned_variant_in_page_text():
    hits = []
    for f in FILES:
        for line, text in _literals(f):
            for rx, why in BANNED.items():
                if re.search(rx, text):
                    hits.append(f"{f.name}:{line}: /{rx}/ -> {why}: {text[:120]!r}")
    assert not hits, "Glossary variants back in the page text:\n" + "\n".join(hits)


def test_scanner_sees_fstrings_and_skips_comments(tmp_path):
    p = tmp_path / "x.py"
    p.write_text('def f():\n    """Docstring with pre-war level."""\n    # comment: pre-war level\n'
                 '    a = f"price €{x:.2f}/MWh"\n    return "Basel traffic light"\n', encoding="utf-8")
    texts = [t for _, t in _literals(p)]
    assert any("€{x:.2f}/MWh" in t for t in texts) and any("Basel traffic light" in t for t in texts)
    assert not any("pre-war level" in t for t in texts)


def test_page_titles_are_the_decided_ones():
    titles = {f.stem: re.findall(r'st\.title\("([^"]+)"\)', f.read_text(encoding="utf-8"))
              for f in (ROOT / "views").glob("*.py")}
    assert titles == {"risk": ["Risk: Prices, VaR and the Book"], "power": ["Power: Clean Spark Spread"],
                      "market": ["Market: Checks and Headlines"]}


T = pd.Timestamp


def test_book_day_sentence_names_the_series_without_a_later_price():
    ttf = pd.Series([1.0, 2.0, 3.0], index=[T("2026-12-16"), T("2026-12-17"), T("2026-12-18")])
    carb = pd.Series([1.0, 2.0, 3.0], index=[T("2026-12-16"), T("2026-12-17"), T("2026-12-21")])
    s = common.book_day_sentence({"TTF Natural Gas": ttf, "EU Carbon ETC": carb}, T("2026-12-17"))
    assert s == ("The book is valued on 17 Dec 2026, the last day every position has a price: EU Carbon ETC has none "
                 "for 18 Dec, TTF Natural Gas none for 21 Dec.")
    # Both priced to the book's day: nothing to explain.
    assert common.book_day_sentence({"TTF Natural Gas": ttf[:2], "EU Carbon ETC": carb[:2]}, T("2026-12-17")) == ""
    # Only one series ahead, two days.
    s = common.book_day_sentence({"TTF Natural Gas": ttf, "EU Carbon ETC": carb[:1]}, T("2026-12-16"))
    assert s.endswith("the last day every position has a price: EU Carbon ETC has none for 17 Dec and 18 Dec.")


def test_price_kind_names_a_session_still_open():
    # CARB.MI on Mon 21 Dec 2026 at 10:07 Berlin time: an intraday price, not the close.
    now = T("2026-12-21 10:07", tz="Europe/Berlin")
    assert common.milan_session_row(T("2026-12-21"), now)
    assert not common.milan_session_row(T("2026-12-21"), T("2026-12-21 18:00", tz="Europe/Berlin"))
    assert not common.milan_session_row(T("2026-12-17"), now)
    assert common.price_kind("CARB.MI", T("2026-12-21").date(), T("2026-12-21"), now) == "Latest price"
    assert common.price_kind("CARB.MI", T("2026-12-21").date(), T("2026-12-17"), now) == "Close"
    assert "not the close" in common.last_value_note("CARB.MI", T("2026-12-21").date(), T("2026-12-21"), now)
    assert common.price_kind("HO=F", T("2026-12-21").date(), T("2026-12-18"), now) == "Settlement"
