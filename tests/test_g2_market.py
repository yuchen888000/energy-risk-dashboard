"""Market page changes of 21 Dec 2026 (round 3, G2): carbon judged on its euro line, "close to the line", the base day
of the 5-day change, the same-5-days sentence, the roll line folded as on the Risk page, Brent's left-out roll days,
copper gone from the method, and the unsupported thin-trading warning removed."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

SRC = (ROOT / "views" / "market.py").read_text(encoding="utf-8")
_chg = {"np": np, "pd": pd, "Path": Path, "common": common, "MOVE_LO_PCT": 1, "MOVE_HI_PCT": 99,
        "NEAR_SHARE": float(re.search(r"^NEAR_SHARE = ([0-9.]+)", SRC, re.M).group(1))}
exec(SRC[SRC.index("# ─── Large changes ───"):SRC.index("# ─── End of large changes ───")], _chg)


def _func(name, extra):
    """Exec one top-level function of market.py with the names it needs."""
    m = re.search(rf"^def {name}\(.*?(?=^\S)", SRC, re.S | re.M)
    ns = dict(extra)
    exec(m.group(0), ns)
    return ns[name]


def _check(latest, lo=-4.95, hi=4.74):
    return dict(lo=lo, hi=hi, latest=latest, fires=latest < lo or latest > hi, below=99.5, above=0.5)


def test_near_line_and_verdicts():
    near = _chg["near_line"]
    assert near(_check(5.02)) and near(_check(4.40)) and not near(_check(4.0)) and near(_check(-4.6))
    assert not near(None) and not near(dict(lo=-4.95, hi=4.74, latest=None))
    # 17 Dec 2026, CARB.MI: +5.02% against +4.74%, 6% beyond: close to the line, not a flat Yes.
    s = _chg["unusual_sentence"](_check(5.02), _check(3.15, -10.37, 11.38), "the 3 years to 17 Dec 2026",
                                 "On the euro line (CARB.MI, 26.89 EUR), ")
    assert s.startswith("**Is this move unusual? Close to the line: the 1-day change is just beyond it.** On the "
                        "euro line (CARB.MI, 26.89 EUR), the 1-day change (+5.02%)")
    # Bands only for the change that is flagged; the 5-day band stays in the table.
    assert "a 1-day change below -4.95% or above +4.74%." in s and "+11.38%" not in s
    s = _chg["unusual_sentence"](_check(4.40), _check(1.0, -10.37, 11.38), "x")
    assert "Close to the line: the 1-day change is just inside it.**" in s
    s = _chg["unusual_sentence"](_check(1.0), _check(1.0, -10.37, 11.38), "x")
    assert "Is this move unusual? No.**" in s and s.endswith("1st or 99th percentile.")
    s = _chg["unusual_sentence"](_check(9.0), _check(1.0, -10.37, 11.38), "x")
    assert "Is this move unusual? Yes, the 1-day change.**" in s
    assert not re.search("[\u2013\u2014]", s)


def test_base_day_sentence():
    f = _func("base_day_sentence", {"pd": pd, "BASE_MOVE": 3.0,
                                    "_pct": lambda a, b: common.pct_change_defined(float(a), float(b))})
    # Brent Feb-27, 9 to 18 Dec 2026 (yfinance BZG27): 11 Dec fell 6.00%, the 5 days to 18 Dec rose 6.19%.
    idx = pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16",
                          "2026-12-17", "2026-12-18"])
    p = pd.Series([89.0, 90.18, 84.77, 84.10, 83.17, 86.18, 89.66, 90.02], index=idx)
    s = f(p, (90.02 / 84.77 - 1) * 100)
    assert s == (" The 5-day rise starts from 11 Dec, a day that fell 6.00%, so it is mostly a recovery: against "
                 "10 Dec the price is -0.18%.")
    # Same direction (TTF to 18 Dec: 11 Dec fell 4.45%, 5 days -3.98%): no "recovery", the change from the day before.
    p2 = p.copy()
    p2.iloc[-1] = 80.0
    assert "a day that fell 6.00%; against 10 Dec the price is" in f(p2, (80.0 / 84.77 - 1) * 100)
    # A base day that moved 3% or less: nothing.
    p3 = p.copy()
    p3.iloc[2] = 88.0
    assert f(p3, 1.0) == "" and f(p, None) == ""


def test_carbon_checks_use_the_euro_line():
    assert common.eur_line("CARB.L") == "CARB.MI"
    # The whole page switches to the euro line, as the Risk page does (one carbon price on every page).
    assert "commodity = dict(commodity, ticker=common.eur_line(commodity['ticker']), unit=\"EUR\")" in SRC
    assert "COMPARE_TICKER = common.eur_line(ctx.compare_ticker)" in SRC
    assert "_vs = common.vol_summary(core, name=check_name" in SRC
    assert "no trade that day" in SRC


def test_thin_trading_line_has_no_volatility_claim():
    csrc = (ROOT / "common.py").read_text(encoding="utf-8")
    assert "can read low" not in csrc and "can read low" not in SRC


def test_roll_line_folds_as_on_the_risk_page():
    blk = SRC[SRC.index("_roll_line = common.roll_line(CHECK_TICKER"):SRC.index("def garch_10d_path")]
    assert "abs(float(_adj_v) - float(latest_vol)) * common.ANNUAL > 1" in blk


def test_brent_note_names_left_out_roll_days():
    assert "Left out as roll days, though beyond the 1-day band: " in SRC
    assert "Part of each move is the gap between two contracts." in SRC


def test_no_copper_in_market_method_or_visible_notes():
    method = SRC[SRC.index('with st.sidebar.expander("Methodology: Market page")'):SRC.index('st.title(')]
    assert "copper" not in method.lower()
    close = SRC[SRC.index("corr_close_note = ("):SRC.index("checks = []")]
    assert "copper" not in close.lower()


def test_same_window_sentences_are_wired():
    # One sentence per commodity from prices the page loads: TTF against Brent and carbon, diesel split into Brent and
    # the crack spread, Brent and WTI with the same-month spread; on the 5 days judged.
    for frag in ("Same 5 days: Brent", "so gas moved", "In $/barrel, diesel moved", "the diesel crack \"\n",
                 "Brent minus WTI, both"):
        assert frag.replace('"\n', '') in SRC
    assert "_why5 = (why_sentence(commodity['ticker'], _judged_px" in SRC
    # The diesel split adds up: diesel's change in $/barrel = Brent's + the crack spread's (common.crack_spread).
    ho = pd.Series([3.2290, 3.3316], index=pd.to_datetime(["2026-12-11", "2026-12-18"]))
    bz = pd.Series([84.77, 90.02], index=ho.index)
    cr = common.crack_spread(ho, bz)
    d_ho = (ho.iloc[1] - ho.iloc[0]) * common.GALLONS_PER_BARREL
    assert abs(d_ho - ((bz.iloc[1] - bz.iloc[0]) + (cr.iloc[1] - cr.iloc[0]))) < 1e-9
