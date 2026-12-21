"""Risk page, round 3 of the December 2026 audits (G1): the 60-day backtest verdict, the VaR scale that restores the
expected count, roll-day exceptions, the GARCH path sentence, the first-month curve shape, the [W] rise rule, the
reverse stress covariance, roll days on the crack chart, and page text checked in the source."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import common

SRC = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()


def test_kupiec_on_60_days_accepts_1_to_6():
    assert common.kupiec_accepts(60, 0.05) == (1, 6)
    assert common.kupiec_pof(60, 7, 0.05)[1] < 0.05 and common.kupiec_pof(60, 0, 0.05)[1] < 0.05


def test_top_box_does_not_say_the_var_holds():
    assert "so the VaR holds at present" not in SRC and "Kupiec does not reject (accepts" in SRC
    assert "against an average of" not in SRC          # the average since 2020 is lifted by 2020 and 2022
    assert "was beaten" not in SRC and "breached" not in SRC


def test_scale_to_the_expected_count():
    n = 250
    idx = pd.bdate_range("2025-01-01", periods=n)
    var = pd.Series(1.0, index=idx)
    pnl = pd.Series(0.0, index=idx)
    pnl.iloc[:25] = -np.linspace(1.49, 1.01, 25)
    bt = pd.DataFrame({"PnL": pnl, "VaR95": var})
    s_pass = common.var_scale_to_pass(bt)
    s12 = common.var_scale_to_count(bt, 12)
    assert s12 > s_pass
    assert int((-pnl > s12 * var).sum()) == 12 and int((-pnl > (s12 - 1e-9) * var).sum()) == 13
    assert common.var_scale_to_count(bt, 30) is None       # already at or below 30
    assert "Kupiec stops rejecting at" in SRC and "It passes at" not in SRC


def test_roll_exceptions_count_and_backtest_without_them():
    idx = pd.bdate_range("2026-01-01", periods=250)
    exc = pd.Series(False, index=idx)
    exc.iloc[[5, 30, 60, 90, 120]] = True
    bt = pd.DataFrame({"Exc95": exc})
    rx = common.roll_exceptions(bt, [idx[30], idx[60], idx[61]])
    assert rx["on_roll"] == 2 and rx["n"] == 247 and rx["x"] == 3
    assert rx["p"] == pytest.approx(common.kupiec_pof(247, 3, 0.05)[1])
    assert common.roll_exceptions(bt, None) is None and common.roll_exceptions(bt, [pd.Timestamp("2030-01-01")]) is None


def test_garch_drift_sentence_only_when_the_whole_path_goes_that_way():
    # Brent on 18 Dec 2026: 2.87% now, 2.71% on day 1, 2.72% on day 10, long-run 2.79%. The path falls from now but
    # rises from day 1 towards the long-run level: no "falls because the long-run level is below" (r/27, r/29).
    assert common.garch_drift_explains(2.87, 2.71, 2.72, 2.79) is False
    # TTF: 4.98% now, 4.75% on day 1, 4.97% on day 10, long-run 6.9%: rises from day 1, not from now.
    assert common.garch_drift_explains(4.98, 4.75, 4.97, 6.9) is False
    # A path that rises from now and from day 1 towards a higher long-run level.
    assert common.garch_drift_explains(2.0, 2.05, 2.4, 3.0) is True
    assert common.garch_drift_explains(3.0, 2.9, 2.5, 2.0) is True
    assert common.garch_drift_explains(3.0, 2.9, 2.5, None) is False
    assert "common.garch_drift_explains(current_cond_vol, _d1, _d10, _lr)" in SRC


def test_first_month_against_the_curve():
    # NY Harbor ULSD on 18 Dec 2026: Jan-27 3.3316, Feb-27 3.3354, Dec-27 2.9358 (r/38).
    assert common.first_month_against(3.3316, 3.3354, 2.9358) == "contango"
    assert common.first_month_against(90.02, 87.80, 74.88) == ""                  # Brent: backwardated throughout
    assert common.first_month_against(60.0, 59.0, 65.0) == "backwardation"
    assert common.first_month_against(3.3316, 3.3317, 2.9358) == ""               # a tick is not a shape


def test_large_roll_moves_marks_only_unusual_roll_days():
    idx = pd.bdate_range("2026-01-01", periods=120)
    rng = np.random.default_rng(3)
    s = pd.Series(50 + np.cumsum(rng.normal(0, 0.5, len(idx))), index=idx)
    s.iloc[40:] += 8.0                     # a jump on a roll day
    rolls = [idx[20], idx[40], idx[80]]
    out = common.large_roll_moves(s, rolls)
    assert list(out) == [idx[40]]
    assert len(common.large_roll_moves(s, [])) == 0


def _path(values, start="2019-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_worst_rise_counts_only_from_above_the_10th_percentile():
    # A price that crashes to 20, rebounds 60% from there, then rises 30% from a normal level.
    v = [80.0] * 100 + [20.0] * 20 + [32.0] * 20 + [80.0] * 100 + [104.0] * 20 + [100.0] * 40
    s = common.ten_day_summary(_path(v), "eur")
    assert s["up"] == pytest.approx(0.30) and s["up_from"] == pytest.approx(80.0)
    assert s["up_floor"] == pytest.approx(np.percentile(np.array(v), 10))
    assert s["up_start"] < s["up_end"]
    assert s["k_up"] == pytest.approx(0.30 / (s["sigma"] * np.sqrt(10)))
    # The rise from the floor itself (20 to 40) does not count: only the runs that start above it.
    two = common.ten_day_summary(_path([20.0] * 30 + [40.0] * 30), "eur")
    assert two["up"] == pytest.approx(0.0) and two["up_from"] == pytest.approx(40.0)


def test_reverse_pick_prefers_the_move_nearer_the_data():
    names = ["TTF Natural Gas", "Brent Crude Oil", "EU Carbon ETC"]
    summ = {"TTF Natural Gas": dict(down=-0.576, up=2.08), "Brent Crude Oil": dict(down=-0.511, up=0.43),
            "EU Carbon ETC": dict(down=-0.353, up=0.35)}
    stress = dict(r=np.array([-0.759, -0.007, 0.018]))     # 17 Dec 2026, stress-period covariance (r/19)
    recent = dict(r=np.array([-0.719, -0.056, -0.196]))    # last 3 years' covariance
    assert common.reverse_pick({"stress": stress, "recent": recent}, names, summ) == "recent"
    below = dict(r=np.array([-1.2, 0.0, 0.0]))
    assert common.reverse_pick({"stress": below, "recent": recent}, names, summ) == "recent"
    assert common.reverse_pick({"stress": stress}, names, summ) == "stress"


def test_book_on_a_page_whose_commodity_is_not_held():
    assert 'st.session_state.get("book_gas", _GAS_DEFAULT) == 0' in SRC
    assert '"not held in it (position 0)."' in SRC
    # The line on this page's position was cut (2026-12 audit r/09 cut 3): the P&L caption gives each position.
    assert "position in the book:**" not in SRC


def test_to_watch_hidden_for_a_past_end_date():
    assert "if not _past_end and common.watch_line(ctx.commodity['ticker'])" in SRC


def test_stress_period_comes_before_its_first_use():
    # The stress period is found before its first use; Diversification has its own heading before it (r/09 B4).
    assert SRC.index("_sp = (common.stress_period(") < SRC.index("# ── Diversification check")
    assert SRC.index('st.subheader("Diversification")') < SRC.index('st.subheader("Stress Period")')
    assert SRC.index('st.subheader("Stress Period")') < SRC.index('st.subheader("Hypothetical Scenarios')


def test_methodology_has_no_copper_and_no_pre_war():
    meth = SRC[SRC.index('with st.sidebar.expander("Methodology: Risk page")'):SRC.index('st.title("Risk: Prices, VaR and the Book")')]
    assert "copper" not in meth.lower() and "pre-war" not in meth
    assert "pre-war" not in SRC.replace("prewar", "")


def test_carbon_uses_its_euro_line():
    assert "Every figure on this page is for the ETC's USD share price" not in SRC
    assert common.eur_line("CARB.L") == "CARB.MI" and common.eur_line("KRBN") == "KRBN"
    assert "_EUR_LINE = ctx.is_carbon and common.eur_line(commodity['ticker']) != commodity['ticker']" in SRC


def test_crack_tooltip_contract_months():
    assert "May 26 expired" not in SRC and "May-26 expired at 118.35" in SRC


def test_events_dated_with_two_sources():
    for d, words in (("2026-11-04", "midterms"), ("2026-12-16", "tankers")):
        line = next(l for l in SRC.splitlines() if l.strip().startswith(f'"{d}"'))
        assert words in line
        i = SRC.index(line)
        assert "Two contemporaneous sources" in SRC[i - 500:i]


def test_q4_level_is_the_one_name():
    assert common.Q4_LEVEL == "the Q4 2025 level"
    pos = dict(last=71.69, day=pd.Timestamp("2026-12-18"), hi=103.94, hi_day=pd.Timestamp("2026-10-30"), lo=27.40,
               lo_day=pd.Timestamp("2026-01-05"), ref=31.09)
    assert "131% above the Q4 2025 level (median close, 31.09)" in common.price_position_line(pos)


def test_brent_wti_spread_same_month(monkeypatch):
    days = pd.bdate_range("2025-01-01", "2026-12-18")
    bz = pd.DataFrame({"BZ=F": 80.0, "BZG27.NYM": 90.02}, index=days)
    cl = pd.DataFrame({"CL=F": 75.0, "CLG27.NYM": 80.69}, index=days)
    monkeypatch.setattr(common, "shared_download", lambda t, s: bz if t == "BZ=F" else cl)
    hist = pd.Series(np.linspace(1.0, 9.0, len(days)), index=days)
    monkeypatch.setattr(common, "load_close", lambda t, s, e: (hist + 75.0 if t == "BZ=F" else
                                                               pd.Series(75.0, index=days)))
    monkeypatch.setattr(common, "futures_row_state", lambda d, now=None: 'close')
    out = common.brent_wti_spread(pd.Timestamp("2026-12-18"))
    assert out["month"] == pd.Timestamp("2027-02-01") and out["level"] == pytest.approx(9.33)
    assert out["now"] == pytest.approx(9.0) and out["pct"] > 99 and out["q4"] is not None


def test_one_per_day_keeps_the_last_row_of_a_repeated_date():
    idx = pd.DatetimeIndex(["2026-12-17", "2026-12-18", "2026-12-18"])
    s = pd.Series([1.0, 2.0, 3.0], index=idx)
    out = common.one_per_day(s)
    assert list(out.index) == list(idx[:2]) and out.iloc[-1] == 3.0
    fx = pd.Series([1.10, 1.08, 1.08], index=idx)
    r = common.eur_returns(s, "usd_future", fx)                 # no "cannot reindex on duplicate labels"
    assert r.index.is_unique and len(r) == 2


def test_correlation_help_says_roll_days_are_left_out():
    assert "The contract roll days of either series" in SRC and "common.corr_roll_days(commodity['ticker']" in SRC
