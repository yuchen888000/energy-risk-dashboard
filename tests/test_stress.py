"""Offline tests of the Risk page's stress tests (spec of 23 Nov 2026, third version): the parametric comparison of
correlations, the FRTB scenarios and the nearest-correlation repair, the diversification alert, the euro
conversion, the fixed-quantity scenario replay, the 10-day moves and the borrowed severity, the conditional
moves, the reverse stress test and the page text.

Run from the repository root with `python -m pytest tests/`. Synthetic data with answers worked out by hand, no
network. The dates of the 2008 and 2020 scenario windows were checked against Yahoo Finance's BZ=F on
23 Nov 2026 with common.scenario_end (2008-09-15 to 2008-10-27, 2020-03-06 to 2020-03-31);
test_scenario_windows_follow_the_rule repeats that check when RUN_NETWORK_TESTS=1.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

Z = common.Z95


# ─── Parametric VaR, no-diversification VaR and the pair attribution ───
def test_param_var_identity_and_ones():
    w, s = np.array([10e6, 3e6]), np.array([0.02, 0.01])
    assert common.param_var(w, s, np.eye(2)) == pytest.approx(Z * np.sqrt((w ** 2 * s ** 2).sum()))
    assert common.param_var(w, s, np.ones((2, 2))) == pytest.approx(common.no_div_var(w, s))


def test_no_div_var_with_a_short_needs_the_sign_matrix():
    w, s = np.array([10e6, -5e6, 3e6]), np.array([0.05, 0.035, 0.018])
    sign = np.sign(np.outer(w, w))
    assert common.param_var(w, s, sign) == pytest.approx(common.no_div_var(w, s))
    assert common.param_var(w, s, np.ones((3, 3))) < common.no_div_var(w, s) - 1e5


def test_pair_deltas_sum_to_the_change_in_variance():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(400, 4))
    c_old = np.corrcoef(a[:250], rowvar=False)
    c_new = np.corrcoef(a[-30:], rowvar=False)
    w, s = np.array([4e6, -2e6, 1e6, 3e6]), np.array([0.02, 0.03, 0.01, 0.015])
    d = common.pair_deltas(w, s, c_new, c_old)
    lhs = sum(d.values())
    rhs = (common.param_var(w, s, c_new) ** 2 - common.param_var(w, s, c_old) ** 2) / Z ** 2
    assert lhs == pytest.approx(rhs, rel=1e-9)


# ─── FRTB scenarios and the nearest correlation matrix ───
def test_frtb_scenarios_by_hand():
    c = np.array([[1, 0.9], [0.9, 1.0]])
    hi, _ = common.frtb_corr(c, "high")
    lo, _ = common.frtb_corr(c, "low")
    assert hi[0, 1] == pytest.approx(1.0)
    assert lo[0, 1] == pytest.approx(max(0.8, 0.675))
    neg = np.array([[1, -0.9], [-0.9, 1.0]])
    hi_n, _ = common.frtb_corr(neg, "high")
    assert hi_n[0, 1] == pytest.approx(-1.0)          # 1.25 x -0.9 = -1.125, floored at -1
    lo_n, _ = common.frtb_corr(neg, "low")
    assert lo_n[0, 1] == pytest.approx(max(2 * -0.9 - 1, 0.75 * -0.9))


def test_high_scenario_repair_gives_a_correlation_matrix():
    c = np.array([[1, 0.7, 0.7], [0.7, 1, 0.0], [0.7, 0.0, 1]])
    assert np.linalg.eigvalsh(c).min() > 0
    hi, repaired = common.frtb_corr(c, "high")
    assert repaired
    assert np.linalg.eigvalsh(hi).min() >= -1e-10
    assert np.allclose(np.diag(hi), 1.0)
    assert np.allclose(hi, hi.T)
    raw = c.copy()
    raw[~np.eye(3, dtype=bool)] = np.clip(1.25 * c[~np.eye(3, dtype=bool)], -1, 1)
    # Closer to the raw scenario than the identity, which is also a correlation matrix.
    assert np.linalg.norm(hi - raw) < np.linalg.norm(np.eye(3) - raw)


def test_nearest_corr_leaves_a_correlation_matrix_alone():
    c = np.array([[1, 0.3, -0.2], [0.3, 1, 0.1], [-0.2, 0.1, 1]])
    assert np.allclose(common.nearest_corr(c), c, atol=1e-10)


# ─── Diversification alert ───
def _three_assets(n=1100, jump=0.9, base=0.2, seed=5):
    """A and B with correlation `base`, then `jump` over the last 30 days; C independent and small."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    z = rng.normal(size=(n, 3))
    a = z[:, 0]
    rho = np.where(np.arange(n) >= n - 30, jump, base)
    b = rho * a + np.sqrt(1 - rho ** 2) * z[:, 1]
    return pd.DataFrame({"A": 0.02 * a, "B": 0.02 * b, "C": 0.01 * z[:, 2]}, index=idx)


def test_warning_for_two_longs_and_the_pair_named():
    r = _three_assets()
    pos = {"A": 10e6, "B": 8e6, "C": 1e6}
    dc = common.diversification_check(r, pos)
    assert dc["warning"]
    assert {dc["pairs"][0]["a"], dc["pairs"][0]["b"]} == {"A", "B"}
    kind, text = common.diversification_box(dc, pos)
    assert kind == "warning" and "A and B" in text and "A long and B long" in text
    assert "higher correlation raises" in text


def test_no_warning_for_a_long_and_a_short_and_favourable_sentence():
    r = _three_assets()
    pos = {"A": 10e6, "B": -8e6, "C": 1e6}
    dc = common.diversification_check(r, pos)
    assert not dc["warning"] and not dc["watch"]
    fav = common.favourable_pairs_sentence(dc, pos)
    assert "A and B" in fav and "helps diversification" in fav


def test_largest_contributor_is_by_variance_not_by_correlation_change():
    # A-B correlation jumps the most, but the positions in B are tiny; A-C moves less with large positions.
    rng = np.random.default_rng(11)
    n = 1100
    idx = pd.bdate_range("2021-01-04", periods=n)
    z = rng.normal(size=(n, 3))
    last = np.arange(n) >= n - 30
    a = z[:, 0]
    b = np.where(last, 0.95, 0.0) * a + np.sqrt(1 - np.where(last, 0.95, 0.0) ** 2) * z[:, 1]
    c = np.where(last, 0.6, 0.2) * a + np.sqrt(1 - np.where(last, 0.6, 0.2) ** 2) * z[:, 2]
    r = pd.DataFrame({"A": 0.02 * a, "B": 0.02 * b, "C": 0.02 * c}, index=idx)
    dc = common.diversification_check(r, {"A": 10e6, "B": 0.2e6, "C": 10e6})
    assert {dc["pairs"][0]["a"], dc["pairs"][0]["b"]} == {"A", "C"}


def test_short_history_is_not_judged():
    r = _three_assets(n=260 + 100)
    dc = common.diversification_check(r, {"A": 10e6, "B": 8e6}, n_hist=750, min_hist=250)
    assert dc["n_hist"] == 360 - 250 + 1 and not dc["judged"]
    assert common.diversification_box(dc, {"A": 10e6, "B": 8e6}) == (None, "")


def test_one_position_gives_no_check():
    assert common.diversification_check(_three_assets(), {"A": 1e6}) is None


def test_v250_is_z_times_the_pnl_standard_deviation():
    r = _three_assets()
    pos = {"A": 10e6, "B": -5e6, "C": 3e6}
    dc = common.diversification_check(r, pos)
    pnl = common.book_pnl(r.tail(250), pos)
    assert dc["v250"] == pytest.approx(Z * pnl.std(ddof=1), rel=1e-9)


# ─── Euro conversion ───
def test_fund_conversion_removes_the_exchange_rate():
    idx = pd.bdate_range("2024-01-01", periods=5)
    x = pd.Series([1.10, 1.12, 1.09, 1.09, 1.15], index=idx)   # irregular, so a one-day lag shows
    usd = 20.0 * x                                             # euro price constant, USD line = euro x X
    assert np.allclose(common.eur_returns(usd, "usd_fund", x).dropna(), 0.0)


def test_fund_and_future_by_hand():
    idx = pd.bdate_range("2024-01-01", periods=2)
    x = pd.Series([1.10, 1.00], index=idx)
    p = pd.Series([100.0, 110.0], index=idx)
    assert common.eur_returns(p, "usd_fund", x).iloc[-1] == pytest.approx(0.21)          # 1.1 x 1.1 - 1
    f = pd.Series([80.0, 88.0], index=idx)
    assert 1e6 * common.eur_returns(f, "usd_future", x).iloc[-1] == pytest.approx(110_000)
    flat = pd.Series([80.0, 80.0], index=idx)
    assert common.eur_returns(flat, "usd_future", x).iloc[-1] == pytest.approx(0.0)


def test_missing_exchange_rate_gives_no_return():
    idx = pd.bdate_range("2024-01-01", periods=3)
    x = pd.Series([1.10, np.nan, 1.00], index=idx)
    r = common.eur_returns(pd.Series([80.0, 81.0, 82.0], index=idx), "usd_future", x)
    assert r.isna().iloc[1] and r.isna().iloc[2]


# ─── Scenario windows and the fixed-quantity replay ───
def _path(values, start="2020-03-02"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_scenario_end_rule():
    v = list(np.linspace(100, 90, 40))
    v[11] = 50.0                                      # lowest close on day 12
    assert common.scenario_end(_path(v), "2020-03-02") == _path(v).index[11]
    v2 = list(np.linspace(100, 80, 40))
    v2[34] = 10.0                                     # lowest on day 35: outside the 30 days
    assert common.scenario_end(_path(v2), "2020-03-02") == _path(v2).index[29]
    v3 = list(np.linspace(100, 80, 40))
    v3[29], v3[30] = 5.0, 1.0                         # day 30 is counted, day 31 is not
    assert common.scenario_end(_path(v3), "2020-03-02") == _path(v3).index[29]


def _scenarios_from_page():
    """SCENARIOS as written in views/risk.py (the page cannot be imported without running it)."""
    import ast
    src = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SCENARIOS":
            return ast.literal_eval(node.value)
    raise AssertionError("SCENARIOS not found")


def test_page_scenarios_are_the_gas_and_carbon_book_windows():
    """The windows set by Brent's prices (2008, 2020, February 2022) are not used for the gas and carbon book."""
    sc = {d["name"]: d for d in _scenarios_from_page()}
    assert list(sc) == ["August 2022 gas peak", "Fall from the August 2022 peak", "2026 Iran war",
                        "2026 US-Iran ceasefire"]
    assert (sc["Fall from the August 2022 peak"]["first"],
            sc["Fall from the August 2022 peak"]["last"]) == ("2022-08-29", "2022-10-10")
    assert "Brent" not in " ".join(d["why"] for d in sc.values())


@pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="needs Yahoo Finance")
def test_scenario_windows_follow_the_rule():
    """The fall from the August 2022 peak starts the trading day after TTF's record close and ends at TTF's lowest
    close in its first 30 trading days, read the way the page reads TTF (common.long_close)."""
    ttf = common.long_close("TTF=F", pd.Timestamp("2026-12-16").date())
    d = {x["name"]: x for x in _scenarios_from_page()}["Fall from the August 2022 peak"]
    assert ttf.dropna().idxmax() == pd.Timestamp("2022-08-26")
    assert ttf.dropna().index[ttf.dropna().index > pd.Timestamp("2022-08-26")][0] == pd.Timestamp(d["first"])
    assert common.scenario_end(ttf, d["first"]) == pd.Timestamp(d["last"])


def test_replay_fixed_quantity_through_a_negative_price():
    base = _path([20.0, 18.27, -37.63, 10.01], start="2020-04-16")
    fx = pd.Series(1.0, index=base.index)
    res = common.replay_fixed({"WTI": base}, {"WTI": "usd_future"}, fx, {"WTI": 1e6},
                              "2020-04-17", "2020-04-21")
    # Quantity 1e6 / 20 bought at the 16 Apr close; P&L = quantity x (10.01 - 20).
    assert res["book"] == pytest.approx(1e6 / 20 * (10.01 - 20.0))
    assert res["worst_pnl"] == pytest.approx(1e6 / 20 * (-37.63 - 18.27))


def test_replay_future_with_exchange_rate():
    p = _path([80.0, 88.0], start="2024-01-01")
    x = pd.Series([1.10, 1.00], index=p.index)
    res = common.replay_fixed({"Brent": p}, {"Brent": "usd_future"}, x, {"Brent": 1e6}, "2024-01-02", "2024-01-02")
    assert res["book"] == pytest.approx(110_000)


def test_replay_reports_a_missing_position():
    oil = _path(list(np.linspace(100, 60, 25)), start="2008-09-01")
    gas = _path(list(np.linspace(20, 30, 10)), start="2017-10-23")
    fx = pd.Series(1.0, index=oil.index.union(gas.index))
    res = common.replay_fixed({"Oil": oil, "Gas": gas}, {"Oil": "eur", "Gas": "eur"}, fx,
                              {"Oil": -5e6, "Gas": 10e6}, "2008-09-15", "2008-10-03")
    assert res["missing_held"] == ["Gas"] and "book" not in res
    assert res["inst"]["Oil"]["pnl"] == pytest.approx(-5e6 * (oil.loc["2008-10-03"] / oil.loc["2008-09-12"] - 1))


# ─── Conditional moves and the estimate of a missing leg ───
def _cov3():
    s = np.array([0.03, 0.02, 0.025])
    c = np.array([[1, 0.6, 0.3], [0.6, 1, 0.4], [0.3, 0.4, 1]])
    return np.outer(s, s) * c * 10


def test_conditional_moves_by_hand():
    names = ["a", "b", "c"]
    m = common.conditional_moves(_cov3(), names, {"a": -0.25})
    assert m["b"] == pytest.approx(-0.10, abs=1e-12)        # 0.6 x (0.02 / 0.03) x -0.25
    assert m["c"] == pytest.approx(-0.0625, abs=1e-12)      # 0.3 x (0.025 / 0.03) x -0.25
    m2 = common.conditional_moves(_cov3(), names, {"a": 0.30, "b": 0.20})
    assert m2["c"] == pytest.approx(0.109375, abs=1e-12)


def test_estimate_missing_uses_the_longest_common_history():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2017-01-02", periods=1500)
    a = rng.normal(0, 0.02, 1500)
    b = 0.5 * (0.03 / 0.02) * a + rng.normal(0, 0.03 * np.sqrt(0.75), 1500)
    daily = pd.DataFrame({"oil": a, "gas": b}, index=idx)
    daily.loc[:idx[700], "gas"] = np.nan                         # gas starts later
    e = common.estimate_missing(daily, {"oil": -0.10}, "gas")
    assert e["start"] == idx[701] and e["n"] == 799
    assert e["ret"] == pytest.approx(-0.075, abs=0.02)           # 0.5 x 1.5 x -0.10


# ─── 10-day moves and borrowed severity ───
def test_ten_day_moves_find_the_worst_fall_and_skip_long_spans():
    idx = pd.bdate_range("2020-01-01", periods=60)
    p = pd.Series(100.0, index=idx)
    p.iloc[20:31] = np.linspace(100, 60, 11)       # a 40% fall over 10 rows ending at row 30
    p.iloc[31:] = 60.0
    mv = common.ten_day_moves(p, "eur")
    assert mv.min() == pytest.approx(-0.40) and mv.idxmin() == idx[30]
    gap = p.copy()
    gap.index = list(idx[:25]) + list(idx[25:] + pd.Timedelta(days=30))   # a hole inside the falling run
    gap.index = pd.DatetimeIndex(gap.index)
    assert common.ten_day_moves(gap, "eur").min() > -0.40


def test_ten_day_span_limit_is_inclusive():
    idx = pd.DatetimeIndex(pd.bdate_range("2020-01-06", periods=10).tolist() + [pd.Timestamp("2020-01-24")])
    p = pd.Series(np.linspace(100, 90, 11), index=idx)       # 18 calendar days from first to last close
    assert len(common.ten_day_moves(p, "eur")) == 1
    idx2 = pd.DatetimeIndex(pd.bdate_range("2020-01-06", periods=10).tolist() + [pd.Timestamp("2020-01-25")])
    assert len(common.ten_day_moves(pd.Series(np.linspace(100, 90, 11), index=idx2), "eur")) == 0


def test_ten_day_moves_skip_non_positive_prices_and_convert_futures():
    idx = pd.bdate_range("2020-04-01", periods=12)
    p = pd.Series(np.linspace(20, 10, 12), index=idx)
    p.iloc[5] = -5.0
    assert common.ten_day_moves(p, "usd_future", pd.Series(1.0, index=idx)).empty
    q = pd.Series([80.0] * 10 + [88.0], index=pd.bdate_range("2024-01-01", periods=11))
    x = pd.Series([1.10] * 10 + [1.00], index=q.index)
    assert common.ten_day_moves(q, "usd_future", x).iloc[0] == pytest.approx(0.11)


def _summ(sigma, up, down):
    sq = sigma * np.sqrt(10)
    return dict(sigma=sigma, up=up, down=down, k_up=up / sq, k_down=abs(down) / sq)


def test_borrowed_severity_by_hand():
    ref = _summ(0.02, 6 * 0.02 * np.sqrt(10), -6 * 0.02 * np.sqrt(10))         # k_ref = 6
    small = _summ(0.01, 3 * 0.01 * np.sqrt(10), -3 * 0.01 * np.sqrt(10))       # own k = 3
    big = _summ(0.01, 8 * 0.01 * np.sqrt(10), -8 * 0.01 * np.sqrt(10))         # own k = 8
    out, capped = common.severity_shocks({"Brent Crude Oil": ref, "s": small, "b": big}, short=("s", "b"))
    assert out["s"]["up"] == (pytest.approx(6 * 0.01 * np.sqrt(10)), "B")
    assert out["s"]["down"] == (pytest.approx(-6 * 0.01 * np.sqrt(10)), "B")
    assert out["b"]["up"][1] == "W" and out["b"]["down"][1] == "W" and not capped


def test_borrowed_fall_of_100_percent_or_more_is_not_used():
    ref = _summ(0.02, 0.3, -6.7 * 0.02 * np.sqrt(10))
    vol = _summ(0.05, 1.0, -0.576)
    out, capped = common.severity_shocks({"Brent Crude Oil": ref, "TTF": vol}, short=("TTF",))
    assert capped == ["TTF"] and out["TTF"]["down"] == (-0.576, "W")


# ─── Reverse stress test ───
def test_reverse_stress_is_the_minimum_distance():
    cov = _cov3()
    w = np.array([10e6, -5e6, 3e6])
    L = 7.5e6
    rv = common.reverse_stress(cov, w, L)
    assert w @ rv["r"] == pytest.approx(-L, rel=1e-12)
    assert rv["pnl"].sum() == pytest.approx(-L, rel=1e-12)
    inv = np.linalg.inv(cov)
    opt = minimize(lambda r: r @ inv @ r, np.full(3, -0.1), method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda r: w @ r + L}], options={"ftol": 1e-14})
    assert np.allclose(opt.x, rv["r"], atol=1e-6)
    assert np.sqrt(rv["r"] @ inv @ rv["r"]) == pytest.approx(rv["d"])
    # Any other scenario with the same loss is further away: r'S^-1 r = d*^2 + (r - r*)' S^-1 (r - r*).
    rng = np.random.default_rng(0)
    for _ in range(200):
        e = rng.normal(size=3)
        e -= w * (w @ e) / (w @ w)                    # a direction inside the constraint plane
        r = rv["r"] + 0.05 * e
        assert r @ inv @ r == pytest.approx(rv["d"] ** 2 + (r - rv["r"]) @ inv @ (r - rv["r"]), rel=1e-10)


def test_reverse_stress_with_a_diagonal_covariance():
    s2 = np.array([0.04, 0.01])
    w = np.array([2.0, 3.0])
    rv = common.reverse_stress(np.diag(s2), w, 1.0)
    assert np.allclose(rv["r"] / (w * s2), rv["r"][0] / (w[0] * s2[0]))


def test_mahalanobis_of_joint_moves():
    cov = np.diag([0.04, 0.01])
    assert common.mahalanobis(np.array([[0.2, 0.0], [0.0, 0.2]]), cov) == pytest.approx([1.0, 2.0])


# ─── Hypothetical rows ───
def test_hypothetical_rows_single_factor_and_narratives():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2021-10-01", periods=250)
    z = rng.normal(size=(250, 2))
    rets = pd.DataFrame({"TTF Natural Gas": 0.05 * z[:, 0], "EU Carbon ETC": 0.02 * (0.3 * z[:, 0] + z[:, 1])},
                        index=idx)
    shocks = {k: dict(up=(0.5, "W"), down=(-0.4, "W")) for k in rets}
    pos = {"TTF Natural Gas": 10e6, "EU Carbon ETC": 2e6}
    rows = common.hypothetical_rows(shocks, rets, pos, "EU Carbon ETC", True)
    # Both positions long: only the falls, which lose; no joint row without a real joint window.
    assert [r["name"] for r in rows] == ["TTF Natural Gas fall", "EU Carbon ETC fall"]
    assert rows[0]["pnl"] == pytest.approx(-4e6) and rows[1]["pnl"] == pytest.approx(-0.8e6)
    joint = {"TTF Natural Gas": -0.3, "EU Carbon ETC": -0.1}
    rows = common.hypothetical_rows(shocks, rets, pos, "EU Carbon ETC", True, joint=joint)
    j = next(r for r in rows if r["name"] == "TTF Natural Gas and EU Carbon ETC fall")
    assert j["moves"] == {"TTF Natural Gas": (-0.3, "J"), "EU Carbon ETC": (-0.1, "J")}
    assert j["pnl"] == pytest.approx(-3.2e6) and j["bound"] == pytest.approx(-4.8e6)
    # A carbon proxy fund is not an allowance price: no joint row.
    assert all(r["name"] != j["name"]
               for r in common.hypothetical_rows(shocks, rets, pos, "EU Carbon ETC", False, joint=joint))
    # A short position's rise is a loss and gets its row.
    rows = common.hypothetical_rows(shocks, rets, {"TTF Natural Gas": -10e6}, "EU Carbon ETC", True)
    assert [r["name"] for r in rows] == ["TTF Natural Gas rise"]


# ─── Page text: no forecasts, no dashes, no semicolons ───
FORBIDDEN = re.compile(r"\b(will|likely|may|might|expected to|could)\b|[—–−;]", re.IGNORECASE)


def _texts():
    r = _three_assets()
    out = []
    for pos in ({"A": 10e6, "B": 8e6, "C": 1e6}, {"A": 10e6, "B": -8e6, "C": 1e6}):
        dc = common.diversification_check(r, pos)
        out.append(common.diversification_box(dc, pos)[1])
        out.append(common.favourable_pairs_sentence(dc, pos))
        for p in dc["pairs"]:
            out.append(common.pair_sentence(p, pos))
    # A CAUTION box: one adverse pair, no WARNING.
    dc = common.diversification_check(r, {"A": 10e6, "B": 8e6, "C": 1e6})
    dc = dict(dc, warning=False, watch=True)
    dc["pairs"] = [dict(p, adverse=True, side="above") for p in dc["pairs"][:1]]
    out.append(common.diversification_box(dc, {"A": 10e6, "B": 8e6, "C": 1e6})[1])
    rv = common.reverse_stress(_cov3(), np.array([10e6, -5e6, 3e6]), 30e6)
    for worst in (dict(name="X", type="historical", horizon="18 trading days", pnl=-9e6, days=18),
                  dict(name="Y", type="single factor", horizon="10 days", pnl=-2e6, days=10)):
        out += common.summary_lines(worst, 2, 7.5e6, True, rv, ["a", "b", "c"], 5.2,
                                    pd.Timestamp("2022-03-08"))
    return [t for t in out if t]


def test_text_has_no_forecast_words_dashes_or_semicolons():
    for t in _texts():
        assert not FORBIDDEN.search(t), (FORBIDDEN.search(t).group(0), t)


def test_summary_lines_above_and_below():
    worst = dict(name="Y", type="single factor", horizon="10 days", pnl=-5.76e6, days=10)
    below = common.summary_lines(worst, 0, 7.5e6, False, None, [], 0, None)
    assert below == ["Worst 10-day scenario: Y (single factor), book P&L -€5.76m, 77% of the 10-day loss limit "
                     "(€7.5m)."]
    above = common.summary_lines(dict(worst, pnl=-9e6), 2, 7.5e6, True, None, [], 0, None)
    assert above[0].endswith("120% of the 10-day loss limit (€7.5m, example values), above it by €1.50m.")
    assert "2 historical scenarios are left out" in above[1]


def test_summary_says_when_the_loss_is_out_of_reach():
    # Long only and smaller than the loss: one sentence, no moves beyond -100% (2026-12 audit r2/44).
    rv = common.reverse_stress(_cov3(), np.array([1e6, 0.1e6, 0.1e6]), 30e6)
    line = common.summary_lines(None, 0, 30e6, False, rv, ["a", "b", "c"], 5.0,
                                pd.Timestamp("2022-03-08"))[0]
    assert line == ("The book is long only, €1.2m in all, so with fixed quantities no move reaches the €30.0m 10-day "
                    "loss limit.")
    assert "%" not in line
    # Long and short, a leg below -100% along the most plausible direction (WTI long, Brent short).
    cov = np.array([[0.04, 0.018], [0.018, 0.01]])              # vols 0.2 and 0.1, correlation 0.9
    rv = common.reverse_stress(cov, np.array([10e6, -10e6]), 7.5e6)
    assert rv["r"][0] <= -1
    s = common.reverse_unreachable(["WTI Crude Oil", "Brent Crude Oil"], rv)
    # A short leg can still lose the limit by rising alone (2026-12 audit r/34): WTI +10, Brent -10, Brent +75%.
    assert s == ("Along the most plausible direction, losing €7.5m needs WTI Crude Oil to fall by 100% or more, "
                 "which no price can do with fixed quantities. The short Brent Crude Oil position loses it alone if "
                 "Brent Crude Oil rises +75%, the other positions unchanged.")
    alt = common.reverse_short_leg(["WTI Crude Oil", "Brent Crude Oil"], rv)
    assert alt["alone"] == "Brent Crude Oil" and list(alt["r"]) == [0.0, 0.75]
    assert sum(alt["pnl"]) == pytest.approx(-7.5e6)
    summ = {"Brent Crude Oil": dict(up=0.43, up_end=pd.Timestamp("2026-03-13"), down=-0.51,
                                    down_end=pd.Timestamp("2020-03-18"))}
    assert common.reverse_unreachable(["WTI Crude Oil", "Brent Crude Oil"], rv, summ).endswith(
        "That is beyond its worst 10-day rise in the data (+43.0%).")
    # A long-only book has no short leg to lose it.
    assert common.reverse_short_leg(["a", "b", "c"], common.reverse_stress(_cov3(), np.array([1e6, 0.1e6, 0.1e6]),
                                                                           30e6)) is None
    rv = common.reverse_stress(_cov3(), np.array([10e6, -5e6, 3e6]), 7.5e6)
    assert common.reverse_unreachable(["a", "b", "c"], rv) == ""


# ─── Checks that tell a right implementation from a wrong one (from the code review of 23 Nov 2026) ───
def _independent_check(r, pos, stress=None, window=250, short=30, n_hist=750):
    """The diversification check written out again, day by day, without the library function."""
    names = list(pos)
    X = r[names].dropna().values
    w = np.array([pos[k] for k in names])
    n = len(X)
    k = min(n_hist, n - window + 1)
    ratios, pair = [], {(0, 1): [], (0, 2): [], (1, 2): []}
    for t in range(n - k, n):
        blk = X[t - window + 1:t + 1]
        s_t = blk.std(axis=0, ddof=1)
        ca, cb = np.corrcoef(blk, rowvar=False), np.corrcoef(X[t - short + 1:t + 1], rowvar=False)
        ratios.append(np.sqrt((w * s_t) @ cb @ (w * s_t)) / np.sqrt((w * s_t) @ ca @ (w * s_t)) - 1)
        for p in pair:
            pair[p].append(cb[p])
    return np.array(ratios), {p: np.percentile(v, [5, 95]) for p, v in pair.items()}


def test_history_thresholds_match_an_independent_calculation():
    r = _three_assets(seed=9)
    pos = {"A": 10e6, "B": -4e6, "C": 6e6}
    dc = common.diversification_check(r, pos)
    ratios, ranges = _independent_check(r, pos)
    assert dc["n_hist"] == len(ratios) == 750
    assert dc["p95"] == pytest.approx(np.percentile(ratios, 95), rel=1e-12)
    assert dc["ratio"] == pytest.approx(ratios[-1], rel=1e-9)
    names = list(pos)
    for p in dc["pairs"]:
        i, j = sorted((names.index(p["a"]), names.index(p["b"])))
        assert (p["lo"], p["hi"]) == pytest.approx(tuple(ranges[(i, j)]), rel=1e-12)


def test_warning_needs_the_95th_percentile():
    r = _three_assets(seed=9)
    pos = {"A": 10e6, "B": -4e6, "C": 6e6}
    ratios, _ = _independent_check(r, pos)
    dc = common.diversification_check(r, pos)
    assert dc["warning"] == (ratios[-1] > np.percentile(ratios, 95))
    # A ratio between the 90th and the 95th percentile is no WARNING.
    fake = dict(dc, ratio=float(np.percentile(ratios, 92)))
    assert not (fake["ratio"] > dc["p95"])


def test_stress_frtb_and_pair_values_match_by_hand():
    r = _three_assets(seed=9)
    pos = {"A": 10e6, "B": -4e6, "C": 6e6}
    stress = dict(start=r.index[100], end=r.index[349])
    dc = common.diversification_check(r, pos, stress=stress)
    X = r.values
    w = np.array(list(pos.values()))
    s = X[-250:].std(axis=0, ddof=1)
    cs = np.corrcoef(r.loc[stress["start"]:stress["end"]].values, rowvar=False)
    assert dc["vstress"] == pytest.approx(Z * np.sqrt((w * s) @ cs @ (w * s)))
    vals = {k: common.param_var(w, s, m) for k, m in (("high", common.frtb_corr(dc["c250"], "high")[0]),
                                                       ("250-day", dc["c250"]),
                                                       ("low", common.frtb_corr(dc["c250"], "low")[0]))}
    assert dc["frtb_which"] == max(vals, key=vals.get)
    c = dc["c250"].copy()
    top = dc["pairs"][0]
    i, j = list(pos).index(top["a"]), list(pos).index(top["b"])
    c[i, j] = c[j, i] = top["rho30"]
    assert top["v_pair"] == pytest.approx(Z * np.sqrt((w * s) @ c @ (w * s)))


def test_watch_needs_enough_history():
    r = _three_assets(n=400)
    dc = common.diversification_check(r, {"A": 10e6, "B": 8e6}, min_hist=250)
    assert not dc["judged"] and not dc["watch"] and not dc["warning"]


def test_higham_paper_example():
    a = np.array([[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2]], float)
    x = common.nearest_corr(a)
    assert x[0] == pytest.approx([1.0, -0.8084, 0.1916, 0.1068], abs=1e-4)


def test_ten_day_summary_sigma_is_the_daily_volatility():
    rng = np.random.default_rng(8)
    idx = pd.bdate_range("2018-01-01", periods=600)
    p = pd.Series(50 * np.cumprod(1 + rng.normal(0, 0.02, 600)), index=idx)
    sm = common.ten_day_summary(p, "eur")
    assert sm["sigma"] == pytest.approx(common.simple_returns(p).std())
    mv = common.ten_day_moves(p, "eur")
    assert sm["k_down"] == pytest.approx(abs(mv.min()) / (sm["sigma"] * np.sqrt(10)))


def test_joint_row_moves_another_position_by_its_conditional_mean():
    """A position that the joint scenario does not move itself takes its conditional mean given the two core moves
    ([C]), cut to its own worst move."""
    rng = np.random.default_rng(6)
    idx = pd.bdate_range("2021-10-01", periods=250)
    z = rng.normal(size=(250, 3))
    rets = pd.DataFrame({"TTF Natural Gas": 0.04 * z[:, 0], "EU Carbon ETC": 0.02 * (0.3 * z[:, 0] + z[:, 1]),
                         "X": 0.03 * (0.5 * z[:, 0] + z[:, 2])}, index=idx)
    shocks = {k: dict(up=(0.5, "W"), down=(-0.4, "W"), own=(-0.9, 0.9)) for k in rets}
    pos = {"TTF Natural Gas": 10e6, "EU Carbon ETC": 2e6, "X": 1e6}
    joint = {"TTF Natural Gas": -0.3, "EU Carbon ETC": -0.1}
    row = next(r for r in common.hypothetical_rows(shocks, rets, pos, "EU Carbon ETC", True, joint=joint)
               if r["type"] == "narrative")
    cov = rets.cov().values
    beta = cov[2, [0, 1]] @ np.linalg.solve(cov[np.ix_([0, 1], [0, 1])], np.array([-0.3, -0.1]))
    assert row["moves"]["X"] == (pytest.approx(beta), "C")
    assert row["pnl"] == pytest.approx(10e6 * -0.3 + 2e6 * -0.1 + 1e6 * beta)


def test_joint_ten_day_skips_long_spans():
    idx = pd.DatetimeIndex(list(pd.bdate_range("2022-01-03", periods=15)) +
                           list(pd.bdate_range("2022-03-01", periods=15)))
    r = pd.DataFrame({"a": 0.01, "b": -0.01}, index=idx)
    j = common.joint_ten_day(r)
    assert all((e - s).days <= 16 for s, e in zip(idx[:-10][[idx.get_loc(t) - 10 for t in j.index]], j.index))
    assert len(j) == 10                                           # 5 runs before the gap, 5 after it
    assert j.iloc[0].tolist() == pytest.approx([0.1, -0.1])


def test_hist_diversification_is_positive_for_two_imperfect_longs():
    r = _three_assets()
    div, book, alone = common.hist_diversification(r.tail(250), {"A": 5e6, "C": 5e6})
    assert div > 0 and alone == pytest.approx(book + div)


def test_summary_compares_the_10_day_loss_with_the_10_day_limit_only():
    # A 10-day loss is not set against the 1-day VaR limit (2026-12 audits r/15, r/31, r/36).
    worst = dict(name="Y", type="single factor", horizon="10 days", pnl=-5.76e6, days=10)
    lines = common.summary_lines(worst, 0, 7.5e6, False, None, [], 0, None)
    assert lines[0] == "Worst 10-day scenario: Y (single factor), book P&L -€5.76m, 77% of the 10-day loss limit (€7.5m)."
    assert "VaR 95% limit" not in " ".join(lines)
    src = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
    assert "x VaR 95% limit (1-day)" not in src


def test_summary_says_how_the_scenarios_and_the_reverse_test_fit():
    names = ["TTF Natural Gas", "Brent Crude Oil", "EU Carbon ETC"]
    below = dict(name="TTF Natural Gas fall", type="single factor", horizon="10 days", pnl=-5.76e6, days=10)
    last = common.summary_lines(below, 0, 7.5e6, True, _rev_ttf(), names, 6.1, None, summ=_SUMM_TTF)[-1]
    assert last.startswith("Both agree: no 10-day scenario reaches the 10-day loss limit")
    above = dict(below, pnl=-9.39e6)
    last = common.summary_lines(above, 0, 7.5e6, True, _rev_ttf(), names, 6.1, None, summ=_SUMM_TTF)[-1]
    assert last.startswith("So the 10-day loss limit is reached only with the scenario's combination of moves")
    inside = dict(_rev_ttf(), r=np.array([-0.5, -0.007, 0.017]))
    last = common.summary_lines(below, 0, 7.5e6, True, inside, names, 6.1, None, summ=_SUMM_TTF)[-1]
    assert last.startswith("The 10-day scenarios stay within the 10-day loss limit, but the reverse test reaches it")
    for t in (last,):
        assert not FORBIDDEN.search(t)


def test_replay_coverage_rule():
    oil = _path(list(np.linspace(100, 60, 25)), start="2020-03-02")
    thin = oil.copy()
    thin.iloc[6:20] = np.nan                                     # prices on far fewer than 70% of the days
    res = common.replay_fixed({"Oil": oil, "Thin": thin}, {"Oil": "eur", "Thin": "eur"},
                              pd.Series(1.0, index=oil.index), {"Oil": 1e6, "Thin": 1e6}, "2020-03-09", "2020-04-03")
    assert res["inst"]["Thin"] is None and res["missing_held"] == ["Thin"]


def test_pair_sentence_names_the_range_only_when_outside():
    p = dict(a="A", b="B", rho30=0.9, rho250=0.2, lo=-0.1, hi=0.6, side="above", same_sign=True)
    assert "above its range over the past 750 trading days (-0.10 to 0.60)" in common.pair_sentence(p, {"A": 1, "B": 1})
    assert "over the past 568 trading days" in common.pair_sentence(dict(p, n=568), {"A": 1, "B": 1})
    assert "range" not in common.pair_sentence(dict(p, side=None), {"A": 1, "B": 1})
    assert "a lower correlation raises" in common.pair_sentence(dict(p, same_sign=False), {"A": 1, "B": -1})


def test_small_helpers():
    assert [common.quote_kind(t) for t in ("BZ=F", "CL=F", "CARB.L", "ICLN", "TTF=F", "CARB.MI")] == \
        ["usd_future", "usd_future", "usd_fund", "usd_fund", "eur", "eur"]
    assert common.book_panel_tickers("EU Carbon ETC", "CARB.L")["EU Carbon ETC"] == "CARB.MI"
    assert common.book_panel_tickers("Clean Energy Proxy", "ICLN")["Clean Energy Proxy"] == "ICLN"
    assert common.book_panel_tickers("EU Carbon ETC", "CARB.L") == {"TTF Natural Gas": "TTF=F",
                                                                     "EU Carbon ETC": "CARB.MI"}
    both = {"TTF Natural Gas": 10e6, "EU Carbon ETC": 2e6}
    assert common.narratives("EU Carbon ETC", False, None, both) == []          # a proxy fund: no joint scenario
    assert [n["name"] for n in common.narratives("EU Carbon ETC", True, None, both)] == \
        ["TTF Natural Gas and EU Carbon ETC fall"]
    assert common.narratives("EU Carbon ETC", True, None, {"TTF Natural Gas": 10e6}) == []
    assert common.pct(-0.001) == "-0.1%" and common.pct(-0.76) == "-76%"
    assert common.eur_m(-5.76e6) == "-€5.76m" and common.eur_m(4e4) == "+€0.04m"


def test_page_text_of_the_new_sections():
    """Every string literal of views/risk.py from the positions section on: no forecast words, no dashes, no
    semicolons (an HTML style attribute is not text)."""
    import ast
    src = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
    line0 = src[:src.index("# ─── Section 5a")].count("\n") + 1
    bad = re.compile(r"\b(will|likely|may|might|expected to|could)\b|[—–−;]|rather than|not only")
    hits = [(n.lineno, n.value[:60]) for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.lineno >= line0
            and "font-weight" not in n.value and bad.search(n.value)]
    assert hits == []


# ─── Fixes of 24 Nov 2026: blank cells, two decimals, Brent's own last day ───

def _fmt(cfg, col):
    c = cfg.get(col)
    return None if c is None else (c.get("type_config") or {}).get("format")


def test_table_config_keeps_numbers_and_formats():
    df = pd.DataFrame({"Position (€m)": [0.25, -5.0, np.nan],
                       "Book P&L (€m)": [-3.0, np.nan, 16.89],
                       "Trading days": pd.array([31, None, 9], dtype="Int64"),
                       "Trading days as float": [31.0, np.nan, 9.0],
                       "Worst day": ["25 Feb 2022", None, ""],
                       "x VaR 95% limit (1-day)": ["3.8", "", "0.0"]},
                      index=["a", "b", "c"])
    cfg = common.table_config(df)
    assert _fmt(cfg, "Book P&L (€m)") == "%.2f"
    assert _fmt(cfg, "Trading days") == "%d" and _fmt(cfg, "Trading days as float") == "%d"
    # Positions are shown as entered (0.25 stays 0.25), text columns are left alone.
    assert "Position (€m)" not in cfg and "Worst day" not in cfg and "x VaR 95% limit (1-day)" not in cfg
    # Numbers stay numbers, so a click on a column header sorts them as numbers.
    assert pd.api.types.is_float_dtype(df["Book P&L (€m)"])


def test_show_table_blanks_missing_cells(monkeypatch):
    import streamlit as st
    seen = {}
    monkeypatch.setattr(st, "dataframe", lambda df, **kw: seen.update(df=df, **kw))
    df = pd.DataFrame({"Book P&L (€m)": [np.nan, 11.66]}, index=["Lehman", "Russia"])
    common.show_table(df)
    assert seen["placeholder"] == ""
    assert seen["df"] is df and pd.isna(seen["df"].iloc[0, 0])
    assert _fmt(seen["column_config"], "Book P&L (€m)") == "%.2f"


def test_ten_day_summary_has_last_data_day():
    idx = pd.bdate_range("2024-01-01", periods=40)
    close = pd.Series(np.linspace(50, 60, 40), index=idx)
    close.iloc[-2:] = np.nan
    s = common.ten_day_summary(close, "eur")
    assert s["last"] == idx[-3]


def test_risk_page_tables_and_brent_date():
    src = open(os.path.join(os.path.dirname(__file__), "..", "views", "risk.py"), encoding="utf-8").read()
    sec5 = src[src.index("# ─── Section 5a: Positions & Limits ───"):]
    # Section 5 tables go through _table; only the backtest table, which has no missing cells, is shown directly.
    assert sec5.count("st.dataframe(") == 1
    assert "st.table(" not in sec5 and "st.write(pd." not in sec5
    assert "def _table(df):" in src and "common.show_table(df)" in src
    # Positions in the Positions & Limits table stay numbers (0.25 is not shown as "+0.2").
    assert "f\"{v:+.1f}\"" not in sec5
    # No oil position: nothing in the book's sections is read from Brent.
    assert "_brent_last" not in src and "_brent_rolls" not in src


def test_streamlit_minimum_version():
    # show_table needs st.dataframe(placeholder=...) (from 1.52) and app.py needs st.Page(visibility=...) (from 1.55).
    req = open(os.path.join(os.path.dirname(__file__), "..", "requirements.txt"), encoding="utf-8").read()
    assert "streamlit>=1.55" in req


# ─── 24 Nov 2026 evening: reverse stress compared leg by leg, folded notes, carbon row label ───

def test_beyond_history_compares_each_leg_in_its_own_direction():
    summ = {"TTF Natural Gas": dict(down=-0.576, down_end=pd.Timestamp("2022-03-21"), up=1.689,
                                    up_end=pd.Timestamp("2022-03-08")),
            "Brent Crude Oil": dict(down=-0.30, down_end=pd.Timestamp("2020-03-20"), up=0.40,
                                    up_end=pd.Timestamp("2022-03-08"))}
    over = common.beyond_history(["TTF Natural Gas", "Brent Crude Oil"], [-0.759, -0.01], summ)
    assert [o[0] for o in over] == ["TTF Natural Gas"]
    # A fall is never compared with the worst rise (the distance is symmetric, the history is not).
    assert common.beyond_history(["TTF Natural Gas"], [-0.5], summ) == []
    assert common.beyond_history(["X"], [-0.5], summ) == []


def _rev_ttf():
    """The reverse stress move of 17 Dec 2026 (TTF long 10, Brent short 5, carbon long 3, loss 7.5)."""
    r = np.array([-0.759, -0.007, 0.017])
    w = np.array([10e6, -5e6, 3e6])
    return dict(r=r, w=w, pnl=w * r, loss=7.5e6, d=2.8, d99=3.1, dmax=6.1)


_SUMM_TTF = {"TTF Natural Gas": dict(down=-0.576, down_end=pd.Timestamp("2022-03-21"), up=2.08,
                                     up_end=pd.Timestamp("2022-03-07")),
             "Brent Crude Oil": dict(down=-0.511, down_end=pd.Timestamp("2020-03-18"), up=0.601,
                                     up_end=pd.Timestamp("2020-05-05"))}


def test_reverse_sentence_leads_with_the_price_level():
    names = ["TTF Natural Gas", "Brent Crude Oil", "EU Carbon ETC"]
    prices = {"TTF Natural Gas": 67.00, "Brent Crude Oil": 86.18, "EU Carbon ETC": 25.61}
    line = common.summary_lines(None, 0, 7.5e6, False, _rev_ttf(), names, 6.1, pd.Timestamp("2022-03-07"),
                                summ=_SUMM_TTF, prices=prices)[0]
    # 67.00 x (1 - 0.759) = 16.147
    assert line == ("Reverse stress test: with fixed quantities, losing €7.5m in 10 days takes TTF Natural Gas from "
                    "67.00 €/MWh to about 16.15 €/MWh (-76%). TTF Natural Gas goes beyond its worst 10-day fall in the "
                    "data (-57.6%, ending 21 Mar 2022).")
    # A long-only book: only falls reach the 10-day loss limit.
    long_only = dict(_rev_ttf(), w=np.array([10e6, 2e6]), r=np.array([-0.759, -0.1]))
    assert common.reverse_sentence(["TTF Natural Gas", "EU Carbon ETC"], long_only, prices, _SUMM_TTF).endswith(
        "The book is long only, so only falls can reach the 10-day loss limit: a rise is a gain.")
    assert "Mahalanobis" not in line and "sum of daily returns" not in line
    within = common.reverse_sentence(names, dict(_rev_ttf(), r=np.array([-0.5, -0.007, 0.017])), prices, _SUMM_TTF)
    assert within.endswith("(-50%). That is within its worst 10-day fall in the data (-57.6%).")


def test_reverse_rows_give_prices_and_worst_moves():
    names = ["TTF Natural Gas", "Brent Crude Oil", "EU Carbon ETC"]
    rows = common.reverse_rows(names, _rev_ttf(), {"TTF Natural Gas": 67.0, "Brent Crude Oil": 86.18}, _SUMM_TTF,
                               as_of=pd.Timestamp("2026-12-16"))
    assert rows[0]["Price on 16 Dec 2026"] == "67.00 €/MWh" and rows[0]["After the move, about"] == "16.15 €/MWh"
    assert rows[0]["Worst 10-day move in the data, same direction"] == "-57.6% (ending 21 Mar 2022)"
    assert rows[1]["After the move, about"] == "85.58 $/barrel"
    assert rows[2]["Price on 16 Dec 2026"] == "" and rows[2]["Worst 10-day move in the data, same direction"] == ""
    assert rows[0]["P&L (€m)"] == pytest.approx(-7.59)


def test_distance_is_left_out_when_it_contradicts():
    names = ["TTF Natural Gas", "Brent Crude Oil", "EU Carbon ETC"]
    rv = _rev_ttf()
    assert common.distance_contradicts(names, rv, _SUMM_TTF)        # beyond history, distance below its 99th pct
    assert not common.distance_contradicts(names, dict(rv, d=3.5), _SUMM_TTF)
    assert not common.distance_contradicts(names, dict(rv, r=np.array([-0.5, -0.007, 0.017])), _SUMM_TTF)


def test_reverse_stress_text_on_the_page():
    src = open(os.path.join(os.path.dirname(__file__), "..", "views", "risk.py"), encoding="utf-8").read()
    assert "no larger than ones already in the data" not in src
    assert "most plausible 10-day move" not in src
    # The distance is no longer hidden when it reads against the leg's own worst move: the expander counts the
    # joint moves farther than it and says whether any lost the limit (2026-12 audit r/01 B4).
    assert "common.reverse_unreachable(" in src and "common.joint_moves_beyond(" in src
    assert "too few days in the stress period for" in src
    # The reverse stress sentence is written once, in the summary (2026-12 audits r/20, r/27).
    assert "beyond_history_sentence" not in src


def test_fold_caption(monkeypatch):
    import streamlit as st
    seen = []
    monkeypatch.setattr(st, "caption", lambda body, unsafe_allow_html=False, **kw: seen.append((body, kw)))
    short = "A short note."
    common.fold_caption(short)
    assert seen[-1] == (short, {})
    long = ("First sentence about the result, with its number 1.23. " * 3 + "Method (MAR21.6: high = 1.25 x rho. "
            "Low is the other one) and more method text that a reader can open when needed. " * 4)
    common.fold_caption(long)
    shown, kw = seen[-1]
    assert kw["help"] == long and len(shown) <= common.FOLD_SHOW and long.startswith(shown)
    assert shown.count("(") == shown.count(")")
    common.fold_caption(long, fold=False)
    assert seen[-1] == (long, {})


def test_fold_caption_never_cuts_after_a_label(monkeypatch):
    import streamlit as st
    seen = []
    monkeypatch.setattr(st, "caption", lambda body, unsafe_allow_html=False, **kw: seen.append((body, kw)))
    note = ("Gas: TTF Jan 27 future, latest price of Tue 24 Nov (90.40 €/MWh), not the settlement, not day-ahead "
            "gas, see Caveats. Carbon: EEX auction of Mon 23 Nov (83.06 €/t). Gas is taken from the last weekday "
            "before this delivery day, and carbon from the last auction before it. Monday's power is auctioned on "
            "Sunday, so Friday's prices are used.")
    common.fold_caption(note)
    shown = seen[-1][0]
    assert not shown.rstrip().endswith(":") and not shown.rstrip().endswith("Carbon")


def test_summary_lines_names_left_out_scenarios():
    worst = dict(name="TTF Natural Gas fall", type="single factor", horizon="10 days", pnl=-5.76e6, days=10)
    line = common.summary_lines(worst, ["Lehman collapse (2008)", "Covid and oil price war (2020)"], 7.5e6, True,
                                None, [], 0, None)[-1]
    assert ("2 historical scenarios are left out because a held position has no data in the window"
            ": Lehman collapse (2008), Covid and oil price war (2020).") in line
    assert "1 historical scenario is left out" in common.summary_lines(worst, ["Lehman collapse (2008)"], 7.5e6,
                                                                        True, None, [], 0, None)[-1]
    assert "left out" not in " ".join(common.summary_lines(worst, [], 7.5e6, True, None, [], 0, None))


def test_replayed_window_is_not_set_against_the_10_day_limit():
    """A 31-day replay loss is given over its own days, never as a share of the 10-day loss limit (r5 review)."""
    worst = dict(name="TTF Natural Gas fall", type="single factor", horizon="10 days", pnl=-5.76e6, days=10)
    rp = dict(name="Fall from the August 2022 peak", pnl=-6.01e6, days=31)
    lines = common.summary_lines(worst, 0, 7.5e6, True, None, [], 0, None, replay=rp)
    assert lines[0] == ("Worst 10-day scenario: TTF Natural Gas fall (single factor), book P&L -€5.76m, 77% of the "
                        "10-day loss limit (€7.5m, example values).")
    assert lines[1] == ("Worst replayed window: Fall from the August 2022 peak, book P&L -€6.01m over 31 TTF trading "
                        "days. It is not compared with the 10-day loss limit, which is for 10 days.")
    # A window the rule's 30-day cap ends says so (2026-12 audit r/02 B1).
    capped = common.summary_lines(None, 0, 7.5e6, True, None, [], 0, None,
                                  replay=dict(rp, days=30, cap=dict(low_day=pd.Timestamp("2022-10-24"), pnl=-7.5e6)))
    assert "over 30 TTF trading days, where the window rule's 30-day cap ends it, not TTF's low." in capped[0]
    # A proxy carbon fund: no line sets a loss against the 10-day loss limit (2026-12 audit r/10 B1).
    px = common.summary_lines(worst, 0, 7.5e6, True, None, [], 0, None, proxy="Proxy line.")
    assert px[0] == "Proxy line." and "%" not in px[1] and "loss limit" not in px[1]
    # A historical window passed as the worst scenario is moved to the replay line: no limit comparison.
    hist = dict(name="X", type="historical", horizon="31 trading days", pnl=-9e6, days=31)
    lines = common.summary_lines(hist, 0, 7.5e6, True, None, [], 0, None)
    assert len(lines) == 1 and "above it" not in lines[0] and "%" not in lines[0]
    src = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
    assert 'type="historical"' not in src and "_worst_replay" in src


def test_forward_curve_drops_a_repeated_last_row(monkeypatch):
    """Yahoo can repeat its last row (fault test yf_duplast): the curve keeps one row per date, the last."""
    idx = pd.bdate_range("2026-11-02", "2026-12-18")
    syms = ["CLF27.NYM", "CLG27.NYM", "CLH27.NYM"]
    px = pd.DataFrame({s: np.linspace(70, 72, len(idx)) + i for i, s in enumerate(syms)}, index=idx)
    data = pd.concat({"Close": px, "High": px + 0.5, "Low": px - 0.5}, axis=1)
    data = pd.concat([data, data.iloc[[-1]]])
    monkeypatch.setattr(common, "_curve_download", lambda symbols, start: data[[c for c in data.columns
                                                                                 if c[1] in symbols]])
    monkeypatch.setattr(common, "shared_download", lambda t, s: pd.DataFrame())
    import datetime as dt
    curve = common.forward_curve("CL", today=dt.date(2026, 12, 18))
    assert len(curve) and curve["Contract"].is_unique


# ─── 15 Dec 2026: reverse stress compared in its own measure, closes at or below zero named ───

def test_beyond_history_uses_fixed_quantity_moves():
    # TTF on 21 Mar 2022: -57.6% with a fixed quantity, -77.0% as a sum of daily returns. With fixed quantities a
    # leg loses w x r, so -75.9% is beyond history whatever the sums say.
    summ = {"TTF Natural Gas": dict(down=-0.576, down_end=pd.Timestamp("2022-03-21"), up=2.08,
                                    up_end=pd.Timestamp("2022-03-07"), sum_down=-0.770,
                                    sum_down_end=pd.Timestamp("2022-03-21"), sum_up=1.40,
                                    sum_up_end=pd.Timestamp("2022-03-07"), nonpos=[])}
    assert [o[0] for o in common.beyond_history(["TTF Natural Gas"], [-0.759], summ)] == ["TTF Natural Gas"]


def test_nonpositive_closes_are_named():
    idx = pd.bdate_range("2020-03-02", periods=60)
    close = pd.Series(np.linspace(30, 20, 60), index=idx)
    close.iloc[35] = -37.63
    s = common.ten_day_summary(close, "eur")
    assert s["nonpos"] == [idx[35]] and "sum_down" in s
    note = common._nonpos_note(["WTI Crude Oil"], {"WTI Crude Oil": s})
    assert f"WTI Crude Oil on {idx[35]:%d %b %Y}" in note and "are not counted" in note
    assert common._nonpos_note(["WTI Crude Oil"], {"WTI Crude Oil": dict(s, nonpos=[])}) == ""


def test_sums_drop_runs_across_a_nonpositive_close():
    # Brute force: 10 consecutive returns of the original rows, all present, no close at or below zero from the
    # start close to the end close. The run that starts on the first positive close after the negative one counts.
    idx = pd.bdate_range("2020-03-02", periods=60)
    rng = np.random.default_rng(1)
    close = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.05, 60))), index=idx)
    close.iloc[35] = -37.63
    close.iloc[36] = 5.0                                     # a huge rebound the day after
    s = common.ten_day_summary(close, "eur")
    r = close.where(close > 0).pct_change(fill_method=None)
    sums = [r.iloc[i + 1:i + 11].sum() for i in range(len(close) - 10)
            if r.iloc[i + 1:i + 11].notna().all() and (close.iloc[i:i + 11] > 0).all()]
    assert abs(s["sum_up"] - max(sums)) < 1e-12 and abs(s["sum_down"] - min(sums)) < 1e-12


# ─── 2026-12 fixes (workstream F5): [C] under two covariances, the TTF and Brent scenario, the book P&L line ───

def _two_regimes():
    """Stress period: gas up as carbon falls (correlation -0.6). Last 3 years: gas and carbon together (+0.7)."""
    rng = np.random.default_rng(11)
    z = rng.normal(size=(300, 3))
    idx_s = pd.bdate_range("2021-10-01", periods=300)
    stress = pd.DataFrame({"TTF Natural Gas": 0.05 * (-0.6 * z[:, 2] + 0.8 * z[:, 0]),
                           "Brent Crude Oil": 0.02 * z[:, 1], "EU Carbon ETC": 0.02 * z[:, 2]}, index=idx_s)
    z = rng.normal(size=(300, 3))
    idx_r = pd.bdate_range("2024-01-01", periods=300)
    recent = pd.DataFrame({"TTF Natural Gas": 0.03 * (0.7 * z[:, 2] + 0.71 * z[:, 0]),
                           "Brent Crude Oil": 0.02 * z[:, 1], "EU Carbon ETC": 0.02 * z[:, 2]}, index=idx_r)
    return stress, recent


def test_joint_scenario_uses_one_real_window():
    """The joint row moves TTF and carbon by one real window; the two own worst falls stacked are a bound only."""
    stress, recent = _two_regimes()
    shocks = {"TTF Natural Gas": dict(up=(2.08, "W"), down=(-0.576, "W"), own=(-0.576, 2.08)),
              "EU Carbon ETC": dict(up=(0.231, "W"), down=(-0.353, "W"), own=(-0.353, 0.231))}
    pos = {"TTF Natural Gas": 10e6, "EU Carbon ETC": 2.08e6}
    rows = common.hypothetical_rows(shocks, stress, pos, "EU Carbon ETC", True, recent_rets=recent)
    assert not any(r["type"] == "narrative" for r in rows)
    joint = {"TTF Natural Gas": -0.438, "EU Carbon ETC": -0.199}       # the window 26 Aug to 12 Sep 2022
    rows = common.hypothetical_rows(shocks, stress, pos, "EU Carbon ETC", True, recent_rets=recent, joint=joint)
    row = next(r for r in rows if r["type"] == "narrative")
    assert row["moves"] == {"TTF Natural Gas": (-0.438, "J"), "EU Carbon ETC": (-0.199, "J")}
    assert row["pnl"] == pytest.approx(10e6 * -0.438 + 2.08e6 * -0.199)
    assert row["bound"] == pytest.approx(10e6 * -0.576 + 2.08e6 * -0.353) and row["bound"] < row["pnl"]
    worst = min(({"name": r["name"], "type": r["type"], "horizon": "10 days", "pnl": r["pnl"], "days": 10}
                 for r in rows if r["pnl"] is not None), key=lambda r: r["pnl"])
    lines = common.summary_lines(worst, 0, 7.5e6, True, None, [], 0, None)
    assert worst["name"] == "TTF Natural Gas fall" and "example values" in lines[0]


def test_worst_joint_window_needs_both_moves_together():
    idx = pd.bdate_range("2021-12-01", periods=40)
    ttf = pd.Series(100.0, index=idx)
    bz = pd.Series(80.0, index=idx)
    ttf.iloc[11:] = 50.0                   # TTF halves on day 11 while Brent is flat: not a gas-down, oil-up window
    bz.iloc[25:] = 120.0                   # Brent +50% on day 25 while TTF is flat: not one either
    ttf.iloc[30:] = 40.0                   # day 30: TTF -20% ...
    bz.iloc[30:] = 132.0                   # ... while Brent +10%: the only window with both
    kinds = {"TTF Natural Gas": "eur", "Brent Crude Oil": "eur"}
    pos = {"TTF Natural Gas": 10e6, "Brent Crude Oil": -5e6}
    jw = common.worst_joint_window({"TTF Natural Gas": ttf, "Brent Crude Oil": bz}, kinds, None, pos,
                                   {"TTF Natural Gas": "down", "Brent Crude Oil": "up"})
    assert jw["moves"]["TTF Natural Gas"] < 0 < jw["moves"]["Brent Crude Oil"]
    # The worst such window holds both the TTF fall on day 30 and Brent's rise on day 25 (ends days 30 to 34).
    assert jw["moves"]["TTF Natural Gas"] == pytest.approx(-0.2) and jw["moves"]["Brent Crude Oil"] == pytest.approx(0.65)
    assert jw["pnl"] == pytest.approx(10e6 * -0.2 - 5e6 * 0.65)
    assert jw["end"] - jw["start"] <= pd.Timedelta(days=common.TEN_DAY_SPAN)
    assert common.worst_joint_window({"TTF Natural Gas": ttf, "Brent Crude Oil": bz}, kinds, None, pos,
                                     {"TTF Natural Gas": "up", "Brent Crude Oil": "down"}) is None
    # The book's joint scenario moves both positions against it.
    assert common.narratives("EU Carbon ETC", True, None, {"TTF Natural Gas": 1, "EU Carbon ETC": 1})[0]["core"] \
        == {"TTF Natural Gas": "down", "EU Carbon ETC": "down"}


def test_severity_shocks_keep_the_own_worst_moves():
    ref = _summ(0.02, 0.3, -6.7 * 0.02 * np.sqrt(10))
    vol = _summ(0.05, 1.0, -0.576)
    out, _ = common.severity_shocks({"Brent Crude Oil": ref, "TTF": vol}, short=("TTF",))
    assert out["TTF"]["own"] == (vol["down"], vol["up"])


def test_var_scale_to_pass_the_backtest():
    n = 250
    idx = pd.bdate_range("2025-01-01", periods=n)
    var = pd.Series(1.0, index=idx)
    pnl = pd.Series(0.0, index=idx)
    # 25 days beyond VaR, with losses 1.01 to 1.49 times it.
    pnl.iloc[:25] = -np.linspace(1.49, 1.01, 25)
    bt = pd.DataFrame({"PnL": pnl, "VaR95": var})
    s = common.var_scale_to_pass(bt)
    x_ok = max(x for x in range(n) if x <= 25 and common.kupiec_pof(n, x, 0.05)[1] >= 0.05)
    assert s == pytest.approx(np.sort(-pnl.values)[::-1][x_ok])
    assert common.kupiec_pof(n, int((-pnl > s * var).sum()), 0.05)[1] >= 0.05
    assert common.kupiec_pof(n, int((-pnl > (s - 1e-9) * var).sum()), 0.05)[1] < 0.05
    # A backtest that already passes needs no scale.
    pnl2 = pnl.copy()
    pnl2.iloc[12:25] = 0.0
    assert common.var_scale_to_pass(pd.DataFrame({"PnL": pnl2, "VaR95": var})) is None


def test_held_leg_without_data_is_named():
    assert common.legs_without_data({"TTF Natural Gas": 10e6, "Brent Crude Oil": -5e6, "WTI Crude Oil": 0},
                                    ["TTF Natural Gas", "WTI Crude Oil"]) == ["Brent Crude Oil"]
    src = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
    a = src.index("common.legs_without_data(positions, book_panel.columns)")
    assert src.index("st.stop()", a) < src.index("usage_status", a)     # no limit verdict after a missing leg


def test_book_text_labels_examples_and_new_window():
    src = (Path(__file__).resolve().parents[1] / "views" / "risk.py").read_text()
    assert "Example values, not a desk's" in src and "(example values)" in src
    assert "a placeholder" not in src and "Placeholder" not in src
    assert "can understate the risk" not in src and "common.var_scale_to_pass(" in src
    sc = {d["name"]: d for d in _scenarios_from_page()}
    assert (sc["2026 US-Iran ceasefire"]["first"], sc["2026 US-Iran ceasefire"]["last"]) == ("2026-04-08",
                                                                                              "2026-04-17")


@pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="needs Yahoo Finance")
def test_ceasefire_window_follows_the_rule():
    """The written end day of the ceasefire window is TTF's lowest close in its first 30 trading days."""
    ttf = common.long_close("TTF=F", pd.Timestamp("2026-12-16").date())
    d = {x["name"]: x for x in _scenarios_from_page()}["2026 US-Iran ceasefire"]
    assert common.scenario_end(ttf, d["first"]) == pd.Timestamp(d["last"])
