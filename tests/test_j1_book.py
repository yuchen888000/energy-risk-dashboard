"""J1 (2026-12 audits r/01, r/02, r/03, r/06, r/09, r/10): one plant and one hedge for the Risk page's book and the
Power page's gas purchase, the book's limits rule, one 30-day correlation window for the book's pair, the replay
window's cap, the joint moves beyond the reverse stress move, the proxy-fund rule and EEX's failure memory."""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import common
import power_data

ROOT = Path(__file__).resolve().parents[1]
RISK = (ROOT / "views" / "risk.py").read_text()
POWER = (ROOT / "views" / "power.py").read_text()
T = pd.Timestamp


# ─── One plant, one hedge, one volume ───
def test_plant_volume_is_the_power_page_volume():
    v = common.plant_volume(15.775, dt.date(2027, 1, 1))
    # 400 MW x 15.775 h x 21 business days in January 2027 / 0.5 (r/06: 265,020 MWh), carbon MWh x 0.18406.
    assert v["n_bdays"] == 21 and v["mwh"] == pytest.approx(265_020)
    assert v["tonnes"] == pytest.approx(265_020 * 0.18406) and round(v["tonnes"]) == 48_780
    assert common.plant_volume(float("nan"), dt.date(2027, 1, 1)) is None


def test_plant_delivery_month_front_or_next():
    # 18 Dec 2026: Jan-27 trades to 30 Dec, after the wait day (Tue 29 Dec), so January is the month.
    assert common.plant_delivery_month(T("2026-12-18"), dt.date(2026, 12, 21)) == dt.date(2027, 1, 1)
    # 24 Dec: five NYMEX business days later is past Jan-27's last trading day, so February.
    assert common.plant_delivery_month(T("2026-12-24"), dt.date(2026, 12, 28)) == dt.date(2027, 2, 1)


def test_one_definition_used_by_both_pages():
    assert "EFFICIENCY = common.PLANT_EFF" in POWER and "PLANT_MW = common.PLANT_MW" in POWER
    assert "common.plant_volume(" in POWER and "common.plant_delivery_month(" in POWER
    assert "power_data.plant_days(" in POWER and "common.plant_hedge(end_date)" in RISK
    assert common.PLANT_EFF == 0.50 and common.PLANT_MW == 400 and common.PLANT_NAME == "the flexible plant"


def test_plant_days_matches_the_cost_rule():
    idx = pd.date_range("2026-12-01", periods=4 * 24, freq="h", tz="Europe/Berlin")
    prices = pd.Series(np.where(idx.hour.isin(range(8, 20)), 200.0, 100.0), index=idx)
    ttf = pd.Series([70.0] * 5, index=pd.bdate_range("2026-11-26", periods=5))
    eua = pd.Series([80.0], index=[T("2026-11-27")])
    df, cost = power_data.plant_days(prices, ttf, eua, 0.5, 0.18406)
    assert len(df) and (df["Fuel cost"] == 140.0).all()
    assert df["Carbon cost"].iloc[0] == pytest.approx(0.18406 / 0.5 * 80)
    # Cost about 169.45: the plant runs the 12 peak hours (200 > cost), not the off-peak ones (100 < cost).
    assert (df["Run hours"] == 12).all()


def test_book_limits_rule():
    # 10% of the gross notional, rounded to €0.1m, and five times that for 10 days.
    assert common.book_limits(22.44e6) == (2.2, 11.0)
    assert common.book_limits(12.13e6) == (1.2, 6.0)
    assert common.book_limits(0.2e6) == (0.1, 0.5)


def test_book_sized_by_the_plant_on_the_risk_page():
    assert "_gas_default = _plant[\"mwh\"] * float(_ttf_px.iloc[-1]) / 1e6" in RISK
    assert "common.book_limits(sum(_sz0[\"positions\"].values()))" in RISK
    assert "book holds €{_GAS_DEFAULT" in RISK   # the fallback is said, not silent


# ─── One 30-day correlation window for the book's pair ───
def test_pair_corr_last_uses_the_last_30_common_days():
    idx = pd.bdate_range("2026-10-01", periods=60)
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(size=60), index=idx)
    b = pd.Series(rng.normal(size=60), index=idx)
    b.iloc[-1] = np.nan          # the last day has no pair: the window ends the day before
    out = common.pair_corr_last(pd.DataFrame({"a": a, "b": b}))
    assert out["last"] == idx[-2] and out["first"] == idx[-31] and out["n"] == 30
    assert out["value"] == pytest.approx(a.iloc[-31:-1].corr(b.iloc[-31:-1]))
    assert common.pair_corr_last(pd.DataFrame({"a": a[:10], "b": b[:10]})) is None


def test_correlation_tile_and_book_caption_share_the_rule():
    assert RISK.count("common.pair_corr_last(") == 2
    assert "last {_pc_tile['n']} common days" in RISK and "over the last {_pc['n']} common days" in RISK


# ─── Replay window capped ───
def test_replay_cap_finds_the_book_low_after_the_cap():
    idx = pd.bdate_range("2022-08-26", periods=70)
    ttf = pd.Series(np.r_[300.0, np.linspace(290, 150, 30), np.linspace(149, 100, 15), np.linspace(101, 130, 24)],
                    index=idx)
    closes = {"TTF Natural Gas": ttf}
    kinds = {"TTF Natural Gas": "eur"}
    first = idx[1]
    last = common.scenario_end(ttf, first)
    assert last == idx[30]                       # the 30th day: the cap binds
    cap = common.replay_cap(closes, kinds, None, {"TTF Natural Gas": 10e6}, first, last, ttf)
    assert cap["low_day"] == idx[45] and cap["pnl"] == pytest.approx(10e6 * (100 / 300 - 1))
    assert common.rule_days(ttf, first, last) == 30
    # A window that ends before the cap: None.
    assert common.replay_cap(closes, kinds, None, {"TTF Natural Gas": 10e6}, first, idx[20], ttf) is None


# ─── Reverse stress: joint moves beyond its distance ───
def test_joint_moves_beyond_counts_and_losses():
    idx = pd.bdate_range("2022-01-03", periods=40)
    rets = pd.DataFrame({"A": 0.0, "B": 0.0}, index=idx)
    rets.iloc[20:30, 0] = -0.05                  # one run: A falls 5% a day for 10 days
    closes = {"A": (1 + rets["A"]).cumprod() * 100, "B": (1 + rets["B"]).cumprod() * 50}
    cov = np.diag([0.01, 0.01]) * 10
    out = common.joint_moves_beyond(rets, closes, {"A": 10e6, "B": 1e6}, cov, 1.0, 3e6)
    assert out["n_far"] > 0 and out["n_total"] == 30
    # The worst window loses 10e6 x (0.95^10 - 1) = 4.01m, above the 3m limit.
    assert out["worst"] == pytest.approx(10e6 * (1 - 0.95 ** 10)) and out["n_over"] >= 1
    assert common.joint_moves_beyond(rets, closes, {"A": 10e6, "B": 1e6}, cov, 1.0, 5e6)["n_over"] == 0


def test_summary_names_the_fall_beyond_the_data():
    names = ["TTF Natural Gas", "EU Carbon ETC"]
    summ = {"TTF Natural Gas": dict(down=-0.576, up=2.0, down_end=T("2022-03-21"), up_end=T("2022-03-07")),
            "EU Carbon ETC": dict(down=-0.353, up=0.35, down_end=T("2022-03-07"), up_end=T("2022-03-07"))}
    rev = common.reverse_stress(np.array([[0.02, 0.0], [0.0, 0.01]]), np.array([10e6, 2e6]), 7.5e6)
    rev = dict(rev, r=np.array([-0.717, -0.154]), pnl=np.array([-7.17e6, -0.33e6]))
    worst = dict(name="TTF Natural Gas fall", type="single factor", horizon="10 days", pnl=-5.76e6, days=10)
    last = common.summary_lines(worst, 0, 7.5e6, True, rev, names, 15.8, None, summ=summ)[-1]
    assert last == ("Both agree: no 10-day scenario reaches the 10-day loss limit, and the reverse test needs a TTF "
                    "Natural Gas fall larger than any 10-day fall in the data.")


def test_reverse_section_moves_the_distance_into_the_expander():
    assert "99th percentile" not in RISK.split('st.subheader("Reverse Stress Test")')[1]
    assert "of them are farther" in RISK and "common.joint_moves_beyond(" in RISK


# ─── Top box, book wording, layout ───
def test_answer_first_and_one_backtest_window():
    assert "How far can {selected_commodity} fall in a day" in RISK and "what would it cost the book?" in RISK
    assert RISK.index("_answer_slot = st.empty()") < RISK.index("st.markdown(_brief())")
    assert "_x20" not in RISK and "in the last 20 days" not in RISK
    assert "_x60b = int(_exc.tail(60).sum())" in RISK


def test_book_wording():
    assert "so the sale is not margined" in RISK
    assert "prices the EUA futures here: it tracks ICE EUA futures, plus roll yield and fees" in RISK
    assert "common.untraded_words(" in RISK
    assert "every instrument held" not in RISK
    assert "label='-VaR" not in RISK and "VaR 95% (loss)" in RISK
    assert "net €{_net:+,.1f}m" not in RISK


def test_diversification_heading_and_table_in_expander():
    i = RISK.index('st.subheader("Diversification")')
    assert i < RISK.index('st.subheader("Stress Period")')
    assert RISK.index('with st.expander("How the diversification check works"):') < RISK.index(
        'st.write("**Book VaR 95% under different correlations (same volatilities)**")')


def test_stale_note_is_in_the_details_expander():
    assert "_stale_txt)" in RISK and 'common.fold_caption("Excluded stale prices' not in RISK


# ─── Proxy carbon fund (r/10 B1) ───
def test_proxy_fund_gets_no_limit_verdict():
    assert 'if CARBON_TICKER == "ICLN":' in RISK and "clean-energy equity fund" in RISK
    assert 'pl4.metric("VaR 95% limit usage", "n/a", help=_PROXY_TXT)' in RISK
    assert "proxy=_PROXY_TXT or None" in RISK


# ─── EEX failure memory (r/10 C4) ───
def test_eex_failure_is_remembered(monkeypatch):
    calls = []

    def fail(*a, **k):
        calls.append(k.get("timeout"))
        raise requests.ConnectionError("down")
    monkeypatch.setattr(power_data.requests, "get", fail)
    monkeypatch.setattr(power_data.time, "sleep", lambda s: None)
    monkeypatch.setattr(power_data, "_failed", {})
    with pytest.raises(requests.ConnectionError):
        power_data.fetch_eex_year(1999)
    assert len(calls) == 2 and calls[0] == power_data.EEX_TIMEOUT and max(power_data.EEX_TIMEOUT) <= 30
    with pytest.raises(requests.ConnectionError):
        power_data.fetch_eex_year(1999)
    assert len(calls) == 2                      # no new request within RETRY_AFTER
    now = power_data.time.time()
    monkeypatch.setattr(power_data.time, "time", lambda: now + power_data.RETRY_AFTER + 1)
    with pytest.raises(requests.ConnectionError):
        power_data.fetch_eex_year(1999)
    assert len(calls) == 4                      # tried again after RETRY_AFTER


def test_power_failure_is_remembered(monkeypatch):
    n = []

    def fail(year, bzn, version):
        n.append(year)
        raise RuntimeError("Energy-Charts down")
    monkeypatch.setattr(power_data, "_fetch_past_year", fail)
    monkeypatch.setattr(power_data, "_failed", {})
    for _ in range(2):
        with pytest.raises(RuntimeError):
            power_data.fetch_power_year(2001)
    assert n == [2001]


# ─── Power page: the hedge start point and the tile label ───
def test_power_hedge_start_and_label():
    assert 'f"now, at the {\'close\' if _ttf_state(_start_day) == \'close\' else \'price\'} of {_start_day:%a %d %b}"' in POWER
    assert 'w3.metric(f"Std. dev. of the return from {_px_word} ({_horizon} days)"' in POWER


def test_top_line_names_the_statistics_end_when_it_differs():
    # J3: carbon statistics stop at the last Borsa close while the header shows a session price (21 Dec).
    assert 'f" {_last_px:%d %b} is the last day the statistics use."' in RISK
