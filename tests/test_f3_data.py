"""F3: data loading and statistics (settled rows for oil, roll days out of the oil-oil correlation, attrs, empty
series, carbon fallback, book legs, one fetch for header and curve, traded hours, prices at or below zero).

tests/data/oil_2026.csv: daily closes of BZ=F and CL=F from Yahoo Finance (yfinance, downloaded 20 Dec 2026),
1 May to 17 Dec 2026, weekdays only."""
import os

import numpy as np
import pandas as pd
import pytest

import common

_HERE = os.path.dirname(os.path.abspath(__file__))


def _oil():
    return pd.read_csv(os.path.join(_HERE, "data", "oil_2026.csv"), index_col=0, parse_dates=True)


def _wrapped(f):
    return getattr(f, "__wrapped__", f)


# ─── 1. Settled rows for oil statistics ───

def test_oil_is_settled_only_for_statistics():
    assert {"BZ=F", "CL=F", "HO=F", "HG=F"} <= set(common.STATS_SETTLED_ONLY)
    # The header keeps the live price for the crude benchmarks.
    assert "BZ=F" not in common.SETTLED_ONLY and "CL=F" not in common.SETTLED_ONLY


def test_oil_vol_from_settlements_on_17_dec(monkeypatch):
    # 17 Dec 2026, 13:30 Berlin: the 17 Dec row is live, so the 30-day volatility ends on 16 Dec.
    now = pd.Timestamp("2026-12-17 13:30", tz="Europe/Berlin")
    real = common.futures_row_state
    monkeypatch.setattr(common, "futures_row_state", lambda day, n=None: real(day, now))
    oil = _oil()
    for t, want in (("BZ=F", 45.9), ("CL=F", 44.6)):
        s = common.settled_only(oil[t].dropna(), t)
        assert s.index[-1] == pd.Timestamp("2026-12-16")
        vol = common.rolling_vol(s.mask(common._stale_mask(s))).iloc[-1] * np.sqrt(252)
        assert vol == pytest.approx(want, abs=0.2)


def _batch_for(series_by_ticker):
    def dl(t, first, today):
        return series_by_ticker[t].copy()
    return dl


def test_compute_core_header_keeps_live_row_statistics_do_not(monkeypatch):
    idx = pd.bdate_range("2026-08-03", "2026-12-17")
    rng = np.random.default_rng(1)
    bz = pd.Series(80 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx)))), index=idx)
    cl = bz * 0.92
    batches = {"BZ=F": pd.DataFrame({"BZ=F": bz}), "CL=F": pd.DataFrame({"CL=F": cl})}
    for b in batches.values():
        b.attrs["volume"] = pd.Series(1.0, index=idx)
    monkeypatch.setattr(common, "_download_batch", _batch_for(batches))
    monkeypatch.setattr(common, "shared_download", lambda t, s: batches[t].copy())
    monkeypatch.setattr(common, "futures_row_state",
                        lambda day, now=None: "live" if pd.Timestamp(day) >= pd.Timestamp("2026-12-17") else "close")
    core = _wrapped(common.compute_core)("BZ=F", "CL=F", idx[0].date(), idx[-1].date())
    assert core["df_analysis"].index[-1] == pd.Timestamp("2026-12-16")
    assert core["header_price"].index[-1] == pd.Timestamp("2026-12-17")
    assert core["vol_asof"] == pd.Timestamp("2026-12-16")


# ─── 2. Roll days out of the oil-oil correlation ───

def test_corr_roll_days_only_for_two_oil_futures():
    idx = pd.bdate_range("2026-10-01", "2026-12-16")
    days = common.corr_roll_days("BZ=F", "CL=F", idx, idx)
    assert pd.Timestamp("2026-12-01") in days          # Brent: first day after Jan 27's last trading day (30 Nov)
    assert pd.Timestamp("2026-11-20") in days          # WTI Dec 26 last trading day
    assert len(common.corr_roll_days("TTF=F", "CARB.L", idx, idx)) == 0
    assert len(common.corr_roll_days("HG=F", "BZ=F", idx, idx)) == 0


def test_brent_wti_corr_without_roll_days_on_16_dec():
    oil = _oil()
    bz, cl = oil["BZ=F"].loc[:"2026-12-16"].dropna(), oil["CL=F"].loc[:"2026-12-16"].dropna()
    raw = common.rolling_corr(bz, cl).iloc[-1]
    excl = common.corr_roll_days("BZ=F", "CL=F", bz.index, cl.index)
    adj = common.rolling_corr(bz, cl, excl).iloc[-1]
    assert raw == pytest.approx(0.89, abs=0.01)
    assert adj == pytest.approx(0.97, abs=0.01)


def test_compute_core_leaves_roll_days_out_of_every_correlation(monkeypatch):
    oil = _oil().loc[:"2026-12-16"]
    batches = {t: pd.DataFrame({t: oil[t].dropna()}) for t in ("BZ=F", "CL=F")}
    monkeypatch.setattr(common, "_download_batch", _batch_for(batches))
    monkeypatch.setattr(common, "shared_download", lambda t, s: batches[t].copy())
    monkeypatch.setattr(common, "futures_row_state", lambda day, now=None: "close")
    core = _wrapped(common.compute_core)("BZ=F", "CL=F", pd.Timestamp("2026-05-01").date(),
                                         pd.Timestamp("2026-12-16").date())
    assert core["latest_corr"] == pytest.approx(0.97, abs=0.01)
    assert pd.Timestamp("2026-12-01") in core["corr_window_roll_days"]
    pairs = core["df_analysis"][["Returns", "Compare_Returns"]].dropna()
    assert pd.Timestamp("2026-12-01") not in pairs.index
    assert core["ref3y"]["corr"].iloc[-1] == pytest.approx(core["latest_corr"])


# ─── 3. attrs do not reach the book's concat ───

def test_columns_carry_no_attrs_and_concat_works(monkeypatch):
    idx = pd.bdate_range("2026-10-01", "2026-12-16")
    batches = {}
    for t, p in (("CL=F", 70.0), ("BZ=F", 75.0)):
        b = pd.DataFrame({t: p + np.arange(len(idx)) * 0.1}, index=idx)
        b.attrs.update(volume=pd.Series(5.0, index=idx), zero_volume=(0, 30))
        batches[t] = b
    monkeypatch.setattr(common, "shared_download", lambda t, s: batches[t])
    monkeypatch.setattr(common, "futures_row_state", lambda day, now=None: "close")
    a = common.load_close("CL=F", idx[0], idx[-1])
    b = common.load_close("BZ=F", idx[0], idx[-1])
    assert a.attrs == {} and b.attrs == {}
    pd.concat([a * 2, b * -2], axis=1)   # raised ValueError when both carried a volume Series in attrs


def test_replay_fixed_with_wti_and_brent_only():
    idx = pd.bdate_range("2020-02-03", "2020-04-30")
    closes = {}
    for k, p in (("WTI Crude Oil", 50.0), ("Brent Crude Oil", 55.0)):
        s = pd.Series(p - np.arange(len(idx)) * 0.2, index=idx)
        s.attrs["volume"] = pd.Series(1.0, index=idx)
        closes[k] = s
    fx = pd.Series(1.1, index=idx)
    out = common.replay_fixed(closes, {k: "usd_future" for k in closes}, fx,
                              {"WTI Crude Oil": 10.0, "Brent Crude Oil": -10.0}, "2020-03-05", "2020-03-31")
    assert out["book"] is not None


# ─── 4. Empty series ───

def test_slice_of_an_empty_series():
    out = common._slice(pd.Series(dtype=float), "2026-01-01", "2026-12-01")
    assert out.empty and isinstance(out.index, pd.DatetimeIndex)


def test_empty_download_gives_empty_dated_series_and_a_status(monkeypatch):
    monkeypatch.setattr(common, "shared_download", lambda t, s: pd.DataFrame())
    monkeypatch.setattr(common, "_download_batch", lambda t, f, d: pd.DataFrame())
    c = common.load_close("EURUSD=X", "2026-01-01", "2026-12-16")
    assert c.empty and isinstance(c.index, pd.DatetimeIndex)
    assert common.series_status("EURUSD=X", "2026-01-01", "2026-12-16")["state"] == "failed"
    assert "no prices" in common.status_reason(common.series_status("EURUSD=X", "2026-01-01", "2026-12-16"))
    assert _wrapped(common.compute_core)("CARB.MI", "TTF=F", pd.Timestamp("2026-01-01").date(),
                                         pd.Timestamp("2026-12-16").date()) is None


def test_series_status_before_first_price(monkeypatch):
    idx = pd.bdate_range("2021-09-02", "2021-12-31")
    b = pd.DataFrame({"CARB.MI": np.linspace(20, 25, len(idx))}, index=idx)
    monkeypatch.setattr(common, "shared_download", lambda t, s: b)
    st_ = common.series_status("CARB.MI", "2018-01-01", "2019-12-31")
    assert st_["state"] == "after"
    assert common.status_reason(st_) == "no prices before 02 Sep 2021"


def test_empty_yahoo_answer_falls_back_on_the_saved_copy(monkeypatch):
    idx = pd.bdate_range("2025-01-01", "2026-11-30")
    saved = pd.DataFrame({"TTF=F": np.linspace(30, 40, len(idx))}, index=idx)
    monkeypatch.setattr(common, "_read_saved", lambda t: saved)
    monkeypatch.setattr(common, "_batch_contracts", lambda t, d: [])
    monkeypatch.setattr(common.yf, "download", lambda *a, **k: pd.DataFrame())
    out = common._download_batch.__wrapped__("TTF=F", pd.Timestamp("2025-01-01").date(),
                                             pd.Timestamp("2026-11-30").date())
    assert len(out) == len(idx) and out.attrs["saved_to"] == idx[-1]


# ─── 5. Carbon fallback ───

def test_carbon_fallback_is_named_and_not_kept_for_an_hour(monkeypatch):
    ok = {"CARB.MI": False}   # the probe asks for the line the pages read

    def dl(ticker, **k):
        if ticker == "CARB.MI" and not ok["CARB.MI"]:
            return pd.DataFrame()
        idx = pd.bdate_range("2025-01-01", periods=60)
        return pd.DataFrame({"Close": np.linspace(1, 2, 60)}, index=idx)

    monkeypatch.setattr(common.yf, "download", dl)
    common._probe_carbon.clear()
    common._carbon_primary.clear()
    c = common.resolve_carbon_benchmark()
    assert c["ticker"] == "KRBN"
    line = common.carbon_fallback_line(c)
    assert "CARB.MI" in line and "CARB.L" not in line and "KRBN" in line and "5 minutes" in line
    assert common.CARBON_RECHECK_SECONDS <= 300
    # Yahoo serves CARB.MI again: once the short cache has expired, the ETC is used and kept.
    ok["CARB.MI"] = True
    common._probe_carbon.clear()
    c = common.resolve_carbon_benchmark()
    assert c["ticker"] == "CARB.L" and common.carbon_fallback_line(c) == ""
    common._probe_carbon.clear()
    common._carbon_primary.clear()


def test_carbon_has_one_name_its_euro_line():
    etc = common.CARBON_CANDIDATES[0]
    assert etc["label"] == etc["name"] == "EU Carbon ETC (CARB.MI, EUR)"
    assert common.eur_line(etc["ticker"]) == "CARB.MI" and "EUR" in etc["unit"]
    # The USD line is named only in the note that explains the ETC.
    assert "CARB.L" in etc["note"] and "CARB.L" not in etc["label"]
    assert "EU Carbon ETC (CARB.L, USD)" in common.OLD_CARBON_NAMES


def test_icln_fallback_says_it_is_not_a_carbon_price():
    icln = next(c for c in common.CARBON_CANDIDATES if c["ticker"] == "ICLN")
    assert "not a carbon price" in common.carbon_fallback_line(icln)


# ─── 6. Book legs without data ───

def test_missing_book_legs_names_a_held_leg(monkeypatch):
    idx = pd.bdate_range("2026-06-01", "2026-12-16")
    full = {t: pd.DataFrame({t: np.linspace(50, 60, len(idx))}, index=idx) for t in ("TTF=F", "EURUSD=X")}
    full["CARB.MI"] = pd.DataFrame()
    monkeypatch.setattr(common, "shared_download", lambda t, s: full[t])
    monkeypatch.setattr(common, "futures_row_state", lambda day, now=None: "close")
    pos = {"TTF Natural Gas": 10.0, "EU Carbon ETC": 2.0}
    miss = common.missing_book_legs(idx[0], idx[-1], pos, "EU Carbon ETC", "CARB.L")
    assert [m["name"] for m in miss] == ["EU Carbon ETC"]
    assert miss[0]["position"] == 2.0 and "no prices" in miss[0]["reason"]
    # A position at zero is not listed even without data.
    pos["EU Carbon ETC"] = 0.0
    assert common.missing_book_legs(idx[0], idx[-1], pos, "EU Carbon ETC", "CARB.L") == []
    # Both positions are in euros: no book series without its own prices.
    assert common.book_returns_panel.__wrapped__(idx[0], idx[-1], "EU Carbon ETC", "CARB.L") is None


def test_book_needs_no_eurusd(monkeypatch):
    """The gas and carbon book is in euros (TTF, and EU Carbon ETC on its euro line): EUR/USD missing changes
    nothing. A USD proxy fund still needs it."""
    idx = pd.bdate_range("2026-06-01", "2026-12-16")
    full = {t: pd.DataFrame({t: np.linspace(50, 60, len(idx))}, index=idx) for t in ("TTF=F", "CARB.MI", "KRBN")}
    full["EURUSD=X"] = pd.DataFrame()
    monkeypatch.setattr(common, "shared_download", lambda t, s: full[t])
    monkeypatch.setattr(common, "futures_row_state", lambda day, now=None: "close")
    pos = {"TTF Natural Gas": 1.0, "EU Carbon ETC": 0.2}
    assert common.missing_book_legs(idx[0], idx[-1], pos, "EU Carbon ETC", "CARB.L") == []
    panel = common.book_returns_panel.__wrapped__(idx[0], idx[-1], "EU Carbon ETC", "CARB.L")
    assert list(panel.columns) == ["TTF Natural Gas", "EU Carbon ETC"]
    miss = common.missing_book_legs(idx[0], idx[-1], {"TTF Natural Gas": 1.0, "Global Carbon": 0.2},
                                    "Global Carbon", "KRBN")
    assert [m["name"] for m in miss] == ["Global Carbon"] and "EUR/USD" in miss[0]["reason"]


# ─── 7. One fetch for the header and the curve front ───

def _hourly_stub(symbols, vols=None):
    idx = pd.date_range("2026-12-16 09:00", periods=3, freq="h", tz="Europe/Berlin")
    close = pd.DataFrame({s: [1.0, 2.0, 3.0] for s in symbols}, index=idx)
    vol = pd.DataFrame({s: (vols or {}).get(s, [1, 1, 1]) for s in symbols}, index=idx)
    return dict(close=close, volume=vol)


def test_curve_front_is_the_header_download(monkeypatch):
    today = pd.Timestamp("2026-12-17").date()
    days = pd.bdate_range("2026-12-01", "2026-12-17")
    syms = [f"CL{common.MONTH_CODES[(11 + k) % 12]}{(2026 + (11 + k) // 12) % 100:02d}.NYM" for k in range(15)]
    assert syms[:2] == ["CLZ26.NYM", "CLF27.NYM"]
    own = pd.DataFrame({s: 70.0 - i for i, s in enumerate(syms)}, index=days)
    data = pd.concat({"Close": own, "High": own + 1, "Low": own - 1}, axis=1)
    batch = pd.DataFrame({"CL=F": 80.59, "CLF27.NYM": 80.59, "CLG27.NYM": 80.0}, index=days)
    batch.attrs["volume"] = pd.Series(1.0, index=days)
    monkeypatch.setattr(common, "_curve_download", lambda symbols, start: data)
    monkeypatch.setattr(common, "shared_download", lambda t, s: batch)
    monkeypatch.setattr(common, "_hourly_bars", lambda symbols: _hourly_stub(symbols))
    curve = common.forward_curve("CL", today=today)
    row = curve.set_index("Contract")
    assert row.loc["CLF27.NYM", "Price"] == 80.59     # the header's download, not the curve's own 70.0
    assert row.loc["CLG27.NYM", "Price"] == 80.0
    assert row.loc["CLH27.NYM", "Price"] == own["CLH27.NYM"].iloc[-1]


# ─── 8. Last hour traded counts only bars with volume ───

def test_last_hours_skips_zero_volume_bars(monkeypatch):
    monkeypatch.setattr(common, "_hourly_bars",
                        lambda symbols: _hourly_stub(symbols, {"BZN27.NYM": [5, 0, 0], "BZQ27.NYM": [0, 0, 0]}))
    out = common._last_hours(["BZN27.NYM", "BZQ27.NYM", "BZU27.NYM"])
    assert out[0] == pd.Timestamp("2026-12-16 09:00", tz="Europe/Berlin")
    assert pd.isna(out[1])
    assert out[2] == pd.Timestamp("2026-12-16 11:00", tz="Europe/Berlin")


# ─── 9. Prices at or below zero ───

def test_pct_change_not_defined_across_a_non_positive_price():
    assert common.pct_change_defined(10.01, -37.63) is None
    assert common.pct_change_defined(-37.63, 18.27) is None
    assert common.pct_change_defined(10.01, 20.11) == pytest.approx(-50.22, abs=0.01)


def test_wti_april_2020_header_and_statistics(monkeypatch):
    # WTI settlements around 20 Apr 2020 (NYMEX CL May 20 contract, as on Yahoo CL=F).
    days = pd.bdate_range("2020-01-02", "2020-04-21")
    px = pd.Series(np.linspace(60, 20, len(days)), index=days)
    px.loc["2020-04-17"], px.loc["2020-04-20"], px.loc["2020-04-21"] = 18.27, -37.63, 10.01
    batches = {"CL=F": pd.DataFrame({"CL=F": px}), "BZ=F": pd.DataFrame({"BZ=F": px.abs() + 5})}
    monkeypatch.setattr(common, "_download_batch", _batch_for(batches))
    monkeypatch.setattr(common, "shared_download", lambda t, s: batches[t].copy())
    monkeypatch.setattr(common, "futures_row_state", lambda day, now=None: "close")
    core = _wrapped(common.compute_core)("CL=F", "BZ=F", days[0].date(), days[-1].date())
    hp = core["header_price"]
    assert hp.loc["2020-04-20"] == -37.63 and core["nonpos_days"] == [pd.Timestamp("2020-04-20")]
    assert common.pct_change_defined(hp.iloc[-1], hp.iloc[-2]) is None
    # No statistic starts or ends on the negative day.
    r = core["df_analysis"]["Returns"]
    assert pd.isna(r.get(pd.Timestamp("2020-04-21"))) and pd.Timestamp("2020-04-20") not in r.index
    assert core["returns_clean"].min() > -0.5


# ─── 10. Carbon on its euro line ───

def test_eur_line_of_the_carbon_etc():
    assert common.eur_line("CARB.L") == "CARB.MI"
    assert common.eur_line("KRBN") == "KRBN"


def test_repeated_last_row_from_yahoo_is_dropped(monkeypatch):
    # Audit r5/33 B3: Yahoo repeated its last row; the Power page stopped on "The truth value of a Series is
    # ambiguous" and the Risk book on "cannot reindex on an axis with duplicate labels".
    idx = pd.bdate_range("2026-01-01", "2026-12-18")
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["BZ=F"]])
    d = pd.DataFrame(np.c_[np.linspace(60, 70, len(idx)), np.full(len(idx), 100.0)], index=idx, columns=cols)
    d = pd.concat([d, d.iloc[[-1]]])
    monkeypatch.setattr(common, "_batch_contracts", lambda t, day: [])
    monkeypatch.setattr(common.yf, "download", lambda *a, **k: d)
    out = common._download_batch.__wrapped__("BZ=F", idx[0].date(), idx[-1].date())
    assert out.index.is_unique and len(out) == len(idx) and out["BZ=F"].iloc[-1] == 70.0
