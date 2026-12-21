"""Offline tests of power_data: no API token or URL in any message the page shows, the year-end (next year's power
prices on 31 Dec, EEX's current-year report missing before its first auction), the year-end auction pause and the
generation shares. No network: requests and the fetchers are replaced."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import power_data  # noqa: E402

FAKE = "FAKE-TOKEN-0000-1111-2222"
D = dt.date


def _full_url(url, params):
    return requests.Request("GET", url, params=params).prepare().url


def _http_error(code, url):
    r = requests.Response()
    r.status_code, r.url, r.reason, r._content = code, url, "Error", b""
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        return e
    raise AssertionError("no HTTPError raised")


def _fake_get(kind):
    """requests.get stand-in for the ENTSO-E call: fails the way requests does, with the full URL in the message."""
    def get(url, params=None, **kw):
        full = _full_url(url, params)
        assert FAKE in full                        # the token is in the URL, so the message would carry it
        if kind == "connection":
            raise requests.ConnectionError(
                f"HTTPSConnectionPool(host='web-api.tp.entsoe.eu', port=443): Max retries exceeded with url: "
                f"{full.split('.eu', 1)[1]} (Caused by NewConnectionError('Failed to establish a new connection'))")
        if kind == "timeout":
            raise requests.Timeout(f"Read timed out. (read timeout=120) for url: {full}")
        r = requests.Response()
        r.status_code, r.url, r.reason, r._content = kind, full, "Error", b""
        return r
    return get


def _clean(text):
    assert FAKE not in text and "securityToken" not in text
    assert "http" not in text.lower().replace("http ", "") and "?" not in text and "url" not in text.lower()


@pytest.mark.parametrize("kind, words", [("connection", "connection failed"), ("timeout", "no answer in time"),
                                         (429, "HTTP 429"), (500, "HTTP 500"), (503, "HTTP 503")])
def test_entsoe_failure_note_has_no_token(monkeypatch, kind, words):
    monkeypatch.setattr(power_data, "_entsoe_token", lambda: FAKE)
    monkeypatch.setattr(power_data.requests, "get", _fake_get(kind))
    monkeypatch.setattr(power_data, "_fetch_energy_charts_year",
                        lambda year, bzn: (pd.Series([1.0], index=pd.DatetimeIndex(["2026-01-01"], tz="Europe/Berlin")),
                                           "Energy-Charts API (Fraunhofer ISE)."))
    _, source, note = power_data._fetch_power_year(2026, "DE-LU")
    _clean(note)
    assert note == f"ENTSO-E unavailable ({words}); Energy-Charts used instead"


def test_plain_error_strips_token_and_query_string_from_any_message():
    e = RuntimeError(f"bad answer from https://web-api.tp.entsoe.eu/api?securityToken={FAKE}&documentType=A44 now")
    out = power_data.plain_error(e, FAKE)
    _clean(out)
    assert out == "bad answer from now"
    assert power_data.plain_error(ValueError(f"token {FAKE} rejected"), FAKE) == "token *** rejected"


def test_load_power_errors_are_plain(monkeypatch):
    url = "https://api.energy-charts.info/price?bzn=DE-LU&start=2025-12-31&end=2027-01-01"

    def fetch(year, bzn="DE-LU"):
        raise _http_error(503, url)
    monkeypatch.setattr(power_data, "fetch_power_year", fetch)
    _, _, errors = power_data.load_power(D(2026, 1, 1), D(2026, 3, 1), today=D(2026, 12, 20))
    assert errors == ["2026: HTTP 503"]


def _series(year):
    idx = pd.date_range(f"{year}-12-30", periods=48, freq="h", tz="Europe/Berlin")
    return pd.Series(100.0, index=idx[idx.year == year])


def test_31_dec_next_year_failure_not_reported(monkeypatch):
    # 31 Dec 2026: the range ends tomorrow, 1 Jan 2027; Energy-Charts answers "400 end must be >= start" for 2027.
    def fetch(year, bzn="DE-LU"):
        if year == 2027:
            raise _http_error(400, "https://api.energy-charts.info/price?bzn=DE-LU&start=2026-12-31&end=2028-01-01")
        return _series(year), "Energy-Charts API (Fraunhofer ISE).", ""
    monkeypatch.setattr(power_data, "fetch_power_year", fetch)
    prices, sources, errors = power_data.load_power(D(2026, 12, 1), D(2027, 1, 1), today=D(2026, 12, 31))
    assert errors == [] and list(sources) == [2026] and len(prices)
    # From 1 Jan the year is the current one: a failure is reported, in plain words.
    _, _, errors = power_data.load_power(D(2026, 12, 1), D(2027, 1, 2), today=D(2027, 1, 2))
    assert errors == ["2027: HTTP 400"]


def _eex(missing_code):
    def fetch(year):
        if year == 2027:
            raise _http_error(missing_code, power_data.EEX_URL.format(year=2027))
        return pd.Series([81.04, 80.86], index=pd.DatetimeIndex(["2026-12-11", "2026-12-14"]))
    return fetch


@pytest.mark.parametrize("today", [D(2026, 12, 31), D(2027, 1, 1), D(2027, 1, 4), D(2027, 1, 7), D(2027, 1, 13)])
def test_eex_report_missing_before_first_auction_not_reported(monkeypatch, today):
    monkeypatch.setattr(power_data, "fetch_eex_year", _eex(404))
    s, errors = power_data.load_eua_auctions(D(2026, 12, 1), today, today=today)
    assert errors == [] and s.index[-1] == pd.Timestamp("2026-12-14")


def test_eex_report_still_missing_a_week_after_first_auction_is_reported_plainly(monkeypatch):
    monkeypatch.setattr(power_data, "fetch_eex_year", _eex(404))
    _, errors = power_data.load_eua_auctions(D(2026, 12, 1), D(2027, 1, 20), today=D(2027, 1, 20))
    assert errors == ["2027: EEX has not published its 2027 report"]
    monkeypatch.setattr(power_data, "fetch_eex_year", _eex(500))
    _, errors = power_data.load_eua_auctions(D(2026, 12, 1), D(2027, 1, 4), today=D(2027, 1, 4))
    assert errors == ["2027: HTTP 500"]


def test_eex_first_2027_auction_date():
    # EEX ETS1 Auction Calendar 2027 (30.9.2026), pages 2 and 12; EEX Auction Calendar 24.11.2026, page 10.
    assert power_data.EEX_YEAR_END_PAUSE[2026] == (D(2026, 12, 14), D(2027, 1, 7))


def test_year_end_pause_from_data_and_from_calendar():
    a = pd.Series(1.0, index=pd.DatetimeIndex(["2025-12-12", "2025-12-15", "2026-01-07", "2026-03-02",
                                               "2026-12-11", "2026-12-14"]))
    assert power_data.year_end_pause(a, "2025-12-15") == (pd.Timestamp("2025-12-15"), pd.Timestamp("2026-01-07"))
    assert power_data.year_end_pause(a, "2025-12-12") is None        # the next auction is in December
    assert power_data.year_end_pause(a, "2026-01-07") is None        # not December
    # The 2026 pause is not yet in the data: the published calendar gives its end.
    assert power_data.year_end_pause(a, "2026-12-14") == (pd.Timestamp("2026-12-14"), pd.Timestamp("2027-01-07"))
    assert power_data.year_end_pause(a, "2026-12-11") is None


def _gen(days, gas=20.0, lignite=15.0, hard=10.0, oil=0.5, total=100.0, drop_last_day_from=None):
    idx = pd.date_range(days[0], periods=96 * len(days), freq="15min", tz="Europe/Berlin")
    g = pd.DataFrame({"gas": gas, "lignite": lignite, "hard coal": hard, "oil": oil, "total": total}, index=idx)
    if drop_last_day_from:
        g = g[g.index < pd.Timestamp(drop_last_day_from, tz="Europe/Berlin")]
    return g


def test_generation_shares_last_30_complete_days():
    days = pd.date_range("2026-11-01", "2026-12-20", freq="D")
    g = _gen(days, drop_last_day_from="2026-12-20 10:00")   # today's generation comes with a lag: a part day
    g.loc[g.index < pd.Timestamp("2026-11-15", tz="Europe/Berlin"), "gas"] = 90.0   # outside the window
    shares, first, last = power_data.generation_shares(g)
    assert last == pd.Timestamp("2026-12-19") and first == pd.Timestamp("2026-11-20")
    assert shares == pytest.approx({"gas": 0.20, "lignite": 0.15, "hard coal": 0.10, "oil": 0.005})
    assert power_data.generation_shares(g.iloc[:0]) is None


def test_gas_weighted_price_complete_days_only():
    days = pd.date_range("2026-12-01", "2026-12-03", freq="D")
    gas = _gen(days, drop_last_day_from="2026-12-03 12:00")["gas"]
    prices = pd.Series(np.arange(len(gas), dtype=float), index=gas.index)
    out = power_data.gas_weighted_price(prices, gas)
    assert list(out.index) == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")]


def test_peak_wind_weekday_peak_hours_complete_days_only():
    # Wind 10 GW outside 08:00 to 20:00 and 2 GW inside on Thu 03 Dec 2026; Fri 04 Dec is a part day (lag), the
    # weekend has no peak block; shares are unchanged by the wind column.
    days = pd.date_range("2026-12-03", "2026-12-06", freq="D")
    g = _gen(days, drop_last_day_from="2026-12-04 12:00")
    g["wind"] = 10000.0
    g.loc[power_data.is_peak(g.index), "wind"] = 2000.0
    w = power_data.peak_wind(g)
    assert list(w.index) == [pd.Timestamp("2026-12-03")] and w.iloc[0] == pytest.approx(2.0)
    assert power_data.peak_wind(g.drop(columns="wind")).empty
    shares, _, _ = power_data.generation_shares(g)
    assert set(shares) == {"gas", "lignite", "hard coal", "oil"}


def test_eex_current_report_404_late_in_the_year_is_not_called_unpublished(monkeypatch):
    # Audit r5/33 #1: on 21 Dec 2026 a 404 for the 2026 file was reported as "EEX has not published its 2026 report".
    def fetch(year):
        raise _http_error(404, power_data.EEX_URL.format(year=year))
    monkeypatch.setattr(power_data, "fetch_eex_year", fetch)
    _, errors = power_data.load_eua_auctions(D(2026, 12, 1), D(2026, 12, 21), today=D(2026, 12, 21))
    assert errors == ["2026: EEX's report file was not found (HTTP 404)"]
