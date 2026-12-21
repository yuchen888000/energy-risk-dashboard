"""Risk page: market risk of the selected commodity and of a multi-commodity book.

Designed with a trading-house middle office (risk control) in mind.
"""
import datetime as dt
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import common

def _folded(label, *texts):
    """Method notes and caveats under a section, folded into one expander so the figures and the warnings that
    change how a figure reads stay on top. Empty texts are skipped; nothing is drawn when all are empty."""
    texts = [t.strip() for t in texts if t and t.strip()]
    if texts:
        with st.expander(label):
            for t in texts:
                common.fold_caption(t)


def _ord(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _es_below_var99(n_tail, n):
    """Why ES 97.5% can come out below VaR 99%: written once, for the tooltips of the single-commodity and the
    stress-period ES."""
    k = int((n - 1) * 0.01) + 1
    return (f"ES averages the worst {n_tail} days while VaR 99% lies between the {k}{_ord(k)} and "
            f"{k + 1}{_ord(k + 1)} worst, so ES 97.5% can come out slightly below VaR 99%.")


def _nonpos_why(n_days, where=""):
    """Why a day with a zero or negative price drops out (common.simple_returns): written once, for the
    single-commodity VaR and the positions block."""
    return ("a percentage return is not defined across a zero or negative price, so the returns of "
            + ("that day" if n_days == 1 else "each of those days") + f" and the next are left out{where}")


ctx = common.context()
selected_commodity = ctx.selected_commodity
commodity = ctx.commodity
compare_label = ctx.compare_label
start_date, end_date = ctx.start_date, ctx.end_date
CARBON_TICKER = ctx.carbon["ticker"]
CARBON_LABEL = ctx.carbon["label"]
CARBON_SHORT = ctx.carbon["short"]
CARBON_NOTE = ctx.carbon["note"]
# EU Carbon ETC is read from its euro line (CARB.MI, the same ETC on Borsa Italiana), as the book does: the USD line
# (CARB.L) mixes EUR/USD into every move and had no trade on 17 of the last 30 days to 18 Dec 2026, against 2 for
# CARB.MI (2026-12 audits r/05, r/10, r/25, r/31). A proxy fund keeps its own line.
_EUR_LINE = ctx.is_carbon and common.eur_line(commodity['ticker']) != commodity['ticker']
if _EUR_LINE:
    commodity = dict(commodity, ticker=common.eur_line(commodity['ticker']), unit="EUR")
    selected_commodity = f"{CARBON_SHORT} ({commodity['ticker']}, EUR)"
# The same euro line when carbon is the comparison series (the TTF page): one carbon price on the whole page.
compare_ticker = common.eur_line(ctx.compare_ticker) if ctx.compare_ticker == CARBON_TICKER else ctx.compare_ticker
if compare_ticker != ctx.compare_ticker:
    compare_label = f"{CARBON_SHORT} ({compare_ticker}, EUR)"
ANNUAL = common.ANNUAL
_PLANT_EFF = 0.50   # the Power page's central gas plant efficiency, HHV (views/power.py EFFICIENCY)
with st.sidebar.expander("Methodology: Risk page"):
    st.markdown("""
    - **30-Day Rolling Volatility**: equal-weighted standard deviation of simple daily returns
      over 30 trading days, shown annualised (daily x √252) with the daily figure in brackets. This is a
      simplification: RiskMetrics uses exponentially weighted (EWMA) log returns.
    - **Rolling Correlation**: Pearson correlation of daily returns with the comparison asset over 30 days.
      Gaps in the volatility and correlation lines are periods without usable prices, left blank.
    - **Cross-Commodity Matrix** (in the book's diversification section): 4×4 correlation heatmap of the book's
      instruments (full period vs the last 30 trading days, at least 20 with all four returns). On the page of a
      commodity the book does not hold (diesel, or a position of 0) the book sections open with a toggle.
    - **Value at Risk (VaR)**: 95% and 99% historical VaR and 97.5% Expected Shortfall
      from the last 250 trading days, with the full-period figures alongside. Quantiles use
      linear interpolation between the two nearest days; ES averages the days at or below
      the 2.5% quantile.
    - **Backtest now**: the summary at the top also counts the VaR 95% exceptions of the last 60 days (3 expected)
      and calls them too many or too few only when Kupiec's test on those 60 days rejects at 5%. It accepts 1 to 6,
      so a count in that range does not reject the VaR.
    - **GARCH(1,1) Forecast**: Student-t GARCH; daily volatility forecast for each of the next
      10 days, and the 10-day holding-period volatility.
    - **Volatility references**: two references that do not roll with the market: the multiple of
      the Q4 2025 level (median 30-day volatility of Oct to Dec 2025, the last full quarter before the Iran war) and
      the percentile among every 30-day volatility since the start of the data (2017; TTF from Oct 2017; EU Carbon
      ETC from Sep 2021). No Normal / Elevated / Extreme label: there is no industry-standard cut-off for one.
    - **Positions & Limits**: a book of positions in euros. Brent and WTI P&L is converted at each day's
      EUR/USD close. EU Carbon ETC is taken from its euro line (CARB.MI), as on the carbon page. A carbon proxy
      fund is converted in full at EUR/USD.
    - **Diversification check**: the book's parametric VaR with the last 30 days' correlations against the
      last 250 days', with thresholds from up to the book's own last 750 trading days.
    - **Stress-period VaR and ES**: today's positions on the 250 trading days since the start of the data (at most
      400 calendar days) in which they have the largest ES 97.5%, equally weighted, after the Basel
      method (BCBS MAR33.7), shown next to the last 250 days.
    - **Historical scenarios**: today's positions replayed with fixed quantities through six past windows
      (the 2008 Lehman collapse, the 2020 Covid and oil price war, Russia's invasion of Ukraine, the August 2022
      gas peak, the 2026 Iran war, the 2026 US-Iran ceasefire).
    - **Hypothetical scenarios and reverse stress test**: 10-day moves sized from the worst 10-day move in the data
      ([W]; a rise counts only from a start price above the instrument's 10th percentile); for an instrument with a
      short history, the larger of that and Brent's severity in standard deviations ([B]); "Gas falls as oil rises"
      from the worst real 10 days with TTF down and Brent up ([J]); other legs of a narrative scenario at their
      conditional mean ([C]) under the stress-period or the last-3-years covariance, whichever is worse for the
      book, capped at [W]. The reverse stress test gives the fixed-quantity price move whose loss equals the 10-day
      loss limit, under the covariance whose move stays nearer each leg's worst 10-day move.
    """)

st.title("Market Risk")
st.markdown(f"Analysing **{selected_commodity}** vs {compare_label}")
# What the carbon series is, in one line; the full note is in the tooltip.
if _EUR_LINE:
    st.caption(f"An ETC share price in euros ({commodity['ticker']}, Borsa Italiana), not EUA futures in €/tCO2. The "
               f"USD line ({CARBON_TICKER}) appears only where the book's VaR is given before conversion.",
               help=f"**{CARBON_LABEL}**: {CARBON_NOTE} This page uses the same ETC's euro line, "
                    f"{commodity['ticker']}, so its moves carry no EUR/USD.")
elif ctx.is_carbon or compare_ticker == CARBON_TICKER:
    # A fallback benchmark (KRBN, ICLN): its own note, which says what it is (2026-12 audit r/33).
    common.fold_caption(f"Carbon benchmark: **{CARBON_LABEL}**. {CARBON_NOTE}", fold=False)
elif ctx.compare_ticker == CARBON_TICKER:
    st.caption(f"Carbon benchmark: **{compare_label}**, an ETC share price on its euro line that tracks ICE EUA "
               "futures.", help=CARBON_NOTE + f" This page uses the same ETC's euro line, {compare_ticker}.")

if "TTF=F" in (commodity['ticker'], compare_ticker):
    common.show_saved_copy_note(start_date)
core = common.compute_core(commodity['ticker'], compare_ticker, start_date, end_date)
if core is None:
    # The real reason (common.series_status): a failed download is not a range that is too short (r/33).
    _cst = common.series_status(commodity['ticker'], start_date, end_date)
    st.warning(f"No figures for {selected_commodity}: {common.status_reason(_cst)}."
               if _cst['state'] in ('failed', 'after', 'before') else
               f"No figures for {selected_commodity}: only {_cst['rows']} prices from {start_date:%d %b %Y} to "
               f"{end_date:%d %b %Y}, and at least 30 days are needed."
               + (" The range is longer, so the download came back short: try again later."
                  if (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days > 60 else " Choose a longer range."))
    st.stop()
common.show_skipped_days_note(commodity['ticker'], start_date, end_date)
# The page's answer, written at the top from the figures computed below (VaR, backtest, GARCH): filled after the
# single-commodity backtest, before the book, which can stop the page.
_brief_box = st.container(border=True)
_hdr = common.show_price_header(core, commodity['ticker'], selected_commodity, commodity['unit'], end_date, start_date)
# Where the price sits: 12-month high and low and the Q4 2025 level, the reference the volatility heading uses.
if _hdr:
    # The 12-month high and low over the 12 months to the price's day whatever the start date (r/34): the prices from
    # a year before, or from the start date when that is earlier (the Q4 2025 level needs its quarter).
    _pos_from = min(pd.Timestamp(start_date), pd.Timestamp(_hdr['day']) - pd.DateOffset(years=1, days=7))
    _pos_px = common.load_close(commodity['ticker'], _pos_from.date(), end_date)
    _pos = common.price_position(_pos_px if _pos_px.notna().sum() >= 2 else core['df_analysis']['Price'],
                                 _hdr['day'], _hdr['last'])
    _pos_first = _pos_px.dropna().index.min() if _pos_px.notna().any() else None
    _pos_hi = ("its 12-month high" if _pos_first is None or _pos_first <= pd.Timestamp(_hdr['day'])
               - pd.DateOffset(years=1) + pd.Timedelta(days=7) else f"its high since {_pos_first:%b %Y}")
    _lvl = common.vol_summary(core, past_end=end_date < common.berlin_today()).get('level_name', common.Q4_LEVEL)
    common.fold_caption(common.price_position_line(_pos, common.PRICE_DECIMALS.get(commodity['ticker'], 2), _lvl),
                        fold=False)
else:
    _pos, _pos_hi = None, "its 12-month high"
if not ctx.is_carbon and not core['has_compare']:
    _cmp_st = common.series_status(compare_ticker, start_date, end_date)
    common.fold_caption(f"No comparison with {compare_label}: {common.status_reason(_cmp_st)}."
                        if _cmp_st['state'] != 'ok' else
                        f"{compare_label} has limited coverage over the selected range, "
                        "widen the date window for a fuller comparison.")

_stale = [(n, a, b) for n, t in ((selected_commodity, commodity['ticker']),
                                   (compare_label, compare_ticker))
          for a, b in common.stale_periods(t, start_date, end_date)]
if _stale:
    common.fold_caption("Excluded stale prices (5+ identical closes in a row, treated as missing, no return "
               "computed across the gap): "
               + "; ".join(f"{n} {a:%d %b %Y} to {b:%d %b %Y}" for n, a, b in _stale) + ".")

df_analysis = core['df_analysis']
latest_vol, avg_vol = core['latest_vol'], core['avg_vol']
returns_clean = core['returns_clean']
var_95, var_99, es_975 = core['var_95'], core['var_99'], core['es_975']
var_days = core['var_days']
overall_corr = core['overall_corr']
_past_end = end_date < common.berlin_today()
_vs = common.vol_summary(core, name=selected_commodity, with_roll=True, past_end=_past_end)

# ─── Section 2: Price Chart ───
# Each date checked against a primary or contemporaneous source (project spec dashboard_规格/5_事实与来源.md, section E).
# An event is dated by the settlement it moved: news after the close goes on the next trading day.
macro_events = {
    "2021-07-14": "EU Fit for 55 package",
    "2022-02-24": "Russia invades Ukraine",
    "2022-06-03": "EU adopts oil embargo (6th package; pipeline exempt)",
    "2022-09-26": "Nord Stream sabotage",
    "2022-12-05": "EU ban on Russian seaborne crude applies",
    "2023-04-18": "EP adopts ETS reform incl. ETS 2",
    "2024-01-01": "EU ETS extended to shipping",
    "2026-01-01": "CBAM definitive period starts",
    "2026-02-28": "US-Israeli strikes on Iran",
    "2026-03-02": "Qatar halts LNG; IRGC official: Hormuz closed",
    # Trump told CBS on the evening of 9 Mar 2026 that the war was "very complete" (Semafor 9 Mar 2026; Fortune
    # 10 Mar 2026): the fall is in the 10 Mar settlement (TTF -16.05%, WTI -11.94%, Yahoo Finance).
    "2026-03-10": "Trump: Iran war \"very complete\" (9 Mar)",
    # The two-week US-Iran ceasefire announced on the evening of 7 Apr 2026 (Washington): oil's largest daily fall of
    # 2026 came in the 8 Apr settlement (WTI -16.4%, Argus and Bloomberg Law, 8 Apr 2026).
    "2026-04-08": "US-Iran ceasefire (announced 7 Apr)",
    # Trump said at the NATO summit in Ankara that the ceasefire was over (World Oil and Axios, 8 Jul 2026).
    "2026-07-08": "Trump: US-Iran ceasefire is over",
    # The US reinstated its blockade of the Strait of Hormuz (World Oil and MarketWatch, 13 Jul 2026; WTI +9.42%).
    "2026-07-13": "US reinstates Hormuz blockade",
    # US-Iran peace hopes after Iran-Qatar talks (Nation Thailand and political.org, 2 Nov 2026; Brent Feb 27 -7%).
    "2026-11-02": "US-Iran peace talks (Qatar)",
    "2028-01-01": "EU ETS 2 starts (postponed)",
}
# Events by group (the commodity's "events" entry): each chart shows the events that bear on its own price.
# Sources: EU oil-products ban, AP and NPR 3 to 5 Feb 2023; Russian diesel export ban, Moscow Times 8 Jul 2026;
# tanker strikes, US Central Command release of 8 Sep 2026 (S&P Global 9 Sep 2026); the Saudi East-West pipeline,
# attacked on 10 Sep and shut as a precaution on 11 Sep by the Saudi energy ministry (S&P Global 16 Sep 2026, The
# National 11 Sep 2026); copper tariff, NBC News and Argus 8 Jul 2025; refined copper exempted, White House
# fact sheet and proclamation of 30 Jul 2025 (the COMEX fall is in the 31 Jul settlement).
# 2020: OPEC+ talks collapsed on 6 Mar and Saudi Arabia cut prices, oil's worst day since 1991 on 9 Mar (Fortune and
# World Oil, 9 Mar 2020); NYMEX WTI May settled at -37.63 $/barrel on 20 Apr 2020 (S&P Global Platts, 20 Apr 2020;
# CFTC interim staff report, Nov 2020).
# Gas 2022: Gazprom capped Nord Stream 1 flows by 40% on 14 Jun and cut again on 15 Jun (Bloomberg 14 Jun 2022, Interfax
# 15 Jun 2022; TTF +16% and +24%); the TTF front month's all-time high on 26 Aug 2022, after Gazprom announced the
# Nord Stream shutdown on 19 Aug (Argus, 28 Aug 2023; Yahoo's TTF=F close 339.20). TTF topped €100/MWh intraday on
# 28 Oct 2026, the first time since 2022 (S&P Global and GMK Center, 28 and 29 Oct 2026).
# Carbon 2026: Merz said the ETS may need revising or postponing, EUAs' largest fall in nearly four years (S&P Global
# 12 Feb 2026, Carbon Pulse 483057); the Commission published its ETS review proposal on 17 Jul 2026 (ICAP, 17 Jul
# 2026); Council and Parliament agreed on about 121 million extra free allowances for 2026 to 2030 on the evening of
# 12 Nov 2026 (Eunews, 13 Nov 2026), so after the ICE close: dated by the 13 Nov settlement (CARB.MI -2.5%).
_OIL_EVENTS = ("2022-02-24", "2022-06-03", "2022-12-05", "2026-02-28", "2026-03-02", "2026-03-10", "2026-04-08",
               "2026-07-08", "2026-07-13", "2026-11-02")
_GAS_EVENTS = ("2022-02-24", "2022-09-26", "2026-02-28", "2026-03-02", "2026-03-10", "2026-04-08", "2026-07-08",
               "2026-07-13", "2026-11-02")
_CARBON_EVENTS = ("2021-07-14", "2022-02-24", "2023-04-18", "2024-01-01", "2026-01-01", "2028-01-01")
_oil = {**{d: macro_events[d] for d in _OIL_EVENTS},
        "2020-03-09": "Saudi price war after OPEC+ talks fail (6 Mar)",
        "2020-04-20": "WTI settles at -37.63",
        "2026-03-02": "IRGC official: Hormuz closed; Qatar halts LNG",
        "2026-09-08": "US strikes Iranian tankers; Saudi pipeline hit 10 Sep",
        # After the US midterms of 3 Nov, traders priced an end to the Iran war; Trump told the FT the US had no
        # immediate plans to strike Iran (Honolulu Star-Advertiser, 4 Nov 2026, Brent -8.9% intraday; Oilprice.com,
        # 4 Nov 2026, Brent -8.6% at 13:06 ET). Two contemporaneous sources (2026-12 audit r/22).
        "2026-11-04": "After US midterms, bets on an end to the Iran war",
        # Drone and mine attacks on tankers off Basra, Ras al-Khafji and in the Strait of Hormuz on 16 Dec; Brent
        # settled +3.62% at 86.18 (Nation Thailand, 17 Dec 2026). Iran hit at least eight tankers in 24 hours, most
        # on 16 Dec (Al Jazeera, 17 Dec 2026). Two contemporaneous sources (2026-12 audits r/03, r/38).
        "2026-12-16": "Iran attacks at least eight Gulf tankers (to 17 Dec)"}
group_events = {
    "oil": _oil,
    "diesel": {**_oil,
               "2023-02-05": "EU ban on Russian oil products applies",
               "2026-07-08": "Ceasefire over; Russia bans diesel exports"},
    "gas": {**{d: macro_events[d] for d in _GAS_EVENTS},
            "2022-06-14": "Gazprom cuts Nord Stream 1 flows (again 15 Jun)",
            "2022-08-26": "TTF record high (Nord Stream halt notice 19 Aug)",
            "2026-10-28": "TTF tops €100/MWh, first time since 2022"},
    "carbon": {**{d: macro_events[d] for d in _CARBON_EVENTS},
               "2026-02-12": "Merz calls to revise the ETS",
               "2026-07-17": "Commission ETS review proposal",
               "2026-11-13": "Deal on 121m extra free allowances (12 Nov)"},
    "copper": {"2025-07-08": "US announces 50% copper tariff",
               "2025-07-31": "refined copper left out of US tariff (announced 30 Jul)",
               # Reuters via AJOT, 10 Sep 2026: the White House plan for a refined copper duty had stalled; COMEX
               # copper fell 4.95% that day from its record settlement of 9 Sep.
               "2026-09-10": "Report: US refined copper duty plan stalls"},
}
if commodity.get("events") in group_events:
    macro_events = dict(sorted(group_events[commodity["events"]].items()))


def _event_of(day):
    """', <event>' when `day` is the settlement date of an event of this commodity's group, or ''. Only the page's
    own group: a diesel event on another commodity's worst day would name the wrong cause."""
    _l = macro_events.get(f"{pd.Timestamp(day):%Y-%m-%d}")
    return f", {_l}" if _l else ""


st.subheader("Price Trends and Key Events")
fig, ax = plt.subplots(figsize=(14, 5))
# Each series is drawn from its own prices, with gaps (stale periods) left blank.
# The chart keeps non-positive closes, which have no return and are left out of df_analysis (WTI's -37.63 on
# 20 Apr 2020 is a day an oil reader looks for).
_px_all = common.load_close(commodity['ticker'], start_date, end_date).dropna()
_px_line = common.break_gaps(_px_all if len(_px_all) >= len(df_analysis['Price'].dropna())
                             else df_analysis['Price'])
_cmp_line = common.break_gaps(common.load_close(compare_ticker, start_date, end_date))
# Diesel is drawn in $/barrel (x 42 gallons) on Brent's axis: two axes scaled apart would make the lines cross where
# nothing happens, and on one axis the gap between them is the crack spread below.
_px_scale, _px_unit = ((common.GALLONS_PER_BARREL, "$/barrel") if commodity['ticker'] == "HO=F"
                       else (1, commodity['unit']))
ax.plot(_px_line.index, _px_line * _px_scale, color=commodity['color'],
        label=f'{selected_commodity} ({_px_unit}' + (", x 42 gallons)" if _px_scale != 1 else ")"), linewidth=1.5)
# Two series in the same unit (Brent and WTI, $/barrel) share one axis, so their levels can be compared; otherwise the
# comparison gets its own axis.
_same_unit = f"({_px_unit})" in compare_label
ax2 = ax if _same_unit else ax.twinx()
ax2.plot(_cmp_line.index, _cmp_line, color='gray',
         label=compare_label, linewidth=1.2, alpha=0.6)
if not _same_unit:
    # The price line stays above the comparison line.
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

# Events: a dashed line and a small number above the chart, where no price line can hide it; the dates and names are
# listed under the chart. Numbers closer than 2.5% of the axis width are stacked so they do not overlap.
_shown_events = [(pd.Timestamp(d), l) for d, l in macro_events.items()
                 if df_analysis.index.min() <= pd.Timestamp(d) <= df_analysis.index.max()]
_x0, _x1 = df_analysis.index.min(), df_analysis.index.max()
_prev_x, _level = None, 0
for _i, (event_date, label) in enumerate(_shown_events, 1):
    ax.axvline(x=event_date, color='gray', linestyle='--', alpha=0.4)
    _near = _prev_x is not None and (event_date - _prev_x) < (_x1 - _x0) * 0.025
    _level = (_level + 1) % 3 if _near else 0
    ax.annotate(str(_i), xy=(event_date, 1), xycoords=('data', 'axes fraction'), xytext=(0, 2 + 9 * _level),
                textcoords='offset points', ha='center', va='bottom', fontsize=8, color='dimgray',
                annotation_clip=False)
    _prev_x = event_date

ax.set_ylabel(f'{selected_commodity} ({_px_unit})', color=commodity['color'])
if _same_unit:
    ax.set_ylabel(_px_unit)
    ax.legend(loc='upper left', fontsize=8)
else:
    ax2.set_ylabel(compare_label, color='gray')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=8)
ax.set_title(f'{selected_commodity} vs {compare_label}', pad=34 if _shown_events else 6)
plt.tight_layout()
st.pyplot(fig)
if _shown_events:
    common.fold_caption("Events: " + " · ".join(f"**{_i}** {d:%d %b %Y} {l}" for _i, (d, l) in enumerate(_shown_events, 1)),
                        fold=False)
# When the continuous series has switched before the front contract stopped trading (Brent on 23 Oct 2026), its last
# point is a later contract than the front month quoted in the market and on the curve below: say which.
if not _past_end and commodity['ticker'] in common.CURVE_ROOTS and core['rolls'] and core['rolls']['rolls']:
    _root = common.CURVE_ROOTS[commodity['ticker']][0]
    _t_sw, _m_sw = core['rolls']['rolls'][-1][:2]
    _dl_sw = common.contract_delivery(_m_sw, _root)
    _crv0 = common.forward_curve(_root)
    if len(_crv0) and _dl_sw > _crv0.iloc[0]['Delivery']:
        _fd = _crv0.iloc[0]['Delivery']
        common.fold_caption(f"Last point: the {_dl_sw:%b-%y} contract (`{commodity['ticker']}` switched on "
                            f"{_t_sw:%d %b}). The front month, {_fd:%b-%y}, trades until "
                            f"{common.contract_expiry(_root, _fd):%d %b}.")

# ─── Section 2a: Diesel crack spread (diesel only) ───
_cr_brief = None   # the crack line of the answer at the top
if commodity['ticker'] == "HO=F":
    st.subheader("Diesel Crack Spread")
    # Each leg is the front month by the exchange rule: when its series has moved early to the next contract (BZ=F
    # to Mar 27 on 17 Dec 2026 while Feb 27 traded until 30 Dec; HO=F to Feb 27 on 18 Dec, Jan 27 until 31 Dec),
    # the front contract's own close is used.
    _ho_all, _ho_fixed = common.on_rule_front(common.load_close("HO=F", common._DATA_START, end_date),
                                              common.shared_download("HO=F", common._DATA_START), "HO=F")
    _bz_all, _bz_fixed = common.on_rule_front(common.load_close("BZ=F", common._DATA_START, end_date),
                                              common.shared_download("BZ=F", common._DATA_START), "BZ=F")
    _fixed = sorted(set(_ho_fixed) | set(_bz_fixed))
    _crack_all = common.crack_spread(_ho_all, _bz_all)
    if len(_crack_all) > 250:
        _cr_day, _cr_now = _crack_all.index[-1], float(_crack_all.iloc[-1])
        _cr_12m = _crack_all[_crack_all.index > _cr_day - pd.DateOffset(years=1)]
        _cr_pct = (_crack_all < _cr_now).mean() * 100
        _cr_rank = ("highest of all days" if _cr_now >= _crack_all.max() else
                    "lowest of all days" if _cr_now <= _crack_all.min() else
                    f"{common._ordinal(min(max(_cr_pct, 1), 99))} percentile of all days")
        _cr_state = common.futures_row_state(_cr_day)
        _cr_show = _crack_all[(_crack_all.index >= pd.Timestamp(start_date))]
        # Days a leg's series can splice two contracts (an expiring contract's last day, the switch the day after).
        # Only those with a move larger than 95% of the other days' moves are marked (common.large_roll_moves).
        _cr_roll = common.large_roll_moves(_cr_show, common.crack_roll_days(_cr_show.index))
        fig_cr, ax_cr = plt.subplots(figsize=(14, 3.2))
        ax_cr.plot(_cr_show.index, _cr_show.values, color=commodity['color'], linewidth=1.2)
        if len(_cr_roll):
            ax_cr.scatter(_cr_roll, _cr_show.loc[_cr_roll].values, s=10, color='black', zorder=3,
                          label="Roll day with a move larger than on 95% of other days: can be the gap between "
                                "two contracts")
            ax_cr.legend(fontsize=8, loc='upper left')
        ax_cr.axhline(0, color='gray', linewidth=0.6)
        ax_cr.set_ylabel("$/barrel")
        ax_cr.set_title("NY Harbor diesel minus Brent futures, $/barrel")
        plt.tight_layout()
        st.pyplot(fig_cr)
        # Direction against a month ago and against Oct to Dec 2025, the quarter the volatility heading uses.
        _cr_ago = common.value_ago(_crack_all, _cr_day)
        _cr_q = _crack_all[(_crack_all.index >= common.PREWAR_START) & (_crack_all.index <= common.PREWAR_END)]
        _cr_lvl = _vs.get("level_name", common.Q4_LEVEL).removeprefix("the ")
        _ho_m = common.front_by_rule("HO", _cr_day)
        _bz_m = common.front_by_rule("BZ", _cr_day)
        st.markdown(f"**{_cr_now:.2f} $/barrel** on {_cr_day:%d %b %Y}"
                    + (" (latest price, not yet the settlement)" if _cr_state != 'close' else "")
                    + (f", diesel {_ho_m:%b-%y} against Brent {_bz_m:%b-%y}" if _ho_m and _bz_m else "")
                    + (f" · a month ago {_cr_ago[1]:.2f} ({_cr_ago[0]:%d %b})" if _cr_ago else "")
                    + (f" · {_cr_lvl} {_cr_q.median():.2f} (median)"
                       if len(_cr_q) >= 40 and _cr_day > common.PREWAR_END else "")
                    + f" · last 12 months {_cr_12m.min():.2f} to {_cr_12m.max():.2f} · "
                    f"{_cr_rank} since {_crack_all.index[0]:%b %Y}")
        st.caption("A US crack: NY Harbor ULSD minus NYMEX Brent, not the ICE gasoil crack (the European benchmark) "
                   "and not a refinery margin.",
                   help="One barrel of NY Harbor ULSD (`HO=F` x 42 gallons) minus one barrel of NYMEX Brent "
                            "futures (`BZ=F`, not Dated Brent), each at its front month by the exchange rule: Brent's "
                            "delivers one month later"
                            + (f"; from {_fixed[0]:%d %b %Y}, when a series had already moved to the next contract, "
                               "the front contract's own close is used" if _fixed else "")
                            + ". A US crack, not the ICE gasoil crack, the European benchmark, and not a refinery "
                            "margin. Black dots: a leg's last trading day or the day after, when its series moves to "
                            "the next contract, marked only when the move is larger than on 95% of the other days. "
                            "The move on those days can be the gap between two contracts, not the market (31 Mar "
                            "2026: Brent May-26 expired at 118.35, Jun-26 103.97).")
        # For the answer at the top: the crack now and a month ago, and how much of diesel's move over the month it
        # explains (diesel x 42 = crack + Brent on every day both have a close; 2026-12 audits r/04, r/23, r/29, r/30).
        if _cr_ago:
            _d42 = (_ho_all * common.GALLONS_PER_BARREL).reindex(_crack_all.index)
            _bz_c = _bz_all.reindex(_crack_all.index)
            _cr_brief = dict(now=_cr_now, ago=_cr_ago[1], ago_day=_cr_ago[0],
                             d_diesel=float(_d42.loc[_cr_day] - _d42.loc[_cr_ago[0]]),
                             d_crack=_cr_now - _cr_ago[1], d_brent=float(_bz_c.loc[_cr_day] - _bz_c.loc[_cr_ago[0]]))

# ─── Section 2b: Forward Curve ───
_MIN_CONTRACTS = 3
_MIN_SEASON = 3   # monthly contracts a season needs before its average is shown
if commodity['ticker'] in common.CURVE_ROOTS:
    st.subheader(f"Forward Curve: {selected_commodity}")
if commodity['ticker'] not in common.CURVE_ROOTS:
    if ctx.is_carbon:
        st.caption("No forward curve for carbon: Yahoo Finance has no EUA futures strip, and this series is an ETC.",
                   help="EUA futures trade on ICE Endex, with the December contracts as the benchmark. Yahoo Finance "
                        "has no free monthly EUA contracts, and the carbon series on this page is an exchange-traded "
                        "product, not a futures strip.")
else:
    curve_root, curve_unit = common.CURVE_ROOTS[commodity['ticker']]
    _dec = common.PRICE_DECIMALS.get(commodity['ticker'], 2)
    curve = common.forward_curve(curve_root)
    if len(curve) < _MIN_CONTRACTS:
        common.fold_caption(f"No forward curve shown: Yahoo Finance returned fresh prices for only {len(curve)} monthly "
                   f"{curve_root} contracts right now (at least {_MIN_CONTRACTS} needed). "
                   "Missing contracts are not filled in.")
    else:
        n_curve = len(curve)
        first_trade, last_trade = curve['Last trade'].min(), curve['Last trade'].max()
        # One day for the whole curve: when the contracts' latest prices are from different days, the curve, the
        # front tile and the spread all use the closes of the last day every contract has one ('Common day'), so the
        # shape is not a mix of two days (Brent on 17 Dec 2026: 8 of 12 points of 16 Dec, May 27 below Jun 27). The
        # latest prices stay in the table below.
        # A single thin contract a day or two behind (TTF Mar 27 on 18 Dec 2026, one trade on 16 Dec) does not pull the
        # whole curve back: then the latest prices are drawn and that point is hollow. One day is used when at least
        # half the contracts, or one of the two ends of the spread, are behind the latest day.
        _cd = curve['Common day'].iloc[0] if 'Common day' in curve else pd.NaT
        _use_common = common.curve_one_day(curve)
        if _use_common:
            curve = curve.assign(**{'Latest price': curve['Price'], 'Price': curve['Common price']})
        _plot_day = _cd if _use_common else last_trade
        front, back = curve.iloc[0], curve.iloc[-1]
        # On a past end date the curve is still today's (Yahoo Finance no longer lists the contracts that traded
        # then), so the tiles would put today's front month next to a header of another date: say it before them
        # and date the tiles.
        # Diesel's header shows the last settlement while the curve has the latest prices: the tiles are dated so the
        # two prices of the same contract are not read as one.
        _asof_pfx = (f"{_plot_day:%d %b %Y} latest price, not the settlement, "
                     if (commodity['ticker'] in common.SETTLED_ONLY and not _past_end
                         and common.futures_row_state(_plot_day) != 'close')
                     else f"{_plot_day:%d %b %Y}, " if (_past_end or _use_common
                                                        or commodity['ticker'] in common.SETTLED_ONLY)
                     else "")
        if _past_end:
            st.markdown(f"⚠️ This curve is today's ({last_trade:%d %b %Y}), not as of the end date "
                        f"({end_date:%d %b %Y}). The page draws the curve from the latest prices only.")
        settled = (f"{_plot_day:%d %b %Y}" if _use_common or first_trade == last_trade
                   else f"{first_trade:%d %b} to {last_trade:%d %b %Y}")
        # A row of today's New York date is a latest price; one of the day before (Monday to Thursday) may not
        # yet be the settlement; an older one is a close (common.futures_row_state). All the wording comes from
        # common.
        _curve_words = common.futures_curve_words([_plot_day] if _use_common else curve['Last trade'],
                                                  _plot_day if _use_common else front['Last trade'], settled)
        if _use_common:
            _curve_words['title'] = (f"{'closes' if _curve_words['state'] == 'close' else 'prices'} of {settled}, "
                                     f"the last day all {n_curve} contracts have one")
        # A real monthly axis: months with no contract stay empty and the line is not drawn across them.
        labels_fc = list(curve['Delivery'])
        _all_months = pd.date_range(curve['Delivery'].min(), curve['Delivery'].max(), freq='MS')
        _line = curve.set_index('Delivery')['Price'].reindex(_all_months)
        _gaps = [f"{m:%b-%y}" for m in _all_months[_line.isna()]]
        fig_fc, ax_fc = plt.subplots(figsize=(14, 3.8))
        ax_fc.plot(_all_months, _line.values, color=commodity['color'], linewidth=1.5, zorder=1)
        ax_fc.set_xticks(_all_months)
        ax_fc.set_xticklabels([f"{m:%b-%y}" for m in _all_months])
        _expiry = common.contract_expiry(curve_root, front['Delivery'])
        _exp_help = (f"Front month {front['Delivery']:%b-%y}: last trading day {_expiry:%d %b %Y} "
                     f"({common.EXPIRY_RULES[curve_root]}; {common.expiry_cal_note(curve_root)})."
                     if _expiry is not None else None)

        if curve_root == "TTF":
            # Gas curves are seasonal: winter delivery carries a heating premium, so front
            # vs. back month says little. Compare winter and summer contracts instead.
            curve['Season'] = curve['Delivery'].map(common.gas_season)
            seasons = (curve.groupby('Season', sort=False)
                       .agg(Price=('Price', 'mean'), Contracts=('Price', 'size'),
                            From=('Delivery', 'min'), To=('Delivery', 'max')))
            # The next winter against the summer that follows it (not a leftover summer month
            # before that winter); without one, the nearest summer on the curve.
            winter = next((k for k in seasons.index if k.startswith("Winter")), None)
            summers = [k for k in seasons.index if k.startswith("Summer")]
            summer = next((k for k in summers if winter is None or seasons.loc[k, 'From'] > seasons.loc[winter, 'From']),
                          summers[0] if summers else None)
            curve_shape = "Seasonal curve"

            # Contracts of a season still trading, by the same expiry rule as the curve (common.contract_expiry);
            # a contract on its last trading day counts, as it does on the curve.
            _asof = curve['Last trade'].max()

            def _open_months(key):
                _y = int(key.split()[-1].split('/')[0]) + 2000
                months = (pd.date_range(f"{_y}-10-01", f"{_y + 1}-03-01", freq='MS') if key.startswith("Winter")
                          else pd.date_range(f"{_y}-04-01", f"{_y}-09-01", freq='MS'))
                return sum(not common.contract_expired(curve_root, m, _asof) for m in months)

            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.markdown("<h3 style='color:steelblue; margin-top:0'>Seasonal curve</h3>",
                         unsafe_allow_html=True)
            # The front contract's last trading day, as the oil and diesel curves give it (r2/50: TTF had none).
            if _expiry is not None:
                _ttf_left = common.exchange_busday_count(curve_root, last_trade + pd.Timedelta(days=1),
                                                         _expiry + pd.Timedelta(days=1))
                fc1.caption(f"Front month {front['Delivery']:%b-%y}: last trading day {_expiry:%d %b %Y}"
                            + (". Close to expiry the front month can be squeezed." if _ttf_left < 3 else "."),
                            help=_exp_help)
            _season_ok = {}
            for col_fc, key in ((fc2, winter), (fc3, summer)):
                if key is None:
                    continue
                n_season = int(seasons.loc[key, 'Contracts'])
                _season_ok[key] = n_season >= _MIN_SEASON
                if _season_ok[key]:
                    _d = curve.loc[curve['Season'] == key, 'Delivery']
                    col_fc.metric(f"{_asof_pfx}{key} average ({_d.min():%b-%y} to {_d.max():%b-%y})",
                                  f"{seasons.loc[key, 'Price']:.2f} {curve_unit}",
                                  help=f"{n_season} of the {_open_months(key)} contracts still trading are on Yahoo "
                                       "Finance.")
                    # 4-6: say when the contracts averaged are not from the same day
                    _lt = curve.loc[curve['Season'] == key, 'Last trade']
                    _flag_i = {i for i, _ in common.curve_flagged(curve)} if not _use_common else set()
                    _hollow = any(i in _flag_i for i in curve.index[curve['Season'] == key])
                    if not _use_common and _lt.dt.normalize().nunique() > 1:
                        col_fc.caption(f"Prices of {_lt.min():%d %b} to {_lt.max():%d %b}"
                                       + (", hollow points included" if _hollow else ""))
                    elif _hollow:
                        col_fc.caption("Hollow points included.")
                else:
                    # One plain sentence, not "n/a" with "2 of the 2" (2026-12 audit r/32): either the season has
                    # too few months left to trade, or Yahoo Finance lacks some of them.
                    _months = ", ".join(f"{d:%b-%y}" for d in curve.loc[curve['Season'] == key, 'Delivery'])
                    _open = _open_months(key)
                    col_fc.caption(f"No {key} average: "
                                   + (f"only {n_season} of its months still {'trades' if n_season == 1 else 'trade'} "
                                      if n_season >= _open else
                                      f"Yahoo Finance has {n_season} of its {_open} months still trading ")
                                   + f"({_months}), and an average needs {_MIN_SEASON}.")
            # Jan minus May, one number for the storage-refill spread even when a season has too few contracts for
            # an average (18 Dec 2026: May-27 the only summer contract; 2026-12 audits r/01, r/23).
            _dm = pd.to_datetime(curve['Delivery']).dt.month
            _jan = curve[_dm == 1].head(1)
            _may = (curve[(_dm == 5)
                          & (curve['Delivery'] > _jan['Delivery'].iloc[0])].head(1) if len(_jan) else _jan)
            _ss = (f"{winter} − {summer}: {seasons.loc[winter, 'Price'] - seasons.loc[summer, 'Price']:+.2f} "
                   "(season averages)"
                   if winter is not None and summer is not None and _season_ok.get(winter) and _season_ok.get(summer)
                   else "")
            if len(_jan) and len(_may):
                _jm = _jan.iloc[0]['Price'] - _may.iloc[0]['Price']
                fc4.metric(f"{_asof_pfx}{_jan.iloc[0]['Delivery']:%b-%y} − {_may.iloc[0]['Delivery']:%b-%y}",
                           f"{_jm:+.2f} {curve_unit}",
                           help="The January contract minus the May contract after it: a winter month against a month "
                                "in which storage is refilled."
                                + (f" May's price: {_may.iloc[0]['Note']}." if _may.iloc[0].get('Note') else ""))
                if _ss:
                    fc4.caption(_ss)
            elif _ss:
                fc4.metric(_ss.split(":")[0], _ss.split(": ")[1].split(" (")[0] + f" {curve_unit}",
                           help="Average winter contract minus average summer contract: the seasonal premium.")
            else:
                fc4.caption(f"No winter-summer spread: a season needs at least {_MIN_SEASON} contracts.")

            season_colors = ['steelblue' if k.startswith("Winter") else 'darkorange' for k in curve['Season']]
            ax_fc.scatter(labels_fc, curve['Price'], c=season_colors, s=36, zorder=2)
            ax_fc.scatter([], [], c='steelblue', label='Winter (Oct to Mar)')
            ax_fc.scatter([], [], c='darkorange', label='Summer (Apr to Sep)')
            ax_fc.legend(fontsize=8, loc='upper right')
            shape_note = (
                "These are NYMEX Dutch TTF contracts. The European benchmark is ICE Endex TTF, whose prices can "
                "differ slightly. " +
                (f"No contract for {', '.join(_gaps)}: the gap is left empty, not interpolated. " if _gaps else "") +
                "TTF is not labelled contango or backwardation: gas curves are seasonal, with winter "
                "deliveries (Oct to Mar) usually priced above summer (Apr to Sep) because of heating demand "
                "and storage costs, so comparing the front month with the last month mostly measures "
                f"which seasons they fall in. A season average is shown only when at least {_MIN_SEASON} "
                "of its monthly contracts still trading are available. ")
        else:
            fb_spread = front['Price'] - back['Price']
            # Without a common day the two ends can still be of different days: say so (rare: a contract without
            # a close within the fresh window).
            _mixed = not _use_common and front['Last trade'].normalize() != back['Last trade'].normalize()
            if abs(fb_spread) < 0.005 * front['Price']:
                curve_shape, shape_color = "Flat", "gray"
            elif fb_spread < 0:
                curve_shape, shape_color = "Contango", "steelblue"
            else:
                curve_shape, shape_color = "Backwardation", "darkorange"
            back_label = "12th month" if n_curve == 12 else f"month {n_curve} (furthest available)"

            # Brent minus WTI of the same delivery month, on the Brent and WTI pages (2026-12 audits r/02, r/03, r/29).
            _bw = common.brent_wti_spread(end_date) if commodity['ticker'] in ("BZ=F", "CL=F") else None
            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.markdown(f"<h3 style='color:{shape_color}; margin-top:0'>{curve_shape}</h3>",
                         unsafe_allow_html=True)
            # The two ends can hide the prompt end: say when the first month points the other way (r/38).
            _m1_way = (common.first_month_against(front['Price'], curve.iloc[1]['Price'], back['Price'])
                       if n_curve >= 3 else "")
            if _m1_way:
                _sec = curve.iloc[1]
                fc1.caption(f"Over the {n_curve} months shown. The first month is in {_m1_way}: "
                            f"{front['Delivery']:%b-%y} {front['Price']:.{_dec}f}, {_sec['Delivery']:%b-%y} "
                            f"{_sec['Price']:.{_dec}f}.")
                curve_shape = f"{curve_shape} over {n_curve} months, {_m1_way} in the first"
            _left = (common.exchange_busday_count(curve_root, last_trade + pd.Timedelta(days=1),
                                                  _expiry + pd.Timedelta(days=1))
                     if _expiry is not None else None)
            _soon = _left is not None and _left < 3
            fc2.metric(f"{_asof_pfx}Front month ({front['Delivery']:%b-%y}" + (f", expires {_expiry:%d %b}" if _soon else "") + ")",
                       f"{front['Price']:.{_dec}f} {curve_unit}",
                       help=_exp_help)
            if _soon:
                # The roll check of the volatility window (same download) says whether the continuous series
                # has already moved past the front contract.
                _rc = core['rolls'] if not _past_end else None
                _moved = [(t, m) for t, m, _, _ in (_rc['rolls'] if _rc else [])
                          if common.contract_delivery(m, curve_root) > front['Delivery']]
                _follows = (f"`{commodity['ticker']}` has followed the "
                            f"{common.contract_delivery(_moved[-1][1], curve_root):%b-%y} contract since "
                            f"{_moved[-1][0]:%d %b}." if _moved else
                            f"`{commodity['ticker']}` may already follow the next contract.")
                _to_go = (f"{last_trade:%d %b} is its last trading day." if _left == 0 else
                          f"{_left} business day{'s' if _left != 1 else ''} to expiry after the {last_trade:%d %b} close.")
                fc2.caption(f"{_to_go} Close to expiry the front month can be squeezed. {_follows}")
            fc3.metric(f"Front − {back_label} ({back['Delivery']:%b-%y})",
                       f"{fb_spread:+.{_dec}f} {curve_unit}",
                       help=(f"{front['Delivery']:%b-%y} {front['Price']:.{_dec}f} minus {back['Delivery']:%b-%y} "
                             f"{back['Price']:.{_dec}f}, both of {_plot_day:%d %b}."
                             + ("" if _use_common or _curve_words['state'] == 'close' else " " + _curve_words['hover'])
                             if not _mixed else
                             f"Front month price of {front['Last trade']:%d %b}, {back['Delivery']:%b-%y} price of "
                             f"{back['Last trade']:%d %b}: the two ends are from different days."))
            # How the spread has moved: the same two contracts about a month earlier (r2/51: Brent 12.79 on
            # 16 Nov 2026 against 11.71 on 16 Dec).
            _ago_ok = ('Ago day' in curve and pd.notna(curve['Ago day'].iloc[0])
                       and pd.notna(front.get('Ago price')) and pd.notna(back.get('Ago price')))
            _cap3 = ([f"Front {front['Last trade']:%d %b}, back {back['Last trade']:%d %b}"] if _mixed else [])
            if _ago_ok:
                _ago_sp = front['Ago price'] - back['Ago price']
                _r = abs(fb_spread) / abs(_ago_sp) if _ago_sp else np.nan
                _cap3.append(f"{curve['Ago day'].iloc[0]:%d %b}, same two contracts: {_ago_sp:+.{_dec}f} "
                             f"({'little changed' if 0.95 <= _r <= 1.05 else 'steeper now' if _r > 1 else 'flatter now'})"
                             if np.sign(fb_spread) == np.sign(_ago_sp) else
                             f"{curve['Ago day'].iloc[0]:%d %b}, same two contracts: {_ago_sp:+.{_dec}f}")
            if _cap3:
                fc3.caption("; ".join(_cap3))
            if _bw is not None:
                fc4.metric(f"Brent − WTI, {_bw['month']:%b-%y} contracts ({_bw['day']:%d %b})",
                           f"{_bw['level']:+.2f} {curve_unit}",
                           help=f"Brent {_bw['bz']:.2f} minus WTI {_bw['cl']:.2f}, the same delivery month (Brent's "
                                "front month by the exchange rule), closes of the same day. The history uses the "
                                "front-month series (BZ=F minus CL=F), whose delivery months can differ by one.")
                fc4.caption(f"Front-month series: {_bw['now']:+.2f}, {common._ordinal(min(max(_bw['pct'], 1), 99))} "
                            f"percentile since {_bw['start']:%b %Y}"
                            + (f"; Q4 2025 level {_bw['q4']:+.2f} (median)" if _bw['q4'] is not None else ""))
            ax_fc.scatter(labels_fc, curve['Price'], color=commodity['color'], s=30, zorder=2)
            shape_note = (
                "Contango: later deliveries cost more than the front month (spread negative). "
                "Backwardation: the front month costs more (spread positive), usually a sign of tight "
                "prompt supply. The label compares only the front and the last month shown. "
                f"The continuous series in the price chart ({commodity['ticker']}) switches to the next "
                "contract on a day near the front contract's expiry, before or after it, so its last price can "
                "differ from the first contract on this curve. ")

        # Hollow points flag a timing gap between contracts; with one common day there is none to flag.
        _flagged = common.curve_flagged(curve) if not _use_common else []
        if _flagged:
            _fi = [i for i, _ in _flagged]
            ax_fc.scatter([labels_fc[i] for i in _fi], curve['Price'].iloc[_fi], facecolors='white',
                          edgecolors='black', s=44, zorder=3, label='Price less comparable (see the note below)')
            ax_fc.legend(fontsize=8, loc='upper right')
        for x_fc, y_fc in zip(labels_fc, curve['Price']):
            ax_fc.annotate(f"{y_fc:.{_dec}f}", (x_fc, y_fc), textcoords='offset points', xytext=(0, 7),
                           ha='center', fontsize=7)
        ax_fc.set_ylabel(curve_unit)
        ax_fc.set_xlabel('Delivery month')
        ax_fc.set_title(f"{selected_commodity} futures curve, {_curve_words['title']}: {curve_shape.lower()}")
        plt.tight_layout()
        st.pyplot(fig_fc)
        if _flagged:
            st.markdown("⚠️ Hollow points are less comparable with the rest of the curve (one trade that day, "
                        "another time or the saved copy): "
                        + " ".join(f"{curve.iloc[i]['Delivery']:%b-%y}: {w}." for i, w in _flagged),
                        help="The gap to a hollow point can be timing as well as curve shape.")

        with st.expander("Contracts used"):
            _tbl = curve.assign(Delivery=curve['Delivery'].map(lambda d: f"{d:%b %Y}"),
                                Price=curve['Price'].map(lambda v: f"{v:.{_dec}f}"),
                                **{'Last trade': curve['Last trade'].dt.strftime('%Y-%m-%d'),
                                   'Last hour': curve['Last hour'].map(
                                       lambda t: f"{t:%d %b %H:%M}" if pd.notna(t) else "n/a")})
            if _use_common:
                _tbl['Latest price'] = curve['Latest price'].map(lambda v: f"{v:.{_dec}f}")
            st.dataframe(_tbl.drop(columns=['Front since', 'Common day', 'Common price', 'Ago day', 'Ago price',
                                            'Season'], errors='ignore')
                         .rename(columns={'Last hour': 'Last hour traded (Berlin)',
                                          'Price': f"{'Close ' + format(_plot_day, '%d %b') if _use_common else 'Price'} ({curve_unit})",
                                          'Latest price': f'Latest price ({curve_unit})'}),
                         width="stretch", hide_index=True)
        _folded("How the curve is built",
                shape_note
                + f"Monthly NYMEX contracts ({curve_root}<month code><year>.NYM) from Yahoo Finance, delayed. "
                f"A contract is shown if it has a daily close within the last {common.CURVE_FRESH_DAYS} trading "
                "days and has not passed its last trading day (exchange rule and holiday calendar; a contract "
                "on its last trading day is shown), "
                + (f"at its close of {_plot_day:%d %b}, the last day every contract has one; the latest prices are "
                   "in the table. " if _use_common else _curve_words['caption'])
                + "Contracts past their last trading day are not shown, even while Yahoo Finance still "
                "lists them; older or missing contracts are left out and nothing is interpolated. "
                f"{n_curve} of 12 contracts available.")

# ─── Section 1: Volatility (one summary for every page: common.vol_summary) ───
st.subheader("Volatility")
_vol_asof = core['vol_asof']
# Neutral heading: no traffic-light colour, so one window cannot decide the reading on its own.
st.markdown(f"<div style='font-size:1.9rem; font-weight:600; opacity:0.85; line-height:1.3'>{_vs['headline']}</div>"
            f"<div style='font-size:1.25rem; font-weight:500; opacity:0.85; margin:0.2rem 0 0.6rem'>"
            f"{_vs['headline2']}</div>", unsafe_allow_html=True)
_last_px = df_analysis['Price'].dropna().index.max()
_cmp_own = common.load_close(compare_ticker, start_date, end_date).dropna()
_last_cmp = _cmp_own.index.max() if len(_cmp_own) else None   # its own last price, not the last day both have
# TTF=F follows the NYMEX trading calendar, as BZ=F does: when Brent already has a price for a later day and
# TTF=F does not, Yahoo's TTF row for that day is late, not a holiday. Only Brent rows dated before today's New
# York date count (common.ttf_row_late): after New York midnight Yahoo opens today's BZ=F row for the evening session.
_ttf_late = ""
if not _past_end:
    for _n, _t, _d in ((selected_commodity, commodity['ticker'], _last_px), (compare_label, compare_ticker, _last_cmp)):
        if _t == "TTF=F" and _d is not None:
            _bz = common.load_close("BZ=F", (_d - pd.Timedelta(days=7)).date(), common.berlin_today())
            _late_day = common.ttf_row_late(_d, _bz)
            if _late_day is not None:
                _ttf_late = (f" TTF figures end a day earlier than Brent: Yahoo Finance has no TTF=F price for "
                             f"{_late_day:%d %b} in this download, although NYMEX Brent (BZ=F, which usually "
                             "follows the same trading calendar) has one.")
# The comparison series' last value gets the same note when it may not be a close (it enters the correlation and
# the book's P&L), phrased for that series.
_cmp_value_note = ""
if _last_cmp is not None:
    _cn = common.last_value_note(compare_ticker, end_date, _last_cmp)
    if _cn.startswith(" The last value") and ("may" in _cn or "latest price" in _cn):
        _cmp_value_note = f" For {compare_label}, the last value" + _cn[len(" The last value"):]
_last_note = common.last_value_note(commodity['ticker'], end_date, _last_px)
_data_full = (f"Data up to {_last_px:%d %b %Y} for {selected_commodity}"
              + (f", {_last_cmp:%d %b %Y} for {compare_label}" if _last_cmp is not None else "")
              + "." + _ttf_late
              # A futures row of today's New York date is a latest price, one of the day before (Monday to
              # Thursday) may not yet be the settlement (common.futures_row_state, the same rule as the curve).
              + _last_note
              + _cmp_value_note
              # Only the figures the page shows: no multiple when there is no reference quarter yet.
              + (lambda _f: " The " + ", ".join(_f[:-1]) + " and " + _f[-1])(
                  ["volatility", "percentile"]
                  + ([f"multiple of {_vs.get('level_name', common.Q4_LEVEL)}"] if _vs.get('has_multiple') else [])
                  + ["VaR"] + (["the roll check"] if commodity['ticker'] in common.CURVE_ROOTS else []))
              + " all come from one download of the series, computed together.")
# On the page: the dates, what kind of price the last one is (in a few words; the full sentence is in the details)
# and a late TTF row, which changes what the latest figures cover. Definitions and the roll check are folded.
_kind = ("the last value is a live price, not a settlement" if "latest price" in _last_note else
         "the last value may not yet be the settlement" if "may not yet be the settlement" in _last_note else
         "the last value may be an intraday London price" if "London session" in _last_note else "")
# The comparison series' last value in the same few words when it may not be a close (it enters the 30-day
# correlation and the book's last-day P&L).
_cmp_kind = ("a live price" if "latest price" in _cmp_value_note else
             "may not yet be the settlement" if "may not yet be the settlement" in _cmp_value_note else
             "may be an intraday London price" if "London session" in _cmp_value_note else "")
_kinds = [k for k in (_kind, (f"for {compare_label.split(' (')[0]}"
                              + (f", {_last_cmp:%d %b}" if _last_cmp is not None and _last_cmp != _last_px else "")
                              + f", {_cmp_kind}") if _cmp_kind else "") if k]
# The data date only when it says something the price header does not: a live or unsettled value, a late TTF row, or
# statistics that end before the header's price.
if _kinds or _ttf_late or (_hdr and _hdr['day'] != _last_px):
    common.fold_caption(f"Data up to {_last_px:%d %b %Y}" + (f" ({'; '.join(_kinds)})" if _kinds else "") + "."
                        + _ttf_late)
# Roll days stay on the page in one short line only when they move the 30-day volatility by more than one point, or
# when a likely roll could not be identified; otherwise the line is in the details below.
_roll_line = common.roll_line(commodity['ticker'], core.get('rolls'))
_rc_top = core.get('rolls') or {}
_adj_v = _rc_top.get('adjusted_vol')
if _roll_line and (_adj_v is None or latest_vol is None
                   or abs(float(_adj_v) - float(latest_vol)) * ANNUAL > 1):
    common.fold_caption(_roll_line)
_folded("Details: roll days, data dates and the references", _vs['roll'], _vs['detail'], _data_full.replace(_ttf_late, ""))

_vol_series = df_analysis['Volatility'].dropna()
_corr_pairs = df_analysis[['Returns', 'Compare_Returns']].dropna()
# The 30-day correlation of the last day with a price (common.rolling_corr), or n/a with the reason: an older
# figure is not shown in its place.
_corr_now = core['latest_corr']
# The comparison series by its name, not its ticker (the same name as in the "Data up to" line).
_partner = compare_label.split(" (")[0]

# The current 30-day volatility is the heading and the VaR 95% has its own section: two tiles, not four.
mc2, mc3 = st.columns(4)[:2]
mc2.metric("Average Volatility (30-day)", common.fmt_vol(avg_vol),
           help=f"Average 30-day volatility over the selected period ({_vol_series.index.min():%d %b %Y} to "
                f"{_vol_series.index.max():%d %b %Y}).")
if len(_corr_pairs):
    # Two oil futures: the roll days of either leg are left out (common.corr_roll_days); say so, or a reader's own
    # figure on all common days differs (Brent-WTI 0.89 against 0.94, 2026-12 audits r/02, r/27).
    _cr_out = common.corr_roll_days(commodity['ticker'], compare_ticker, df_analysis['Price'].dropna().index,
                                    _cmp_own.index)
    _cr_out = len(_cr_out[(_cr_out >= _corr_pairs.index.min()) & (_cr_out <= _corr_pairs.index.max())])
    mc3.metric(f"Correlation vs {_partner}", f"{overall_corr:.2f}",
               help=f"Pearson correlation of daily returns, {_corr_pairs.index.min():%d %b %Y} to "
                    f"{_corr_pairs.index.max():%d %b %Y} ({len(_corr_pairs):,} common days)."
                    + (f" The contract roll days of either leg ({_cr_out}) are left out: on those days one series "
                       "switches contract and its return includes the gap between two contracts." if _cr_out else ""))
    _corr_note = f"Since {_corr_pairs.index.min():%b %Y}"
    if _corr_now is not None:
        _corr_note += f"; last 30 days: **{_corr_now:.2f}**"
    else:
        _corr_note += "; last 30 days: n/a. " + common.corr_gap_sentence(core)
    mc3.caption(_corr_note)
else:
    mc3.metric(f"Correlation vs {_partner}", "n/a", help="No common days with returns in the selected range.")

# ─── Section 3: Volatility & Correlation ───
vcol1, vcol2 = st.columns(2)
with vcol1:
    st.subheader("30-Day Rolling Volatility")
    _vol_line = common.break_gaps(df_analysis['Volatility'])
    fig_v, ax_v = plt.subplots(figsize=(7, 3.5))
    ax_v.plot(_vol_line.index, _vol_line * ANNUAL, color=commodity['color'], linewidth=1)
    ax_v.set_ylabel('Volatility, annualised (%)')
    ax_v.set_title(f'{selected_commodity}: 30-day rolling volatility, annualised (daily x √252)', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_v)
with vcol2:
    st.subheader("30-Day Rolling Correlation")
    _corr_line = common.break_gaps(df_analysis['Rolling Correlation'])
    fig_c, ax_c = plt.subplots(figsize=(7, 3.5))
    ax_c.plot(_corr_line.index, _corr_line, color='gray', linewidth=1)
    ax_c.axhline(0, color='black', linewidth=0.5)
    ax_c.set_ylim(-1, 1)
    ax_c.set_ylabel('Correlation of daily returns')
    ax_c.set_title(f'{selected_commodity} vs {compare_label}: 30-day rolling correlation', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_c)


# ─── Section 4b: GARCH ───
st.subheader("Where Volatility Is Heading: GARCH Forecast")

garch = common.fit_garch(returns_clean, avg_vol)
if garch is not None:
    forecast_vol = pd.Series(garch['forecast_vol'])
    current_cond_vol = garch['current_cond_vol']
    params = garch['params']
    cum_10d = garch['forecast_cum_10d']

    gc1, gc2, gc3, gc4 = st.columns(4)
    gc1.metric("GARCH volatility now", common.fmt_vol(current_cond_vol),
               help="GARCH(1,1) with Student-t shocks, fitted on past daily returns: the conditional volatility "
                    "of the last day.")
    gc2.metric("Daily vol forecast, day 5", common.fmt_vol(forecast_vol.iloc[4]),
               help="Forecast volatility of the single daily return 5 trading days ahead, not of a 5-day period.")
    gc3.metric("Daily vol forecast, day 10", common.fmt_vol(forecast_vol.iloc[9]),
               help="Forecast volatility of the single daily return 10 trading days ahead, not of a 10-day period.")
    gc4.metric("10-day holding-period vol", f"{cum_10d * np.sqrt(252 / 10):.0f}% ann. ({cum_10d:.2f}% over 10 days)",
               help="Volatility of the cumulative return over the next 10 trading days: square root of the sum "
                    "of the 10 daily forecast variances; annualised x √(252/10).")
    _rc = core.get('rolls')
    _g_adj_txt = ""   # the forecast with the roll days adjusted: on the page when it differs, else in the parameters
    if _rc and _rc.get('rolls'):
        _g_adj = common.roll_adjusted_garch(returns_clean, _rc['rolls'], float(avg_vol))
        if _g_adj is not None:
            _g_adj_txt = (f"With the new contract's own return on the {len(_rc['rolls'])} roll "
                          f"day{'s' if len(_rc['rolls']) != 1 else ''} of the last 30 days: now "
                          f"{common.fmt_vol(_g_adj['current_cond_vol'])}, day 10 "
                          f"{common.fmt_vol(_g_adj['forecast_10d'])}.")
            # Shown on the page only when the roll day moves the forecast by two points or more (annualised).
            if max(abs(_g_adj['current_cond_vol'] - current_cond_vol),
                   abs(_g_adj['forecast_10d'] - float(forecast_vol.iloc[9]))) * ANNUAL >= 2:
                common.fold_caption(_g_adj_txt)
                _g_adj_txt = ""
    # The forecast drifts towards the model's long-run level, which can be far from today's when the fit
    # period holds a crisis; say so on the page, because it changes how the rising or falling path is read.
    _lr = garch.get('garch_long_run')
    _d10 = float(forecast_vol.iloc[9])
    _up = _d10 > current_cond_vol
    # A large last return moves day 1 before any drift (TTF on 4 Nov 2026: 75% today, 82% on day 1, with -7.17%).
    _d1 = float(forecast_vol.iloc[0])
    _px = df_analysis['Price'].dropna()
    _jump = (f"Day 1 is {common.fmt_vol(_d1)}: it reacts to the latest return of the series "
             f"({common.series_return_phrase(commodity['ticker'], start_date, core.get('rolls'), _px)}). "
             if abs(_d1 / current_cond_vol - 1) >= 0.03 else "")
    # The drift sentence only when the whole path, from now and from day 1, moves towards the long-run level
    # (common.garch_drift_explains). Otherwise day 1 moved first, and the path from there is said in one clause.
    _drift_note = common.garch_drift_explains(current_cond_vol, _d1, _d10, _lr)
    if _jump and not _drift_note:
        _after = ("" if _lr is None or not garch.get('garch_long_run_ok') or abs(_d10 / _d1 - 1) < 0.005 else
                  f" From there it {'rises' if _d10 > _d1 else 'falls'} towards the model's long-run level, "
                  f"{common.fmt_vol(_lr)}, and is {common.fmt_vol(_d10)} on day 10.")
        common.fold_caption(_jump.strip() + _after)
    if _drift_note:
        _fit_from, _fit_to = returns_clean.index.min(), returns_clean.index.max()
        # The same event names as the volatility heading (common.vol_summary): the 2020 crash only for oil.
        _ev = []
        if commodity['ticker'] in common._OIL_TICKERS and _fit_from <= pd.Timestamp("2020-03-31") \
                and _fit_to >= pd.Timestamp("2020-04-30"):
            _ev.append("the 2020 crash")
        if commodity['ticker'] in common._NOT_ENERGY:
            if _fit_from <= pd.Timestamp("2025-07-31") and _fit_to >= pd.Timestamp("2025-08-31"):
                _ev.append("the 2025 US copper tariff shock (-22% on 31 Jul 2025)")
        elif _fit_from <= pd.Timestamp("2022-06-30") and _fit_to >= pd.Timestamp("2022-12-31"):
            _ev.append("the 2021-22 crisis")
        # A crisis in the fit period lifts the long-run level, so it explains a rising forecast only.
        _crisis = (", which includes " + " and ".join(_ev)) if _ev and _up else ""
        common.fold_caption(f"{_jump}The forecast {'rises' if _up else 'falls'} from {common.fmt_vol(current_cond_vol)} to "
                   f"{common.fmt_vol(_d10)} by day 10 partly because GARCH moves towards its long-run level, "
                   f"which is {'above' if _up else 'below'} today's and set by the whole fit period "
                   f"({_fit_from:%b %Y} to {_fit_to:%b %Y}{_crisis}).")

    fig_garch, (ax_cv, ax_fc) = plt.subplots(1, 2, figsize=(14, 4))

    cond_vol = common.break_gaps(garch['conditional_volatility'])
    ax_cv.plot(cond_vol.index, cond_vol * ANNUAL, color='purple', linewidth=0.8, alpha=0.8)
    ax_cv.set_ylabel('Conditional volatility, annualised (%)')
    ax_cv.set_title('GARCH(1,1) conditional volatility, annualised')
    ax_cv.fill_between(cond_vol.index, cond_vol * ANNUAL, 0, alpha=0.1, color='purple')

    _ci_lo, _ci_hi = garch['ci_lo'], garch['ci_hi']

    forecast_days = list(range(1, 11))
    ax_fc.plot(forecast_days, forecast_vol.values * ANNUAL, color='purple', linewidth=2, marker='o', markersize=5)
    ax_fc.fill_between(forecast_days, np.asarray(_ci_lo) * ANNUAL, np.asarray(_ci_hi) * ANNUAL,
                       alpha=0.18, color='purple', label='Simulated 90% range of future volatility (parameters fixed)')
    ax_fc.set_xlabel('Days Ahead')
    ax_fc.set_ylabel('Forecast volatility, annualised (%)')
    ax_fc.set_title('Daily volatility forecast, days 1 to 10, annualised')
    ax_fc.set_xticks(forecast_days)
    ax_fc.legend(fontsize=8)

    plt.tight_layout()
    st.pyplot(fig_garch)

    with st.expander("GARCH(1,1) Model Parameters"):
        st.write(f"Fitted on daily returns from {returns_clean.index.min():%d %b %Y} to "
                 f"{returns_clean.index.max():%d %b %Y}.")
        st.write(f"**omega (ω):** {params['omega']:.3g}")
        st.write(f"**alpha (α):** {params['alpha[1]']:.4f} (reaction to recent shocks)")
        st.write(f"**beta (β):** {params['beta[1]']:.4f} (persistence of volatility)")
        persistence = params['alpha[1]'] + params['beta[1]']
        # α + β that rounds to 1 is an integrated GARCH: shocks never fade and there is no long-run level.
        _integrated = persistence >= 0.99995
        st.write(f"**α + β = {persistence:.4f}**, "
                 + ("1 to four decimals: shocks to volatility do not fade" if _integrated else
                    "high persistence (close to 1)" if persistence > 0.95 else "moderate persistence"))
        if garch.get('nu') is not None:
            st.write(f"**Student-t degrees of freedom (ν):** {garch['nu']:.2f} (lower means fatter tails)")
        st.write(f"**Reference level: sample average 30-day volatility = {common.fmt_vol(avg_vol)}**, "
                 "over the selected range. (The Market page's GARCH check uses the 3-year average instead.)")
        if garch['garch_long_run_ok']:
            st.write(f"GARCH long-run volatility √(ω / (1 − α − β)) = {common.fmt_vol(garch['garch_long_run'])}, "
                     "the level the forecast reverts to.")
        elif _integrated:
            st.write("The GARCH long-run volatility √(ω / (1 − α − β)) does not exist here: with α + β equal to 1 "
                     "the model has no finite long-run level, so the forecasts above keep rising with the "
                     "horizon instead of settling.")
        else:
            st.write(f"The GARCH long-run volatility √(ω / (1 − α − β)) is not shown as a number: with "
                     f"α + β = {garch['persistence']:.4f}, 1 − α − β is only {1 - garch['persistence']:.4f}, so "
                     "a small change in α or β moves the result a lot. The forecasts above still move towards it.")
        st.write(f"**Log-Likelihood:** {garch['loglikelihood']:.2f}")
        if _g_adj_txt:
            st.write(_g_adj_txt)
        common.fold_caption("Shaded band: 500 paths simulated by resampling the standardised residuals through the GARCH "
                   "recursion with the fitted parameters held fixed; 5th to 95th percentile of the future "
                   "conditional volatility. It shows the spread of future volatility under this model, not "
                   "uncertainty in the estimated parameters.")

else:
    common.fold_caption("GARCH forecast unavailable for this date range: try a longer window.")


# ─── Section 4: Value at Risk ───
st.subheader(f"Value at Risk (VaR): {selected_commodity}")
st.write(f"One-day loss on a long position, historical simulation on the last {var_days} trading days.")

_first, _last = returns_clean.index.min(), returns_clean.index.max()
# The dates, not a named event: the worst days differ by commodity (Brent's is in 2020).
full_label = f"{_first:%b %Y} to {_last:%b %Y}"
_recent_ret = returns_clean.tail(var_days)


_n_tail = int((_recent_ret <= np.percentile(_recent_ret, 2.5)).sum())

# Contract roll days of the series (Brent and NY Harbor ULSD): the first trading day after the front contract's last
# trading day, when the continuous series moves to the next contract and that day's return includes the gap between
# two contracts. They stay in the VaR; the VaR and ES without them are on a line below, and the max daily loss leads
# with the worst day that is not a roll day (Brent 01 Apr 2026: -14.52%, while WTI fell 1.24% that day).
_roll_days, _roll_what = None, ""
if commodity['ticker'] == "BZ=F":
    # Rule days corrected by the roll check of the latest 30-day window (Yahoo can switch on another day).
    _roll_days = common.brent_roll_set(df_analysis['Price'].dropna().index, core['rolls'])
    _roll_what = ("a Brent roll day (the first trading day after an ICE Brent contract's last trading day, or the "
                  "day the roll check found the switch)")
elif commodity['ticker'] == "HO=F":
    # HO=F moves to the next contract on the first trading day after the front contract's last trading day (Yahoo's
    # HO=F equalled EIA's NYMEX ULSD contract 1 on all 1,819 common days from 2017 to Apr 2024), so that day's return
    # includes the gap between two contracts (1 Nov 2022: HO=F -13.6%, the December contract itself -1.4%).
    _roll_days = pd.DatetimeIndex(sorted(d for d, (_m, _exp) in common.rule_roll_days("HO", returns_clean.index).items()
                                         if d > _exp.normalize()))
    _roll_what = ("a NY Harbor ULSD roll day (the first trading day after a contract's last trading day)")
_ex_roll, _n_roll_in, _var99_ex = common.without_roll_days(_recent_ret, _roll_days)

vc1, vc2, vc3, vc4 = st.columns(4)
for _col, _name, _recent, _full, _help in (
        (vc1, "VaR 95%, 1-day (% of a long position)", var_95, core['var_95_full'], "Loss exceeded on 5% of days."),
        (vc2, "VaR 99%", var_99, core['var_99_full'], "Loss exceeded on 1% of days."),
        (vc3, "ES 97.5%", es_975, core['es_975_full'],
         f"Average return of the {_n_tail} days (of {var_days}) at or below the 2.5% quantile."
         # ES below VaR 99% makes a risk reader stop: the reason is in the tooltip.
         + (" " + _es_below_var99(_n_tail, len(_recent_ret)) if abs(es_975) < abs(var_99) else ""))):
    _col.metric(_name, f"{_recent:.2f}%",
                help=f"Last {var_days} trading days, 1-day horizon. {_help} Quantiles use linear "
                     "interpolation between the two nearest days.")
    _col.caption(f"{full_label}: **{_full:.2f}%**")
# The same three figures without the roll days, on a line of their own: next to the full-period figure the VaR 99%
# without them read as a full-period figure (2026-12 audits r/15, r/18, r/27).
if _var99_ex is not None:
    _v95x, _v99x, _esx = common._var_es(_ex_roll)
    st.caption(f"Last {var_days} trading days without the {_n_roll_in} roll days: VaR 95% **{_v95x:.2f}%**, "
               f"VaR 99% **{_v99x:.2f}%**, ES 97.5% **{_esx:.2f}%**.")

_raw_px = common.load_close(commodity['ticker'], start_date, end_date)
_nonpos = _raw_px[_raw_px <= 0]
if len(_nonpos):
    _why = _nonpos_why(len(_nonpos))
    # 3-2: say which figures the left-out days fall in: the last var_days days (headline) and/or the full period.
    _in_recent = len(_recent_ret) and any(_recent_ret.index[0] <= d <= _recent_ret.index[-1] for d in _nonpos.index)
    _which = (f"the headline (last {var_days} days) and full-period" if _in_recent else "the full-period")
    common.fold_caption(f"⚠️ {selected_commodity} settled at or below zero on "
               + ", ".join(f"{d:%d %b %Y} ({v:.2f})" for d, v in _nonpos.items())
               + f". {_why[0].upper() + _why[1:]}, and {_which} max daily loss, VaR and ES do not include "
                 "that move.")

_worst_recent_day = _recent_ret.idxmin()
_worst_full_day = returns_clean.idxmin()
# A roll day is not a loss anyone had: the headline is the worst day that is not one, the roll day follows.
_roll_worst = _ex_roll is not None and len(_ex_roll) and _worst_recent_day.normalize() in _roll_days.normalize()
_head_day = _ex_roll.idxmin() if _roll_worst else _worst_recent_day
vc4.metric("Max daily loss" + (", excluding roll days" if _roll_worst else ""),
           f"{_recent_ret.loc[_head_day] * 100:.2f}%",
           help=f"Worst daily return in the last {var_days} trading days"
                + (f" that is not {_roll_what}" if _roll_worst else "") + f", on {_head_day:%d %b %Y}.")
vc4.caption(f"on {_head_day:%d %b %Y}{_event_of(_head_day)}"
            + (f"; roll day {_worst_recent_day:%d %b %Y}: **{_recent_ret.min() * 100:.2f}%**" if _roll_worst else "")
            + f"; {full_label}: **{returns_clean.min() * 100:.2f}%** on {_worst_full_day:%d %b %Y}"
              f"{_event_of(_worst_full_day)}")
# The gas risk in the platform's margin terms (2026-12 audit r/40): a TTF move the size of the VaR 95% changes a gas
# plant's fuel cost per MWh of power by price x move / efficiency (50% HHV, the Power page's central plant,
# views/power.py EFFICIENCY). The Power page's own 1-in-20 move of the spread needs its power prices, not
# downloaded here, so the page points to it.
if commodity['ticker'] == "TTF=F" and _hdr:
    st.caption(f"For a gas plant at {_PLANT_EFF:.0%} efficiency (HHV), a TTF move of {abs(var_95):.2f}% (the VaR "
               f"95%) at {_hdr['last']:.2f} €/MWh changes the fuel cost by about "
               f"{abs(var_95) / 100 * _hdr['last'] / _PLANT_EFF:.2f} €/MWh of power. The Power page gives the 1-in-20 "
               "move of the spark spread itself, which also carries the power price.")
_var_notes = []
_var_notes.append(f"Expected Shortfall (ES) 97.5% is the average return on the days at or below the 2.5% quantile "
           f"({_n_tail} of the last {var_days} days): the average loss in the worst 2.5% of days. The Basel Committee "
           "chose ES 97.5% for FRTB because it gives \"a broadly similar level of risk capture as the existing 99th "
           "percentile VaR threshold\" (BCBS, Fundamental review of the trading book, October 2013, p. 18)"
           + ".")
if _roll_days is not None:
    _var_notes.append(f"Roll days: on {_roll_what}, part or all of the move can be the price gap between two "
                      f"contracts, not a real loss. The {_n_roll_in} in the last {var_days} days stay in the VaR and "
                      "ES; the figures without them are on the line under the tiles, and the max daily loss leads "
                      "with the worst day that is not one.")
_brent_roll_days = common.brent_roll_days


if commodity['ticker'] == "TTF=F":
    _ttf_exp = common.ttf_expiry_days(df_analysis['Price'].dropna().index)
    _flag = [d for d in (_worst_recent_day, _worst_full_day) if d in _ttf_exp]
    if _flag:
        _flag_days = " and ".join(sorted({f"{d:%d %b %Y}" for d in _flag}))
        st.caption(f"⚠️ {_flag_days}: at a TTF front-month expiry, so part of the move can be the gap between two "
                   "contracts (not verified).",
                   help=f"{_flag_days} is on or just after a TTF front-month expiry (NYMEX Dutch TTF, rule "
                        "1159102.E: trading stops on the second London business day before the delivery month, "
                        "normally the same day as ICE Endex TTF), so part of that day's move may be the gap between "
                        "two contracts if the continuous series switched on it. Which contract Yahoo's series "
                        "followed that day is not verified.")
if commodity['ticker'].endswith("=F"):
    _var_notes.append(f"`{commodity['ticker']}` is Yahoo Finance's continuous front-month future. When the front "
               "contract rolls to the next month, the series switches contract and that day's return is "
               "not a real price move: when the next contract trades below the expiring one, "
               "the series shows a drop that no contract actually had. Roll days are not removed, so they can "
               "distort the volatility, the max daily loss, the tails, the VaR and the backtest exceptions."
               # Copper is not in the roll check (it has no monthly contracts in the shared download).
               + (" When the latest 30-day window contains a roll day, the volatility details give the 30-day "
                  "volatility with the new contract's own return on that day." if commodity['ticker'] in common.CURVE_ROOTS
                  else ""))
_folded("How VaR and ES are calculated", *_var_notes)

fig_var, (ax_hist, ax_ts) = plt.subplots(1, 2, figsize=(14, 4))

ax_hist.hist(_recent_ret * 100, bins=50, color=commodity['color'], alpha=0.7, edgecolor='white')
ax_hist.axvline(x=var_95, color='red', linewidth=2, linestyle='--',
                label=f'95% VaR: {var_95:.2f}%')
ax_hist.axvline(x=var_99, color='darkred', linewidth=2, linestyle=':',
                label=f'99% VaR: {var_99:.2f}%')
ax_hist.axvline(x=es_975, color='black', linewidth=1.5, linestyle='-.',
                label=f'97.5% ES: {es_975:.2f}%')
ax_hist.set_xlabel('Daily Returns (%)')
ax_hist.set_ylabel('Frequency')
ax_hist.set_title(f'{selected_commodity} Daily Returns, last {var_days} trading days')
ax_hist.legend(fontsize=8)

# The same window as the headline VaR and the backtest, so the line ends at the headline figure.
rolling_var = common.break_gaps(returns_clean.rolling(var_days).quantile(0.05) * 100)
ax_ts.plot(rolling_var.index, rolling_var, color='red', linewidth=1, alpha=0.8)
ax_ts.fill_between(rolling_var.index, rolling_var, 0, alpha=0.15, color='red')
ax_ts.set_ylabel('VaR (95%, daily %)')
ax_ts.set_title(f'VaR 95% over time, each point from the {var_days} trading days up to that day')
ax_ts.axhline(y=0, color='black', linewidth=0.5)

plt.tight_layout()
st.pyplot(fig_var)


def _exception_cluster(bt, col):
    """' (n of them in Mon to Mon YYYY)' for the three consecutive months holding the most exceptions, when they hold at
    least half of them; '' otherwise. A cluster in one episode reads differently from exceptions spread over the year."""
    exc = bt.index[bt[col].astype(bool)]
    if len(exc) < 4:
        return ""
    months = pd.PeriodIndex(exc, freq='M')
    best, start = 0, None
    for m in pd.period_range(months.min(), months.max(), freq='M'):
        n = int(((months >= m) & (months <= m + 2)).sum())
        if n > best:
            best, start = n, m
    if best * 2 < len(exc) or best < 3:
        return ""
    inside = months[(months >= start) & (months <= start + 2)]
    first, last = inside.min(), inside.max()   # months that hold exceptions, not empty edges
    span = (first.strftime('%b %Y') if first == last else
            f"{first.strftime('%b')} to {last.strftime('%b %Y')}" if first.year == last.year else
            f"{first.strftime('%b %Y')} to {last.strftime('%b %Y')}")
    return f" ({best} of the {len(exc)} exceptions in {span})"


def _cluster_phrase(bt, col):
    """_exception_cluster as a clause: ', 16 of them in Feb to Apr 2026', or ''."""
    m = re.match(r" \((\d+) of the \d+ exceptions in (.+)\)$", _exception_cluster(bt, col))
    return f", {m.group(1)} of them in {m.group(2)}" if m else ""


def _backtest_rows(bt, n):
    rows = []
    for conf, col in [(0.95, 'Exc95'), (0.99, 'Exc99')]:
        x = int(bt[col].sum())
        lr, p_val = common.kupiec_pof(n, x, 1 - conf)
        rows.append({'VaR level': f"{conf:.0%}", 'Exceptions': x,
                     'Expected': round(n * (1 - conf), 1), 'Kupiec LR': round(lr, 2),
                     'p-value': "below 0.001" if p_val < 0.001 else f"{p_val:.3f}", '_p': p_val,
                     'Kupiec result': 'Reject (miscalibrated)' if p_val < 0.05 else 'Accept'})
    return rows


# Backtest of the headline VaR for this commodity alone (per unit of exposure).
st.subheader("VaR Backtest: Can the Figure Be Trusted?")
_bt = common.var_backtest(returns_clean, window=var_days, test_days=250)
if len(_bt) >= 100:
    _n = len(_bt)
    _rows = _backtest_rows(_bt, _n)
    _zone = common.basel_zone(_rows[1]['Exceptions'], _n)
    _zone_txt = (f"Basel traffic light **{_zone}** ({_rows[1]['Exceptions']} exceptions at 99%)." if _zone
                 else f"Basel traffic light not shown: it is defined for 250 backtest days and only {_n} are "
                      "available; widen the date range.")
    # Whether the VaR holds now, not only over the year: the exceptions of the last 60 days (2026-12 audit r/28).
    _x60 = int(_bt['Exc95'].tail(60).sum()) if _n >= 60 else None
    # Exceptions on contract roll days, where part of the move can be the gap between two contracts: Brent and
    # diesel by the roll days above, WTI and TTF by the exchange rule (the day after the front contract's last
    # trading day). Without them diesel's backtest passes (2026-12 audit r/18).
    _bt_rolls = (_roll_days if _roll_days is not None else
                 pd.DatetimeIndex(sorted(d for d, (_m, _e) in common.rule_roll_days(
                     common.CURVE_ROOTS[commodity['ticker']][0], _bt.index).items() if d > _e.normalize()))
                 if commodity['ticker'] in ("CL=F", "TTF=F") else None)
    _rx = common.roll_exceptions(_bt, _bt_rolls)
    _rx_txt = ("" if _rx is None else
               f" {_rx['on_roll']} of the {_rows[0]['Exceptions']} VaR 95% exceptions "
               + ("falls on a roll day" if _rx['on_roll'] == 1 else "fall on roll days")
               + (f"; without those days {_rx['x']} in {_rx['n']}, Kupiec "
                  + ("rejects." if _rx['p'] < 0.05 else "does not reject.") if _rx['on_roll'] else "."))
    st.write(f"**Last {_n} trading days ({_bt.index.min():%d %b %Y} to {_bt.index.max():%d %b %Y}):** " + _zone_txt
             + "".join(f" VaR {row['VaR level']} was breached {row['Exceptions']} times against {row['Expected']} "
                       f"expected ({row['Exceptions'] / row['Expected']:.1f}x, Kupiec rejects)"
                       + _cluster_phrase(_bt, 'Exc95' if row['VaR level'] == '95%' else 'Exc99') + "."
                       for row in _rows if row['_p'] < 0.05 and row['Exceptions'] > row['Expected'])
             + _rx_txt
             + (f" Last 60 days: {_x60} exceptions at 95%, 3 expected." if _x60 is not None else ""))
    st.dataframe(pd.DataFrame(_rows).drop(columns='_p').set_index('VaR level'), width="stretch")
    _folded("How the backtest works", f"Each day's VaR is estimated only from the {var_days} trading days before it (no look-ahead) "
               "and compared with that day's return. Kupiec also rejects too few exceptions. Basel zones: "
               "green 0 to 4, yellow 5 to 9, red 10 or more exceptions at 99% over 250 days.")
else:
    common.fold_caption(f"VaR backtest needs at least {common.VAR_WINDOW + 100} trading days of history; widen the date range.")


# ─── The page's answer (the box at the top), from the figures above: where the price is, how volatile it is against
# its references, how much a long position can lose in a day, whether that VaR holds now, and what to watch. The
# GARCH path stays in its own section ───
def _brief():
    out = []
    if _hdr:
        # The price header's unit (common.show_price_header): futures in their unit, the carbon ETC in its currency.
        _u = (commodity['unit'] if commodity['ticker'] in common.CURVE_ROOTS or commodity['ticker'] in common.SETTLED_ONLY
              else "EUR" if commodity['ticker'].endswith(".MI") else "USD")
        _hm = core.get('header_moves') or {}
        _bits = []
        if _hm.get('ret_1') is not None and not _hm.get('roll_1'):
            _bits.append(f"{_hm['ret_1']:+.2f}% on the day")
        if _hm.get('ret_5') is not None and not _hm.get('roll_5'):
            _bits.append(f"{_hm['ret_5']:+.2f}% over 5 days")
        if _pos is not None:
            _bits.append(f"{(1 - _pos['last'] / _pos['hi']) * 100:.0f}% below {_pos_hi}"
                         if _pos['last'] < _pos['hi'] else f"at {_pos_hi}")
        out.append(f"**{selected_commodity}: {_hdr['last']:.{common.PRICE_DECIMALS.get(commodity['ticker'], 2)}f} "
                   f"{_u} on {_hdr['day']:%d %b}**" + (" (" + ", ".join(_bits) + ")" if _bits else "") + ".")
    if _cr_brief:
        # Diesel x 42 = crack + Brent, so the month's move splits exactly into the two.
        out.append(f"The crack spread is {_cr_brief['now']:.2f} $/barrel, against {_cr_brief['ago']:.2f} on "
                   f"{_cr_brief['ago_day']:%d %b}. Over that month diesel moved {_cr_brief['d_diesel']:+.2f} $/barrel: "
                   f"{_cr_brief['d_crack']:+.2f} from the crack and {_cr_brief['d_brent']:+.2f} from Brent.")
    if latest_vol is not None:
        # Two references, each said plainly as above or below (the average since 2020 is left out: the 2020 and 2022
        # crises lift it above most days, 2026-12 audits r/02, r/12, r/17).
        _c = _vs.get('ctx')
        _r = _c.get('prewar_ratio') if _c is not None else None
        _q4 = ("" if _r is None else
               f", {'above' if _r >= 1.1 else 'close to' if _r >= 0.9 else 'below'} the Q4 2025 level ({_r:.2f}x; the "
               "median of Oct to Dec 2025" + (", before the Iran war" if pd.Timestamp(core['vol_asof']) >= common._STRIKES else "") + ")")
        out.append(f"30-day volatility is {latest_vol * ANNUAL:.0f}% annualised{_q4}.")
        if _c is not None:
            out.append(f"Since {_c['all_start']:%b %Y} it is "
                       + (f"the highest of every 30-day figure." if _c['top_all'] else
                          f"{'above' if _c['p_all'] > 55 else 'below' if _c['p_all'] < 45 else 'at about'} the "
                          f"median of every 30-day figure ({common._ordinal(_c['p_all'])} percentile)."))
    out.append(f"A long position loses more than {abs(var_95):.2f}% on 1 day in 20 (VaR 95%, last {var_days} days). "
               f"The worst 2.5% of days average a loss of {abs(es_975):.2f}% (ES 97.5%).")
    if len(_bt) >= 100:
        _r95 = _rows[0]
        _t = (f"Over the last {_n} days the VaR 95% was breached {_r95['Exceptions']} times against "
              f"{_r95['Expected']} expected ("
              + ("Kupiec rejects)" + (_cluster_phrase(_bt, 'Exc95') if _r95['Exceptions'] > _r95['Expected'] else "")
                 if _r95['_p'] < 0.05 else "Kupiec does not reject)") + ".")
        if _rx is not None and _rx['on_roll'] and (_rx['p'] < 0.05) != (_r95['_p'] < 0.05):
            _t += (f" Without the {_rx['on_roll']} on contract roll days, Kupiec "
                   + ("rejects." if _rx['p'] < 0.05 else "does not reject."))
        if _x60 is not None:
            # Kupiec on the last 60 days decides the verdict; within the range it accepts, the VaR is not rejected.
            _p60 = common.kupiec_pof(60, _x60, 0.05)[1]
            _lo, _hi = common.kupiec_accepts(60, 0.05)
            _t += (f" In the last 60 days: {_x60} against 3 expected, "
                   + ("too many: the VaR understates the risk now." if _p60 < 0.05 and _x60 > 3 else
                      "fewer than expected: the VaR is cautious now." if _p60 < 0.05 else
                      f"not enough to reject the VaR (Kupiec accepts {_lo} to {_hi})."))
        if _zone:
            _c99 = _cluster_phrase(_bt, 'Exc99')
            _c99 = (re.sub(r"^, \d+ of them in", ", all in", _c99)
                    if _c99.startswith(f", {_rows[1]['Exceptions']} of them") else _c99)
            _t += f" VaR 99%: Basel {_zone.lower()} zone ({_rows[1]['Exceptions']} exceptions{_c99})."
        out.append(_t)
    return " ".join(out)


with _brief_box:
    st.markdown(_brief())
    # The book's answer, filled once the book is computed below (it can stop the page).
    _book_slot = st.empty()
    # Today's facts to watch, not for a past end date (as on the Market page).
    if not _past_end and common.watch_line(ctx.commodity['ticker']):
        common.fold_caption(common.watch_line(ctx.commodity['ticker']), fold=False)

# ─── Section 5a: Positions & Limits ───


def _table(df):
    """Show a Section 5 table with empty cells for missing values (common.show_table)."""
    common.show_table(df)


# Fixed past windows of the scenario replay (Section 5b). Each starts at the close before the first day listed and
# ends at the close of the last day. Dates are checked against prices and news sources (project spec
# dashboard_规格/5_事实与来源.md, section E). Window rule of the 2008 and 2020 windows (spec of 23 Nov 2026, 12.3): the
# first day is the first trading day of the event, and the window ends at Brent's lowest close within its first 30
# trading days (common.scenario_end, Brent's own rows); tests/test_stress.py checks the dates against that rule.
SCENARIOS = [
    {"name": "Lehman collapse (2008)", "first": "2008-09-15", "last": "2008-10-27",
     "why": "from Lehman Brothers' bankruptcy filing on 15 Sep 2008 to 27 Oct 2008, Brent's lowest close in the "
            "first 30 trading days of the window (61.41 dollars on the 30th day). Yahoo Finance has no Brent close for "
            "16 Oct 2008, so the window has 31 trading days counting WTI's. Brent kept falling to 36.61 on "
            "24 Dec 2008"},
    {"name": "Covid and oil price war (2020)", "first": "2020-03-06", "last": "2020-03-31",
     "why": "from 6 Mar 2020, when the OPEC+ talks in Vienna broke down, to 31 Mar 2020, Brent's lowest close in "
            "the first 30 trading days of the window (22.74 dollars, the expiry day of the May Brent contract)"},
    {"name": "Russia invades Ukraine", "first": "2022-02-24", "last": "2022-03-08",
     "why": "from the invasion on 24 Feb 2022 to 8 Mar 2022, the day the US announced a ban on Russian oil "
            "imports (Brent's highest close of the episode. TTF's was on 7 Mar)"},
    {"name": "August 2022 gas peak", "first": "2022-08-01", "last": "2022-08-26",
     "why": "from the first trading day of August 2022 to 26 Aug 2022, the record TTF front-month close (about "
            "€339/MWh) after Gazprom announced a three-day Nord Stream 1 shutdown"},
    {"name": "2026 Iran war", "first": "2026-03-02", "last": "2026-03-13",
     "why": "the first two trading weeks after the US-Israeli strikes on Iran (Sat 28 Feb 2026): QatarEnergy "
            "halted LNG output and an IRGC official said Hormuz was closed on 2 Mar"},
    # A window in which gas falls, the move that hurts a long-TTF book (2026-12 audits r/20, r/28). The US and Iran
    # announced a two-week ceasefire on Tue 7 Apr 2026, US time (Argus, 8 Apr 2026: "said on Tuesday"); on 8 Apr
    # European gas futures fell as much as 20% and Brent as much as 17% (Bloomberg Law, 8 Apr 2026). The window
    # ends at TTF's lowest close in its first 30 trading days (common.scenario_end on TTF=F; tests/test_stress.py).
    {"name": "2026 US-Iran ceasefire", "first": "2026-04-08", "last": "2026-04-17",
     "why": "from the two-week US-Iran ceasefire, announced on 7 Apr 2026 (US time), to 17 Apr 2026, TTF's lowest "
            "close in the first 30 trading days of the window"},
]
_VAR_LIMIT_DEFAULT = 1.5    # €m, an example value (spec 5.4)
_LOSS_LIMIT_DEFAULT = 7.5   # €m, an example value (spec 5.4): five times the default VaR 95% limit
_SHORT_HISTORY = ("TTF Natural Gas", CARBON_SHORT)   # no data for 2008 (TTF) or for 2008 and 2020 (carbon)
CARBON_OK = CARBON_TICKER == "CARB.L"   # a proxy fund (KRBN, ICLN) is left out of the 10-day stress tests
_CARBON_EUR_TXT = ("EU Carbon ETC is taken from its euro line on Borsa Italiana (CARB.MI, the same ETC as CARB.L, ISIN "
                   "JE00BP2PWW32), so its returns need no conversion" if CARBON_OK else
                   f"{CARBON_SHORT} ({CARBON_TICKER}) is a USD fund, converted in full: (1 + r_USD) x X(t-1) / X(t) - 1")
_CARBON_PROXY_TXT = (f"{CARBON_SHORT} ({CARBON_TICKER}) is a proxy fund, not EU Carbon ETC, so it is left out of "
                     "the 10-day stress tests and of the estimates for missing positions.")
_CARBON_START_TXT = "EU Carbon ETC has none before 2 Sep 2021" if CARBON_OK else f"{CARBON_SHORT} is a proxy fund"
_BOOK_TICKERS = common.book_panel_tickers(CARBON_SHORT, CARBON_TICKER)
_KINDS = {k: common.quote_kind(t) for k, t in _BOOK_TICKERS.items()}

# The book holds TTF, WTI, Brent and carbon. For a commodity outside it, or held at 0 (WTI by default), the book
# sections answer a different question, so they are shown on request; they are the last sections of the page, so the
# page stops here otherwise (2026-12 audits r/02, r/12).
_defaults = {"TTF Natural Gas": 10.0, "WTI Crude Oil": 0.0, "Brent Crude Oil": -5.0, CARBON_SHORT: 3.0}
_leg = next((k for k, t in _BOOK_TICKERS.items() if t == commodity['ticker']), None)
if _leg is None or st.session_state.get(f"pos_{_leg}", _defaults.get(_leg, 0.0)) == 0:
    if not st.toggle(f"Show the book of positions ({', '.join(_BOOK_TICKERS)}). {selected_commodity} is "
                     + ("not in it." if _leg is None else "not held in it (position 0)."),
                     value=False, key="show_book"):
        st.stop()

st.subheader("The Book: Positions & Limits")
_leg_slot = st.empty()   # one line on this page's leg, filled once the book's P&L is known

book_panel = common.book_returns_panel(start_date, end_date, CARBON_SHORT, CARBON_TICKER)
_LOOKBACK = 250   # days of history behind each VaR estimate
_TEST_DAYS = 250  # days in the backtest
positions = {}
loss_limit = _LOSS_LIMIT_DEFAULT * 1e6
_placeholder = True
var_limit_m = _VAR_LIMIT_DEFAULT
_var_example = True
_sp = None
_stress_panel = None
_metrics_ok = False

if book_panel is None:
    # Name the series that are missing (EUR/USD or the legs), and stop: the sections below are all the book's.
    _miss = [f"{n} ({common.status_reason(common.series_status(t, start_date, end_date)) or 'too few prices'})"
             for n, t in list(_BOOK_TICKERS.items()) + [("EUR/USD", common.FX_TICKER)]
             if common.load_close(t, start_date, end_date).notna().sum() < 30]
    st.warning("No book figures: the book needs EUR/USD and at least two of its series. Missing: "
               + (", ".join(_miss) if _miss else "no single series, but they did not combine") + ".")
    st.stop()
else:
    st.write("**Positions** (€m notional, positive = long, negative = short):")
    # One input for every leg of the book, also one without data in the range: a held leg must not drop out of the
    # book unseen (fault-injection audit r2/43).
    _legs = list(_BOOK_TICKERS)
    _pos_cols = st.columns(len(_legs) + 2)
    positions_m = {}
    for _col, _name in zip(_pos_cols, _legs):
        positions_m[_name] = _col.number_input(f"{_name} (€m)", value=_defaults.get(_name, 0.0),
                                               step=0.5, format="%.1f", key=f"pos_{_name}")
    var_limit_m = _pos_cols[-2].number_input("VaR 95% limit (1-day) (€m)", min_value=0.1, value=_VAR_LIMIT_DEFAULT,
                                             step=0.1, format="%.1f", key="var_limit")
    loss_limit_m = _pos_cols[-1].number_input("10-day loss limit (€m)", min_value=0.1, value=_LOSS_LIMIT_DEFAULT,
                                              step=0.5, format="%.1f", key="loss_limit")
    loss_limit = loss_limit_m * 1e6
    _placeholder = loss_limit_m == _LOSS_LIMIT_DEFAULT
    _var_example = var_limit_m == _VAR_LIMIT_DEFAULT
    _example = [n for n, ex in (("positions", all(positions_m[k] == _defaults.get(k, 0.0) for k in _legs)),
                                ("VaR limit", _var_example), ("loss limit", _placeholder)) if ex]
    if _example:
        common.fold_caption(
            "Example values, not a desk's: the " + " and ".join(", ".join(_example).rsplit(", ", 1)) + "."
            + (f" {_leg} is at 0, so it is not in the book."
               if _leg in positions_m and positions_m[_leg] == 0 else ""), fold=False)

    positions = {k: v * 1e6 for k, v in positions_m.items() if v != 0}
    _no_data = common.legs_without_data(positions, book_panel.columns)
    if _no_data:
        # No limit verdict on a book with a held leg missing: the figures would judge a different book.
        st.warning(f"No figures for this book: {', '.join(_no_data)} {'has' if len(_no_data) == 1 else 'have'} no "
                   f"prices for {start_date:%d %b %Y} to {end_date:%d %b %Y}. Set "
                   f"{'it' if len(_no_data) == 1 else 'them'} to 0 to see the rest of the book.")
        st.stop()
    book_returns = book_panel[list(positions)].dropna() if positions else None

    if not positions:
        st.info("Enter at least one non-zero position.")
    elif len(book_returns) < _LOOKBACK + 50:
        # Name the position whose history is too short: widening the range cannot help when a position starts
        # late (EU Carbon ETC from Sep 2021, so an end date of 7 Mar 2022 has too few days whatever the start).
        _firsts = {k: book_panel[k].first_valid_index() for k in positions}
        _short = max(_firsts, key=lambda k: _firsts[k] if _firsts[k] is not None else pd.Timestamp.max)
        _f = _firsts[_short]
        if _f is not None:
            # The first return is the day after the first price: name the first price day.
            _loc = book_panel.index.get_loc(_f)
            _f = book_panel.index[_loc - 1] if _loc > 0 else _f
        _late = _f is not None and _f > pd.Timestamp(start_date) + pd.Timedelta(days=31)
        st.info(f"Position risk needs at least {_LOOKBACK + 50} days with a price for every position held. This "
                f"book has {len(book_returns)}. "
                + (f"{_short} has prices only from {_f:%d %b %Y}: remove that position or choose a later end date."
                   if _late else "Choose an earlier start date or a later end date."))
    else:
        _metrics_ok = True
        pnl = common.book_pnl(book_returns, positions)
        recent = pnl.tail(_LOOKBACK)
        book_var95 = common.hist_var(recent, 0.95)
        book_var99 = common.hist_var(recent, 0.99)
        book_es975 = common.hist_es(recent, 0.975)
        usage = book_var95 / (var_limit_m * 1e6)

        if usage > 1:
            usage_status, usage_color = "🔴 LIMIT BREACH", "red"
        elif usage >= 0.8:
            usage_status, usage_color = "🟡 NEAR LIMIT", "orange"
        else:
            usage_status, usage_color = "🟢 WITHIN LIMIT", "green"

        _n_tail_book = int((recent <= np.percentile(recent, 2.5)).sum())
        _bk_end = book_returns.index[-1]
        pl1, pl2, pl3, pl4 = st.columns(4)
        pl1.metric("Book VaR 95% (1-day)", f"€{book_var95 / 1e6:,.2f}m",
                   help="Daily book loss exceeded on 5% of the last 250 days.")
        pl2.metric("Book VaR 99% (1-day)", f"€{book_var99 / 1e6:,.2f}m",
                   help="Daily book loss exceeded on 1% of the last 250 days.")
        pl3.metric("Expected Shortfall 97.5%", f"€{book_es975 / 1e6:,.2f}m",
                   help=f"Average loss on the {_n_tail_book} days (of {len(recent)}) at or below the 2.5% quantile, "
                        "1-day horizon. 97.5% is the confidence level Basel FRTB uses. FRTB also scales the ES by "
                        "liquidity horizon and calibrates it to a stress period. This figure is not scaled, and "
                        "the stress-period figures are below. ES 97.5% can be slightly below VaR 99%: with 250 days "
                        "it averages the worst 7 days, while VaR 99% lies between the 3rd and 4th worst.")
        pl4.metric("Limit usage (VaR 95%)", f"{usage:.0%}",
                   help=f"VaR 95% of €{book_var95 / 1e6:,.2f}m against a VaR 95% limit (1-day) of €{var_limit_m:,.1f}m.")
        st.markdown(f"<span style='color:{usage_color}; font-weight:bold'>{usage_status}</span>, "
                    f"€{book_var95 / 1e6:,.2f}m of €{var_limit_m:,.1f}m used"
                    + (" (example limit)" if _var_example else ""),
                    unsafe_allow_html=True)
        st.progress(min(usage, 1.0))
        # The day's P&L and whether the VaR behind the limit holds up, next to the limit (16 Dec 2026 audit): a risk
        # report starts with the day's P&L, and a green light on a VaR the backtest rejects must say so.
        _pnl_last = float(pnl.iloc[-1])
        _bt_lim = common.var_backtest(pnl, window=_LOOKBACK, test_days=_TEST_DAYS)
        _r95 = _backtest_rows(_bt_lim, len(_bt_lim))[0] if len(_bt_lim) >= 100 else None
        _prior_var = (float(_bt_lim['VaR95'].iloc[-1]) if len(_bt_lim) and _bt_lim.index[-1] == pnl.index[-1]
                      else None)
        # Who made the day's P&L, how often the VaR has been beaten lately, and by how much the VaR would have to
        # grow to pass its backtest (2026-12 audits r/19, r/28): the usage figure alone cannot be judged.
        _legs_pnl = book_returns.iloc[-1] * pd.Series(positions)
        _exc = _bt_lim['Exc95'] if len(_bt_lim) else pd.Series(dtype=bool)
        _scale = common.var_scale_to_pass(_bt_lim) if _r95 is not None else None
        # The factor at which Kupiec stops rejecting can still leave far more exceptions than expected, so the factor
        # that brings them down to the expected count is given with it (2026-12 audits r/19, r/31).
        _x_ok = int((-_bt_lim['PnL'] > _scale * _bt_lim['VaR95']).sum()) if _scale is not None else None
        _scale2 = (common.var_scale_to_count(_bt_lim, int(_r95['Expected'])) if _scale is not None else None)
        # The last 20 days judged by the same test as the last 60 at the top (Kupiec at 5%).
        _x20 = int(_exc.tail(20).sum()) if len(_exc) >= 60 else None
        _p20 = common.kupiec_pof(20, _x20, 0.05)[1] if _x20 is not None else None
        if _leg in positions:
            _lv = positions[_leg]
            _leg_slot.markdown(f"**{_leg} in this book:** {'long' if _lv > 0 else 'short'} €{abs(_lv) / 1e6:,.1f}m, "
                               f"P&L {common.eur_m(float(_legs_pnl[_leg]))} on {_bk_end:%d %b %Y}.")
        common.fold_caption(
            f"Book P&L on {_bk_end:%d %b %Y}, the last day every position has a price: {common.eur_m(_pnl_last)}"
            + (" (" + ", ".join(f"{k} {common.eur_m(v)}" for k, v in _legs_pnl.items()) + ")"
               if len(positions) > 1 else "")
            + ((", beyond" if -_pnl_last > _prior_var else ", within")
               + f" the VaR 95% of the day before (€{_prior_var / 1e6:,.2f}m)." if _prior_var and _pnl_last < 0
               else ".")
            + (f" Days beyond VaR 95%: {_x20} of the last 20 (1 expected, "
               + ("too many by Kupiec at 5%: the VaR is too low lately" if _p20 < 0.05 and _x20 > 1 else
                  "not enough to reject by Kupiec at 5%")
               + f"), {int(_exc.tail(60).sum())} of the last 60 (3 expected)." if _x20 is not None else "")
            + (f" The backtest below rejects this VaR 95% ({_r95['Exceptions']} exceptions, "
               f"{_r95['Expected']} expected in {len(_bt_lim)} days). Kupiec stops rejecting at {_scale:.2f} times "
               f"the VaR (€{_scale * book_var95 / 1e6:,.2f}m, {_scale * usage:.0%} of the limit), which still leaves "
               f"{_x_ok} exceptions."
               + (f" At {_scale2:.2f} times (€{_scale2 * book_var95 / 1e6:,.2f}m, {_scale2 * usage:.0%} of the limit) "
                  f"they fall to {int(_r95['Expected'])}, about the {_r95['Expected']} expected." if _scale2 is not None else "")
               if _scale is not None else ""),
            fold=False)

        # The stress period is found first: the diversification check below and the hypothetical scenarios and
        # the reverse stress test use its covariance.
        _stress_panel = common.book_returns_panel(common.STRESS_FROM, end_date, CARBON_SHORT, CARBON_TICKER)
        _sp = (common.stress_period(_stress_panel[list(positions)], positions)
               if _stress_panel is not None and all(k in _stress_panel for k in positions) else None)

        # ── VaR backtest ──
        bt = common.var_backtest(pnl, window=_LOOKBACK, test_days=_TEST_DAYS)
        n_bt = len(bt)
        st.write(f"**Book VaR backtest, last {n_bt} common trading days ({bt.index.min():%d %b %Y} to "
                 f"{bt.index.max():%d %b %Y})**")
        rows = _backtest_rows(bt, n_bt)
        exc99 = rows[1]['Exceptions']
        zone = common.basel_zone(exc99, n_bt)
        if zone is not None:
            # Plain text, no traffic-light colour, as for the single commodity: a large green heading read as "the
            # VaR is fine" next to a 95% row the same table rejects (2026-12 audit r/35).
            st.write(f"Basel traffic light: {zone.lower()} ({exc99} exceptions at 99% over {n_bt} days)."
                     + "".join(f" VaR {r['VaR level']}: {r['Exceptions']} exceptions against {r['Expected']} "
                               "expected, Kupiec rejects." for r in rows if r['_p'] < 0.05))
        else:
            common.fold_caption(f"Basel traffic light not shown: it is defined for 250 backtest days and only {n_bt} are "
                       "available. Widen the date range.")
        st.dataframe(pd.DataFrame(rows).drop(columns='_p').set_index('VaR level'), width="stretch")

        fig_bt, ax_bt = plt.subplots(figsize=(14, 4))
        bar_colors_bt = np.where(bt['Exc99'], 'red', np.where(bt['Exc95'], 'orange', 'lightgray'))
        ax_bt.bar(bt.index, bt['PnL'] / 1e6, color=bar_colors_bt, width=1.0)
        ax_bt.plot(bt.index, -bt['VaR95'] / 1e6, color='orange', linewidth=1, linestyle='--', label='-VaR 95%')
        ax_bt.plot(bt.index, -bt['VaR99'] / 1e6, color='red', linewidth=1.2, label='-VaR 99%')
        ax_bt.axhline(0, color='black', linewidth=0.5)
        ax_bt.set_ylabel('Daily P&L (€m)')
        ax_bt.set_title('Hypothetical daily P&L vs prior-day VaR (orange = beyond VaR 95%, red = beyond VaR 99%)')
        ax_bt.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_bt)

        _usd_panel = common.returns_panel(start_date, end_date, CARBON_SHORT, CARBON_TICKER)
        _usd_var = ""
        if _usd_panel is not None and all(k in _usd_panel for k in positions):
            _usd_pnl = common.book_pnl(_usd_panel[list(positions)].dropna(), positions).tail(_LOOKBACK)
            _usd_var = (f" Before this conversion (each instrument's quote currency"
                        + (", EU Carbon ETC from CARB.L in USD" if CARBON_OK else "")
                        + f"), the book VaR 95% is €{common.hist_var(_usd_pnl, 0.95) / 1e6:,.2f}m.")
        _folded("How the book VaR and its backtest work",
            f"Historical simulation on the last {_LOOKBACK} trading days, 1-day horizon. Only days when "
            "every instrument held has a return are counted: a move of one instrument on the other's holiday is "
            "left out, and the other's next return spans both days. Because only common trading days count, the "
            "backtest window can start earlier than the single-commodity backtest. "
            "Backtest is hypothetical: today's positions applied to past returns, each day's VaR "
            f"estimated only from the {_LOOKBACK} days before it. Positions are held static. P&L is in euros. "
            "Brent and WTI are futures: a day's euro P&L is the € notional x the day's USD return x the "
            "EUR/USD close of the day before / that of the day (Yahoo EURUSD=X, read on each future's own trading "
            "days). A day without a EUR/USD close gives no return for that position, and nothing is carried "
            f"forward. {_CARBON_EUR_TXT}. TTF is quoted in euros." + _usd_var
            + " Kupiec also rejects too few exceptions (an over-conservative model). Basel zones: green 0 to 4, "
            "yellow 5 to 9, red 10 or more exceptions at 99% over 250 days."
        )


        # ── Stress period (after Basel MAR33.7): defined here, before the diversification check, the scenarios
        # and the reverse stress test use it (2026-12 audits r/01, r/15, r/25) ──
        st.subheader("Stress Period")
        st.write(f"The {common.STRESS_WINDOW} trading days (about 12 months) in which today's positions have the largest "
                 "ES 97.5%.")
        if _sp is None:
            common.fold_caption(f"No stress period: since {common.STRESS_FROM:%b %Y} there is no run of {common.STRESS_WINDOW} "
                       "days on which every instrument held has a return within "
                       f"{common.STRESS_MAX_SPAN} calendar days.")
        else:
            # 4-3: the same explanation as the single-commodity VaR when ES 97.5% is below VaR 99%, in the tooltip.
            _es_txt = (" " + _es_below_var99(_sp['n_tail'], common.STRESS_WINDOW)
                       if _sp['es975'] < _sp['var99'] else "")
            sc1, sc2, sc3 = st.columns(3)
            for _c, _lab, _s, _now in ((sc1, "Stress VaR 95% (1-day)", _sp['var95'], book_var95),
                                        (sc2, "Stress VaR 99% (1-day)", _sp['var99'], book_var99),
                                        (sc3, "Stress ES 97.5% (1-day)", _sp['es975'], book_es975)):
                _c.metric(_lab, f"€{_s / 1e6:,.2f}m",
                          help=f"Same measure as above, on the stress period's {common.STRESS_WINDOW} days instead "
                               f"of the last {len(recent)}." + (_es_txt if _c is sc3 else ""))
                _c.caption(f"{_s / _now:.2f}x the last {len(recent)} days (€{_now / 1e6:,.2f}m)" if _now > 0 else "")
            _tie_txt = (f" The ES is the same in {_sp['ties']} windows ending {_sp['first_tie_end']:%d %b %Y} to "
                        f"{_sp['end']:%d %b %Y}, because ES 97.5% over 250 days depends only on the worst 7 days "
                        "and these windows all contain them. The latest is shown." if _sp['ties'] > 1 else "")
            # 3-1: VaR 95% depends on the 13th and 14th worst days, so it can differ across the tied windows.
            _v95_lo, _v95_hi = (f"€{_v / 1e6:,.2f}m" for _v in _sp['var95_ties'])
            if _sp['ties'] > 1 and _v95_lo != _v95_hi:
                _tie_txt += f" VaR 95% ranges {_v95_lo} to {_v95_hi} across these windows."
            # 1-1: a held instrument with a zero or negative close anywhere in the search range (WTI on 20 Apr
            # 2020): those days and the next have no percentage return, so they are not in the book P&L and the
            # search never sees them. Their P&L is given as the price change on a fixed quantity (the quantity
            # bought at the last positive close, as in the scenario replay below), in euros, and compared with the
            # stress ES. Found from the prices, nothing hard-coded; the returns themselves are not changed.
            _nonpos_txt = ""
            _fx_stress = common.one_per_day(common.load_close(common.FX_TICKER, common.STRESS_FROM, end_date).dropna())
            for _k, _v in positions.items():
                _px = common.one_per_day(common.load_close(_BOOK_TICKERS[_k], common.STRESS_FROM, end_date).dropna())
                _vals = _px.values
                _i = 1
                while _i < len(_vals):
                    if _vals[_i] > 0 or _vals[_i - 1] <= 0:
                        _i += 1
                        continue
                    # A run of zero or negative closes from _i; the day after the run has no return either.
                    _j = _i
                    while _j < len(_vals) and _vals[_j] <= 0:
                        _j += 1
                    if _px.index[_i] < _sp['search_from']:
                        _i = _j + 1
                        continue
                    _days = list(range(_i, min(_j + 1, len(_vals))))
                    _qty = _v / _vals[_i - 1]
                    if _KINDS[_k] == "eur":
                        _pnl = [(_px.index[d], _qty * (_vals[d] - _vals[d - 1])) for d in _days]
                    else:
                        # USD future: the quantity is set from the euro notional at the base day's EUR/USD, and
                        # each day's USD price change is converted at that day's EUR/USD (the last close on or
                        # before it).
                        # A day without a EUR/USD close is not converted on its own: its price change goes into
                        # the next day with one (as in common.replay_fixed), nothing is carried forward.
                        _x = _fx_stress.reindex(_px.index)
                        _pnl, _carry = [], 0.0
                        for d in _days:
                            _carry += _vals[d] - _vals[d - 1]
                            if not pd.isna(_x.iloc[d]) and not pd.isna(_x.iloc[_i - 1]):
                                _pnl.append((_px.index[d], _qty * _x.iloc[_i - 1] * _carry / _x.iloc[d]))
                                _carry = 0.0
                    _n_run = _j - _i
                    _nonpos_txt += (f" {_k} settled at " + ", ".join(f"{_vals[d]:.2f} on {_px.index[d]:%d %b %Y}"
                                                                    for d in range(_i, _j))
                                    + f", from {_vals[_i - 1]:.2f} the day before: "
                                    + _nonpos_why(_n_run, " of the book P&L and of the stress-period search")
                                    + f". Holding the quantity bought at the {_px.index[_i - 1]:%d %b %Y} close of "
                                    f"{_vals[_i - 1]:.2f}, as the scenario replay below does, the {_k} position "
                                    "would have "
                                    + " and ".join(f"{'made' if _p >= 0 else 'lost'} €{abs(_p) / 1e6:,.2f}m on "
                                                   f"{_d:%d %b %Y}" for _d, _p in _pnl) + ".")
                    _worse = [(_d, -_p) for _d, _p in _pnl if -_p > _sp['es975']]
                    if _worse:
                        _nonpos_txt += ((" The loss on " if len(_worse) == 1 else " The losses on ")
                                        + " and ".join(f"{_d:%d %b %Y}" for _d, _ in _worse)
                                        + (" is" if len(_worse) == 1 else " are each")
                                        + f" larger than the stress ES 97.5% shown (€{_sp['es975'] / 1e6:,.2f}m): "
                                        "counted this way, a window containing these days can have a larger ES than the stress "
                                        "period shown.")
                    _i = _j + 1
            common.fold_caption(f"Stress period: **{_sp['start']:%d %b %Y} to {_sp['end']:%d %b %Y}**"
                       + (f" (the latest of {_sp['ties']} windows with the same ES)" if _sp['ties'] > 1 else "") + ".")
            if _nonpos_txt.strip():
                common.fold_caption("⚠️ " + _nonpos_txt.strip(), fold=False)
            _folded("How the stress period is chosen",
                f"Stress period: {_sp['start']:%d %b %Y} to {_sp['end']:%d %b %Y}, searched from "
                f"{_sp['search_from']:%b %Y} to {_sp['search_to']:%d %b %Y}: the {common.STRESS_WINDOW} trading "
                f"days in which today's positions would have had the largest ES 97.5%, all days equally weighted. "
                f"The {common.STRESS_WINDOW} days must fall within {common.STRESS_MAX_SPAN} calendar days (normally "
                "they span 360 to 380). "
                "As above, only days when every instrument held has a return are counted"
                + (f" ({CARBON_SHORT} starts on 2 Sep 2021)" if CARBON_SHORT in positions else "")
                + f".{_tie_txt} The stress period changes when the "
                "positions change. Stress-period VaR and ES borrow the Basel method (bank capital rules): Basel "
                "picks the 12 months of largest loss for the current portfolio, with a 10-day horizon and liquidity "
                "scaling. Here the horizon is 1 day, as above. The search starts when every position in the book has prices: TTF=F starts on 23 Oct "
                "2017, so a book with TTF cannot reach back to 2007 as Basel requires. A book of Brent or WTI alone is "
                "searched from Jan 2017. For it, Brent and WTI were checked back to 2007 and 2000 (on 22 Oct 2026): "
                "no 12-month period before 2017 was more volatile or had a larger loss for one unit long or short. The historical scenarios below reach back to 2008, but TTF has "
                f"no data before 23 Oct 2017 and {_CARBON_START_TXT}: see the scenario table.")

        # ── Diversification check (spec section 2) ──
        st.write("**Diversification**")
        _alert_box = st.container()
        _dc = (common.diversification_check(_stress_panel, positions, stress=_sp)
               if _stress_panel is not None and len(positions) > 1 else None)
        with _alert_box:
            if len(positions) < 2:
                common.fold_caption("Diversification check not shown: the book has one position, so there is nothing to "
                           "diversify.")
            elif _dc is None:
                common.fold_caption(f"Diversification check not shown: fewer than {_LOOKBACK} days on which every "
                           "position has a return since 2017.")
            else:
                _kind, _text = common.diversification_box(_dc, positions)
                if _kind == "warning":
                    st.warning(_text)
                    st.toast("Diversification check: WARNING for this book (see the Diversification box).", icon="⚠️")
                elif _kind == "watch":
                    st.info(_text)
                elif not _dc["judged"]:
                    common.fold_caption(f"Diversification check: only {_dc['n_hist']} days of history, fewer than "
                               f"{common._MIN_HISTORY}, so no judgement is made.")

        # Standalone VaR per position vs the book: the gap is the diversification benefit
        standalone = {k: common.hist_var(book_returns[k].tail(_LOOKBACK) * v, 0.95)
                      for k, v in positions.items()}
        # Positions stay numbers, shown as entered, like the other Section 5 tables.
        contrib_df = pd.DataFrame({
            'Position (€m)': [positions[k] / 1e6 for k in positions],
            'Standalone VaR 95% (€m)': [round(standalone[k] / 1e6, 2) for k in positions],
        }, index=list(positions))
        contrib_df.loc['Book (diversified)'] = [np.nan, round(book_var95 / 1e6, 2)]
        _table(contrib_df)
        _gross = sum(abs(v) for v in positions.values()) / 1e6
        _net = sum(positions.values()) / 1e6
        _div_250 = sum(standalone.values()) - book_var95
        _div_stress = ""
        if _sp is not None and len(positions) > 1:
            _sblk = _stress_panel[list(positions)].dropna().loc[_sp['start']:_sp['end']]
            _ds, _, _ = common.hist_diversification(_sblk, positions)
            _div_stress = (f", and €{_ds / 1e6:,.2f}m in the stress period ({_sp['start']:%d %b %Y} to "
                           f"{_sp['end']:%d %b %Y})")
        _div_txt = (f" Diversification benefit: €{_div_250 / 1e6:,.2f}m over the last {_LOOKBACK} days{_div_stress}."
                    if len(positions) > 1 else "")
        st.caption(f"Book size: gross €{_gross:,.1f}m, net €{_net:+,.1f}m." + _div_txt,
                   help=f"Gross is the sum of absolute positions, net the longs minus the shorts. Netting notionals "
                        "across different commodities has no risk meaning: the book VaR does the netting through the "
                        "joint daily returns. Diversification benefit: the sum of the standalone VaRs minus the book "
                        "VaR, both historical. P&L is in euros: Brent and WTI moves are converted at each day's "
                        "EUR/USD close (Yahoo EURUSD=X), and "
                        + ("EU Carbon ETC is taken from its euro line (CARB.MI)." if CARBON_OK else
                           f"{CARBON_SHORT} ({CARBON_TICKER}) is converted in full as a USD fund."))

        if _dc is not None:
            st.write("**Book VaR 95% under different correlations (same volatilities)**")
            _rows = [("Last 250 days", _dc['v250']), ("Last 30 days", _dc['v30'])]
            if _dc['vstress'] is not None:
                _rows.append((f"Stress period ({_sp['start']:%d %b %Y} to {_sp['end']:%d %b %Y})", _dc['vstress']))
            _rows.append((f"FRTB correlation scenarios (largest of high, 250-day and low: {_dc['frtb_which']})",
                          _dc['frtb'][_dc['frtb_which']]))
            _rows.append(("No diversification (every correlation at its adverse extreme)", _dc['vnodiv']))
            _table(pd.DataFrame({
                "Parametric VaR 95% (€m)": [round(v / 1e6, 2) for _, v in _rows],
                "Diversification benefit (% of the no-diversification VaR)":
                    [f"{1 - v / _dc['vnodiv']:.0%}" for _, v in _rows]}, index=[r for r, _ in _rows]))
            st.caption("The rows differ only through the correlations.",
                       help=f"Every row uses the volatilities of the last {_LOOKBACK} days. The historical Book VaR 95% "
                            f"above (€{book_var95 / 1e6:,.2f}m) differs from the 250-day row "
                            f"(€{_dc['v250'] / 1e6:,.2f}m) through the shape of the return distribution and the mean "
                            f"of the {_LOOKBACK} days.")
            _fav = common.favourable_pairs_sentence(_dc, positions)
            _folded("How the diversification check works",
                f"The check compares correlations with the volatilities held fixed. A 30-day historical VaR 95% would "
                f"rest on one or two days, so the comparison uses the normal parametric VaR, z x sqrt(w'DCDw) with "
                f"z = 1.645, the volatilities D of the last {_LOOKBACK} days and different correlation matrices C, "
                f"all on the days on which every position has a return. WARNING: the 30-day correlations raise the "
                f"parametric VaR by more than at the 95th percentile of the same ratio over the past "
                f"{_dc['n_hist']} trading days ({_dc['hist_start']:%d %b %Y} to {_dc['hist_end']:%d %b %Y}, each "
                f"day with its own 30-day and 250-day windows and today's positions). Today: {_dc['ratio']:+.1%} "
                f"against a 95th percentile of {_dc['p95']:+.1%}. WATCH: no WARNING, but a pair's 30-day "
                "correlation is outside its own range (5th to 95th percentile of the same days) on the side "
                "that raises the book's VaR: above the range for two longs or two shorts, below it for a long and "
                f"a short. The history holds at most {common.CHECK_WINDOW} values, the Market page's 3-year window"
                + (f", here {_dc['n_hist']}: it starts on the 250th day on which every position has a return"
                   if _dc['n_hist'] < common.CHECK_WINDOW else "")
                + ", with data from 2017 whatever the start date.",
                _fav,
                "The FRTB rows borrow the three correlation scenarios of the Basel standardised approach (MAR21.6: "
                "high = 1.25 x rho capped at 1, low = the larger of 2 x rho - 1 and 0.75 x rho. MAR21.7 takes the "
                "largest charge of the three), applied here to the 250-day correlations of the book. "
                + ("The high or low matrix had a negative eigenvalue and was replaced by its nearest correlation "
                   "matrix (Higham 2002). " if _dc['frtb_repaired'] else
                   "Neither matrix needed the nearest-correlation repair (Higham 2002) today. ")
                # CMO Oct 2026, p. 49: "the commodity groups driving the transmission differ across episodes"; p. 53:
                # "Industrial metals remain net transmitters in every stress episode" (r/25, checked against the PDF;
                # World Bank press release of 28 Oct 2026: industrial metals transmit the most volatility on average).
                + "The World Bank's Commodity Markets Outlook of October 2026 (pages 48 to 58) finds that about a "
                "third of commodity price volatility is associated with shocks in other commodity markets, and that "
                "this connectedness (an index from 0 to 100) averaged about 43 in four global stress periods against "
                "about 32 at other times. The groups driving it differ across episodes, but industrial metals were "
                "net transmitters in all four.")

        # The four instruments' correlations, full period against the last 30 trading days: the evidence behind the
        # diversification check, folded. Same window rule as the 30-day correlation line (common.rolling_corr): the
        # last 30 trading days of the panel, given only when at least 20 of them have a return in all four series.
        # The window ends on the last day all four have a return: a later row holds only the oil futures' live
        # prices (17 Dec 2026), so it would shorten the window and date it a day the matrix does not cover.
        _panel = common.returns_panel(start_date, end_date, CARBON_SHORT, CARBON_TICKER)
        if _panel is not None and _panel.dropna().shape[0] > 30:
            _returns_df = _panel.dropna()
            corr_full = _returns_df.corr().round(3)
            _p_any = _panel.dropna(how='all')
            _recent_rows = _p_any[_p_any.index <= _panel.dropna().index.max()].tail(common.VOL_DAYS)
            _recent_df = _recent_rows.dropna()
            corr_30d = _recent_df.corr().round(3) if len(_recent_df) >= common.VOL_MIN else None

            def _heatmap(corr, title):
                fig_h, ax_h = plt.subplots(figsize=(5, 5))
                im = ax_h.imshow(corr, cmap='RdBu', vmin=-1, vmax=1)
                ax_h.set_xticks(range(len(corr.columns)))
                ax_h.set_yticks(range(len(corr.columns)))
                ax_h.set_xticklabels(corr.columns, fontsize=9, rotation=45, ha='right')
                ax_h.set_yticklabels(corr.columns, fontsize=9)
                for i in range(len(corr)):
                    for j in range(len(corr)):
                        ax_h.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', fontsize=10,
                                  fontweight='bold', color='white' if abs(corr.iloc[i, j]) > 0.5 else 'black')
                plt.colorbar(im, ax=ax_h, shrink=0.8)
                ax_h.set_title(title, fontsize=10)
                fig_h.subplots_adjust(bottom=0.22)
                plt.tight_layout()
                return fig_h

            with st.expander("Correlation matrix: full period and last 30 days"):
                _full_range = f"{_returns_df.index.min():%d %b %Y} to {_returns_df.index.max():%d %b %Y}"
                _win_range = f"{_recent_rows.index.min():%d %b %Y} to {_recent_rows.index.max():%d %b %Y}"
                cm1, cm2 = st.columns(2)
                # Labelled by its own first day: the matrix needs all four series, so it starts when the carbon
                # series does (02 Sep 2021), later than the correlation tile above.
                with cm1:
                    st.write(f"**{_full_range}** ({len(_returns_df):,} days with a return in all four series)")
                    st.pyplot(_heatmap(corr_full, _full_range))
                with cm2:
                    st.write(f"**Last {common.VOL_DAYS} trading days: {_win_range}** ({len(_recent_df)} with a "
                             "return in all four series)")
                    if corr_30d is not None:
                        st.pyplot(_heatmap(corr_30d, f"Last {common.VOL_DAYS} trading days, {_win_range}"))
                    else:
                        common.fold_caption(f"No recent matrix: only {len(_recent_df)} of the last {common.VOL_DAYS} "
                                            f"trading days have a return in all four series, and at least "
                                            f"{common.VOL_MIN} are needed (the thresholds of the 30-day correlation "
                                            "line), so the window does not reach back across a gap such as the EU "
                                            "Carbon ETC's stale prices.")
                common.fold_caption("Blue: the two move together. Red: they move inversely. For a long against a "
                                    "short a lower correlation raises risk, for two longs it lowers risk. Only days "
                                    "on which all four series have a return are used. TTF and EU Carbon ETC close on "
                                    "European hours, Brent and WTI in the New York afternoon, so news after the "
                                    "European close reaches oil the same day and gas and carbon the next day, which "
                                    "lowers same-day correlations between the two groups.")

# ─── Stress tests: computed first, so the summary can lead the section ───
_replay, _hypo, _rev, _summ, _shocks, _capped = {}, [], None, {}, {}, []
_recent_from = None
_closes, _fx_long, _daily_long = {}, None, None
if positions:
    # One row per date (common.one_per_day): the replay and the 10-day moves join these series.
    _fx_long = common.one_per_day(common.load_close(common.FX_TICKER, common.LONG_FROM, end_date))
    _closes = {k: common.one_per_day(common.long_close(t, end_date)) for k, t in _BOOK_TICKERS.items()}
    _closes = {k: v for k, v in _closes.items() if v.notna().sum() > 30}
    _daily_long = pd.DataFrame({k: common.eur_returns(v, _KINDS[k], _fx_long) for k, v in _closes.items()})
    for sc in SCENARIOS:
        if pd.Timestamp(sc["last"]) > pd.Timestamp(end_date):
            _replay[sc["name"]] = "after"
            continue
        _replay[sc["name"]] = common.replay_fixed(_closes, {k: _KINDS[k] for k in _closes}, _fx_long, positions,
                                                  sc["first"], sc["last"])
    _summ = {k: common.ten_day_summary(v, _KINDS[k], _fx_long) for k, v in _closes.items()
             if CARBON_OK or k != CARBON_SHORT}
    _summ = {k: v for k, v in _summ.items() if v is not None}
    if "Brent Crude Oil" in _summ:
        _shocks, _capped = common.severity_shocks(_summ, short=_SHORT_HISTORY)
    _w_held = {k: v for k, v in positions.items() if CARBON_OK or k != CARBON_SHORT}
    _jw = None
    if _sp is not None and _shocks and _w_held:
        _sblk_all = _stress_panel.loc[_sp['start']:_sp['end']]
        # The conditional means are also computed on the last 3 years, and each row keeps the worse for the book.
        _recent_from = pd.Timestamp(end_date) - pd.DateOffset(years=3)
        _recent_rets = _stress_panel.loc[_recent_from:]
        # "Gas falls as oil rises" sized by the worst real 10 days with TTF and Brent moving that way together
        # (common.worst_joint_window; 2026-12 audit r/19).
        _nar_j = next((n for n in common.narratives(CARBON_SHORT, CARBON_OK, list(_w_held), _w_held)
                       if n.get("own")), None)
        if _nar_j is not None:
            _jw = common.worst_joint_window(_closes, {k: _KINDS[k] for k in _closes}, _fx_long, _w_held,
                                            _nar_j["core"])
        _hypo = common.hypothetical_rows(_shocks, _sblk_all, _w_held, CARBON_SHORT, CARBON_OK,
                                         recent_rets=_recent_rets, joint=_jw["moves"] if _jw else None)
        _names_rev = list(_w_held)
        _w_rev = np.array([_w_held[k] for k in _names_rev])
        # The reverse stress move under both covariances, as for [C]; the page keeps the one worse for the book, the
        # move that stays nearer each leg's own worst 10-day move (common.reverse_pick). The stress period alone let
        # carbon rise as TTF fell (2026-12 audit r/19).
        _rev_c = {}
        for _lab, _rets in (("stress", _sblk_all), ("recent", _recent_rets)):
            _b = _rets[_names_rev].dropna() if all(k in _rets for k in _names_rev) else pd.DataFrame()
            if len(_b) >= common.MIN_STRESS_ROWS:
                _rev_c[_lab] = (common.reverse_stress(_b.cov().values * common.TEN_DAYS, _w_rev, loss_limit),
                                _b.cov().values * common.TEN_DAYS)
        if _rev_c:
            _rlab = common.reverse_pick({k: v[0] for k, v in _rev_c.items()}, _names_rev, _summ)
            _rev, _cov10 = _rev_c[_rlab]
            _joint = common.joint_ten_day(_stress_panel[_names_rev])
            _dist = common.mahalanobis(_joint.values, _cov10)
            _rev.update(names=_names_rev, dmax=float(_dist.max()), dmax_end=_joint.index[int(_dist.argmax())],
                        d99=float(np.percentile(_dist, 99)), n_joint=len(_dist), joint_from=_joint.index[0],
                        cov=_rlab)
            # Each leg's price on the book's last day, for the price levels of the reverse stress test.
            _rev_asof = book_returns.index[-1] if _metrics_ok else pd.Timestamp(end_date)
            _rev["prices"] = {k: float(_closes[k].loc[:_rev_asof].dropna().iloc[-1]) for k in _names_rev
                              if k in _closes and _closes[k].loc[:_rev_asof].notna().any()}
            _rev["as_of"] = _rev_asof

st.subheader("Stress Tests: What Would Hurt This Book")
if _metrics_ok:
    _cands = []
    _left_out = []
    for sc in SCENARIOS:
        _r = _replay.get(sc["name"])
        if not isinstance(_r, dict) or not _r["days"]:
            continue
        if "book" in _r:
            _cands.append(dict(name=sc["name"], type="historical", horizon=f"{_r['days']} trading days",
                               pnl=_r["book"], days=_r["days"]))
        elif _r.get("missing_held"):
            _left_out.append(sc["name"])
    for _h in _hypo:
        if _h["pnl"] is not None:
            _cands.append(dict(name=_h["name"], type=_h["type"], horizon="10 days", pnl=_h["pnl"], days=10))
    _worst = min(_cands, key=lambda c: c["pnl"]) if _cands else None
    _lines = common.summary_lines(_worst, _left_out, loss_limit, _placeholder, _rev,
                                  _rev["names"] if _rev else [], _rev["dmax"] if _rev else 0,
                                  _rev["dmax_end"] if _rev else None, summ=_summ,
                                  prices=_rev["prices"] if _rev else None)
    if _lines:
        with st.container(border=True):
            for _l in _lines:
                st.write(_l)
    # The book's answer in the box at the top: limit usage, whether its VaR holds, and the worst scenario against
    # the 10-day loss limit (2026-12 audits r/01, r/12, r/15, r/36).
    _bk = [f"**The book** ({'example positions' if _example and 'positions' in _example else 'positions below'}): "
           f"VaR 95% €{book_var95 / 1e6:,.2f}m, {usage:.0%} of the €{var_limit_m:,.1f}m limit."]
    if _r95 is not None:
        _bk.append(("Its backtest rejects this VaR" if _r95['_p'] < 0.05 else "Its backtest does not reject this VaR")
                   + f" ({_r95['Exceptions']} exceptions, {_r95['Expected']} expected)"
                   + (f", and {_x20} of the last 20 days were beyond it (1 expected, "
                      + ("too many by Kupiec at 5%)." if _p20 < 0.05 and _x20 > 1 else "not enough to reject).")
                      if _x20 is not None else "."))
    if _worst is not None:
        _bk.append(f"Worst scenario: {_worst['name']}, {common.eur_m(_worst['pnl'])}, "
                   + (f"{-_worst['pnl'] / loss_limit:.0%} of the €{loss_limit / 1e6:,.1f}m 10-day loss limit."
                      if _worst['pnl'] < 0 else "a gain."))
    _book_slot.markdown(" ".join(_bk))


# ─── Section 5c: Hypothetical scenarios (10-day horizon) ───
st.subheader("Hypothetical Scenarios (10-day horizon)")
st.write("Book P&L over 10 days if one instrument, or a group, moved as much as in its worst 10 days in the data. "
         "Worst for the book first.")
_proxy_only = bool(positions) and not CARBON_OK and set(positions) == {CARBON_SHORT}
if not positions:
    st.info("Enter at least one non-zero position above.")
elif _proxy_only:
    st.info(_CARBON_PROXY_TXT)
elif _sp is None or not _hypo:
    st.info("Hypothetical scenarios need the stress period of the book and the 10-day moves of the instruments "
            "held, which are not available for these positions and dates.")
else:
    _cols_h = [k for k in _closes if any(k in h["moves"] for h in _hypo)]
    _tbl = []
    # The book's feared moves first: rows by book P&L, worst first; rows without a P&L last.
    for h in sorted(_hypo, key=lambda h: (h["pnl"] is None, h["pnl"] if h["pnl"] is not None else 0.0)):
        _r = {"Scenario": h["name"], "Type": h["type"]}
        for k in _cols_h:
            _mv = h["moves"].get(k)
            _r[k] = f"{_mv[0]:+.1%} [{_mv[1]}]" if _mv else ""
        if h["pnl"] is None:
            _r.update({"Book P&L (€m)": np.nan,
                       "% of 10-day loss limit": "not computed: too few days in the stress period for "
                       + ", ".join(m + ("" if positions.get(m) else " (not held, but the scenario moves it)")
                                   for m in h["missing"])})
        else:
            # A gain is written as one: 0.0 times the limit would read as no effect.
            _r.update({"Book P&L (€m)": round(h["pnl"] / 1e6, 2),
                       "% of 10-day loss limit": ("gain" if h["pnl"] > 0 else
                                                  f"{max(-h['pnl'], 0) / loss_limit:.0%}")})
        _tbl.append(_r)
    _table(pd.DataFrame(_tbl).set_index("Scenario"))
    _src = []
    for k in _cols_h:
        if k not in _summ:
            continue
        _s1 = _summ[k]
        _src.append(f"{k}: worst 10-day rise {_s1['up']:+.1%} from {_s1['up_from']:,.2f} on {_s1['up_start']:%d %b %Y} "
                    f"to {_s1['up_end']:%d %b %Y} (starts above {_s1['up_floor']:,.2f}, its 10th percentile) and worst fall "
                    f"{_s1['down']:+.1%} ending {_s1['down_end']:%d %b %Y}, since {_s1['first']:%d %b %Y}. 99th and 1st "
                    f"percentiles of its 10-day moves {_s1['p99']:+.1%} and {_s1['p1']:+.1%}")
    _ref = _summ.get("Brent Crude Oil")
    _brent_last = _ref["last"] if _ref else end_date
    # The key to the tags stays visible: without it the cells cannot be read. The sizes and their sources go in the
    # folded note under it.
    # Which covariance each narrative row used: the stress period's or the last 3 years', whichever loses more.
    _by_cov = {c: [h["name"] for h in _hypo if h.get("cov") == c] for c in ("stress", "recent")}
    _and = lambda xs: " and ".join(", ".join(xs).rsplit(", ", 1))
    _labs = {"recent": f"the last 3 years' (since {_recent_from:%d %b %Y})" if _recent_from is not None else "",
             "stress": "the stress period's"}
    _main = max(_by_cov, key=lambda c: len(_by_cov[c]))
    _other = "recent" if _main == "stress" else "stress"
    _cov_txt = (f": {_labs[_main]}" + (f", except {_labs[_other]} for {_and(_by_cov[_other])}"
                                         if _by_cov[_other] else "")) if _by_cov[_main] else ""
    # Where Brent's [W] rise starts, and the real window behind [J] with the stacked figure as a bound only
    # (2026-12 audits r/19, r/29, r/30).
    _bz_up = (f" Brent's rise runs from {_ref['up_from']:,.2f} on {_ref['up_start']:%d %b %Y}: a rise counts only from "
              "a start above the instrument's 10th percentile." if _ref and any(
                  "Brent Crude Oil" in h["moves"] and h["moves"]["Brent Crude Oil"][1] == "W"
                  and h["moves"]["Brent Crude Oil"][0] > 0 for h in _hypo) else "")
    _jrow = next((h for h in _hypo if h.get("bound") is not None), None)
    _j_txt = (f" [J] TTF and Brent as in the worst real 10 days with gas down and oil up, to {_jw['end']:%d %b %Y}. "
              f"Each at its own worst move would give {common.eur_m(_jrow['bound'])}, a bound only: those moves "
              "never happened together." if _jrow is not None and _jw else "")
    st.caption("[W] worst 10-day move in the data. [B] severity borrowed from Brent. [C] conditional mean given the "
               "core moves, cut to [W]." + _bz_up + _j_txt
               + common._nonpos_note([k for k in positions if positions[k]], _summ),
               help="[C]: conditional mean given the scenario's core moves, under the covariance worse for the book"
                    + _cov_txt + ", and cut to [W] where larger.")
    _sizes = (("[B]: " + f"{_ref['k_up']:.1f} (rises) and {_ref['k_down']:.1f} (falls) standard deviations "
               "over 10 days, times the instrument's own 10-day volatility, used where it is larger than the "
               "instrument's own worst move. " if _ref else "")
              + (" ".join(f"{k}: the borrowed fall would be 100% or more, which needs a price below zero, so its own "
                          "worst fall is used." for k in _capped) + " " if _capped else "")
              + ". ".join(_src) + ".")
    _bre = _summ.get("Brent Crude Oil")
    _car = _summ.get(CARBON_SHORT)
    _wti = _summ.get("WTI Crude Oil")
    _wti_txt = ""
    if _wti and "WTI Crude Oil" in _closes:
        _wti_txt = " WTI uses its own worst moves."
    _ttf_same = ""
    if _car and "TTF Natural Gas" in _closes:
        _tm = common.ten_day_moves(_closes["TTF Natural Gas"], "eur")
        if _car["down_end"] in _tm.index:
            _ttf_same = f", and TTF moved {_tm.loc[_car['down_end']]:+.0%} over the same 10 days"
    _folded("How the stress tests are built", _sizes,
        "Shock sizes come from the data. For each instrument, every run of 10 consecutive trading days of its "
        "own calendar is a 10-day move (overlapping runs, as MAR33.4 allows), counted only when all 11 closes "
        f"are present and above zero and the run spans at most {common.TEN_DAY_SPAN} calendar days. The moves are in euros per euro "
        "of notional: Brent and WTI as futures, converted day by day at EUR/USD. The worst rise and the worst "
        "fall are the [W] shocks. A rise counts only from a start price above the instrument's 10th percentile of "
        "closes: a rise in per cent from a depressed price (Brent +60.1% from 19.33 dollars on 21 Apr 2020) is not "
        "the same move at today's price. TTF has no data for 2008 and EU Carbon ETC none for 2008 or 2020, so their "
        "worst moves include neither crisis. For them the shock is the larger of their own worst move and Brent's "
        f"worst move in standard deviations (Brent from Jul 2007 to {_brent_last:%d %b %Y}) times their own 10-day "
        "volatility [B]." + _wti_txt,
        "Single-factor rows move one position and leave the others unchanged. The narrative rows move one or two "
        "core instruments by their shocks and every other position by its conditional mean given them, as in "
        "Kupiec (1998). Breuer, Jandačka, Rheinberger and Summer (2009) show that for elliptical distributions this "
        f"choice is the most plausible of the usual ones. The covariance is that of the stress period "
        f"({_sp['start']:%d %b %Y} to {_sp['end']:%d %b %Y}) or of the last 3 years, whichever loses more, daily, "
        f"times 10, with a mean of zero, an assumption. The stress period alone can turn a sign against common "
        f"sense (in 2021 to 2022 gas rose as carbon fell). MAR33.4 asks for 10-day changes without scaling from a shorter horizon. "
        "Here the covariance is scaled from daily returns, which leaves out autocorrelation.",
        "Gulf supply disruption: Brent and TTF rise. Demand collapse: Brent falls"
        + (f", and {CARBON_SHORT} with it when it is held" if CARBON_OK else "") + ". "
        + ("Carbon market shock: EU Carbon ETC falls. " if CARBON_OK else "")
        + "".join(f"{h['name']}: TTF and Brent move against the book together, by their moves in the worst real "
                  f"10 days in which they did ({_jw['start']:%d %b %Y} to {_jw['end']:%d %b %Y}, among {_jw['n']} "
                  "such windows on common trading days) [J]. "
                  for h in _hypo if h.get("bound") is not None and _jw)
        + "The US EIA puts oil flows through the Strait of Hormuz at "
        "about 20% of global petroleum liquids consumption and LNG flows at over 20% of global LNG trade in the "
        "first half of 2025 (World Oil Transit Chokepoints, updated 3 Mar 2026)."
        + (" The 2026 Iran war replay below is a past case." if pd.Timestamp(end_date) >= pd.Timestamp("2026-03-13")
           else "")
        + (f" Brent's worst 10-day fall in the data ended on {_bre['down_end']:%d %b %Y}." if _bre else "")
        + (" In a demand collapse carbon falls with oil: EU carbon prices fell about a third in a week in March 2020 "
           "(S&P Global, 18 Mar 2020). In the data (from Sep 2021) its correlation with oil is near zero, so it is "
           "moved by its own shock and not by its conditional mean." if CARBON_OK else "")
        + (f" {CARBON_SHORT}'s worst 10-day fall in the data ended on {_car['down_end']:%d %b %Y}{_ttf_same}."
           if _car else ""),
        "Reverse stress test: among all 10-day moves of the positions held whose loss equals the 10-day loss limit "
        "L, the one with the smallest Mahalanobis distance: r* = -L x Sw / (w'Sw), at distance L / sqrt(w'Sw). "
        "It is computed under the stress period's and the last 3 years' covariance, and the page shows the one "
        "worse for the book: the move whose legs stay nearer their own worst 10-day moves"
        + (f" (here {'the last 3 years' if _rev.get('cov') == 'recent' else 'the stress period'})"
           if _rev is not None and _rev.get('cov') else "") + ". This is the dual form of the worst-case search of Breuer et al. (2009). The "
        "distance treats returns as jointly normal, while real returns have fat tails, so the largest joint "
        "10-day move in the data (sums of 10 daily returns on common trading days) is shown next to it when the two "
        "agree. Linear positions only."
        + ("" if CARBON_OK or CARBON_SHORT not in positions else " " + _CARBON_PROXY_TXT))


# ─── Section 5b: Historical scenario replay (uses the positions above) ───
st.subheader("Historical Scenario Replay")
st.write(f"Book P&L if today's positions had been held through {len(SCENARIOS)} past shocks.")
if not positions:
    st.info("Enter at least one non-zero position above to replay historical scenarios.")
elif not _closes or _fx_long is None or _fx_long.notna().sum() < 30:
    st.info("Not enough data to replay the scenarios.")
else:
    _summary, _detail, _notes, _est_notes = [], [], [], []
    # Brent roll days only matter when Brent is held (as for TTF below).
    _brent_rolls = (_brent_roll_days(_closes['Brent Crude Oil'].dropna().index)
                    if 'Brent Crude Oil' in _closes and positions.get('Brent Crude Oil', 0) else pd.DatetimeIndex([]))
    # TTF=F front-month expiries (and the day after): a TTF move there can be partly the gap between contracts.
    _ttf_exp_days = (common.ttf_expiry_days(_closes['TTF Natural Gas'].dropna().index)
                     if 'TTF Natural Gas' in _closes and positions.get('TTF Natural Gas', 0) else pd.DatetimeIndex([]))
    _ttf_notes = []
    _worst_flags = []   # worst book days on a TTF expiry or a Brent roll day: the only ones shown outside the details
    _after_end = []
    _gross_all = sum(abs(v) for v in positions.values())
    for sc in SCENARIOS:
        res = _replay.get(sc["name"])
        if res == "after":
            _after_end.append(sc["name"])
            _summary.append({"Scenario": sc["name"], "Window": f"{pd.Timestamp(sc['first']):%d %b} to "
                             f"{pd.Timestamp(sc['last']):%d %b %Y}", "Trading days": None,
                             "Book P&L (€m)": np.nan,
                             "Worst book day (€m, day)": f"after the end date ({end_date:%d %b %Y})"})
            continue
        if not res or not res["days"] or res["base"] is None:
            _summary.append({"Scenario": sc["name"], "Window": f"{pd.Timestamp(sc['first']):%d %b} to "
                             f"{pd.Timestamp(sc['last']):%d %b %Y}",
                             "Trading days": None, "Book P&L (€m)": np.nan, "Worst book day (€m, day)": "no data"})
            continue
        # Closes of the day before the first day and of the last day; short, so the table fits (2026-12 audit r/35).
        _win = (f"{res['base']:%d %b} to {res['end']:%d %b %Y}" if res['base'].year == res['end'].year
                else f"{res['base']:%d %b %Y} to {res['end']:%d %b %Y}")
        _row = {"Scenario": sc["name"], "Window": _win, "Trading days": res["days"]}
        if "book" in res:
            _row.update({"Book P&L (€m)": round(res["book"] / 1e6, 2),
                         "Worst book day (€m, day)": f"{res['worst_pnl'] / 1e6:+.2f} ({res['worst_day']:%d %b %Y})"})
        else:
            _obs = [k for k in positions if res["inst"].get(k) is not None]
            _row.update({"Book P&L (€m)": np.nan, "Worst book day (€m, day)": ""})
            # The partial book in one column, so the table fits on a screen (2026-12 audit r/35). No held position
            # with data: no observed figure, not 0.00, which would read as a flat P&L.
            _part = ((f"observed {sum(res['inst'][k]['pnl'] for k in _obs) / 1e6:+.2f} "
                      f"({sum(abs(positions[k]) for k in _obs) / _gross_all:.0%} of gross)") if _obs else "")
            # Estimate of each missing position from the instruments that have data in the window (spec 3.5).
            _observers = {k: v["ret"] for k, v in res["inst"].items()
                          if v is not None and (CARBON_OK or k != CARBON_SHORT)}
            _est_total, _est_bits, _not_est = 0.0, [], []
            for _m in res["missing_held"]:
                # Carbon is not estimated: in the data (from Sep 2021) its correlation with oil and gas is near
                # zero, so the estimate would be about flat, while EU carbon fell about a third in a week in March
                # 2020 (S&P Global, 18 Mar 2020). A flat estimate would go against what happened.
                _e = (common.estimate_missing(_daily_long, _observers, _m)
                      if _observers and _m != CARBON_SHORT else None)
                if _e is None:
                    _not_est.append(_m)
                    continue
                _est_total += positions[_m] * _e["ret"]
                _est_bits.append(f"{_m} {_e['ret']:+.1%} (daily returns {_e['start']:%d %b %Y} to "
                                 f"{_e['end']:%d %b %Y})")
            _row["Partial book (€m)"] = ", ".join(
                [b for b in (_part, f"estimated {_est_total / 1e6:+.2f}" if _est_bits else "") if b]
                + [f"no data: {', '.join(res['missing_held'])}"])
            if _est_bits:
                _est_notes.append(f"{sc['name']}: " + ", ".join(_est_bits) + ", from the moves of "
                                  + ", ".join(_observers) + " over the window"
                                  + (" (" + ", ".join(_not_est) + " not estimated)" if _not_est else ""))
            elif _not_est:
                _est_notes.append(f"{sc['name']}: " + ", ".join(_not_est) + " not estimated")
        _summary.append(_row)
        for name in _closes:
            inst = res["inst"].get(name)
            _detail.append({"Scenario": sc["name"], "Instrument": name,
                            "Position (€m)": positions.get(name, 0.0) / 1e6,
                            "Euro return over window (P&L ÷ position)": f"{inst['ret']:+.1%}" if inst else "no data",
                            "P&L (€m)": round(inst["pnl"] / 1e6, 2) + 0.0 if inst else np.nan})
        _roll_in = [d for d in _brent_rolls if pd.Timestamp(sc["first"]) <= d <= pd.Timestamp(sc["last"])]
        if _roll_in:
            _notes.append(f"{sc['name']}: {', '.join(f'{d:%d %b %Y}' for d in _roll_in)}")
        _ttf_in = [d for d in _ttf_exp_days if pd.Timestamp(sc["first"]) <= d <= pd.Timestamp(sc["last"])]
        _wd = res.get('worst_day')
        _wd = pd.Timestamp(_wd).normalize() if _wd is not None else None
        if _wd is not None and "book" in res:
            for _lst, _what in ((_ttf_in, "a TTF expiry"), (_roll_in, "a Brent roll day")):
                if any(pd.Timestamp(d).normalize() == _wd for d in _lst):
                    _worst_flags.append(f"{_wd:%d %b %Y}, the worst book day of {sc['name']}, is {_what}")
        if _ttf_in:
            # The tag sits right after the day it describes.
            _ttf_notes.append(f"{sc['name']}: " + ", ".join(
                f"{d:%d %b %Y}" + (" (the worst book day of that window)"
                                   if _wd is not None and pd.Timestamp(d).normalize() == _wd else "")
                for d in _ttf_in))

    _table(pd.DataFrame(_summary).astype({"Trading days": "Int64"}).set_index("Scenario"))
    if _detail:
        with st.expander("Return and P&L by instrument"):
            _table(pd.DataFrame(_detail).set_index(["Scenario", "Instrument"]))

    _sum_df = pd.DataFrame(_summary).dropna(subset=["Book P&L (€m)"])
    if len(_sum_df):
        fig_sc, ax_sc = plt.subplots(figsize=(14, 2.2 + 0.4 * len(_sum_df)))
        _vals = _sum_df["Book P&L (€m)"].values
        ax_sc.barh(_sum_df["Scenario"], _vals, color=np.where(_vals < 0, 'firebrick', 'seagreen'), height=0.5)
        for _y, _v in enumerate(_vals):
            ax_sc.annotate(f"€{_v:+,.2f}m", (_v, _y), textcoords='offset points',
                           xytext=(6 if _v >= 0 else -6, 0), ha='left' if _v >= 0 else 'right',
                           va='center', fontsize=8)
        ax_sc.axvline(0, color='black', linewidth=0.5)
        ax_sc.invert_yaxis()
        ax_sc.set_xlabel('Book P&L over the window (€m)')
        ax_sc.set_title('Book P&L if today\'s positions had been held through each window')
        ax_sc.margins(x=0.15)
        plt.tight_layout()
        st.pyplot(fig_sc)

    if _after_end:
        common.fold_caption(f"Not replayed because the window ends after the end date ({end_date:%d %b %Y}): "
                            + ", ".join(_after_end) + ".")
    if any("Partial book (€m)" in r for r in _summary):
        common.fold_caption("A blank book P&L: a held position has no data in that window. The partial book gives the P&L "
                   "of the positions with data (observed) and of those without (estimated), not added together. "
                   "The estimate is the conditional mean of each missing position's move given the moves of the "
                   "instruments with data, with their daily covariance over the longest period in which all of them "
                   "have returns. "
                   + (f"{CARBON_SHORT} is not estimated: in the data (from Sep 2021) its correlation with oil and gas "
                      "is near zero, so the estimate would be about flat, while EU carbon prices fell about a third in "
                      "a week in March 2020 (S&P Global, 18 Mar 2020). " if positions.get(CARBON_SHORT) else "")
                   + (". ".join(_est_notes) + "." if _est_notes else "")
                   + ("" if CARBON_OK else " " + _CARBON_PROXY_TXT))
    if _worst_flags:
        st.caption("⚠️ " + ". ".join(_worst_flags) + ": part of that day's move can be the gap between two contracts.")
    _folded("How the replay works",
        ("TTF front-month expiry days, or the day after, inside the windows (part of that day's TTF move can be the "
         "gap between two contracts, not verified): " + ". ".join(_ttf_notes) + "." if _ttf_notes else ""),
        ("Brent roll days inside the windows (part of that day's Brent move is the gap between two contracts): "
         + ". ".join(_notes) + "." if _notes else ""),
        "Today's positions are entered at the close before each window with a fixed quantity (the € notional "
        "divided by that close) and held unchanged (no rebalancing, hedging or stop-loss): the P&L is the quantity "
        "x the price change, in euros. For Brent and WTI each day's USD price change is converted at that day's "
        "EUR/USD close, so a negative price (WTI on 20 Apr 2020) needs no special treatment. The worst day is "
        "the largest one-day loss of the book inside the window. Windows: "
        + " ".join(f"{sc['name']}: {sc['why']}." for sc in SCENARIOS) + " "
        "The 2008 and 2020 windows follow one rule: the first day is the first trading day of the event, and the "
        "window ends at Brent's lowest close within its first 30 trading days, the ceasefire window at TTF's. Prices: Yahoo Finance continuous "
        "front-month futures for TTF (NYMEX), Brent and WTI (Brent and WTI from Jul 2007 for these windows), and "
        f"{'EU Carbon ETC on its euro line (CARB.MI)' if CARBON_OK else CARBON_LABEL}. TTF has no data before 23 "
        f"Oct 2017 and {_CARBON_START_TXT}, so the 2008 window has neither and the 2020 window has no "
        f"{CARBON_SHORT}. Windows are fixed dates: the start date does not change them, and a window that "
        "ends after the end date is not replayed."
    )


# ─── Section 5d: Reverse stress test ───
st.subheader("Reverse Stress Test")
st.write("The 10-day move whose loss equals the 10-day loss limit while staying closest to how the positions moved "
         "together (smallest Mahalanobis distance), under the stress period's or the last 3 years' covariance, "
         "whichever needs moves nearer the data's worst.")
if not positions:
    st.info("Enter at least one non-zero position above.")
elif _proxy_only:
    st.info(_CARBON_PROXY_TXT)
elif _rev is None:
    st.info("The reverse stress test needs the stress period of the book, which is not available for these "
            "positions and dates.")
else:
    _unreach = common.reverse_unreachable(_rev["names"], _rev)
    _alt = common.reverse_short_leg(_rev["names"], _rev) if _unreach else None
    if _unreach and _alt is not None:
        # The most plausible direction needs a price below zero, but a short leg can lose the limit by rising alone
        # (2026-12 audit r/34): its move is shown, with the reason in the summary above.
        _table(pd.DataFrame(common.reverse_rows(_rev["names"], _alt, _rev["prices"], _summ,
                                                as_of=_rev["as_of"])).set_index("Instrument"))
        common.fold_caption(f"Loss: €{loss_limit / 1e6:,.1f}m, the 10-day loss limit, lost by the short {_alt['alone']} "
                            "position alone: the most plausible direction needs a price below zero (see the summary "
                            "above).", fold=False)
    elif _unreach:
        # No table of moves beyond -100%: a price cannot get there (fuzz audit r2/44). The reason is in the
        # stress-test summary, so it is not repeated here.
        st.write(f"No move to show: with fixed quantities the €{loss_limit / 1e6:,.1f}m loss limit is out of reach "
                 "(see the summary above).")
    else:
        _table(pd.DataFrame(common.reverse_rows(_rev["names"], _rev, _rev["prices"], _summ,
                                                as_of=_rev["as_of"])).set_index("Instrument"))
        # The distance is measured on sums of daily returns and treats a rise and a fall alike: when a leg is beyond
        # its own worst move while the distance is ordinary, the two read in opposite ways, so the distance is left
        # out (2026-12 audits r/20, r/31).
        _show_d = not common.distance_contradicts(_rev["names"], _rev, _summ)
        common.fold_caption(f"Loss: €{loss_limit / 1e6:,.1f}m, the 10-day loss limit"
                            + (" (an example value)" if _placeholder else "") + ". With fixed quantities, each leg's "
                            "move is its price change. "
                            + (f"Mahalanobis distance of this move: {_rev['d']:.1f}, against {_rev['dmax']:.1f} for "
                               f"the largest joint 10-day move of the same positions in the data (99th percentile "
                               f"{_rev['d99']:.1f})." if _show_d else ""), fold=False)
        if _show_d:
            common.fold_caption(f"The largest joint move ends {_rev['dmax_end']:%d %b %Y}, among {_rev['n_joint']} "
                                f"moves since {_rev['joint_from']:%b %Y}. The distance is measured on sums of daily "
                                "returns, counts a rise and a fall of the same size alike and grows in proportion "
                                "to the loss limit.")
