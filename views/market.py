"""Market page: is this week's move unusual, what to watch, the statistical checks, headlines and who is exposed.

Designed with data and analytics firms in mind.
"""
import html
import math
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests as req
import streamlit as st

import common
import news_data
from country_data import (EU27, MODES, available_years, dependency_key, is_provisional, load_country_data,
                          measure_column)

ctx = common.context()
selected_commodity = ctx.selected_commodity
commodity = ctx.commodity
compare_label = ctx.compare_label
start_date, end_date = ctx.start_date, ctx.end_date
CARBON_TICKER = ctx.carbon["ticker"]
# Carbon: the whole page reads the ETC's euro line (CARB.MI), as the Risk page does, so every page shows one carbon
# price. The USD line (CARB.L) mixes EUR/USD into each move and often has no trade (audit r5/05, r5/06 #4).
if ctx.is_carbon and common.eur_line(commodity['ticker']) != commodity['ticker']:
    commodity = dict(commodity, ticker=common.eur_line(commodity['ticker']), unit="EUR")
    selected_commodity = ctx.carbon['label']
COMPARE_TICKER = common.eur_line(ctx.compare_ticker) if ctx.compare_ticker == CARBON_TICKER else ctx.compare_ticker
if COMPARE_TICKER != ctx.compare_ticker:
    compare_label = ctx.carbon['label']
# The comparison commodity by its name, as the Risk page's correlation tile has it: a correlation has no unit, so
# "Correlation with WTI Crude Oil", not "... ($/barrel)" (audit r6/08 B5). The unit stays on the CSV price column.
compare_name = compare_label.split(" (")[0]

NEWS_DAYS = 7          # headlines older than this are not "current"
PER_SITE_CAP = 3       # at most this many headlines from one site, so no single publisher dominates
MAX_HEADLINES = 15     # the recent headlines list shows at most this many
DEFAULT_COUNTRY = "Germany"   # the country detail shown first on the Market page
CHECK_DAYS = 252       # base rates of the statistical checks: the last 252 trading days
VOL_LO_PCT, VOL_HI_PCT = 5, 95       # volatility and correlation checks: percentiles of the last 3 years
GARCH_HI, GARCH_LO = 1.30, 0.70      # GARCH forecast vs the 3-year average 30-day volatility
MOVE_LO_PCT, MOVE_HI_PCT = 1, 99     # 1-day and 5-day change checks: the outer 1% on each side of 3 years
NEAR_SHARE = 0.10                    # a change within 10% of its threshold is "close to the line" (audit r/13)
BASE_MOVE = 3.0                      # base day of the 5-day change moved more than this (%): say so (audit r/16)
GARCH_MIN_ALPHA = common.GARCH_MIN_ALPHA   # below this the fitted GARCH barely reacts to new returns: checks n/a
ROLLING_FUTURES = ('TTF=F', 'CL=F', 'BZ=F', 'HO=F')
# The AI comment on the two US contracts added on 16 Dec 2026 must not call them the European benchmarks.
US_CONTRACT_NAMES = {
    "Diesel (NY Harbor ULSD)": (" It is the NYMEX New York Harbor ULSD future in US dollars per gallon. Do not call "
                                "it European diesel, gasoil or ICE gasoil."),
    "Copper (COMEX)": (" It is the COMEX copper future in US dollars per pound. Do not call it LME copper."),
}
AI_MODEL = "claude-sonnet-5-5"       # Anthropic model ID of the AI interpretation
AI_MAX_TOKENS = 600                  # the summary is under 100 words
with st.sidebar.expander("Methodology: Market page"):
    st.markdown("""
    - **Answer at the top**: the price and the 1-day and 5-day changes of the price block, judged by the change
      checks below. EU Carbon ETC is read on its euro line (CARB.MI); its statistics stop at the last close, as oil's
      stop at the last settlement, while the price block shows the latest price. "Close to the line" means within 10% of a threshold; the answer
      writes out the band of a change that fires or is close to it, and the table gives every band. When the day
      before the 5-day window moved more than 3%, one sentence gives the change from the day before it, and an earlier day of the 5 whose 1-day change is beyond
      the band is named. For the
      latest data, one sentence shows what moved over the same 5 days: Brent and EU Carbon ETC for TTF, Brent and the diesel crack spread for
      diesel, Brent minus WTI of one delivery month for oil. A dated event from the Risk page's event list is named
      when one falls in the 5 days judged; beyond these, the page states no reason for a move. "To watch" gives a
      number read automatically from its publisher where one is available (US EIA weekly stocks for WTI and diesel;
      GIE AGSI+ storage for TTF when the page has an AGSI+ key), else a hand-checked number with its date; then at
      most one hand-checked policy line with its date and source; after a line's last day a line computed from the
      publisher's calendar replaces it. None is shown for an end date in the past.
    - **Country exposure**: Eurostat data only (nrg_ind_id, nrg_bal_c, nrg_ind_ren,
      env_air_gge, nama_10_gdp), no hand-entered value and no composite score. For gas
      and oil, countries are ranked by net imports of that fuel as a share of all their
      energy: the fuel's share of gross available energy times its import dependency.
      For carbon, by greenhouse-gas emissions per million euro of GDP at 2020 prices. Diesel is ranked as oil
      (Eurostat's measure covers crude oil and all oil products together). Values Eurostat
      flags as provisional are marked (p). Storage, supplier concentration and LNG capacity
      are not included.
    - **Recent headlines**: from the GDELT Project's DOC 2.0 API (gdeltproject.org), which
      allows any use with a citation and a link. One search over the last 7 days in
      English-language sources (the commodity's own phrases: for gas "natural gas", LNG, TTF
      and similar with a European place, for carbon "EU ETS", "carbon price" and similar),
      then the headline filter below; at most 15 headlines and 3 per site, duplicates
      removed. The list is shown only when at least three kept headlines are about the market
      (a price, a traded quantity, trade flows or a market actor); otherwise one dated line says so. The page
      says how many of the headlines returned it kept. The time shown is when
      GDELT first saw the article. Headlines are listed, not scored: a tone score of the
      wording is not a price direction ("gas prices surge" reads as negative). Google News
      and Bing News feeds are not used: their terms allow them only in a personal feed reader.
    - **Which headlines count**: a commodity keyword in the headline ("barrel" only as a price
      unit: "a barrel", "per barrel", "barrels a day"); for TTF an explicit natural-gas term
      (natural gas, LNG, TTF, gas storage, gas supply, Gazprom, Equinor and similar) or "gas"
      with a European place name, and on the TTF list a European place or a European gas name
      (TTF, NBP, Gazprom, Equinor, Nord Stream, Groningen, Qatar, Hormuz) in the headline itself; for carbon a European place or a name of the
      EU carbon market (EU ETS, EUA, CBAM, market stability reserve) in the headline itself; "shale" counts
      only with an oil word. Dropped: retail fuel stories ("gas prices" at the pump, prices per litre),
      other oils (palm, olive, cooking oil) and the OPEC Fund, thefts and smuggling unless the headline is about
      crude, exports, tankers, sanctions, a force majeure or an exchange, cartels other than OPEC,
      share tips ("stocks to watch", "investors should", shares rising or falling, and "stocks"
      with a signal such as "stocks for", "dividend", "to buy" or "top 5 ... stocks" unless a
      storage word such as storage, inventories, injection or full is there too), pages that
      are not news (exchange product pages, bare report titles), stock-market, index, fund and
      crypto stories (Wall Street, Sensex, ETFs, bitcoin, share-price technicals, foreign portfolio
      flows), and, except for WTI and diesel,
      US-domestic stories with no link to Europe. WTI and Diesel (NY Harbor ULSD) are US
      contracts, so US inventory and production stories are kept for them.
    - **Statistical checks**: volatility above the 95th or below the 5th percentile of the
      last 750 trading days up to the end date (3 years; longer where stale prices of a
      suspension are excluded, shorter where the data start later, and the page then gives
      the dates), GARCH day-10 daily volatility forecast 30%
      above or below the average 30-day volatility of that window (the GARCH model for this
      check is fitted on the returns of that window), 30-day correlation outside its 5th to
      95th percentile range over its last 750 values, and 1-day and 5-day changes beyond the
      1st or 99th percentile of the same changes in that window, in either direction (Brent roll
      days excluded). A contract roll line shows only when the roll moves the 30-day volatility by more than one
      point, as on the Risk page; otherwise it is in the method note. The 1-day and 5-day changes judged are those of the price header, up to the last day the statistics use. The two
      GARCH checks show n/a when the fitted model barely reacts to new returns (alpha below 0.01).
      Nothing after the end date is used. Each check shows on how many of the last 252 trading
      days with a price it fired, and the dates those 252 days run from and to. With fewer than 20 returns in the latest
      30-day window (after a suspension) the volatility checks give no value.
    - **AI summary of the statistics** (optional): the statistics on this page summarised in three
      sentences by Claude via the Anthropic API. It sees no fundamentals. A fixed rule removes
      a sentence that asks the reader to watch whether a value moves past a level it is
      already past, when the level is written as a number as on this page (annualised or
      daily volatility, or a correlation with its sign, to the page's rounding, also at the
      end of a sentence); other wordings are not caught. It is given no headlines, and with an
      end date in the past no event after that date.
    """)

st.title("Market: Checks and Headlines")

if "TTF=F" in (commodity['ticker'], COMPARE_TICKER):
    common.show_saved_copy_note(start_date)
core = common.compute_core(commodity['ticker'], COMPARE_TICKER, start_date, end_date)
if core is None:
    st.warning(common.range_message(commodity['ticker'], selected_commodity, start_date, end_date))
    st.stop()
common.show_skipped_days_note(commodity['ticker'], start_date, end_date)
# The page's answer comes first: the price, whether this week's move is unusual, a dated event when there is one,
# and what to watch. It is written into this box once the figures below are computed.
conclusion_box = st.container()
_header = common.show_price_header(core, commodity['ticker'], selected_commodity, commodity['unit'], end_date,
                                   start_date)
# Carbon: the answer and every check use the ETC's euro line (common.eur_line: CARB.MI, the same ETC on Borsa Italiana),
# as the Risk page's book does. On 17 Dec 2026 the USD line (CARB.L) had no trade and read +4.68%, the 98th percentile
# ("No"), while the traded euro line rose 5.02%, beyond its 99th percentile (+4.74%) (audits r/10, r/13, r/16, r/17).
CHECK_TICKER = commodity['ticker']
check_name = selected_commodity
_header_core = core
if ctx.is_carbon and common.eur_line(commodity['ticker']) != commodity['ticker']:
    _core_eur = common.compute_core(common.eur_line(commodity['ticker']), COMPARE_TICKER, start_date, end_date)
    if _core_eur is not None and len(_core_eur['ref3y']['rets']) >= 250:
        CHECK_TICKER, core = common.eur_line(commodity['ticker']), _core_eur
        check_name = f"{ctx.carbon['short']}, euro line ({CHECK_TICKER}, EUR)"
EUR_CHECKS = CHECK_TICKER != commodity['ticker']
if ctx.is_carbon:
    _cn = f"Carbon benchmark: **{ctx.carbon['name']}**. {ctx.carbon['note']}"
    if ctx.carbon['ticker'] == "CARB.L":
        # The point a reader needs in view; the full note (ETC share price, roll yield, fees, inception) is the tooltip.
        st.caption(f"Carbon benchmark: **{selected_commodity}**, an ETC share price in euros that tracks ICE EUA "
                   "futures.", help=_cn)
    else:
        common.fold_caption(_cn, fold=False)

df_analysis = core['df_analysis']
latest_vol, avg_vol = core['latest_vol'], core['avg_vol']
returns_clean = core['returns_clean']
var_95 = core['var_95']              # last 250 trading days
# The 3 years (common.CHECK_WINDOW trading days) up to the end date, from compute_core's download: the window
# of this page's checks. Nothing after the end date is used, so a past end date is judged as it stood then.
ref3y = core['ref3y']
# The end date is in the past when it is before today in Berlin (the default end date is Berlin's today).
_past_end = end_date < common.berlin_today()

# Reference level for the GARCH check: the 3-year average 30-day volatility, the same window
# as the volatility check, so it does not move with the sidebar start date. When a suspension pushed the window
# back beyond 3 years (CARB.L across 2020-21), or when the history up to the end date holds fewer than 750 values
# (TTF to 30 Jun 2020: 656), the page names it by its trading days instead ("750-day", "656-day").
_ref_named = ref3y['long'] or ref3y['short']
ref_short = f"{ref3y['n']}-day" if _ref_named else "3-year"
garch_ref = ref3y['mean']
garch_ref_name = f"{ref_short} average 30-day volatility"
# The GARCH model for the check is fitted on the returns of the same 3 years. Fitted on the whole
# sidebar range (from 2020, with the 2021-22 crisis), the model's long-run level sits well above
# the 3-year average (TTF on 16 Oct 2026: 6.8% against 3.5%), so the forecast would be pulled
# towards a level from a different period than its reference.
garch_returns = ref3y['rets']
garch = common.fit_garch(garch_returns, garch_ref)
garch_forecast_10d = garch['forecast_10d'] if garch is not None else None
# The counts of days fired cover the last CHECK_DAYS trading days with a price up to the last one; a check
# whose value is missing on some of them (no 30-day volatility right after a suspension) counts fewer.
_count_days = ref3y['days'][-CHECK_DAYS:]
_count_from = _count_days[0]
IS_BRENT = commodity['ticker'] == 'BZ=F'
# Brent: on a roll day Yahoo's continuous BZ=F switches to the next contract, so that day's return
# includes the price gap between two contracts. Roll days (common.brent_roll_set: the ICE expiry rule,
# corrected by the roll check of the latest 30-day window, which finds the day Yahoo actually switched) are left
# out of the 1-day and 5-day change checks, both from the 3-year percentiles and from the last 252 days.
brent_rolls = pd.DatetimeIndex([])
if IS_BRENT:
    brent_rolls = common.brent_roll_set(df_analysis['Price'].dropna().index, core['rolls']).union(
        common.brent_roll_set(ref3y['rets'].index, core['rolls']))


# ─── Large changes ───
def n_day_changes(rets, n, skip=()):
    """The n-day change (%) ending on each day: the compounded daily returns of the last n days with a price. A
    change whose n days include a day in `skip` (Brent roll days) is left out."""
    r = rets.dropna()
    out = (np.exp(np.log1p(r).rolling(n).sum()) - 1) * 100
    if len(skip):
        out = out[~(pd.Series(r.index.isin(skip), index=r.index).astype(int).rolling(n).sum() > 0)]
    return out.dropna()


def change_check(changes, latest, count_from, lo_pct=1, hi_pct=99):
    """Where `latest` (a change in %, or None) sits among the window's `changes`: thresholds at the lo_pct and
    hi_pct percentiles, the shares of changes strictly below and above it, whether it is beyond a threshold, and
    the changes beyond them from `count_from` on."""
    lo, hi = np.percentile(changes, [lo_pct, hi_pct])
    recent = changes[changes.index >= count_from]
    out = dict(lo=float(lo), hi=float(hi), latest=latest, n_days=len(recent),
               beyond=recent[(recent < lo) | (recent > hi)], below=None, above=None, fires=None)
    if latest is not None:
        out.update(below=float((changes < latest).mean() * 100), above=float((changes > latest).mean() * 100),
                   fires=bool(latest < lo or latest > hi))
    return out


def rank_words(chk):
    """'the 4th percentile', 'below the 1st percentile', 'the lowest' or 'the highest' for a change_check result."""
    b, a = chk['below'], chk['above']
    if b == 0:
        return "the lowest"
    if a == 0:
        return "the highest"
    if b < 1:
        return "below the 1st percentile"
    if a < 1:
        return "above the 99th percentile"
    n = min(99, max(1, round(b)))
    return f"the {n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')} percentile"


def at_rank(chk):
    """'is at the 4th percentile', 'is below the 1st percentile' or 'is the lowest' for a change_check result."""
    w = rank_words(chk)
    return f"is {w}" if w.startswith(("below", "above", "the lowest", "the highest")) else f"is at {w}"


def near_line(c, share=NEAR_SHARE):
    """True when the latest change of a change_check result is within `share` of the threshold on its side (the 99th
    percentile for a rise, the 1st for a fall), inside or beyond it: +5.02% against +4.74% is 6% beyond."""
    if c is None or c['latest'] is None:
        return False
    thr = c['hi'] if c['latest'] >= 0 else c['lo']
    return thr != 0 and abs(c['latest'] - thr) <= share * abs(thr)


def unusual_sentence(c1, c5, span, subject="", span1="", to_day=""):
    """The one-line answer under the price: is the latest 1-day or 5-day change unusual for the window `span`. A
    change within NEAR_SHARE of its threshold gets "Close to the line" instead of a flat No or Yes. `subject` opens
    the body ("On the euro line (CARB.MI, 26.89 EUR), "); `span1` follows the 1-day change when it covers more than one
    day (common.untraded_words). `to_day` ("18 Dec") names the end date of the changes when the price block above
    shows a later day, so the two pairs of changes on the page each carry their end date."""
    named = [(lbl, c) for lbl, c in (("1-day", c1), ("5-day", c5)) if c is not None and c['latest'] is not None]
    if not named:
        return ""
    fired = [lbl for lbl, c in named if c['fires']]
    near = [lbl for lbl, c in named if near_line(c)]
    if fired and all(lbl in near for lbl in fired):
        verdict = f"Close to the line: the {' and '.join(fired)} change{'s are' if len(fired) == 2 else ' is'} just beyond it."
    elif not fired and near:
        verdict = f"Close to the line: the {' and '.join(near)} change{'s are' if len(near) == 2 else ' is'} just inside it."
    else:
        verdict = ("No." if not fired else "Yes, both." if len(fired) == 2 else f"Yes, the {fired[0]} change.")
    body = subject + ", ".join(f"the {lbl} change{f' to {to_day}' if to_day else ''} ({c['latest']:+.2f}%"
                               + (f", {span1}" if lbl == "1-day" and span1 else "") + f") {at_rank(c)} of {lbl} changes"
                               for lbl, c in named) + f" over {span}."
    # The bands only for a change that fires or is close to the line: the table below gives every band, and a flat
    # "No" does not need them (keeps the lead as short as before the sentences added on 21 Dec 2026).
    bands = ", ".join(f"a {lbl} change below {c['lo']:.2f}% or above {c['hi']:+.2f}%" for lbl, c in named
                      if lbl in fired or lbl in near)
    return (f"**Is this move unusual? {verdict}** {body[0].upper()}{body[1:]} Unusual here means beyond the "
            f"{MOVE_LO_PCT}st or {MOVE_HI_PCT}th percentile" + (f": {bands}." if bands else "."))


def garch_is_flat(g, min_alpha=0.01):
    """True when the fitted GARCH barely reacts to new returns (alpha below min_alpha): its forecast is then close to
    a constant, so a check on it cannot fire."""
    return g is not None and g['params']['alpha[1]'] < min_alpha


def risk_page_events(com):
    """The Risk page's dated events for this commodity's group (views/risk.py: macro_events after its group
    filter), so both pages name a day the same way. {} when the block cannot be read."""
    try:
        src = (Path(common.__file__).parent / "views" / "risk.py").read_text(encoding="utf-8")
        ns = {"commodity": com}
        exec(src[src.index("macro_events = {"):src.index('st.subheader("Price Trends')], ns)
        return {pd.Timestamp(d): label for d, label in ns["macro_events"].items()}
    except Exception:
        return {}


# ─── End of large changes ───
EVENTS = risk_page_events(commodity)
# "750 trading days", or "750 trading days with a 30-day volatility" when some days with a price in the window
# have none (the first days after a suspension).
_ref_days = f"{ref3y['n']} trading days" + (" with a 30-day volatility" if ref3y['rows'] > ref3y['n'] else "")
ref3y_span = _ref_days if _ref_named else "3 years"   # the check window, in words
_ref_span = f"the {ref3y_span} to {pd.Timestamp(ref3y['end']):%d %b %Y}"
# The price header's moves; none for the euro line of carbon, whose own series is judged (EUR_CHECKS).
_hm = {} if EUR_CHECKS else (core.get('header_moves') or {})
_rets_ref = ref3y['rets'] * 100
_ch1 = n_day_changes(ref3y['rets'], 1, brent_rolls)
_ch5 = n_day_changes(ref3y['rets'], 5, brent_rolls)
_same_day = _hm.get('day') is not None and pd.Timestamp(_hm['day']) == pd.Timestamp(ref3y['end'])
# The latest changes are the price header's (the front contract's own moves where the series switched contract),
# so the line reads against the figures right above it. A change that still splices two contracts is not judged.
_last1 = (_hm['ret_1'] if _same_day and not _hm.get('roll_1') else
          None if _same_day or ref3y['rets'].index[-1] in brent_rolls else float(_rets_ref.iloc[-1]))
_last5 = (_hm['ret_5'] if _same_day and not _hm.get('roll_5') else
          None if _same_day or not len(_ch5) or _ch5.index[-1] != ref3y['rets'].index[-1] else float(_ch5.iloc[-1]))
chk1 = change_check(_ch1, _last1, _count_from, MOVE_LO_PCT, MOVE_HI_PCT)
chk5 = change_check(_ch5, _last5, _count_from, MOVE_LO_PCT, MOVE_HI_PCT) if len(_ch5) >= 250 else None


def _vol_on(ticker, day):
    """Yahoo's volume of `ticker` on `day` (None when unknown), from the shared download."""
    v = common.shared_download(ticker, start_date).attrs.get("volume")
    if v is None or pd.Timestamp(day) not in v.index or pd.isna(v.loc[pd.Timestamp(day)]):
        return None
    return float(v.loc[pd.Timestamp(day)])


def covers_words(day):
    """'no trade on 16 Dec, so it covers 15 Dec to 17 Dec' when the 1-day change of the checked series on `day`
    starts from a row without a trade, or (CARB.MI) spans weekdays without a row; '' otherwise and for futures.
    CARB.MI's +5.02% on 17 Dec 2026 covers 16 and 17 Dec (audit r6/05 C2)."""
    if CHECK_TICKER.endswith("=F"):
        return ""
    p = core['df_analysis']['Price'].dropna()
    p = p[p.index <= pd.Timestamp(day)]
    if not len(p) or p.index[-1] != pd.Timestamp(day):
        return ""
    span = common.untraded_base(p, common.shared_download(CHECK_TICKER, start_date).attrs.get("volume"))
    if span is None and CHECK_TICKER.endswith(".MI"):
        span = common.missing_rows_span(p)
    return common.untraded_words(span, day) if span else ""


_subject = ""
if EUR_CHECKS:
    _eur_px = core['df_analysis']['Price'].dropna()
    _eur_no_trade = _vol_on(CHECK_TICKER, _eur_px.index[-1]) == 0
    _subject = (f"On the euro line ({CHECK_TICKER}, {float(_eur_px.iloc[-1]):.2f} EUR"
                + (", no trade that day either" if _eur_no_trade else "") + "), ")
_span1 = (common.untraded_words(_hm['span_1'], _hm['day'])
          if _same_day and _hm.get('span_1') and not _hm.get('roll_1') else
          "" if _same_day else covers_words(ref3y['rets'].index[-1]))
# The changes judged end on the checks' last day; when the price block shows a later day, both name their end date.
_checks_day = pd.Timestamp(ref3y['end'])
_other_day = _header is not None and pd.Timestamp(_header['day']) != _checks_day
_unusual = unusual_sentence(chk1, chk5, _ref_span, _subject, _span1,
                            to_day=f"{_checks_day:%d %b}" if _other_day else "")
# A dated event of the Risk page's list in the 5 days judged: the only "why" the page states as fact.
_ev5 = [(d, EVENTS[d]) for d in ref3y['rets'].index[-5:].normalize() if d in EVENTS]
_why = f" Dated event in these 5 days, {_ev5[-1][0]:%d %b}: {_ev5[-1][1]}." if _ev5 else ""
# The judged changes are of another day than the price block when the checks stop at the last settlement.
_judged_day = ("" if _same_day or not _unusual or not _other_day
               else f" {_checks_day:%d %b} is the last day the statistics use.")


def inside_sentence(ch1, c1, c5, days):
    """One sentence for each earlier day of the 5 days judged (`days`, the 5 return days) whose own 1-day change is
    beyond the 1-day band, so the week's main move is named in the answer (CARB.MI's +5.02% on 17 Dec 2026 inside
    the 5 days to 21 Dec, audit r6/05 C1). '' when there is none or the 5-day change is not judged."""
    if c1 is None or c5 is None or c5['latest'] is None:
        return ""
    out = ""
    for d in days[:-1]:
        if d not in ch1.index:
            continue
        v = float(ch1.loc[d])
        if c1['lo'] <= v <= c1['hi']:
            continue
        cov = covers_words(d)
        out += (f" {d:%d %b}, inside these 5 days, {'rose' if v > 0 else 'fell'} {abs(v):.2f}%, beyond the "
                f"{MOVE_HI_PCT if v > 0 else MOVE_LO_PCT}{'th' if v > 0 else 'st'} percentile of 1-day changes "
                f"({c1['hi'] if v > 0 else c1['lo']:+.2f}%)" + (f"; {cov}" if cov else "") + ".")
    return out


_inside = inside_sentence(_ch1, chk1, chk5, ref3y['rets'].index[-5:]) if _unusual else ""
_price_lead = ""
if _header is not None:
    _tk = commodity['ticker']
    # The unit and decimals of the price block (common.show_price_header).
    _u = (commodity['unit'] if _tk in common.CURVE_ROOTS or _tk in common.SETTLED_ONLY
          else "EUR" if _tk.endswith(".MI") else "USD")
    # A USD carbon price without a trade that day says so before the answer (audits r/10, r/16, r/17).
    _no_trade = (", no trade that day" if _tk in ("CARB.L", "CARB.MI") and _vol_on(_tk, _header['day']) == 0 else "")
    # A session not yet closed is named as the header tile names it (common.price_kind: "Latest price").
    _live = (", latest price" if common.price_kind(_tk, end_date, _header['day']) == "Latest price" else "")
    _price_lead = (f"{selected_commodity}: {_header['last']:.{common.PRICE_DECIMALS.get(_tk, 2)}f} {_u} "
                   f"({pd.Timestamp(_header['day']):%d %b}{_live}{_no_trade}).")


def _pct(a, b):
    return common.pct_change_defined(float(a), float(b))


def base_day_sentence(price, ret5):
    """When the base day of the 5-day change itself moved more than BASE_MOVE %, one sentence with the change from the
    day before it (audits r/13, r/16): Brent's +6.19% to 18 Dec started from 11 Dec, a day that fell 6.00%, and was
    -0.17% against 10 Dec. '' otherwise."""
    p = pd.Series(price, dtype=float).dropna()
    if ret5 is None or len(p) < 7:
        return ""
    b, prev, last = p.index[-6], p.index[-7], p.index[-1]
    rb, vs = _pct(p[b], p[prev]), _pct(p[last], p[prev])
    if rb is None or vs is None or abs(rb) <= BASE_MOVE:
        return ""
    moved = f"{'fell' if rb < 0 else 'rose'} {abs(rb):.2f}%"
    if rb * ret5 < 0 and abs(vs) < abs(ret5) / 2:
        return (f" The 5-day {'rise' if ret5 > 0 else 'fall'} starts from {b:%d %b}, a day that {moved}, so it is "
                f"mostly {'a recovery' if ret5 > 0 else 'a give-back'}: against {prev:%d %b} the price is {vs:+.2f}%.")
    return f" The 5-day change starts from {b:%d %b}, a day that {moved}; against {prev:%d %b} the price is {vs:+.2f}%."


def close_on_or_before(series, day):
    """(date, close) of the last close of `series` on or before `day`, or None."""
    s_ = pd.Series(series, dtype=float).dropna()
    s_ = s_[s_.index <= pd.Timestamp(day)]
    return (s_.index[-1], float(s_.iloc[-1])) if len(s_) else None


def same_window_change(ticker, b, last):
    """(% change, last date used) of `ticker` over the page's 5 days, from its close on `b` to its last close on or
    before `last`: for a curve future the front contract's own closes by the exchange rule on `last` (one contract,
    no roll gap), otherwise its closes. None when it has no close on `b`."""
    try:
        hc = common.header_contract(ticker, start_date, last)
        ser = hc['own'] if hc is not None and len(hc['own']) else common.load_close(ticker, start_date, last)
    except Exception:
        return None
    a, z = close_on_or_before(ser, b), close_on_or_before(ser, last)
    if a is None or z is None or a[0] != pd.Timestamp(b) or z[0] <= a[0]:
        return None
    ch = _pct(z[1], a[1])
    return None if ch is None else (ch, z[0])


def why_sentence(tk, price, ret5):
    """One sentence of what moved over the same 5 days, from prices the page already loads (audits r/06, r/09, r/16,
    r/29): TTF against Brent and carbon (did gas move with oil or on its own), diesel split into Brent and the crack
    spread in $/barrel, Brent and WTI with the same-month Brent minus WTI spread. '' when a figure is missing."""
    p = pd.Series(price, dtype=float).dropna()
    if ret5 is None or len(p) < 6:
        return ""
    b, last = p.index[-6], p.index[-1]
    if tk == "TTF=F":
        bz = same_window_change("BZ=F", b, last)
        cb = same_window_change(common.eur_line(CARBON_TICKER), b, last)
        if bz is None:
            return ""
        _to = lambda x: f" to {x[1]:%d %b}" if x[1] != last else ""
        out = f" Same 5 days: Brent {bz[0]:+.2f}%{_to(bz)}" + (
            f", {ctx.carbon['short']} {cb[0]:+.2f}%{_to(cb)}" if cb else "")
        if abs(ret5) >= 1:
            _with = bz[0] * ret5 > 0 and abs(bz[0]) >= abs(ret5) / 2
            out += f", so gas moved {'with oil' if _with else 'on its own'}"
        return out + "."
    if tk == "HO=F":
        try:
            ho, _ = common.on_rule_front(common.load_close("HO=F", start_date, last),
                                         common.shared_download("HO=F", start_date), "HO=F")
            bz, _ = common.on_rule_front(common.load_close("BZ=F", start_date, last),
                                         common.shared_download("BZ=F", start_date), "BZ=F")
        except Exception:
            return ""
        cr = common.crack_spread(ho, bz)
        if b not in cr.index or last not in cr.index:
            return ""
        # A leg's last trading day or roll day inside the 5 days would put a contract gap into the split.
        _win = cr.index[(cr.index > b) & (cr.index <= last)]
        if len(common.crack_roll_days(_win)):
            return ""
        d_ho = (ho[last] - ho[b]) * common.GALLONS_PER_BARREL
        return (f" In $/barrel, diesel moved {d_ho:+.2f} over these 5 days: Brent {bz[last] - bz[b]:+.2f}, the diesel crack "
                f"spread {cr[last] - cr[b]:+.2f} (now {cr[last]:.2f}).")
    if tk in ("BZ=F", "CL=F"):
        d = common.front_by_rule("BZ", last)
        if d is None:
            return ""
        bs, ws = common.contract_symbol("BZ", d), common.contract_symbol("CL", d)
        try:
            bb, wb = common.shared_download("BZ=F", start_date), common.shared_download("CL=F", start_date)
            sp = [float(bb.at[t, bs]) - float(wb.at[t, ws]) for t in (b, last)]
        except Exception:
            return ""
        if any(pd.isna(x) for x in sp):
            return ""
        return f" Brent minus WTI, both {pd.Timestamp(d):%b-%y}: {sp[1]:.2f} $/barrel, against {sp[0]:.2f} on {b:%d %b}."
    return ""


# The series the 5-day change judged is of: the price header's (a front contract's own closes where used), or the
# checked series itself (carbon's euro line, or when the checks stop before the header's day).
_judged_px = (_hm['price'] if _same_day and 'price' in _hm else core['df_analysis']['Price'].dropna())
_base = base_day_sentence(_judged_px, chk5['latest'] if chk5 is not None else None) if _unusual else ""
# The same 5 days as judged (Brent on 21 Dec 2026: the header showed the live row, the checks the 5 days to 18 Dec).
_why5 = (why_sentence(commodity['ticker'], _judged_px, chk5['latest'] if chk5 is not None else None)
         if _unusual and not _past_end else "")
# "To watch": a dated, sourced line that does not depend on the news feed (common.WATCH). For TTF, WTI and diesel it
# also holds the one fundamental figure the page has (EU gas storage, EIA crude and distillate stocks).
# Not shown for an end date in the past: the line is checked today, so it would sit next to older prices.
_watch = "" if _past_end else common.watch_line(commodity['ticker'])
with conclusion_box:
    # One bold lead: the price, then the question and its answer ("**...: 71.69 €/MWh (18 Dec). Is this move
    # unusual? No.** The 1-day change ...").
    if _unusual:
        st.markdown((f"**{_price_lead} {_unusual[2:]}" if _price_lead else _unusual) + _judged_day + _inside + _base
                    + _why5 + _why)
    elif _price_lead:
        st.markdown(f"**{_price_lead}**" + _why5 + _why)
    if _watch:
        st.markdown(_watch.replace("To watch", "**To watch**", 1).replace("$", "\\$"))

# ─── Escaping headline text ───
# Headlines are scraped text. Two dollar signs in one headline ("erase $1 trillion ... to $110")
# are read as a math formula by both matplotlib and st.markdown, so "$" is escaped before display.
def md_text(s):
    """Headline text safe for st.markdown: "$" shown literally, no stray link brackets."""
    return (str(s).replace("\\", "\\\\").replace("$", "\\$")
            .replace("[", "\\[").replace("]", "\\]"))


# ─── Headline relevance ───
def _word_pattern(words, flags=re.IGNORECASE):
    """Whole-word match for any of `words`, allowing a plural ending ("emission" to "emissions").
    Substring matching would let "ETS" match "markets" and "oil" match "turmoil"."""
    alt = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z])(?:{alt})(?:s|es)?(?![A-Za-z])", flags)


# A headline about the United States with no link to Europe (or to the global market) is
# dropped: US federal/state policy, pump prices, US production and inventory data.
_US = [_word_pattern(["US", "U.S.", "USA"], flags=0),
       _word_pattern(["America", "American", "Trump", "Biden", "White House", "Congress", "Senate",
                      "Republican", "Democrat", "EPA", "Interior Department", "Energy Department",
                      "Energy Secretary", "federal", "EIA", "Strategic Petroleum Reserve", "shale",
                      "Permian", "gasoline", "at the pump", "governor", "Texas", "California", "Alaska",
                      "Louisiana", "New York", "Pennsylvania", "North Dakota", "New Mexico", "Oklahoma",
                      "Colorado", "Gulf of Mexico", "Wall Street"])]
_EUROPE_OR_GLOBAL = _word_pattern([
    "Europe", "European", "EU", "Brussels", "eurozone", "euro area", "UK", "Britain", "British",
    "Germany", "German", "France", "French", "Italy", "Italian", "Spain", "Spanish", "Netherlands",
    "Dutch", "Norway", "Norwegian", "Poland", "Polish", "Austria", "Belgium", "Russia", "Russian",
    "Ukraine", "TTF", "ETS", "Nord Stream", "North Sea", "Brent", "OPEC", "Hormuz", "Suez",
    "Red Sea", "global", "world", "Iran", "Iranian", "Persian Gulf", "Middle East", "Saudi", "Qatar"])
# US LNG exports are Europe's largest source of LNG, so they are kept even without "Europe".
_LNG_EXPORT = (_word_pattern(["LNG"]),
               _word_pattern(["export", "exporter", "cargo", "cargoe", "shipment", "terminal"]))


def is_us_domestic(headline):
    if not any(p.search(headline) for p in _US):
        return False
    if _EUROPE_OR_GLOBAL.search(headline):
        return False
    return not all(p.search(headline) for p in _LNG_EXPORT)


# Gas (TTF): "gas" alone is not enough, because in American English it also means petrol
# ("gas prices" at the pump). A TTF headline needs an explicit natural-gas term, or the word
# "gas" together with a European place or market name.
_GAS_EXPLICIT = _word_pattern([
    "natural gas", "nat-gas", "natgas", "LNG", "TTF", "NBP", "gas storage", "gas reserve",
    "gas inventory", "gas inventories", "gas stock", "gas supply", "gas supplies", "gas shortage",
    "gas production", "gas output", "gas field", "gas pipeline",
    "gas flow", "gas market", "gas import", "gas export", "gas demand", "gas transit", "gas hub",
    "regasification", "Gazprom", "Equinor", "Nord Stream", "Groningen"])
_GAS_WORD = _word_pattern(["gas"])
_EUROPE_GEO = _word_pattern([
    "Europe", "European", "EU", "Brussels", "eurozone", "euro area", "UK", "Britain", "British",
    "Germany", "German", "France", "French", "Italy", "Italian", "Spain", "Spanish", "Netherlands",
    "Dutch", "Norway", "Norwegian", "Poland", "Polish", "Austria", "Austrian", "Belgium", "Belgian",
    "Ukraine", "Ukrainian", "Russia", "Russian", "Moscow", "Kremlin", "North Sea"])

# The TTF list itself (not the per-country lists, which already need the country) also needs a European subject in
# the headline: a European place, or a name that only belongs to the European gas market. GDELT's search matches
# the European words anywhere in the article, so without this the list fills with LNG stories from Canada or Asia.
# Qatar is Europe's second LNG supplier after the US, and its outages moved TTF most in 2026 (Qatar halted LNG on
# 2 Mar 2026), so Qatar and Hormuz count as European gas names (17 Dec 2026 audit: "Qatar Restarts All Undamaged LNG
# Production Units" and "Second Qatari LNG Tanker Attacked in a Week" were dropped).
_EUROPE_GAS = _word_pattern(["TTF", "NBP", "Gazprom", "Equinor", "Nord Stream", "Groningen", "Qatar", "Qatari",
                             "QatarEnergy", "Hormuz"])


def is_european_gas(headline):
    return bool(_EUROPE_GEO.search(headline) or _EUROPE_GAS.search(headline))


# The carbon list needs the same test (1 Jan 2027): "carbon price" and "carbon market" are also used for China, Canada
# or Australia. Kept: a European place, or a name that only belongs to the EU carbon market. A bare "ETS" ("ETS
# reform vote postponed") is kept too, unless the headline names another country that has its own trading system.
_EUROPE_CARBON = _word_pattern(["EU ETS", "ETS1", "ETS2", "EUA", "CBAM", "carbon border", "market stability reserve"])
_ETS_WORD = _word_pattern(["ETS"], flags=0)
_OTHER_ETS = _word_pattern([
    "China", "Chinese", "Korea", "Korean", "Japan", "Japanese", "Canada", "Canadian", "Quebec", "Ontario",
    "Australia", "Australian", "New Zealand", "NZ", "India", "Indian", "Indonesia", "Indonesian", "Vietnam",
    "Vietnamese", "Brazil", "Brazilian", "Mexico", "Mexican", "Turkey", "Turkish", "Turkiye", "Kazakhstan",
    "California", "Washington", "RGGI"])


def is_european_carbon(headline):
    return bool(_EUROPE_GEO.search(headline) or _EUROPE_CARBON.search(headline)
                or (_ETS_WORD.search(headline) and not _OTHER_ETS.search(headline)))


# US retail fuel stories: "gas prices" meaning petrol at the pump. Dropped for every commodity.
_GAS_PRICES = _word_pattern(["gas price", "gasoline price"])
_RETAIL_STRONG = _word_pattern(["gallon", "AAA", "GasBuddy", "motorist", "Energy Secretary", "Wright"])
_RETAIL_WEAK = _word_pattern(["gasoline", "pump", "at the pump"])

# Pages that are not news: exchange product pages ("Brent Last Day Financial Overview" from CME,
# TradingView "Trade Ideas" pages) and bare report titles ("Oil Market Report - October 2026").
_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December"
           "|Q[1-4]")
_NON_NEWS = [
    re.compile(r"\b(?:Financial Overview|Contract Specs?|Contract Specifications|Trade Ideas)\b", re.I),
    re.compile(r"(?:Quotes|Margins|Settlements|Volume (?:&|and) Open Interest)\s*$", re.I),
    re.compile(r"^[^.!?]{0,60}\b(?:Report|Outlook|Review|Bulletin|Monitor|Factsheet|Fact Sheet)"
               r"\s*[-:|,\u2013\u2014]\s*(?:" + _MONTHS + r")\s*[-\u2013]?\s*\d{4}\s*$", re.I),
]


def is_non_news(headline):
    return any(p.search(headline) for p in _NON_NEWS)


# Sports stories that pass a keyword because a person or club shares its name ("Yankees sign LHP Brent Suter",
# 24 Nov 2026, in the Brent list).
_SPORTS = re.compile(r"(?<![A-Za-z])(?:LHP|RHP|pitcher|bullpen|Yankees|Red Sox|Dodgers|Mets|Cubs|NFL|NBA|NHL|MLB|"
                     r"quarterback|touchdown|playoffs?|Premier League|Champions League|striker|midfielder|"
                     r"goalkeeper|transfer window|free agent)(?![A-Za-z])", re.IGNORECASE)


def is_sports(headline):
    return bool(_SPORTS.search(headline))


# Share tips and stock picks: the tone of "3 European Gas Stocks Investors Should Watch" is about equities,
# not about the commodity. A headline about shares rising or falling is a company story too. "Gas stocks",
# "crude stocks" and "oil stocks" also mean inventories ("European gas stocks are falling faster than expected"),
# so a headline with "stocks" is a stock pick only when it has a recommendation signal ("stocks for", "dividend",
# "to buy", "to watch", "top 5 ... stocks", "10 best ... stocks") and no storage signal (storage, inventories,
# injection, withdrawal, full, bcm, TWh, draw, build). A tip phrase ("stocks to watch", "investors should") and
# shares rising or falling are dropped in any case.
_SHARE_MOVE = ("rise|rises|rose|fall|falls|fell|jump|jumps|jumped|slide|slides|slid|drop|drops|dropped"
               "|surge|surges|surged|climb|climbs|climbed|tumble|tumbles|tumbled|gain|gains|gained"
               "|sink|sinks|sank|soar|soars|soared|slump|slumps|slumped|plunge|plunges|plunged")
_STOCK_TIP = [
    re.compile(r"\b(?:stocks?|shares?|equities)\s+to\s+(?:watch|buy|own|consider|sell)\b", re.I),
    re.compile(r"\binvestors?\s+should\b", re.I),
    re.compile(r"\bshares\s+(?:" + _SHARE_MOVE + r")\b", re.I),
]
_STOCKS_WORD = re.compile(r"\b(?:stocks|shares|equities)\b", re.I)
_PICK_SIGNAL = [
    re.compile(r"\bstocks\s+for\b", re.I),
    re.compile(r"\bdividends?\b", re.I),
    re.compile(r"\bto\s+(?:buy|watch)\b", re.I),
    # "Top 5 Gas Stocks", "Top 10 oil stocks": at most two words between the number and "stocks", so
    # "Top 3 reasons European gas stocks are falling" is not a list of shares.
    re.compile(r"\btop\s+(?:\d+|three|four|five|ten)\s+(?:[A-Za-z-]+\s+){0,2}stocks\b", re.I),
    # "5 dividend stocks", "10 best energy stocks", "top energy stocks": a number, top, best, cheap or dividend
    # before the word, "gas", "crude" or "oil" not directly before it.
    re.compile(r"\b(?:\d+|three|four|five|top|best|cheap|dividend)\s+(?:[A-Za-z-]+\s+){0,3}"
               r"(?<!\bgas )(?<!\bcrude )(?<!\boil )stocks\b", re.I),
]
_STORAGE_SIGNAL = re.compile(r"(?<![A-Za-z])(?:storage|inventory|inventories|injections?|withdrawals?|full|bcm|TWh"
                             r"|draws?|builds?)(?![A-Za-z])", re.I)
# Metal-warehouse words count as a storage signal only in a headline about copper ("LME copper stocks fall"), so the
# rule for the other commodities is unchanged.
_METAL_STORAGE = re.compile(r"(?<![A-Za-z])(?:LME|COMEX|SHFE|warehouses?|tonnes)(?![A-Za-z])", re.I)
_COPPER_WORD = re.compile(r"(?<![A-Za-z])copper(?![A-Za-z])", re.I)


def _storage(headline):
    return bool(_STORAGE_SIGNAL.search(headline)
                or (_COPPER_WORD.search(headline) and _METAL_STORAGE.search(headline)))


# Equity-market stories that mention oil in passing ("Sharp drops for AI stocks overwhelm markets worldwide as oil
# prices jump", "Sensex, Nifty extend losses as crude surges"), and fund or index stories ("Defiance Oil Enhanced
# Options Income ETF to go ex-dividend"): the subject is a stock market or a fund, not the commodity.
_EQUITY_MARKET = re.compile(r"\b(?:Wall Street|Nasdaq|S&P 500|Dow Jones|Big Tech|stock markets?|equity markets?"
                            r"|Sensex|Nifty|FTSE|DAX|CAC 40|Hang Seng|Nikkei|bullion"
                            r"|(?:AI|tech|bank|chip) stocks)\b", re.I)
_FUND = re.compile(r"\b(?:ETFs?|ex-dividend|dividend yield|options income"
                            # Crypto, single-share technicals and equity flows ("With oil prices rising, Bitcoin ...",
                            # "UKOG share price crosses above fifty day moving average", "FPIs withdraw Rs 48,056 cr
                            # from equities", "Fed policy, Q2 earnings, crude oil prices among key market triggers").
                            r"|bitcoin|crypto(?:currency|currencies)?|share price|moving average|equities"
                            r"|FPIs?|foreign portfolio investors?|market triggers)\b", re.I)


# Index and equity moves ("European stocks edge lower as oil prices rise", "Indian markets snap a 1-week rally"):
# the subject is the stock market. "gas stocks", "crude stocks" and "oil stocks" mean inventories, so a move right
# after one of those words, or any storage signal in the headline, does not count.
_EQUITY_MOVE = re.compile(r"(?<!\bgas )(?<!\bcrude )(?<!\boil )(?<!\bdistillate )(?<!\bdiesel )(?<!\bgasoil )"
                          r"\b(?:stocks|equities|markets)\s+"
                          r"(?:" + _SHARE_MOVE + r"|edge|edges|edged|snap|snaps|snapped|extend|extends|extended"
                          r"|close|closes|closed|open|opens|opened|rally|rallies|rallied)\b", re.I)


# A headline that opens with the commodity is about the commodity, even when it names the stock market as the reason
# ("Copper Rebounds as Tech Stocks Rally", Trading Economics, 17 Dec 2026). "Copper stocks rally" (miners' shares)
# does not open with the commodity as its subject.
_COMMODITY_LEAD = re.compile(r"^(?:copper|oil|crude|Brent|WTI|natural gas|gas|LNG|TTF|diesel|heating oil|gasoil|ULSD"
                             r"|carbon|EUAs?)\b(?!\s+(?:stocks|shares|equities|miners|mining))", re.I)


def is_stock_tip(headline):
    if any(p.search(headline) for p in _STOCK_TIP) or _FUND.search(headline):
        return True
    if _COMMODITY_LEAD.search(headline):
        return bool(_STOCKS_WORD.search(headline) and any(p.search(headline) for p in _PICK_SIGNAL)
                    and not _storage(headline))
    if _EQUITY_MARKET.search(headline) or (_EQUITY_MOVE.search(headline) and not _storage(headline)):
        return True
    return bool(_STOCKS_WORD.search(headline) and any(p.search(headline) for p in _PICK_SIGNAL)
                and not _storage(headline))


def is_us_retail_fuel(headline):
    """"Gas prices" with a US pump-price marker. "Gasoline" or "pump" alone does not count when
    the headline is about Europe ("gas prices, but also gasoline and diesel ... across the EU")."""
    if not _GAS_PRICES.search(headline):
        return False
    if _RETAIL_STRONG.search(headline):
        return True
    return bool(_RETAIL_WEAK.search(headline)) and not _EUROPE_GEO.search(headline)


def is_gas_headline(headline):
    return bool(_GAS_EXPLICIT.search(headline)
                or (_GAS_WORD.search(headline) and _EUROPE_GEO.search(headline)))


# Stories that share a commodity word but are not about the market (16 Dec 2026 audit: a palm-oil company's profit
# and the OPEC Fund's lending on the Brent list, copper and diesel thefts, a fuel cartel fine).
_OFF_MARKET = re.compile(r"(?<![A-Za-z])(?:palm oil|olive oil|cooking oil|edible oil|vegetable oil|essential oils?"
                         r"|OPEC Fund)(?![A-Za-z])", re.I)
_CRIME = re.compile(r"(?<![A-Za-z])(?:theft|thefts|thieves|stolen|stealing|cartel|smuggl\w*)(?![A-Za-z])", re.I)
# A theft or smuggling story is market news when it is about crude, tankers, sanctions, a force majeure or an
# exchange (Nigerian crude theft, sanctioned Iranian oil smuggled by tanker, metal stolen from an LME warehouse).
_MARKET_WORD = re.compile(r"(?<![A-Za-z])(?:crude|barrels?|bpd|exports?|LME|COMEX|warehouses?|supply|output"
                          r"|tankers?|sanction\w*|force majeure)(?![A-Za-z])", re.I)
# Media call OPEC "the oil cartel" ("Oil cartel OPEC+ holds policy steady"): that cartel is the market.
_OPEC_CARTEL = re.compile(r"(?<![A-Za-z])(?:OPEC|oil cartel)", re.I)
# Retail pump prices abroad ("Govt cuts petrol price by Rs5; diesel by Rs4 per litre", 16 Dec 2026).
_RETAIL_LITRE = re.compile(r"(?<![A-Za-z])(?:per lit(?:re|er)|petrol prices?)(?![A-Za-z])", re.I)
# "shale" alone is also a rock ("... Thick Alum Shale", a Swedish uranium drilling release, 16 Dec 2026): it counts as
# a commodity keyword only next to an oil word.
_SHALE = re.compile(r"(?<![A-Za-z])shale(?![A-Za-z])", re.I)
_SHALE_OIL = re.compile(r"(?<![A-Za-z])(?:oil|crude|output|rigs?|production|producers?|drillers?|patch|barrels?|bpd)"
                        r"(?![A-Za-z])", re.I)


def drop_reason(headline, keyword_re, gas=False, keep_us=False):
    """Why a headline is not used ("" if it is kept). The same rules for every feed. `keep_us` (WTI) keeps
    US-domestic stories: WTI is a NYMEX contract, so US inventory and production news bears on it."""
    if is_non_news(headline):
        return "not a news story (product or report-title page)"
    if is_sports(headline):
        return "sports story"
    if is_us_retail_fuel(headline):
        return "US retail fuel prices"
    if is_stock_tip(headline):
        return "share tip or stock story"
    if _RETAIL_LITRE.search(headline):
        return "retail fuel prices"
    _crime = _CRIME.search(headline)
    if _OFF_MARKET.search(headline) or (_crime and not _MARKET_WORD.search(headline)
                                        and not (_crime.group(0).lower() == "cartel" and _OPEC_CARTEL.search(headline))):
        return "not about the market (another oil, the OPEC Fund, a theft or a cartel)"
    if gas:
        if not is_gas_headline(headline):
            return "no explicit natural-gas term"
    elif not keyword_re.search(headline if _SHALE_OIL.search(headline) else _SHALE.sub(" ", headline)):
        return "no commodity keyword"
    if not keep_us and is_us_domestic(headline):
        return "US-domestic, no link to Europe"
    return ""


def is_relevant(headline, keyword_re, gas=False, keep_us=False):
    """Keep a headline only if drop_reason finds nothing against it."""
    return drop_reason(headline, keyword_re, gas, keep_us) == ""


# A headline about the market names a price, a traded quantity, trade flows or a market actor. The list is shown only
# when at least NEWS_MIN_MARKET kept headlines are (17 Dec 2026 audit: of diesel's 5 kept headlines one was about the
# market; copper kept a technical-analysis column and a mine press release).
NEWS_MIN_MARKET = 3
_MARKET_TERMS = _word_pattern([
    "price", "futures", "market", "benchmark", "crude", "barrel", "bpd", "OPEC", "inventory", "inventories",
    "stockpile", "storage", "stock", "export", "import", "supply", "supplies", "demand", "output", "production",
    "refinery", "refineries", "refining", "tanker", "cargo", "cargoe", "sanction", "tariff", "glut", "surplus",
    "shortage", "deficit", "rally", "slump", "auction", "allowance", "force majeure"])


def about_market(headline):
    return bool(_MARKET_TERMS.search(headline))


def usable_list(rows):
    """True when at least NEWS_MIN_MARKET of the kept headlines are about the market."""
    return sum(about_market(a["title"]) for a in rows) >= NEWS_MIN_MARKET


# With an end date in the past, every headline on the page is still today's: said once, under each news heading.
NEWS_DATE_NOTE = (f"Headlines are today's ({common.berlin_today():%d %b %Y}), not as of {end_date:%d %b %Y}."
                  if _past_end else "")


def news_date_note():
    if NEWS_DATE_NOTE:
        common.fold_caption(NEWS_DATE_NOTE)


commodity_kw_re = _word_pattern(commodity['keywords'])
IS_GAS = commodity['ticker'] == 'TTF=F'
KEEP_US = bool(commodity.get('keep_us'))   # US contracts (WTI, diesel, copper): US-domestic stories are kept


def dedup_key(text):
    """Headline reduced to lower-case words, so the same story from two searches or sites counts once. A label before
    a colon is left out when at least five words follow it, so "B.C. Election Analysis: Questions raised about ..."
    and "B.C. Election: Questions raised about ..." (one story, two sites) count once."""
    for mark in (": ", " | "):   # "Arab News | Oil prices near ..." and "Oil prices near ..." are one story
        head, sep, tail = text.rpartition(mark)
        if sep and len(tail.split()) >= 5:
            text = tail
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


# GDELT asks for a citation and a link wherever its data are used (news_data.py).
GDELT_NOTE = ("Source: the GDELT Project (https://www.gdeltproject.org/), English-language sources; the time is "
              "when GDELT first saw the article (Berlin time).")


@st.cache_data(ttl=7200, show_spinner="Fetching headlines from GDELT...")
def gdelt_articles(query, days):
    """news_data.fetch, cached for 2 hours. A NewsError is not cached here; news_data remembers it for 10 minutes."""
    return news_data.fetch(query, days)


def gdelt_try(query, days):
    """(articles, "", "") on a fresh answer. When GDELT gives nothing back this time: the last answer it gave for
    the same search (kept in memory and on disk by news_data), if under 24 hours old, as (articles, "", a note saying
    so), else ([], the reason in words, "")."""
    try:
        return gdelt_articles(query, days), "", ""
    except news_data.NewsError as e:
        prev = news_data.last_good(query, days)
        if prev is None:
            return [], str(e), ""
        fetched_at, arts = prev
        return arts, "", f"{e} just now; these are the headlines it returned at {_berlin(fetched_at):%d %b %H:%M} Berlin time."


def _berlin(t):
    """A GDELT time (UTC) in Berlin time, the page's one time zone."""
    t = pd.Timestamp(t)
    return (t if t.tzinfo else t.tz_localize("UTC")).tz_convert("Europe/Berlin")


def headline_list_md(rows):
    """A markdown list: the headline linked to the article, then the site and the time GDELT saw it."""
    out = []
    for a in rows:
        url = a['url'].replace('(', '%28').replace(')', '%29').replace(' ', '%20')
        head = f"[{md_text(a['title'])}]({url})" if url.startswith('http') else md_text(a['title'])
        out.append(f"- {head} · *{md_text(a['domain'])}, {_berlin(a['seen']):%d %b %H:%M} Berlin time*")
    return "\n".join(out)


# ─── Section 2: Statistical checks ───
_asof = df_analysis.index[-1]
# Every threshold, percentile, count of days fired and the GARCH reference come from ref3y: the 3 years up to
# the end date, from compute_core's download (no second download, nothing after the end date).
ref = ref3y
_ref_end = pd.Timestamp(ref['end'])
_count_span = f"the {len(_count_days)} trading days from {_count_from:%d %b %Y} to {_ref_end:%d %b %Y}"
# The end date falls inside a stale run (CARB.L to 30 Jun 2021): the checks stop at the last price before it.
_stale_after = [(a, b) for a, b in common.stale_periods(CHECK_TICKER, start_date, end_date)
                if pd.Timestamp(a) > _asof]
_stale_stop = (f" {CHECK_TICKER} prices from {_stale_after[0][0]:%d %b %Y} are excluded as stale, so the checks "
               f"stop at {_asof:%d %b %Y}." if _stale_after else "")
st.subheader("Statistical Checks")
# One visible sentence with the answer (and a box for each check that fires); the table, earlier large moves and
# the method are in the expander below it.
checks_summary_box = st.container()
checks_detail = st.expander("All checks: table, earlier large moves, method")

# The same volatility statement as the Risk page (common.vol_summary): references that do not roll with the
# market, next to the 3-year checks below.
_vs = common.vol_summary(core, name=check_name, with_roll=True, past_end=_past_end)
with checks_detail:
    st.markdown(f"**{_vs['headline']}**" + (f"  \n{_vs['headline2']}" if _vs['headline2'] else ""))
    # The roll days the heading points to, in one line (common.roll_line), shown as on the Risk page: only when the
    # roll moves the 30-day volatility by more than one point (TTF on 18 Dec 2026 read "72% against 72%", audit r/23)
    # or when its adjusted figure is missing. Otherwise the roll sentence is in the method note below.
    _roll_line = common.roll_line(CHECK_TICKER, core.get('rolls'))
    _adj_v = (core.get('rolls') or {}).get('adjusted_vol')
    if _roll_line and (_adj_v is None or latest_vol is None
                       or abs(float(_adj_v) - float(latest_vol)) * common.ANNUAL > 1):
        common.fold_caption(_roll_line)


def garch_10d_path(g):
    """The 10-day-ahead GARCH volatility forecast as it stood at the end of each day, from the
    fitted parameters: sigma2(t+10) = omega * (1 + p + ... + p^8) + p^9 * sigma2(t+1), p = alpha + beta.
    sigma(t+1) is the model's conditional volatility for the next day; for the last day it is
    the one-day-ahead forecast. The last value equals the page's forecast."""
    p = g['params']
    pers = p['alpha[1]'] + p['beta[1]']
    nxt = g['conditional_volatility'].shift(-1) ** 2
    nxt.iloc[-1] = float(g['forecast_vol'][0]) ** 2
    const = p['omega'] * sum(pers ** i for i in range(9))
    return np.sqrt(const + pers ** 9 * nxt)


def stale_text(runs):
    """'CARB.L prices from 11 Jun 2020 to 31 Aug 2021' for the stale runs inside a window (from the data)."""
    out = []
    for ticker in dict.fromkeys(t for t, _, _ in runs):
        own = [(a, b) for t, a, b in runs if t == ticker]
        if len(own) <= 3:
            out.append(f"{ticker} prices " + " and ".join(f"from {a:%d %b %Y} to {b:%d %b %Y}" for a, b in own))
        else:
            a, b = max(own, key=lambda x: (x[1] - x[0], x[1]))
            out.append(f"{ticker} prices in {len(own)} stale runs, the longest from {a:%d %b %Y} to {b:%d %b %Y},")
    return " and ".join(out)


def long_window_note(runs):
    """Bracket for a window that spans more than 3 years: which prices were left out."""
    if not runs:
        return " (more than 3 years: days without a price are not counted)"
    return f" ({stale_text(runs)} are excluded as stale)"


if ref['fallback']:
    ref_source = (f"the selected date range, {ref['start']:%d %b %Y} to {_ref_end:%d %b %Y}, {ref['n']} trading "
                  "days (fewer than 250 trading days of history up to the end date)")
    ref_name = "the selected range"
elif ref['short']:
    # Fewer than 750 values up to the end date: the window is what the data has, named by its days and dates.
    ref_source = (f"the {_ref_days} available, {ref['start']:%d %b %Y} to {_ref_end:%d %b %Y}"
                  + (long_window_note(ref['stale']) if ref['long'] else ""))
    ref_name = ref_source
elif ref['long']:
    ref_source = (f"{ref['start']:%d %b %Y} to {_ref_end:%d %b %Y}, {_ref_days}"
                  + long_window_note(ref['stale']))
    ref_name = f"the {_ref_days} from {ref['start']:%d %b %Y} to {_ref_end:%d %b %Y}" \
               + long_window_note(ref['stale'])
else:
    ref_source = (f"{ref['start']:%d %b %Y} to {_ref_end:%d %b %Y}, {_ref_days}: the 3 years up to "
                  "the last day of the selected range")
    ref_name = f"the 3 years to {_ref_end:%d %b %Y}"
# The correlation needs both series, so a gap in the comparison series moves its window too (Brent to
# 30 Jun 2022: from 14 Mar 2018, across CARB.L's suspension; TTF to 30 Jun 2020: 605 values from 09 Jan 2018 to
# 24 Jun 2020, the last day whose 30 rows still hold 20 pairs after CARB.L went stale on 11 Jun). Named separately
# whenever its first day, last day or number of values differs from the volatility window's (three_year_reference's
# corr_own), in one phrase used everywhere. A day with a 30-day correlation need not have both returns itself.
corr_short, corr_name, corr_source = ref_short, ref_name, ""
if ref['corr_own']:
    _cn = len(ref['corr'])
    corr_short = f"{_cn}-day"
    corr_name = (f"the {_cn} days with a 30-day correlation, {ref['corr_start']:%d %b %Y} to "
                 f"{ref['corr_end']:%d %b %Y}"
                 + (long_window_note(ref['corr_stale']) if ref['corr_long'] else ""))
    corr_source = f" The correlation check uses its own window: {corr_name}."


def garch_fit_sentence():
    """The one statement of which returns the GARCH check's model is fitted on, for the caption and the AI input."""
    if garch is None or not len(garch_returns):
        return ""
    a, b, n = garch_returns.index[0], garch_returns.index[-1], len(garch_returns)
    if a.normalize() == pd.Timestamp(ref['start']).normalize() and b.normalize() == _ref_end.normalize():
        out = (f"The GARCH model behind the forecast check is fitted on the {n} daily returns from {a:%d %b %Y} to "
               f"{b:%d %b %Y}, the same window as the {ref_short} average 30-day volatility it is compared with.")
    else:
        out = (f"The GARCH model behind the forecast check is fitted on {n} daily returns ({a:%d %b %Y} to "
               f"{b:%d %b %Y}); its reference, the average 30-day volatility, covers {ref_source}.")
    if ref['long'] and ref['stale']:
        out += (f" The fit runs across the excluded {stale_text(ref['stale']).rstrip(',')}: the returns before and "
                "after the gap are treated as consecutive days.")
    return out


garch_fit_note = garch_fit_sentence()

vol_lo, vol_hi = np.percentile(ref['vol'], [VOL_LO_PCT, VOL_HI_PCT])
# Rounded to 10 decimals on both sides: the latest volatility is computed on two paths (compute_core's window
# and the reference) that can differ by ~1e-14.
vol_pctile = (float((np.round(ref['vol'].values, 10) < round(float(latest_vol), 10)).mean() * 100)
              if latest_vol is not None else None)
vol_last = ref['vol'][ref['vol'].index >= _count_from]
_of = f"of the {len(vol_last)} trading days to {_ref_end:%d %b %Y}"
# The 30-day correlation of the last day with a price (common.rolling_corr, as on the Risk page); None when its
# window holds fewer than 20 days with both returns, and the caption then says why (common.corr_gap_sentence).
corr_now = core['latest_corr']
corr_gap_note = common.corr_gap_sentence(core)
has_corr_ref = len(ref['corr']) >= 250
has_corr = corr_now is not None and has_corr_ref
if has_corr_ref:
    corr_lo, corr_med, corr_hi = np.percentile(ref['corr'], [VOL_LO_PCT, 50, VOL_HI_PCT])
    corr_last = ref['corr'][ref['corr'].index >= _count_from]
if IS_BRENT:
    roll_note = (" Brent roll days are left out of the 1-day and 5-day change checks: the first trading day after "
                 "each NYMEX Brent contract's last trading day (normally the first trading day of the month), or, within "
                 "the last 30 days, the day the roll check found the continuous series switching contract.")
elif commodity['ticker'] in ROLLING_FUTURES:
    roll_note = (" Roll days are not removed for this future: a large change on or just after a front-month expiry "
                 "can be partly the gap between two contracts, and the page says so where it names such a day.")
else:
    roll_note = ""
_ROLL_ROOT = common.CURVE_ROOTS.get(commodity['ticker'], ("",))[0]


def day_words(day, n=1):
    """': <event>' for the Risk page's event on `day` (or, for a 5-day change, within its 5 days), or a note that
    the day is on or just after a front-month expiry (WTI, TTF, diesel), or ''. A 1-day change that covers more
    than one day starts with covers_words."""
    day = pd.Timestamp(day).normalize()
    cov = f" ({covers_words(day)})" if n == 1 and covers_words(day) else ""
    span = ref3y['rets'].index[ref3y['rets'].index <= day][-n:].normalize()
    ev = [(d, EVENTS[d]) for d in span if d in EVENTS]
    if ev:
        return cov + (f": {ev[-1][1]}" if n == 1 else f", including {ev[-1][0]:%d %b}: {ev[-1][1]}")
    near = common.rule_roll_days(_ROLL_ROOT, span) if _ROLL_ROOT in ("CL", "TTF", "HO") else {}
    if near:
        m, exp = near[max(near)]
        return cov + (f", on or just after the {m:%b-%y} contract's last trading day ({exp:%d %b}), so part of it "
                      "may be the gap between two contracts")
    return cov


# Closing times: TTF and the carbon ETC close in European hours, the US futures (Brent, WTI, diesel, copper) in the
# New York afternoon or around midday.
_EUROPEAN_CLOSE, _NEW_YORK_CLOSE = {'TTF=F', 'CARB.L', 'CARB.MI'}, {'BZ=F', 'CL=F', 'HO=F'}
_pair = {CHECK_TICKER, COMPARE_TICKER}
corr_close_note = (" The two series close at different times (TTF and EU Carbon ETC in European hours, Brent, WTI "
                   "and diesel in the New York afternoon), so a move after the European close reaches the European "
                   "series only the next day, which pushes the same-day correlation down."
                   if _pair & _EUROPEAN_CLOSE and _pair & _NEW_YORK_CLOSE else "")

checks = []   # one row per check for the table
anomalies = []

# 1. Volatility spike / unusual calm: percentiles of the reference window.
n_hi = int((vol_last > vol_hi).sum())
n_lo = int((vol_last < vol_lo).sum())
# No 30-day volatility on the latest day (too few returns after a suspension): the two volatility checks
# give no latest value and do not fire; the volatility line above the table says why.
_vol_latest = common.fmt_vol(latest_vol) if latest_vol is not None else "n/a"
def _ann_pair(latest, thr):
    """Latest and threshold as the table shows them, with one decimal on the annualised figure when it would
    print the same for both (18% against 18%), so a reader can see why the check does or does not fire."""
    if latest is None:
        return "n/a", common.fmt_vol(thr)
    if f"{latest * common.ANNUAL:.0f}" != f"{thr * common.ANNUAL:.0f}":
        return common.fmt_vol(latest), common.fmt_vol(thr)
    return common.fmt_vol(latest, 1), common.fmt_vol(thr, 1)


_hi_now, _hi_thr = _ann_pair(latest_vol, vol_hi)
_lo_now, _lo_thr = _ann_pair(latest_vol, vol_lo)
checks.append(("Volatility spike", f"30-day volatility above {_hi_thr} ({VOL_HI_PCT}th percentile)",
               _hi_now, None if latest_vol is None else latest_vol > vol_hi, f"{n_hi} of {len(vol_last)}"))
checks.append(("Unusual calm", f"30-day volatility below {_lo_thr} ({VOL_LO_PCT}th percentile)",
               _lo_now, None if latest_vol is None else latest_vol < vol_lo, f"{n_lo} of {len(vol_last)}"))
if latest_vol is None:
    pass
elif latest_vol > vol_hi:
    anomalies.append({'level': '🟡 WARNING', 'type': 'Volatility spike',
                      'detail': (f'30-day volatility of daily returns is {common.fmt_vol(latest_vol, prose=True)}, above the '
                                 f'{VOL_HI_PCT}th percentile of {ref_name} ({common.fmt_vol(vol_hi, prose=True)}); it sits at '
                                 f'the {vol_pctile:.0f}th percentile of that window. Fired on {n_hi} {_of}.')})
elif latest_vol < vol_lo:
    anomalies.append({'level': '🔵 CAUTION', 'type': 'Unusual calm',
                      'detail': (f'30-day volatility of daily returns is {common.fmt_vol(latest_vol, prose=True)}, below the '
                                 f'{VOL_LO_PCT}th percentile of {ref_name} ({common.fmt_vol(vol_lo, prose=True)}). Low volatility '
                                 'describes recent price moves only; it does not mean low risk. Fired on '
                                 f'{n_lo} {_of}.')})

# 2. GARCH 10-day forecast vs the 3-year average 30-day volatility. With alpha near 0 (copper's 3-year fit: 0.000) the
# fitted model hardly reacts to new returns: its forecast is close to a constant, so the two rows cannot fire and
# show n/a with the reason.
garch_flat = garch_is_flat(garch, GARCH_MIN_ALPHA)
if garch is not None and garch_ref and garch_flat:
    _flat = f"n/a (alpha {garch['params']['alpha[1]']:.3f}: the fit does not react to new returns)"
    checks.append(("GARCH forecast high", f"GARCH day-10 forecast above {common.fmt_vol(GARCH_HI * garch_ref)} "
                   f"({GARCH_HI:.1f}x {ref_short} average)", _flat, None, "n/a"))
    checks.append(("GARCH forecast low", f"GARCH day-10 forecast below {common.fmt_vol(GARCH_LO * garch_ref)} "
                   f"({GARCH_LO:.1f}x {ref_short} average)", _flat, None, "n/a"))
elif garch is not None and garch_ref:
    g_path = garch_10d_path(garch)
    g_path = g_path[g_path.index >= _count_from]
    g_ratio = garch_forecast_10d / garch_ref
    n_ghi = int((g_path > GARCH_HI * garch_ref).sum())
    n_glo = int((g_path < GARCH_LO * garch_ref).sum())
    _g_of = f"of the {len(g_path)} trading days to {g_path.index[-1]:%d %b %Y}"

    # One decimal on the annualised figures when they would print the same (71% against 71%, TTF on 16 Dec 2026).
    _g_hi_now, _g_hi_thr = _ann_pair(garch_forecast_10d, GARCH_HI * garch_ref)
    _g_lo_now, _g_lo_thr = _ann_pair(garch_forecast_10d, GARCH_LO * garch_ref)
    checks.append(("GARCH forecast high", f"GARCH day-10 forecast above {_g_hi_thr} "
                   f"({GARCH_HI:.1f}x {ref_short} average)", _g_hi_now, g_ratio > GARCH_HI, f"{n_ghi} of {len(g_path)}"))
    checks.append(("GARCH forecast low", f"GARCH day-10 forecast below {_g_lo_thr} "
                   f"({GARCH_LO:.1f}x {ref_short} average)", _g_lo_now, g_ratio < GARCH_LO, f"{n_glo} of {len(g_path)}"))
    _g_roll_note = ""
    if core.get('rolls') and core['rolls'].get('rolls'):
        _g_adj = common.roll_adjusted_garch(garch_returns, core['rolls']['rolls'], garch_ref)
        if _g_adj is not None:
            _g_roll_note = (f" With the new contract's own return on the roll days of the last 30 days it is "
                            f"{common.fmt_vol(_g_adj['forecast_10d'], prose=True)}.")
    if g_ratio > GARCH_HI:
        anomalies.append({'level': '🟡 WARNING', 'type': 'GARCH forecast high',
                          'detail': (f'GARCH forecast of daily volatility on the 10th trading day ahead is '
                                     f'{common.fmt_vol(garch_forecast_10d, prose=True)}, {(g_ratio - 1) * 100:.0f}% above the {garch_ref_name} '
                                     f'({common.fmt_vol(garch_ref, prose=True)}). Fired on {n_ghi} {_g_of}.' + _g_roll_note)})
    elif g_ratio < GARCH_LO:
        anomalies.append({'level': 'ℹ️ NOTE', 'type': 'GARCH forecast low',
                          'detail': (f'GARCH forecast of daily volatility on the 10th trading day ahead is '
                                     f'{common.fmt_vol(garch_forecast_10d, prose=True)}, {(1 - g_ratio) * 100:.0f}% below the {garch_ref_name} '
                                     f'({common.fmt_vol(garch_ref, prose=True)}). Fired on {n_glo} {_g_of}. Low forecast '
                                     'volatility is not low risk.')})

# 3. Correlation outside its own 3-year range. With no latest figure the row shows n/a and does not fire.
if has_corr_ref and not has_corr:
    n_corr = int(((corr_last > corr_hi) | (corr_last < corr_lo)).sum())
    checks.append((f"Correlation with {compare_name}", f"30-day correlation outside {corr_lo:.2f} to {corr_hi:.2f} "
                   f"({VOL_LO_PCT}th to {VOL_HI_PCT}th percentile)", "n/a", None, f"{n_corr} of {len(corr_last)}"))
# The window of the latest correlation, named: the Risk page's book gives the same pair over the last 30 common days,
# a different window, so each value carries its dates (2026-12 audit r6/08 B6).
_cw = df_analysis.index[-common.VOL_DAYS:] if len(df_analysis) else None
_corr_win = (f" ({common.VOL_DAYS} trading days {_cw[0]:%d %b} to {_cw[-1]:%d %b})" if _cw is not None and len(_cw) else "")
if has_corr:
    corr_out = corr_now > corr_hi or corr_now < corr_lo
    n_corr = int(((corr_last > corr_hi) | (corr_last < corr_lo)).sum())
    checks.append((f"Correlation with {compare_name}", f"30-day correlation outside {corr_lo:.2f} to {corr_hi:.2f} "
                   f"({VOL_LO_PCT}th to {VOL_HI_PCT}th percentile)", f"{corr_now:.2f}{_corr_win}", corr_out,
                   f"{n_corr} of {len(corr_last)}"))
    if corr_out:
        anomalies.append({'level': '🔵 CAUTION', 'type': f'Correlation with {compare_name}',
                          'detail': (f'30-day correlation of daily returns with {compare_name} is {corr_now:.2f}, '
                                     f'outside its {VOL_LO_PCT}th to {VOL_HI_PCT}th percentile range of {corr_name}: '
                                     f'{corr_lo:.2f} to {corr_hi:.2f}, median {corr_med:.2f}. Fired on {n_corr} '
                                     f'of the {len(corr_last)} trading days to {corr_last.index[-1]:%d %b %Y}.'
                                     + corr_close_note)})

# 4 and 5. Large 1-day and 5-day changes, in both directions, against the same changes over the reference window.
past_changes = []
for _lbl, _n, _c in (("1-day", 1, chk1), ("5-day", 5, chk5)):
    if _c is None:
        continue
    _on = (lambda d, n=_n: f"on {d:%d %b %Y}" if n == 1 else f"in the 5 days to {d:%d %b %Y}")
    checks.append((f"Large {_lbl} change", f"{_lbl} change below {_c['lo']:.2f}% or above {_c['hi']:+.2f}% "
                   f"({MOVE_LO_PCT}st or {MOVE_HI_PCT}th percentile)",
                   "n/a (a contract roll)" if _c['latest'] is None else f"{_c['latest']:+.2f}% ({rank_words(_c)})",
                   _c['fires'], f"{len(_c['beyond'])} of {_c['n_days']}"))
    if _c['fires']:
        anomalies.append({'level': '🟡 WARNING', 'type': f'Large {_lbl} change',
                          'detail': (f"The {_lbl} change of {_c['latest']:+.2f}% {_on(_asof)}{day_words(_asof, _n)} is "
                                     f"beyond the {MOVE_LO_PCT}st or {MOVE_HI_PCT}th percentile of {_lbl} changes over "
                                     f"{_ref_span} ({_c['lo']:.2f}% and {_c['hi']:+.2f}%). Fired on "
                                     f"{len(_c['beyond'])} of the {_c['n_days']} trading days to {_ref_end:%d %b %Y}.")})
    elif len(_c['beyond']):
        _big, _last = _c['beyond'].abs().idxmax(), _c['beyond'].index[-1]
        past_changes.append(f"Large {_lbl} change: fired on {len(_c['beyond'])} of the {_c['n_days']} trading days to "
                            f"{_ref_end:%d %b %Y}. Largest {_c['beyond'][_big]:+.2f}% {_on(_big)}{day_words(_big, _n)}."
                            + ("" if _last == _big else
                               f" Last {_c['beyond'][_last]:+.2f}% {_on(_last)}{day_words(_last, _n)}."))
# Brent: the roll rule leaves out roll days whose own change would have counted (02 Mar and 02 Nov 2026, both event
# days: audit r/13), so the box names them and their series change, part of which is the gap between two contracts.
if IS_BRENT and past_changes and chk1 is not None:
    _rr = (ref3y['rets'] * 100).dropna()
    _rr = _rr[_rr.index.isin(brent_rolls) & (_rr.index >= _count_from)]
    _rr = _rr[(_rr < chk1['lo']) | (_rr > chk1['hi'])]
    if len(_rr):
        _rl = [f"{d:%d %b %Y} ({v:+.2f}%)" for d, v in _rr.items()]
        past_changes.append("Left out as roll days, though beyond the 1-day band: "
                            + (", ".join(_rl[:-1]) + " and " + _rl[-1] if len(_rl) > 1 else _rl[0])
                            + ". Part of each move is the gap between two contracts.")
if past_changes:
    anomalies.append({'level': 'ℹ️ NOTE', 'type': 'Large changes earlier, not on the latest day',
                      'detail': " ".join(past_changes), 'past': " ".join(past_changes)})
change_roll_fact = (" ".join(roll_note.split()) if IS_BRENT else "")

check_tbl = pd.DataFrame(checks, columns=['Check', 'Fires when', 'Latest', 'Fires now',
                                          f'Days fired (last {CHECK_DAYS} trading days'
                                          + (', fewer where roll days are excluded' if IS_BRENT and len(brent_rolls) else '')
                                          + ')'])
check_tbl['Fires now'] = check_tbl['Fires now'].map(lambda v: 'n/a' if v is None else 'Yes' if v else 'No')


def anomaly_box(a):
    """One check's box: amber for a warning, blue for a caution, grey for a note."""
    level = a['level']
    if 'WARNING' in level:
        bg, border = '#fffbe6', '#ffaa00'
    elif 'CAUTION' in level:
        bg, border = '#f0f4ff', '#4488ff'
    else:
        bg, border = '#f4f4f4', '#999999'
    st.markdown(
        f"<div style='background:{bg}; border-left:4px solid {border}; color:#222; "
        f"padding:10px 14px; margin:6px 0; border-radius:4px;'>"
        f"<strong>{a['level']}: {a['type']}</strong><br>"
        f"<span style='font-size:0.9em'>{a['detail']}</span></div>",
        unsafe_allow_html=True
    )


def _ann(x):
    """Annualised volatility in whole percent, for the one-sentence answer (the table gives the daily figure too)."""
    return f"{x * common.ANNUAL:.0f}%"


# The answer of the section in one visible sentence; a box for each check that fires on the latest day.
_fired = [c[0] for c in checks if c[3]]
_na = [c[0] for c in checks if c[3] is None]
_na_txt = f" No latest value for: {', '.join(_na)}." if _na else ""
with checks_summary_box:
    if _fired:
        st.markdown(f"**{len(_fired)} of the {len(checks)} checks fire{'s' if len(_fired) == 1 else ''} on "
                    f"{_asof:%d %b %Y}: {', '.join(_fired)}.** Each compares the latest day with the "
                    f"{ref3y_span} to that day.{_na_txt}")
        for a in anomalies:
            if not a.get('past'):
                anomaly_box(a)
    else:
        _judged = {c[0]: c[3] is not None for c in checks}
        _parts = ([("the GARCH forecast")] if _judged.get("GARCH forecast high") else []) \
            + ([f"the correlation with {compare_name}"] if _judged.get(f"Correlation with {compare_name}") else []) \
            + ([{(True, True): "the 1-day and 5-day changes", (True, False): "the 1-day change",
                  (False, True): "the 5-day change"}[(_judged.get("Large 1-day change", False),
                                                      _judged.get("Large 5-day change", False))]]
               if _judged.get("Large 1-day change") or _judged.get("Large 5-day change") else [])
        _rest = (", ".join(_parts[:-1]) + " and " + _parts[-1]) if len(_parts) > 1 else "".join(_parts) or "the rest"
        _r = (_vs.get('ctx') or {}).get('prewar_ratio')
        _mult = f" ({_r:.2f}x {_vs.get('level_name', common.Q4_LEVEL)})" if _r is not None else ""
        _vol_clause = (f" 30-day volatility, {_ann(latest_vol)} annualised{_mult}, is between its 5th and 95th percentiles "
                       f"({_ann(vol_lo)} and {_ann(vol_hi)}); {_rest} are inside their ranges too."
                       if latest_vol is not None else f" {_rest[0].upper()}{_rest[1:]} are inside their ranges.")
        st.markdown(f"**None of the {len(checks)} checks fires on {_asof:%d %b %Y}**, against the {ref3y_span} to "
                    f"that day.{_vol_clause}{_na_txt}")

# What the volatility line above the table compares the latest figure with: the pre-war level only when it gives a
# pre-war multiple (none for an end date before the reference quarter is complete), nothing when it has no figure.
if _vs['ctx'] is None:
    _vs_against = ""
elif _vs['ctx']['prewar_ratio'] is None:
    _vs_against = "; the volatility line above the table places it against the whole history instead"
else:
    _vs_against = (f"; the volatility line above the table places it against {_vs.get('level_name', common.Q4_LEVEL)} "
                   "and the whole history instead")
_check_notes = (
    f"Thresholds and the counts of days fired come from the reference window and use no "
    f"data after {_ref_end:%d %b %Y}, so the counts are in-sample: about 5% of the window lies beyond each "
    f"percentile by construction (1% for the change checks), and the count shows how much of that fell in {_count_span}.{corr_source} "
    + garch_fit_note
    + " The GARCH counts "
    "use the parameters fitted on the whole window for every past day. Volatility is the standard deviation "
    "of daily returns, shown annualised (× √252) with the daily figure in brackets. These checks ask whether the "
    f"latest day is unusual for the {ref3y_span} before it" + _vs_against + ". " + _vs['detail']
    + (" " + _vs['roll'] if _vs['roll'] else "") + roll_note + corr_close_note)
# In the checks expander: the window, the date of the latest values and what kind of price the last one is, then the
# method, definitions and roll notes (folded into the tooltip).
_lv = common.last_value_note(CHECK_TICKER, end_date, _asof)
_kind = ("the last value is a live price, not a settlement" if "latest price" in _lv else
         "the last value may not yet be the settlement" if "may not yet be the settlement" in _lv else
         "the last value may be an intraday London price" if "London session" in _lv else
         "the last value is a price during today's Borsa Italiana session, not the close"
         if "Borsa Italiana session" in _lv else "")
# The Risk page's GARCH (common.fit_garch on the whole selected range, as views/risk.py calls it), as a reference:
# the two day-10 forecasts differ because the fits cover different windows (TTF on 16 Dec 2026: 84% against 71%).
# For carbon the Risk page's single-commodity figures are of the USD line the sidebar names (_header_core).
_risk_rets = _header_core['returns_clean'] if EUR_CHECKS else returns_clean
_risk_garch = (None if garch is None else common.fit_garch(returns_clean, avg_vol) if not EUR_CHECKS
               else common.fit_garch(_risk_rets, _header_core['avg_vol']))
_risk_g = (f" The Risk page's GARCH day-10 forecast{' (USD line)' if EUR_CHECKS else ''} is "
           f"{common.fmt_vol(_risk_garch['forecast_10d'], prose=True)}: it is fitted from {_risk_rets.index[0]:%d %b %Y}, this "
           f"check on the {ref3y_span} only." if _risk_garch is not None else "")
with checks_detail:
    st.dataframe(check_tbl, hide_index=True, width="stretch")
    for a in anomalies:
        if a.get('past'):
            anomaly_box(a)
    common.fold_caption(f"Reference window: {ref_source}. Latest values: {_asof:%d %b %Y}" + (f" ({_kind})" if _kind else "")
                        + "." + _stale_stop + _risk_g, fold=False)
    if corr_gap_note and has_corr_ref:
        common.fold_caption(corr_gap_note)
    common.fold_caption("**How the checks are built.** " + _check_notes)


# ─── Section 3: Recent headlines, then the AI summary ───
# Filled at the end of the page (render_recent_news): GDELT can take 10 seconds or more to answer, and the checks
# above must not wait for it (17 Dec 2026: the Market page took 126 seconds to finish, mostly waiting for GDELT).
news_box = st.container()
news_wait = news_box.empty()
news_wait.caption("Loading headlines...")

# ─── AI Risk Narrative (LLM) ───


def _side(cur, thr):
    return "ABOVE" if cur > thr else "BELOW" if cur < thr else "EQUAL TO"


def level_facts(vol_now, vol_spike, vol_calm, ref_mean, g_now, g_10d, garch_hi, garch_lo,
                corr_v=None, corr_lo_v=None, corr_hi_v=None, corr_label=""):
    """Every threshold on the page together with the current value it is compared with and the
    side that value is on, as (prompt lines, levels). Each level is (subject, threshold, current),
    subject 'vol' (30-day volatility), 'garch' (GARCH day-10 forecast) or 'corr' (30-day
    correlation); the levels feed drop_crossed_watch_sentences."""
    lines, levels = [], []

    def add(subject, label, cur, cur_txt, thr, thr_txt, extra=""):
        """`thr_txt` may hold '{t}' and `cur_txt` '{c}': both volatilities then print as the checks table prints them
        (_ann_pair: one decimal when the annualised figures would read the same, 32% against 32%)."""
        c_, t_ = _ann_pair(cur, thr) if subject in ('vol', 'garch') else (None, None)
        lines.append(f"{label} {cur_txt.format(c=c_)} is {_side(cur, thr)} {thr_txt.format(t=t_)}{extra}.")
        levels.append((subject, float(thr), float(cur)))

    # Without a latest 30-day volatility (vol_now None) there is no current value to place against the levels.
    v = "{c}"
    if vol_now is not None:
        add('vol', "Current 30-day volatility", vol_now, v, vol_spike,
            f"the Volatility spike check's threshold {{t}} ({VOL_HI_PCT}th percentile of {ref_name})")
        add('vol', "Current 30-day volatility", vol_now, v, vol_calm,
            f"the Unusual calm check's threshold {{t}} ({VOL_LO_PCT}th percentile of {ref_name})")
        add('vol', "Current 30-day volatility", vol_now, v, ref_mean,
            f"the {ref_short} average 30-day volatility {{t}}")
    if g_10d is not None:
        g = "{c}"
        add('garch', "GARCH day-10 forecast", g_10d, g, garch_hi * ref_mean,
            f"the GARCH forecast high check's threshold {{t}} ({garch_hi:.1f}x the {ref_short} average)")
        add('garch', "GARCH day-10 forecast", g_10d, g, garch_lo * ref_mean,
            f"the GARCH forecast low check's threshold {{t}} ({garch_lo:.1f}x the {ref_short} average)")
        add('garch', "GARCH day-10 forecast", g_10d, g, ref_mean,
            f"the {ref_short} average 30-day volatility {{t}}",
            f", by {abs(g_10d / ref_mean - 1) * 100:.0f}%")
        if g_now is not None:
            add('garch', "GARCH day-10 forecast", g_10d, g, g_now,
                f"current GARCH volatility {{t}}")
        # The GARCH forecast is a different measure from realised 30-day volatility, but a reader
        # (or the model) may compare them, so the side is stated here too.
        if vol_now is not None:
            add('vol', "Current 30-day volatility", vol_now, v, g_10d, "the GARCH day-10 forecast {t}")
    if corr_v is not None:
        c = f"{corr_v:.2f}"
        add('corr', f"Current 30-day correlation with {corr_label}", corr_v, c, corr_hi_v,
            f"the top of its {VOL_LO_PCT}th to {VOL_HI_PCT}th percentile range of {corr_name}, {corr_hi_v:.2f}")
        add('corr', f"Current 30-day correlation with {corr_label}", corr_v, c, corr_lo_v,
            f"the bottom of that range, {corr_lo_v:.2f}")
    return lines, levels


# ─── Post-check of the AI text ───
# The model is told on which side of every level the current value is, but its output is still
# checked before display: a sentence that tells the reader to watch whether a value pushes
# above (or falls below) a level it is already above (below) is dropped. Deterministic rules:
# 1. "ann." is written out as "annualised" first, so the abbreviation the page itself uses
#    ("51% ann. (3.19% daily)") does not end a sentence; then the text is split into sentences;
# 2. only sentences with a forward-looking cue (watch, monitor, whether, if, should, would, could, next,
#    coming, following, ahead) are tested ("Should volatility rise above ..." included);
# 3. for every crossing verb (pushes, breaks, crosses, rises, climbs, moves, returns, jumps, exceeds, tops,
#    surpasses, falls, drops, slips, dips, sinks, eases, retreats, declines) the numbers in the next 80 characters are
#    read: the first one, and the next one if it follows in brackets (the other scale of the same
#    level), with a minus sign directly before it (hyphen, U+2212 or U+2013), also at the end of a sentence
#    ("above -0.21.").
#    A percentage (with or without decimals) is a volatility, annualised if
#    "annualised" (or "annualized", "annual") follows it and daily if "daily" follows it, either if
#    neither does; a decimal number without "%" is a correlation. The move is downward if "below",
#    "under", "down", "lower" or a falling verb appears between the verb and the first number,
#    otherwise upward;
# 4. the subject is the one of GARCH/forecast, correlation or volatility named nearest before the verb, after
#    the cue ("whether the correlation stays near 0.39 while volatility rises above ..." is about volatility;
#    "the GARCH forecast of volatility" is the forecast); if none, every subject is tried;
# 5. a number matches a level when it equals the level rounded to the same decimals, an annualised
#    number against the level x sqrt(252); the sentence is dropped if the current value is already
#    above that level for an upward move, or already below it for a downward move.
_FORWARD_CUE = re.compile(r"\b(?:watch\w*|monitor\w*|whether|if|should|would|could|next|coming|following|ahead)\b",
                          re.I)
# Upward verbs: push, break ("breaks above"), cross, climb, rise, move, return, jump, spike, exceed, top ("tops";
# not the bare noun "top"), surpass. Downward verbs (also in _DOWNWARD): fall ("falls through"), drop ("drops
# below"), slip, dip, sink, ease, retreat, decline.
_CROSS_VERB = re.compile(
    r"\b(?:push(?:es|ing)?|break(?:s|ing)?|cross(?:es|ing)?|climb(?:s|ing)?|ris(?:e|es|ing)|mov(?:e|es|ing)"
    r"|return(?:s|ing)?|jump(?:s|ing)?|spik(?:e|es|ing)|exceed(?:s|ing)?|top(?:s|ping)|surpass(?:es|ing)?"
    r"|fall(?:s|ing)?|drop(?:s|ping)?|slip(?:s|ping)?"
    r"|dip(?:s|ping)?|sink(?:s|ing)?|eas(?:e|es|ing)|retreat(?:s|ing)?|declin(?:e|es|ing))\b", re.I)
# Verbs that name no direction ("returns to 28%", "moves to 0.40"): the direction is taken from an explicit
# word before the number (_DOWNWARD, _UPWARD), else from the level against the current value, so a sentence
# about moving back to a level on the other side is not read as a crossing.
_NEUTRAL_VERB = re.compile(r"^(?:mov(?:e|es|ing)|return(?:s|ing)?)$", re.I)
_UPWARD = re.compile(r"\b(?:above|over|beyond|higher|up)\b", re.I)
_DOWNWARD = re.compile(
    r"\b(?:below|under|beneath|down|lower|fall(?:s|ing)?|drop(?:s|ping)?|slip(?:s|ping)?|dip(?:s|ping)?"
    r"|sink(?:s|ing)?|eas(?:e|es|ing)|retreat(?:s|ing)?|declin(?:e|es|ing))\b", re.I)
# A number: a percentage (integer or decimal) or a decimal; bare integers ("ten days", "10 days") are not levels.
# A minus sign (hyphen, U+2212 or U+2013, which a model may write for minus) directly before it is read, unless a
# letter or digit precedes the sign ("2021-22").
# The number may end a sentence: a full stop after it counts as a decimal point only when a digit follows.
_NUMBER = re.compile(r"(?:(?<![\w.])([-\u2212\u2013])|(?<![\d.]))(\d+)(?:\.(\d+))?(?!\d)(?!\.\d)(\s*%)?")
_ANN_ABBR = re.compile(r"\bann\.", re.I)
_ANNUAL_AFTER = re.compile(r"\s*(?:annuali[sz]ed|annual)\b", re.I)
_DAILY_AFTER = re.compile(r"\s*daily\b", re.I)
# "GARCH volatility" and "forecast of volatility" are the forecast: the GARCH pattern takes the word volatility
# that follows it, so that word is not read as a second subject.
_SUBJECTS = [('garch', re.compile(r"\b(?:GARCH|forecast)(?:\s+(?:of\s+)?(?:volatility|vol)\b)?\b", re.I)),
             ('corr', re.compile(r"\bcorrelation\b", re.I)),
             ('vol', re.compile(r"\b(?:volatility|vol)\b", re.I))]


def _subject(text):
    """The subject named last in `text` (the text before the verb, so the one nearest the verb), or None."""
    found = [(m.start(), m.end(), name) for name, p in _SUBJECTS for m in p.finditer(text)]
    garch = [(a, b) for a, b, name in found if name == 'garch']
    found = [(a, name) for a, b, name in found
             if name == 'garch' or not any(ga <= a and b <= gb for ga, gb in garch)]
    return max(found)[1] if found else None


def _numbers(window, start):
    """(value, decimals, kind) for each level-like number in `window` from `start`: kind 'ann', 'daily' or
    'pct' (a percentage of either scale) for a percentage, 'corr' for a decimal without '%'."""
    out = []
    for m in _NUMBER.finditer(window, start):
        sign, whole, frac, pct = m.group(1), m.group(2), m.group(3), m.group(4)
        if not pct and frac is None:
            continue
        num, dec = float(whole + ("." + frac if frac else "")), len(frac or "")
        if sign:
            num = -num
        if not pct:
            out.append((m.start(), num, dec, 'corr'))
            continue
        rest = window[m.end():]
        kind = 'ann' if _ANNUAL_AFTER.match(rest) else 'daily' if _DAILY_AFTER.match(rest) else 'pct'
        out.append((m.start(), num, dec, kind))
    return out


def _matches(num, dec, kind, sub, thr):
    """True if the number written in the text is this level, to the decimals written."""
    if kind == 'corr':
        return sub == 'corr' and round(thr, dec) == round(num, dec)
    if sub == 'corr':
        return False
    daily_ok = round(thr, dec) == round(num, dec)
    ann_ok = round(thr * common.ANNUAL, dec) == round(num, dec)
    return {'ann': ann_ok, 'daily': daily_ok}.get(kind, daily_ok or ann_ok)


def drop_crossed_watch_sentences(text, levels):
    """(text without the offending sentences, list of dropped sentences). See the rules above. `levels` are
    (subject, threshold, current) with subject 'vol', 'garch' or 'corr' and volatility levels as daily %."""
    text = _ANN_ABBR.sub("annualised", text.strip())
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    kept, dropped = [], []
    for s in sentences:
        bad = False
        if _FORWARD_CUE.search(s):
            for vm in _CROSS_VERB.finditer(s):
                window = s[vm.start():vm.start() + 80]
                nums = _numbers(window, len(vm.group(0)))
                if not nums:
                    continue
                downward = bool(_DOWNWARD.search(window[:nums[0][0]]))
                neutral = (bool(_NEUTRAL_VERB.match(vm.group(0))) and not downward
                           and not _UPWARD.search(window[max(0, nums[0][0] - 15):nums[0][0]]))
                # The level named is the first number, with its other scale if it follows in brackets
                # ("28% annualised (1.74% daily)"); later numbers belong to other parts of the sentence.
                nums = nums[:1] + [x for x in nums[1:2]
                                   if x[0] - nums[0][0] <= 30 and "(" in window[nums[0][0]:x[0]]]
                before = s[:vm.start()]
                cues = list(_FORWARD_CUE.finditer(before))
                subj = _subject(before[cues[-1].end():] if cues else before) or _subject(before)
                for _, num, dec, kind in nums:
                    for sub, thr, cur in levels:
                        if subj is not None and sub != subj:
                            continue
                        if not _matches(num, dec, kind, sub, thr):
                            continue
                        if neutral:
                            continue          # direction from level vs current: never a crossing already made
                        if (not downward and cur > thr) or (downward and cur < thr):
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    break
        (dropped if bad else kept).append(s)
    return " ".join(kept), dropped


# The two US contracts must not be called the European benchmarks: a sentence that does is dropped.
_MISNAMED = {
    "Diesel (NY Harbor ULSD)": re.compile(r"\b(?:European diesel|gasoil|gas oil)\b", re.I),
    "Copper (COMEX)": re.compile(r"\bLME\b"),
}


def drop_misnamed_sentences(text, commodity_name):
    """(text without sentences that call NY Harbor ULSD European diesel or gasoil, or COMEX copper LME copper, list
    of dropped sentences)."""
    pat = _MISNAMED.get(commodity_name)
    if pat is None or not text:
        return text, []
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    return " ".join(s for s in sentences if not pat.search(s)), [s for s in sentences if pat.search(s)]


# No parameter starts with an underscore: st.cache_data skips such parameters when building the
# cache key, and then a changed number could return an old narrative.
class NarrativeError(RuntimeError):
    """No AI summary this time. Raised, not returned, so st.cache_data keeps no failure for 30 minutes."""


@st.cache_data(ttl=1800, show_spinner="Generating the AI summary of the statistics...")
def generate_risk_narrative(commodity_name, risk_level_str, latest_vol_v, avg_vol_v,
                            var_95_v, garch_now, garch_10d, garch_ref_v, garch_ref_label,
                            anomaly_types_str, date_str, levels_str, tail_fact_str,
                            past_breaches_str="", garch_fit_str="", prewar_ref="the Q4 2025 level (Oct to Dec 2025, before the Iran war)",
                            check_window_str="the last 3 years", ref_short_str="3-year", last_value_str=""):
    """The prompt has no headlines: the page lists them unscored, and unverified text would only invite the model
    to present a headline as fact or read a direction into it. `prewar_ref` names the
    fixed reference quarter as common.vol_summary does for the AI input ('' when there is no multiple, "the Oct
    to Dec 2025 level" before the strikes of 28 Feb 2026), so the prompt names no event after the data date.
    `latest_vol_v` is None when there is no 30-day volatility on the data date (the summary says why)."""
    api_key = None
    try:
        api_key = st.secrets.get("ANTHROPIC_API_KEY", None)
    except Exception:
        pass
    if not api_key:
        api_key = os.environ.get("ANTHROPIC_API_KEY", None)
    if not api_key:
        raise NarrativeError("no_key")

    if garch_10d and garch_now:
        _dir = ("higher than" if garch_10d > garch_now * 1.02 else
                "lower than" if garch_10d < garch_now * 0.98 else "roughly the same as")
        garch_line = (f"Current GARCH volatility {common.fmt_vol(garch_now)}; GARCH day-10 forecast "
                      f"{common.fmt_vol(garch_10d)}, {_dir} current GARCH volatility")
    elif garch_10d:
        garch_line = f"GARCH day-10 forecast: {common.fmt_vol(garch_10d)}"
    else:
        garch_line = "GARCH forecast: unavailable"
    if garch_10d and garch_ref_v:
        _pos = "above" if garch_10d > garch_ref_v else "below" if garch_10d < garch_ref_v else "equal to"
        garch_line += (f"; the day-10 forecast is {abs(garch_10d / garch_ref_v - 1) * 100:.0f}% {_pos} the "
                       f"{garch_ref_label} ({common.fmt_vol(garch_ref_v)}). {garch_fit_str}").rstrip()
    anomaly_line = anomaly_types_str if anomaly_types_str else "None"
    past_line = past_breaches_str if past_breaches_str else "None"

    if latest_vol_v is None:
        vol_refs = ("- There is no current 30-day volatility for this date; the volatility summary says why. Do not "
                    "describe or estimate the level of volatility, and do not mention a percentile or a multiple of it.")
    elif prewar_ref:
        _rule = f"State the multiple of {prewar_ref} whenever you describe the level of volatility."
        vol_refs = ("- The volatility summary places current 30-day volatility against two references that do not "
                    f"roll with the market: its multiple of {prewar_ref} and its percentile among every 30-day "
                    f"volatility since the start of the data (named in the summary). {_rule}")
    else:
        vol_refs = ("- The volatility summary places current 30-day volatility against a reference that does not "
                    "roll with the market: its percentile among every 30-day volatility since the start of the data "
                    "(named in the summary). There is no multiple of a fixed earlier level for this date: do not "
                    "mention one, and describe the level of volatility only by its percentile.")
    vol_line = (f"{common.fmt_vol(latest_vol_v)} (average 30-day volatility over the selected range {common.fmt_vol(avg_vol_v)})"
                if latest_vol_v is not None else
                f"not available on the data date (see the volatility summary); average 30-day volatility over the selected range "
                f"{common.fmt_vol(avg_vol_v)}")
    tail_line = tail_fact_str if tail_fact_str else "None"
    prompt = f"""You are a senior risk analyst on {'a commodity risk desk' if commodity_name in US_CONTRACT_NAMES else 'a European energy trading desk'}, writing the short risk comment on {commodity_name} for the date shown below.{US_CONTRACT_NAMES.get(commodity_name, '')}

HOW TO READ THE INPUTS

Volatility
- Every volatility figure is the standard deviation of daily returns, written annualised first (daily x the square root of 252) with the daily figure in brackets, for example "51% ann. (3.19% daily)". The two numbers are the same volatility on two scales: never compare an annualised figure with a daily one.
- The GARCH figure forecasts the volatility of a single day's return on the tenth trading day ahead (written the same way). It is not a cumulative move over ten days.
- The GARCH forecast high and GARCH forecast low checks compare the GARCH day-10 forecast with the commodity's average 30-day volatility over {check_window_str}, not with current volatility. {garch_fit_str} Describe the forecast only by the two facts given: its direction relative to current GARCH volatility (higher, lower or about the same) and whether it is above or below the {ref_short_str} average. Use neutral wording: do not call it normalisation, mean reversion, a return to normal, escalation, a build-up of risk, calming, reassuring or a danger signal.

Volatility summary
{vol_refs}
- There is no Normal / Elevated / Extreme label. Do not invent one, and do not call volatility high or low without one of the two references.
- Volatility measures how much prices move, not overall risk. Never call the market "low risk" because volatility is low: supply disruptions, storage levels and policy events can make a calm-volatility market risky.
- The average 30-day volatility over the selected range is context only.
- Write volatility as the inputs do: annualised first, the daily figure in brackets.

VaR
- VaR 95% is the 5th percentile of daily returns over the last 250 trading days: a 1-day loss exceeded on 1 day in 20, given as a positive number.

Checks
- The latest-day checks field lists only the NAMES of the statistical checks firing on the latest day (percentiles of {check_window_str}). The past-firings field lists checks that fired earlier and are over; mention one only with its date, as past. Their thresholds are in the LEVELS list; do not invent other numbers.

MARKET DATA AS OF {date_str}
- Last value: {last_value_str or 'a close (settlement or exchange close).'}
- Volatility summary: {risk_level_str}
- 30-day rolling volatility: {vol_line}
- VaR 95%, 1-day loss (historical, last 250 trading days): {abs(var_95_v):.2f}%
- {garch_line}
- Checks firing on the latest day: {anomaly_line}
- Past firings in the last 252 trading days up to the data date (with dates): {past_line}
- Change checks and contract rolls: {tail_line}

LEVELS AND WHERE EACH CURRENT VALUE IS (already computed; do not recompute or contradict)
{levels_str}

TASK
Write EXACTLY 3 sentences. Keep the whole comment under 100 words. No headers, no bullets, no line breaks. Write as of the data date above, not as of any later date.
1. What this combination of readings means. Do not restate the figures - the reader is looking at them. Use at most one number, and only if it carries the argument.
2. The sharpest tension or divergence in the data, and what it changes in how the other figures should be read.
3. One concrete, checkable thing to watch over the following ten trading days. Name one level from the LEVELS list and the value it applies to, and describe a move consistent with the side that value is on NOW: for a value already ABOVE a level, watch whether it stays above or falls back below; for a value already BELOW a level, watch whether it rises above or stays below. Do not simply say to watch whether the forecast proves correct.

HARD RULES
- Never write "watch whether X pushes above", "pushes through", "breaks", "crosses" or "rises above" a level that X is already ABOVE, and never write "falls below" or "drops below" a level that X is already BELOW. Check the LEVELS list before naming any level.
- Compare a value only with a level listed for that value.
- GARCH is a model fitted on past daily returns. Never call it implied, options-implied or option-based, and never say it is or is not a "model artifact".
- A check that last fired on an earlier date is a past event: name its date if you mention it, and never present it as a current signal.
- Give no trading, hedging or position-sizing advice.
- Do not say that a contract roll raises, lowers or inflates volatility, and do not say a figure understates or overstates the market.
- When you quote a VaR, call it VaR 95%.
- A figure you say is above or below another must be, numerically. Use only the words "daily volatility" or "30-day volatility" for those figures, never "today's move".
- If a field reads N/A or None, pass over it in silence. Do not comment on its absence.
- Never attribute a claim, forecast or warning to a named bank, agency, institution or analyst.
- Do not assert a causal chain the data above cannot support. If a link is speculative, mark it as speculative.
- Your only raw input is a series of daily prices: closes, except that the last value may not be a close when the "Last value" line says so; then never call the latest day's move a close or a settlement. You have no term structure, no futures curve, no inventories, no storage, no positioning, no flows and no fundamentals. Never write about contango, backwardation, spreads, curve shape, stockpiles, supply, demand or hedging costs, and do not discuss roll risk in general. One exception: if the "Change checks and contract rolls" field or the LEVELS list states that a day was a contract roll day and was excluded or not judged, or may be partly a roll, you may state that fact as given; never use an excluded roll day as evidence of tail risk.
- Do not introduce seasonal, geopolitical or fundamental drivers that are not present in the inputs above.
- Avoid: "low-risk equilibrium", "market participants should", "underlying stress", "tranquility", "it is important to note".
- Plain desk English. No padding.

Output only the 3 sentences."""

    try:
        response = req.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": AI_MODEL,
                "max_tokens": AI_MAX_TOKENS,
                # This model can spend the whole token limit thinking and return no text (TTF, Brent and WTI on
                # 4 Nov 2026: stop_reason max_tokens, one thinking block). "between_tools" is the API's way of
                # turning that off for this model.
                "thinking": {"type": "between_tools"},
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=30
        )
    except Exception as e:
        raise NarrativeError(f"request failed: {e!r}")
    if response.status_code != 200:
        raise NarrativeError(f"HTTP {response.status_code}: {response.text[:300]}")
    body = response.json()
    narrative = " ".join(b.get('text', '') for b in body.get('content', []) if b.get('type') == 'text').strip()
    if not narrative:
        raise NarrativeError(f"no text, stop_reason {body.get('stop_reason')}")
    return narrative


anomaly_types_for_llm = "; ".join(a['type'] for a in anomalies if not a.get('past'))
past_breaches_for_llm = "; ".join(a['past'] for a in anomalies if a.get('past'))
# The same vol_summary as the volatility line in the checks section (past_end, roll check included), in the
# wording it gives for the AI input: no event after the data date (common.vol_summary).
vol_summary_for_llm = _vs['ai']

today_date_str = f"{df_analysis.index[-1]:%d %b %Y}"

level_lines, level_list = level_facts(
    float(latest_vol) if latest_vol is not None else None, float(vol_hi), float(vol_lo), float(garch_ref),
    garch['current_cond_vol'] if garch is not None else None, None if garch_flat else garch_forecast_10d,
    GARCH_HI, GARCH_LO,
    corr_v=corr_now if has_corr else None, corr_lo_v=float(corr_lo) if has_corr else None,
    corr_hi_v=float(corr_hi) if has_corr else None, corr_label=compare_name)
# The two change checks, for the LEVELS list: the latest change, where it sits and the band that counts as unusual.
_change_txt = " ".join(
    f"Latest {lbl} change ({_asof:%d %b %Y}): "
    + ("not judged, it includes a contract roll." if c['latest'] is None else
       f"{c['latest']:+.2f}%, which {at_rank(c)} of the {lbl} changes over {_ref_span}; unusual means below "
       f"{c['lo']:.2f}% or above {c['hi']:+.2f}%, so it is {'' if c['fires'] else 'not '}unusual.")
    for lbl, c in (("1-day", chk1), ("5-day", chk5)) if c is not None)
levels_for_llm = "\n".join(f"- {s}" for s in level_lines + ([_change_txt] if _change_txt else []))

narrative, error = None, None
try:
    narrative = generate_risk_narrative(
    commodity_name=check_name,
    risk_level_str=vol_summary_for_llm,
    latest_vol_v=float(latest_vol) if latest_vol is not None else None,
    avg_vol_v=float(avg_vol),
    var_95_v=float(var_95),
    garch_now=garch['current_cond_vol'] if garch is not None else None,
    garch_10d=None if garch_flat else garch_forecast_10d,
    garch_ref_v=float(garch_ref) if garch is not None else None,
    garch_ref_label=garch_ref_name,
    anomaly_types_str=anomaly_types_for_llm,
    past_breaches_str=past_breaches_for_llm,
    date_str=today_date_str,
    levels_str=levels_for_llm,
    tail_fact_str=change_roll_fact,
    garch_fit_str=garch_fit_note,
    prewar_ref=_vs['prewar_ai'],
    check_window_str=ref_name,
    ref_short_str=ref_short,
    last_value_str=common.last_value_note(CHECK_TICKER, end_date, _asof).strip(),
    )
except NarrativeError as e:
    error = str(e)
    print(f"[AI summary] {selected_commodity}: {error}", flush=True)

narrative_dropped = []
if narrative:
    narrative, narrative_dropped = drop_crossed_watch_sentences(narrative, level_list)
    narrative, _misnamed = drop_misnamed_sentences(narrative, selected_commodity)
    narrative_dropped += _misnamed

_ai_scope = ("It only summarises the statistics on this page (volatility, VaR, GARCH "
             "and the checks above; not the headlines); it does not see fundamentals such as storage, flows, positioning or "
             "the forward curve.")
_dropped_note = (f" An automatic check removed {len(narrative_dropped)} sentence(s) that asked the reader to "
                 "watch for a level the data had already passed, or that called this US contract by a European "
                 "benchmark's name." if narrative_dropped else "")
# Shown only when there is a summary: without an API key the block is left out (the Methodology names it).
if narrative:
    st.subheader("AI Summary of the Statistics")
    _safe = html.escape(narrative).replace("$", "\\$")
    st.markdown(
        f"<div style='background:#f8f9ff; border-left:4px solid #6655ee; color:#222; "
        f"padding:14px 18px; border-radius:6px; font-size:0.97em; line-height:1.7'>"
        f"{_safe}</div>",
        unsafe_allow_html=True
    )
    common.fold_caption(f"Figures it was given that are not elsewhere on this page: VaR 95% {float(var_95):.2f}%"
               + (f", current GARCH volatility {common.fmt_vol(garch['current_cond_vol'])}" if garch is not None else "")
               + ". The summary is machine-written: check it against the figures above.")
    common.fold_caption(f"Generated by Claude ({AI_MODEL}) · data as of {df_analysis.index[-1]:%d %b %Y} · {_ai_scope} "
               "Cached for 30 minutes for identical inputs." + _dropped_note)
elif narrative_dropped:
    common.fold_caption("AI summary withheld: every sentence asked the reader to watch for a level the data had "
               "already passed.")
elif error != "no_key":
    st.caption("AI summary of the statistics: unavailable this time.")


# ─── Section 4: Who is exposed (European country exposure), folded at the bottom ───
country_mode = dependency_key(selected_commodity)
cr_df = pd.DataFrame()   # stays empty for copper (no country section), so the export skips it
if country_mode is None:
    st.caption("No country exposure for copper: Eurostat's energy balances do not cover metals.")
else:
    M = MODES[country_mode]
    mcol = measure_column(country_mode)
    country_df, country_failed, country_updated = load_country_data()
    country_years = available_years(country_df, country_mode)

    # Annual Eurostat structure: it answers who is exposed, not why the price moved this week, so it is folded
    # at the bottom of the page.
    with st.expander(f"Who is exposed: {M['question'][0].lower()}{M['question'][1:]}"):
        if commodity['ticker'] == "HO=F":
            st.caption("This table is dependency on crude oil and all oil products together, not on diesel alone.")
        if country_failed:
            st.warning("Eurostat could not be reached for: " + ", ".join(country_failed)
                       + ". Countries without those inputs are not ranked.")

        cr_df = pd.DataFrame()
        if not country_years:
            st.warning("Eurostat has no complete year for this measure right now, so the country table is not shown.")
        else:
            if len(country_years) > 1:
                selected_year = st.slider("Select Year", min_value=country_years[0], max_value=country_years[-1],
                                          value=country_years[-1], step=1)
            else:
                selected_year = country_years[0]
            common.fold_caption(f"Years {country_years[0]} to {country_years[-1]}: every year from {country_years[0]} for which "
                       "Eurostat publishes the EU-27 value of this measure. Last Eurostat updates: "
                       + ", ".join(f"{k} {common.day_text(v)}" for k, v in country_updated.items() if v) + ". (p): Eurostat flags the "
                       "value as provisional; a measure computed from a provisional input is marked too, and a country "
                       "marked (p) has a provisional ranking measure.")
            if _past_end:
                common.fold_caption("Eurostat annual data; the year is chosen above and does not follow the end date."
                           if len(country_years) > 1 else
                           f"Eurostat annual data for {selected_year}, the only year available; it does not follow the end "
                           "date.")

            yr_df = country_df[country_df['Year'] == selected_year]
            eu = yr_df[yr_df['Country'] == EU27].iloc[0]
            countries_yr = yr_df[yr_df['Country'] != EU27]
            ranked = countries_yr[countries_yr[mcol].notna()].sort_values(mcol, ascending=False).reset_index(drop=True)
            not_ranked = countries_yr.loc[countries_yr[mcol].isna(), 'Country'].tolist()
            n_ranked = len(ranked)

            if country_mode in ('gas', 'oil'):
                fuel = country_mode
                cols = {
                    'Country': ranked['Country'],
                    M['measure']: ranked[f'{fuel}_exposure'],
                    M['share']: ranked[f'{fuel}_share'],
                    M['dep']: ranked[f'dep_{fuel}'],
                    'Total energy import dependency (%)': ranked['dep_total'],
                    'Renewable share (%)': ranked['ren'],
                }
                st.markdown(
                    f"Ranked by **net {fuel} imports as a share of all energy** = {fuel} share of gross available "
                    f"energy × {fuel} import dependency. EU-27 {selected_year}: {fuel} is "
                    f"**{eu[f'{fuel}_share']:.1f}%** of gross available energy, **{eu[f'dep_{fuel}']:.1f}%** of it "
                    f"is imported (net), so net {fuel} imports are **{eu[f'{fuel}_exposure']:.1f}%** of all energy.")
                # The sign rule stays visible: without it Norway's -2622% or a 0 for Romania reads as an error.
                common.fold_caption("Dependency is shown as published: below 0% means a net exporter, above 100% means imports "
                                    "also refilled stocks. In the product a net exporter counts as 0.", fold=False)
                common.fold_caption(
                    f"Gross available energy is all energy a country has available (production + imports − exports "
                    f"+ stock changes), from Eurostat nrg_bal_c in ktoe; import dependency is Eurostat nrg_ind_id "
                    f"(net imports ÷ gross available energy of that fuel; Eurostat's fuel label: \"{M['fuel']}\"). "
                    f"The product of share and dependency tells how much of a country's total "
                    f"energy supply is {fuel} bought abroad, so a country that imports all its {fuel} but uses little "
                    f"of it ranks low.")
                if fuel == 'gas':
                    common.fold_caption("**Not included:** gas storage levels (EU filling targets under Regulation (EU) 2022/1032 as amended), how "
                               "concentrated imports are by supplier, LNG import capacity, pipeline routes, and how "
                               "gas use splits between power, industry and heating. A country can rank high here and "
                               "still be well protected by storage or diverse suppliers.")
                else:
                    # Shown whole: without it the top of the oil table (Malta) reads as an error (16 Dec 2026 audit:
                    # about 80% of Malta's gross available oil is international maritime bunkers).
                    common.fold_caption("Gross available energy includes fuel sold to ships on international routes "
                               "(maritime bunkers), so bunkering hubs such as Malta, the Netherlands and Belgium rank "
                               "high: about 80% of Malta's oil is ship fuel.", fold=False)
                    common.fold_caption("**Not included:** emergency oil stocks (EU Directive 2009/119/EC; net-importing IEA members "
                               "also hold 90 days of net imports), supplier "
                               "concentration and refinery capacity.")
            else:
                cols = {
                    'Country': ranked['Country'],
                    M['measure']: ranked['ghg_int'],
                    'Renewable share (%)': ranked['ren'],
                }
                st.markdown(
                    f"Ranked by **greenhouse-gas emissions per million euro of GDP at 2020 prices**. "
                    f"EU-27 {selected_year}: **{eu['ghg_int']:.0f} tCO2e per M€**.")
                common.fold_caption(
                    "What it measures: total greenhouse-gas emissions excluding land use and the memo items "
                    "(international aviation and maritime bunkers) (Eurostat env_air_gge, TOTX4_MEMO) divided by GDP in chain-linked volumes (nama_10_gdp, CLV20_MEUR), so a fall over "
                    "time is a fall in emissions per unit of real output, not an effect of inflation. Levels across "
                    "countries are converted at 2020 exchange rates, not purchasing power, which makes lower-income "
                    "economies look more intensive. Renewable share of gross final energy consumption: nrg_ind_ren. "
                    "**Not included:** which emissions are covered by the EU ETS and so priced by EUAs (power, industry, "
                    "aviation, maritime), free allocation and carbon leakage. A broad indicator of how carbon-intensive "
                    "an economy is, not the cost of EUAs to it.")

            # Display column -> load_country_data column, for the provisional flags.
            _col_source = {M['measure']: mcol, 'Renewable share (%)': 'ren',
                           'Total energy import dependency (%)': 'dep_total'}
            if country_mode in ('gas', 'oil'):
                _col_source.update({M['share']: f'{country_mode}_share', M['dep']: f'dep_{country_mode}'})
            cr_df = pd.DataFrame(cols)
            cr_df.index = cr_df.index + 1   # rank
            cr_df.index.name = 'Rank'
            if not_ranked:
                common.fold_caption(f"Not ranked for {selected_year} (Eurostat has no value for at least one input of the "
                           "measure): " + ", ".join(not_ranked) + ".")

            if cr_df.empty:
                st.warning("No country has the Eurostat inputs for this year.")
            else:
                cr_col1, cr_col2 = st.columns([2, 1])
                with cr_col1:
                    st.write(f"**{M['measure']}, {selected_year}: all {n_ranked} countries with data**")
                    col_cfg = {M['measure']: st.column_config.ProgressColumn(
                        M['measure'], format="%.1f", min_value=0.0, max_value=float(cr_df[M['measure']].max()))}
                    # A value Eurostat does not publish (e.g. Turkey's renewable share) shows as "n/a", as in
                    # the detail table; the columns stay numeric, so sorting still works.
                    _num_cols = [c for c in cr_df.columns if c not in ('Country', M['measure'])]
                    cr_df[_num_cols] = cr_df[_num_cols].apply(pd.to_numeric, errors='coerce')
                    cr_view = cr_df.style.format("{:.1f}", subset=_num_cols + [M['measure']], na_rep="n/a")
                    # Provisional values (Eurostat flag "p") get "(p)" in the display only: the cells stay numeric,
                    # so sorting, the ranking and the CSV are unchanged. The ranking column is a progress bar, whose
                    # number format overrides the styler, so its flag is shown next to the country name.
                    for _c in _num_cols + ['Country']:
                        _src = _col_source[M['measure'] if _c == 'Country' else _c]
                        _rows = [i for i, (_, r) in zip(cr_df.index, ranked.iterrows()) if is_provisional(r, _src)]
                        if _rows:
                            cr_view = cr_view.format("{} (p)" if _c == 'Country' else "{:.1f} (p)",
                                                     subset=pd.IndexSlice[_rows, [_c]], na_rep="n/a")
                    # Tall enough to show every country without scrolling (35 px per row plus the header).
                    # placeholder: Streamlit ignores the styler's na_rep for an empty number cell and writes "None".
                    st.dataframe(cr_view, width="stretch", height=(len(cr_df) + 1) * 35 + 3, column_config=col_cfg,
                                 placeholder="n/a")
                    if ctx.is_carbon:
                        # Which countries EUAs cover (European Commission, About the EU ETS, read 2026-10-23).
                        _outside = [c for c in ("Turkey", "Switzerland", "United Kingdom") if c in set(cr_df['Country'])]
                        if _outside:
                            common.fold_caption("The EU ETS covers the EU-27, Iceland, Liechtenstein and Norway; "
                                       + (", ".join(_outside[:-1]) + " and " + _outside[-1] if len(_outside) > 1 else _outside[0])
                                       + (" is" if len(_outside) == 1 else " are")
                                       + " not in it (Switzerland has its own ETS, linked to the EU ETS since 2020).")

                with cr_col2:
                    # Alphabetical options; the default is Germany, the EU's largest gas and oil importer and its largest
                    # emitter, on every page (the top of the oil table is Malta, a bunkering hub, and of the carbon
                    # table Turkey, outside the EU ETS). It does not change with the year slider.
                    _options = sorted(cr_df['Country'])
                    selected_country = st.selectbox("Select Country for Detail", _options,
                                                    index=_options.index(DEFAULT_COUNTRY)
                                                    if DEFAULT_COUNTRY in _options else 0)
                    row = ranked[ranked['Country'] == selected_country].iloc[0]
                    rank = int(cr_df.index[cr_df['Country'] == selected_country][0])
                    st.markdown(f"### {selected_country} ({selected_year})")
                    _p = " (p)" if is_provisional(row, mcol) else ""
                    st.metric(M['measure'], f"{row[mcol]:.1f}{_p}", help=f"Rank {rank} of {n_ranked}; EU-27 "
                              f"{eu[mcol]:.1f}{' (p)' if is_provisional(eu, mcol) else ''}."
                              + (" (p): provisional in Eurostat." if _p else ""))
                    common.fold_caption(f"Rank {rank} of {n_ranked} countries with data.")

                    def _fmt(col, f="{:.1f}"):
                        v = row[col]
                        if v is None or pd.isna(v):
                            return "n/a"
                        return f.format(v) + (" (p)" if is_provisional(row, col) else "")
                    if country_mode in ('gas', 'oil'):
                        fuel = country_mode
                        detail_rows = [
                            (M['share'], _fmt(f'{fuel}_share')),
                            (M['dep'], _fmt(f'dep_{fuel}')),
                            (f"Gross available {fuel} (ktoe)", _fmt(f'gae_{fuel}', "{:,.0f}")),
                            ("Gross available energy, all (ktoe)", _fmt('gae_total', "{:,.0f}")),
                            ("Total energy import dependency (%)", _fmt('dep_total')),
                            ("Renewable share (%)", _fmt('ren')),
                        ]
                    else:
                        detail_rows = [
                            ("GHG emissions excluding land use (kt CO2e)", _fmt('ghg', "{:,.0f}")),
                            ("GDP, 2020 prices (M€)", _fmt('gdp_clv', "{:,.0f}")),
                            ("Renewable share (%)", _fmt('ren')),
                        ]
                    # A two-column table wraps inside the narrow panel, where side-by-side metrics overlap.
                    st.markdown("| Eurostat input | Value |\n|---|---:|\n"
                                + "\n".join(f"| {k} | {v} |" for k, v in detail_rows))

                # Bar chart of every ranked country, shaded by the measure itself.
                fig_cr, ax_cr = plt.subplots(figsize=(14, max(4, 0.28 * n_ranked + 1)))
                vals = cr_df[M['measure']].astype(float)
                shade = plt.cm.Blues(0.3 + 0.7 * vals / vals.max()) if vals.max() > 0 else 'steelblue'
                ax_cr.barh(range(n_ranked), vals, color=shade, height=0.7)
                ax_cr.set_yticks(range(n_ranked))
                ax_cr.set_yticklabels([c + (" (p)" if is_provisional(r, mcol) else "")
                                       for c, (_, r) in zip(cr_df['Country'], ranked.iterrows())], fontsize=9)
                ax_cr.axvline(x=eu[mcol], color='black', linewidth=1, linestyle='--', alpha=0.6,
                              label=f'EU-27: {eu[mcol]:.1f}')
                ax_cr.set_xlabel(M['measure'])
                ax_cr.set_title(f'{M["measure"]}, {selected_year} (Eurostat, all {n_ranked} countries with data)')
                ax_cr.legend(fontsize=8, loc='lower right')
                ax_cr.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig_cr)

                # The same Eurostat inputs for the selected country over every available year.
                trend = (country_df[(country_df['Country'] == selected_country)
                                    & country_df['Year'].isin(country_years)]
                         .sort_values('Year').set_index('Year'))
                trend = trend.drop(columns=['Country']).apply(pd.to_numeric, errors='coerce')
                st.write(f"**{selected_country}: inputs over time, {country_years[0]} to {country_years[-1]}**")

                def _has(*cols):
                    return any(pd.to_numeric(trend[c], errors='coerce').notna().any() for c in cols)

                def _draw_mix(ax):
                    fuel = country_mode
                    ax.plot(trend.index, trend[f'{fuel}_share'], 'o-', color='steelblue', label=M['share'])
                    ax.plot(trend.index, trend[f'{fuel}_exposure'], 's-', color='navy', label=M['measure'])
                    ax.set_ylabel('% of gross available energy')
                    ax.set_title(f'{selected_country}: {fuel} in the energy mix')
                    ax.legend(fontsize=8)

                def _draw_dep(ax):
                    fuel = country_mode
                    ax.plot(trend.index, trend[f'dep_{fuel}'], 'o-', color='gray', label=M['dep'])
                    ax.axhline(100, color='black', linewidth=0.5, linestyle=':')
                    ax.set_ylabel(f'% of gross available {fuel}')
                    ax.set_title(f'{selected_country}: {fuel} import dependency (as published)')

                def _draw_int(ax):
                    ax.bar(trend.index, trend['ghg_int'], color='gray', alpha=0.7)
                    ax.set_ylabel('tCO2e per M€ GDP (2020 prices)')
                    ax.set_title(f'{selected_country}: greenhouse-gas intensity of GDP')

                def _draw_ren(ax):
                    ax.plot(trend.index, trend['ren'], 'o-', color='steelblue')
                    ax.set_ylabel('% of gross final energy consumption')
                    ax.set_title(f'{selected_country}: renewable share')

                # (draw function, columns it needs, what is missing when it has no data)
                if country_mode in ('gas', 'oil'):
                    _panels = [(_draw_mix, (f'{country_mode}_share', f'{country_mode}_exposure'),
                                f"{country_mode} share of gross available energy (nrg_bal_c)"),
                               (_draw_dep, (f'dep_{country_mode}',), f"{country_mode} import dependency (nrg_ind_id)")]
                else:
                    _panels = [(_draw_int, ('ghg_int',), "greenhouse-gas intensity (env_air_gge, nama_10_gdp)"),
                               (_draw_ren, ('ren',), "renewable share (nrg_ind_ren)")]
                _drawn = [p for p in _panels if _has(*p[1])]
                _missing = [p[2] for p in _panels if not _has(*p[1])]
                if _drawn:
                    fig_tcr, _axes = plt.subplots(1, len(_drawn), figsize=(14 if len(_drawn) == 2 else 7, 3.5),
                                                  squeeze=False)
                    for (draw, _, _), ax in zip(_drawn, _axes[0]):
                        draw(ax)
                        ax.set_xticks(country_years)
                    plt.tight_layout()
                    st.pyplot(fig_tcr)
                if _missing:
                    common.fold_caption(f"Eurostat publishes no {' or '.join(_missing)} for {selected_country} in "
                               f"{country_years[0]} to {country_years[-1]}, so no trend is drawn for it.")


# ─── Section 5: Data Export ───
st.subheader("Export Data")

export_df = df_analysis[['Price', 'Compare', 'Volatility', 'Rolling Correlation']].copy()
# CSV headers write EUR for € (Lead decision 1: Excel garbles € in a file without a byte-order mark).


def csv_price_column(ticker, name, unit):
    """'TTF Natural Gas close (EUR/MWh)': the series' name, its kind of price (settlement for the series whose
    statistics use settlements only, common.STATS_SETTLED_ONLY, else close) and its unit, € written EUR."""
    kind = "settlement" if ticker in common.STATS_SETTLED_ONLY else "close"
    return f"{name} {kind} ({unit})".replace('€', 'EUR')


_own_name = ctx.carbon['short'] if ctx.is_carbon else selected_commodity
_own_unit = "EUR" if CHECK_TICKER.endswith((".MI", ".L")) else commodity['unit']
# The comparison's unit is the last item in its label's brackets: "(€/MWh)", "($/barrel)", "(CARB.MI, EUR)".
_cmp_unit = compare_label[compare_label.rfind("(") + 1:].rstrip(")").split(", ")[-1]
export_df.columns = [csv_price_column(CHECK_TICKER, _own_name, _own_unit),
                     csv_price_column(COMPARE_TICKER, compare_name, _cmp_unit),
                     '30-day volatility of daily returns (daily, %)',
                     f'30-day correlation of daily returns with {compare_name}']
export_df.insert(3, '30-day volatility, annualised (daily x sqrt(252), %)', df_analysis['Volatility'] * common.ANNUAL)
export_df['Daily return (%)'] = df_analysis['Returns'] * 100
if IS_BRENT:
    export_df['Brent roll day (left out of the Large 1-day change and Large 5-day change checks)'] = \
        export_df.index.isin(brent_rolls)
st.download_button(
    label=f"Download {selected_commodity} prices and checks data (CSV)",
    data=export_df.to_csv(),
    file_name=f"{selected_commodity.lower().replace(' ', '_')}_market_data.csv",
    mime="text/csv"
)

headlines_export_box = st.container()   # the headlines download, filled at the end with the headlines

if not cr_df.empty:
    # Ranked table plus the raw Eurostat inputs behind it, so every number can be recomputed.
    raw_cols = {'gas': ['gae_gas', 'gae_total', 'dep_gas', 'dep_total', 'ren'],
                'oil': ['gae_oil', 'gae_total', 'dep_oil', 'dep_total', 'ren'],
                'carbon': ['ghg', 'gdp_clv', 'ren']}[country_mode]
    raw_names = {'gae_gas': 'Gross available gas (ktoe, nrg_bal_c G3000)',
                 'gae_oil': 'Gross available oil (ktoe, nrg_bal_c O4000XBIO)',
                 'gae_total': 'Gross available energy, all products (ktoe, nrg_bal_c TOTAL)',
                 'dep_gas': 'Gas import dependency (%, nrg_ind_id G3000)',
                 'dep_oil': 'Oil import dependency (%, nrg_ind_id O4000XBIO)',
                 'dep_total': 'Total energy import dependency (%, nrg_ind_id TOTAL)',
                 'ren': 'Renewable share (%, nrg_ind_ren REN)',
                 'ghg': 'GHG emissions excluding land use (kt CO2e, env_air_gge TOTX4_MEMO)',
                 'gdp_clv': 'GDP (M€ 2020 prices, nama_10_gdp CLV20_MEUR)'}
    cr_export = ranked[['Country', mcol] + raw_cols].rename(columns={mcol: M['measure'], **raw_names})
    eu_export = pd.DataFrame([eu])[['Country', mcol] + raw_cols].rename(columns={mcol: M['measure'], **raw_names})
    # Which of the row's values Eurostat flags as provisional ("p"), by the column names above.
    _prov_names = {**raw_names, mcol: M['measure']}

    def _prov_list(r):
        return "; ".join(_prov_names[c] for c in [mcol] + raw_cols if is_provisional(r, c))
    cr_export['Provisional values (Eurostat flag p)'] = [_prov_list(r) for _, r in ranked.iterrows()]
    eu_export['Provisional values (Eurostat flag p)'] = [_prov_list(eu)]
    cr_export.insert(0, 'Rank', range(1, len(cr_export) + 1))
    eu_export.insert(0, 'Rank', 'reference')
    cr_export = pd.concat([cr_export, eu_export], ignore_index=True)
    cr_export.insert(1, 'Year', selected_year)
    st.download_button(
        label=f"Download Country Exposure Data ({selected_year}, CSV)",
        data=cr_export.to_csv(index=False),
        file_name=f"country_{country_mode}_{selected_year}.csv",
        mime="text/csv"
    )


# ─── Headlines, filled last ───
def render_recent_news():
    """The commodity's headline list, under its heading, when at least NEWS_MIN_MARKET kept headlines are about the
    market; else one dated line and no heading. Returns the headlines shown."""
    filter_note = (f"US stories are kept for {selected_commodity}, a US contract, and the filter does not require a "
                   "European subject" if KEEP_US else
                   "for TTF the headline must name a European place or a European gas name such as TTF, Gazprom or "
                   "Qatar" if IS_GAS else
                   "for carbon the headline must name a European place or the EU carbon market, such as EU ETS, EUA or "
                   "CBAM" if ctx.is_carbon else
                   "the filter drops US domestic stories; it does not require a European subject")
    arts, err, old = gdelt_try(news_data.gdelt_query(commodity['news_query']), NEWS_DAYS)
    # Newest first from GDELT; the caps keep one site from filling the list.
    rows, seen, per_site = [], set(), {}
    for a in arts:
        k = dedup_key(a['title'])
        if not k or k in seen or per_site.get(a['domain'], 0) >= PER_SITE_CAP:
            continue
        # A commodity keyword in it, no US-domestic story (except US contracts).
        if not is_relevant(a['title'], commodity_kw_re, gas=IS_GAS, keep_us=KEEP_US):
            continue
        if IS_GAS and not is_european_gas(a['title']):
            continue
        if ctx.is_carbon and not is_european_carbon(a['title']):
            continue
        seen.add(k)
        per_site[a['domain']] = per_site.get(a['domain'], 0) + 1
        rows.append(a)
        if len(rows) >= MAX_HEADLINES:
            break
    if usable_list(rows):
        st.subheader("Recent Headlines")
        st.caption(f"{selected_commodity} headlines from the last {NEWS_DAYS} days, newest first; listed for context, "
                   "not scored.")
        news_date_note()
        st.markdown(headline_list_md(rows))
        # Saved headlines carry their time on a line of its own, so the shortened note cannot hide it.
        if old:
            common.fold_caption(old, fold=False)
        common.fold_caption(f"{len(rows)} of the {len(arts)} headlines GDELT returned for this search, at most "
                            f"{MAX_HEADLINES} and at most {PER_SITE_CAP} per site, duplicates removed ({filter_note}). "
                            + GDELT_NOTE)
        return rows
    why = err or (f"{sum(about_market(a['title']) for a in rows)} of the {len(arts)} headlines GDELT returned are "
                  f"about the market, fewer than {NEWS_MIN_MARKET}")
    st.caption(f"Headlines: no list this week ({why}; searched {pd.Timestamp.now(tz='Europe/Berlin'):%d %b %Y %H:%M} "
               "Berlin time).")
    return []


news_wait.empty()
with news_box:
    news_rows = render_recent_news()
if news_rows:
    headlines_export_box.download_button(
        label="Download Recent Headlines (CSV)",
        data=pd.DataFrame([{'Headline': a['title'], 'Site': a['domain'], 'Source country (GDELT)': a['country'],
                            'Seen by GDELT (Berlin time)': f"{_berlin(a['seen']):%Y-%m-%d %H:%M}", 'Link': a['url']}
                           for a in news_rows]).to_csv(index=False),
        file_name="recent_headlines.csv",
        mime="text/csv"
    )
