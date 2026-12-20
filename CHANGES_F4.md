# CHANGES_F4: Risk page, from the page header through GARCH

Base 62b78f3, branch fx-F4. Tests: `python3 -m pytest -q`: 437 passed, 1 skipped (new file tests/test_f4_risk_top.py,
18 tests; one assertion updated in tests/test_diesel_copper.py). Page runs (run2.py, data to 18 Dec 2026, run on 20 Dec):
Brent, Diesel, TTF, WTI, Copper, Carbon: 0 exceptions. Charts were also saved and looked at (price chart for diesel,
TTF and carbon; crack; diesel and TTF curves).

## 1. Events (r/24, r/01, r/02, r/05)
views/risk.py, events block (`macro_events`, `group_events`). Each new date has its source in a code comment; each was
checked with a web search or fetch on 20 Dec 2026. Events are dated by the settlement they moved.
- Oil and gas: 2026-03-10 Trump "very complete" (Semafor 9 Mar, Fortune 10 Mar 2026), 2026-07-08 ceasefire over (World
  Oil, Axios 8 Jul 2026), 2026-07-13 US reinstates Hormuz blockade (World Oil, MarketWatch 13 Jul 2026), 2026-11-02
  US-Iran peace talks with Qatar (Nation Thailand, political.org 2 Nov 2026).
- Oil only: 2020-03-09 Saudi price war (Fortune, World Oil 9 Mar 2020), 2020-04-20 WTI -37.63 (S&P Global Platts 20 Apr
  2020, CFTC staff report). 09-08 label corrected to "Saudi pipeline hit 10 Sep". For oil, 03-02 now reads "IRGC
  official: Hormuz closed; Qatar halts LNG" (r/02 #11).
- Diesel: 2026-07-08 reads "Ceasefire over; Russia bans diesel exports" (r/24 #8).
- Gas only: 2022-06-14 Gazprom cuts Nord Stream 1 (Bloomberg 14 Jun 2022, Interfax 15 Jun), 2022-08-26 TTF record high
  (Argus 28 Aug 2023), 2026-10-28 TTF tops €100/MWh (S&P Global, GMK Center). The 2023-02-15 correction-mechanism
  event is removed (r/24 #6).
- Carbon only: 2026-02-12 Merz (S&P Global 12 Feb 2026), 2026-07-17 Commission ETS review proposal (ICAP 17 Jul 2026),
  2026-11-13 deal on about 121m extra free allowances, reached on the evening of 12 Nov after the ICE close (Eunews 13
  Nov 2026), so it is dated 13 Nov, the settlement it moved (CARB.MI -2.5%).
- `_event_of` now looks only in the page's own group (r/24 #10). Copper label starts lower case.
Test: test_events_in_their_group_only, test_event_names_come_from_the_page_group.

## 2. Event labels (r/36, r/02)
Price chart: a dashed line and a small number above the plot (stacked when close), and a list under the chart.
Page: "Events: **1** 09 Mar 2020 Saudi price war after OPEC+ talks fail (6 Mar) · **2** 20 Apr 2020 WTI settles at
-37.63 · ..." Test: test_events_are_numbered_under_the_chart_not_written_on_it.

## 3. Max daily loss (r/26, r/27, r/17)
views/risk.py VaR block. The worst day names its event (own group). On a roll day (Brent, diesel) the tile leads with
the worst day that is not a roll day and gives the roll day in the caption. The long Brent ⚠️ paragraph is replaced.
Page (Brent): "Max daily loss, excluding roll days -13.29%" / "on 08 Apr 2026, US-Iran ceasefire (announced 7 Apr);
roll day 01 Apr 2026: **-14.52%**; full period (Jan 2020 to Dec 2026): **-24.40%** on 21 Apr 2020".
WTI full period: "**-24.59%** on 09 Mar 2020, Saudi price war after OPEC+ talks fail (6 Mar)". TTF: "on 10 Mar 2026,
Trump: Iran war "very complete" (9 Mar)". Carbon: "on 12 Feb 2026, Merz calls to revise the ETS".

## 4. VaR without roll days (r/17, r/03, r/04)
common.without_roll_days. Raw VaR kept. VaR 99% caption: Brent "...; without the 13 roll days: **-10.25%**", diesel
"...; without the 12 roll days: **-9.81%**". The roll-day note is in the folded "How VaR and ES are calculated".
Test: test_without_roll_days.

## 5. Forward curve on one day, spread a month ago (r/03, r/21, r2/51, r2/50)
common.curve_one_day, common.curve_month_ago, forward_curve (downloads 45 days, adds 'Ago day', 'Ago price').
When half the contracts or either end of the spread are behind the latest day, the curve, front tile and spread all
use the closes of the common day. The table shows that close and the latest price. Rule exception: when one thin
contract inside the curve lags (TTF Mar 27, one trade on 16 Dec), the latest prices are drawn and that point is
hollow, so the whole curve is not pulled back two days. Checked with a patched Brent curve (8 of 12 one day behind):
"17 Dec 2026, Front month (Feb 27) 88.02", spread help "Feb 27 88.02 minus Jan 28 72.88, both of 17 Dec."
Spread change, same two contracts: Brent "18 Nov, same two contracts: +13.59 (steeper now)" against +15.14; diesel
"+0.7074 (flatter now)" against +0.3958; WTI "+10.83 (little changed)". Diesel prices in table and labels now use 4
decimals. Tests: test_curve_one_day_rule, test_curve_month_ago_same_contracts.

## 6. Diesel against Brent on one axis (r/36)
Price chart: diesel x 42 in $/barrel on Brent's axis. Legend "Diesel (NY Harbor ULSD) ($/barrel, x 42 gallons)".
Test: test_diesel_drawn_in_barrels_on_brent_axis.

## 7. Crack spread (r/22, r/36, r/04)
common.on_rule_front, common.crack_roll_days, common.value_ago. Each leg is the front month by the exchange rule. When
a series has moved early (BZ=F to Mar 27 on 17 Dec, HO=F to Feb 27 on 18 Dec), that day uses the front contract's
own close. Black dots mark each leg's last trading day and the day after. Page: "**50.07 $/barrel** on 18 Dec 2026,
diesel Jan 27 against Brent Feb 27 · a month ago 74.89 (18 Nov) · pre-war level 33.38 (Oct to Dec 2025 median) ·
last 12 months 26.33 to 114.52 · 86th percentile of all days since Jan 2017". Tests:
test_crack_roll_days_hold_both_legs, test_crack_legs_on_the_rule_front.

## 8. Copper header; price position for all (r/06, r/12, r/23, r/40, r2/51)
common.hg_contracts, hg_header_note, hg_expiry, show_price_header (copper branch; it now returns the header's price
and day), price_position, price_position_line. New finding: from 18 Dec, Yahoo's settled HG=F row is Mar 27 (5.4500 =
HGH27), while Dec 26 trades until 29 Dec. The old label said "Dec 26" and the 1-day change spliced two contracts. Now:
"Settlement, Mar 27 contract (18 Dec) 5.4500", 1-day -0.57% (Mar 27's own), with the caption "Yahoo Finance's series
shows the Mar 27 contract on 18 Dec; the front month, Dec 26, is in its delivery month, trades until 29 Dec and settled
5.3830. The changes above are the Mar 27 contract's own." When HG=F still shows the front month in its delivery month,
the caption gives the most active contract by volume, for example Mar 27 at 5.2930 on 16 Dec (tested).
Price position on every Risk page, using the volatility heading's reference name. TTF: "Price on 18 Dec: 31% below
the 12-month high (103.94, 30 Oct 26), 162% above the low (27.40, 05 Jan 26), 131% above the pre-war level (median
close of Oct to Dec 2025, 31.09)." Copper uses "the Oct to Dec 2025 level". Tests: test_value_ago_and_price_position,
test_copper_expiry_and_header_note.
Note: show_price_header is shared, so the copper label and caption change on the Market page too.

## 9. TTF front contract's last trading day (r2/50)
Seasonal curve column: "Front month Jan 27: last trading day 30 Dec 2026." (help gives the rule; squeeze warning
inside 3 business days). EXPIRY_RULES gains a "TTF" entry.

## 10. CMO sentence (r/25)
views/risk.py diversification note: "is associated with ...; this connectedness (an index from 0 to 100) averaged about
43 ... against about 32 at other times. The groups driving it differ across episodes, but industrial metals were net
transmitters in all four." It is two sentences because test_stress forbids semicolons in that section. Source: r/25's
quotes of CMO pp. 49 and 53, and the World Bank press release of 28 Oct 2026 (opened). I could not open the PDF.

## 11. Methodology wording for hypothetical shocks (r/37)
Sidebar: "10-day moves sized from the worst 10-day move in the data ([W]); for an instrument with a short history, the
larger of that and Brent's severity in standard deviations ([B]); other legs of a narrative scenario at their
conditional mean ([C])."

## 12. Carbon start line; matrix dates (r2/49, r2/45, r/01)
common.CARBON_CANDIDATES note: "The ETC's series here starts on 1 Sep 2021". Matrix: "**02 Sep 2021 to 17 Dec 2026**
(1,303 days with a return in all four series)". The 30-day window now ends on the last day all four series have a
return, not on an oil-only live row.

## Also fixed in my sections
- The note "When the latest 30-day window contains a roll day, the line ... at the top" is no longer shown on copper,
  where it was untrue (r/06 #5).

## Not done, or open
- WTI header against the curve front coming from two separate cached downloads (r/21 #2). They agree on today's
  settled data; not changed.
- Copper's 30-day volatility, VaR and GARCH still use HG=F with the 18 Dec Dec-to-Mar splice (+0.71% against Mar
  27's own -0.57%). Copper is not in the roll check. The effect is small. The GARCH "Day 1" line quotes +0.71%.
- Price position uses the continuous series, so a 12-month low can be another contract (copper's low of 5.2225 is
  Dec 26; Mar 27 was 1.35% higher that day). The docstring says so; the page does not.
- "slightly" in the ES-below-VaR99 note is unchanged: the helper is shared with F5's stress section.
- 2026-07-17 is dated by publication day: CARB +0.56% that day, +4.4% on 20 Jul. If the market move is meant, 20 Jul
  would be the date.
- Visible words: the price position line, the event list, the crack direction and the month-ago spread add text
  (items 2, 5, 7 and 8 ask for these numbers). The Brent roll-day paragraph (about 70 words) is gone, and the chart no
  longer carries labels.
