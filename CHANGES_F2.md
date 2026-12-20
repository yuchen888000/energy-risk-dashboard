# CHANGES F2 (Market page, headlines, country default, To watch)

Branch fx-F2, base 62b78f3. Tests: `python3 -m pytest -q` 447 passed, 1 skipped (was 419 + 1). Pages run with
run2.py on 20 and 21 Dec 2026: Market TTF, WTI, Brent, diesel, carbon, copper, 0 exceptions each
(/tmp/F2/m_*.txt). GDELT did not answer from this machine during the runs (timeout or rate limit), so the headline
list itself was not seen on the page; its paths are covered by tests.

## 1. Load time and news (r/32 #8, r/36 #5, r2/54 #2)
- news_data.py: `TIMEOUT_S = 10`; `fetch` remembers a failure for `FAIL_CACHE_S = 600` per query (`_failed`, `_fail`)
  and raises it again without calling GDELT; the last good answer is kept in memory and in
  `data/news_last_good.json` (`_save`, `_read_file`, `last_good`), so a restart keeps it. File is in .gitignore.
  Reasons in words: "GDELT did not answer within 10 seconds", "GDELT could not be reached", "GDELT limited the
  request rate".
- views/market.py: the two headline blocks keep their place on the page but are filled at the end of the script
  (`st.container` placeholders `country_news_box`, `news_box`, `headlines_export_box`; `render_country_news`,
  `render_recent_news`). The statistical checks and the AI summary no longer wait for GDELT. Page run with both
  GDELT calls timing out: about 38 s in total, checks shown before the headlines.
- Headline list shown only when at least 3 kept headlines are about the market (`_MARKET_TERMS`, `about_market`,
  `usable_list`, `NEWS_MIN_MARKET = 3`); otherwise one dated line, e.g.
  "No usable headlines this week (GDELT did not answer within 10 seconds; searched 20 Dec 2026 23:28 Berlin time)."
  The old "Only N headlines this time" warning and "Check another news source" lines are gone.
- Tests: tests/test_f2_market.py `test_list_shown_only_with_three_market_headlines`,
  `test_failure_remembered_for_ten_minutes`, `test_last_good_survives_a_restart`, `test_market_page_wiring`;
  tests/conftest.py gives each test its own last-good file. tests/test_news_data.py messages updated.

## 2. Filter fixes (r/32 #2 #5 #6 #7, r/39 #2, r/10 #5)
views/market.py, headline block:
- cartel: dropped only when it is not OPEC or "oil cartel" (`_OPEC_CARTEL`).
- thefts and smuggling kept with tankers, sanctions or a force majeure (`_MARKET_WORD`).
- "shale" counts as a keyword only next to an oil word (`_SHALE`, `_SHALE_OIL`): the "Alum Shale" drilling release
  is dropped.
- a headline that opens with the commodity is not dropped by the stock-market rules (`_COMMODITY_LEAD`, split of
  `_EQUITY_MARKET` and `_FUND`): "Copper Rebounds as Tech Stocks Rally" kept; "Copper stocks rally on Fed cut hopes"
  still dropped.
- TTF: Qatar, Qatari, QatarEnergy, Hormuz count as European gas names (`_EUROPE_GAS`).
- retail pump prices per litre dropped (`_RETAIL_LITRE`): "Govt cuts petrol price by Rs5; diesel by Rs4 per litre".
- Tests: `test_filter_on_real_headlines` (15 real or audit headlines), `test_crime_rule_keeps_force_majeure_and_tanker_smuggling`.
  All 72 earlier filter tests still pass.

## 3. Default country and diesel table (r/08, r/09, r/10, r/34)
- `DEFAULT_COUNTRY = "Germany"` on every page with a country table (the old top-ranked default and the carbon
  exclusion code are removed). Page: "### Germany (2025)".
- Diesel: "This table is dependency on crude oil and all oil products together, not on diesel alone."
- Test: `test_market_page_wiring`.

## 4. Statistical checks (r/07 #1 #8, r/18 #1 #2, r/27, r/33 #4 #5 #6, r/31 #6)
- The "Large daily loss" row (2x VaR99, never fired) is replaced by two rows, both directions, over the 3-year
  window (`n_day_changes`, `change_check`, `rank_words`; `MOVE_LO_PCT, MOVE_HI_PCT = 1, 99`; Brent roll days left
  out, a 5-day change that contains one too). WTI page:
  "Large 1-day change | 1-day change below -7.69% or above +6.78% (1st or 99th pct) | -0.32% (the 42nd percentile) | No | 14 of 252".
  Past firings go in one NOTE box with event names (item 5).
- GARCH rows use `_ann_pair` (one decimal when the annualised figures round the same).
- Risk page's forecast as reference (`common.fit_garch(returns_clean, avg_vol)`, as views/risk.py): TTF page
  "The Risk page's day-10 GARCH forecast is 79% ann. (4.97% daily): it is fitted from 03 Jan 2020, this check on the
  3 years only." The same sentence in the folded notes was removed.
- alpha below 0.01 (`garch_is_flat`, `GARCH_MIN_ALPHA`): copper page shows
  "n/a (alpha 0.000: the fit does not react to new returns)" in both GARCH rows, days fired n/a; the AI gets no
  GARCH forecast then.
- AI prompt: the daily-loss field is now the change checks (`_change_txt`, field "Change checks and contract rolls").
- Checks intro shortened: "Each check compares 18 Dec 2026, ..., with this commodity's own 3 years up to that day,
  and counts the days it fired in the 252 trading days from ...".
- Tests: `test_change_check_both_directions`, `test_five_day_changes_compound_and_skip_rolls`, `test_flat_garch_rule`.

## 5. 08 Apr event name (r/08 #3, r/10 #3)
- `risk_page_events` reads the Risk page's own event table (views/risk.py block from `macro_events = {` to
  `st.subheader("Price Trends`, with its group filter), and `day_words` names the event of a named day, or says the
  day is on or after an expiry. WTI page NOTE: "Largest -16.41% on 08 Apr 2026: US-Iran ceasefire (announced 7 Apr).
  Last -8.29% on 04 Nov 2026." The old "is not a WTI expiry day" sentence is gone.
- Test: `test_events_are_the_risk_page_events`. If the Risk workstream renames those two markers, this test fails
  (the page would then show no event names, not an error).

## 6. "Is this move unusual?" at the top (r/07, r/29)
- One line under the price (`unusual_sentence`), from the price header's own 1-day and 5-day changes
  (common.show_price_header now stores them in `core['header_moves']`, one hunk). Carbon page:
  "**Is this move unusual? No.** The 1-day change (+4.68%) is at the 98th percentile of 1-day changes, the 5-day
  change (+2.80%) is at the 76th percentile of 5-day changes over the 3 years to 17 Dec 2026. Unusual here means
  beyond the 1st or 99th percentile."
- Test: `test_unusual_sentence`.

## 7. To watch lines (r/35, r2/46), checked 20 Dec 2026
common.py `WATCH = {ticker: (checked, last day shown, text)}`, `watch_line(ticker, today=None)` hides a line after
its last day. Sources in code comments.
- TTF (to 31 Dec 2026): "EU gas storage was 55.7% full on 19 Dec, down from 64.5% on 30 Nov (GIE AGSI+). The EU ban
  on all Russian LNG imports applies from 1 Jan 2027. ..." Storage read directly on agsi.gie.eu (EU row, gas days
  19 Dec and 30 Nov, both marked estimated). No year-ago figure: the history table did not render it.
- Brent (to 20 Jan 2027): IEA OMR 11 Dec 2026 (17.8 mb/d, 28% below pre-war), next report 20 Jan 2027 (IEA
  schedule). The 2027 surplus figures from r/35 (2.5 against 3.8 mb/d) are NOT used: not on the IEA page I read.
- WTI (to 29 Dec 2026): EIA series WCESTUS1, 422.5m in the week to 11 Dec, -2.1m; five-year average computed from
  the same series (1.2% below). EIA schedule: no change in late December.
- Diesel (to 29 Dec 2026): EIA WDISTUS1 113.3m, +0.6m, 4.6% below the five-year average; Russian producer ban to
  31 Jan 2027 (Enerdata, Financial Express, searched again).
- Carbon CARB.L (to 7 Jan 2027): EEX calendars (last 2026 auction 14 Dec, 2027 starts 7 Jan at 2,215,500), 14 Dec
  price 80.86 EUR/t from the EEX auction report, MSR 190,494,202 (Commission Communication C/2026/2957).
- Copper (to 31 Dec 2026): proclamation dates; Federal Register API on 20 Dec: no presidential document on copper
  since 1 Nov 2026. COMEX against LME: no public LME price to cite, so no premium is given.
- Tests: tests/test_watch.py `test_no_watch_entry_is_past_its_last_day` (fails once a line is past its last day),
  `test_watch_entries_are_well_formed`, `test_watch_line_hidden_after_its_last_day`; test_diesel_copper updated.

## 8. To watch under the price (r/06, r/12)
- Shown right after the "Is this move unusual?" line, before the country section; the old line after the headlines
  is removed. The Risk page call is unchanged (views/risk.py is not mine).

## Words on the page
Added: the "Is this move unusual?" line (about 45 words) and four new To watch lines (items 6 and 7 ask for them).
Removed or shortened: the checks intro (about 20 words fewer), the "Only N headlines" warning, "Check another news
source", "The page asks again on the next run", the diesel table caption, the 2x VaR99 loss row text and its long
NOTE wording, and the Risk-page GARCH sentence that is now a number.

## Not done, or needs Rachel's decision
- WTI and diesel lines carry a weekly EIA number: their last day is 29 Dec 2026, and test_watch fails from 30 Dec
  until someone updates them. Hand-update every week, or fetch EIA automatically (no key needed): her choice (r/35 §5).
- TTF storage line: same, last day 31 Dec 2026. AGSI+ API needs her own free key if it should be automatic.
- The headline list was not seen with real GDELT answers on this machine (timeouts and 429).
- Brent/WTI correlation roll days (r/33 #1, r/39 #1) and settlement-only rows for Brent and WTI (r/33 #2): not in
  this workstream.
- Shared files touched: common.py (show_price_header: one hunk storing `core['header_moves']`; WATCH and
  watch_line), .gitignore (two lines), tests/conftest.py (new).
