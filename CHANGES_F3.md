# CHANGES F3: data loading and statistics (common.py)

Branch fx-F3, base 62b78f3. Tests: `python3 -m pytest -q` gives 440 passed, 1 skipped (419 before; 21 new tests in
tests/test_f3_data.py, fixture tests/data/oil_2026.csv = yfinance BZ=F and CL=F closes, 1 May to 17 Dec 2026).
Pages checked with run2.py and a fault-injection copy of it (/tmp/F3/fi/fi.py: empty Yahoo answers, frozen clock,
past end date, positions): Risk Brent, Market Brent (clock frozen at 18 Dec 13:30 Berlin), Risk WTI with a WTI+Brent
book, Risk TTF with EURUSD=X empty, BZ=F empty and all of Yahoo empty, Power with all of Yahoo empty, Market WTI with
end date 21 Apr 2020. 0 exceptions in every run.

## 1. Settled rows for oil statistics
- Changed: common.py `STATS_SETTLED_ONLY = SETTLED_ONLY + ("BZ=F", "CL=F")`; `settled_only` now uses it, so
  `_raw_close`, `load_close` and `compute_core` (30-day vol, percentile, pre-war multiple, VaR, GARCH input,
  Market checks via `three_year_reference`, correlations, book, crack spread, price chart) use settlements only.
  `SETTLED_ONLY` (header label "Settlement") is unchanged, so the WTI and Brent header keeps its live price:
  `compute_core` returns `header_price` (live row for BZ/CL, settlements for HO/HG) and `show_price_header` reads it.
- Effect, 16 Dec data: Brent 45.9%, WTI 44.6% (were 39% with the 17 Dec live row). Test
  `test_oil_vol_from_settlements_on_17_dec` (clock 17 Dec 13:30 Berlin, real closes) and
  `test_compute_core_header_keeps_live_row_statistics_do_not`.
- Page (Market Brent, clock frozen 18 Dec 13:30): header "Latest price, Feb 27 contract (18 Dec) 90.02 $/barrel";
  checks "Is anything statistically unusual on 17 Dec 2026 ..."; "Brent Crude Oil 30-day volatility: 41% annualised".
- Side effects to know: between New York 00:00 and 05:00 (06:00 to 11:00 Berlin) the day before's row is
  'unsettled', so oil statistics end one day earlier in those hours (as diesel and copper already do). Risk
  `ttf_row_late` and Power `_gas_late` now compare TTF with settled Brent rows only.
- Not done: TTF=F stays outside the rule (the brief named only BZ and CL). If Yahoo writes a live TTF row in US
  hours, TTF statistics still include it. One line to add "TTF=F" to `STATS_SETTLED_ONLY` if F-integration wants all
  six on one basis; the Power page reads TTF through `load_close` and would then lose its live TTF price.

## 2. Oil-oil correlation without roll days
- Changed: `corr_roll_days(ticker, compare, index, compare_index)` (new): each leg's rule roll days (Brent
  `brent_roll_days`; WTI and ULSD `rule_roll_days`, expiry day and the day after) when both legs are BZ=F, CL=F or
  HO=F. `rolling_corr(..., exclude=)` and `three_year_reference(..., exclude=)` leave those days out;
  `compute_core` applies them to the 30-day line, the latest figure and its window, `Compare_Returns` (so the
  full-period figure and the Risk page's "common days" count) and the Market 3-year range. New core keys:
  `corr_roll_days` (in range), `corr_window_roll_days` (in the latest 30-day window).
- Effect, 16 Dec: Brent-WTI 30-day 0.89 to 0.97; full period 0.89 to 0.94; Market 3-year 5th to 95th range
  0.93 to 1.00 (was 0.84 to 0.99). Diesel-Brent 30-day 0.88, full period 0.79. About 36 days a year are left out
  for Brent-WTI (249 days from Jan 2020 to 16 Dec 2026). Tests `test_brent_wti_corr_without_roll_days_on_16_dec`,
  `test_compute_core_leaves_roll_days_out_of_every_correlation`, `test_corr_roll_days_only_for_two_oil_futures`.
- Page (Risk Brent, 18 Dec data): "Correlation vs WTI Crude Oil 0.94", help "(1,502 common days)", "last 30 days:
  **0.95**".
- For F-integration: the page does not yet say roll days are left out. Suggested, replacing nothing longer: in the
  Risk correlation help "... (1,502 common days; contract roll days of either oil left out)"; in the Market
  correlation rule cell "30-day corr, roll days left out, outside ...". Use `len(core['corr_roll_days'])` if a count
  is wanted. The 4x4 matrix (returns_panel) is unchanged and still includes roll days (r2/45 #1).

## 3. attrs crash (book of WTI and Brent only)
- Changed: `_column(batch, name)` returns a column without the download's attrs; used by `_download_close`,
  `_raw_close`, `compute_core`, `header_contract`. Nothing read attrs from a column (all readers use
  `shared_download(...).attrs`).
- Tests `test_columns_carry_no_attrs_and_concat_works`, `test_replay_fixed_with_wti_and_brent_only`.
- Page: Risk WTI with TTF 0, carbon 0, WTI +10, Brent -10: 0 exceptions; "Worst scenario on this page: Brent Crude
  Oil rise (single factor, 10 days), book P&L -€6.01m".

## 4. Empty Yahoo series
- Changed: `_empty_close()` (empty series on a DatetimeIndex) everywhere an empty series was built; `_slice` returns
  it for any empty input. `_download_batch`: an exception or empty answer for a series with a saved copy (TTF) now
  goes on to the saved copy instead of returning nothing (r2/43 #1, Power page).
- New flag for pages: `series_status(ticker, start, end)` gives state 'failed' (Yahoo returned nothing), 'after'
  (first price after the end date), 'before', 'short' (< 31 prices) or 'ok'; `status_reason(...)` gives the words
  ("Yahoo Finance returned no prices", "no prices before 02 Sep 2021", "only 12 prices in the selected range").
- Tests `test_slice_of_an_empty_series`, `test_empty_download_gives_empty_dated_series_and_a_status`,
  `test_series_status_before_first_price`, `test_empty_yahoo_answer_falls_back_on_the_saved_copy`.
- Pages: Risk TTF with EURUSD=X empty, with BZ=F empty, with all of Yahoo empty; Power with all of Yahoo empty:
  0 exceptions (were TypeError per r2/43). Power, all empty: "Clean spark spread for delivery on Mon 21 Dec 2026",
  gas from the saved copy.
- For F-integration / F5: the Risk and Market "Please select a longer time range" message (r2/43 #5, r2/44 #5) can
  switch on `series_status(...)['state']` to say the real reason. Not done here (page text).

## 5. Carbon fallback named, rechecked every 5 minutes
- Changed: `resolve_carbon_benchmark` now = `_carbon_primary()` (CARB.L, cached 1 hour, raises on fallback so a
  fallback is never stored there) else `_probe_carbon()` (cascade, cached `CARBON_RECHECK_SECONDS` = 300 s; CARB.L
  asked twice before a proxy). `carbon_fallback_line(carbon)` gives the line; `context(warn_carbon=True)` shows it
  as one `st.warning` per page. A carbon selection made under another benchmark now stays on carbon instead of
  switching to TTF (r2/43 #4). views/power.py line 57: `common.context(warn_carbon=False)` (the one line I changed
  outside common.py: Power prices carbon from EEX).
- Tests `test_carbon_fallback_is_named_and_not_kept_for_an_hour`, `test_icln_fallback_says_it_is_not_a_carbon_price`.
- Page (all of Yahoo empty): "⚠️ Yahoo Finance returned no `CARB.L` prices, so carbon on this page is Clean Energy
  Proxy (ICLN), a clean-energy equity fund, not a carbon price. `CARB.L` is tried again every 5 minutes."
- For F-integration: the Market and Risk pages also print "Carbon benchmark: **{name}**. {note}" right under it;
  when the warning shows, that caption repeats it and could be dropped.

## 6. Book legs without data
- New: `missing_book_legs(start, end, positions, carbon_short, carbon_ticker)` gives
  [dict(name, ticker, position, reason)] for held legs (non-zero position) that `book_returns_panel` leaves out:
  too few prices (reason from `status_reason`) or, for USD legs, no EUR/USD.
- Tests `test_missing_book_legs_names_a_held_leg`, `test_missing_book_legs_without_eurusd`.
- For F5: the Risk page builds number inputs only for `book_panel.columns`, so a missing leg has no input. Pass
  `{n: st.session_state.get(f"pos_{n}", _defaults[n]) for n in book_panel_tickers(...)}` as `positions`, show one
  warning naming each leg and its € position, and withhold the limit verdict while a held leg is missing (r2/43 #2).
  Not wired on the page by me.

## 7. One price per contract per page (header and curve)
- Changed: `forward_curve` is no longer cached itself; its downloads are (`_curve_download`, `_hourly_bars`,
  `_saved_for_curve`). Every contract the header's shared download holds (`_batch_contracts`: two months before to
  five after, so always the front) is taken from that download, with the curve's own download only for days the
  shared one lacks. Header and curve front now read the same cached object in a run. `today` defaults to the Berlin
  date (`_download_day`), as the shared download does. A TTF contract that only the saved copy behind the shared
  download has keeps the note "from the saved copy".
- Test `test_curve_front_is_the_header_download`.
- Page (Risk Brent): header "Latest price, Feb 27 contract (18 Dec) 90.02 $/barrel", curve "Front month (Feb 27)
  90.02 $/barrel".
- Not covered: diesel and copper headers show settlements (SETTLED_ONLY) while the curve front can show the live row
  of the same download (r/40 #4: 3.2417 against 3.3418). Same fetch now, but two rows; that is a labelling choice for
  the page (write the curve front's date and state, or plot the settlement), not a second fetch.
- Edge: a start date before 2017 gives the header a different shared download from the curve's (_DATA_START key).

## 8. "Last hour traded" counts only bars with volume
- Changed: `_last_hours` and `_front_move_since` use `_traded_bars` (hourly bars with Volume > 0) from one cached
  hourly download. Test `test_last_hours_skips_zero_volume_bars`.
- Page (Risk Brent, Contracts used): BZU27, BZX27, BZF28 now "n/a" (only zero-volume quote bars in 5 days),
  BZN27 "17 Dec 22:00".
- r2/54 item 1 (TTFH27: a later settlement written into the bar of the last trade day): not done. From daily data
  alone it cannot be told apart from a normal settlement that differs from the last trade (r2/54 found it only via
  `info['regularMarketTime']` and a second download that disagreed). A reliable check needs a second source (CME or
  ICE Endex settlements). Left as is; Rachel's or F-integration's call.

## 9. Prices at or below zero
- Statistics already left out every return starting or ending at a price <= 0 (`simple_returns`); unchanged.
- Changed: header. `pct_change_defined(last, before)` (None when either <= 0); `show_price_header` shows "n/a" for a
  1-day or 5-day change across such a price, one caption line naming the price, and no "fell X%" alert.
  `compute_core['header_price']` keeps the non-positive price; `compute_core['nonpos_days']` lists such days.
- Tests `test_pct_change_not_defined_across_a_non_positive_price`, `test_wti_april_2020_header_and_statistics`.
- Page (Market WTI, end 21 Apr 2020): "Latest price (21 Apr) 10.01 $/barrel", "1-day change (from 20 Apr) n/a",
  "5-day change (from 14 Apr) -50.22%", "WTI Crude Oil settled at -37.63 on 20 Apr 2020: a % change from or to a
  price at or below zero is not defined." (was "-45.21%" and "fell 45.21%").
- For F-integration: the Market "Large daily loss" row still shows the last defined return as "latest" (-8.05% of
  17 Apr) when the latest day has none. Fix in views/market.py: when `recent_all.index[-1] < core['vol_asof']` or
  `core['nonpos_days']` falls in the last two rows, write "latest: not defined (price at or below zero on 20 Apr)".

## 10. Carbon on the EUR line
- Large change on the pages (labels "CARB.L, USD", `CARBON_OK == "CARB.L"`, `_EUROPEAN_CLOSE`, the run2 commodity
  name), so I did the data side only:
  - `eur_line(ticker)` gives CARB.MI for CARB.L (else the ticker).
  - `compute_core("CARB.MI", "TTF=F", ...)` works as is; `show_price_header` writes "EUR" for a `.MI` ticker
    (was "USD" for every non-future); `_ZERO_VOLUME_NOTE` includes CARB.MI.
  - Test `test_eur_line_of_the_carbon_etc`.
- Figures on 16 Dec 2026 (end date 16 Dec, from 2020), CARB.L then CARB.MI: price 27.535 USD / 25.605 EUR; 1-day
  +0.24% / +0.00%; 5-day -3.52% / -2.36%; 30-day vol 29.6% / 29.5%; VaR 95% -3.05% / -3.08%; VaR 99% -5.69% / -5.21%;
  30-day correlation with TTF -0.04 / 0.20.
- What the pages must switch (F-integration): in views/risk.py and views/market.py, for the carbon commodity call
  `compute_core(common.eur_line(ticker), ...)`, `show_price_header(core, common.eur_line(ticker), ...)` and the
  other single-commodity reads (`load_close` for the price chart, `stale_periods`, `last_value_note`,
  `roll`/`skipped` notes) with the same ticker; change the unit text to "ETC price, EUR (tracks EUA futures)" and the
  CARB.L note ("its returns also carry EUR/USD moves") to one line saying the figures use the euro line (CARB.MI,
  Borsa Italiana, same ETC). Keep CARB.L only in the commodity name if renaming it would break saved selections.
  `_series_calendar` has no Borsa Italiana calendar, so the skipped-days check is off for CARB.MI.

## Other things seen, not changed
- `_download_batch` still caches an empty answer for an hour for series without a saved copy (EURUSD=X, CARB.MI).
  Not cached would retry Yahoo on every rerun; I left it, the page now survives it and `series_status` names it.
- The 4x4 correlation matrix keeps roll days and its own date window (r2/45 #1, #2).
