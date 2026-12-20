# CHANGES F1 (Power page: views/power.py, power_data.py)

Base 62b78f3. Tests: `python3 -m pytest -q` gives 456 passed, 1 skipped (was 419 passed, 1 skipped). New files:
tests/test_power_data.py (18 tests), tests/test_power_sentences.py (17); tests/test_power_timing.py has 2 more.
Page check: run2.py power.py "TTF Natural Gas" gives 0 exceptions (/tmp/F1/v2.txt). A time-travel run at 5 Jan 2026
14:00 (the 2025/26 year end, with EEX's 2026 file answering 404) also gives 0 exceptions and no warning (/tmp/F1/A0105.txt).
Date-range runs (reversed, before 2020, start in the future, end in the future) give 0 exceptions (/tmp/F1/d_*.txt).
Visible words on the page: 1,945 before, 1,958 after. Item 6 adds about 27 words; the other items cut about 14.

## 1. ENTSO-E token in error notes (r2/48 A1, r2/44)
- power_data.py `plain_error` (new): a failed request becomes "HTTP 503", "connection failed" or "no answer in time".
  Other messages have the token replaced by *** and every URL and query string removed.
- `_fetch_power_year`: the note is `ENTSO-E unavailable (HTTP 503); Energy-Charts used instead`. `load_power`,
  `load_eua_auctions` and `load_generation` put their errors through `plain_error` too. Nothing is logged.
- Tests: test_power_data.py `test_entsoe_failure_note_has_no_token`, with a fake token, for connection error, timeout,
  429, 500 and 503. Plus `test_plain_error_strips_token_and_query_string_from_any_message` and `test_load_power_errors_are_plain`.
- Not done here (needs Rachel): if `ENTSOE_TOKEN` is set in Streamlit secrets, generate a new token, because the old
  code would have shown it after any ENTSO-E failure. The token is also written in plain text in the first line of the
  claude.ai Project instructions (r2/48 B1).

## 2. Year end: raw HTTP 400 and 404 warnings (r2/41 #1 #2, r2/46)
- `load_power(..., today=None)`, `load_generation`: a year after today's Berlin year fails quietly. On 31 Dec the range
  reaches 1 Jan, and Energy-Charts answers "400 end must be >= start" (checked 20 Dec 2026).
- `load_eua_auctions(..., today=None)`: if the current year's EEX file is 404 before its first auction plus 7 days, that
  is not reported. Neither is a year after today. A 404 later on reads "2027: EEX has not published its 2027 report".
  A 500 reads "2027: HTTP 500".
- The page says "EEX holds no EUA auction between Mon 14 Dec and Thu 07 Jan 2027, its year-end pause" (item 3).
- Tests (fixed dates): `test_31_dec_next_year_failure_not_reported`, `test_eex_report_missing_before_first_auction_not_reported`
  (31 Dec, 1, 4, 7 and 13 Jan) and `test_eex_report_still_missing_a_week_after_first_auction_is_reported_plainly`.

## 3. EUA carried over EEX's year-end pause (r/13 #1, r/14 #9, r/30 #5)
- power_data.py `EEX_YEAR_END_PAUSE` (2025: 15 Dec 2025 to 7 Jan 2026; 2026: 14 Dec 2026 to 7 Jan 2027) and
  `year_end_pause`. Sources (opened 20 Dec 2026): EEX Auction Calendar 24.11.2026 p.10 shows no auction from 15 Dec
  2026 to 1 Jan 2027. EEX ETS1 Auction Calendar 2027 (30.9.2026) pp.2 and 12 shows the first auctions on Thu 7 Jan
  (CAP4) and Fri 8 Jan (Germany). Pauses for past years come from the auction data when the January auction is in it.
- views/power.py `_eua_for` (used in `_build_frame`) carries the last December auction to the first January one.
  Outside the pause the two-week rule stays. `_timing_sentence(..., eua_pause=)` names the pause instead of listing
  weekdays.
- The page now says, for delivery Mon 21 Dec: "(+47.77 €/MWh, with the carbon price of Mon 14 Dec)" and "carbon from
  the last auction before it (EEX holds no EUA auction between Mon 14 Dec and Thu 07 Jan 2027, its year-end pause)".
  On 5 Jan (2026 run): the headline is delivery Tue 06 Jan with carbon of Mon 15 Dec. Before this change it stopped at 29 Dec.
- Removed: "days with no EUA auction in the previous two weeks ... are left out" (efficiency table note, margin note,
  bar chart title). The EUA source line now says "carried forward at most two weeks between auctions and through EEX's
  year-end pause".
- Effects on the numbers: the last 12 months now have 261 delivery days (was 254). Days with a positive peak spread at
  45% and 60% are 27% and 55% (were 26% and 54%). The peak-spread stress period moves from 20 Oct 2021 to 12 Oct 2022
  (110.69) to 27 Jan 2022 to 11 Jan 2023 (110.65). The page had already flagged these two as within 0.04 of each other.
  The gas-power correlation is 0.41 (was 0.43). The 2020/21 pause is 46 days (14 Dec 2020 to 29 Jan 2021, the start of
  Phase 4) and is carried too.
- Tests: `test_eua_carried_through_the_2026_pause_to_the_first_2027_auction`, `test_eua_two_week_rule_outside_the_pause`,
  `test_eua_past_pause_from_data`, `test_year_end_pause_from_data_and_from_calendar`,
  `test_gas_from_trade_day_carbon_in_year_end_pause`, `test_neither_in_year_end_pause`.
- Each December someone has to add next year's pair to `EEX_YEAR_END_PAUSE`. Without it the page falls back to the
  two-week rule, as before.

## 4. Gas-weighted price follows the sign (r/39 #3, r/13 #5, r/14 #5)
- `_gas_weighted_sentence`, `_gas_peak_help`. The visible first sentence answers the section's question: "Yes:
  weighted by their output, the price gas plants got beat baseload but not the peak price, so the peak spread
  overstates what an average gas plant earned." In summer (+54.3 against the peak) it reads "beat baseload and the peak
  price ... understates". The figure's help gives a "Positive:" reason in that case.
- Tests: `test_gas_weighted_winter`, `test_gas_weighted_summer`, `test_gas_weighted_below_baseload`.

## 5. "Peak below base" reason by season (r/15 #6, r/26 #8)
- `_peak_base_sentence`. When under 20% of the last 30 calendar days had the peak block below baseload, solar is no
  longer given as today's reason. The page says: "In the last 30 calendar days the peak block averaged below baseload
  on 0% of delivery business days, in the last 12 months on 60%: from spring to autumn solar output pushes midday prices
  down. With little solar, as now, the flexible plant below can still earn on days with a negative peak spread, in the
  morning and evening price peaks."
- Evidence (page data, 20 Dec 2026): on the 32 winter delivery days of 2025-26 with a negative peak spread, the plant
  ran mostly 06:00 to 10:00 and 15:00 to 22:00. Tests: `test_peak_base_winter_...`, `test_peak_base_summer_keeps_solar_reason`.

## 6. Is today's spread high or low (r/14 #1)
- `_where_sentence`, computed from df. "That is higher than on 89% of delivery days in the last 12 months but below the
  +109.86 €/MWh average of the previous 30 calendar days." Tests: `test_where_sentence_*`.

## 7. Coal shares of the last 30 days (r/15 #2 #3 #7, r/13 #4)
- power_data.py `load_generation` (one Energy-Charts public_power call per year, now keeping gas, lignite, hard coal,
  oil and the total) and `generation_shares`. Over 1 Jan to 16 Dec 2026 they reproduce the audit's figures (15.19%,
  6.63%, 13.31%, 0.59%). `load_gas_generation` is kept as a wrapper. The generation load moved up, next to the coal
  note (no section moved).
- `_coal_sentence`: "Coal: in the 30 calendar days to 19 Dec, lignite made 16% and hard coal 9% of Germany's public net
  generation, gas 22%, oil under 1% (Energy-Charts). In hours when coal sets the price, the gas spread is not the
  price-setter's margin. ..." The hard-coded "to 16 Dec" is gone. It comes back only as the dated fallback if
  generation fails to load. Tests: `test_coal_sentence_*`, `test_generation_shares_last_30_complete_days`,
  `test_gas_weighted_price_complete_days_only`.

## 8. Flexible plant is an upper bound (r/13 #2)
- Bars note: "The bars are an upper bound: the plant runs in every period priced above its fuel and carbon cost, with no
  minimum run time and no start-up costs." The headline help ends: "With no minimum run time and no start-up costs,
  this is an upper bound." On a day with no new start it says "It would not start that day: it runs on from the day
  before", instead of "start 0 times". The start-cost note in "How the margin is built" is unchanged. No test: these
  are fixed text.

## 9. Old inputs named in the headline (r/40 #6)
- `_old_inputs`: an input older than the last weekday before delivery is named in the headline sentence, e.g. "(+47.77
  €/MWh, with the carbon price of Mon 14 Dec)". Test: `test_old_inputs_named`.
- Also: delivery days after today use the present tense ("covers") (r/13 #7, r/14 #12).

## 10. Future or reversed dates (r2/44 #3 #4 #11)
- `_date_problem`: "The start date is after the end date. ...", "German power prices on this page start on 1 Jan 2020.
  Choose a later end date.", "The start date is after today (20 Dec 2026), so there are no prices yet. ...". An end
  date after today is set to today on this page, with one line: "The end date is after today, so this page runs to
  today, 20 Dec 2026." That also stops the gas section from treating a future day as the decision day. The short-range
  message gives the minimum: "needs at least 50 delivery business days (about 10 weeks)".
- Tests: `test_date_problem`, `test_date_problem_none_for_a_normal_or_future_end_range`. Checked on the page with
  AppTest (/tmp/F1/run_dates.py).

## 11. One name for each "30" (r/15 #5, r/14 #11)
- Seasonal note and coal note: "last 30 calendar days" / "30 calendar days to 19 Dec". Gas-weighted figures: "30
  calendar days to 18 Dec". Risk figure: "Volatility of the last 30 day-on-day changes in the peak spread (10 Nov to 21
  Dec)", and the note under it now starts "This volatility is above ...". Chart title: "Volatility of the last 30
  day-on-day changes ..., rolling". Item 6 uses "previous 30 calendar days". The gas volume already said "last 30
  delivery business days".

## Not done / for later
- Order of sections: unchanged, as asked.
- On 31 Dec after 13:00, 1 Jan's prices are published, but the page still shows 31 Dec as the latest delivery day. The
  current-year request filters to its own year, and the next-year request fails until 1 Jan. No error shows.
- EEX's 2027 report: on which day it appears is not known. The page allows up to 7 days after the first auction (14 Jan
  2027) before reporting it missing.
- r/13 #3 (why the 3 Dec spike happened: wind) and the other storyline items in r/14 belong to the later
  reordering step.
