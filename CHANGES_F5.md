# CHANGES F5 (book, limits, book backtest line, replay, hypothetical scenarios, reverse stress)

Branch fx-F5, commits e9d1f7d and e3c23cf on 62b78f3. Tests: `python3 -m pytest -q`: 428 passed, 2 skipped
(the 2 skipped need Yahoo; both pass with RUN_NETWORK_TESTS=1). Pages checked with run2.py: Risk TTF and Risk WTI,
0 exceptions. Fuzz cases (r2/44 harness, /tmp/F5/cases_f5.py): WTI 10 / Brent -10, carbon only, WTI only, WTI page
2018 to 2019: 0 exceptions.

## 1. [C] under two covariances (r/01, r/05, r/20, r/26)
- common.py:hypothetical_rows gains `recent_rets`. Each narrative row is computed with the stress-period
  covariance and with the last 3 years' (views/risk.py passes `_stress_panel.loc[end - 3 years:]`), and keeps the one
  worse for the book (`row["cov"]`). Each [C] leg is cut to the instrument's own worst 10-day move in the same
  direction (common.py:_capped_moves, _own; severity_shocks now keeps `own`); a cut leg is tagged [W].
- Tests: test_conditional_mean_keeps_the_covariance_worse_for_the_book, test_conditional_mean_is_cut_to_the_own_worst_move.
- Page (TTF, 17 Dec data): "Carbon market shock ... -31.4% [C], +0.6% [C], -49.9% [B], -4.67" (was TTF +22.1%,
  +0.71). "Demand collapse ... -57.6% [W] ... -4.7" (was -7.6% [C], +0.3). Key: "[C] conditional mean given the
  scenario's core moves, under the covariance worse for the book: the last 3 years' (since 20 Dec 2023), except
  the stress period's for Gulf supply disruption, and cut to [W] where larger."
  WTI-only book: Demand collapse WTI is now -56.3% [W] (was -64.0% [C]).

## 2. The scenario this book fears most (r2/49)
- common.py:narratives adds "Gas falls as oil rises" (TTF long, Brent short) or "Gas rises as oil falls" (mirror)
  when TTF and Brent are held on opposite sides; core legs sized by each one's own worst real 10-day move [W],
  never [B]; other legs [C] as in item 1. The summary picks it up through the existing worst-row search.
- Test: test_gas_falls_oil_rises_scenario_uses_own_worst_moves (also checks the summary line).
- Page: "Gas falls as oil rises,narrative,-57.6% [W],+60.1% [W],-20.9% [C],-9.39,6.3,125%". Summary: "Worst
  scenario on this page: Gas falls as oil rises (narrative, 10 days), book P&L -€9.39m ... is above it by €1.89m"
  (was: TTF fall, below it by €1.74m).

## 3. Reverse stress (r2/44, r/20, r/31)
- common.py: reverse_unreachable (one sentence when a leg would fall 100% or more, or a long-only book is smaller
  than the loss), reverse_rows (price now, price after the move, move, own worst 10-day move same direction, P&L),
  reverse_sentence (summary line led by the price level), distance_contradicts. beyond_history now compares with the
  fixed-quantity worst moves (a fixed quantity loses w x r, so that is the right measure). beyond_history_sentence
  removed. reverse_stress also returns w and loss. summary_lines takes `prices`.
- views/risk.py Section 5d: table with prices; the Mahalanobis distance is shown only when it does not contradict
  (here it did: TTF beyond its worst fall while the distance 2.8 was below the 99th percentile 3.1, so it is left out).
- Tests: test_summary_says_when_the_loss_is_out_of_reach, test_reverse_sentence_leads_with_the_price_level,
  test_reverse_rows_give_prices_and_worst_moves, test_distance_is_left_out_when_it_contradicts,
  test_beyond_history_uses_fixed_quantity_moves, test_reverse_stress_text_on_the_page.
- Page: "Reverse stress test: with fixed quantities, losing €7.5m in 10 days takes TTF Natural Gas from €69.79/MWh to
  about €16.82/MWh (-76%). TTF Natural Gas goes beyond its worst 10-day fall in the data (-57.6%, ending 21 Mar
  2022)." Carbon-only book: "The book is long only, €3.0m in all, so with fixed quantities no move loses the €7.5m
  10-day loss limit." WTI 10 / Brent -10: "Along the most plausible direction, losing €7.5m needs WTI Crude Oil to
  fall by 100% or more, which no price can do with fixed quantities." (no more -102%, -250%, -18750%).

## 4. Book P&L line (r/19, r/28, r/17)
- views/risk.py (P&L caption under the limit) and common.py:var_scale_to_pass (smallest factor on every day's VaR
  that makes Kupiec accept at 95%).
- Test: test_var_scale_to_pass_the_backtest; source check in test_book_text_labels_examples_and_new_window.
- Page: "Book P&L on 17 Dec 2026: +€0.36m (TTF Natural Gas +€0.42m, Brent Crude Oil -€0.20m, EU Carbon ETC
  +€0.15m). Days beyond VaR 95%: 4 of the last 20 (1 expected), 6 of the last 60 (3 expected). The backtest below
  rejects this VaR 95% (25 exceptions against 12.5 expected in 250 days). It passes at 1.09 times the VaR (€0.70m),
  which uses 47% of the limit." (r/19 had 1.2x because it aimed at 12.5 exceptions; this is the factor at which the
  Kupiec test accepts, the page's own pass rule.)

## 5. Missing held leg (r2/43)
- F3's function was not in any clone yet, so a local check: common.py:legs_without_data. views/risk.py now shows an
  input for every leg of the book (not only legs with data); when a held leg has no prices it shows one warning and
  stops before any limit figure.
- Test: test_held_leg_without_data_is_named (also checks st.stop comes before the limit verdict in the source).
- Page (WTI, 2018 to 2019): "No figures for this book: EU Carbon ETC has no prices for 01 Jan 2018 to 31 Dec 2019.
  Set it to 0 to see the rest of the book." This also replaces the silent disappearance of the carbon input (r2/44 #8).
- Not tested end to end with an empty Yahoo download: that path still crashes earlier in common._slice (r2/43 #1,
  not my files).

## 6. Example values labelled (r/30, r/19)
- views/risk.py: `_VAR_LIMIT_DEFAULT`; one caption under the inputs names which values are still the examples; the
  status line adds "(example limit)"; the old "Placeholder" caption and "a placeholder" wording are gone.
- Page: "Example values, not a desk's: the positions, VaR limit and loss limit." and "🟢 WITHIN LIMIT, €0.64m of
  €1.5m used (example limit)"; summary "(€7.5m, an example value)".

## 7. Gas-down replay window (r/20, r/28)
- views/risk.py SCENARIOS: "2026 US-Iran ceasefire", 8 Apr to 17 Apr 2026 (close 7 Apr to close 17 Apr), ending at
  TTF's lowest close in its first 30 trading days. Sources in the code comment: Argus 8 Apr 2026 ("said on Tuesday",
  i.e. 7 Apr), Bloomberg Law 8 Apr 2026 (European gas futures down as much as 20%). Methodology text says six windows.
- Tests: test_book_text_labels_examples_and_new_window, test_ceasefire_window_follows_the_rule (network).
- Page: "2026 US-Iran ceasefire,close 07 Apr 2026 to close 17 Apr 2026,8,-1.64,-0.82,08 Apr 2026" (TTF -27.2%,
  Brent -17.0%, carbon +7.5%), matching r/20's own recomputation.

## 8. WTI page (r/02, r/27)
- Smaller change taken: one clause in the example caption when the page's commodity is at 0.
- Page (Risk WTI): "Example values, not a desk's: the positions, VaR limit and loss limit. WTI Crude Oil is at 0, so it
  is not in the book."

## 9. Duplicated sentence and empty carbon row (r/20)
- The reverse stress sentence is now only in the summary; Section 5d has the table (or, when out of reach, "No move to
  show: ... (see the stress tests in brief)").
- common.py:hypothetical_rows drops a narrative that cannot be computed when none of its missing instruments is held
  (the WTI-only "Carbon market shock ... not computed" row). A held leg without stress data still gets the row.
- Test: test_hypothetical_rows_single_factor_and_narratives (updated).

## Also fixed (crash in my function)
- common.py:replay_fixed: concatenates plain Series, so a WTI and Brent book no longer raises "The truth value of a
  Series is ambiguous" (r2/44 #1). Checked with the fuzz case combo_wti_br: 0 exceptions.

## Not done, and why
- r/19 #7 (carbon leg 0 on a no-trade day), r/19 #4 (green Basel heading), r/20 #7 (Gulf [W] dates), r2/44 #2's
  wording choices beyond the two cases above: not in my items.
- No section reordering (separate step). Note for that step: the missing-leg check calls st.stop(), which is safe
  only while the book sections stay last on the page.
- Needs Rachel's decision: the gas-down scenario uses Brent's own worst rise (+60.1%, the May 2020 rebound from about
  $19), as the brief asks. With fixed quantities that is a large move from today's price; if she prefers a
  narrower size (for example the largest joint gas-down, oil-up 10 days in the data), it is one line in narratives.
