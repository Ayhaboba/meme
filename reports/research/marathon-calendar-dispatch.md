# Marathon wave 2: day-forward admission pacing

**No durable gain.** We tested whether scheduling can avoid wasting a one-position account on clusters of near-simultaneous/archive-stale signals, without changing lot, costs, or economics. Data and release constraints are the same as the [structure bank](marathon-structure.md). These are covered sections of development dates, not complete 24-hour feed observations or an external holdout.

## Freeze/evaluation

- [Protocol](../../research/marathon_structure/calendar_protocol.json) SHA-256 `5868159c38712e48c7b076e6c72a98dbcd551c027120dbe00d24d8d2d6f5bc2c`, prereg local commit `b421429`. First 12 sparse features **by manifest order**, not chosen by the previous October outcomes. The dispatcher has one unthrottled anchor and 11 new scheduling mechanisms: observation-count or clock cooldown, state-dependent reserves, drop simultaneous archive candidates, confirmation, episode-start, UTC bucket, rolling admission limits, pulse cooldown, burst veto, or fixed decimation.
- Three chronological development folds: score 3,211 opportunities on Jul 10 from 4,591 earlier rows; 4,816 on Jul 13 from 7,802 earlier; 3,343 on Jul 14 from 12,619 earlier. Oldest July day establishes thresholds only. Feature score cutoff is 80th percentile fit on strictly earlier dates, no fitted outcomes. Repeated calendar dates in later research and overlapping within-day opportunities preclude inference. October and sealed August were untouched by this runner.
- Only a fully observed raw archive signal at that decision second feeds the dispatcher; past-trigger state never observes its later outcome. Eleven dispatch methods abstain on a multiple-trigger archive second rather than picking a mint lexicographically. This uses finalized bucket membership as a proxy; it does not mean a live bot could already see all triggers. Candidate and each of 50 matched random paths use identical predecision opportunity strata at **raw trigger** stage and exactly the same deterministic dispatcher afterwards. Ill-matched strata are retained and labeled. Resulting dispatch and actual attempt counts are *not* forced to match and are reported separately.
- Fresh $20 virtual account per day; report aggregate cash delta against three WAIT accounts (total $60), not a single account or annualized P&L. Report base, +2 percentage-point cost stress, terminal unresolved principal and a separate ambiguous-timestamp stress. The latter pessimistically locks priced outcomes if the archive has multiple eligible states in the same execution second; even source instruction order cannot prove which snapshot a live bot received. Directly subtract the best priced gain per day rather than remove the signal and reroute chronology.

## Boundary correction and cash carry

A chronology audit found one Jul 13 decision whose maximum virtual contract crossed into Jul 14. The [amendment](../../research/marathon_structure/calendar_amendment.json) (SHA-256 `422705b1f921bd13dabb2426502411d07337e278b6a7b48d54554aa227be3f10`) now excludes any opportunity whose **maximum 11-second contract** reaches the next UTC boundary, even if its actual recorded exit would be earlier. The decision-time guard removed one opportunity from Jul 13. Training thresholds remained identical. In the amended replay, 28 signal masks and 69 random aggregate records changed, but **no candidate attempt count and no candidate ending cash changed** in any scenario; the removed row was already economically blocked where selected. The preliminary run is superseded, not another 144 policies.

Three reset accounts are useful for calendar diagnostics but can erase locked cash between test blocks. The separate continuous sensitivity reconstructs and checks every amended mask, then chains the same signals (including the same original daily scheduling choices) through **one $20 account**, without resetting UNKNOWN. The corresponding random path index in each day is likewise combined before executing. 132 of 144 policies ended with locked principal; 25 free balances exceeded WAIT in base, 23 under +2pp, and **none** with tied-order stress. Reset accounting is not guaranteed to overstate P&L: an early UNKNOWN may also prevent later losses, as shown by the four extra base-positive policies in the single-wallet sensitivity.

For S04 skip-four, only its first day's 15 attempts occurred before UNKNOWN blocked all remaining dates: **$26.94624** base and **$26.78124** with +2pp. Removing its largest continuous gain brought it to **$21.15935**, below the base random p95 **$22.37020**. Tie-order stress was **$19.25**. The stricter matching issue was saturation in at least one group, not absence of controls: 2 of 790, 7 of 923 and 9 of 676 raw triggers were fixed in fully selected strata by date; many other triggers remained exchangeable but dispatch and account availability can amplify one early fixed choice. No policy passed or advanced.

## Measured results

| Quantity | Result |
|---|---:|
| Dispatch recipes replayed | 144 (12 signal kernels × 12 dispatch methods) |
| Fold replays | 432 |
| Recipes with at least one signal and priced exit | 132 |
| Distinct selected cross-fold paths, including empty | 128 |
| Recipes with all active folds fully matched | 0 |
| Recipes > $60 WAIT in sum of base / adverse free cash | 21 / 21 |
| Recipes > WAIT after stripping each day's best fill | 0 |
| Recipes > WAIT under tied-execution stress | 0 |
| Recipes promoted | 0 |

Not 144 new mechanisms. The signal kernels were reused; 11 dispatch ideas and one anchor were crossed with them. Rolling dates and matching draws are not independent hypothesis counts.

**One apparent exception does not survive.** S04 (swap-count per SOL) with skip-four-raw-trigger cooldown had base cash $26.94624 / $20.53482 / $20.09140 across the three folds. It was the only recipe exceeding $20 each day both base and +2pp. Across three reset accounts: **+$7.57246** over WAIT base and **+$7.24246** after +2pp, but **−$0.60962** without the best fill each day and **−$2.25** under tied-order stress. It was not fully matched in any fold. The first day contributed $6.94624 of its base improvement; the comparison does not imply a durable benefit of pacing.

## Reproduce

Use the same pinned corpus SHA `17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e`. Outputs are aggregate-only and belong outside the repository.

```bash
python3 -B -m unittest -v research.marathon_structure.test_calendar
python3 -B -m research.marathon_structure.calendar "$AUTHORIZED_CORPUS_JSONL" \
  --out structure-v3.aggregates.json --ledger structure-v3.ledger.jsonl
python3 -B -m research.marathon_structure.continuous "$AUTHORIZED_CORPUS_JSONL" \
  structure-v3.aggregates.json --out structure-v3.continuous.json
```
