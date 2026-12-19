# Marathon G: participant breadth and concentration

**54 scored assertions, six not estimable** out of 60 declared, in six correlated mechanisms. No threshold grid. The six skipped required ≥100 finite named July training opportunities to estimate a cutoff. Retained old buyers had 35, an early bilateral-state transition had 90, one unused-cohort test had 50, and three current-vs-earlier actor cohort comparisons had 46 each. These are sample failures, not zero-RoI outcomes.

## Method

- Pinned Cented archive SHA-256 `3732459dda85e3ecc78f69894043f1779290b1a64b93148f0fb588eb3668d1c9`. 2,221,249 input exchange rows, with two exact duplicate-heuristic July rows removed. Its core corpus only: 8,160 July fit, 6,310 early Oct, 3,335 late Oct. Augmented July actors were not included in this bank; the actual published archive is sufficient to recreate the core split.
- Reset the in-memory actor identifier mapping at each archive member. Addresses are used only for within-run equality, never printed, persisted, shared, tracked across runs, or used to select, mirror or rank wallets. A distinct archive identifier does **not** imply a distinct person; wallets may be split or reused, and archive exchange records may not reveal full actor semantics. Inputs below 75% observed identity rows or <3 identities are unsupported. For cross-mint cohort recurrence, use only observations on **other** mints from before the start of the target feature window and at most 600 seconds earlier. The cohort measures available tape activity, not identity reputation.
- Actor features use strictly prior archive seconds; same-second decisions are not treated as earlier and neither trade order nor links are inferred within tied seconds. The price-support feature uses within-second medians for invariance. The original opportunities still depend on the upstream observer cutoff bucket; archive time is not proven bot knowledge time. Rows/quote assets remain tagged archive assumptions, not authenticated live evidence.
- One July 90th-percentile cutoff per feature (strictly greater), default existing $20 start, $0.75 opportunity, same fixed modeled costs/holds and one-position chronology. 128 random paths restricted to like predecision opportunity strata; unknowns lock and $20 WAIT remains the economic baseline. Same frozen gate as A–F. No source raw data, identifiers or candidate/weight artifacts are published.

## Results

| Outcome | Configurations |
|---|---:|
| Tested | 54 |
| Different late masks | 35 |
| Late nonempty selections | 35 |
| Late with any priced exits | 31 |
| Late fully matched support | 17 |
| Late positive cash | 2 |
| Early / late / joint gate passes | 0 / 0 / 0 |

An example worth rejecting explicitly: participant breadth rising with buy participation away from a concentrated sell second left $21.5564 late (12 priced closes, one locked exit) but $18.5798 early (two priced closes, one lock). Neither cohort had full matched support. Late positive balance does not establish a ranking effect from distributed actors. No new economic candidate selected.

My cumulative A–G work now covers **506 actual scored configurations** = **314 distinct operational assertions + 192 parameter variants**, **439 late selection masks**, and **48 broad correlated mechanism groups**. Additional 96 stale-path diagnostic replays from F are not counted as hypotheses. October remains a reused, single-day exploratory market-time proxy.

## Reproduce

Build the **core** corpus using `research.sequence_retrain.data`, pinned ZIP and supplied manifest description. Then:

```bash
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest -v research.marathon_rules.test_actor_breadth
python3 -B -m research.marathon_rules.actor_breadth \
  --corpus /path/to/sequence-jul-oct-v2.jsonl \
  --manifest /path/to/sequence-jul-oct-v2.manifest.json \
  --archive /path/to/Cented-Mint.zip \
  --frozen /tmp/rules-protocol-G-v2.json --out /tmp/rules-G-v2.json
```

Protocol fingerprint: `710a4b01aff9d0c81da76fab87f0625bdf09b341b37a198301dd05768aa19bd4`. Preliminary run was invalidated before reading outputs because the price feature needed tie-invariant medians and explicit temporal rejection. Fixture tests cover actor renaming, order/tie invariance, unknown IDs, timed other-mint history, and exact registered count.
