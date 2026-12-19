# Marathon E: context across different tokens

Bank E tested **52 different assertions** (40 fixed pairs of market condition and token entry hypothesis; 12 relative-to-peers scores; no threshold grid). They add to the [first banks](marathon-rules.md) for **404 completed configurations, 212 individual assertions, 192 parameter variants and 358 unique late-October selection masks** across the bank. Related market conditions and signals are not independent; broad mechanism family labels across A–E number 37.

Market context is **prior eligible rows, same source and native SOL venue, archive decision second in [t−60, t)**. Same-second rows are excluded even when their ordinal list position precedes the target. At least four past distinct peers and no train/test data mixing. Relative features use a prior-market median and MAD, not full-cohort after-the-fact ranks. The peer sample estimates context of tracked opportunities only, not completeness of the market. Missing peer features stay unknown.

## Result

| Outcome | Configurations |
|---|---:|
| Tested | 52 |
| Different late masks | 38 |
| Nonempty late signals | 38 |
| At least one priced close in late replay | 35 |
| Late full matching support | 8 |
| Positive gate early / late / both | 0 / 0 / 0 |

Example: a higher buyer-breadth/SOL ratio than the recent market had $19.397 early (one unresolved $0.75 position), versus $20.996 late (eight priced exits, no lock). Early = below $20, and the late result did not survive the complete gate. Higher buyer breadth when past markets had larger virtual reserves showed $21.027 late and $19.25 early, without full random support in either segment. This exemplifies why promising single-window balances should not select a live policy.

Reuse of October and its modeled execution contract makes this exploratory, not causal evidence. No candidate, archive dump, weights, or real orders; the sealed period was not accessed.

## Reproduce

See [banks A–D](marathon-rules.md) for the augmented corpus generation inputs. Configure $CORPUS and $MANIFEST as in that report, then:

```bash
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest -v research.marathon_rules.test_cross_regime
OPENBLAS_NUM_THREADS=1 python3 -B -m research.marathon_rules.cross_regime \
  --corpus "$CORPUS" --manifest "$MANIFEST" \
  --frozen /tmp/rules-protocol-E.json --out /tmp/rules-E.json
```

Protocol fingerprint: `f876e71ea0632d5f78d9d80711a157053610cc1aed0f5d7ccedb95324e5fe7f5`.
Scenario and matched replay code are identical to the earlier rule bank. This extra block was registered before its outcomes, after earlier banks had been run; not an independent replication.
