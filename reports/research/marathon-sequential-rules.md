# Marathon F: sequential path mechanisms and deliberately stale rules

**48 distinct hypotheses scored** across change-point detection, one-sided accumulation, complexity/run entropy, hysteresis, and path asymmetry. The accompanying 96 stale-prefix replays (3 and 6 seconds older inputs) are negative-control diagnostics, **not additional hypotheses**. Rules and nuisance settings were frozen before their own results; this extension was written after A–E and reused October.

Underlying statistical ideas: [Page's continuous inspection schemes](https://doi.org/10.1093/biomet/41.1-2.100) and [Bandt and Pompe's ordinal patterns](https://doi.org/10.1103/PhysRevLett.88.174102). This is an adaptation for very short, irregular archive event sequences, not a replication or a claim that the articles imply positive trading returns.

## Method

The full score uses only occupied seconds **strictly before** the recorded decision. Lag controls hide the final 3 or 6 more seconds from feature construction while preserving actual **simulated decision/label timing**, all model costs and ledger behavior. All three are evaluated on a common eligible subset for that hypothesis (>=5 occupied seconds under every lag and finite features), and each lag's fixed 90th percentile threshold comes from the same July eligible subset. This controls missing-data support; it does not ensure identical actual attempts, and older causal features may still be informative. No same-second knowledge surrogate is manufactured. The random baseline uses 128 paths with past-only activity and depth matching; unknowns lock and WAIT retains its $20 as before.

Two formula/description mismatches in a provisional run were found by code review and corrected **before inspecting that run's outputs**; that run is explicitly not counted. The corrected frozen protocol SHA-256 is `2c296aba46ab154ec3d71ad093a7c70438371e8a7f565fe6cc007311c9ddd67e`.

## Result

| Outcome | Count |
|---|---:|
| Tested (main assertions) | 48 |
| Late different masks | 48 |
| At least one priced late close | 45 |
| Late full matching support | 21 |
| Positive late free cash | 8 |
| Full score beat *both* stale scores on late free cash | 11 |
| Full gate validation / late / both | 0 / 1 / 0 |

The only late-gate case was low price run-length entropy with a positive last move: $21.0560 free on five priced closes (zero unknown), compared with $18.8328/$18.4633 using the stale controls and $19.25 matched random median. Early replay had three priced closes and one unknown, and left **$18.6489**, below the $19.2433 random median and WAIT $20. The late result cannot undo failed prespecified validation.

Across A–F: **452 scored configurations, 260 distinct operational assertions, 192 threshold variants, 405 distinct late signal masks and 42 related mechanism groups** in this agent's rule bank. No release candidate. A–E were independently rerun and every result matched apart from the wall-clock stamps. No August or real session was opened; this is reused October event-time proxy data, not live inference.

## Reproduce

With `$CORPUS` and `$MANIFEST` from the [base report](marathon-rules.md):

```bash
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest -v research.marathon_rules.test_sequential
OPENBLAS_NUM_THREADS=1 python3 -B -m research.marathon_rules.sequential \
  --corpus "$CORPUS" --manifest "$MANIFEST" \
  --frozen /tmp/rules-protocol-F-v2.json --out /tmp/rules-F-v2.json
```
