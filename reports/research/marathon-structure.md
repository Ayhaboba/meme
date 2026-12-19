# Marathon: path state, sparse observations, and peer regimes

**Result: no candidate advanced.** This note describes two CPU replay banks, not independent evidence about live fills. Both used the same July–October archive preparation. No August holdout, active weights, signing, or orders were touched. No raw or derived market rows are published here.

## What was locked

- Corpus SHA-256 `17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e`, 15,962 July opportunities for threshold fit, 6,310 earlier and 3,335 later opportunities on **the same reused October 15 UTC date**. Cutoffs 1792078030/1792097304 UTC seconds. Original opportunity trigger is aligned to an archived closing bucket, not proof it had arrived; subsequent features and randomized stratification never use depth or trades stamped at decision second or later.
- [V1](../../research/marathon_structure/protocol.json) preregistration SHA-256 `9397825c1d8fe693f23d00b3cfd0a371247da667dae0e31af31443c6f9d2c104` (local prereg commit `15a2ef6`): path movement, gaps, persistence, reserve and 180s cross-mint cohort conditions. The score definitions and four contexts are explicit in the manifest. Each tested policy fixes a direction and the conditional July 80th percentile where at least 100 finite training samples exist. A score must strictly exceed it; equal values do not force signals.
- [V2](../../research/marathon_structure/sparse_protocol.json) preregistration SHA-256 `2d8785e83cb813b938394568491149a58fd6ea1f258e6ce0ec1f6a9e46a0b5ed` (local prereg commit `3c23ce5`): sparse-tape measures, bounded preceding peers, purchase-size friction, and predecision recency/density restrictions. Designed after the first archive experiment exposed deficient July peer coverage; independently frozen before evaluating these rules. Its same late October remains exploratory, not fresh. Missing observations are never zero-priced. Cross-mint peer context comes only from the same chronological tranche, excluding same timestamp and future. Peer context is based on archive-selected opportunities, not a census of all mints.
- All policies use a common chronological virtual account: $20, fixed $0.75, one position, base archive proxy fees and two-second entry delay/5s hold. Priced fills are scenario estimates. Unknown exit blocks principal and all subsequent signals (no sell or realized P&L fabricated). Same-account +2 percentage-point execution drag is a scenario. In separate tied-order stress, attributed priced entry or exit with uncertain intra-second order is conservatively converted to unresolved exposure rather than dropped to improve the denominator. This pessimistic case is not a forecast of the true severity or count of live trade losses.
- For each nonempty selection, 100 matched random paths use the identical predecision-eligible subset and counts per tier/venue/hour/prior depth/prior activity stratum, base and +2pp costs, same chronology. `matched_strict` means every selected stratum has at least one alternative before outcomes; it does not promise identical realized attempts or prove fine-granularity comparability. WAIT stays at $20. The screen requires base and adverse cash above WAIT and the corresponding random 95th percentile even after subtracting the best positive priced fill, and tie-stress cash above WAIT. This evidence screen is **not** a p-value. Removing a best fill is a direct subtraction, not a reroute of the ledger.

## Counts and examples

| Metric | V1 | V2 |
|---|---:|---:|
| Named mechanism definitions | 25 | 32 |
| Registered policies (mechanism × prespecified context) | 100 | 128 |
| Actually scored (includes no signal when a score was tested) | 45 | 125 |
| Insufficient finite July score support, not replayed | 55 | 3 |
| Late October nonempty signal sets | 39 | 117 |
| Late October policies with a priced exit | 38 | 100 |
| Late October all selected strata with alternatives | 7 | 47 |
| Distinct scored late masks, including empty per tranche | 40 | 118 |
| Late free virtual cash > WAIT in base / adverse / tie adverse | 5 / 4 / 0 | 13 / 10 / 0 |
| Full descriptive archive screen pass | 0 | 0 |

Thus **170 scored policies** (57 named mechanisms evaluated in contexts), **58 preregistered but non-estimable**, no runtime failures. Counts of masks by bank overlap; states and formulas are correlated, some approximations overlap other research banks, and these are **not** 228 independent hypotheses. In V1 only 184 July opportunities had the multi-print path plus at least 20 eligible peers in the prior 180s; two partitions of 92 failed the fixed minimum of 100. In V2, 1,032 July, 1,060 earlier-Oct and 517 later-Oct opportunities lacked even one strictly prior observed occupied bin. None received fabricated scores.

Illustrations are retrospective, not chosen candidates:

- **V1 M20 quiet-peer**: 29 signals → 20 attempts → 17 virtual buys → 16 priced exits + one unknown; $20.50245 free in base, $20.26245 after +2pp, $19.51327 after removing its dominant win, $19.25 under ambiguous-order stress. Matched random median $19.26803 in base, but its best-win and tied-order sensitivity reject the positive interpretation.
- **V2 S30 open**: 454 signals → 7 attempts/buys → 6 priced exits + one unknown; $21.71327 free in base, $21.62327 after +2pp, $20.80378 with best subtracted. Not fully matched and fell to $19.25 under tied-order stress; no promotion. Its repeated observed buyer-majority runs came from per-second aggregate buy-volume share, not identifiable account sequences.
- Earlier October **V2 S16 thin** showed $25.45213 free in base, $24.91213 after +2pp, and $23.48243 without the best fill. Matching was incomplete and tied-order stress took it to $19.25. Earlier-test headline alone is not robustness.

[Halbert White, *A Reality Check for Data Snooping* (2000)](https://doi.org/10.1111/1468-0262.00152) explains why the most favorable result across repeated searches is not evidence that the underlying rule beats a benchmark. Here same-day overlapping opportunities, reuse and missing receipt/proof evidence prevent a defensible independent day-block interval. The fixed path and stress contrasts are descriptive. A useful next test needs multiple new independently frozen dates, actual receipt/proof timing and executable quotes, rather than a winner picked from these repeated October views.

## Reproduce

Pass the exact authorized corpus prepared by the sequence augmentation script. The runners reject different hashes; they emit full aggregate per-policy outputs and a compact scored/insufficient ledger. Use an existing output directory. Both use the project's pinned sequence account implementation and NumPy.

```bash
python3 -B -m unittest -v research.marathon_structure.test_run research.marathon_structure.test_sparse
python3 -B -m research.marathon_structure.run "$AUTHORIZED_CORPUS_JSONL" \
  --out structure.aggregates.json --ledger structure.ledger.jsonl
python3 -B -m research.marathon_structure.sparse "$AUTHORIZED_CORPUS_JSONL" \
  --out structure-v2.aggregates.json --ledger structure-v2.ledger.jsonl
```
