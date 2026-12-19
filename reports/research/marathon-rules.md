# Marathon: interpretable rule banks A–D

Date: 2026-12-19. Research only; no live strategy change.

## Scope and counts

| Bank | Distinct prespecified directional/conditional assertions | Extra parameter variants | Completed | Unique late October masks | Positive late cash | Pass late only | Pass validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: single mechanism scores | 24 | 96 | 120 | 101 | 21 | 1 | 0 |
| B: two complementary scores | 24 | 96 | 120 | 118 | 11 | 2 | 0 |
| C: hypotheses about when a score works | 72 | 0 | 72 | 68 | 15 | 1 | 0 |
| D: order, path shape, intensity and reserve changes | 40 | 0 | 40 | 40 | 9 | 1 | 0 |
| Total | **160** | **192** | **352** | **321 across all banks** | **56** | **5** | **0** |

The 160 tests are falsifiable individual assertions, not 160 independent mechanisms, under 28 broader families. Some economically distinct conditions produced the same signal mask; correlated rules share the same underlying archive. There were 329 configurations with nonempty late selections, 296 with a priced close, 208 with all selected late strata having at least one alternative, and zero malformed/failed run rows. Seven configurations showed more than $20 late with no locked principal, but none qualified for use. A/B were frozen together; C/D were preregistered as separate extensions after the first bank was launched, not a second untouched replication. Score formulas, chosen directions, assertions and literal thresholds are in the code and frozen manifests. August was not opened.

## Method and assumptions

- Input: 25,607 archived decisions, one per deduplicated mint; July training 15,962; Oct 15 early validation 6,310 and late evaluation 3,335. Corpus SHA-256 `17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e`. See [sequence-data-audit](sequence-data-audit.md) and its optional early July addition.
- A uses 24 standalone causal-prefix scores, B picks the smaller training percentile of each prespecified pair, C estimates the high-signal quantile *within* a predecision moderator half (for example signed flow acceleration when virtual reserves are low), and D measures different path/clock shapes. Feature math uses the strictly prior observed seconds only; the upstream decision-opportunity builder can still look at the archive’s cutoff bucket. This is a market-time replay proxy, not a measurement of what the bot knew.
- All thresholds are fit on July features without returns. Scoring uses the input archive's 2s modeled entry delay and 5s hold, grace periods, scenario fees, dollar conversion and virtual reserves. Each variant, matched random and WAIT use the same $20 start, $0.75 attempt, one position and no fabricated sell. Known P&L, free cash and blocked principal are distinct. An unresolved exit locks $0.75 instead of creating a fake realized loss; free-cash stress treats recovery as zero and adverse scenarios subtract an extra two percentage points from priced exits.
- Matched random: 128 fixed-seed paths per nonempty configuration in each evaluation period. Draws preserve archive tier, venue, hour UTC, activity from past seconds and last strictly prior virtual reserve bucket; C additionally restricts comparison to the same moderator state. Report each policy's attempts and exits; chronology means matched numbers of decision opportunities do not guarantee matched numbers of actual attempts (busy / unknown locks).
- Freeze gate: at least three priced exits, every selected stratum has random alternatives, both usual/adverse end-free cash exceeds WAIT and random median, and both remain above $20 after subtracting the single largest positive priced contribution. This subtraction is **not** deleting a chronological trade and rerunning the path. Late October has only one calendar day, has been examined before, shares the date with validation and has no credible independent-day interval. Relative medians are descriptive, not p-values adjusted for 352 tests. Positive absolute P&L and p95 of random also cannot establish the price was executable in production.

## The interesting rejection

**Early price acceleration + positive late signed cash flow** at its fixed training Q82 setting had $22.3345 free vs $19.1764 random median in early October, and $21.2787 vs $19.0556 late. With two extra percentage points on priced exits it had $21.9745 and $21.1887, respectively. Late: 468 signals → 9 attempts → 7 buys → 6 priced exits and one $0.75 lock. There was also a $0.75 lock in early October. The early comparison missed strict support: one selected stratum was fully saturated, and candidate made 31 attempts while random median made four. It failed the frozen early gate. Do not repair by relaxing the gate on October. A future test can freeze one fixed eligible subset and require support before outcomes, then collect causally timestamped quotes over multiple new days.

Another superficially attractive late rule (upside-skewness of past price moves) had $21.8867 free but only 3 priced closes and $19.25 early. More configurations make it easier to find such a difference on a previously examined day.

## Reproduce

From repository root, after constructing the augmented corpus using the sequence data tools:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest -v research.marathon_rules.test_run
CORPUS=/path/to/sequence-jul-oct-plus-early-v1.jsonl
MANIFEST=/path/to/sequence-jul-oct-plus-early-v1.manifest.json
mkdir -p /tmp/meme-marathon-replay
for bank in A B C D; do
  frozen=/tmp/meme-marathon-replay/protocol-$bank.json
  # A and B have byte-identical protocol hashes and can share one manifest.
  python3 -B -m research.marathon_rules.run --bank "$bank" \
    --corpus "$CORPUS" --manifest "$MANIFEST" --frozen "$frozen" \
    --out "/tmp/meme-marathon-replay/rules-$bank.json"
done
```

Unit tests cover lookahead rejection, reserve derived from prior steps rather than a terminal serialized field, a different test distribution not changing train cutoffs, moderator-scoped opportunity control, unknown lock, no alternative and single-winner rejection.
Frozen manifest SHA-256: A/B `ffd116d79129bf3f2fb7e3ae4689081ca993c622d6c98a8f1c769bcb41171f46`;
C `9cd3b3da79a63264302d835f731640b516c708af7f0ec3cfacf38f232d8a35ee`;
D `b81854e6ff71da1220d35f34c09ee3577808c52a8afbf4a0acda174bf94c62b4`.
This experiment publishes code, tests and summary only, not the corpus, signal rows or fitted weights.
