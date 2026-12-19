# Independent validation of archive experiment marathon

**Decision: archive screening only, no promotion.** The same already examined late October 15, 2026 UTC afternoon cannot answer whether any candidate has a forward economic advantage after costs. Different model/rule jobs on the same few hours are not independent replications. Locked principal is not a realized loss. An untraded account returning $20 does not beat a random strategy.

## Frozen negative controls

The validation script was locally committed before outputs (`6ad7b9c`, protocol SHA-256 `f92ad23f9cef8a9973abc3f219a4c84a2df1eadec1bf546df24c494f7af08dac`). Uses the fixed July-augmented archive dataset SHA-256 `17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e`: 15,962 July train, 6,310 earlier October validation, 3,335 late October, just one test UTC date. The last two periods are disjoint by time, but share the same date and market conditions. No August 17 input.

1. **Forecast leakage check:** changing or delaying actual priced outcomes on the 3,335 late October opportunities leaves existing frozen ridge forecasts identical. This is a mutation test of prediction-input isolation, not evidence that the whole archive opportunity builder was fully causal. The corpus discovers its opportunity using the closing archive second, even when model input removes that second.
2. **Matching key check:** using the latest *strictly earlier occupied bin* for reserve-based depth changes **1,154 of 3,335** match strata (34.6%); 517 rows have no strictly earlier occupied-depth proof. Do not mix matching based on the closing decision bucket with a strict prior-bin signal. Modeling a bucket close as genuinely available is also unverified in an archive. At the locked augmented ridge gate and for WAIT there are zero signals, hence not even a nonempty random comparison.
3. **Costs and missingness:** eight focused regressions include no-fill costs, ambiguous chronological ties, `UNKNOWN` locked cash, and a one-time adverse-cost adjustment. E.g. an unknown $0.75 purchase with $0.01 entry expense leaves $19.24 cash, $0.75 locked and $0 priced P&L; a subsequent signal is blocked. A saturated matched stratum has no alternatives. A reported 100 or 1,000 draws is not evidence if the same path is forced.
4. **Outcome leakage demonstration (deliberately invalid):** choosing rows already known in hindsight to have positive priced net produces 819 signals, 524 executed/closed archival simulations and $185.61 free from $20. This diagnoses why outcome-based eligibility or excluding rows with failed/unknown exits is dangerous; do not treat it as a policy, upper confidence bound, or achievable return.
5. **Multiple comparisons demonstration (also not a strategy):** sample one signal per each of 11 predecision strata with at least 100 rows, each replay with strict single position and +2 pp priced round-trip stress. The independent random reference has 2,000 paths with median free $19.25 and 95th percentile $20.8081. Across 8,000 new randomized paths, 4.925% individually exceeded that threshold, but **the retrospective winner in 40/40 banks of 200** exceeded it. The median of these 40 maxima was $22.7808 (max $24.5864). This simulates researcher choice; none of these are new hypotheses, models or p-values. The lesson from [White's Reality Check](https://doi.org/10.1111/1468-0262.00152) and [Romano–Wolf](https://doi.org/10.1198/016214504000000539) is to evaluate the search as a family and preserve dependence. This demonstration is **not** either paper's inferential procedure; there aren't independent dates here to justify it.

## Cross-worker staged verification

The independent accounting audit checked replays for signal / attempt / buy / priced exit funnels, $0.75 lock, same account cash identity including known non-close costs, and separately noted absent/partial matched alternatives. At the first frozen aggregate snapshot it examined 1,858 ledgers across rules banks A–D, structure v1 and the 29-formulation+constant model bank without an arithmetic defect; many rule comparisons had one or more saturated strata. Structure v1 explicitly rejected 55 of 100 configurations for absent required support in that staged snapshot; do not count them as completed. All 30 model/control records' **frozen** policies shown then had no signals; hypothetical shadow runs are not policies. A clean accounting identity is not evidence of correct timing or economic advantage.

## Are there independently sourced windows we can use now?

| Source | Physically verified | Reuse decision |
| --- | --- | --- |
| [Slinky21 Aug 23 archive](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset/tree/5e7101aa39db6d16b6f05335d1ec9e0be8d03bc4/p01_2026-08_to_2026-11/2026-08_d13-24) | Exact Aug 23 trade/txmeta files from the existing BR‑01 instructions downloaded; both recorded SHA-256 values match. The existing replay reproduced tracked `reports/br01.json` byte for byte: 108,077 trades, 113,782 txmeta rows, 38 block minutes, 21,769 archived receipts >2 s, 989 mints lack the legacy native quote witness. | Engineering/label consistency only. The sample was already examined and no local bot clock/fill is proven; at roughly 38 minutes no independent day-block precision. |
| [LaunchTape Oct 13](https://huggingface.co/datasets/launchtape/solana-launch-tape/tree/791aeee832cb9a10f55361f10972b33272c857f8) | Exact curvetape gzip downloaded and pinned digest verified; reproduced 456,540 trades, 53,635 explicit other-currency records, 58 duplicate keys, 121.307 s stated gap and 71,219 multi-transaction mint/slots without cross-transaction order. The pinned catalog has one raw curvetape and a second format of that same tape. | Independent provider/date relative to late October 15, but already QA-viewed and it does not prove complete feed, bot clock or compatible causal execution. Keep engineering-only. Oct 10 pregrad is tracker data, Oct 10 gradtrades is a different regime/venue; neither is an immediately equivalent SOL-curve execution dataset. |
| Aug 17 reserved | Did not download, read, inspect or run. | Keep sealed; no change to gate. |

No independent execution-compatible directional replication was admitted. To move beyond screening, freeze a small set of policies on development only, collect multiple fresh dates with quote identity, receive/decode/proof/handoff, reconciled gaps and minimum matched support, then run a preregistered day-block analysis. Do not re-optimize on the replication set or label a reference win as profitable.

## Reproduce

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B -m research.marathon_validation.audit \
  --corpus /path/to/sequence-jul-oct-plus-early-v1.jsonl \
  --manifest /path/to/sequence-jul-oct-plus-early-v1.manifest.json
python3 -B -m unittest -v research.marathon_validation.test_audit
python3 -B -m research.marathon_validation.aggregate_checks /path/to/staged-worker-aggregate.json
# Source QA used the pinned download and command from reports/BR01.md.
```

No raw or derived tape, weights, trade-level outcomes, private records, promotional position or real orders are bundled.


## Public quote availability smoke (same day, prospective observer only)

An additional protocol was locally frozen before opening the network (`f19c203`, SHA-256 `bce3b4a773355d859423a039b9770669a0aeeb3d29034c45a4c7f35ed35174de`). The first two unique token profiles from the fixed [public DEX Screener API](https://docs.dexscreener.com/api/reference) provider order qualifying as listed Pump.fun/WSOL were included without using price, volume or proof result. This is not a representative sample of all pump mints; the venue/quote labels here are screen labels, not native evidence. It uses the shipped Pump logs decoder and exact native-SOL verifier. Bounded at two sequential confirmed [`logsSubscribe`](https://solana.com/developers/docs/rpc/websocket/logssubscribe) windows of up to 30 s, at most six sampled decoded transactions per mint and 18 finalized [`getTransaction`](https://solana.com/developers/docs/rpc/http/gettransaction) queries per mint, at least 0.8 s between requests and at most one HTTP request in flight. No order placement, no wallets, and only aggregate data exported. Not the production one-second policy; this harness separately records local receipt, decoding, proof result known to loop, and handoff.

| Profile window | Address notifications | Decoder/trace outcome | Observable proof within 1/3/10 s |
| --- | ---: | --- | --- |
| #1, 2026-12-19 05:16:57 UTC, 30 s after acknowledgement | 3,678 | 2,093 transaction errors; other 1,585 notifications not recognized by the current Pump curve decoder for this mint; 0 sampled | undefined (no denominator; 0 HTTP calls) |
| #2, no acknowledgement | not collected | TimeoutError before confirmed subscription | undefined (no denominator) |

These figures do **not** show zero swaps, zero liquidity, or zero-percent proof arrival on either mint. The first stream includes generic mentions and could include other venue activity, incomplete logs or events not currently supported; those possibilities were not diagnosed from the aggregate. The second probe failed before collection, rather than producing a quiet market. This sample cannot choose between the 1/3/10 s deadlines. Even with positive observations, bounded poll snapshots would be a lower bound for this observed proof workflow only; they would not estimate order fill latency, quote supersession, fees, or return. A distinct experiment would first identify liquid decoder-observable native candidates before its evaluation window, then freeze those candidates and report denominator/exclusions.

```bash
python3 -B -m unittest -v research.marathon_validation.test_public_proof
# Real bounded public observation; will not reproduce the same mints/market history:
python3 -B -m research.marathon_validation.public_proof --out /tmp/quote-proof-aggregate.json
```


## Separate live protocol: active-mint pre-window, then fixed-mint observation

Protocol bound before futures (`5e4e91b`, SHA-256 `b920799ed0fdb51be3cc516e4547696edd1eef774bca2babfecc7f94dfc06b0d`). One official public confirmed logs subscription to Pump. The 10 s discovery pre-window selected the first two mints each reaching at least two unambiguous decoder-observed transactions. Their selection did not use price, return, trade size, or success of the later native-SOL proof. The two mints stayed fixed in the separate 30 s target evaluation window. Their records were filtered within the same transport, not from separately sampled providers. One outstanding HTTP lookup maximum, minimum 1.0 seconds between starts, at most 30 finalized transaction lookups, fixed nominal retry offsets at .05/2.4/8 seconds and fixed 1/3/10 second deadlines. The probe timestamps on the receipt loop, after current decoding, in the proof worker after exact-match verification, and on return to the loop. It is not the shipped one-second model gate.

- Discovery started **2026-12-19 05:19:17 UTC**: 3,329 notifications; 1,805 errored, 1,246 without a decoder candidate, and 278 unambiguous decoded transactions across 38 mints. Evaluation ended early after **22.66 s** with `ConnectionClosedError`. Of 7,488 notifications, 4,387 errored, 2,587 did not yield a decoder candidate, 1 was ambiguous/incomplete, and 513 had an unambiguous decoded transaction. Some notifications include multiple rows: 515 current-format decoded rows, three additional recognized trade discriminator rows had zero amount/reserve. Modern markers `BuyV2`, `SellV2`, `BuyExactQuoteInV2` and legacy variants all occurred; those names do **not** themselves prove amount, venue freshness or denomination. Decoder shape diagnostic found 515 extended native/zero-quote rows; native asset is not admitted from a zero field alone.
- The frozen mints had **23 and 91** eligible sequences, of which five each were sampled by fixed spacing and per-mint cap. All 10 were decoded by 1 second; median receipt-to-decoding **0.055 ms** and **0.054 ms** respectively. Sampled exact SOL proof/handoff by 1/3/10 seconds was **0/10, 0/10, 0/10 observed**. Five samples shared their slot with another observed selected-mint transaction, so within-slot execution order was not invented.
- 21 HTTP attempts: 19 transport timeouts/unreachable, two failed/invalid; another nine scheduled attempts were skipped by deadline or budget. **No observed finalized-null responses.** We therefore cannot attribute the measured failure specifically to finalization or infer a population success rate from 10 partly correlated probes during one interrupted window. Proof readiness alone would not ensure the quote hadn't been superseded or estimate fill time or costs.

### Known-finalized transport control

A same-day two-read check against the repository's beta hostname for the [historical already finalized positive example](https://solscan.io/tx/37uPQsiGPWFR8LNHvGcwudusEeUGMwFwjLideE3vJoeDQ5cfpexojmxMFmKAyQkFuYjmjDC4zWdjB8K4xMWKinMB) timed out at the production .65 s and a separate 5 s deadline. Independent paired host check used the **same signature**, one read per host per deadline, with a one-second pause. Hosts were the beta alias in the collector, the [host currently documented by Solana](https://solana.com/developers/docs/references/clusters), and [PublicNode's documented endpoint](https://solana.publicnode.com/):

| Public path | 0.65 s timeout | 5 s timeout |
| --- | --- | --- |
| `api.mainnet-beta.solana.com` | timeout | timeout |
| `api.mainnet.solana.com` | timeout | exact historical signature, HTTP 200 in 4.280 s |
| `solana-rpc.publicnode.com` | timeout | timeout |

This tests transport feasibility under this environment; it is not an endpoint ranking from one response nor a fill, fee, deadline recommendation, or evidence that the official host is universally faster. It does show the .65 s HTTP read could miss even a previously finalized response. Next check would compare both official host aliases under fixed, conservative budgets and enough distinct time buckets **before** changing the shipped model or claiming any useful 1/3/10 s coverage.

```bash
python3 -B -m unittest -v research.marathon_validation.test_program_proof
python3 -B -m research.marathon_validation.program_proof --out /tmp/quote-proof-program-aggregate.json
```

## Audit of overlapping predicate outputs across workers

At the final staged snapshot of rules banks A–E, finalized F-v2 (not its quarantined predecessor), and structure v1/v2, mask formats differed (packed Booleans versus list of affected row indices). Independently reconstructed and verified **622** original digest masks, then rehashed the same sorted decision ID universe without storing IDs. **561** canonical masks were distinct. No nonempty identical mask group straddled those two workers. That still doesn't establish statistical independence: all those accounts share the same archive, and among the rough top five adverse ledger outputs per worker the maximum overlap was 236 windows (Jaccard 0.285). Structural calendar-fold book histories and model outputs were not pooled into this sample.

For a concrete adversarial example, `B-accel_plus_flow-.820` showed $21.1887 adverse free cash and about $20.294 after subtracting the best positive priced contribution in the late archive. It still failed early validation because one selected early stratum had no random alternative. `A-upside_semivar-.800` reached $21.8143 adverse late, $20.1904 after best contribution, but earlier base was $17.9365 and strict support was not satisfied. Do not select either outcome on this evidence.

```bash
python3 -B -m research.marathon_validation.canonical_masks \
  --corpus /path/to/sequence-jul-oct-plus-early-v1.jsonl \
  --manifest /path/to/sequence-jul-oct-plus-early-v1.manifest.json \
  --staged-reports /path/to/staged-worker-reports
```
