# Paired controls: public proof HTTP deadline

**Result: zero exact historical records from 18 requests, no additional market window.** This isolates the read path; it says nothing about returns, fill latency, or the exact finalization delay on a live trade.

The published collector at `8c8954e4098542a218749ac7a85067cdf638065a` used `urlopen(..., timeout=.65)` for finalized proof. A prior small experiment returned a known historical record from the officially documented host once in 4.28 s. This separately frozen repeat (`6048646`, protocol SHA-256 `c259b1e10c0416ed62ec6ea26bd9622403f70b74fe9846d806107cbfe52a9364`) tests whether that change in budget gives a repeatable result here. No production or hypothesis settings changed.

- Fixed sample: the previously verified native buy, legacy sell and v2 sell from [quote-proof fixtures](sol-quote-proof.md). These are already finalized and cannot estimate on-chain finalization delay. They do test fetching a known record. Conditions: [official documented host](https://solana.com/developers/docs/references/clusters), the collector's beta hostname, and [PublicNode's public RPC](https://solana.publicnode.com/); whole-call wall limits 0.65 s and 5 s; seeded interleaving across endpoints and paired by signature, 1.25 s idle between calls, one at a time, no retries, 4 MiB response cap. Actual method: [`getTransaction`](https://solana.com/developers/docs/rpc/http/gettransaction), with finalized and jsonParsed.
- Exact-record receive requires correct first signature. A received record would use the shipped Pump log decoder and exact native-SOL verifier with historical block-time guard. Using the same HTTP record as the archived log fixture cannot independently validate two live streams; this is only parser/transport separation. Transport timeouts occur before an exact parsed record, while a verifier or whole-operation completion failure would be recorded separately.
- A fresh fixed-mint observation was preregistered only if at least two of three exact records and at least one native parser success completed within 5 seconds on one endpoint.

| Endpoint | 0.65 s results, n=3 each | 5 s results, n=3 each |
| --- | --- | --- |
| `api.mainnet-beta.solana.com` | 3 transport timeouts | 3 transport timeouts |
| `api.mainnet.solana.com` | 3 transport timeouts | 3 transport timeouts |
| `solana-rpc.publicnode.com` | 3 transport timeouts | 2 transport timeouts, 1 valid RPC envelope with `result:null` (legacy sell; 3.9149 s) |

**Denominators:** 17 transport timeouts, one parsed null envelope, zero exact historical records, zero verifier inputs, zero measured completion-budget failures *after entering the verifier*. No condition qualified the fresh observation. The earlier isolated success was not replicated; batching these results into an endpoint ranking or population quantiles would be unjustified. Null is not evidence that the historical transaction never happened. No visible rate-limit HTTP codes or exact returned records means we cannot attribute timeouts specifically to either rate limiting or an intrinsic market clock. An offline exact-record fixture did pass the decode/verify path, and the negative tests separate null, wrong signature, RPC error and timeout.

```bash
python3 -B -m unittest -v research.marathon_validation.test_paired_timeout
# Linux, public read-only transport. Reproduces protocol, not the same network outcomes.
python3 -B -m research.marathon_validation.paired_timeout --out /tmp/paired-timeout-controls.json
```

This is a measurement audit, not a new hypothesis or model. No raw RPC content, orders, wallets or August‑17 records are bundled.
