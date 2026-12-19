# Stage 3 — live paper execution regressions

Base: `1991385b35ae0567718d327322c4a087ad03ac51`. Scope: confirmed
Pump.fun SOL notifications, the live demo Monitor, and the Agent. No wallet,
orders, live connection, July/August archive, or candidate selection.

## Controlled counterexamples

| Case | Counterexample and acceptance |
|---|---|
| Late data | Signal at t=100, exact entry at t=102, event stamped t=102 delivered at application t=103. The real Pump log decoder stamps it with the supplied receipt bucket, not embedded chain time. At 102 the order is cancelled and it cannot fill at 103. An exit requested for t=3 may fill at available t=4 *within* its window, and is recorded at 4, not 3. |
| No quoted exit | Buy $0.50 from $20, request exit, no quote by inclusive deadline t=6. Before change, the legacy Agent recorded UNKNOWN and a new mint SIGNAL in the same tick (loss streak 1; $19.50 free). Strict Monitor records UNKNOWN with no proceeds, retains the actual simulated quantity and $0.50 cost basis, keeps the only slot occupied, and rejects new mints and late quotes. No invented sell or realized loss. |
| Cash and fees | Filled spend is reserved once, not when a signal is emitted. While filled: $19.50 free + $0.50 cost basis = $20. When priced, credit only modeled net proceeds, release all cost basis. The net proceeds match the independent Decimal oracle-parity fixture to 11 decimal places (venue haircut/fee, fixed charges on both sides, modeled impact). |

Both live demo profiles select strict policy explicitly; the `legacy_stress`
policy remains the default for historical Agent consumers so archived outputs
are reproducible. Strict accounting adds free cash, locked cost basis, and
unresolved cost basis and reason to the /live execution summary. Stress
drawdown remains separate from the realized-loss counter. Its `net` excludes unrealized
write-off; separate stress P&L values unresolved holdings at zero. Cost basis
is not a sale price, mark-to-market, or spendable funds. With an unresolved exit
there is no automatic unlock; it remains unresolved until the demo state is
reset, without recovery or retroactive repricing.

## Remaining boundaries

The live boundary uses the process receive/processing wall-clock bucket,
after receipt/JSON parsing, in seconds; chain event time is diagnostic
freshness information. A receive near rollover can land later, not
retroactively in an earlier bucket during forward processing. No test here
measures actual network latency, processes a real socket message, reconciles
clock jumps, or establishes millisecond source times. Monitor records a tick
timestamp and per-tick recording time, not each notification's separate raw
arrival timestamp, and the historical reserve inputs do not supply that
timestamp to the Agent. This is evidence for causal simulator handling, not
empirical historical or real-time execution latency and not economic edge.

Reproduce: `bash run.sh --tests`.
