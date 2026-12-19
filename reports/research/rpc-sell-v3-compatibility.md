# Solana v1 and Pump SellV3 are different versions

The capture's first four getTransaction `-32015` signatures were re-read via
independent finalized HTTP with maxSupportedTransactionVersion 1. Four resolved to
Solana transaction version 1; each had exact WebSocket logs, a complete trace, one
target event, and a 17-account Pump SellV3 instruction (discriminator
`1c92de7726c469d5`). The earlier verifier rejected all four after the body
became available as an unsupported Pump instruction. Thus requesting version 1
by itself did not produce even retrospective proof for this sample.

[Solana version guide](https://solana.com/developers/cookbook/transactions/versions)
documents resolved version 1 messages without address lookup tables. The
[official Pump IDL at e244b35](https://github.com/pump-fun/pump-public-docs/blob/e244b35ba70864c029411e81ed1bbd4dee4d2926/idl/pump.json)
and [trade documentation](https://github.com/pump-fun/pump-public-docs/blob/e244b35ba70864c029411e81ed1bbd4dee4d2926/docs/instructions/TRADE_V3.md)
give the exact SellV3 role offsets: base 1, quote 2, curve 5, seller 8, system
14 and Pump program 16 (zero-indexed). SellV3 support accepts only the 24-byte
payload and verified native quote, resolved keys, unique target event, matching
seller, and existing exact finality/identity/order/timing conditions. V3 buys
and unrelated v1 layouts remain closed. V3 buys can include synthetic
migration; do not extend on the basis of the discriminator alone.

On the patched independent reread two bodies were returned, and both passed
exact retrospective SOL proof; two transport attempts did not return a body
on that reread. This is not a measured live approval rate. Controlled tests
allow a correctly ordered same-window fixture and refuse the same proof outside
that window, an unresolved account, version 2, an inconsistent seller, an
unsupported V3 buy, non-SOL, mismatched logs, or mismatched slot. Existing
request rate, finality, freshness, and the original capture are not changed
by the proof check. This change cannot remedy a provider timeout or make a
proof available before it was received.

The normal launcher (`bash run.sh --live --paper --mint ...`) also ran
against a controlled loopback HTTP/WS fixture, without submitting any order.
Its HTTP request advertised version 1 and one fresh matching native SellV3
was observed and admitted (1/1). This exercises the real receiver and cutoff
path, not QuickNode or a network latency measurement. The combined project
suite passed 163 tests.
