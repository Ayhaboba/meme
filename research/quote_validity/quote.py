"""Fail-closed, offline quote diagnostics, never an assertion a trade landed."""
from dataclasses import dataclass

MAX = 2**64 - 1
RULE = "pump-native-idl-3c6721a6:buy_exact_sol_in/sdk-1.36.0:sell"


def uint(v):
    return type(v) is int and 0 <= v <= MAX


def ceilfee(x, bps):
    return (x * bps + 9_999) // 10_000


@dataclass(frozen=True)
class Snapshot:
    mint: str
    native_curve_verified: bool     # proven venue, SOL units, untaxed supported base
    rule: str                       # pinned rules, including effective fee convention
    before_order_proven: bool       # from distinct ordered state, never own post-state
    complete: bool
    observed_ms: int                # live observation on one local monotonic clock
    usable_ms: int                  # available after decoding/proof, same clock
    virtual_sol: int
    virtual_tokens: int             # raw base units, not decimal-adjusted tokens
    real_sol: int
    real_tokens: int
    protocol_bps: int
    creator_bps: int                # effective rate; not extra cashback/buyback
    fee_schedule_verified: bool


@dataclass(frozen=True)
class Order:
    mint: str
    side: str                       # buy: spendable SOL lamports; sell: raw token amount
    amount: int
    min_output: int                 # tokens on buy; SOL after venue fee on sell
    not_before_ms: int              # includes predeclared side-specific latency
    expires_ms: int
    max_age_ms: int
    network_lamports: int           # separate from venue fee and SOL trade budget


@dataclass(frozen=True)
class Estimate:
    status: str
    reason: str
    out: int | None = None           # output after venue fees; None is NOT zero
    wallet_sol_change: int | None = None  # buy: reserved limit, sell: net estimate


def quote(s: Snapshot, o: Order, at_ms: int) -> Estimate:
    def no(reason):
        return Estimate("not_quoted", reason)
    if not s.mint or s.mint != o.mint or s.native_curve_verified is not True:
        return no("unproved_mint_venue_or_units")
    if s.rule != RULE or s.fee_schedule_verified is not True:
        return no("unproved_instruction_or_fee_schedule")
    if s.before_order_proven is not True or s.complete is not False:
        return no("no_pretrade_open_curve")
    if o.side not in ("buy", "sell"):
        return no("unsupported_side")
    values = (s.observed_ms, s.usable_ms, at_ms, o.not_before_ms, o.expires_ms,
              o.max_age_ms, s.virtual_sol, s.virtual_tokens, s.real_sol,
              s.real_tokens, s.protocol_bps, s.creator_bps, o.amount,
              o.min_output, o.network_lamports)
    if not all(map(uint, values)):
        return no("invalid_or_missing_integer")
    if not s.observed_ms <= s.usable_ms <= at_ms or not o.not_before_ms <= at_ms <= o.expires_ms:
        return no("not_available_in_execution_window")
    if at_ms - s.observed_ms > o.max_age_ms:
        return no("stale_state")
    x, y = s.virtual_sol, s.virtual_tokens
    p, c = s.protocol_bps, s.creator_bps
    if not x or not y or not o.amount or not s.real_tokens or s.real_tokens > y or s.real_sol > x or p+c > 10_000:
        return no("unsupported_reserves_amount_or_rates")
    if o.side == "buy":
        n = o.amount * 10_000 // (10_000 + p + c)
        n -= max(0, n + ceilfee(n, p) + ceilfee(n, c) - o.amount)
        if n <= 1:
            return no("dust")
        out = (n-1) * y // (x+n-1)
        if out > s.real_tokens:
            return no("insufficient_real_tokens_for_full_quote")
        wallet = -(o.amount + o.network_lamports)  # reservation, not final debit
    else:
        gross = o.amount * x // (y + o.amount)
        if gross > s.real_sol:
            return no("insufficient_real_sol")
        out = gross - ceilfee(gross, p) - ceilfee(gross, c)
        wallet = out - o.network_lamports
    if out <= 0 or out < o.min_output:
        return no("dust_or_below_order_minimum")
    return Estimate("estimate_only", "not_a_fill", out, wallet)


def exact_token_buy_principal(tokens, virtual_sol, virtual_tokens, real_tokens):
    """Pinned SDK exact-token 'buy' principal only; distinct from buy_exact_sol_in."""
    if not all(map(uint, (tokens, virtual_sol, virtual_tokens, real_tokens))):
        raise ValueError("integer reserves required")
    if not (virtual_sol and 0 < tokens <= real_tokens <= virtual_tokens and tokens < virtual_tokens):
        raise ValueError("unsupported full size")
    return tokens * virtual_sol // (virtual_tokens - tokens) + 1
