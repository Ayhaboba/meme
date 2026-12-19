"""Reconcile one confirmed historical native-SOL curve swap; no execution APIs."""
from dataclasses import dataclass
from typing import Literal

MAX_U64 = (1 << 64) - 1


@dataclass(frozen=True)
class Evidence:
    side: Literal["buy", "sell"]
    program_verified: bool
    native_sol_verified: bool
    finalized_success: bool
    isolated_wallet_movement: bool
    wallet_is_payer: bool | None
    curve_lamports: int | None
    protocol_lamports: int | None
    creator_lamports: int | None
    cashback_lamports: int | None
    buyback_lamports: int | None
    tx_network_lamports: int | None
    wallet_pre_lamports: int | None
    wallet_post_lamports: int | None


@dataclass(frozen=True)
class Result:
    status: Literal["exact", "unknown", "mismatch"]
    reason: str
    trade_fee_lamports: int | None = None
    wallet_network_lamports: int | None = None
    wallet_drag_lamports: int | None = None
    wallet_delta_lamports: int | None = None


def reconcile(e: Evidence) -> Result:
    """Exact only for the decoded split convention and a matched native balance.

    Caller must verify event provenance and isolation (one swap by that wallet,
    no other wallet-native moves such as account funding, refunds or tips).
    Cashback input is the separate amount deducted/credited to an accumulator,
    not a rebate already received. A null is never interpreted as zero.
    """
    if e.side not in ("buy", "sell"):
        return Result("unknown", "unsupported direction")
    if not all(x is True for x in (
        e.program_verified, e.native_sol_verified, e.finalized_success,
        e.isolated_wallet_movement
    )):
        return Result("unknown", "venue, SOL, finality or wallet isolation unproven")
    if type(e.wallet_is_payer) is not bool:
        return Result("unknown", "payer attribution missing")
    values = (e.curve_lamports, e.protocol_lamports, e.creator_lamports,
              e.cashback_lamports, e.buyback_lamports, e.tx_network_lamports,
              e.wallet_pre_lamports, e.wallet_post_lamports)
    if not all(type(v) is int and 0 <= v <= MAX_U64 for v in values):
        return Result("unknown", "incomplete or invalid integer lamport evidence")
    amount, protocol, creator, cashback, buyback, network, pre, post = values
    if amount == 0:
        return Result("unknown", "zero curve principal")
    if buyback > protocol:
        return Result("mismatch", "buyback cannot exceed inclusive protocol fee")
    trade_fee = protocol + creator + cashback
    if e.side == "sell" and trade_fee > amount:
        return Result("mismatch", "sell venue charges exceed curve principal")
    wallet_network = network if e.wallet_is_payer else 0
    principal = -amount if e.side == "buy" else amount
    actual_delta = post - pre
    if principal - trade_fee - wallet_network != actual_delta:
        return Result("mismatch", "decoded charge does not reconcile to wallet balance")
    return Result("exact", "matched isolated finalized wallet delta", trade_fee,
                  wallet_network, trade_fee + wallet_network, actual_delta)
