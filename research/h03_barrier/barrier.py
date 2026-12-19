"""H03 reserve thresholds. Only the pinned pure quote adapter prices a proven state."""
from dataclasses import dataclass, replace
from math import hypot, isfinite, sqrt

from research.quote_validity.quote import MAX, Order, Snapshot, quote, uint

DEN = 10_000


@dataclass(frozen=True)
class Barrier:
    status: str
    x: int | None = None
    net: int | None = None


def continuous_x(tokens, invariant, gross_required):
    """Stable positive root for a*x*x/(k+a*x) >= b, in homogeneous units."""
    if not all(isfinite(x) and x > 0 for x in (tokens, invariant, gross_required)):
        raise ValueError("positive finite tokens, invariant and target required")
    # sqrt(k)*sqrt(b)/sqrt(a) avoids an avoidable k*b intermediate product.
    return gross_required / 2 + hypot(gross_required / 2,
                                      sqrt(invariant) * sqrt(gross_required) / sqrt(tokens))


def projected_exit_barrier(
    state: Snapshot, order: Order, at_ms: int, paid: int,
    x_max: int, capacity: int, *, haircut_bps: int = 0,
) -> Barrier:
    """Minimum x on an explicitly bounded offline hypothetical path.

    y=floor(k/x), with k fixed to observed virtual reserve product. 'capacity'
    is a fixed conservative real SOL ceiling across this scenario, not an
    inference from virtual reserves. Caller supplies a pre-migration x_max.
    All units are raw integers; paid includes entry fees and costs. Fees are
    the proven snapshot's configuration and held fixed along the projection.
    No result promises inclusion, a later quote, or mutable fee continuity.
    """
    if not all(map(uint, (paid, x_max, capacity, haircut_bps))) or not paid or haircut_bps >= DEN:
        return Barrier("invalid_projection")
    if order.side != "sell" or not uint(order.amount) or not order.amount:
        return Barrier("invalid_order")
    current = quote(state, order, at_ms)
    # Capacity, dust and min_output can change in the projection; the evidence checks cannot.
    if current.status != "estimate_only" and current.reason not in {
        "insufficient_real_sol", "dust_or_below_order_minimum"
    }:
        return Barrier(current.reason)
    x0 = state.virtual_sol
    if not (x0 <= x_max and capacity <= state.real_sol):
        return Barrier("unproven_projection_domain")
    invariant = x0 * state.virtual_tokens
    # Retain enough modeled virtual tokens that the fixed verified real token
    # balance is supported. A changing real-token balance needs a different path.
    x_max = min(x_max, invariant // state.real_tokens)
    if x0 > x_max:
        return Barrier("unproven_projection_domain")
    a = order.amount
    p, c = state.protocol_bps, state.creator_bps
    slope = DEN - p - c
    if slope <= 0:
        return Barrier("not_reached_within_projection")
    required = max(order.min_output, ((paid + order.network_lamports) * DEN
                  + DEN - haircut_bps - 1) // (DEN - haircut_bps))
    gross_lo = (required * DEN + slope - 1) // slope
    # net(g)=g-ceil(g*p/DEN)-ceil(g*c/DEN); it can fall at a double
    # ceil transition. Above g_sure every possible rounding residue passes.
    gross_sure = ((required + 2) * DEN + slope - 1) // slope

    def gross(x):
        return a * x // (invariant // x + a)

    def first_at_least(target, left):
        lo, hi = left, x_max + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if gross(mid) >= target:
                hi = mid
            else:
                lo = mid + 1
        return lo

    target = gross_lo
    left = x0
    while target <= capacity:
        x = first_at_least(target, left)
        if x > x_max:
            break
        g = gross(x)
        if g > capacity:       # monotone gross; no later state can fit
            break
        snap = replace(state, virtual_sol=x, virtual_tokens=invariant // x, real_sol=capacity)
        result = quote(snap, order, at_ms)
        if result.out is not None:
            net = result.out * (DEN - haircut_bps) // DEN - order.network_lamports
            if net >= paid:
                return Barrier("projected_threshold", x, net)
        if g >= gross_sure:
            raise RuntimeError("pinned sell adapter violated stated fee/rounding bound")
        # Jump past this gross level, not just past x, to skip equal outputs.
        target, left = g + 1, x + 1
    return Barrier("not_reached_within_projection")
