"""Offline two-head audit for a frozen, one-position BUY cohort. Money: integer cents."""
from dataclasses import dataclass
from math import isfinite


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Ticket:
    id: str
    mint: str
    decision: int
    deadline: int
    cost: int  # all-in entry debit, including paid fees
    action: str = 'BUY'


@dataclass(frozen=True)
class Forecast:
    ticket: Ticket
    asof: int  # time the score was available, not block time
    p_quote: float
    conditional_pnl: float  # cents, net; conditional on a priced close


@dataclass(frozen=True)
class Outcome:
    ticket: Ticket
    buy: int
    observed_through: int
    continuous: bool  # independently established coverage from buy; not WS-health alone
    quote_ready: int | None = None  # first usable exit quote at the predetermined size
    closed: int | None = None
    proceeds: int | None = None  # observed net exit credit after all costs; None != zero


def _index(rows, get_ticket):
    out = {}
    for row in rows:
        t = get_ticket(row)
        require(isinstance(t.id, str) and t.id and t.id not in out, 'missing or duplicate ticket ID')
        out[t.id] = row
    return out


def audit(cohort, forecasts, outcomes, *, capital=2000, reference_p=.75):
    """Use a separately precommitted cohort, never an inner join of successful exits.

    This is a falsification gate, not a way to authorize a strategy. Inputs must use
    one monotonic clock and an externally established fixed execution/fee policy.
    """
    plan = _index(cohort, lambda t: t)
    fs = _index(forecasts, lambda f: f.ticket)
    obs = _index(outcomes, lambda o: o.ticket)
    require(plan and plan.keys() == fs.keys() == obs.keys(), 'frozen cohort mismatch')
    require(type(capital) is int and capital > 0 and type(reference_p) in (float, int)
            and 0 <= reference_p <= 1, 'invalid capital/reference')
    cash = capital
    known_pnl = known = locked = 0
    brier, reference, errors = [], [], []
    occupied_until = -1
    contract = None
    for t in sorted(plan.values(), key=lambda key: key.decision):
        f, o = fs[t.id], obs[t.id]
        require(t == f.ticket == o.ticket, 'contract mismatch')
        require(t.action == 'BUY' and isinstance(t.mint, str) and t.mint and type(t.cost) is int
                and 0 < t.cost <= cash, 'invalid action, mint or stake')
        require(all(type(v) is int for v in (f.asof, t.decision, t.deadline, o.buy, o.observed_through))
                and 0 <= f.asof <= t.decision < o.buy <= t.deadline and o.buy <= o.observed_through,
                'invalid or late clock')
        require(type(o.continuous) is bool, 'coverage status required')
        spec = (t.cost, t.deadline-t.decision)
        require(contract in (None, spec), 'changed stake or deadline horizon')
        contract = spec
        require(occupied_until is not None and occupied_until < t.decision,
                'one-position account already occupied at decision')
        require(type(f.p_quote) in (int, float) and 0 <= f.p_quote <= 1
                and type(f.conditional_pnl) in (int, float) and isfinite(f.conditional_pnl), 'invalid forecast')
        if o.quote_ready is not None:
            require(type(o.quote_ready) is int and o.buy < o.quote_ready <= min(t.deadline, o.observed_through),
                    'quote not ready inside observed execution window')
        if o.quote_ready is not None or (o.continuous and o.observed_through >= t.deadline):
            available = int(o.quote_ready is not None)
            brier.append((f.p_quote-available)**2)
            reference.append((reference_p-available)**2)
        cash -= t.cost
        require((o.closed is None) == (o.proceeds is None), 'exit needs timestamp AND net proceeds')
        if o.closed is None:
            locked += t.cost
        else:
            require(type(o.closed) is int and o.quote_ready is not None
                    and o.quote_ready <= o.closed <= min(o.observed_through, t.deadline)
                    and type(o.proceeds) is int and o.proceeds >= 0, 'unverified priced exit')
            cash += o.proceeds
            net = o.proceeds - t.cost
            known += 1
            known_pnl += net
            errors.append(abs(f.conditional_pnl-net))
        occupied_until = o.closed  # None locks the slot; future BUYs cannot be scored as filled
    mean = lambda values: sum(values)/len(values) if values else None
    stress = cash-capital  # no future proceeds or further charges, NOT a reported realized loss
    return dict(tickets=len(plan), priced_exits=known, unknown_exits=len(plan)-known,
                quote_labels=len(brier), censored_quote_labels=len(plan)-len(brier),
                brier=mean(brier), brier_reference=mean(reference), conditional_mae_cents=mean(errors),
                known_pnl_cents=known_pnl, locked_cost_cents=locked, free_cash_cents=cash,
                wait_pnl_cents=0, portfolio_pnl_cents=None if locked else known_pnl,
                zero_recovery_vs_wait_cents=stress, principal_recovery_vs_wait_cents=known_pnl,
                verdict=('NO_GO_ZERO_RECOVERY' if stress <= 0 else
                         'INCONCLUSIVE_UNRESOLVED' if locked else 'NEEDS_INDEPENDENT_CONTROLS'), promote=False)


def example():
    plan = [Ticket(str(i), 'demo', 10*i, 10*i+8, 75) for i in range(4)]
    scores = [Forecast(t, t.decision, p, 10) for t, p in zip(plan, (.9, .9, .9, .1))]
    seen = [Outcome(t, t.decision+1, t.deadline, True, t.decision+3, t.decision+4, 85)
            for t in plan[:-1]]
    seen.append(Outcome(plan[-1], 31, 38, True))
    return plan, scores, seen


if __name__ == '__main__':
    import json
    print(json.dumps(audit(*example()), sort_keys=True, indent=2))
