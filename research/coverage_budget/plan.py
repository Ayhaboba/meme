"""Plan matched-replay sample size without reading any economic outcomes."""
import argparse
from datetime import date
import json
from math import ceil, floor, isfinite, sqrt
from statistics import NormalDist


def _integer(x, name, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError(f"{name}: expected integer >= {minimum}")
    return x


def _real(x, name, minimum=0):
    if type(x) not in (int, float) or not isfinite(x) or x < minimum:
        raise ValueError(f"{name}: expected finite number >= {minimum}")
    return x


def plan(config, coverage):
    """Coverage counts are decision-time counts, not fills. No return fields."""
    start = date.fromisoformat(config["first_day"])
    pilot_days = _integer(config["pilot_days"], "pilot_days", 2)
    max_days = _integer(config["max_days"], "max_days", pilot_days)
    min_days = _integer(config["min_confirmation_days"], "min_confirmation_days", 2)
    floor_matches = _integer(config["min_matches"], "min_matches", 1)
    min_blocks = _integer(config["min_time_blocks_per_usable_day"], "min_time_blocks_per_usable_day", 1)
    min_mints = _integer(config["min_matched_mints_per_usable_day"], "min_matched_mints_per_usable_day", 1)
    minimum_share = _real(config["min_match_share"], "min_match_share")
    daily_decisions = _integer(config["planned_decisions_per_usable_day"], "planned_decisions_per_usable_day", 1)
    match_rate = _real(config["planning_match_rate"], "planning_match_rate")
    delta = _real(config["minimum_effect_usd_per_matched_attempt"], "minimum_effect_usd_per_matched_attempt")
    alpha, power = (_real(config[k], k) for k in ("alpha", "power"))
    if not (0 < alpha < .5 < power < 1 and delta > 0 and
            0 < minimum_share <= 1 and 0 < match_rate <= 1 and pilot_days < max_days):
        raise ValueError("invalid probability, effect, share, or timebox")
    planned_matched = floor(daily_decisions * match_rate)
    if planned_matched < 1:
        raise ValueError("no matched attempts expected; design not feasible")
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    scenarios = []
    for case in config["scenarios"]:
        between = _real(case["between_day_sd"], "between_day_sd")
        within = _real(case["within_day_sd"], "within_day_sd")
        clusters = min(planned_matched, _integer(case["planning_effective_blocks_per_day"],
                                                "planning_effective_blocks_per_day", 1))
        inflation = _real(case["day_dependence_design_effect"], "day_dependence_design_effect", 1)
        if between == within == 0:
            raise ValueError("at least one planning variance component must be positive")
        sd = sqrt(between**2 + within**2 / clusters)
        power_days = ceil(inflation * (z * sd / delta)**2)
        depth_days = ceil(floor_matches / planned_matched)
        required = max(min_days, power_days, depth_days)
        scenarios.append({"name": case["name"], "planned_daily_sd_usd": round(sd, 6),
                          "planning_effective_blocks_per_day": clusters,
                          "power_days": power_days, "matched_count_days": depth_days,
                          "required_usable_confirmation_days": required,
                          "feasible_within_timebox_even_if_every_day_usable":
                              required <= max_days - pilot_days})
    if not scenarios or len({s["name"] for s in scenarios}) != len(scenarios):
        raise ValueError("provide uniquely named scenarios")
    binding_name = config["binding_scenario"]
    binding = next((s for s in scenarios if s["name"] == binding_name), None)
    if not binding:
        raise ValueError("binding scenario missing")

    reports, seen = [], set()
    for row in coverage:
        if set(row) != {"date", "decisions", "matched", "matched_mints", "matched_time_blocks", "complete"}:
            raise ValueError("coverage must contain only the documented metadata fields")
        utc = date.fromisoformat(row["date"])
        offset = (utc - start).days
        if utc in seen or not 0 <= offset < max_days:
            raise ValueError("duplicate or out-of-timebox date")
        seen.add(utc)
        n, m, mints, blocks = (_integer(row[k], k) for k in
                                 ("decisions", "matched", "matched_mints", "matched_time_blocks"))
        if m > n or mints > m or blocks > m or type(row["complete"]) is not bool:
            raise ValueError("inconsistent coverage counts")
        usable = row["complete"] and mints >= min_mints and blocks >= min_blocks and m / n >= minimum_share
        reports.append({"date": utc.isoformat(), "phase": "pilot" if offset < pilot_days else "confirmation",
                        "decisions": n, "matched": m, "match_share": round(m/n, 6) if n else None,
                        "usable": bool(usable)})
    confirmation = [r for r in reports if r["phase"] == "confirmation" and r["usable"]]
    day_count = len(confirmation)
    match_count = sum(r["matched"] for r in confirmation)
    remaining_days = max_days - pilot_days - sum(r["phase"] == "confirmation" for r in reports)
    if len(reports) == max_days:
        status = ("TIMEBOX_COVERAGE_READY" if day_count >= binding["required_usable_confirmation_days"]
                  and match_count >= floor_matches else "TIMEBOX_INSUFFICIENT")
    elif not binding["feasible_within_timebox_even_if_every_day_usable"]:
        status = "REDESIGN_BEFORE_OPENING_OUTCOMES"
    elif day_count + remaining_days < binding["required_usable_confirmation_days"]:
        status = "TIMEBOX_COVERAGE_IMPOSSIBLE"
    else:
        status = "COLLECT_METADATA_KEEP_OUTCOMES_CLOSED"
    return {"designation": status, "dispatch": "POWER_PLANNING_ONLY_NOT_SIGNIFICANCE_OR_ADMISSION",
            "expected_matched_per_usable_day": planned_matched, "binding_scenario": binding_name,
            "usable_confirmation_days": day_count, "matched_confirmation_attempts": match_count,
            "days": sorted(reports, key=lambda x: x["date"]), "scenarios": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design")
    parser.add_argument("coverage", nargs="?")
    args = parser.parse_args()
    try:
        with open(args.design, encoding="utf-8") as file:
            design = json.load(file)
        rows = []
        if args.coverage:
            with open(args.coverage, encoding="utf-8") as file:
                rows = json.load(file)
        print(json.dumps(plan(design, rows), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as err:
        parser.exit(2, f"invalid planning metadata: {err}\n")


if __name__ == "__main__":
    main()
