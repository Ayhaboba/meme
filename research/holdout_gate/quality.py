"""Non-economic evidence summary. Trust the underlying audit, never just row counts."""

def evidence(m):
    # A caller cannot turn a published minute-count into an independent reconciliation.
    w=m.get("planned_windows")
    seen=m.get("window_ids_independently_reconciled")
    scheduled=m.get("scheduled_decision_ids")
    dispositions=m.get("all_decision_ids_with_disposition")
    complete=(type(w) is int and w>0 and isinstance(seen,list) and len(seen)==w
              and all(type(i) is int for i in seen) and set(seen)==set(range(w))
              and m.get("independent_inventory_anchored_both_ends") is True
              and m.get("inventory_source") in ("independent_finalized_inventory",)
              and isinstance(scheduled,list) and bool(scheduled) and isinstance(dispositions,list)
              and all(type(i) is str and i for i in scheduled+dispositions)
              and len(scheduled)==len(set(scheduled))==len(dispositions)==len(set(dispositions))
              and set(scheduled)==set(dispositions))
    rows=m.get("audited_revisions")
    demanded=m.get("all_admitted_revision_ids")
    covered=(isinstance(demanded,list) and bool(demanded) and isinstance(rows,dict)
             and all(type(i) is str and i for i in demanded)
             and len(set(demanded))==len(demanded) and set(demanded)==set(rows)
             and all(isinstance(r,dict) for r in rows.values()))
    from research.causal_clock.gate import stage_at
    def every(pred):
        return bool(covered) and all(pred(k,r) for k,r in rows.items())
    clocks=every(lambda k,r:r.get("quote_id")==k and stage_at(r,r.get("decision"))=="quote_ready")
    # Exact-asset and fee/capacity conclusions are *attestations*, not measured by this wrapper.
    # Require binding to this revision and to the cutoff verified above.
    asset=clocks and every(lambda k,r:r.get("asset_proof_for")==k and r.get("asset")=="native_SOL"
                           and r.get("proof_source") in ("independent_pump_instruction","independent_curve_snapshot"))
    prices=clocks and every(lambda k,r:r.get("cost_capacity_for")==k and
                            r.get("cost_capacity_status") in ("exact_prestate_fullsize_all_costs","precommitted_conservative_bound"))
    return {"complete_independent_inventory_and_denominator":complete,
            "receipt_decoder_proof_and_consumer_clocks_for_admitted_revisions":clocks,
            "independent_exact_sol_asset_known_before_cutoff":asset,
            "ordered_actual_size_reserves_and_two_sided_costs_or_bounds":prices}

# Non-economic findings already recorded in the pinned notes. An empty field is
# unknown, not a statement that no market events occurred on that date.
AUG17_PRIOR={"planned_windows":48,"raw_occupied_minutes_reported":1440,
             "previous_qa_utc":"00:00..00:30","trade_ingest_present":True,"txmeta_receipt_present":False,
             "window_ids_independently_reconciled":None,"scheduled_decision_ids":None,
             "all_admitted_revision_ids":None,"audited_revisions":None}
