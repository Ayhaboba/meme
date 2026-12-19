"""Finite, read-only reconciliation of one pinned public WSOL PumpSwap sell."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen

from latency_fee_probe import FINAL_TX, other_movements, priority, rpc, unbase58
from pumpswap import POOL as POOL_DISC, PROGRAM, SELL, TOKENS, WSOL, address, decoded, event_data

SIGNATURE = 'edmUUCzY956sU2WUx6yPGSWuzh3Pw6AQQu9hfGtQY9VvcMXroQ94QTY5caazeYBDxqqZV2ZnUe87N6VtVmC2wxV'
POOL = '9Gc6Dz6e6RZuheErc3CjW3gRbpUbyjZ5tfdaMrxgXzDG'
MINT = 'F9pY3YEQAkZwqPf7rymEgE9RWXcwtseQuBcc8Fwmpump'
SELL_IX = {bytes.fromhex('33e685a4017f83ad'):'sell',bytes.fromhex('5df6823ce7e940b2'):'sell_v2'}
LAMPORTS_PER_SOL = 10**9


def check(ok, error):
    if not ok:
        raise ValueError(error)


def amounts(tx, account, mint):
    msg=tx['transaction']['message']
    indexes=[i for i,k in enumerate(msg['accountKeys']) if k['pubkey']==account]
    check(len(indexes)==1,'missing or duplicate transaction account')
    index=indexes[0]
    v=[]
    for f in ('preTokenBalances','postTokenBalances'):
        items=[q for q in tx['meta'].get(f,()) if q.get('accountIndex')==index]
        check(len(items)==1 and items[0].get('mint')==mint,'wrong or unobserved quote/base mint or balance')
        v.append(int(items[0]['uiTokenAmount']['amount']))
    return v


def reconcile(tx):
    meta,tr=tx['meta'],tx['transaction']
    check(meta['err'] is None and tr['signatures'][0]==SIGNATURE,'not the fixed finalized sell receipt')
    ix=tr['message']['instructions']+[i for j in meta.get('innerInstructions',()) for i in j['instructions']]
    selected=[]
    for i in ix:
        raw=i.get('data')
        if i.get('programId')==PROGRAM and isinstance(raw,str) and len(raw)<=90:
            kind=SELL_IX.get(unbase58(raw)[:8])
            if kind is not None and i.get('accounts',[])[:1]==[POOL]:
                selected.append((kind,i))
    check(len(selected)==1,'expected exactly one fixed pool sell instruction')
    kind,ix=selected[0]
    a=ix['accounts']
    check(a[3:5]==[MINT,WSOL],'only the specified native SOL/WSOL pair')
    events=event_data(meta.get('logMessages',()))
    check(len(events)==1 and events[0][:8]==SELL and address(events[0][120:152])==POOL,
          'one committed sell event for the verified pool required')
    e=events[0]
    base_in=struct.unpack_from('<Q',e,16)[0]
    gross,lp_bp,lp,p_bp,protocol,without_lp,user=struct.unpack_from('<7Q',e,64)
    creator_bp,creator,cashback_bp,cashback,buyback_bp,buyback=struct.unpack_from('<6Q',e,344)
    pre_base,post_base=amounts(tx,a[7],MINT)
    pre_quote,post_quote=amounts(tx,a[8],WSOL)
    check(post_base-pre_base==base_in,'base reserve movement does not reconcile')
    check(gross-lp==without_lp and without_lp-protocol-creator-cashback==user and buyback<=protocol,
        'venue fee movement does not reconcile')
    # v2 sweeps protocol/creator later; buyback is the direct subset of protocol.
    check(cashback==0 or kind=='sell','cashback v2 destination is not attested')
    actual_debit=without_lp if kind=='sell' else user+buyback
    check(pre_quote-post_quote==actual_debit,'quote reserve movement does not reconcile')
    retained=without_lp-actual_debit
    event_pre_base,event_pre_quote=struct.unpack_from('<2Q',e,48)
    check((pre_base,pre_quote)==(event_pre_base,event_pre_quote),
        'effective reserve differs from vault; not pricing outstanding liabilities by assumption')
    # Pure raw-vault price deliberately falsified by this v2 receipt. Reverse
    # inference only diagnoses missing effective state; not a replay from a quote.
    raw_prediction=pre_quote*base_in//(pre_base+base_in)
    den=pre_base+base_in
    lower=(gross*den+base_in-1)//base_in
    upper=((gross+1)*den+base_in-1)//base_in-1
    tip,funding=other_movements(tx)
    n=meta['fee']
    pr=priority(tx,n)
    return dict(instruction=kind,block_time=tx['blockTime'],slot=tx['slot'],base_in=base_in,
        pre_base_vault=pre_base,pre_quote_vault=pre_quote,raw_vault_price_counterexample=raw_prediction,
        implied_effective_quote_range_not_snapshot=[lower,upper],
        gross_quote_lamports=gross,pool_quote_debit_lamports=pre_quote-post_quote,
        user_quote_out_lamports=user,lp=lp,protocol=protocol,creator_field=creator,cashback=cashback,
        retained_protocol_and_creator_lamports=retained,
        buyback_subset_of_protocol=buyback,fees_bps=[lp_bp,p_bp,creator_bp],
        cashback_bps=cashback_bp,buyback_field_bps=buyback_bp,transaction_fee=n,
        priority_included=pr,transaction_base_fee=n-pr if pr is not None else None,
        same_transaction_known_tip=tip,account_funding_not_cost=funding,quote_vault_address=a[8],
        caveat='one observed pool leg, transaction-level network; no assertion of wallet net or true roundtrip')


def fresh_vault_fields(resp, expected_vault):
    check('error' not in resp,'RPC account snapshot unavailable')
    result=resp['result']
    pool,quote=result['value']
    pb,qb=decoded(pool),decoded(quote)
    check(pool.get('owner')==PROGRAM and pb[:8]==POOL_DISC and len(pb)>=287 and
          quote.get('owner') in TOKENS and len(qb)>=165,'owner or frozen account layout mismatch')
    check((address(pb[43:75]),address(pb[75:107]),address(pb[171:203]),address(qb[:32]))==
          (MINT,WSOL,expected_vault,WSOL),'snapshot pair or quote-vault association mismatch')
    v=int.from_bytes(pb[245:261],'little',signed=True)
    raw=int.from_bytes(qb[64:72],'little')
    protocol,creator=struct.unpack_from('<QQ',pb,271)
    check(raw+v>0,'nonpositive effective reserves')
    return dict(slot=result['context']['slot'],raw_vault=raw,virtual_quote_signed=v,
        effective_quote=raw+v,accrued_protocol=protocol,accrued_creator=creator,
        not_the_historical_preswap_snapshot=True)


def fresh_vault(expected_vault):
    body=json.dumps(dict(jsonrpc='2.0',id=1,method='getMultipleAccounts',
        params=[[POOL,expected_vault],dict(commitment='finalized',encoding='base64')])).encode()
    req=Request('https://api.mainnet-beta.solana.com',body,{'Content-Type':'application/json'})
    with urlopen(req,timeout=7) as f:
        blob=f.read((128<<10)+1)
    check(len(blob)<=128<<10,'unexpected account response size')
    return fresh_vault_fields(json.loads(blob),expected_vault)


def breakeven(budget,sol_usd,fee_buy,fee_sell,network_buy,network_sell,slippage_frac=0.):
    """Solve exact fee-only break-even price multiple, no own impact."""
    bn=network_buy*sol_usd/LAMPORTS_PER_SOL
    sn=network_sell*sol_usd/LAMPORTS_PER_SOL
    check(budget>bn>=0 and sn>=0 and 0<=fee_buy<1 and 0<=fee_sell<1 and 0<=slippage_frac<1,
        'undefined budgets or expenses')
    efficiency=(1-fee_sell)*(1-slippage_frac)**2/(1+fee_buy)
    return dict(fee_only_flat_mark_drag_usd=budget-((budget-bn)*efficiency-sn),
                required_marginal_drift=(budget+sn)/((budget-bn)*efficiency)-1.)


def fee_table():
    out=[]
    for n,fee,net,slip in (
        ('curve_response_floor',.0125,5000,0.),
        ('curve_old_archive_assumptions',.0125,130000,.0025),
        ('swap_low_cap_observed_same_receipt_twice',.0125,13141,0.),
        ('swap_low_cap_archived_network_median_twice',.0125,28952,0.),
        ('swap_low_cap_archived_network_p90_twice',.0125,154600,0.),
        ('swap_high_cap_document_floor_network5000',.003,5000,0.),
        ('swap_high_cap_document_tier_depth_unknown',.003,28952,0.),
    ):
        for lot in (.25,.75,2.,5.):
            out.append(dict(id=n,lot_usd=lot,sol_usd_assumed=57.75,
                venue_fee_per_side=fee,network_each_lamports=net,per_side_slip=slip,
                **breakeven(lot,57.75,fee,fee,net,net,slip)))
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rpc',action='store_true',help='one bounded getTransaction request, no writes')
    mode.add_argument('--receipt',type=Path)
    mode.add_argument('--cost-table-only',action='store_true')
    p.add_argument('--fresh-vault',action='store_true',help='optional separate bounded account read')
    a=p.parse_args()
    tx=rpc('https://api.mainnet-beta.solana.com','getTransaction',[SIGNATURE,FINAL_TX]) if a.rpc else (
        json.loads(a.receipt.read_text()) if a.receipt else None)
    if a.rpc: check(tx is not None,'receipt unavailable from this RPC')
    result=reconcile(tx) if tx else None
    snap=fresh_vault(result['quote_vault_address']) if a.fresh_vault and result else None
    print(json.dumps(dict(receipt=result,separate_fresh_vault=snap,scenarios=fee_table()),indent=2,allow_nan=False))
