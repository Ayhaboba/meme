import base64
import struct
import unittest

from latency_fee_probe import unbase58
from pumpswap import PROGRAM, POOL as DISC, WSOL

from research.marathon_execution.venue_costs import MINT, breakeven, fee_table, fresh_vault_fields


class Fees(unittest.TestCase):
    def test_exact_fee_threshold(self):
        for lot in (.25,.75,2.,5.):
            p=breakeven(lot,57.75,.0125,.0125,28952,154600,.0025)
            n1=28952*57.75/1e9
            n2=154600*57.75/1e9
            m=p['required_marginal_drift']+1
            q=(lot-n1)/(1+.0125)*m*(1-.0125)*(1-.0025)**2-n2
            self.assertAlmostEqual(q,lot)
            self.assertGreater(p['fee_only_flat_mark_drag_usd'],0)

    def test_smaller_notional_has_higher_strike_with_same_network(self):
        a,b=[breakeven(q,57.75,.0125,.0125,10000,5000) for q in (.25,2)]
        self.assertGreater(a['required_marginal_drift'],b['required_marginal_drift'])

    def test_network_fee_not_affordable_refused(self):
        with self.assertRaises(ValueError):
            breakeven(.01,57.75,.0125,.0125,1_000_000,5000)

    def test_static_scenarios_do_not_merge_same_quote_rate_into_same_fee(self):
        rows=[f for f in fee_table() if f['lot_usd']==.75]
        main={v['id']:v for v in rows}
        self.assertGreater(main['swap_low_cap_archived_network_p90_twice']['required_marginal_drift'],
                           main['swap_low_cap_archived_network_median_twice']['required_marginal_drift'])

    def test_signed_virtual_reserve_used_and_accrual_not_double_subtracted(self):
        p=bytearray(287)
        p[:8]=DISC
        p[43:75]=unbase58(MINT)
        p[75:107]=unbase58(WSOL)
        p[171:203]=unbase58(WSOL)  # synthetic identifier only
        p[245:261]=(-120).to_bytes(16,'little',signed=True)
        struct.pack_into('<2Q',p,271,25,95)
        q=bytearray(165)
        q[:32]=unbase58(WSOL)
        struct.pack_into('<Q',q,64,1000)
        def obj(buf,owner):
            return dict(owner=owner,executable=False,data=[base64.b64encode(buf).decode(),'base64'])
        ans=dict(result=dict(context=dict(slot=4),value=[obj(p,PROGRAM),
            obj(q,'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA')]))
        x=fresh_vault_fields(ans,WSOL)
        self.assertEqual(x['virtual_quote_signed'],-120)
        self.assertEqual(x['effective_quote'],880)
        with self.assertRaisesRegex(ValueError,'association'):
            fresh_vault_fields(ans,MINT)
