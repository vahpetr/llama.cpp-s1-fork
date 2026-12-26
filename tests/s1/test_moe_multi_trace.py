"""No model/device access. Controlled prices supplied only for completed reads."""
# [TAG_MOE_TRACE_CHECK] S1 0569 synthetic replay tests.
import io
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moe_multi_trace as multi
from moe_cost_trace import TTL_US
from test_moe_cost_trace import fixture as legacy_fixture


def fixture():
    # Two consecutive reads form one 96-byte transfer. The leader records it.
    header = b"MCT1" + struct.pack("<7I2d3QI2Q", 1, 2, 1, 0, 8, 1, 0, 1, 1, 384, 384, 4, 2, 16, 32)
    requests = struct.pack("<5i",0,2,2,0,1)
    log = b"MCOST2 2 1\nG 0 4 48\nR 0 0 0 1 0 2 10 99\nF 0 0 0 0 89\nF 1 1 1 1 0\nEND 1\n"
    return header+requests, log


def verify(mct, log, legacy=False):
    return multi.verify(io.BufferedReader(io.BytesIO(mct)), io.BytesIO(log), legacy)


class Multi(unittest.TestCase):
    def test_receipt(self):
        mct, log = fixture()
        data = verify(mct,log)
        self.assertEqual((data["runs"],data["worker_us"],data["unknown_runs"],data["measured"]), (1,89,0,0))
        data = verify(mct,log.replace(b" 89\n",b" 0\n"))
        self.assertEqual((data["worker_us"],data["unknown_runs"]), (0,1))
        for bad in (log[:-1], log + b"END 1\n", log.replace(b"F 0 0",b"F 0 1"),
                    log.replace(b"1 1 1 1 0",b"1 1 1 1 3"), log.replace(b"1 1 1 1 0",b"1 1 1 0 0"),
                    log.replace(b"1 1 1 1 0",b"1 1 0 1 0"), log.replace(b" 89\n", b" 60000001\n"),
                    log.replace(b"10 99",b"10 10"), log.replace(b" 4 48",b" 4 49")):
            with self.assertRaises((ValueError,struct.error)):
                verify(mct,bad)

    def test_legacy(self):
        trace = legacy_fixture()
        out = verify(*trace,True)
        self.assertEqual(out["fills"],5)
        self.assertEqual(out["eligibility"]["excluded_bank_or_limit"],4)
        self.assertEqual(out["eligibility"]["insufficient_history"],1)
        with self.assertRaises(ValueError):
            verify(*trace)

    def warm(self, active):
        bank = multi.Replay(64,16,48,active)
        for i in range(9):
            start = i*3000
            hits, rows = bank.predict(0,range(i%3*16,i%3*16+16,2),1,start)
            self.assertEqual(hits,0)
            prices = [1000 if e in (16,18) else 20 for e,_,_,_ in rows]
            bank.observe(0,1,start,start+sum(prices),rows,prices)
        return bank

    def test_two_choices_no_future(self):
        for active in (False,True):
            for layer in (0,1):
                bank = self.warm(active)
                ids = [48,50,52,54,32,34] if not layer else [0,2,4,6,8,10]
                hit, plan = bank.predict(layer,ids,1,30000)
                self.assertEqual(hit, 0 if layer else 2)
                self.assertEqual(sum(a!=b for _,_,a,b in plan),2)
                self.assertEqual(len(set(s for _,s,_,_ in plan)),len(plan))
                self.assertTrue(all(s == (b if active else a) for _,s,a,b in plan))
                reserved = {a for _,_,a,_ in plan}
                self.assertTrue(all(b not in reserved for _,_,a,b in plan if a!=b))
                for key in ids:
                    self.assertIn((layer,key),bank.locations)
                self.assertEqual((0,16) in bank.locations,active)
                self.assertEqual(bank.audit["selected"],2)

    def test_age_filter(self):
        bank = multi.Replay(8,8,48,True)
        for layer in (0,1,0,1):
            _, rows = bank.predict(layer,range(6),1,1000)
            if layer == 0 and len(rows) == 4:
                self.assertEqual(bank.audit["age_under_2"],4)
        self.assertEqual(bank.audit["age_under_2"],8)
        self.assertEqual(bank.audit["selected"],0)

    def test_stale_merge_and_budget(self):
        for ids, n, now in (([48,49,50,51,32,34],1,30000),([48,50,52,54],2,30000),
                            ([48,50,52,54],1,30000+TTL_US),(range(1,19,2),1,30000)):
            bank = self.warm(True)
            _, plan = bank.predict(0,ids,n,now)
            self.assertTrue(all(s==a==b for _,s,a,b in plan))
        bank = self.warm(True)
        bank.readings[0,16].clear()
        _, plan = bank.predict(0,[48,50,52,54,32,34],1,30000)
        self.assertEqual(sum(a!=b for _,_,a,b in plan),1)

    def test_never_break_or_forge_run(self):
        for final in ([48,49,51,52], [48,50,51,53], [48,50,52,53], [48,51,50,48]):
            bank = self.warm(True)
            _, rows = bank.predict(0,final,1,30000)
            base = [(e,a) for e,_,a,_ in rows]
            for i in range(1,len(rows)):
                self.assertEqual(multi.joined(base,i),multi.joined(rows,i))

    def test_later_access_can_reverse_gain(self):
        for next_key, expected in ((16,-2000),(24,2000)):
            totals = []
            for active in (False,True):
                bank = self.warm(active)
                total = 0
                for t, ids in enumerate(([48,50,52,54,32,34], [next_key,next_key+2,32,34,36,38])):
                    start = 30000+t*3000
                    _, rows = bank.predict(0,ids,1,start)
                    prices = [1000 if e in (next_key,next_key+2) else 20 for e,_,_,_ in rows]
                    total += sum(prices)
                    bank.observe(0,1,start,start+sum(prices),rows,prices)
                totals.append(total)
            self.assertEqual(totals[1]-totals[0],expected)


if __name__ == "__main__":
    unittest.main()
