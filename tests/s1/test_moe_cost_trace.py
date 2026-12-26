# [TAG_MOE_TRACE_CHECK] S1 0567 synthetic replay tests.
import io
import struct
import unittest

from moe_cost_trace import Replay, verify


def fixture():
    mct = b"MCT1" + struct.pack("<7I2d3QI2Q", 1, 1, 1, 0, 8, 1, 0, 1, 1, 384, 384, 4, 2, 16, 32)
    log = b"MCOST1 2 1\nG 0 4 48\n"
    for seq, key in enumerate([0, 1, 2, 3, 0, 4]):
        mct += struct.pack("<4i", 0, 1, 1, key)
        hit = int(seq == 4)
        log += f"R {seq} 0 0 1 {hit} {1-hit} {seq*20} {seq*20+20} -1 -1\n".encode()
        if not hit:
            log += f"F {key} {key if seq < 4 else 1} 20\n".encode()
    return mct, log + b"END 6\n"


def check(mct, log):
    return verify(io.BufferedReader(io.BytesIO(mct)), io.BytesIO(log))


def replay_cost(events, active):
    # Recompute the route independently of both C++ outputs. The price function
    # is consulted only after every slot is selected.
    bank = Replay(8, 4, 48, active)
    now = 1
    total = misses = proposals = 0
    for key, pricey, gap in events:
        now += gap
        _, plan, choice = bank.predict(0, [key], 1, now)
        rows = [(e, s, 1000 if e == pricey else 20) for e, s in plan]
        price = sum(us for _, _, us in rows)
        bank.record(0, 1, now, now + price, rows)
        now += price
        misses += len(rows)
        proposals += choice[0] >= 0
        total += price
    return total, misses, proposals


class CostTrace(unittest.TestCase):
    def test_baseline(self):
        for mode in (1, 2):
            mct, log = fixture()
            result = check(mct, log.replace(b"MCOST1 2", f"MCOST1 {mode}".encode()))
            self.assertEqual((result["lookups"], result["hits"], result["fills"]), (6, 1, 5))
            self.assertEqual((result["fill_bytes"], result["worker_us"], result["proposals"]), (240, 100, 0))

    def test_reject_partial_or_mixed(self):
        mct, log = fixture()
        for bad in (b"", log[:-1], log + b"END 6\n", log.replace(b"END 6", b"END 5"),
                    log.replace(b"F 0", b"F 1"), log.replace(b"F 4 1", b"F 4 0"),
                    log.replace(b"R 5", b"R 6"), log.replace(b"MCOST1 2", b"MCOST1 0"),
                    log.replace(b"F 0 0 20", b"F 0 0 60000001"), log.replace(b"100 120", b"90 120"),
                    log.replace(b"20 -1 -1", b"20 1 2"), log.replace(b"G 0 4 48", b"G 0 4 16")):
            with self.assertRaises((ValueError, struct.error)):
                check(mct, bad)
        for bad in (b"", b"MCT2" + mct[4:], mct[:-1], mct + b"x", mct[:-4] + struct.pack("<i", 8)):
            with self.assertRaises((ValueError, struct.error)):
                check(bad, log)

    def test_prior_only(self):
        for active in (True, False):
            bank = Replay(8, 4, 48, active)
            for i in range(4):
                bank.step(0, [i], 1, i*100, (i+1)*100, 0, [(i, i, 100)], (-1, -1))
            bank.readings[0, 0].extend([(400, 1000), (400, 1000), (400, 1000)])
            bank.readings[0, 1].extend([(400, 20), (400, 20), (400, 20)])
            bank.step(0, [4], 1, 500, 700, 0, [(4, int(active), 200)], (0, 1))
            self.assertIn((0, int(not active)), bank.locations)

    def test_cost_shift(self):
        events = [(phase + i%5, 2*phase, 120000001 if i == 0 else 0)
                  for phase in (0, 2) for i in range(2000)]
        plain = replay_cost(events, False)
        adjusted = replay_cost(events, True)
        self.assertEqual((plain[0], adjusted[0]), (790140, 68140))
        self.assertEqual((plain[2], adjusted[2]), (723, 723))
        equal = [(k, -1, gap) for k, _, gap in events]
        self.assertEqual(replay_cost(equal, False), replay_cost(equal, True))
        self.assertEqual(replay_cost(equal, True)[2], 0)

    def test_no_future_order_or_price(self):
        # A previous cheap victim can become the most costly next miss.
        events = [(i%5, 0, 0) for i in range(15)] + [(1, 1, 0)]
        plain = replay_cost(events, False)
        adjusted = replay_cost(events, True)
        self.assertEqual(adjusted[0] - plain[0], 1000)

    def test_coalescence(self):
        def step(n, us):
            bank = Replay(8, 4, 48, True)
            bank.step(0, [0, 1], n, 0, 40, 0, [(0, 0, us), (1, 1, 0)], (-1, -1))
        for n in (1, 2):
            step(n, 0)
            with self.assertRaises(ValueError):
                step(n, 20)


if __name__ == "__main__":
    unittest.main()
