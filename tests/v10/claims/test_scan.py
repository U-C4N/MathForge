"""The producer's scans of a head block (mathforge.kernels.claims): bounded_search counts every point, check_claim stops
at the first point that decides, and both charge the points by blocks of trusted.claims.BLOCK before they run.

The counts are checked against small examples counted by hand and against plain loops; the examples are the first
min(limit, count) assignments of each kind in lexicographic order, the last binder turning fastest. Ranges may be
empty, a single point or negative; a range too large for the budget is refused before it is scanned.
"""

from __future__ import annotations

from math import gcd
import time
import unittest

from mathforge.areas.logic.claims import ClaimScan
from mathforge.claims import parse_claim
from mathforge.errors import InvalidInput
from mathforge.kernels.claims import engine
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.trusted import claims as trusted

from .semantics_cases import CASES

FAST = 2.0  # seconds: a refusal before any scan ends well within this, even on a busy machine


def scan(text, limit=10, limits=None):
    claim = parse_claim(text)
    with computation(limits, fresh=True):
        value, evidence = engine.produce("bounded_search", {"claim": claim, "limit": limit})
    assert evidence == (), evidence
    return value


def check(text, limits=None):
    claim = parse_claim(text)
    with computation(limits, fresh=True):
        value, evidence = engine.produce("check_claim", {"claim": claim})
    assert evidence == (), evidence
    return value


def points(*rows):
    """Assignments from (name, value, name, value, ...) rows."""
    return tuple(tuple(zip(row[::2], row[1::2])) for row in rows)


class CountTests(unittest.TestCase):
    """bounded_search against hand-counted examples."""

    def test_one_binder(self):
        claim = parse_claim("forall n in 1..10: n % 3 = 0")
        self.assertEqual(scan("forall n in 1..10: n % 3 = 0", 10),
                         ClaimScan(claim, 10, 3, 7, points(("n", 3), ("n", 6), ("n", 9)),
                                   points(("n", 1), ("n", 2), ("n", 4), ("n", 5), ("n", 7), ("n", 8), ("n", 10))))

    def test_two_binders_in_lexicographic_order(self):
        claim = parse_claim("exists a in 1..3, b in 1..3: a < b")
        self.assertEqual(scan("exists a in 1..3, b in 1..3: a < b", 100),
                         ClaimScan(claim, 9, 3, 6, points(("a", 1, "b", 2), ("a", 1, "b", 3), ("a", 2, "b", 3)),
                                   points(("a", 1, "b", 1), ("a", 2, "b", 1), ("a", 2, "b", 2), ("a", 3, "b", 1),
                                          ("a", 3, "b", 2), ("a", 3, "b", 3))))

    def test_the_limits_of_the_lists(self):
        text = "forall n in 1..300: n % 3 = 0"
        for limit, holding, failing in ((0, 0, 0), (1, 1, 1), (100, 100, 100)):
            with self.subTest(limit=limit):
                value = scan(text, limit)
                self.assertEqual((value.points, value.holding, value.failing), (300, 100, 200))
                self.assertEqual(value.first_holding, tuple((("n", 3 * k),) for k in range(1, holding + 1)))
                self.assertEqual(value.first_failing, tuple((("n", n),) for n in range(1, 301) if n % 3)[:failing])
        for limit in (101, -1):
            with self.subTest(limit=limit), self.assertRaises(InvalidInput):
                scan(text, limit)

    def test_fewer_examples_than_the_limit(self):
        value = scan("forall n in 1..5: n = 4", 100)
        self.assertEqual((value.holding, value.failing, value.first_holding), (1, 4, points(("n", 4))))
        self.assertEqual(len(value.first_failing), 4)

    def test_empty_single_point_and_negative_ranges(self):
        for text, counts in (("forall n in 5..1: n > 0", (0, 0, 0)), ("exists n in 5..1: n > 0", (0, 0, 0)),
                             ("forall a in 1..3, b in 2..1: a > b", (0, 0, 0)),
                             ("forall a in 3..1, b in 1..10^30: a > b", (0, 0, 0)),
                             ("forall n in 3..3: n = 3", (1, 1, 0)), ("forall n in -3..-3: n = 3", (1, 0, 1)),
                             ("forall n in -5..5: n^3 >= 0", (11, 6, 5)), ("forall n in -5..-1: n < 0", (5, 5, 0))):
            with self.subTest(text):
                value = scan(text, 100)
                self.assertEqual((value.points, value.holding, value.failing), counts)
        self.assertEqual(scan("forall n in -5..5: n^3 >= 0", 1).first_failing, points(("n", -5)))
        self.assertEqual(scan("forall n in -5..5: n^3 >= 0", 1).first_holding, points(("n", 0)))

    def test_nested_quantifiers(self):
        value = scan("forall n in 1..5: exists m in 1..5: m > n", 10)
        self.assertEqual((value.points, value.holding, value.failing), (5, 4, 1))
        self.assertEqual(value.first_failing, points(("n", 5)))
        value = scan("exists a in 1..10: forall b in 1..10: a * b <= 50", 10)
        self.assertEqual((value.points, value.holding, value.failing), (10, 5, 5))
        value = scan("forall a in 1..4, b in 1..4: exists c in 1..8: c = a + b and (forall d in 1..2: d <= c)", 3)
        self.assertEqual((value.points, value.holding, value.failing), (16, 16, 0))

    def test_against_plain_loops(self):
        text = "forall a in -7..7, b in 0..9, c in -2..2: (a * b - c) % 5 = 1 or a + c > b"
        truth = [(a, b, c) for a in range(-7, 8) for b in range(0, 10) for c in range(-2, 3)]
        holding = [p for p in truth if (p[0] * p[1] - p[2]) % 5 == 1 or p[0] + p[2] > p[1]]
        failing = [p for p in truth if p not in holding]
        value = scan(text, 100)
        self.assertEqual((value.points, value.holding, value.failing), (len(truth), len(holding), len(failing)))
        self.assertEqual(value.first_holding, tuple(tuple(zip("abc", p)) for p in holding[:100]))
        self.assertEqual(value.first_failing, tuple(tuple(zip("abc", p)) for p in failing[:100]))

    def test_the_scan_agrees_with_check_claim(self):
        for text, expected, _ in CASES:
            claim = parse_claim(text)
            if claim.body.head not in ("forall", "exists"):
                continue
            with self.subTest(text):
                try:
                    value = scan(text, 1)
                except InvalidInput:  # an undefined point; check_claim may still decide at an earlier one
                    continue
                self.assertNotEqual(expected, "undefined")  # the scan reaches every point that check_claim does
                verdict = (value.failing == 0) if claim.body.head == "forall" else (value.holding > 0)
                self.assertEqual(verdict, expected)
                decided = check(text)
                self.assertEqual(decided.status == "proved", verdict)
                if decided.method == "counterexample":
                    self.assertEqual(decided.witness, value.first_failing[0])
                if decided.method == "witness":
                    self.assertEqual(decided.witness, value.first_holding[0])

    def test_determinism(self):
        text = "forall a in 1..30, b in 1..30: gcd(a, b) * lcm(a, b) = a * b and (a + b) % 7 != 3"
        self.assertEqual(scan(text, 100), scan(text, 100))


class BudgetTests(unittest.TestCase):
    """Charges: the head block per block of BLOCK points before the block runs, an inner loop whole before it starts."""

    def test_a_scan_charges_its_points(self):
        claim = parse_claim("forall n in 1..10000: n >= 0")
        cost = trusted.body_cost(trusted.body_nodes(claim.body.parts[1]))
        with computation(fresh=True) as budget:
            value, _ = engine.produce("bounded_search", {"claim": claim, "limit": 0})
            work = budget.work
        self.assertEqual(value.holding, 10_000)
        self.assertGreaterEqual(work, 10_000 * cost)
        self.assertLess(work, 10_000 * cost + 100)

    def test_long_bodies_cost_more(self):
        short = "forall n in 1..4096: n >= 0"
        long = "forall n in 1..4096: " + " and ".join(["n >= 0"] * 12)  # 47 nodes: 3 units
        works = []
        for text in (short, long):
            claim = parse_claim(text)
            with computation(fresh=True) as budget:
                engine.produce("bounded_search", {"claim": claim, "limit": 0})
                works.append(budget.work)
        self.assertGreaterEqual(works[1] - works[0], 2 * 4096)

    def test_check_claim_charges_by_blocks(self):
        # A witness in the first block of 4,096 points costs one block, one in the second two. n // 1 keeps the body
        # outside IC(n), whose long ranges integer_cells decides without a scan (test_decide).
        limits = ComputationLimits(max_work=trusted.BLOCK + 1000)
        self.assertEqual(check("exists n in 1..10^6: n // 1 = 10", limits).witness, (("n", 10),))
        self.assertEqual(check("exists n in 1..10^6: n // 1 = 4096", limits).witness, (("n", 4096),))
        with self.assertRaises(ResourceLimitError):
            check("exists n in 1..10^6: n // 1 = 4097", limits)
        self.assertEqual(check("exists a in 1..10^3, b in 1..10^3: a = 5 and b = 96", limits).witness,
                         (("a", 5), ("b", 96)))
        with self.assertRaises(ResourceLimitError):
            check("exists a in 1..10^3, b in 1..10^3: a = 5 and b = 97", limits)

    def test_a_huge_range_with_an_early_point(self):
        self.assertEqual(check("exists n in 1..10^30: n^2 > 50").witness, (("n", 8),))
        self.assertEqual(check("forall n in -(10^30)..10^30: n // 1 > -(10^30) + 3").witness, (("n", -(10 ** 30)),))
        self.assertEqual(check("exists a in 1..10^30, b in 1..10^30: b = 7").witness, (("a", 1), ("b", 7)))

    def test_huge_ranges_are_refused(self):
        for text, operation in (("forall n in 1..10^30: n > 0", "bounded_search"),
                                ("forall a in 1..10^3, b in 1..10^3, c in 1..10^3: a > 0", "bounded_search"),
                                ("forall n in 1..2: exists m in 1..10^30: m = 0", "check_claim"),
                                ("forall n in 1..2: exists m in 1..10^30: m = 0", "bounded_search"),
                                ("exists n in 1..3: forall m in 1..10^30: m > 0", "check_claim")):
            with self.subTest(text=text, operation=operation):
                started = time.perf_counter()
                with self.assertRaises(ResourceLimitError):
                    (scan if operation == "bounded_search" else check)(text)
                self.assertLess(time.perf_counter() - started, FAST)

    def test_a_huge_head_block_without_an_early_point(self):
        # check_claim scans block by block, as a counterexample may come; the budget ends the scan. (n // 1 keeps the
        # body outside IC(n), whose long ranges integer_cells decides without a scan.)
        started = time.perf_counter()
        with self.assertRaises(ResourceLimitError):
            check("forall n in 1..10^30: n // 1 > 0", ComputationLimits(max_work=200_000))
        self.assertLess(time.perf_counter() - started, FAST)

    def test_a_scan_that_fits_the_budget_exactly(self):
        text = "forall n in 1..8192: n > 0"
        with self.assertRaises(ResourceLimitError):
            scan(text, 0, ComputationLimits(max_work=8191))
        self.assertEqual(scan(text, 0, ComputationLimits(max_work=8192 + 50)).holding, 8192)


class GateTests(unittest.TestCase):
    """The two scans of 10^6 points of the gate, producer side, under the default limits."""

    def gate(self, text, holding):
        claim = parse_claim(text)
        started = time.perf_counter()
        with computation(fresh=True) as budget:
            value, _ = engine.produce("bounded_search", {"claim": claim, "limit": 0})
            work = budget.work
        elapsed = time.perf_counter() - started
        self.assertEqual((value.points, value.holding, value.failing), (10 ** 6, holding, 10 ** 6 - holding))
        self.assertLessEqual(work, ComputationLimits().max_work)
        self.assertLess(elapsed, 30.0)  # loose: about a second on the development machine
        return work, elapsed

    def test_parity(self):
        self.gate("forall n in 1..1000000: (n^2 + n) % 2 = 0", 10 ** 6)

    def test_coprime_pairs(self):
        self.assertEqual(sum(1 for a in range(1, 1001) for b in range(1, 1001) if gcd(a, b) == 1), 608_383)
        self.gate("forall a in 1..1000, b in 1..1000: gcd(a, b) = 1", 608_383)


if __name__ == "__main__":
    unittest.main()
