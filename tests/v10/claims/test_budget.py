"""The budget of the claims family: the gate scans under the default ComputationLimits, and the checker's work.

forall n in 1..1000000: (n^2 + n) % 2 = 0 has a million points, every one holding, and forall a in 1..1000, b in
1..1000: gcd(a, b) = 1 a million pairs, 608,383 of them coprime (the count of coprime pairs in 1..N squared, which
tends to 6/pi^2 N^2). Each runs as mathforge.operations.bounded_search runs it: the producer counts every point, the
checker counts them again on its own, and mf.verify, which never runs the producer, counts them a third time. The
ceiling of 60 seconds is loose: it catches a scan that went quadratic or lost its fast path, not a slow machine.

The budget that produces a result also pays for checking it: on a seeded sample of claims, seeded identities and
claims of the real and integer cell classes over N, Z, Q, R and long ranges, the adversarial claims that this version
decides, a few claims whose points cross the blocks of the head block's charge, and the two gate scans, the checker,
given exactly the work that the producer spent, accepts the value without running out, so its work never exceeds the
producer's.

Under the default limits every adversarial claim gets its Result, and its verification, within FIXTURE_SECONDS, and
no Result fails because its independent verification ran out of budget. The traps of claims over infinite domains (a
power of a million, a period of a billion, identity grids in 16 variables) end within TRAP_SECONDS with a typed
outcome: a verified value, NO_CONCLUSION whose reason says which method was not tried, or resource_limit_exceeded.
A method whose points the work left cannot pay for is not tried at all.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
import unittest

import mathforge as mf
from mathforge.certify.logic.claims import check_operation
from mathforge.contracts import ExecutionStatus, Outcome
from mathforge.deferred import Unevaluated
from mathforge.errors import InvalidInput
from mathforge.kernels.claims import engine
from mathforge.limits import ComputationLimits, ResourceLimitError, computation, current_budget

from .generators import ic_claim, identity_claim, random_claim, rc_claim

CEILING = 60.0  # Seconds, for the run and its verification together.
FIXTURE_SECONDS = 3.0  # For each adversarial claim, its Result and its verification together.
TRAP_SECONDS = 10.0
EXHAUSTED_CHECK = "Independent verification exceeded its budget"  # operations_v6.run's message.
GATES = (
    ("forall n in 1..1000000: (n^2 + n) % 2 = 0", 1000000, 1000000),
    ("forall a in 1..1000, b in 1..1000: gcd(a, b) = 1", 1000000, 608383),
)
ADVERSARIAL = Path(__file__).resolve().parents[1] / "data" / "claims_adversarial.json"
SEED = 20261216
SAMPLE = 600  # Random bounded claims; about 350 get a verdict and 85 a scan, the rest are undefined or too costly.
# Claims whose points cross the blocks of BLOCK = 4,096 points that the head block is charged by, and an inner
# quantifier, which charges its whole range before its loop: (operation, claim text, limit or None).
BLOCKS = (
    ("check_claim", "forall n in 1..10000: (n^2 + n) % 2 = 0", None),
    ("check_claim", "exists n in 1..9000: n = 8193", None),
    ("check_claim", "forall n in 1..4097: n < 4097", None),
    ("check_claim", "exists n in 1..10000: n^2 = 50", None),
    ("check_claim", "forall n in 1..50: exists m in 1..100: m > n", None),
    ("bounded_search", "forall a in 1..70, b in 1..70: a + b > 100", 100),
    ("bounded_search", "exists n in -5000..5000: n % 7 = 3", 7),
)
SIXTEEN = tuple(chr(ord("a") + index) for index in range(16))


def balanced(items, operator: str) -> str:
    """The items joined by an operator as a balanced tree of parenthesized pairs: depth 4 for 16 items, where a
    left-nested chain of 16 would pass the claim depth limit of 32 sooner."""
    items = list(items)
    while len(items) > 1:
        items = [f"({items[i]} {operator} {items[i + 1]})" if i + 1 < len(items) else items[i]
                 for i in range(0, len(items), 2)]
    return items[0]


# The traps: (claim text, the outcome, and what it holds). "value": (status, method, witness) of a verified verdict;
# "no_conclusion": a phrase of the reason's detail; "resource_limit_exceeded": a phrase of the error's message.
_ALL = "forall " + ", ".join(SIXTEEN) + " in R: "
TRAPS = (
    # A degree past MAX_CELL_DEGREE leaves real_cells out; the search's point x = 2 needs a power of a million bits,
    # which the budget refuses before it is computed.
    ("forall x in R: x^(10^6) >= 0", "resource_limit_exceeded", "integer bits"),
    ("exists x in R: x^(10^6) = 2", "resource_limit_exceeded", "integer bits"),
    ("forall x in R: x^(2^40) >= 0", "resource_limit_exceeded", "integer bits"),
    # A period of a billion: integer_cells would evaluate a billion points, so it is not tried; the search decides
    # the second claim (-1 % 1000000007 = 1000000006) and not the first, which holds.
    ("forall n in Z: n % 1000000000 < 1000000000", "no_conclusion", "integer_cells was not tried"),
    ("exists n in N: n % 1000000000 = 999999999", "no_conclusion", "integer_cells was not tried"),
    ("forall n in Z: n % 1000000007 != 1000000006", "value", ("refuted", "counterexample", (("n", -1),))),
    # The same period on a range too long to scan: neither integer_cells nor the scan fits the budget.
    ("forall n in 1..10^30: n % 999999937 != 0", "resource_limit_exceeded", "work"),
    # Identities in 16 variables: a grid of 2^16 points for degree 1 in each, and of 3^16 for degree 2, which the
    # budget does not pay for, so polynomial_identity is not tried; the search finds the last one's counterexample 0.
    (_ALL + balanced(SIXTEEN, "+") + " = " + balanced(SIXTEEN[::-1], "+"), "value",
     ("proved", "polynomial_identity", ())),
    (_ALL + balanced(SIXTEEN, "*") + " = " + balanced(SIXTEEN[::-1], "*"), "value",
     ("proved", "polynomial_identity", ())),
    (_ALL + f"{balanced(SIXTEEN, '+')} * {balanced(SIXTEEN, '+')} = {balanced(SIXTEEN, '+')}^2", "no_conclusion",
     "polynomial_identity was not tried"),
    (_ALL + f"{balanced(SIXTEEN, '+')}^2 = {balanced(SIXTEEN, '+')}^2 + 1", "value",
     ("refuted", "counterexample", tuple((name, 0) for name in SIXTEEN))),
)


class GateScanTests(unittest.TestCase):
    def test_the_gate_scans_fit_the_default_budget(self):
        """Neither the call nor the verification passes limits, and no budget is open around them: both take the
        default ComputationLimits."""
        self.assertIsNone(current_budget())
        for text, points, holding in GATES:
            with self.subTest(text):
                start = time.perf_counter()
                result = mf.operations.bounded_search(mf.parse_claim(text), 0)
                produced = time.perf_counter()
                self.assertIsNone(result.error)
                self.assertEqual((result.value.points, result.value.holding), (points, holding))
                self.assertEqual(result.value.failing, points - holding)
                self.assertEqual((result.value.first_holding, result.value.first_failing), ((), ()))
                report = mf.verify(result)
                self.assertTrue(report.verified, [(check.claim, check.status) for check in report.checks])
                elapsed = time.perf_counter() - start
                self.assertLess(elapsed, CEILING, f"{text}: {elapsed:.1f} s, of which {produced - start:.1f} s "
                                                  "for the Result")

    def test_check_claim_decides_the_gates_too(self):
        """check_claim proves the first gate by exhaustion and refutes the second at its first pair, (2, 2)."""
        first = mf.logic.check_claim(mf.parse_claim(GATES[0][0]))
        self.assertEqual((first.status, first.method), ("proved", "exhaustion"))
        second = mf.logic.check_claim(mf.parse_claim(GATES[1][0]))
        self.assertEqual((second.status, second.method, second.witness),
                         ("refuted", "counterexample", (("a", 2), ("b", 2))))


class CheckerWorkTests(unittest.TestCase):
    """The producer runs in a fresh budget of the default limits; the checker then runs in a fresh budget whose
    max_work is the work that the producer spent. Both charge by mathforge.trusted.claims, and the checker evaluates
    no point that the producer did not, so it must accept the value within that work."""

    def compare(self, operation: str, args: dict) -> tuple[str, int, int] | None:
        """(method or "scan", producer's work, checker's work) for a value, None when the producer gave none: an
        undefined claim, a claim past the default budget, or a claim left without a conclusion."""
        try:
            with computation(ComputationLimits(), fresh=True) as producing:
                value, evidence = engine.produce(operation, args)
        except (InvalidInput, ResourceLimitError):
            return None
        if type(value) is Unevaluated:
            return None
        produced = producing.work
        self.assertGreater(produced, 0)  # Building the value's record alone charges one unit.
        try:
            with computation(ComputationLimits(max_work=produced), fresh=True) as checking:
                accepted = check_operation(operation, args, value, evidence)
        except ResourceLimitError:
            with computation(ComputationLimits(), fresh=True) as checking:
                check_operation(operation, args, value, evidence)
            self.fail(f"{operation} of {mf.claim_text(args['claim'])}: the checker needs {checking.work} units of "
                      f"work, the producer spent {produced}")
        self.assertTrue(accepted, f"{operation} of {mf.claim_text(args['claim'])}")
        self.assertLessEqual(checking.work, produced)
        return (value.method if operation == "check_claim" else "scan"), produced, checking.work

    def test_the_checker_spends_no_more_than_the_producer_on_random_claims(self):
        rng = random.Random(SEED)
        kinds: dict[str, int] = {}
        for index in range(SAMPLE):
            claim = random_claim(rng, bounded=True, max_nodes=rng.choice((8, 24, 64, 160)))
            cases = [("check_claim", {"claim": claim})]
            if claim.body.head in ("forall", "exists"):
                cases.append(("bounded_search", {"claim": claim, "limit": rng.choice((0, 1, 3, 100))}))
            for operation, args in cases:
                with self.subTest(index=index, operation=operation):
                    compared = self.compare(operation, args)
                    if compared is not None:
                        kinds[compared[0]] = kinds.get(compared[0], 0) + 1
        # The sample is not vacuous: every method, and scans, were compared.
        self.assertEqual(set(kinds), {"evaluation", "exhaustion", "counterexample", "witness", "scan"}, kinds)
        self.assertGreaterEqual(sum(kinds.values()) - kinds["scan"], 300, kinds)
        self.assertGreaterEqual(kinds["scan"], 60, kinds)

    def test_the_checker_spends_no_more_than_the_producer_on_claims_over_infinite_domains(self):
        """Seeded identities, and claims of the real and integer cell classes over N, Z, Q, R and long ranges: every
        method of these domains is compared, with its evidence."""
        rng = random.Random(SEED)
        methods: dict[str, int] = {}
        for index in range(240):
            quantifier = rng.choice(("forall", "exists"))
            if index % 3 == 0:
                names = ("x", "y", "z")[:rng.randint(1, 3)]
                text = identity_claim(rng, names, holds=rng.random() < 0.6, quantifier=quantifier,
                                      domain=rng.choice(("R", "Q", "Z", "N")), degree=rng.randint(1, 4))
            elif index % 3 == 1:
                text = rc_claim(rng, quantifier=quantifier, domain=rng.choice(("R", "Q")), atoms=rng.randint(1, 4),
                                degree=rng.randint(1, 4))
            else:
                text = ic_claim(rng, quantifier=quantifier, domain=rng.choice(("Z", "N", "-30..10^20", "0..10^9")),
                                atoms=rng.randint(1, 4), degree=rng.randint(1, 3))
            with self.subTest(index=index, claim=text):
                compared = self.compare("check_claim", {"claim": mf.parse_claim(text)})
                if compared is not None:
                    methods[compared[0]] = methods.get(compared[0], 0) + 1
        self.assertEqual(set(methods), {"counterexample", "witness", "polynomial_identity", "real_cells",
                                        "integer_cells"}, methods)
        self.assertGreaterEqual(sum(methods.values()), 200, methods)

    def test_the_checker_spends_no_more_than_the_producer_on_the_adversarial_claims(self):
        """Every claim that this version decides (a truth, at a level other than "never"), and every other claim that
        gets a value."""
        if not ADVERSARIAL.exists():
            self.skipTest(f"{ADVERSARIAL} is missing: the adversarial claims are not in this tree")
        data = json.loads(ADVERSARIAL.read_text(encoding="utf-8"))
        compared, methods = 0, set()
        for entry in data["claims"]:
            with self.subTest(entry["id"]):
                found = self.compare("check_claim", {"claim": mf.parse_claim(entry["text"])})
                if entry["decide"] != "never" and entry["truth"] is not None:
                    self.assertIsNotNone(found)
                if found is not None:
                    compared += 1
                    methods.add(found[0])
        self.assertGreater(compared, 0)
        self.assertTrue({"polynomial_identity", "real_cells", "integer_cells"} <= methods, methods)

    def test_the_checker_spends_no_more_than_the_producer_across_blocks(self):
        for operation, text, limit in BLOCKS:
            args = {"claim": mf.parse_claim(text)} if limit is None else {"claim": mf.parse_claim(text), "limit": limit}
            with self.subTest(text):
                compared = self.compare(operation, args)
                self.assertIsNotNone(compared)
                self.assertGreater(compared[1], 4096)  # More than one block of points, or an inner loop's ranges.

    def test_the_checker_spends_no_more_than_the_producer_on_the_gate_scans(self):
        for text, points, holding in GATES:
            for limit in (0, 100):
                with self.subTest(text, limit=limit):
                    compared = self.compare("bounded_search", {"claim": mf.parse_claim(text), "limit": limit})
                    self.assertIsNotNone(compared)
                    self.assertGreaterEqual(compared[2], points)  # The checker evaluated every point.


class TimeTests(unittest.TestCase):
    """Wall-clock ceilings under the default limits, loose enough for a slow machine: each catches a method that
    loops past its budget or a verification that redoes the work of a search, not a slow run."""

    def outcome(self, text: str) -> tuple[mf.Result, float]:
        """The Result of check_claim on a claim, after mf.verify has checked a value; and the seconds of both."""
        start = time.perf_counter()
        result = mf.operations.check_claim(mf.parse_claim(text))
        if result.outcome is Outcome.VALUE:
            report = mf.verify(result)
            self.assertTrue(report.verified, [(check.claim, check.status) for check in report.checks])
        return result, time.perf_counter() - start

    def test_every_adversarial_claim_ends_in_time_within_its_verification_budget(self):
        """No claim of the file fails because its independent verification ran out of budget: whatever the producer
        reaches under the default limits, the checker checks under them. A Result and its verification take less
        than FIXTURE_SECONDS."""
        if not ADVERSARIAL.exists():
            self.skipTest(f"{ADVERSARIAL} is missing: the adversarial claims are not in this tree")
        data = json.loads(ADVERSARIAL.read_text(encoding="utf-8"))
        for entry in data["claims"]:
            with self.subTest(entry["id"], text=entry["text"]):
                result, elapsed = self.outcome(entry["text"])
                if result.error is not None:
                    self.assertNotEqual(result.error.message, EXHAUSTED_CHECK)
                    self.assertNotIn("Independent verification", result.error.message)
                self.assertLess(elapsed, FIXTURE_SECONDS, f"{elapsed:.2f} s")

    def test_the_traps_end_quickly_with_a_typed_outcome(self):
        for text, outcome, expected in TRAPS:
            with self.subTest(claim=text[:60], outcome=outcome):
                result, elapsed = self.outcome(text)
                self.assertLess(elapsed, TRAP_SECONDS, f"{elapsed:.2f} s")
                if outcome == "value":
                    self.assertIs(result.outcome, Outcome.VALUE, result.error or result.deferred)
                    self.assertEqual((result.value.status, result.value.method, result.value.witness), expected)
                elif outcome == "no_conclusion":
                    self.assertIs(result.outcome, Outcome.NO_CONCLUSION, result.error)
                    self.assertEqual(result.deferred.reason.code, "outside_decidable_class")
                    self.assertIn(expected, result.deferred.reason.detail)
                else:
                    self.assertIs(result.execution_status, ExecutionStatus.ERROR, result.value or result.deferred)
                    self.assertEqual(result.error.code, "resource_limit_exceeded")
                    self.assertIn(expected, result.error.message)
                    self.assertNotEqual(result.error.message, EXHAUSTED_CHECK)


if __name__ == "__main__":
    unittest.main()
