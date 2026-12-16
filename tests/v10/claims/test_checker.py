"""The independent checker of the logic family, mathforge.certify.logic.claims, and its tree-walking interpreter,
mathforge.certify.logic.interpret.

The interpreter must give every case of semantics_cases its value, and every claim of the adversarial file that the
finite class decides the truth value that the file's generator computed in plain Python. The checker must accept
verdicts and scans built by hand from values counted in plain Python, and reject every single-field corruption of
them, every verdict on a claim whose evaluation is undefined or not decided, every forged record (a class of the right
name from another module, a subclass, a missing field, a cycle, a tree of depth 10,000, a shared subtree used 2^41
times) without raising, and stop every budget trap with ResourceLimitError before the work. The charges are pinned to
the cost model of mathforge.trusted.claims.
"""

from __future__ import annotations

import ast
import itertools
import json
from math import comb, factorial, gcd
from pathlib import Path
import random
import time
import unittest
from unittest.mock import patch

from mathforge.areas.logic.claims import Claim, ClaimBinder, ClaimNode, ClaimScan, ClaimVariable, ClaimVerdict
from mathforge.certify.logic import claims as checker
from mathforge.certify.logic import interpret
from mathforge.claims import parse_claim
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.model import Rational
from mathforge.trusted import claims as trusted
from mathforge.trusted.primes import DETERMINISTIC_BELOW

from .generators import random_claim
from .semantics_cases import CASES

DATA = Path(__file__).resolve().parents[1] / "data" / "claims_adversarial.json"
PACKAGE = Path(checker.__file__).resolve().parent
RECORDS = (Claim, ClaimNode, ClaimVariable, ClaimBinder, ClaimVerdict, ClaimScan)


def N(head, *parts):
    return ClaimNode(head, tuple(parts))


def V(name):
    return ClaimVariable(name)


def forall(name, low, high, body):
    return N("forall", ClaimBinder("forall", name, "range", low, high), body)


def forge(cls, **fields):
    """A record of cls made without __init__, so without the checks of __post_init__."""
    record = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(record, name, value)
    return record


def forged_claim(body):
    return forge(Claim, body=body)


def verdict(text, status, method, witness=()):
    return ClaimVerdict(parse_claim(text), status, method, witness)


def forged_verdict(text, status, method, witness=()):
    return forge(ClaimVerdict, claim=parse_claim(text), status=status, method=method, witness=witness)


def check(value, claim=None, evidence=()):
    """The checker's answer on check_claim; the request's claim is the value's own unless given."""
    claim = vars(value)["claim"] if claim is None else claim
    return checker.check_operation("check_claim", {"claim": claim}, value, evidence)


def check_scan(value, limit, claim=None, evidence=()):
    claim = vars(value)["claim"] if claim is None else claim
    return checker.check_operation("bounded_search", {"claim": claim, "limit": limit}, value, evidence)


def head_block(claim):
    """The binders of the head block, read from the records as the tests' own plain code."""
    binders, node = [], claim.body
    quantifier = node.head if node.head in ("forall", "exists") else None
    while type(node) is ClaimNode and node.head == quantifier:
        binders.append(node.parts[0])
        node = node.parts[1]
    return binders


def points(binders):
    return itertools.product(*(range(binder.low, binder.high + 1) for binder in binders))


def named(binders, values):
    return tuple((binder.name, value) for binder, value in zip(binders, values))


def expected_scan(text, limit, holds):
    """The scan of a claim counted in plain Python: holds(*values) is the body's truth at a point."""
    claim = parse_claim(text)
    binders = head_block(claim)
    holding, failing = [], []
    for values in points(binders):
        (holding if holds(*values) else failing).append(named(binders, values))
    return ClaimScan(claim, len(holding) + len(failing), len(holding), len(failing), tuple(holding[:limit]),
                     tuple(failing[:limit]))


def replaced(record, **fields):
    """A copy of a record with some fields changed, made without __post_init__."""
    copy = forge(type(record), **vars(record))
    for name, value in fields.items():
        object.__setattr__(copy, name, value)
    return copy


def work(function, limits=None):
    """The work that function() charges to a budget of its own."""
    with computation(limits, fresh=True) as budget:
        function()
        return budget.work


def impostor(class_name, /, **fields):
    """A record of a class named class_name, defined in this module."""
    cls = type(class_name, (), {"__module__": __name__, "__qualname__": class_name})
    record = cls()
    for field, value in fields.items():
        setattr(record, field, value)
    return record


ACCEPTED = (
    ("1 + 2 = 3", "proved", "evaluation", ()),
    ("1 + 2 = 4", "refuted", "evaluation", ()),
    ("true", "proved", "evaluation", ()),
    ("false", "refuted", "evaluation", ()),
    ("1/2 + 1/3 = 5/6", "proved", "evaluation", ()),
    ("(forall n in 1..3: n > 0) and 1 = 1", "proved", "evaluation", ()),
    ("1 = 2 and 1/0 = 1", "refuted", "evaluation", ()),
    ("forall n in 1..10: n > 0", "proved", "exhaustion", ()),
    ("forall a in 1..3, b in 1..3: a + b >= 2", "proved", "exhaustion", ()),
    ("forall n in 0..10: n != 0 implies n / n = 1", "proved", "exhaustion", ()),
    ("forall n in 5..1: 1 = 0", "proved", "exhaustion", ()),
    ("forall a in 1..3, b in 5..1: a = b", "proved", "exhaustion", ()),
    ("exists n in 1..10: n^2 = 50", "refuted", "exhaustion", ()),
    ("exists n in 5..1: 1 = 1", "refuted", "exhaustion", ()),
    ("forall n in 0..40: is_prime(n^2 + n + 41)", "refuted", "counterexample", (("n", 40),)),
    ("forall n in -1..10: n / n = 2", "refuted", "counterexample", (("n", -1),)),
    ("forall n in 1..3: exists m in 1..3: m > n", "refuted", "counterexample", (("n", 3),)),
    ("forall n in 1..5: n < 3 and 1 / (n - 4) < 0", "refuted", "counterexample", (("n", 3),)),
    ("forall a in 1..2, b in 1..3: a * b != 4", "refuted", "counterexample", (("a", 2), ("b", 2))),
    ("forall n in 1..10^30: n < 3", "refuted", "counterexample", (("n", 3),)),
    ("exists a in 1..20, b in 1..20: a^2 + b^2 = 5^2", "proved", "witness", (("a", 3), ("b", 4))),
    ("exists a in 1..5: forall b in 1..5: a <= b", "proved", "witness", (("a", 1),)),
    ("exists n in 4..9: 1 / (n - 3) = 1", "proved", "witness", (("n", 4),)),
    ("exists n in -10^30..10^30: n = -10^30 + 5", "proved", "witness", (("n", -10 ** 30 + 5),)),
)


class InterpreterTests(unittest.TestCase):
    """The interpreter alone: truth(claim) is True, False, "undefined" or "unsupported"."""

    def assertTruth(self, text, expected):
        with computation(fresh=True):
            result = interpret.truth(parse_claim(text))
        self.assertEqual((type(result), result), (type(expected), expected), text)

    def test_semantics_cases(self):
        self.assertGreaterEqual(len(CASES), 200)
        for text, expected, tag in CASES:
            with self.subTest(text=text, tag=tag):
                self.assertTruth(text, expected)

    def test_is_prime_beyond_the_deterministic_bound_is_not_decided(self):
        self.assertTruth("is_prime(10^30 + 1)", "unsupported")
        self.assertTruth("is_prime(10^79 + 1) or true", "unsupported")
        self.assertTruth("is_prime(-10^30)", False)  # Below 2: false, whatever its size.
        self.assertTruth("1 = 2 and is_prime(10^30 + 1)", False)  # Never reached.
        self.assertTruth(f"is_prime({DETERMINISTIC_BELOW - 1})", False)

    def test_the_order_of_evaluation(self):
        self.assertTruth("forall n in -1..10: n / n = 2", False)
        self.assertTruth("exists n in 0..5: 1 / (n - 3) = 1", "undefined")
        self.assertTruth("exists n in 0..5: 1 / (n - 3) = -1/3", True)
        self.assertTruth("forall a in 1..2, b in 0..2: b = 0 or a / b > 0", True)
        self.assertTruth("forall a in 1..2, b in 0..2: a / b > 0 or b = 0", "undefined")
        self.assertTruth("(1 = 1 or 1/0 = 1) and (1 = 2 implies 1/0 = 1)", True)
        self.assertTruth("not (1 = 2 and 1/0 = 1)", True)
        self.assertTruth("(1/0 = 1 iff true) or true", "undefined")
        self.assertTruth("exists n in 1..3: n = 2 and 1 / (n - 3) = -1", True)

    def test_exact_arithmetic(self):
        self.assertTruth("(2/3)^-2 = 9/4", True)
        self.assertTruth("(-2/3)^3 = -8/27", True)
        self.assertTruth("(-1)^(10^30) = 1", True)
        self.assertTruth("(-1)^(10^30 + 1) = -1", True)
        self.assertTruth("1^(-(10^30)) = 1", True)
        self.assertTruth("0^(10^30) = 0", True)
        self.assertTruth("floor(-1/3) = -1 and ceil(-1/3) = 0", True)
        self.assertTruth("min(1/2, 1/3, 2) = 1/3 and max(-1/2, -1/3) = -1/3", True)
        self.assertTruth(f"10^40 // 3 = {10 ** 40 // 3}", True)
        self.assertTruth("congruent(10^40, 1, 9)", True)
        self.assertTruth("lcm(0, 0) = 0 and gcd(0, 5) = 5 and lcm(6, 0, 4) = 0", True)
        self.assertTruth(f"binomial(60, 30) = {comb(60, 30)}", True)
        self.assertTruth(f"factorial(30) = {factorial(30)}", True)
        self.assertTruth("is_square(10^40) and not is_square(10^40 - 1)", True)
        self.assertTruth("is_integer(6/3) and not is_integer(7/3)", True)
        self.assertTruth("-7 // 2 = -4 and -7 % 2 = 1 and 7 // -2 = -4 and 7 % -2 = -1", True)
        self.assertTruth("1/3 + 1/6 = 1/2 and 1/3 * 3 = 1 and (1/3) / (1/6) = 2 and 1/2 - 1/2 = 0", True)

    def test_the_adversarial_claims(self):
        """Every claim of the adversarial file that the finite class decides gets the truth value that the file's
        generator computed in plain Python; a null truth is an evaluation that reaches an undefined term."""
        if not DATA.exists():
            self.skipTest("tests/v10/data/claims_adversarial.json is missing")
        document = json.loads(DATA.read_text(encoding="utf-8"))
        checked = 0
        for entry in document["claims"]:
            if entry["decide"] != "wave1":
                continue
            with self.subTest(id=entry["id"], text=entry["text"]):
                expected = "undefined" if entry["truth"] is None else entry["truth"]
                self.assertTruth(entry["text"], expected)
                checked += 1
        self.assertGreater(checked, 200)

    def test_the_node_count_is_body_nodes(self):
        """The interpreter counts the nodes of a body as trusted.claims.body_nodes does, so that its charges match."""
        rng = random.Random(20261216)
        for _ in range(400):
            claim = random_claim(rng, bounded=True, max_nodes=60)
            tree, nodes = interpret.read_claim(claim)
            self.assertEqual(nodes, trusted.body_nodes(claim.body))
            self.assertIsNotNone(tree)

    def test_random_claims_end_in_an_outcome(self):
        """Random finite claims end in one of the four outcomes or a budget error, never another exception, and a
        verdict built from the outcome of a closed one is accepted, its opposite rejected."""
        rng = random.Random(1216)
        limits = ComputationLimits(max_work=20_000)
        outcomes = set()
        for _ in range(300):
            claim = random_claim(rng, bounded=True, max_nodes=40)
            try:
                with computation(limits, fresh=True):
                    result = interpret.truth(claim)
            except ResourceLimitError:
                continue
            self.assertIn(result, (True, False, "undefined", "unsupported"))
            outcomes.add(result)
            if type(result) is bool and not head_block(claim):
                status, other = ("proved", "refuted") if result else ("refuted", "proved")
                try:
                    with computation(limits, fresh=True):
                        self.assertIs(check(ClaimVerdict(claim, status, "evaluation", ())), True)
                    with computation(limits, fresh=True):
                        self.assertIs(check(ClaimVerdict(claim, other, "evaluation", ())), False)
                except ResourceLimitError:
                    pass
        self.assertTrue({True, False, "undefined"} <= outcomes, outcomes)

    def test_reading_refuses_what_this_checker_does_not_decide(self):
        for text in ("forall x in Z: x = x", "x + 1 > x", "exists n in N: n = 0", "(forall x in Q: x = x) and true",
                     "forall n in 1..3: exists x in R: x = n"):
            with self.subTest(text=text):
                with self.assertRaises(interpret.Refused):
                    interpret.read_claim(parse_claim(text))
                self.assertIsNone(interpret.truth(parse_claim(text)))


class VerdictTests(unittest.TestCase):

    def test_correct_verdicts_are_accepted(self):
        for text, status, method, witness in ACCEPTED:
            with self.subTest(text=text):
                value = verdict(text, status, method, witness)
                self.assertIs(check(value), True)
                self.assertIs(check(value, claim=parse_claim(text)), True)  # An equal claim, another object.

    def test_the_status_must_be_the_truth(self):
        for text, status, method, witness in ACCEPTED:
            other = "refuted" if status == "proved" else "proved"
            with self.subTest(text=text):
                self.assertIs(check(forged_verdict(text, other, method, witness)), False)

    def test_the_method_must_be_the_one_of_the_head_block(self):
        for text, status, method, witness in ACCEPTED:
            for other in ("evaluation", "exhaustion", "counterexample", "witness", "proof", ""):
                if other != method:
                    with self.subTest(text=text, method=other):
                        self.assertIs(check(forged_verdict(text, status, other, witness)), False)
                        self.assertIs(check(forged_verdict(text, status, other, ())), False)

    def test_another_claim_is_rejected(self):
        value = verdict("forall n in 1..10: n > 0", "proved", "exhaustion")
        for text in ("forall n in 1..11: n > 0", "forall m in 1..10: m > 0", "forall n in 1..10: n >= 0",
                     "forall n in 1..10: 0 < n"):
            with self.subTest(text=text):
                self.assertIs(check(value, claim=parse_claim(text)), False)
        self.assertIs(check(value), True)

    def test_exhaustion_of_a_claim_with_a_failing_point_is_rejected(self):
        self.assertIs(check(verdict("forall n in 0..10: n > 0", "proved", "exhaustion")), False)
        self.assertIs(check(verdict("forall n in 0..10: n < 10", "proved", "exhaustion")), False)
        self.assertIs(check(verdict("exists n in 1..10: n = 10", "refuted", "exhaustion")), False)
        self.assertIs(check(verdict("forall a in 1..3, b in 1..3: a != 3 or b != 3", "proved", "exhaustion")), False)
        self.assertIs(check(verdict("1 = 1", "refuted", "evaluation")), False)

    def test_counterexamples_and_witnesses_are_checked_point_by_point(self):
        text = "forall n in 0..5: n != 1"
        self.assertIs(check(verdict(text, "refuted", "counterexample", (("n", 1),))), True)
        bad = {
            "out of range above": (("n", 6),), "out of range below": (("n", -1),), "not a counterexample": (("n", 2),),
            "bool": (("n", True),), "float": (("n", 1.0),), "str": (("n", "1"),), "Rational": (("n", Rational(1)),),
            "wrong name": (("m", 1),), "missing": (), "extra": (("n", 1), ("m", 1)), "list pair": (["n", 1],),
            "list": [("n", 1)], "triple": (("n", 1, 1),), "str subclass name": ((type("S", (str,), {})("n"), 1),),
            "int subclass value": (("n", type("I", (int,), {})(1)),), "None": None,
        }
        for name, witness in bad.items():
            with self.subTest(name):
                self.assertIs(check(forged_verdict(text, "refuted", "counterexample", witness)), False)
        exists = "exists a in 1..20, b in 1..20: a^2 + b^2 = 5^2"
        for witness in ((("a", 3), ("b", 5)), (("a", 0), ("b", 5)), (("b", 4), ("a", 3)), (("a", 3),),
                        (("a", 3), ("b", 4), ("c", 0)), (("a", 3), ("b", 21))):
            with self.subTest(witness=witness):
                self.assertIs(check(forged_verdict(exists, "proved", "witness", witness)), False)

    def test_a_counterexample_or_witness_is_the_first_point(self):
        """Every point before it is evaluated as well: each must give the opposite truth value, none undefined."""
        self.assertIs(check(verdict("forall n in 0..5: n < 2", "refuted", "counterexample", (("n", 2),))), True)
        self.assertIs(check(verdict("forall n in 0..5: n < 2", "refuted", "counterexample", (("n", 3),))), False)
        exists = "exists a in 1..20, b in 1..20: a^2 + b^2 = 5^2"
        self.assertIs(check(verdict(exists, "proved", "witness", (("a", 4), ("b", 3)))), False)

    def test_verdicts_on_undefined_claims_are_rejected(self):
        """No verdict passes on a claim whose evaluation reaches an undefined term: not by evaluation or exhaustion,
        and not by a counterexample or witness at any point, also one beyond the undefined point."""
        count = 0
        for text, expected, tag in CASES:
            if expected != "undefined":
                continue
            claim = parse_claim(text)
            binders = head_block(claim)
            candidates = []
            for status in ("proved", "refuted"):
                if binders:
                    candidates.append(forge(ClaimVerdict, claim=claim, status=status, method="exhaustion", witness=()))
                    for values in points(binders):
                        for method in ("counterexample", "witness"):
                            candidates.append(forge(ClaimVerdict, claim=claim, status=status, method=method,
                                                    witness=named(binders, values)))
                else:
                    candidates.append(ClaimVerdict(claim, status, "evaluation", ()))
            for value in candidates:
                with self.subTest(text=text, status=value.status, method=value.method, witness=value.witness):
                    self.assertIs(check(value), False)
                    count += 1
        self.assertGreater(count, 100)
        # A witness after the undefined point is true there, but the claim is undefined: rejected.
        self.assertIs(check(verdict("exists n in 0..5: 1 / (n - 3) = 1", "proved", "witness", (("n", 4),))), False)
        self.assertIs(check(verdict("exists n in 1..5: n % (n - 1) = 0", "proved", "witness", (("n", 2),))), False)

    def test_verdicts_on_claims_that_are_not_decided_are_rejected(self):
        for value in (verdict("is_prime(10^30 + 1)", "proved", "evaluation"),
                      verdict("is_prime(10^30 + 1)", "refuted", "evaluation"),
                      verdict("is_prime(10^79 + 1) or true", "proved", "evaluation"),
                      verdict("exists n in 1..3: is_prime(10^30 + n)", "refuted", "exhaustion"),
                      verdict("forall x in Z: x = x", "proved", "exhaustion"),
                      verdict("x + 1 > x", "proved", "exhaustion"),
                      verdict("exists n in N: n = 0", "refuted", "exhaustion"),
                      verdict("(forall x in Q: x = x) and true", "proved", "evaluation"),
                      verdict("forall n in 1..3: exists x in R: x = n", "proved", "exhaustion")):
            with self.subTest(text=str(value.claim)):
                self.assertIs(check(value), False)

    def test_evidence_must_be_empty(self):
        value = verdict("1 + 2 = 3", "proved", "evaluation")
        for evidence in ((0,), ((),), [], None, ("evaluation",), {}):
            with self.subTest(evidence=evidence):
                self.assertIs(check(value, evidence=evidence), False)

    def test_operation_and_arguments(self):
        value = verdict("1 + 2 = 3", "proved", "evaluation")
        claim = value.claim
        self.assertIs(checker.check_operation("check_claim", {"claim": claim}, value, ()), True)
        for operation, args in (("check_claims", {"claim": claim}), ("bounded_search", {"claim": claim}),
                                ("bounded_search", {"claim": claim, "limit": 10}), (None, {"claim": claim}),
                                ("check_claim", {"claim": claim, "limit": 10}), ("check_claim", {}),
                                ("check_claim", {"claim": "1 + 2 = 3"}), ("check_claim", {"claim": None}),
                                ("check_claim", [("claim", claim)]), ("check_claim", {"claim": claim.body})):
            with self.subTest(operation=operation, args=args):
                self.assertIs(checker.check_operation(operation, args, value, ()), False)
        scan = expected_scan("forall n in 1..3: n > 1", 10, lambda n: n > 1)
        self.assertIs(checker.check_operation("check_claim", {"claim": scan.claim}, scan, ()), False)
        self.assertIs(checker.check_operation("check_claim", {"claim": claim}, claim, ()), False)
        self.assertIs(checker.check_operation("check_claim", {"claim": claim}, None, ()), False)


class ScanTests(unittest.TestCase):

    SCANS = (
        ("forall n in 1..10: n % 3 = 0", 2, lambda n: n % 3 == 0),
        ("forall n in 1..10: n % 3 = 0", 0, lambda n: n % 3 == 0),
        ("forall n in 1..10: n % 3 = 0", 100, lambda n: n % 3 == 0),
        ("exists a in 1..4, b in 1..3: a * b > 6", 3, lambda a, b: a * b > 6),
        ("forall n in 5..1: n > 0", 10, lambda n: n > 0),
        ("forall n in -3..3: n^2 % 7 = 2", 10, lambda n: n * n % 7 == 2),
        ("forall n in 1..12: exists d in 2..3: d divides n and d < n", 4,
         lambda n: any(n % d == 0 and d < n for d in range(2, 4))),
        ("forall n in 0..10: n != 0 implies n / n = 1", 1, lambda n: True),
        ("forall a in 1..30, b in 1..30: gcd(a, b) = 1", 100, lambda a, b: gcd(a, b) == 1),
        ("forall n in 0..40: binomial(40, n) % 3 = 0", 5, lambda n: comb(40, n) % 3 == 0),
        ("forall a in 1..2, b in 3..1, c in 1..2: a = c", 10, lambda a, b, c: a == c),
        ("forall n in 1..3: true", 1, lambda n: True),
    )

    def test_correct_scans_are_accepted(self):
        for text, limit, holds in self.SCANS:
            with self.subTest(text=text, limit=limit):
                self.assertIs(check_scan(expected_scan(text, limit, holds), limit), True)

    def test_a_scan_of_another_limit_is_rejected(self):
        value = expected_scan("forall n in 1..10: n % 3 = 0", 2, lambda n: n % 3 == 0)
        for limit in (1, 3, 100, 0):
            with self.subTest(limit=limit):
                self.assertIs(check_scan(value, limit), False)
        for limit in (True, False, -1, 101, 2.0, "2", None, 2 ** 70):
            with self.subTest(limit=limit):
                self.assertIs(check_scan(value, limit), False)

    def test_every_field_is_compared(self):
        value = expected_scan("forall n in 1..10: n % 3 = 0", 2, lambda n: n % 3 == 0)
        self.assertEqual((value.points, value.holding, value.failing), (10, 3, 7))
        one = lambda n: (("n", n),)  # noqa: E731
        corruptions = {
            "points + 1": dict(points=11), "points - 1": dict(points=9),
            "holding + 1": dict(holding=4, failing=6), "holding - 1": dict(holding=2, failing=8),
            "holding alone": dict(holding=4), "failing alone": dict(failing=6),
            "holding one more": dict(first_holding=(one(3), one(6), one(9))),
            "holding one fewer": dict(first_holding=(one(3),)),
            "failing one more": dict(first_failing=(one(1), one(2), one(4))),
            "failing one fewer": dict(first_failing=(one(1),)),
            "holding out of order": dict(first_holding=(one(6), one(3))),
            "holding not the first": dict(first_holding=(one(3), one(9))),
            "failing not the first": dict(first_failing=(one(2), one(4))),
            "holding a failing point": dict(first_holding=(one(1), one(3))),
            "lists swapped": dict(first_holding=(one(1), one(2)), first_failing=(one(3), one(6))),
            "bool value": dict(first_holding=(one(3), (("n", True),))),
            "float value": dict(first_holding=(one(3), (("n", 6.0),))),
            "Rational value": dict(first_holding=(one(3), (("n", Rational(6)),))),
            "wrong name": dict(first_holding=(one(3), (("m", 6),))),
            "list for a tuple": dict(first_holding=[one(3), one(6)]),
            "list assignment": dict(first_holding=(one(3), [("n", 6)])),
            "bool count": dict(points=10, holding=True, failing=9),
            "float count": dict(points=10.0),
            "None list": dict(first_failing=None),
            "repeated": dict(first_holding=(one(3), one(3))),
        }
        for name, fields in corruptions.items():
            with self.subTest(name):
                self.assertIs(check_scan(replaced(value, **fields), 2), False)
        self.assertIs(check_scan(value, 2), True)

    def test_a_scan_with_a_record_valid_but_wrong_count_is_rejected(self):
        value = expected_scan("exists a in 1..4, b in 1..3: a * b > 6", 3, lambda a, b: a * b > 6)
        self.assertIs(check_scan(value, 3), True)
        moved = ClaimScan(value.claim, 12, value.holding + 1, value.failing - 1, value.first_holding,
                          value.first_failing)
        self.assertIs(check_scan(moved, 3), False)
        longer = ClaimScan(value.claim, 12, value.holding, value.failing, value.first_holding,
                           value.first_failing + ((("a", 3), ("b", 1)),))
        self.assertIs(check_scan(longer, 3), False)

    def test_another_claim_and_evidence_are_rejected(self):
        value = expected_scan("forall n in 1..10: n % 3 = 0", 2, lambda n: n % 3 == 0)
        self.assertIs(check_scan(value, 2, claim=parse_claim("forall n in 1..10: n % 3 = 1")), False)
        self.assertIs(check_scan(value, 2, claim=parse_claim("forall n in 1..10: n % 3 = 0")), True)
        for evidence in ((0,), [], None):
            with self.subTest(evidence=evidence):
                self.assertIs(check_scan(value, 2, evidence=evidence), False)
        self.assertIs(checker.check_operation("bounded_search", {"claim": value.claim, "limit": 2},
                                              verdict("forall n in 1..10: n % 3 = 0", "refuted", "counterexample",
                                                      (("n", 1),)), ()), False)

    def test_a_scan_that_reaches_an_undefined_or_undecided_point_is_rejected(self):
        claim = parse_claim("forall n in 0..3: 1 / n > 0")
        for holding in range(5):
            value = forge(ClaimScan, claim=claim, points=4, holding=holding, failing=4 - holding, first_holding=(),
                          first_failing=())
            with self.subTest(holding=holding):
                self.assertIs(check_scan(value, 0), False)
        claim = parse_claim("forall n in 1..2: is_prime(10^30 + n)")
        for holding in range(3):
            value = ClaimScan(claim, 2, holding, 2 - holding, (), ())
            self.assertIs(check_scan(value, 0), False)

    def test_a_head_block_outside_ranges_is_rejected(self):
        claim = parse_claim("forall n in Z: n = n")
        value = forge(ClaimScan, claim=claim, points=0, holding=0, failing=0, first_holding=(), first_failing=())
        self.assertIs(check_scan(value, 0), False)
        claim = parse_claim("1 = 1")
        value = forge(ClaimScan, claim=claim, points=1, holding=1, failing=0, first_holding=((),), first_failing=())
        self.assertIs(check_scan(value, 1), False)
        value = forge(ClaimScan, claim=claim, points=1, holding=1, failing=0, first_holding=(), first_failing=())
        self.assertIs(check_scan(value, 0), False)


class ForgeryTests(unittest.TestCase):
    """Forged records answer False at once and never raise."""

    def assertRejected(self, claim, value=None):
        if value is None:
            value = forge(ClaimVerdict, claim=claim, status="proved", method="evaluation", witness=())
        start = time.perf_counter()
        self.assertIs(check(value, claim=claim), False)
        self.assertIs(check(value, claim=parse_claim("1 = 1")), False)
        scan = forge(ClaimScan, claim=claim, points=1, holding=1, failing=0, first_holding=(), first_failing=())
        self.assertIs(check_scan(scan, 0), False)
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_classes_of_the_right_name_from_elsewhere(self):
        true = N("true")
        good = Claim(true)
        self.assertIs(check(ClaimVerdict(good, "proved", "evaluation", ())), True)
        self.assertRejected(impostor("Claim", body=true))
        self.assertRejected(forged_claim(impostor("ClaimNode", head="true", parts=())))
        fake_verdict = impostor("ClaimVerdict", claim=good, status="proved", method="evaluation", witness=())
        self.assertIs(check(fake_verdict, claim=good), False)

        class Claim2(Claim):
            pass
        Claim2.__qualname__ = Claim2.__name__ = "Claim"
        self.assertRejected(Claim2(true))

        class Verdict(ClaimVerdict):
            pass
        Verdict.__qualname__ = Verdict.__name__ = "ClaimVerdict"
        self.assertIs(check(Verdict(good, "proved", "evaluation", ()), claim=good), False)
        variable = impostor("ClaimVariable", name="n")
        self.assertRejected(forged_claim(forall("n", 1, 2, forge(ClaimNode, head="eq", parts=(variable, 1)))))
        binder = impostor("ClaimBinder", quantifier="forall", name="n", domain="range", low=1, high=2)
        self.assertRejected(forged_claim(forge(ClaimNode, head="forall", parts=(binder, N("eq", V("n"), 1)))))

    def test_missing_fields(self):
        self.assertRejected(forge(Claim))
        self.assertRejected(forged_claim(forge(ClaimNode, head="true")))
        self.assertRejected(forged_claim(forge(ClaimNode, parts=())))
        self.assertRejected(forged_claim(N("eq", forge(ClaimVariable), 1)))
        binder = forge(ClaimBinder, quantifier="forall", name="n", domain="range", low=1)  # high: a class default
        self.assertRejected(forged_claim(forge(ClaimNode, head="forall", parts=(binder, N("true")))))
        good = Claim(N("true"))
        for missing in ("claim", "status", "method", "witness"):
            fields = dict(claim=good, status="proved", method="evaluation", witness=())
            del fields[missing]
            with self.subTest(missing=missing):
                self.assertIs(check(forge(ClaimVerdict, **fields), claim=good), False)
        scan = expected_scan("forall n in 1..3: n > 1", 1, lambda n: n > 1)
        for missing in ("claim", "points", "holding", "failing", "first_holding", "first_failing"):
            fields = dict(vars(scan))
            del fields[missing]
            with self.subTest(missing=missing):
                self.assertIs(check_scan(forge(ClaimScan, **fields), 1, claim=scan.claim), False)

    def test_a_cycle(self):
        node = forge(ClaimNode, head="not", parts=())
        object.__setattr__(node, "parts", (node,))
        self.assertRejected(forged_claim(node))
        term = forge(ClaimNode, head="neg", parts=())
        object.__setattr__(term, "parts", (term,))
        self.assertRejected(forged_claim(N("eq", term, 1)))

    def test_a_tree_of_depth_ten_thousand(self):
        node = N("true")
        for _ in range(10_000):
            node = N("not", node)
        self.assertRejected(forged_claim(node))
        term = V("n")
        for _ in range(10_000):
            term = N("neg", term)
        self.assertRejected(forged_claim(forall("n", 1, 2, N("eq", term, 1))))

    def test_depth_and_node_limits(self):
        node = N("true")
        for _ in range(trusted.MAX_DEPTH - 1):
            node = N("not", node)
        claim = forged_claim(node)  # Depth 32, within the limit: not applied 31 times to true.
        self.assertIs(check(forge(ClaimVerdict, claim=claim, status="refuted", method="evaluation", witness=())), True)
        term = V("n")
        for _ in range(trusted.MAX_DEPTH - 3):
            term = N("neg", term)
        deep = Claim(forall("n", 1, 2, N("eq", term, term)))  # Depth 32: forall, eq and 29 negs above n.
        self.assertIs(check(ClaimVerdict(deep, "proved", "exhaustion", ())), True)
        self.assertRejected(forged_claim(N("not", node)))
        shared = N("eq", 1, 1)
        for _ in range(41):
            shared = N("and", shared, shared)
        self.assertRejected(forged_claim(shared))  # 2^41 uses of one node, counted per use.
        self.assertRejected(forged_claim(N("eq", N("max", *([1] * trusted.MAX_NODES)), 1)))

    def test_binder_limit_and_shadowing(self):
        body = N("true")
        for index in range(trusted.MAX_BINDERS + 1):
            body = forall(f"v{index}", 1, 1, body)
        self.assertRejected(forged_claim(body), forge(ClaimVerdict, claim=forged_claim(body), status="proved",
                                                       method="exhaustion", witness=()))
        shadow = forall("n", 1, 2, forall("n", 1, 2, N("eq", V("n"), V("n"))))
        self.assertRejected(forged_claim(shadow), forge(ClaimVerdict, claim=forged_claim(shadow), status="proved",
                                                         method="exhaustion", witness=()))

    def test_malformed_nodes(self):
        cases = {
            "bool literal": forge(ClaimNode, head="eq", parts=(True, 1)),
            "float literal": forge(ClaimNode, head="eq", parts=(1.0, 1)),
            "str literal": forge(ClaimNode, head="eq", parts=("1", 1)),
            "Rational literal": forge(ClaimNode, head="eq", parts=(Rational(1, 2), 1)),
            "int subclass literal": forge(ClaimNode, head="eq", parts=(type("I", (int,), {})(1), 1)),
            "too many digits": forge(ClaimNode, head="eq", parts=(10 ** 1024, 1)),
            "list parts": forge(ClaimNode, head="eq", parts=[1, 1]),
            "unknown head": forge(ClaimNode, head="sin", parts=(1,)),
            "str subclass head": forge(ClaimNode, head=type("S", (str,), {})("true"), parts=()),
            "arity": forge(ClaimNode, head="eq", parts=(1,)),
            "too many": forge(ClaimNode, head="not", parts=(N("true"), N("true"))),
            "term body": N("add", 1, 2),
            "formula operand": forge(ClaimNode, head="eq", parts=(N("true"), 1)),
            "term operand": forge(ClaimNode, head="and", parts=(1, N("true"))),
            "free variable": N("eq", V("n"), 1),
            "neg of a literal": forge(ClaimNode, head="eq", parts=(forge(ClaimNode, head="neg", parts=(3,)), -3)),
            "binder of the other quantifier": forge(ClaimNode, head="forall", parts=(
                ClaimBinder("exists", "n", "range", 1, 2), N("true"))),
            "binder bool bound": forge(ClaimNode, head="forall", parts=(
                forge(ClaimBinder, quantifier="forall", name="n", domain="range", low=True, high=2), N("true"))),
            "binder float bound": forge(ClaimNode, head="forall", parts=(
                forge(ClaimBinder, quantifier="forall", name="n", domain="range", low=1, high=2.0), N("true"))),
            "binder bad name": forge(ClaimNode, head="forall", parts=(
                forge(ClaimBinder, quantifier="forall", name="2n", domain="range", low=1, high=2), N("true"))),
            "binder unknown domain": forge(ClaimNode, head="forall", parts=(
                forge(ClaimBinder, quantifier="forall", name="n", domain="C", low=None, high=None), N("true"))),
            "quantifier without binder": forge(ClaimNode, head="forall", parts=(N("true"), N("true"))),
            "variable bad name": forall("n", 1, 2, N("eq", forge(ClaimVariable, name=7), 1)),
            "None": None,
            "int body": 1,
        }
        for name, body in cases.items():
            with self.subTest(name):
                self.assertRejected(forged_claim(body))

    def test_the_checker_calls_no_method_of_a_record(self):
        """Records are read as plain data: equality, hashing and printing of a record are never called."""
        values = [(verdict(text, status, method, witness), parse_claim(text))
                  for text, status, method, witness in ACCEPTED[:10]]
        scan = expected_scan("forall n in 1..10: n % 3 = 0", 2, lambda n: n % 3 == 0)
        equal = parse_claim("forall n in 1..10: n % 3 = 0")  # An equal claim, another object: compared as data.

        def refuse(*args, **kwargs):
            raise AssertionError("a method of a record was called")
        with patch.multiple(Claim, __eq__=refuse, __hash__=refuse, __repr__=refuse), \
                patch.multiple(ClaimNode, __eq__=refuse, __hash__=refuse, __repr__=refuse), \
                patch.multiple(ClaimVerdict, __eq__=refuse, __hash__=refuse, __repr__=refuse), \
                patch.multiple(ClaimScan, __eq__=refuse, __hash__=refuse, __repr__=refuse), \
                patch.multiple(ClaimBinder, __eq__=refuse, __hash__=refuse, __repr__=refuse), \
                patch.multiple(ClaimVariable, __eq__=refuse, __hash__=refuse, __repr__=refuse):
            for value, claim in values:
                self.assertIs(check(value), True)
                self.assertIs(check(value, claim=claim), True)
            self.assertIs(check_scan(scan, 2, claim=equal), True)


class BudgetTests(unittest.TestCase):
    """The traps of the review: each stops with ResourceLimitError before the work, in well under a second."""

    def assertStops(self, value, limits=None, operation="check_claim", args=None):
        args = {"claim": value.claim} if args is None else args
        start = time.perf_counter()
        with computation(limits, fresh=True):
            with self.assertRaises(ResourceLimitError):
                checker.check_operation(operation, args, value, ())
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_long_integers_are_refused_before_they_are_computed(self):
        self.assertStops(verdict("2^(2^40) = 0", "refuted", "evaluation"))
        self.assertStops(verdict("factorial(10^7) > 0", "proved", "evaluation"))
        self.assertStops(verdict("binomial(10^6, 5*10^5) > 0", "proved", "evaluation"))
        self.assertStops(verdict("(10^1000)^100 > 0", "proved", "evaluation"))
        self.assertStops(verdict("(1/3)^(10^6) > 0", "proved", "evaluation"))
        self.assertStops(verdict("3^(-(10^6)) > 0", "proved", "evaluation"))
        self.assertStops(verdict("2^40000 * 2^40000 > 0", "proved", "evaluation"))

    def test_an_80_digit_is_prime_is_not_decided(self):
        start = time.perf_counter()
        for status in ("proved", "refuted"):
            self.assertIs(check(verdict("is_prime(10^79 + 1)", status, "evaluation")), False)
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_nested_quantifiers_and_huge_ranges(self):
        self.assertStops(verdict("forall a in 1..1000: exists b in 1..1000: forall c in 1..1000: exists d in 1..1000: "
                                 "a + b + c + d > 0", "proved", "exhaustion"))
        self.assertStops(verdict("forall a in 1..1000, b in 1..1000, c in 1..1000, d in 1..1000: a > 0", "proved",
                                 "exhaustion"))
        self.assertStops(verdict("forall n in 1..10^30: n > 0", "proved", "exhaustion"))
        self.assertStops(verdict("exists n in 1..10^30: n = 10^30", "proved", "witness", (("n", 10 ** 30),)))
        self.assertStops(verdict("(exists n in 1..10^30: n = 1) or true", "proved", "evaluation"))
        scan = forge(ClaimScan, claim=parse_claim("forall n in 1..10^30: n > 0"), points=10 ** 30, holding=10 ** 30,
                     failing=0, first_holding=(), first_failing=())
        self.assertStops(scan, operation="bounded_search", args={"claim": scan.claim, "limit": 0})

    def test_limits_of_the_request(self):
        value = verdict("forall n in 1..10000: n > 0", "proved", "exhaustion")
        self.assertStops(value, ComputationLimits(max_work=9_999))
        with computation(ComputationLimits(max_work=10_000), fresh=True):
            self.assertIs(check(value), True)
        self.assertStops(verdict("2^100 > 0", "proved", "evaluation"), ComputationLimits(max_integer_bits=64))
        self.assertStops(verdict("10^10 * 10^10 > 0", "proved", "evaluation"), ComputationLimits(max_integer_bits=64))


class ChargeTests(unittest.TestCase):
    """The charges of mathforge.trusted.claims, taken where its docstring says, before the work."""

    def charged(self, value, limit=None):
        if type(value) is ClaimScan:
            return work(lambda: self.assertIs(check_scan(value, limit), True))
        return work(lambda: self.assertIs(check(value), True))

    def test_the_points_of_the_head_block(self):
        self.assertEqual(self.charged(verdict("forall n in 1..10000: n > 0", "proved", "exhaustion")), 10_000)
        long_body = "forall n in 1..1000: n + n + n + n + n + n + n + n > 0"  # 17 nodes: body_cost 2
        self.assertEqual(trusted.body_nodes(parse_claim(long_body).body.parts[1]), 17)
        self.assertEqual(self.charged(verdict(long_body, "proved", "exhaustion")), 2_000)
        # A counterexample at the 5,000th point: the two blocks of 4,096 points up to it.
        self.assertEqual(self.charged(verdict("forall n in 1..10000: n < 5000", "refuted", "counterexample",
                                              (("n", 5000),))), 8_192)
        self.assertEqual(self.charged(verdict("forall n in 1..4096: n < 4096", "refuted", "counterexample",
                                              (("n", 4096),))), 4_096)
        self.assertEqual(self.charged(verdict("exists n in 1..10^30: n = 3", "proved", "witness", (("n", 3),))),
                         4_096)
        self.assertEqual(self.charged(verdict("exists n in 1..10: n = 3", "proved", "witness", (("n", 3),))), 10)
        self.assertEqual(self.charged(verdict("forall n in 5..1: n = 3", "proved", "exhaustion")), 0)
        scan = expected_scan("forall n in 1..10: n % 3 = 0", 2, lambda n: n % 3 == 0)
        self.assertEqual(self.charged(scan, 2), 10)

    def test_closed_formulas_and_inner_quantifiers(self):
        self.assertEqual(self.charged(verdict("1 + 2 = 3", "proved", "evaluation")), 1)
        # The closed formula (3 nodes: and, the quantifier, true) once, and the whole inner range before its loop,
        # though the loop stops at m = 3.
        self.assertEqual(self.charged(verdict("(exists m in 1..50: m = 3) and true", "proved", "evaluation")), 51)
        # Each of the 3 points of the head block, and the 4 points of the inner range at each of them.
        self.assertEqual(self.charged(verdict("forall n in 1..3: exists m in 1..4: m >= n", "proved",
                                              "exhaustion")), 3 + 3 * 4)

    def test_long_integer_charges(self):
        def expected(*charges):
            with computation(fresh=True) as budget:
                for function, args in charges:
                    function(*args)
                return budget.work

        a, b = 2 ** 20000, 3 ** 20000
        self.assertEqual(self.charged(verdict("2^20000 * 3^20000 > 0", "proved", "evaluation")),
                         1 + expected((trusted.charge_power, (2, 20000)), (trusted.charge_power, (2, 20000)),
                                      (trusted.charge_product, (a.bit_length(), b.bit_length()))))
        c = 7 ** 3000
        self.assertEqual(self.charged(verdict("7^3000 // 3 > 7^2999", "proved", "evaluation")),
                         1 + expected((trusted.charge_power, (3, 3000)), (trusted.charge_division, (c.bit_length(), 2)),
                                      (trusted.charge_power, (3, 2999))))
        self.assertEqual(self.charged(verdict("factorial(3000) > binomial(3000, 1500)", "proved", "evaluation")),
                         1 + expected((trusted.charge_factorial, (3000,)), (trusted.charge_binomial, (3000, 1500))))
        d = 5 ** 2000
        self.assertEqual(self.charged(verdict("gcd(5^2000, 10^1000) = 5^1000", "proved", "evaluation")),
                         1 + expected((trusted.charge_power, (3, 2000)), (trusted.charge_power, (4, 1000)),
                                      (trusted.charge_gcd, (max(d.bit_length(), (10 ** 1000).bit_length()),)),
                                      (trusted.charge_power, (3, 1000))))
        e = 3 ** 1000
        self.assertEqual(self.charged(verdict("1/3^1000 < 1/2^1000", "proved", "evaluation")),
                         1 + expected((trusted.charge_power, (2, 1000)), (trusted.charge_power, (2, 1000)),
                                      (trusted.charge_rational, (e.bit_length(), (2 ** 1000).bit_length()))))
        self.assertEqual(self.charged(verdict("is_prime(2^61 - 1)", "proved", "evaluation")),
                         1 + expected((trusted.charge_power, (2, 61)), (trusted.charge_is_prime, (2 ** 61 - 1,))))


class SourceTests(unittest.TestCase):
    """The checker walks the tree: no eval, exec or compile, no closure, and imports only what a checker may."""

    def modules(self):
        paths = sorted(PACKAGE.glob("*.py"))
        self.assertIn(PACKAGE / "claims.py", paths)
        self.assertIn(PACKAGE / "interpret.py", paths)
        return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in paths]

    def test_no_code_is_generated_or_run(self):
        for path, tree in self.modules():
            for node in ast.walk(tree):
                with self.subTest(path=path.name, line=getattr(node, "lineno", 0)):
                    self.assertNotIsInstance(node, ast.Lambda)
                    if isinstance(node, ast.Name):
                        self.assertNotIn(node.id, {"eval", "exec", "compile", "__import__", "globals", "locals"})
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        inner = [child for child in ast.walk(node) if child is not node
                                 and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))]
                        self.assertEqual(inner, [], "no closure is built")

    def test_imports(self):
        allowed = ("mathforge.certify", "mathforge.trusted", "mathforge.errors", "mathforge.limits", "mathforge.model")
        stdlib = {"__future__", "math", "re"}
        for path, tree in self.modules():
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, "absolute imports only")
                    names = [node.module]
                else:
                    continue
                for name in names:
                    with self.subTest(path=path.name, name=name):
                        self.assertTrue(name in stdlib or name.startswith(allowed), name)

    def test_the_records_are_recognized_by_module_and_name(self):
        module = "mathforge.areas.logic.claims"
        self.assertEqual({(cls.__module__, cls.__qualname__) for cls in RECORDS},
                         {(module, name) for name in ("Claim", "ClaimNode", "ClaimVariable", "ClaimBinder",
                                                      "ClaimVerdict", "ClaimScan")})
        self.assertEqual(set(interpret.RECORDS.values()) | set(checker.RECORDS.values()),
                         {(cls.__module__, cls.__qualname__) for cls in RECORDS})


if __name__ == "__main__":
    unittest.main()
