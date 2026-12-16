"""The producer's evaluation of claims (mathforge.kernels.claims): check_claim through engine.produce.

Every case of semantics_cases.CASES is decided as its expected value says, or, when evaluation reaches an undefined
term, refused as invalid input that names the point and the term: undefined is never a verdict. The verdict table
gives each method its claims, a claim over N, Z, Q or R stays without a conclusion, and so does is_prime of an
integer beyond the deterministic bound; a long integer is refused before it is computed.
"""

from __future__ import annotations

from fractions import Fraction
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import unittest

import mathforge
from mathforge.areas.logic import claims as family
from mathforge.areas.logic.claims import Claim, ClaimBinder, ClaimNode, ClaimVariable, ClaimVerdict
from mathforge.claims import parse_claim
from mathforge.contracts import OperationRequest
from mathforge.deferred import Unevaluated
from mathforge.errors import InvalidInput
from mathforge.kernels.claims import engine, evaluate
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.trusted.primes import DETERMINISTIC_BELOW, is_prime

try:
    from ...v09 import support
except ImportError:  # python -m unittest discover -s tests: v10 and v09 are then top-level packages.
    from v09 import support  # type: ignore[no-redef]
from . import generators
from .semantics_cases import CASES

FAST = 2.0  # seconds: a refusal that must not compute anything long ends well within this, even on a busy machine


def produce(operation, limits=None, **args):
    with computation(limits, fresh=True):
        return engine.produce(operation, args)


def check(text, limits=None):
    """The value of check_claim on the claim text, its evidence checked to be ()."""
    value, evidence = produce("check_claim", limits, claim=parse_claim(text))
    assert evidence == (), evidence
    return value


def leading(claim):
    """The quantifier of the claim's head block, None without one."""
    return claim.body.head if claim.body.head in ("forall", "exists") else None


class SemanticsCaseTests(unittest.TestCase):
    """Every case of the semantics table, through check_claim."""

    def test_every_case(self):
        self.assertGreaterEqual(len(CASES), 200)
        for text, expected, tag in CASES:
            with self.subTest(text=text, tag=tag):
                claim = parse_claim(text)
                if expected == "undefined":
                    with self.assertRaises(InvalidInput) as caught:
                        produce("check_claim", claim=claim)
                    message = str(caught.exception)
                    self.assertTrue(message.startswith("undefined"), message)
                    if leading(claim) is None:
                        self.assertTrue(message.startswith("undefined: "), message)
                    else:
                        self.assertTrue(message.startswith("undefined at "), message)
                    continue
                value, evidence = produce("check_claim", claim=claim)
                self.assertIs(type(value), ClaimVerdict)
                self.assertEqual(evidence, ())
                self.assertEqual(value.claim, claim)
                self.assertEqual(value.status, "proved" if expected else "refuted")
                method = {None: "evaluation", ("forall", True): "exhaustion", ("forall", False): "counterexample",
                          ("exists", True): "witness", ("exists", False): "exhaustion"}
                quantifier = leading(claim)
                self.assertEqual(value.method, method[None if quantifier is None else (quantifier, expected)])

    def test_the_cases_cover_every_row(self):
        tags = {tag.partition(":")[0] for _, _, tag in CASES}
        self.assertLessEqual({"div", "pow", "floordiv mod", "gcd lcm", "factorial", "binomial", "divides",
                              "congruent", "is_prime", "is_square", "forall", "exists", "consequences"}, tags)

    def test_the_named_message(self):
        with self.assertRaises(InvalidInput) as caught:
            check("forall n in 0..10: n / n = 1")
        self.assertEqual(str(caught.exception), "undefined at n = 0: division by zero in n / n")

    def test_messages_name_the_point_and_the_term(self):
        expectations = {
            "1 / 0 = 0": "undefined: division by zero in 1 / 0",
            "4^(1 / 2) = 2": "undefined: a non-integer exponent in 4^(1 / 2)",
            "0^-1 = 0": "undefined: zero to a negative power in 0^(-1)",
            "7 % 0 = 7": "undefined: division by zero in 7 % 0",
            "(7 / 2) // 1 = 3": "undefined: a non-integer operand in 7 / 2 // 1",
            "factorial(-1) = 1": "undefined: a negative argument in factorial(-1)",
            "binomial(-1, 0) = 1": "undefined: a negative first argument in binomial(-1, 0)",
            "gcd(1 / 2, 1) = 1": "undefined: a non-integer argument in gcd(1 / 2, 1)",
            "is_prime(7 / 2)": "undefined: a non-integer argument in is_prime(7 / 2)",
            "forall a in 1..3, b in 0..2: a % b >= 0": "undefined at a = 1, b = 0: division by zero in a % b",
            "forall n in 1..3: exists m in 0..2: n / m > 0":
                "undefined at n = 1, m = 0: division by zero in n / m",
        }
        for text, message in expectations.items():
            with self.subTest(text):
                with self.assertRaises(InvalidInput) as caught:
                    check(text)
                self.assertEqual(str(caught.exception), message)


class VerdictTableTests(unittest.TestCase):
    """The five rows of the verdict table, record for record."""

    def assertVerdict(self, text, status, method, witness=()):
        claim = parse_claim(text)
        self.assertEqual(check(text), ClaimVerdict(claim, status, method, witness))

    def test_closed_formulas_by_evaluation(self):
        self.assertVerdict("2 + 2 = 4", "proved", "evaluation")
        self.assertVerdict("2 + 2 = 5", "refuted", "evaluation")
        self.assertVerdict("not forall n in 1..10: n < 10", "proved", "evaluation")
        self.assertVerdict("true and exists n in 1..10: n = 11", "refuted", "evaluation")

    def test_forall_proved_by_exhaustion(self):
        self.assertVerdict("forall n in 1..10: n^2 >= n", "proved", "exhaustion")
        self.assertVerdict("forall a in -3..3, b in -3..3: (a + b)^2 = a^2 + 2*a*b + b^2", "proved", "exhaustion")

    def test_forall_refuted_by_the_first_counterexample(self):
        self.assertVerdict("forall n in 1..10: n^2 < 50", "refuted", "counterexample", (("n", 8),))
        self.assertVerdict("forall n in -10..10: n^3 >= -8", "refuted", "counterexample", (("n", -10),))

    def test_exists_proved_by_the_first_witness(self):
        self.assertVerdict("exists n in 1..10: n^2 = 49", "proved", "witness", (("n", 7),))
        self.assertVerdict("exists n in -10..10: n^2 = 49", "proved", "witness", (("n", -7),))

    def test_exists_refuted_by_exhaustion(self):
        self.assertVerdict("exists n in 1..10: n^2 = 50", "refuted", "exhaustion")
        self.assertVerdict("exists a in 1..6, b in 1..6: a^2 + b^2 = 7^2", "refuted", "exhaustion")

    def test_the_head_block_is_one_quantifier(self):
        # The exists inside the forall is part of the body: the witness names n alone.
        self.assertVerdict("forall n in 1..5: exists m in 1..5: m > n", "refuted", "counterexample", (("n", 5),))
        self.assertVerdict("exists a in 1..5: forall b in 1..5: a <= b", "proved", "witness", (("a", 1),))

    def test_empty_and_single_point_ranges(self):
        self.assertVerdict("forall n in 5..1: 1 = 0", "proved", "exhaustion")
        self.assertVerdict("exists n in 5..1: 1 = 1", "refuted", "exhaustion")
        self.assertVerdict("forall a in 1..3, b in 2..1: 1 = 0", "proved", "exhaustion")
        self.assertVerdict("forall n in 3..3: n = 3", "proved", "exhaustion")
        self.assertVerdict("exists n in 3..3: n = 3", "proved", "witness", (("n", 3),))
        self.assertVerdict("forall n in -3..-3: n = 3", "refuted", "counterexample", (("n", -3),))

    def test_determinism(self):
        for text in ("forall n in 1..300: is_prime(n) implies (n = 2 or is_odd(n))",
                     "exists a in 1..12, b in 1..12, c in 1..12, d in 1..12: a^3 + b^3 = c^3 + d^3 and a < b and "
                     "c < d and a < c", "forall a in 0..3, b in 0..3: (a + b)^2 = a^2 + b^2", "1/3 + 1/6 = 1/2"):
            with self.subTest(text):
                self.assertEqual(check(text), check(text))


class OrderTests(unittest.TestCase):
    """The first event decides: left to right, short circuits, points in lexicographic order."""

    def test_a_false_point_before_an_undefined_one_refutes(self):
        self.assertEqual(check("forall n in -1..10: n / n = 2").witness, (("n", -1),))
        self.assertEqual(check("forall n in 1..5: n < 3 and 1 / (n - 4) < 0").witness, (("n", 3),))

    def test_an_undefined_point_reached_first_fails(self):
        for text in ("forall n in 0..10: n / n = 1", "forall n in -1..10: n / n = 1",
                     "exists n in 0..5: 1 / (n - 3) = 1", "forall n in 1..3: n / (n - 2) > -5"):
            with self.subTest(text), self.assertRaises(InvalidInput):
                check(text)

    def test_short_circuits(self):
        self.assertEqual(check("forall n in 0..10: n = 0 or 10 % n >= 0").status, "proved")
        self.assertEqual(check("forall n in 0..10: n != 0 implies 10 % n < n").status, "proved")
        self.assertEqual(check("exists n in 0..10: n > 0 and 10 / n = 5").witness, (("n", 2),))
        with self.assertRaises(InvalidInput):  # iff evaluates both sides.
            check("forall n in 0..10: (n = 0) iff 10 % n = 0")

    def test_the_first_counterexample_in_lexicographic_order(self):
        # The failing points are (2, 4), (3, 3), (3, 4), (4, 2), ...: the last binder turns fastest.
        self.assertEqual(check("forall a in 1..4, b in 1..4: a + b < 6").witness, (("a", 2), ("b", 4)))
        self.assertEqual(check("forall a in 1..4, b in 4..1: a + b < 6").method, "exhaustion")
        self.assertEqual(check("exists a in -2..2, b in -2..2, c in -2..2: a + b + c = 5").witness,
                         (("a", 1), ("b", 2), ("c", 2)))
        self.assertEqual(check("exists a in -2..2, b in -2..2: a * b = -2").witness, (("a", -2), ("b", 1)))

    def test_the_first_counterexample_matches_a_plain_loop(self):
        text = "forall a in -6..6, b in -6..6, c in 0..4: (a * b + c) % 7 != 3 or a + b + c < 2"
        first = next((a, b, c) for a in range(-6, 7) for b in range(-6, 7) for c in range(0, 5)
                     if not ((a * b + c) % 7 != 3 or a + b + c < 2))
        self.assertEqual(check(text).witness, tuple(zip("abc", first)))


class ExactValueTests(unittest.TestCase):
    """Values are exact: an integral value is an int, any other a reduced fraction; never a float."""

    def value(self, text, names=(), env=()):
        term = parse_claim(text).body.parts[0]
        function, slots = evaluate.compile_term(term, names)
        values = list(env) + [0] * (slots - len(env))
        with computation(fresh=True):
            return function(values)

    def test_integral_values_are_ints(self):
        for text, value in (("4 / 2 = 0", 2), ("(1/2 + 1/2) = 0", 1), ("(3/2) * 2 = 0", 3), ("2^-1 * 4 = 0", 2),
                            ("floor(7/2) = 0", 3), ("ceil(-1/2) = 0", 0), ("0.5 + 0.5 = 0", 1),
                            ("(1/2)^-2 = 0", 4), ("abs(-6/3) = 0", 2), ("max(1/2, 2/2) = 0", 1)):
            with self.subTest(text):
                result = self.value(text)
                self.assertIs(type(result), int)
                self.assertEqual(result, value)

    def test_other_values_are_reduced_fractions(self):
        for text, value in (("1 / 3 = 0", Fraction(1, 3)), ("6 / 4 = 0", Fraction(3, 2)),
                            ("0.1 + 0.2 = 0", Fraction(3, 10)), ("(-1/2)^-3 = 0", -8), ("2^-2 = 0", Fraction(1, 4)),
                            ("-(1/2) = 0", Fraction(-1, 2)), ("min(1/2, 1/3) = 0", Fraction(1, 3))):
            with self.subTest(text):
                result = self.value(text)
                self.assertIn(type(result), (int, Fraction))
                self.assertEqual(result, value)

    def test_variables_are_read_from_their_slots(self):
        claim = parse_claim("forall a in 1..2, b in 1..2: a / b = 0")
        term = claim.body.parts[1].parts[1].parts[0]
        function, slots = evaluate.compile_term(term, ("a", "b"))
        self.assertGreaterEqual(slots, 2)
        with computation(fresh=True):
            self.assertEqual(function([6, 3] + [0] * (slots - 2)), 2)
            self.assertEqual(function([1, 2] + [0] * (slots - 2)), Fraction(1, 2))

    def test_division_and_remainder_signs(self):
        self.assertEqual(check("forall a in -9..9, b in -4..4: b = 0 or (a // b) * b + a % b = a").status, "proved")
        self.assertEqual(check("forall a in -9..9, b in 1..4: 0 <= a % b and a % b < b").status, "proved")
        self.assertEqual(check("forall a in -9..9, b in -4..-1: b < a % b and a % b <= 0").status, "proved")


class UndefinedTests(unittest.TestCase):
    """Review focus: an undefined term never becomes a verdict, in check_claim or in bounded_search."""

    TEXTS = ("forall n in 0..10: n / n = 1", "forall x in 0..3: x % 0 = 0", "0^-1 = 0", "factorial(-1) = 1",
             "forall n in 1..3: factorial(n - 2) > 0", "(7/2) // 1 = 3", "forall n in 1..4: is_even(n / 2)",
             "forall n in 1..3: binomial(n / 2, 1) >= 0", "exists n in 1..3: gcd(n, 1/2) = 1",
             "forall n in 1..3: n divides 3/2", "exists n in 1..3: congruent(n, 1/2, 2)",
             "forall n in 1..3: is_square(n / 4)", "forall n in 1..3: is_prime(n / 3)",
             "forall n in 1..3: 2^(1/n) > 0", "forall n in -1..1: n^-1 != 0", "forall n in 1..3: lcm(n, 0.5) > 0")

    def test_check_claim_fails(self):
        for text in self.TEXTS:
            with self.subTest(text), self.assertRaises(InvalidInput) as caught:
                check(text)
            self.assertTrue(str(caught.exception).startswith("undefined"))

    def test_bounded_search_fails(self):
        for text in self.TEXTS:
            claim = parse_claim(text)
            if leading(claim) is None:
                continue
            with self.subTest(text), self.assertRaises(InvalidInput) as caught:
                produce("bounded_search", claim=claim, limit=10)
            self.assertTrue(str(caught.exception).startswith("undefined at "))


class ResourceTests(unittest.TestCase):
    """Review focus: long integers are refused before they are computed, and nested loops are charged first."""

    def assertFastLimit(self, text, operation="check_claim", limits=None):
        started = time.perf_counter()
        with self.assertRaises(ResourceLimitError):
            args = {"claim": parse_claim(text)}
            if operation == "bounded_search":
                args["limit"] = 10
            produce(operation, limits, **args)
        self.assertLess(time.perf_counter() - started, FAST, text)

    def test_long_integers_are_refused_first(self):
        for text in ("2^(2^40) > 0", "factorial(10^7) > 0", "binomial(10^6, 5*10^5) > 0", "(3/2)^(2^40) > 0",
                     "2^(-(2^40)) > 0", "(10^1000)^(10^1000) > 0", "2^65536 > 0", "factorial(10^30) > 0",
                     "binomial(10^30, 10^15) > 0", "(2^40000) * (2^40000) > 0", "lcm(2^40000 + 1, 2^40000 - 1) > 0"):
            with self.subTest(text):
                self.assertFastLimit(text)

    def test_long_integers_inside_scans(self):
        self.assertFastLimit("forall n in 1..40: 2^(2^n) > 0")  # 2^(2^16) has 65,537 bits.
        self.assertFastLimit("forall n in 1..40: 2^(2^n) > 0", "bounded_search")
        self.assertFastLimit("exists n in 1..10: factorial(10^n) = 1")  # factorial(10^4) has 118,459 bits.

    def test_powers_of_one_bit_bases_by_parity(self):
        for text in ("1^(10^1000) = 1", "(-1)^(10^1000 + 1) = -1", "0^(10^1000) = 0", "(-1)^(-(10^1000)) = 1",
                     "1^(-(2^40)) = 1"):
            with self.subTest(text):
                started = time.perf_counter()
                self.assertEqual(check(text).status, "proved")
                self.assertLess(time.perf_counter() - started, FAST)

    def test_results_within_the_limits_are_computed(self):
        self.assertEqual(check("2^65535 > 0").status, "proved")
        self.assertEqual(check("factorial(1000) % 10^249 = 0").status, "proved")
        self.assertEqual(check("binomial(1000, 500) > 2^990").status, "proved")
        self.assertEqual(check("(2/3)^1000 < 1").status, "proved")
        self.assertEqual(check("binomial(10^30, 2) = 10^30 * (10^30 - 1) / 2").status, "proved")

    def test_smaller_integer_limits_refuse_sooner(self):
        limits = ComputationLimits(max_integer_bits=64)
        for text in ("2^64 > 0", "factorial(25) > 0", "(2^40) * (2^40) > 0", "binomial(100, 50) > 0",
                     "(1/3)^41 > 0", "lcm(2^40 + 1, 2^40 - 1) > 0"):
            with self.subTest(text), self.assertRaises(ResourceLimitError):
                check(text, limits)
        self.assertEqual(check("2^63 > 0", limits).status, "proved")

    def test_four_nested_quantifiers(self):
        self.assertFastLimit("forall a in 1..1000: exists b in 1..1000: forall c in 1..1000: exists d in 1..1000: "
                             "a + b + c + d > 3")
        self.assertFastLimit("forall a in 1..100, b in 1..100, c in 1..100, d in 1..100: a + b + c + d > 3",
                             "bounded_search")
        text = "forall a in 1..20: exists b in 1..20: forall c in 1..20: exists d in 1..20: a + b + c + d > 3"
        self.assertEqual(check(text), ClaimVerdict(parse_claim(text), "proved", "exhaustion", ()))

    def test_charges_precede_the_inner_loop(self):
        # The inner range is charged whole before its loop starts, though m = 1 ends it at once.
        text = "forall n in 1..1: exists m in 1..10000: m = 1"
        with self.assertRaises(ResourceLimitError):
            check(text, ComputationLimits(max_work=5_000))
        self.assertEqual(check(text, ComputationLimits(max_work=20_000)).method, "exhaustion")


class UnsupportedTests(unittest.TestCase):
    """A claim outside the finite class, or one that needs is_prime beyond its bound, gets no conclusion."""

    def unevaluated(self, operation, claim, **extra):
        args = {"claim": claim, **extra}
        with support.registered(family):
            value, evidence = produce(operation, **args)
            self.assertEqual(evidence, ())
            self.assertIs(type(value), Unevaluated)
            self.assertEqual(value.kind, "claim")
            self.assertEqual(value.reason.code, "outside_decidable_class")
            self.assertEqual(value.request, OperationRequest(operation, tuple(args.items()), 6))
            self.assertTrue(value.reason.detail)
            self.assertIsNone(value.candidate)
        return value

    def test_infinite_domains(self):
        # Claims over N, Z, Q or R that neither a method nor the search decides (test_decide covers those decided).
        for text in ("forall a in R, b in R: a^2 + b^2 >= 2*a*b", "x / x = 1", "forall n in N: 2^n >= n + 1",
                     "exists q in Q: 1 / q^2 = 2", "forall n in 1..3: exists m in Z: m > n",
                     "forall n in 1..3: n > 0 and forall k in N: k >= 0",
                     "not (exists n in Z: n = 1 / 0)", "exists n in 1..10: n = 11 or (forall x in R: x^2 >= 0)"):
            with self.subTest(text):
                detail = self.unevaluated("check_claim", parse_claim(text)).reason.detail
                self.assertTrue(any(domain in detail for domain in ("N", "Z", "Q", "R")), detail)

    def test_bounded_search_with_an_infinite_inner_domain(self):
        self.unevaluated("bounded_search", parse_claim("forall n in 1..3: exists m in N: m > n"), limit=10)

    def test_is_prime_beyond_the_bound(self):
        for text in ("is_prime(10^79 + 1)", "is_prime(3317044064679887385961981)",
                     "exists n in 1..5: n = 3 or is_prime(10^30 + n)",
                     "forall n in 1..5: is_prime(10^25 * n) or n > 0"):
            with self.subTest(text):
                self.unevaluated("check_claim", parse_claim(text))
        self.unevaluated("bounded_search", parse_claim("forall n in 1..5: n < 5 or is_prime(10^30 + n)"), limit=3)

    def test_is_prime_below_the_bound_and_short_circuits(self):
        self.assertEqual(check("is_prime(3317044064679887385961979)").method, "evaluation")
        self.assertEqual(check("exists n in 1..5: n = 1 or is_prime(10^30 + n)").witness, (("n", 1),))
        self.assertEqual(check("forall n in 1..5: n > 1 and is_prime(10^30 + n)").witness, (("n", 1),))
        self.assertEqual(check("is_prime(-(10^30))").status, "refuted")


class InputTests(unittest.TestCase):
    """produce validates its inputs before anything else."""

    def test_the_claim_is_a_claim(self):
        claim = parse_claim("1 = 1")
        for value in ("1 = 1", None, claim.body, 1, (claim,)):
            for operation, extra in (("check_claim", {}), ("bounded_search", {"limit": 10})):
                with self.subTest(value=value, operation=operation), self.assertRaises(InvalidInput):
                    produce(operation, claim=value, **extra)

    def test_the_limit(self):
        claim = parse_claim("forall n in 1..3: n > 1")
        for limit in (True, False, 1.0, -1, 101, "10", None, 10 ** 30):
            with self.subTest(limit=limit), self.assertRaises(InvalidInput):
                produce("bounded_search", claim=claim, limit=limit)
        for limit in (0, 1, 100):
            self.assertEqual(produce("bounded_search", claim=claim, limit=limit)[0].points, 3)

    def test_bounded_search_needs_a_head_block_of_ranges(self):
        for text in ("1 = 1", "not forall n in 1..3: n > 0", "forall x in R: x = x", "exists n in Z: n = 0",
                     "forall n in 1..3, m in N: n + m > 0"):
            with self.subTest(text), self.assertRaises(InvalidInput):
                produce("bounded_search", claim=parse_claim(text), limit=10)

    def test_forged_trees_are_refused(self):
        def forged(cls, **fields):
            record = object.__new__(cls)
            for name, value in fields.items():
                object.__setattr__(record, name, value)
            return record

        def node(head, *parts):
            return forged(ClaimNode, head=head, parts=parts)

        deep = node("true")
        for _ in range(200):
            deep = node("not", deep)
        wide = node("eq", 0, 0)
        for _ in range(50):  # 2^50 uses of shared subtrees
            wide = node("and", wide, wide)
        binder = ClaimBinder("forall", "n", "range", 1, 3)
        bodies = (deep, wide, node("gt", ClaimVariable("n"), 0), node("eq", node("sqrt", 4), 2),
                  node("eq", True, 1), node("eq", 1.0, 1), node("eq", 1), node("forall", binder, node("forall", binder,
                  node("true"))), node("forall", forged(ClaimBinder, quantifier="exists", name="n", domain="range",
                  low=1, high=3), node("true")), node("forall", forged(ClaimBinder, quantifier="forall", name="n",
                  domain="range", low=1, high=3.5), node("true")), node("eq", node("true"), 1), node("add", 1, 2),
                  "1 = 1", None)
        for index, body in enumerate(bodies):  # by index: the repr of a shared tree of 2^50 uses never ends
            claim = forged(Claim, body=body)
            for operation, extra in (("check_claim", {}), ("bounded_search", {"limit": 10})):
                with self.subTest(index=index, operation=operation), self.assertRaises(InvalidInput):
                    produce(operation, claim=claim, **extra)


class _Undefined(Exception):
    pass


class _Unsupported(Exception):
    pass


class _Skip(Exception):
    """The reference stops where it would compute too much; the engine's budget refuses such claims."""


class Reference:
    """A plain tree-walking evaluator of the semantics table, over fractions.Fraction alone, written apart from the
    engine: every value a Fraction, integrality read from the denominator, quantifiers as nested loops."""

    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1
        if self.steps > 300_000:
            raise _Skip

    def integers(self, *values):
        if any(value.denominator != 1 for value in values):
            raise _Undefined
        return [value.numerator for value in values]

    def term(self, node, env):
        self.step()
        if type(node) is int:
            return Fraction(node)
        if type(node) is ClaimVariable:
            return Fraction(env[node.name])
        head = node.head
        values = [self.term(part, env) for part in node.parts]
        if head in ("add", "sub", "mul", "div"):
            a, b = values
            if max(abs(a.numerator), a.denominator, abs(b.numerator), b.denominator).bit_length() > 100_000:
                raise _Skip
            if head == "div" and b == 0:
                raise _Undefined
            return {"add": a + b, "sub": a - b, "mul": a * b}[head] if head != "div" else a / b
        if head == "neg":
            return -values[0]
        if head == "abs":
            return abs(values[0])
        if head == "min":
            return min(values)
        if head == "max":
            return max(values)
        if head == "pow":
            a, e = values
            if e.denominator != 1 or (e < 0 and a == 0):
                raise _Undefined
            if abs(a) not in (0, 1) and abs(e) * max(abs(a.numerator), a.denominator).bit_length() > 100_000:
                raise _Skip
            if abs(a) in (0, 1):
                return a ** (int(e) % 2 + 2 if e != 0 else 0) if a != 0 else Fraction(int(e == 0))
            return a ** int(e)
        if head in ("floordiv", "mod"):
            a, b = self.integers(*values)
            if b == 0:
                raise _Undefined
            return Fraction(a // b if head == "floordiv" else a % b)
        if head == "floor":
            return Fraction(math.floor(values[0]))
        if head == "ceil":
            return Fraction(math.ceil(values[0]))
        if head == "gcd":
            return Fraction(math.gcd(*self.integers(*values)))
        if head == "lcm":
            return Fraction(math.lcm(*self.integers(*values)))
        if head == "factorial":
            (n,) = self.integers(*values)
            if n < 0:
                raise _Undefined
            if n > 6000:
                raise _Skip
            return Fraction(math.factorial(n))
        if head == "binomial":
            n, k = self.integers(*values)
            if n < 0:
                raise _Undefined
            if k < 0 or k > n:
                return Fraction(0)
            if min(k, n - k) * max(1, n.bit_length()) > 100_000:
                raise _Skip
            return Fraction(math.comb(n, k))
        raise AssertionError(head)

    def formula(self, node, env):
        self.step()
        head, parts = node.head, node.parts
        if head == "true":
            return True
        if head == "false":
            return False
        if head == "not":
            return not self.formula(parts[0], env)
        if head == "and":
            return self.formula(parts[0], env) and self.formula(parts[1], env)
        if head == "or":
            return self.formula(parts[0], env) or self.formula(parts[1], env)
        if head == "implies":
            return (not self.formula(parts[0], env)) or self.formula(parts[1], env)
        if head == "iff":
            left = self.formula(parts[0], env)
            return left == self.formula(parts[1], env)
        if head in ("forall", "exists"):
            binder, body = parts
            for value in range(binder.low, binder.high + 1):
                holds = self.formula(body, {**env, binder.name: value})
                if holds == (head == "exists"):
                    return holds
            return head == "forall"
        values = [self.term(part, env) for part in parts]
        if head in ("eq", "ne", "lt", "le", "gt", "ge"):
            a, b = values
            return {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[head]
        if head == "is_integer":
            return values[0].denominator == 1
        numbers = self.integers(*values)
        if head == "divides":
            a, b = numbers
            return b == 0 if a == 0 else b % a == 0
        if head == "congruent":
            a, b, m = numbers
            return a == b if m == 0 else (a - b) % m == 0
        if head == "is_even":
            return numbers[0] % 2 == 0
        if head == "is_odd":
            return numbers[0] % 2 == 1
        if head == "is_square":
            return numbers[0] >= 0 and math.isqrt(numbers[0]) ** 2 == numbers[0]
        if head == "is_prime":
            n = numbers[0]
            if n < 2:
                return False
            if n >= DETERMINISTIC_BELOW:
                raise _Unsupported
            return is_prime(n)
        raise AssertionError(head)

    @staticmethod
    def block(claim):
        binders, node = [], claim.body
        quantifier = node.head if node.head in ("forall", "exists") else None
        while node.head == quantifier:
            binders.append(node.parts[0])
            node = node.parts[1]
        return binders, node

    def points(self, binders):
        """The head block's points in lexicographic order, as dicts."""
        assignments = [{}]
        for binder in binders:
            assignments = [{**point, binder.name: value} for point in assignments
                           for value in range(binder.low, binder.high + 1)]
        return assignments

    def check(self, claim):
        binders, body = self.block(claim)
        if not binders:
            return ("proved" if self.formula(body, {}) else "refuted"), "evaluation", ()
        exists = binders[0].quantifier == "exists"
        for point in self.points(binders):
            if self.formula(body, point) == exists:
                witness = tuple(point.items())
                return ("proved", "witness", witness) if exists else ("refuted", "counterexample", witness)
        return ("refuted" if exists else "proved"), "exhaustion", ()

    def scan(self, claim, limit):
        binders, body = self.block(claim)
        holding, failing = [], []
        for point in self.points(binders):
            (holding if self.formula(body, point) else failing).append(tuple(point.items()))
        return (len(holding) + len(failing), len(holding), len(failing), tuple(holding[:limit]),
                tuple(failing[:limit]))


class RandomClaimTests(unittest.TestCase):
    """Seeded random claims of bounded ranges: the engine agrees with the reference evaluator on every claim that
    neither of them refuses for its size, in its verdict, method and witness, its scan, or its refusal."""

    @staticmethod
    def engine(operation, claim, **extra):
        try:
            value, _ = produce(operation, claim=claim, **extra)
        except InvalidInput as error:
            assert str(error).startswith("undefined"), error
            return "undefined"
        except ResourceLimitError:
            return None
        if type(value) is Unevaluated:
            return "unsupported"
        if operation == "check_claim":
            return value.status, value.method, value.witness
        return value.points, value.holding, value.failing, value.first_holding, value.first_failing

    @staticmethod
    def reference(operation, claim, **extra):
        reference = Reference()
        try:
            return reference.check(claim) if operation == "check_claim" else reference.scan(claim, extra["limit"])
        except _Undefined:
            return "undefined"
        except _Unsupported:
            return "unsupported"
        except _Skip:
            return None

    def test_against_the_reference(self):
        rng = random.Random(20261216)
        compared = {"check_claim": 0, "bounded_search": 0}
        outcomes = set()
        with support.registered(family):
            for _ in range(5000):
                claim = generators.random_claim(rng, bounded=True, max_nodes=rng.choice((8, 16, 32, 64)))
                operations = [("check_claim", {})]
                if claim.body.head in ("forall", "exists"):
                    operations.append(("bounded_search", {"limit": rng.choice((0, 1, 3, 100))}))
                for operation, extra in operations:
                    expected = self.reference(operation, claim, **extra)
                    if expected is None:
                        continue
                    actual = self.engine(operation, claim, **extra)
                    if actual is None:
                        continue
                    with self.subTest(claim=claim, operation=operation):
                        self.assertEqual(actual, expected)
                    compared[operation] += 1
                    outcomes.add(expected if type(expected) is str else operation)
        self.assertGreater(compared["check_claim"], 4000)
        self.assertGreater(compared["bounded_search"], 500)
        self.assertEqual(outcomes, {"undefined", "check_claim", "bounded_search"} | ({"unsupported"} & outcomes))


class LayoutTests(unittest.TestCase):
    """The producer's test modules load under both ways the suite is discovered."""

    PROGRAM = ("import sys, unittest\n"
               "for pattern in sys.argv[2:]:\n"
               "    loader = unittest.TestLoader()\n"
               "    count = loader.discover(sys.argv[1], pattern=pattern).countTestCases()\n"
               "    print(pattern, count, len(loader.errors))\n"
               "    for error in loader.errors:\n"
               "        print(error, file=sys.stderr)\n")

    def test_the_modules_load_when_discovered_from_the_tests_directory(self):
        """python -m unittest discover -s tests (the main CI job and the distribution check) makes v10 and v09
        top-level packages, so an import that climbs above v10 fails there although it works under -t . from the
        repository root: the discovery is run in a fresh interpreter, which reports every module it cannot load."""
        tests = Path(__file__).resolve().parents[2]
        environment = dict(os.environ, PYTHONPATH=str(Path(mathforge.__file__).resolve().parents[1]),
                           PYTHONDONTWRITEBYTECODE="1")
        completed = subprocess.run([sys.executable, "-c", self.PROGRAM, str(tests), "test_evaluate.py", "test_scan.py"],
                                   cwd=tests.parent, env=environment, capture_output=True, text=True, timeout=300)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        rows = [line.split() for line in completed.stdout.splitlines()]
        self.assertEqual([(row[0], row[2]) for row in rows], [("test_evaluate.py", "0"), ("test_scan.py", "0")],
                         completed.stderr)
        for pattern, count, _ in rows:
            self.assertGreater(int(count), 10, pattern)


if __name__ == "__main__":
    unittest.main()
