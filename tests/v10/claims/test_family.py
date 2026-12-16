"""The claims family of mathforge.logic: check_claim and bounded_search, end to end.

These tests are the definition of done of the family: the checklist of tests/v09/support.FamilyTestCase, and the
paths that a user takes, from claim text through mf.parse_claim to the value functions of mathforge.logic, the
Results of mathforge.operations, mf.verify, the JSON v6 document and the MCP tool mathforge.logic. Run it by name
with python -m unittest tests.v10.claims.test_family.

The expected verdicts and scans come from a reference written here in plain Python: each claim of the tables below is
a template whose body is also a Python predicate, and the reference walks the points of its ranges in lexicographic
order, the last variable fastest, as the semantics of nested quantifiers do. Neither the producer nor the checker
evaluates a Python predicate, so an agreement is evidence about both.

Claims over N, Z, Q and R, and over ranges too long to scan, have the table INFINITE: each verdict of the methods
polynomial_identity, real_cells and integer_cells, and each counterexample or witness that they or the search find,
with the evidence that the Result carries, each written out by hand from the mathematics of the claim (the roots of
its polynomials, the cell or integer that decides it, the simplest rational of a cell).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from math import comb, gcd
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

import mathforge as mf
from mathforge import lean
from mathforge.areas.logic import claims as family
from mathforge.areas.logic.claims import Claim, ClaimBinder, ClaimNode, ClaimScan, ClaimVariable, ClaimVerdict
from mathforge.contracts import CheckStatus, Completeness, ErrorInfo, ExecutionStatus, Outcome
from mathforge.deferred import Unevaluated
from mathforge.errors import InvalidInput, UnsupportedOperation
from mathforge.limits import ComputationLimits, computation
from mathforge.trusted.claims import SEARCH_POINTS

try:
    from ...v09 import support
except ImportError:  # python -m unittest discover -s tests: v10 and v09 are then top-level packages.
    from v09 import support  # type: ignore[no-redef]

VERIFIED, UNKNOWN = CheckStatus.VERIFIED, CheckStatus.UNKNOWN


def is_prime(n: int) -> bool:
    """Primality by trial division, for the small numbers of these tables."""
    if n < 2:
        return False
    divisor = 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 1
    return True


def is_square(n: int) -> bool:
    if n < 0:
        return False
    root = int(n ** 0.5)
    return any((root + step) ** 2 == n for step in (-1, 0, 1))


# (claim text, the names of its head block, their ranges, the body as a Python predicate). The quantifier is the
# first word of the text.
TEMPLATES = (
    ("forall n in 0..39: is_prime(n^2 + n + 41)", ("n",), ((0, 39),), lambda n: is_prime(n * n + n + 41)),
    ("forall n in 0..40: is_prime(n^2 + n + 41)", ("n",), ((0, 40),), lambda n: is_prime(n * n + n + 41)),
    ("exists n in 1..100: n^2 = 49", ("n",), ((1, 100),), lambda n: n * n == 49),
    ("exists n in 1..10: n^2 = 50", ("n",), ((1, 10),), lambda n: n * n == 50),
    ("forall a in 1..20, b in 1..20: gcd(a, b) * lcm(a, b) = a * b", ("a", "b"), ((1, 20), (1, 20)),
     lambda a, b: True),
    ("forall a in 1..10, b in 1..10: a + b != 12", ("a", "b"), ((1, 10), (1, 10)), lambda a, b: a + b != 12),
    ("exists x in 1..10, y in 1..10: x^2 + y^2 = 25", ("x", "y"), ((1, 10), (1, 10)),
     lambda x, y: x * x + y * y == 25),
    ("forall n in 1..30: exists d in 2..30: d divides n", ("n",), ((1, 30),),
     lambda n: any(n % d == 0 for d in range(2, 31))),
    ("forall n in -20..20: n^2 % 4 = 0 or n^2 % 4 = 1", ("n",), ((-20, 20),), lambda n: n * n % 4 in (0, 1)),
    ("forall n in 1..60: is_square(n) implies n % 4 != 2", ("n",), ((1, 60),),
     lambda n: not is_square(n) or n % 4 != 2),
    ("exists n in 1..200: binomial(n, 2) = 190", ("n",), ((1, 200),), lambda n: comb(n, 2) == 190),
    ("forall n in 1..0: false", ("n",), ((1, 0),), lambda n: False),
    ("exists n in 5..1: true", ("n",), ((5, 1),), lambda n: True),
    ("forall p in 2..50: is_prime(p) implies (p = 2 or is_odd(p))", ("p",), ((2, 50),),
     lambda p: not is_prime(p) or p == 2 or p % 2 == 1),
    ("forall a in 1..12, b in 1..12, c in 1..12: (a + b) * c = a * c + b * c", ("a", "b", "c"),
     ((1, 12), (1, 12), (1, 12)), lambda a, b, c: True),
    ("forall a in 1..30: exists b in 1..30: (a * b) % 31 = 1", ("a",), ((1, 30),), None),  # An inner block.
)
# Closed claims: (text, value).
CLOSED = (
    ("2^10 = 1024", True),
    ("1/3 + 1/6 = 1/2", True),
    ("7 divides 100", False),
    ("-2^2 = -4", True),
    ("floor(7/2) = 3 and ceil(7/2) = 4", True),
    ("factorial(5) = 5 * 4 * 3 * 2", True),
    ("gcd(12, 18) = lcm(2, 3) implies false", False),
    ("congruent(17, 5, 4) and not congruent(17, 5, 5)", True),
    ("not (true iff false)", True),
)

rational, root = mf.Rational, mf.RealAlgebraicRoot
THREE = (rational(-2), rational(0), rational(2))  # A rational in each cell around -sqrt(2) and sqrt(2).
FIVE = (rational(-2), rational(-3, 2), rational(0), rational(3, 2), rational(2))  # ... around +-sqrt(2), +-sqrt(3).
# Claims over N, Z, Q, R and long ranges: (text, status, method, witness, evidence).
INFINITE = (
    # polynomial_identity: both sides agree at every point of the grid of the degree bounds, so the polynomials are
    # one, at every point of every domain; the evidence is ().
    ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2", "proved", "polynomial_identity", (), ()),
    ("(a + b)^2 = a^2 + 2*a*b + b^2", "proved", "polynomial_identity", (), ()),  # Free names, bound over R.
    ("forall n in Z: n^3 - n = (n - 1) * n * (n + 1)", "proved", "polynomial_identity", (), ()),
    ("forall a in 1..10^20, b in 1..10^20: (a - b) * (a + b) = a^2 - b^2", "proved", "polynomial_identity", (), ()),
    ("exists x in Q, y in Q: x * y != y * x", "refuted", "polynomial_identity", (), ()),
    # The first point of the grid {0, 1, 2}^2 where the sides differ.
    ("forall a in R, b in R: (a + b)^2 = a^2 + b^2", "refuted", "counterexample", (("a", 1), ("b", 1)), ()),
    ("exists a in Z, b in Z: (a + b)^2 != a^2 + b^2", "proved", "witness", (("a", 1), ("b", 1)), ()),
    # real_cells: the evidence is (cuts, samples), the rational roots of the atoms' polynomials and a rational of
    # each cell between the real roots. (x + 1)^2 - (x^2 + 2x + 1) is the zero polynomial and 1 - 0 a constant:
    # neither has a root.
    ("forall x in R: x^2 - 2*x + 1 >= 0", "proved", "real_cells", (), ((rational(1),), (rational(0), rational(2)))),
    ("forall x in R: (x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0", "proved", "real_cells", (),
     ((rational(0),), (rational(-1), rational(1)))),
    ("forall x in R: 1 > 0", "proved", "real_cells", (), ((), (rational(0),))),
    ("forall x in Q: (x^2 - 2) * (x^2 - 3) != 0", "proved", "real_cells", (), ((), FIVE)),  # Every root irrational.
    ("exists x in Q: x^2 = 2", "refuted", "real_cells", (), ((), THREE)),
    # Over R, the leftmost deciding point when only irrational points decide: a RealAlgebraicRoot.
    ("exists x in R: x^2 = 2", "proved", "real_cells", (("x", root((-2, 0, 1), 0)),), ((), THREE)),
    ("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "refuted", "real_cells", (("x", root((-3, 0, 1), 0)),), ((), FIVE)),
    # The leftmost deciding member that is a cell (its rational of least denominator) or a rational point.
    ("forall x in R: x^2 >= x", "refuted", "counterexample", (("x", rational(1, 2)),), ()),
    ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", rational(-3, 2)),), ()),
    ("forall x in Q: (x^2 - 2) * (2*x - 1) != 0", "refuted", "counterexample", (("x", rational(1, 2)),), ()),
    ("exists x in Q: x^2 = 2.25", "proved", "witness", (("x", rational(-3, 2)),), ()),
    # integer_cells: the evidence is (breakpoints,), the floors and ceilings of the real roots in the domain.
    ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", "integer_cells", (), ((5, 6),)),
    ("forall n in Z: n % 2 = 0 or n^2 >= 1", "proved", "integer_cells", (), ((-1, 1),)),  # And the period 2.
    ("forall n in N: n^2 >= n", "proved", "integer_cells", (), ((0, 1),)),
    ("exists n in Z: n^2 = 2", "refuted", "integer_cells", (), ((-2, -1, 1, 2),)),
    ("forall n in 1..10^12: n^2 >= n", "proved", "integer_cells", (), ((1,),)),  # Too long to scan.
    # The deciding integer of least absolute value, the positive first: over Z and N a counterexample or a witness,
    # over a range the point of integer_cells.
    ("forall n in Z: (2*n - 1) * (2*n - 3) > 0", "refuted", "counterexample", (("n", 1),), ()),
    ("forall n in Z: n^2 != 1000006000009", "refuted", "counterexample", (("n", 1000003),), ()),
    ("exists n in N: n^2 - 7*n + 12 = 0", "proved", "witness", (("n", 3),), ()),
    ("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells", (("n", 7),), ()),
    ("exists n in 1..10^15: n^2 = 10^20", "proved", "integer_cells", (("n", 10 ** 10),), ()),
    # The search, small values first, for bodies outside every class; an undefined point is skipped.
    ("exists a in Z, b in Z: a * b = 6 and a + b = -5", "proved", "witness", (("a", -2), ("b", -3)), ()),
    ("forall n in N: is_prime(n^2 + n + 41)", "refuted", "counterexample", (("n", 40),), ()),
    ("forall x in R: x / x = 2", "refuted", "counterexample", (("x", 1),), ()),  # Undefined at 0, false at 1.
)
# (method, status, with a witness, with evidence): every form of a verdict that the table holds.
FORMS = {
    ("polynomial_identity", "proved", False, False), ("polynomial_identity", "refuted", False, False),
    ("counterexample", "refuted", True, False), ("witness", "proved", True, False),
    ("real_cells", "proved", False, True), ("real_cells", "refuted", False, True),
    ("real_cells", "proved", True, True), ("real_cells", "refuted", True, True),
    ("integer_cells", "proved", False, True), ("integer_cells", "refuted", False, True),
    ("integer_cells", "proved", True, False), ("integer_cells", "refuted", True, False),
}
# Claims that no method decides and the search does not either: (text, what keeps it undecided).
UNDECIDED = (
    ("forall x in R: x / x = 1", "undefined at 0 and true elsewhere: Kleene's logic gives no value"),
    ("exists x in R: x / x = 2", "undefined at 0 and false elsewhere"),
    ("forall q in Q: q / q = 1", "the same over Q"),
    ("forall a, b in R: a^2 + b^2 >= 2*a*b", "true, an inequality in two variables: no method"),
    ("abs(x) >= 0", "true, a free name over R and abs outside the polynomial terms"),
    ("forall n in N: is_prime(n) implies n = 2 or is_odd(n)", "true, is_prime outside the integer cells"),
    ("exists n in N: n > 10^6 and is_prime(n)", "true, its witnesses beyond the search"),
    ("forall n in 1..3: exists m in Z: m > n", "an infinite domain inside the formula"),
)


def points(ranges):
    return itertools.product(*(range(low, high + 1) for low, high in ranges))


def nested_holds(a: int) -> bool:
    """The body of the last template at a: exists b in 1..30: (a * b) % 31 = 1, a quantifier of its own that the
    scan does not count."""
    return any(a * b % 31 == 1 for b in range(1, 31))


def predicate(template):
    text, names, ranges, holds = template
    return nested_holds if holds is None else holds


def reference_verdict(template) -> tuple[str, str, tuple]:
    """(status, method, witness) by the definition: the first point that decides the head block's quantifier."""
    text, names, ranges, _ = template
    holds = predicate(template)
    universal = text.startswith("forall")
    for point in points(ranges):
        if bool(holds(*point)) != universal:
            witness = tuple(zip(names, point))
            return ("refuted", "counterexample", witness) if universal else ("proved", "witness", witness)
    return ("proved" if universal else "refuted"), "exhaustion", ()


def reference_scan(template, limit: int) -> tuple:
    """(points, holding, failing, first_holding, first_failing) by counting every point."""
    text, names, ranges, _ = template
    holds = predicate(template)
    holding, failing = [], []
    for point in points(ranges):
        (holding if holds(*point) else failing).append(tuple(zip(names, point)))
    return len(holding) + len(failing), len(holding), len(failing), tuple(holding[:limit]), tuple(failing[:limit])


def expected_verdict(template) -> ClaimVerdict:
    return ClaimVerdict(mf.parse_claim(template[0]), *reference_verdict(template))


def expected_scan(template, limit: int) -> ClaimScan:
    return ClaimScan(mf.parse_claim(template[0]), *reference_scan(template, limit))


def scannable(template) -> bool:
    """Every template is: the last one has a body with a quantifier of its own, which nested_holds evaluates."""
    return True


def seeded_templates(rng: random.Random, count: int) -> list:
    """Templates of one or two variables with seeded constants and ranges, some of them empty."""
    shapes = (
        lambda a, b: (f"is_prime({a}*n + {b})", lambda n: is_prime(a * n + b)),
        lambda a, b: (f"(n^2 + {a}*n) % {abs(b) + 2} != {abs(a) % (abs(b) + 2)}",
                      lambda n: (n * n + a * n) % (abs(b) + 2) != abs(a) % (abs(b) + 2)),
        lambda a, b: (f"gcd(n, {abs(b) + 1}) = 1 implies n > {a}", lambda n: gcd(n, abs(b) + 1) != 1 or n > a),
        lambda a, b: (f"n^3 - {abs(a)}*n != {b}", lambda n: n ** 3 - abs(a) * n != b),
    )
    templates = []
    for index in range(count):
        a, b = rng.randint(-6, 6), rng.randint(-30, 30)
        low = rng.randint(-10, 20)
        high = low + rng.randint(-1, 40)
        quantifier = rng.choice(("forall", "exists"))
        if index % 3 == 2:  # Two variables, the second fastest.
            side = rng.randint(1, 9)
            text = f"{quantifier} x in 1..{side}, y in {low}..{high}: x * y != {b} and gcd(x, y) <= {abs(a) + 1}"
            templates.append((text, ("x", "y"), ((1, side), (low, high)),
                              lambda x, y, b=b, a=a: x * y != b and gcd(x, y) <= abs(a) + 1))
        else:
            body, holds = shapes[index % len(shapes)](a, b)
            templates.append((f"{quantifier} n in {low}..{high}: {body}", ("n",), ((low, high),), holds))
    return templates


def altered(record, **changes):
    """The record with some fields changed: built by its constructor when it accepts them, else forged."""
    fields = {field.name: getattr(record, field.name) for field in dataclasses.fields(record)}
    fields.update(changes)
    try:
        return type(record)(**fields)
    except InvalidInput:
        return support.forged(type(record), **fields)


def tags(node, tag, path=()):
    """Every object of a JSON document with that type tag, with its path."""
    if type(node) is dict:
        if node.get("type") == tag:
            yield path, node
        for key, item in node.items():
            yield from tags(item, tag, path + (key,))
    elif type(node) is list:
        for index, item in enumerate(node):
            yield from tags(item, tag, path + (index,))


class ClaimsTests(support.FamilyTestCase):
    FAMILY = family

    def assertVerifiedValue(self, result: mf.Result, value: object) -> None:
        self.assertIsNone(result.error)
        self.assertIs(result.outcome, Outcome.VALUE)
        self.assertEqual(result.value, value)
        self.assertIs(type(result.value), type(value))
        self.assertEqual(result.steps[0].outputs[1], ())
        report = mf.verify(result)
        self.assertTrue(report.verified, support.statuses(report))
        self.assertTrue(set(support.CLAIMS) <= set(support.statuses(report)), support.statuses(report))

    # -----------------------------------------------------------------------------------------------------------
    # The definition of done

    def test_known_values(self):
        """Known values of every operation, each from a Result that mf.verify accepts."""
        for template in TEMPLATES:
            with self.subTest(claim=template[0]):
                result = support.run("check_claim", claim=mf.parse_claim(template[0]))
                self.assertVerifiedValue(result, expected_verdict(template))
        for text, value in CLOSED:
            with self.subTest(claim=text):
                result = support.run("check_claim", claim=mf.parse_claim(text))
                self.assertVerifiedValue(result, ClaimVerdict(mf.parse_claim(text), "proved" if value else "refuted",
                                                              "evaluation", ()))
        for template in filter(scannable, TEMPLATES):
            for limit in (0, 1, 3, 10, 100):
                with self.subTest(claim=template[0], limit=limit):
                    result = support.run("bounded_search", claim=mf.parse_claim(template[0]), limit=limit)
                    self.assertVerifiedValue(result, expected_scan(template, limit))
        # The famous ones, spelled out: Euler's polynomial first fails at n = 40, and the default limit is 10.
        verdict = mf.logic.check_claim(mf.parse_claim("forall n in 0..40: is_prime(n^2 + n + 41)"))
        self.assertEqual((verdict.status, verdict.method, verdict.witness), ("refuted", "counterexample", (("n", 40),)))
        scan = mf.logic.bounded_search(mf.parse_claim("forall n in 1..30: is_prime(n)"))
        self.assertEqual((scan.points, scan.holding, scan.failing), (30, 10, 20))
        self.assertEqual(scan.first_holding, tuple((("n", p),) for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)))
        self.assertEqual(scan.first_failing[:4], ((("n", 1),), (("n", 4),), (("n", 6),), (("n", 8),)))

    def test_invalid_inputs(self):
        """0.5, True, "1", None and a wrong container are invalid_input, never the producer's internal_error."""
        claim = mf.parse_claim("forall n in 1..3: n > 0")
        bad_claims = [0.5, True, "1", None, 3, [claim], (claim,), {"claim": claim}, "forall n in 1..3: n > 0",
                      claim.body, ClaimVariable("n"), ClaimBinder("forall", "n", "range", 1, 3), mf.Symbol("x"),
                      mf.Rational(1, 2), ClaimVerdict(claim, "proved", "exhaustion", ()),
                      support.forged(Claim, body="1 = 1"), support.forged(Claim, body=None),
                      support.forged(Claim, body=ClaimNode("eq", (1, 1)).parts),
                      support.forged(Claim, body=support.forged(ClaimNode, head="eq", parts=[1, 1])),
                      support.forged(Claim, body=support.forged(ClaimNode, head="equals", parts=(1, 1))),
                      support.forged(Claim, body=support.forged(ClaimNode, head="eq", parts=(True, 1))),
                      support.forged(Claim, body=support.forged(ClaimNode, head="eq", parts=(0.5, 1))),
                      support.forged(Claim, body=ClaimNode("gt", (ClaimVariable("n"), 0))),  # A free variable.
                      support.impostor(claim)]
        for index, bad in enumerate(bad_claims):
            for operation in ("check_claim", "bounded_search"):
                with self.subTest(case=index, operation=operation):
                    self.assertInvalidInput(support.run(operation, claim=bad))
        for limit in (0.5, True, "1", None, -1, 101, [3], mf.Rational(3)):
            with self.subTest(limit=limit):
                self.assertInvalidInput(support.run("bounded_search", claim=claim, limit=limit))
        # bounded_search needs a head block of integer ranges.
        for text in ("1 = 1", "forall n in Z: n = n", "forall a in 1..2, n in N: a <= n",
                     "not (forall n in 1..3: true)"):
            with self.subTest(claim=text):
                result = support.run("bounded_search", claim=mf.parse_claim(text))
                self.assertInvalidInput(result)
                self.assertIn("integer ranges", result.error.message)
        # Wrong argument sets and operation names reach produce() only directly.
        with computation(fresh=True):
            for args in ({}, {"claim": "1 = 1"}, [("claim", claim)], None):
                with self.subTest(args=args), self.assertRaises(InvalidInput):
                    family.produce("check_claim", args)
            for name in ("check", "Check_claim", None, b"check_claim"):
                with self.subTest(operation=name), self.assertRaises(UnsupportedOperation):
                    family.produce(name, {"claim": claim})
        # Over MCP: a value of another JSON type is refused at decoding.
        for bad in (0.5, True, None, 3, ["forall n in 1..3: n > 0"], {"text": "1 = 1"}):
            with self.subTest(mcp=bad):
                self.assertToolError(support.call("check_claim", {"claim": bad}), "invalid_input")
        self.assertToolError(support.call("bounded_search", {"claim": "forall n in 1..3: n > 0", "limit": 0.5}),
                             "invalid_input")

    def test_resource_limits(self):
        """An integer of 2**65536, a 65 x 65 matrix where one is taken, and max_work=1 exceed the budget.

        No argument of this family is a matrix: the size that stands in for it is the number of points, 10^12 for
        two ranges of a million, which both operations refuse before they evaluate the first point."""
        self.assertResourceLimit(support.run("check_claim", claim=mf.parse_claim("2^65536 > 0")))
        self.assertResourceLimit(support.run("check_claim", claim=mf.parse_claim("factorial(100000) > 0")))
        self.assertResourceLimit(support.run("check_claim",
                                             claim=mf.parse_claim("forall n in 65535..65536: 2^n > 0")))
        # A range bound of 2**65536, forged past the 1,024-digit rule of the records, is refused by its size.
        binder = support.forged(ClaimBinder, quantifier="forall", name="n", domain="range", low=1, high=support.HUGE)
        body = support.forged(ClaimNode, head="forall", parts=(binder, ClaimNode("gt", (ClaimVariable("n"), 0))))
        for operation in ("check_claim", "bounded_search"):
            with self.subTest(operation=operation):
                self.assertResourceLimit(support.run(operation, claim=support.forged(Claim, body=body)))
        trillion = mf.parse_claim("forall a in 1..1000000, b in 1..1000000: a + b > 1")
        for operation in ("check_claim", "bounded_search"):
            with self.subTest(operation=operation):
                self.assertResourceLimit(support.run(operation, claim=trillion))
                self.assertResourceLimit(support.run(operation, claim=mf.parse_claim("forall n in 1..10: n > 0"),
                                                     limits=ComputationLimits(max_work=1)))
        # A claim that the budget admits under the default limits but not under a smaller one. Its body is outside
        # the integer cells (gcd is no sign or periodic atom), so only a scan of every point decides it, and a scan
        # whose budget runs out is no verdict.
        claim = mf.parse_claim("forall n in 1..20000: gcd(n, n + 1) = 1")
        self.assertIsNone(support.run("check_claim", claim=claim).error)
        self.assertResourceLimit(support.run("check_claim", claim=claim, limits=ComputationLimits(max_work=1000)))
        # A body inside them is decided on a range of any length, by its breakpoints and a period.
        claim = mf.parse_claim("forall n in 1..20000: n^2 + n > 0")
        result = support.run("check_claim", claim=claim, limits=ComputationLimits(max_work=1000))
        self.assertEqual((result.value.status, result.value.method), ("proved", "integer_cells"))
        self.assertTrue(mf.verify(result, limits=ComputationLimits(max_work=1000)).verified)

    def test_checker_accepts_true_claims_the_producer_did_not_make(self):
        """The checker accepts every true claim, also with evidence that the producer would not have chosen.

        The evidence of this family is () by contract, so what the producer did not make here is the rest: values
        counted by the reference of this module, claims built from records without the parser, and scan limits that
        no run asked for. The witness of a counterexample or a witness is the first deciding point by the semantics,
        so only that one is a true claim; a later one is a corruption (see the next test)."""
        rng = random.Random(20261216)
        templates = [template for template in TEMPLATES if scannable(template)] + seeded_templates(rng, 30)
        for template in templates:
            claim = mf.parse_claim(template[0])
            with self.subTest(claim=template[0]):
                self.assertAccepts("check_claim", {"claim": claim}, expected_verdict(template))
                for limit in (0, 2, 7, 100):
                    self.assertAccepts("bounded_search", {"claim": claim, "limit": limit},
                                       expected_scan(template, limit))
        for text, value in CLOSED:
            with self.subTest(claim=text):
                claim = mf.parse_claim(text)
                self.assertAccepts("check_claim", {"claim": claim},
                                   ClaimVerdict(claim, "proved" if value else "refuted", "evaluation", ()))
        # forall n in 1..10: n^2 >= n, built from records.
        n = ClaimVariable("n")
        built = Claim(ClaimNode("forall", (ClaimBinder("forall", "n", "range", 1, 10),
                                           ClaimNode("ge", (ClaimNode("pow", (n, 2)), n)))))
        self.assertEqual(built, mf.parse_claim("forall n in 1..10: n^2 >= n"))
        self.assertAccepts("check_claim", {"claim": built}, ClaimVerdict(built, "proved", "exhaustion", ()))
        self.assertAccepts("bounded_search", {"claim": built, "limit": 1},
                           ClaimScan(built, 10, 10, 0, ((("n", 1),),), ()))

    def test_checker_rejects_corrupted_claims(self):
        """The checker answers False to a wrong value, a value that is not canonical, an impostor class, a record
        forged with object.__new__, a bool, a float or a str where an int belongs, a list for a tuple, missing or
        extra evidence, a wrong operation name and oversized forged evidence."""
        claim = mf.parse_claim("forall n in 0..40: is_prime(n^2 + n + 41)")
        args = {"claim": claim}
        true = ClaimVerdict(claim, "refuted", "counterexample", (("n", 40),))
        self.assertAccepts("check_claim", args, true)
        other = mf.parse_claim("forall n in 0..41: is_prime(n^2 + n + 41)")
        values = [altered(true, status="proved", method="exhaustion", witness=()),
                  altered(true, witness=(("n", 39),)), altered(true, witness=(("n", 41),)),
                  altered(true, witness=(("n", -1),)), altered(true, witness=(("m", 40),)),
                  altered(true, witness=(("n", 40), ("m", 1))), altered(true, witness=()),
                  altered(true, witness=(("n", True),)), altered(true, witness=(("n", 40.0),)),
                  altered(true, witness=(("n", "40"),)), altered(true, witness=[("n", 40)]),
                  altered(true, witness=(["n", 40],)), altered(true, witness=(("n", mf.Rational(40)),)),
                  altered(true, status="Refuted"), altered(true, method="witness"), altered(true, status=False),
                  altered(true, claim=other), altered(true, claim=claim.body), altered(true, claim="forall n in 0..40"),
                  support.impostor(true), support.forged(ClaimVerdict, claim=claim, status="refuted",
                                                         method="counterexample"),
                  None, True, "refuted", (true,), ClaimScan(claim, 41, 40, 1, (), ())]
        for index, value in enumerate(values):
            with self.subTest(value=index):
                self.assertRejects("check_claim", args, value)
        # A counterexample that is not the first, and a witness after an undefined point, are no true claims.
        early = mf.parse_claim("forall n in 1..10: n < 5")
        self.assertAccepts("check_claim", {"claim": early},
                           ClaimVerdict(early, "refuted", "counterexample", (("n", 5),)))
        for point in (6, 7, 10):
            self.assertRejects("check_claim", {"claim": early},
                               ClaimVerdict(early, "refuted", "counterexample", (("n", point),)))
        undefined = mf.parse_claim("exists n in 0..5: 1 / (n - 3) = 1")
        self.assertRejects("check_claim", {"claim": undefined},
                           ClaimVerdict(undefined, "proved", "witness", (("n", 4),)))
        for evidence in ((0,), (true,), [], None, ((),), ("",)):
            with self.subTest(evidence=evidence):
                self.assertRejects("check_claim", args, true, evidence)
        self.assertRejects("check_claim", args, true, tuple(range(1_000_000)), may_exhaust=True)
        self.assertRejects("Check_claim", args, true)
        self.assertRejects("bounded_search", args, true)
        self.assertRejects("check_claim", {"Claim": claim}, true)
        self.assertRejects("check_claim", dict(args, extra=1), true)
        self.assertRejects("check_claim", {"claim": other}, true)
        self.assertRejects("check_claim", {"claim": claim.body}, true)
        self.assertRejects("check_claim", {"claim": support.impostor(claim)}, true)
        # A scan: every field corrupted on its own.
        gcd_claim = mf.parse_claim("forall a in 1..6, b in 1..6: gcd(a, b) = 1")
        scan_args = {"claim": gcd_claim, "limit": 3}
        scan = ClaimScan(gcd_claim, 36, 23, 13, ((("a", 1), ("b", 1)), (("a", 1), ("b", 2)), (("a", 1), ("b", 3))),
                         ((("a", 2), ("b", 2)), (("a", 2), ("b", 4)), (("a", 2), ("b", 6))))
        self.assertAccepts("bounded_search", scan_args, scan)
        holding, failing = scan.first_holding, scan.first_failing
        scans = [altered(scan, holding=22, failing=14), altered(scan, holding=24, failing=12),
                 altered(scan, points=35, holding=22), altered(scan, first_holding=holding[:2]),
                 altered(scan, first_holding=holding + ((("a", 1), ("b", 4)),)),
                 altered(scan, first_holding=(holding[1], holding[0], holding[2])),
                 altered(scan, first_failing=failing[:2] + ((("a", 2), ("b", 5)),)),
                 altered(scan, first_failing=holding, first_holding=failing),
                 altered(scan, first_holding=list(holding)),
                 altered(scan, first_holding=(list(holding[0]),) + holding[1:]),
                 altered(scan, first_holding=((("a", True), ("b", 1)),) + holding[1:]),
                 altered(scan, first_holding=((("b", 1), ("a", 1)),) + holding[1:]),
                 altered(scan, points=36.0), altered(scan, holding=True),
                 altered(scan, claim=mf.parse_claim("forall a in 1..6, b in 1..6: gcd(a, b) != 1")),
                 support.impostor(scan), support.forged(ClaimScan, claim=gcd_claim, points=36, holding=23, failing=13),
                 ClaimVerdict(gcd_claim, "refuted", "counterexample", (("a", 2), ("b", 2)))]
        for index, value in enumerate(scans):
            with self.subTest(scan=index):
                self.assertRejects("bounded_search", scan_args, value)
        for limit in (2, 4, 0, True, 3.0, "3", None, -1, 101):
            with self.subTest(limit=limit):
                self.assertRejects("bounded_search", {"claim": gcd_claim, "limit": limit}, scan)
        self.assertRejects("bounded_search", {"claim": gcd_claim}, scan)
        self.assertRejects("bounded_search", scan_args, scan, (0,))
        self.assertRejects("bounded_search", scan_args, scan, tuple(range(1_000_000)), may_exhaust=True)

    def test_verification_never_runs_the_producer(self):
        """mf.verify passes while produce() raises, on the Result and on the one decoded from its JSON text."""
        claims = [template[0] for template in TEMPLATES] + [text for text, _ in CLOSED]
        results = [support.run("check_claim", claim=mf.parse_claim(text)) for text in claims]
        results += [support.run("bounded_search", claim=mf.parse_claim(template[0]), limit=4)
                    for template in TEMPLATES if scannable(template)]
        results += [support.run("check_claim", claim=mf.parse_claim(case[0])) for case in INFINITE]  # With evidence.
        texts = [mf.dumps(result) for result in results]
        with patch.object(family, "produce", side_effect=AssertionError("verification ran the producer")):
            for index, (result, text) in enumerate(zip(results, texts)):
                with self.subTest(result=index):
                    self.assertTrue(mf.verify(result).verified)
                    decoded = mf.loads(text)
                    self.assertEqual(decoded, result)
                    self.assertTrue(mf.verify(decoded).verified)
            # The patch is live: a new run reaches the patched producer and fails.
            failed = support.run("check_claim", claim=mf.parse_claim("1 = 1"))
            self.assertEqual(failed.error, ErrorInfo("internal_error", "The producer failed unexpectedly"))
        # A tampered Result is rejected: verification judges the stored value.
        tampered = support.tampered(results[1], altered(results[1].value, witness=(("n", 39),)))
        self.assertFalse(mf.verify(tampered).verified)

    def test_json_and_rendering(self):
        """A Result survives the JSON v6 round trip, and its value renders as text and as LaTeX."""
        result = support.run("check_claim", claim=mf.parse_claim("forall n in 0..40: is_prime(n^2 + n + 41)"))
        decoded = self.roundtrip(result)
        self.assertEqual(decoded.value.witness, (("n", 40),))
        self.assertEqual(mf.render_text(result.value),
                         "refuted by counterexample n = 40: forall n in 0..40: is_prime(n^2 + n + 41)")
        self.assertEqual(mf.to_latex(result.value), r"\text{refuted by counterexample n = 40: forall n in 0..40: "
                                                    r"is\_prime(n\textasciicircum{}2 + n + 41)}")
        scan = support.run("bounded_search", claim=mf.parse_claim("forall a in 1..6, b in 1..6: gcd(a, b) = 1"),
                           limit=3)
        self.assertIs(type(self.roundtrip(scan).value), ClaimScan)
        self.assertEqual(mf.render_text(scan.value), "36 points, 23 holding (first a = 1, b = 1), 13 failing "
                                                     "(first a = 2, b = 2): forall a, b in 1..6: gcd(a, b) = 1")
        self.assertEqual(mf.to_latex(scan.value), r"\text{" + mf.render_text(scan.value) + "}")
        for template in TEMPLATES:
            with self.subTest(claim=template[0]):
                result = support.run("check_claim", claim=mf.parse_claim(template[0]))
                decoded = self.roundtrip(result)
                self.assertIs(type(decoded.value), ClaimVerdict)
                text = mf.render_text(result.value)
                self.assertTrue(text.startswith(f"{result.value.status} by {result.value.method}"), text)
                self.assertTrue(text.endswith(": " + mf.claim_text(result.value.claim)), text)
                self.assertTrue(mf.to_latex(result.value).startswith(r"\text{"))
        # The claim itself renders as its canonical text.
        claim = mf.parse_claim("forall n in 1..10:n^2>=n")
        self.assertEqual(mf.render_text(claim), "forall n in 1..10: n^2 >= n")

    def test_value_function_equals_the_structured_path(self):
        """On seeded inputs the value function, on its lean path, returns the value of the structured path."""
        rng = random.Random(20261217)
        templates = [template for template in TEMPLATES if scannable(template)] + seeded_templates(rng, 40)
        for template in templates:
            claim = mf.parse_claim(template[0])
            with self.subTest(claim=template[0]):
                expected = support.run("check_claim", claim=claim).value
                self.assertEqual(expected, expected_verdict(template))
                found = support.lean_value("check_claim", claim=claim)
                self.assertIsNot(found, lean.FALLBACK)
                self.assertEqual(found, expected)
                self.assertIs(type(found), ClaimVerdict)
                self.assertEqual(support.value("check_claim", claim=claim), expected)
                self.assertEqual(mf.logic.check_claim(claim), expected)
                limit = rng.randint(0, 12)
                expected = support.run("bounded_search", claim=claim, limit=limit).value
                self.assertEqual(expected, expected_scan(template, limit))
                found = support.lean_value("bounded_search", claim=claim, limit=limit)
                self.assertIsNot(found, lean.FALLBACK)
                self.assertEqual(found, expected)
                self.assertEqual(support.value("bounded_search", claim=claim, limit=limit), expected)
                self.assertEqual(mf.logic.bounded_search(claim, limit), expected)

    def test_mcp_area_tool(self):
        """The MCP area tool runs the operation and returns the Result of the structured path."""
        text = "forall n in 0..40: is_prime(n^2 + n + 41)"
        result = self.answer(support.call("check_claim", {"claim": text}))
        self.assertEqual(result, support.run("check_claim", claim=mf.parse_claim(text)))
        self.assertEqual(result.value.witness, (("n", 40),))
        self.assertTrue(mf.verify(result).verified)
        for template in TEMPLATES:
            claim = mf.parse_claim(template[0])
            with self.subTest(claim=template[0]):
                result = self.answer(support.call_values("check_claim", claim=claim))
                self.assertEqual(result, support.run("check_claim", claim=claim))
                self.assertTrue(mf.verify(result).verified)
                if scannable(template):
                    result = self.answer(support.call_values("bounded_search", claim=claim, limit=5))
                    self.assertEqual(result, support.run("bounded_search", claim=claim, limit=5))
                    self.assertEqual(result.value, expected_scan(template, 5))
        default = self.answer(support.call("bounded_search", {"claim": "forall n in 1..30: is_prime(n)"}))
        self.assertEqual(len(default.value.first_holding), 10)

    # -----------------------------------------------------------------------------------------------------------
    # The paths of a user

    def test_end_to_end_paths(self):
        """Claim text to a verdict through every public path: the value function, the Result with its verification
        and a version 6 request, mf.verify, and the JSON document, whose text is the same after a round trip."""
        text = "forall n in 0..40: is_prime(n^2 + n + 41)"
        claim = mf.parse_claim(text)
        self.assertIs(type(claim), mf.Claim)
        self.assertEqual(mf.claim_text(claim), text)
        verdict = mf.logic.check_claim(claim)
        self.assertIs(type(verdict), mf.ClaimVerdict)
        self.assertEqual(verdict, ClaimVerdict(claim, "refuted", "counterexample", (("n", 40),)))
        result = mf.operations.check_claim(claim)
        self.assertIs(type(result), mf.Result)
        self.assertEqual(result.value, verdict)
        self.assertEqual(result.request.version, 6)
        self.assertEqual(result.request.operation, "check_claim")
        self.assertEqual(result.request.arguments, (("claim", claim),))
        self.assertTrue(result.verification)
        self.assertTrue(all(check.status is VERIFIED for check in result.verification))
        self.assertTrue(mf.verify(result).verified)
        data = mf.to_data(result)
        self.assertEqual(data["version"], 6)
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
        decoded = mf.from_data(json.loads(encoded))
        self.assertEqual(decoded, result)
        self.assertEqual(json.dumps(mf.to_data(decoded), sort_keys=True, separators=(",", ":")), encoded)
        self.assertEqual(mf.dumps(decoded), mf.dumps(result))
        self.assertTrue(mf.verify(decoded).verified)
        scan = mf.operations.bounded_search(mf.parse_claim("forall a in 1..1000, b in 1..1000: gcd(a, b) = 1"), 0)
        self.assertEqual((scan.value.points, scan.value.holding), (1000000, 608383))
        self.assertTrue(mf.verify(mf.from_data(mf.to_data(scan))).verified)

    def test_the_deepest_claims_survive_json_and_mcp(self):
        """Every claim that the language accepts has a Result that loads back and verifies: for three shapes nested
        as deep as parse_claim allows (a chain of not, nested sums, not below a quantifier), each operation's Result
        verifies, survives its JSON text, renders, and comes back through the MCP tool, whose Result document
        mathforge.verify accepts, from the claim's text and from the handle of its envelope."""
        from mathforge.mcp import handles
        from mathforge.mcp.boundary import call_tool

        shapes = (
            (lambda k: "not " * k + "1 = 1", ("check_claim",)),
            (lambda k: "forall n in 1..3: " + "(n + " * k + "1" + ")" * k + " > 0", ("check_claim", "bounded_search")),
            (lambda k: "exists m in 1..2: " + "not " * k + "m = 2", ("check_claim", "bounded_search")),
        )
        handles.clear()
        self.addCleanup(handles.clear)
        for make, operations in shapes:
            deepest = None
            for k in range(1, 200):  # The deepest of the shape that parses: one level more is too deep.
                try:
                    deepest = (make(k), mf.parse_claim(make(k)))
                except mf.ParseError as error:
                    self.assertIn("depth", str(error))
                    break
            self.assertIsNotNone(deepest)
            text, claim = deepest
            self.assertGreater(len(text), 40)
            for operation in operations:
                arguments = {"claim": claim} if operation == "check_claim" else {"claim": claim, "limit": 100}
                with self.subTest(claim=text[:40], operation=operation):
                    result = getattr(mf.operations, operation)(**arguments)
                    self.assertIsNone(result.error)
                    decoded = self.roundtrip(result)
                    self.assertTrue(mf.render_text(decoded.value).endswith(": " + mf.claim_text(claim)))
                    sent = {"claim": text} if operation == "check_claim" else {"claim": text, "limit": 100}
                    for form in (sent, dict(sent, claim=handles.remember(mf.to_data(claim)))):
                        reply = call_tool("mathforge.logic", {"operation": operation, "arguments": form})
                        self.assertEqual(self.answer(reply), result)
                        checked = call_tool("mathforge.verify", {"result": reply.payload["result"]})
                        self.assertFalse(checked.is_error, checked.payload["error"])
                        self.assertTrue(mf.from_data(checked.payload["result"]).verified)

    def test_a_tampered_document_no_longer_verifies(self):
        """A JSON document whose verdict was edited, in the value and in the step alike, still loads, since every edit
        keeps the records' own rules, and fails mf.verify."""
        result = mf.operations.check_claim(mf.parse_claim("forall n in 0..40: is_prime(n^2 + n + 41)"))
        data = mf.to_data(result)
        places = list(tags(data, "v6_claim_verdict"))
        self.assertEqual([path for path, _ in places], [("data", "value"), ("data", "steps", 0, "outputs", 0)])

        def edit(change) -> dict:
            document = json.loads(json.dumps(data))
            for path, _ in places:
                node = document
                for key in path:
                    node = node[key]
                change(node)
            return document

        def earlier_witness(node):
            (pair,) = node["witness"]["items"]
            pair["items"][1]["value"] = "39"

        def other_claim(node):
            node["claim"]["body"]["parts"]["items"][0]["high"]["value"] = "41"

        def proved(node):
            node["status"]["value"] = "proved"
            node["method"]["value"] = "exhaustion"
            node["witness"]["items"] = []

        for label, change in (("an earlier witness", earlier_witness), ("another claim", other_claim),
                              ("proved", proved)):
            with self.subTest(label):
                tampered = mf.from_data(edit(change))
                self.assertNotEqual(tampered, result)
                self.assertFalse(mf.verify(tampered).verified)
        self.assertTrue(mf.verify(mf.from_data(edit(lambda node: None))).verified)  # The edit itself is no harm.

    def test_no_conclusion_outside_the_decidable_classes(self):
        """A claim over N, Z, Q or R that no method decides and the search does not either, a free name (bound over
        R) included, completes with the outcome NO_CONCLUSION and an Unevaluated record of kind "claim" and reason
        outside_decidable_class; mf.verify verifies the source and the deferral and leaves the mathematics UNKNOWN,
        also after the JSON round trip. The value function raises."""
        expected_statuses = {"result.source": VERIFIED, "result.unevaluated": VERIFIED, "result.mathematics": UNKNOWN}
        for text, why in UNDECIDED:
            with self.subTest(claim=text, why=why):
                result = mf.operations.check_claim(mf.parse_claim(text))
                self.assertIs(result.execution_status, ExecutionStatus.COMPLETED, result.error)
                self.assertIs(result.outcome, Outcome.NO_CONCLUSION)
                self.assertIsNone(result.value)
                self.assertIs(result.completeness, Completeness.UNKNOWN)
                self.assertEqual(result.steps, ())
                self.assertIs(type(result.deferred), Unevaluated)
                self.assertEqual(result.deferred.kind, "claim")
                self.assertEqual(result.deferred.request, result.request)
                self.assertEqual(result.deferred.reason.code, "outside_decidable_class")
                self.assertEqual(support.statuses(mf.verify(result)), expected_statuses)
                decoded = mf.loads(mf.dumps(result))
                self.assertEqual(decoded, result)
                self.assertEqual(support.statuses(mf.verify(decoded)), expected_statuses)
                with self.assertRaises(mf.OperationError):
                    result.unwrap()
                with self.assertRaises(mf.OperationError):
                    mf.logic.check_claim(mf.parse_claim(text))
        # The reason says what was tried: here the search, and how many points it evaluated.
        result = mf.operations.check_claim(mf.parse_claim("forall a, b in R: a^2 + b^2 >= 2*a*b"))
        self.assertIn(f"the search evaluated {SEARCH_POINTS} points", result.deferred.reason.detail)

    def test_each_failure_has_its_code(self):
        """Invalid input, an undefined claim and an exhausted budget fail with their codes, through the Result and
        through the value function, which raises."""
        invalid = mf.operations.check_claim("forall n in 1..3: n > 0")  # type: ignore[arg-type]
        self.assertIs(invalid.execution_status, ExecutionStatus.INVALID_INPUT)
        self.assertEqual(invalid.error.code, "invalid_input")
        self.assertIn("parse_claim", invalid.error.message)
        undefined = mf.operations.check_claim(mf.parse_claim("forall n in 0..3: n / n = 1"))
        self.assertIs(undefined.execution_status, ExecutionStatus.INVALID_INPUT)
        self.assertEqual(undefined.error, ErrorInfo("invalid_input", "undefined at n = 0: division by zero in n / n"))
        later = mf.operations.check_claim(mf.parse_claim("forall n in 1..9: 6 / (n - 4) != 0"))
        self.assertEqual(later.error.message, "undefined at n = 4: division by zero in 6 / (n - 4)")
        decided = mf.operations.check_claim(mf.parse_claim("forall n in 0..9: n > 2 and 6 / (n - 4) != 0"))
        self.assertEqual(decided.value.witness, (("n", 0),))  # A point that decides comes before the undefined one.
        exhausted = mf.operations.check_claim(mf.parse_claim("forall n in 1..1000: n > 0"),
                                              limits=ComputationLimits(max_work=10))
        self.assertIs(exhausted.execution_status, ExecutionStatus.ERROR)
        self.assertEqual(exhausted.error.code, "resource_limit_exceeded")
        for result in (invalid, undefined, exhausted):
            self.assertFalse(mf.verify(result).verified)
        with self.assertRaises(mf.OperationError):
            mf.logic.check_claim(mf.parse_claim("forall n in 0..3: n / n = 1"))
        with self.assertRaises(mf.ParseError):
            mf.parse_claim("forall n in 1..3 n > 0")
        scan = mf.operations.bounded_search(mf.parse_claim("forall n in 0..3: n / n = 1"))
        self.assertEqual(scan.error, ErrorInfo("invalid_input", "undefined at n = 0: division by zero in n / n"))


# Where a check_claim Result document holds its verdict (the value and the step's output) and its evidence.
VERDICT_PLACES = (("data", "value"), ("data", "steps", 0, "outputs", 0))
EVIDENCE_PLACE = ("data", "steps", 0, "outputs", 1)
HASH_SEEDS = ("0", "4242")


def at(document: dict, path: tuple):
    node = document
    for key in path:
        node = node[key]
    return node


def text_node(value: str) -> dict:
    return {"type": "text", "value": value}


def integer_node(value: int) -> dict:
    return {"type": "integer", "value": str(value)}


def rational_node(numerator: int, denominator: int) -> dict:
    return {"type": "rational", "numerator": str(numerator), "denominator": str(denominator)}


def pair_node(name: str, value: dict) -> dict:
    return {"type": "tuple", "items": [text_node(name), value]}


def tuple_node(items: list) -> dict:
    return {"type": "tuple", "items": items}


class InfiniteDomainTests(support.FamilyTestCase):
    """Claims over N, Z, Q and R and over ranges too long to scan: every method and every form of its verdict, end
    to end, with the evidence that the Result carries."""

    FAMILY = family

    def test_each_method_end_to_end(self):
        """mf.operations.check_claim gives the verdict and the evidence of the table in a Result that mf.verify
        accepts; the Result survives its JSON text with its evidence, the loaded Result verifies, and the value
        function, on its lean path too, returns the same verdict. The table holds every form of a verdict."""
        forms = set()
        for text, status, method, witness, evidence in INFINITE:
            claim = mf.parse_claim(text)
            expected = ClaimVerdict(claim, status, method, witness)
            with self.subTest(claim=text):
                result = mf.operations.check_claim(claim)
                self.assertIsNone(result.error)
                self.assertIs(result.outcome, Outcome.VALUE)
                self.assertEqual(result.value, expected)
                self.assertEqual(result.steps[0].outputs, (expected, evidence))
                self.assertEqual(result.request.version, 6)
                self.assertEqual(result.request.arguments, (("claim", claim),))
                self.assertTrue(result.verification)
                self.assertTrue(all(check.status is VERIFIED for check in result.verification))
                report = mf.verify(result)
                self.assertTrue(report.verified, support.statuses(report))
                self.assertTrue(set(support.CLAIMS) <= set(support.statuses(report)), support.statuses(report))
                decoded = self.roundtrip(result)  # Equal, the same text again, and both verify.
                self.assertEqual(decoded.steps[0].outputs, (expected, evidence))
                self.assertEqual(mf.logic.check_claim(claim), expected)
                found = support.lean_value("check_claim", claim=claim)
                self.assertIsNot(found, lean.FALLBACK)
                self.assertEqual(found, expected)
                forms.add((method, status, bool(witness), bool(evidence)))
        self.assertEqual(forms, FORMS)

    def test_the_new_verdicts_render(self):
        """The text of a verdict shows its status, method, witness and the canonical claim: a Rational and a
        RealAlgebraicRoot as the engine renders them elsewhere, in text and in LaTeX."""
        cases = (
            ("forall x in R: x^2 >= x", "refuted by counterexample x = 1/2: forall x in R: x^2 >= x",
             r"\text{refuted by counterexample x = }\frac{1}{2}\text{: forall x in R: x\textasciicircum{}2 >= x}"),
            ("exists x in Q: x^2 = 2.25", "proved by witness x = -3/2: exists x in Q: x^2 = 9 / 4",
             r"\text{proved by witness x = }-\frac{3}{2}\text{: exists x in Q: x\textasciicircum{}2 = 9 / 4}"),
            ("exists x in R: x^2 = 2", "proved by real_cells x = RootOf(t^2 - 2; real_index=0): exists x in R: x^2 = 2",
             r"\text{proved by real\_cells x = }\operatorname{RootOf}_{\mathbb{R}}\left(t^{2} - 2; 0\right)"
             r"\text{: exists x in R: x\textasciicircum{}2 = 2}"),
            ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2",
             "proved by polynomial_identity: forall x, y in R: (x + y)^2 = x^2 + 2 * x * y + y^2", None),
            ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved by integer_cells: forall n in Z: (n - 5) * (n - 6) >= 0",
             r"\text{proved by integer\_cells: forall n in Z: (n - 5) * (n - 6) >= 0}"),
            ("forall n in 0..10^30: n^2 != 49",
             "refuted by integer_cells n = 7: forall n in 0.." + str(10 ** 30) + ": n^2 != 49", None),
        )
        for text, rendered, latex in cases:
            with self.subTest(claim=text):
                verdict = mf.logic.check_claim(mf.parse_claim(text))
                self.assertEqual(mf.render_text(verdict), rendered)
                if latex is not None:
                    self.assertEqual(mf.to_latex(verdict), latex)
                result = mf.operations.check_claim(mf.parse_claim(text))
                self.assertTrue(mf.render_text(result).endswith(": " + rendered))

    def test_a_tampered_document_no_longer_verifies(self):
        """A JSON document whose status, witness, cut, sample or breakpoint was edited (a verdict in the value and in
        the step alike) still loads, since every edit keeps the records' own rules, and fails mf.verify; so does one
        that carries another claim's evidence. Each edit makes a false claim: the edited point does not decide, the
        edited cut is no root, the edited sample leaves a cell without one, the edited breakpoints leave a root
        inside a gap."""
        another = mf.to_data(mf.operations.check_claim(mf.parse_claim("exists x in R: x^2 = 2")))

        def verdict(**fields):
            def change(document):
                for path in VERDICT_PLACES:
                    at(document, path).update(fields)
            return change

        def evidence(edit):
            return lambda document: edit(at(document, EVIDENCE_PLACE))

        def samples(node):
            node["items"][1]["items"][1] = rational_node(-1, 1)  # -3/2 -> -1: no sample in (-sqrt(3), -sqrt(2)).

        def cut(node):
            node["items"][0]["items"][0] = rational_node(2, 1)  # 1 -> 2: no root of x^2 - 2x + 1.

        def breakpoints(node):
            node["items"][0]["items"][0] = integer_node(4)  # (5, 6) -> (4, 6): the gap [5, 5] holds the root 5.

        def other_evidence(document):
            document["data"]["steps"][0]["outputs"][1] = at(another, EVIDENCE_PLACE)

        def no_evidence(document):
            document["data"]["steps"][0]["outputs"][1] = tuple_node([])  # A point verdict carries none.

        def edits(*changes):
            def change(document):
                for each in changes:
                    each(document)
            return change

        empty = tuple_node([])
        cases = (
            ("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "proved",
             verdict(status=text_node("proved"), witness=empty)),
            ("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "a witness of t^2 - 5",
             verdict(witness=tuple_node([pair_node("x", {"type": "real_algebraic_root",
                                                         "integer_coefficients": ["-5", "0", "1"],
                                                         "real_index": "0"})]))),
            ("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "a sample", evidence(samples)),
            ("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "another claim's evidence", other_evidence),
            ("forall x in R: x^2 - 2*x + 1 >= 0", "a cut", evidence(cut)),
            ("forall x in R: x^2 - 2*x + 1 >= 0", "refuted at 1",
             edits(verdict(status=text_node("refuted"), method=text_node("counterexample"),
                           witness=tuple_node([pair_node("x", integer_node(1))])), no_evidence)),
            ("forall n in Z: (n - 5) * (n - 6) >= 0", "a breakpoint", evidence(breakpoints)),
            ("forall n in Z: (n - 5) * (n - 6) >= 0", "refuted at 5",
             edits(verdict(status=text_node("refuted"), method=text_node("counterexample"),
                           witness=tuple_node([pair_node("n", integer_node(5))])), no_evidence)),
            ("forall x in Q: 4*x^2 != 9", "a witness of -5/2", verdict(witness=tuple_node([pair_node(
                "x", rational_node(-5, 2))]))),
            ("forall n in 0..10^30: n^2 != 49", "a witness of 8",
             verdict(witness=tuple_node([pair_node("n", integer_node(8))]))),
            ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2", "refuted at (1, 1)",
             verdict(status=text_node("refuted"), method=text_node("counterexample"),
                     witness=tuple_node([pair_node("x", integer_node(1)), pair_node("y", integer_node(1))]))),
        )
        for text, label, change in cases:
            with self.subTest(claim=text, edit=label):
                result = mf.operations.check_claim(mf.parse_claim(text))
                data = mf.to_data(result)
                untouched = mf.from_data(json.loads(json.dumps(data)))
                self.assertTrue(mf.verify(untouched).verified)  # Copying the document is no harm.
                document = json.loads(json.dumps(data))
                change(document)
                tampered = mf.from_data(document)
                self.assertNotEqual(tampered, result)
                self.assertEqual(tampered.request, result.request)
                self.assertFalse(mf.verify(tampered).verified)

    def test_the_checker_accepts_true_evidence_the_producer_did_not_make(self):
        """Over an infinite domain points have no order: any defined point that decides is a counterexample or a
        witness, any irrational deciding point a real_cells witness. Samples need only lie one in each cell, a
        rational root may stay out of the cuts, and breakpoints need only leave every root outside the gaps. The
        checker accepts each, and refuses what is not true: a point that does not decide, an undefined point, a
        point outside its range, a cut that is no root, samples that miss a cell, a gap that holds a root, and
        values that are not canonical."""
        def args(text):
            return {"claim": mf.parse_claim(text)}

        def made(text, status, method, witness=()):
            return ClaimVerdict(mf.parse_claim(text), status, method, witness)

        squares = "forall x in R: (x^2 - 2) * (x^2 - 3) != 0"
        double = "forall x in R: x^2 - 2*x + 1 >= 0"
        gaps = "forall n in Z: (n - 5) * (n - 6) >= 0"
        two = "exists n in Z: n^2 = 2"
        accepted = (
            (double, made(double, "proved", "real_cells"), ((rational(1),), (rational(-7, 2), rational(100)))),
            (double, made(double, "proved", "real_cells"), ((), (rational(0), rational(2)))),  # 1 stays in H.
            (squares, made(squares, "refuted", "real_cells", (("x", root((-3, 0, 1), 1)),)), ((), FIVE)),
            (squares, made(squares, "refuted", "real_cells", (("x", root((-2, 0, 1), 1)),)), ((), FIVE)),
            (gaps, made(gaps, "proved", "integer_cells"), ((4, 5, 6, 7),)),
            (two, made(two, "refuted", "integer_cells"), ((-2, 2),)),
            (two, made(two, "refuted", "integer_cells"), ((-1, 1),)),
            ("forall x in R: x^2 >= x", made("forall x in R: x^2 >= x", "refuted", "counterexample",
                                              (("x", rational(1, 3)),)), ()),
            ("forall a in R, b in R: (a + b)^2 = a^2 + b^2",
             made("forall a in R, b in R: (a + b)^2 = a^2 + b^2", "refuted", "counterexample",
                  (("a", 2), ("b", rational(-3, 7)))), ()),
            ("forall x in Q: 4*x^2 != 9", made("forall x in Q: 4*x^2 != 9", "refuted", "counterexample",
                                               (("x", rational(3, 2)),)), ()),
            ("forall n in N: is_prime(n^2 + n + 41)", made("forall n in N: is_prime(n^2 + n + 41)", "refuted",
                                                           "counterexample", (("n", 41),)), ()),
            ("forall x in R: x / x = 2", made("forall x in R: x / x = 2", "refuted", "counterexample",
                                              (("x", rational(5, 3)),)), ()),
            ("exists a in Z, b in Z: a * b = 6 and a + b = -5",
             made("exists a in Z, b in Z: a * b = 6 and a + b = -5", "proved", "witness", (("a", -3), ("b", -2))),
             ()),
        )
        for text, value, evidence in accepted:
            with self.subTest(accepted=text, witness=value.witness, evidence=evidence):
                self.assertAccepts("check_claim", args(text), value, evidence)
        rejected = (
            (double, made(double, "proved", "real_cells"), ((rational(2),), (rational(0), rational(3)))),
            (double, made(double, "proved", "real_cells"), ((rational(1),), (rational(0),))),
            (double, made(double, "proved", "real_cells"), ((rational(1),), (rational(2), rational(0)))),
            (double, made(double, "proved", "real_cells"), ((1,), (0, 2))),  # ints, not Rationals.
            (squares, made(squares, "refuted", "real_cells", (("x", root((-5, 0, 1), 0)),)), ((), FIVE)),
            (squares, made(squares, "refuted", "real_cells", (("x", root((-3, 0, 1), 0)),)), ((), THREE)),
            (squares, made(squares, "refuted", "real_cells", (("x", root((-3, 0, 1), 0)),)), ()),
            (gaps, made(gaps, "proved", "integer_cells"), ((4, 6),)),
            (gaps, made(gaps, "proved", "integer_cells"), ((5, 7),)),
            (gaps, made(gaps, "proved", "integer_cells"), ((5,),)),
            (gaps, made(gaps, "proved", "integer_cells"), ((6, 5),)),
            (gaps, made(gaps, "proved", "integer_cells"), ()),
            ("forall x in R: x^2 >= x", made("forall x in R: x^2 >= x", "refuted", "counterexample",
                                              (("x", rational(3, 2)),)), ()),
            ("forall a in R, b in R: (a + b)^2 = a^2 + b^2",
             made("forall a in R, b in R: (a + b)^2 = a^2 + b^2", "refuted", "counterexample", (("a", 1), ("b", 0))),
             ()),
            ("forall x in Q: 4*x^2 != 9", made("forall x in Q: 4*x^2 != 9", "refuted", "counterexample",
                                               (("x", rational(-5, 2)),)), ()),
            ("forall n in 0..10^30: n^2 != 49", made("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells",
                                                     (("n", 8),)), ()),
            ("forall n in 0..10^30: n^2 != 49", made("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells",
                                                     (("n", -7),)), ()),
            ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2 + 1",
             made("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2 + 1", "proved", "polynomial_identity"), ()),
            ("forall x in R: x / x = 2", made("forall x in R: x / x = 2", "refuted", "counterexample", (("x", 0),)),
             ()),
            ("forall n in N: is_prime(n^2 + n + 41)", made("forall n in N: is_prime(n^2 + n + 41)", "refuted",
                                                           "counterexample", (("n", 39),)), ()),
            ("forall n in N: n != 1", made("forall n in N: n != 1", "refuted", "counterexample", (("n", -1),)), ()),
            # Values that the records refuse, forged past them: an integral Rational, a bool and a float.
            ("forall x in Q: x != 2", support.forged(ClaimVerdict, claim=mf.parse_claim("forall x in Q: x != 2"),
                                                     status="refuted", method="counterexample",
                                                     witness=(("x", rational(2)),)), ()),
            ("forall x in R: x != 1", support.forged(ClaimVerdict, claim=mf.parse_claim("forall x in R: x != 1"),
                                                     status="refuted", method="counterexample",
                                                     witness=(("x", True),)), ()),
            ("forall x in R: x^2 >= x", support.forged(ClaimVerdict, claim=mf.parse_claim("forall x in R: x^2 >= x"),
                                                       status="refuted", method="counterexample",
                                                       witness=(("x", 0.5),)), ()),
        )
        for text, value, evidence in rejected:
            with self.subTest(rejected=text, witness=value.witness, evidence=evidence):
                self.assertRejects("check_claim", args(text), value, evidence)

    def test_results_are_the_same_bytes_under_every_hash_seed(self):
        """The JSON text of each Result of the table is the same in fresh processes under two PYTHONHASHSEED values
        and in this one: no set or dict order leaks into a verdict, its evidence or the search."""
        texts = [case[0] for case in INFINITE] + [text for text, _ in UNDECIDED]
        program = ("import sys\nimport mathforge as mf\n"
                   "for text in sys.argv[1:]:\n"
                   "    print(mf.dumps(mf.operations.check_claim(mf.parse_claim(text))))\n")
        here = [mf.dumps(mf.operations.check_claim(mf.parse_claim(text))) for text in texts]
        source = str(Path(mf.__file__).resolve().parents[1])
        for seed in HASH_SEEDS:
            with self.subTest(seed=seed):
                environment = dict(os.environ, PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=seed)
                completed = subprocess.run([sys.executable, "-c", program, *texts], env=environment,
                                           capture_output=True, text=True, timeout=600)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(completed.stdout.splitlines(), here)


if __name__ == "__main__":
    unittest.main()
