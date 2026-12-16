"""The records of the logic family, its module contract, the shared table and cost model of mathforge.trusted.claims,
and the deferral kind "claim".

A record checks its canonical form in __post_init__ and raises InvalidInput for any other shape, as the records of
the other v6 families do; a claim is checked as a whole, without recursion, so that a hand-built tree of any depth is
refused rather than crashing. The cost functions charge before the work and refuse a result that would outgrow
max_integer_bits before it is computed, which these tests time.
"""

from __future__ import annotations

import ast
import dataclasses
from fractions import Fraction
import itertools
from pathlib import Path
import random
import subprocess
import sys
import time
import types
import unittest
from unittest.mock import patch

import mathforge as mf
from mathforge import deferred, registry
from mathforge.algebraic import RealAlgebraicRoot
from mathforge.areas.logic import claims as family
from mathforge.areas.logic.claims import Claim, ClaimBinder, ClaimNode, ClaimScan, ClaimVariable, ClaimVerdict
from mathforge.claims import parse_claim
from mathforge.contracts import OperationRequest
from mathforge.errors import InvalidInput
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.model import Rational
from mathforge.trusted import claims as trusted

from . import generators

try:
    from ...v09 import support
except ImportError:  # python -m unittest discover -s tests: v10 and v09 are then top-level packages.
    from v09 import support  # type: ignore[no-redef]


def N(head, *parts):
    return ClaimNode(head, tuple(parts))


def V(name):
    return ClaimVariable(name)


def B(quantifier, name, domain, low=None, high=None):
    return ClaimBinder(quantifier, name, domain, low, high)


def forall(name, domain, body, low=None, high=None):
    return N("forall", B("forall", name, domain, low, high), body)


def exists(name, domain, body, low=None, high=None):
    return N("exists", B("exists", name, domain, low, high), body)


TRUE, FALSE = N("true"), N("false")
SOURCE = Path(family.__file__)
TRUSTED_SOURCE = Path(trusted.__file__)


class RecordShapeTests(unittest.TestCase):
    FIELDS = {Claim: ("body",), ClaimNode: ("head", "parts"), ClaimVariable: ("name",),
              ClaimBinder: ("quantifier", "name", "domain", "low", "high"),
              ClaimVerdict: ("claim", "status", "method", "witness"),
              ClaimScan: ("claim", "points", "holding", "failing", "first_holding", "first_failing")}

    def test_types_tags_and_fields(self):
        self.assertEqual(family.TYPES, {"claim": Claim, "claim_node": ClaimNode, "claim_variable": ClaimVariable,
                                        "claim_binder": ClaimBinder, "claim_verdict": ClaimVerdict,
                                        "claim_scan": ClaimScan})
        for cls, names in self.FIELDS.items():
            with self.subTest(cls.__name__):
                self.assertTrue(dataclasses.is_dataclass(cls))
                self.assertTrue(cls.__dataclass_params__.frozen)
                self.assertEqual(tuple(field.name for field in dataclasses.fields(cls)), names)
                self.assertEqual(cls.__module__, "mathforge.areas.logic.claims")

    def test_records_have_no_computing_methods(self):
        for cls in self.FIELDS:
            own = [name for name, value in vars(cls).items()
                   if callable(value) and not (name.startswith("__") and name.endswith("__"))]
            self.assertEqual(own, [], cls.__name__)

    def test_records_are_frozen(self):
        node = N("true")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            node.head = "false"  # type: ignore[misc]


class ClaimNodeTests(unittest.TestCase):
    def test_valid_nodes(self):
        for node in (N("add", 1, 2), N("true"), N("min", 1, 2, 3), N("gcd", 4, 6, 8, 10), N("neg", V("x")),
                     N("congruent", 1, 2, 3), N("not", TRUE), N("eq", N("div", 1, 4), 0),
                     forall("n", "range", TRUE, 1, 5), exists("x", "R", N("gt", V("x"), 0)),
                     N("pow", -2, -1), N("is_integer", N("div", 1, 2))):
            with self.subTest(node.head):
                self.assertEqual(node, ClaimNode(node.head, node.parts))

    def test_bad_nodes(self):
        binder = B("forall", "n", "range", 1, 2)
        cases = {
            "unknown head": lambda: N("sin", 1),
            "head not a str": lambda: ClaimNode(1, (1,)),  # type: ignore[arg-type]
            "parts a list": lambda: ClaimNode("add", [1, 2]),  # type: ignore[arg-type]
            "float part": lambda: N("add", 1.0, 2),
            "bool part": lambda: N("add", True, 2),
            "str part": lambda: N("add", "1", 2),
            "None part": lambda: N("add", None, 2),
            "Rational part": lambda: N("add", mf.Rational(1, 2), 2),
            "one operand for add": lambda: N("add", 1),
            "three operands for add": lambda: N("add", 1, 2, 3),
            "one operand for min": lambda: N("min", 1),
            "one operand for gcd": lambda: N("gcd", 1),
            "an operand for true": lambda: N("true", 1),
            "two operands for not": lambda: N("not", TRUE, TRUE),
            "two operands for congruent": lambda: N("congruent", 1, 2),
            "a formula under add": lambda: N("add", TRUE, 1),
            "a term under and": lambda: N("and", 1, TRUE),
            "a variable under not": lambda: N("not", V("x")),
            "a formula under eq": lambda: N("eq", TRUE, 1),
            "a formula under is_prime": lambda: N("is_prime", TRUE),
            "neg of a literal": lambda: N("neg", 3),
            "neg of a negative literal": lambda: N("neg", -3),
            "neg of zero": lambda: N("neg", 0),
            "quantifier parts swapped": lambda: N("forall", TRUE, binder),
            "quantifier of another kind": lambda: N("exists", binder, TRUE),
            "quantifier with a term body": lambda: N("forall", binder, 1),
            "quantifier with three parts": lambda: N("forall", binder, TRUE, TRUE),
            "binder outside a quantifier": lambda: N("add", binder, 1),
            "binder under and": lambda: N("and", binder, TRUE),
            "a Claim as a part": lambda: N("not", Claim(TRUE)),
        }
        for label, build in cases.items():
            with self.subTest(label):
                with self.assertRaises(InvalidInput):
                    build()


class ClaimVariableAndBinderTests(unittest.TestCase):
    def test_variable_names(self):
        for name in ("x", "N", "Q", "alpha_1", "x_y_z", "t1"):
            self.assertEqual(V(name).name, name)
        for name in ("", "1x", "x-y", "x y", "_x", "é", "and", "gcd", "forall", "true", "mod", "in", "divides",
                     "is_prime", "congruent", "binomial", 1, None, b"x"):
            with self.subTest(name=name):
                with self.assertRaises(InvalidInput):
                    ClaimVariable(name)  # type: ignore[arg-type]

    def test_binders(self):
        for binder in (B("forall", "n", "range", 1, 5), B("exists", "x", "R"), B("forall", "n", "range", 5, 1),
                       B("exists", "N", "N"), B("forall", "k", "range", -(10 ** 1024 - 1), 10 ** 1024 - 1)):
            self.assertEqual(binder, ClaimBinder(binder.quantifier, binder.name, binder.domain, binder.low,
                                                 binder.high))
        cases = {
            "unknown quantifier": lambda: B("all", "n", "Z"),
            "quantifier None": lambda: B(None, "n", "Z"),
            "reserved name": lambda: B("forall", "not", "Z"),
            "name not a str": lambda: B("forall", 1, "Z"),
            "unknown domain": lambda: B("forall", "n", "C"),
            "range without bounds": lambda: B("forall", "n", "range"),
            "range with one bound": lambda: B("forall", "n", "range", 1, None),
            "range with a bool bound": lambda: B("forall", "n", "range", True, 3),
            "range with a float bound": lambda: B("forall", "n", "range", 1, 3.0),
            "range with a Rational bound": lambda: B("forall", "n", "range", mf.Rational(1), 3),
            "N with bounds": lambda: B("forall", "n", "N", 1, 3),
            "R with a bound": lambda: B("forall", "n", "R", None, 3),
            "a bound of 1,025 digits": lambda: B("forall", "n", "range", 0, 10 ** 1024),
            "a negative bound of 1,025 digits": lambda: B("forall", "n", "range", -(10 ** 1024), 0),
        }
        for label, build in cases.items():
            with self.subTest(label):
                with self.assertRaises(InvalidInput):
                    build()


class ClaimTests(unittest.TestCase):
    def test_valid_claims(self):
        x = V("x")
        for body in (TRUE, forall("x", "Z", N("eq", x, x)), N("and", forall("x", "N", N("ge", x, 0)),
                                                                 exists("x", "range", N("eq", x, 1), 0, 3))):
            self.assertEqual(Claim(body).body, body)

    def test_the_body_is_a_formula(self):
        for body in (1, V("x"), N("add", 1, 2), None, B("forall", "n", "Z"), "true", (TRUE,)):
            with self.subTest(body=body):
                with self.assertRaises(InvalidInput):
                    Claim(body)  # type: ignore[arg-type]

    def test_every_variable_is_bound(self):
        x = V("x")
        for body in (N("eq", x, 1), N("and", forall("x", "Z", N("eq", x, 1)), N("eq", x, 2)),
                     forall("y", "Z", N("eq", x, V("y")))):
            with self.assertRaises(InvalidInput):
                Claim(body)

    def test_no_binder_shadows_another(self):
        x = V("x")
        with self.assertRaises(InvalidInput):
            Claim(forall("x", "Z", forall("x", "N", N("eq", x, x))))
        with self.assertRaises(InvalidInput):
            Claim(forall("x", "Z", N("and", TRUE, exists("x", "range", N("eq", x, 1), 1, 2))))
        Claim(N("and", forall("x", "Z", N("eq", x, x)), exists("x", "N", N("eq", x, x))))  # siblings may share

    def test_the_static_type_rule(self):
        x = V("x")
        for domain in ("Q", "R"):
            for body in (N("is_even", x), N("eq", N("mod", x, 2), 0), N("divides", 2, N("add", N("floor", x), 1)),
                         N("congruent", 1, 2, x), N("eq", N("factorial", N("abs", x)), 1)):
                with self.subTest(domain=domain, head=body.head):
                    with self.assertRaises(InvalidInput) as caught:
                        Claim(forall("x", domain, body))
                    self.assertIn("x", str(caught.exception))
                    self.assertIn(domain, str(caught.exception))
                    self.assertIn("Z or N", str(caught.exception))
        for domain in ("N", "Z"):
            Claim(forall("x", domain, N("is_even", x)))
        Claim(forall("x", "range", N("eq", N("mod", x, 2), 0), 1, 9))
        Claim(forall("x", "R", N("le", N("floor", x), x)))

    def test_a_hand_built_tree_of_any_depth_is_refused_without_recursion(self):
        node = TRUE
        for _ in range(10_000):
            node = N("not", node)
        started = time.perf_counter()
        with self.assertRaises(InvalidInput):
            Claim(node)
        self.assertLess(time.perf_counter() - started, 1.0)
        term = 1
        for _ in range(10_000):
            term = N("neg", N("abs", term)) if type(term) is not int else N("abs", term)
        with self.assertRaises(InvalidInput):
            Claim(N("eq", term, 0))

    def test_depth_limit(self):
        node = TRUE
        for _ in range(31):
            node = N("not", node)
        Claim(node)  # depth 32
        with self.assertRaises(InvalidInput):
            Claim(N("not", node))
        inner = exists("m", "range", TRUE, 1, 2)  # the binder is a leaf one level below exists, beside true
        for _ in range(30):
            inner = N("not", inner)
        Claim(inner)  # 30 nots, exists, then its binder and true: 32 levels
        with self.assertRaises(InvalidInput):
            Claim(N("not", inner))

    def test_node_limit_counts_every_use_of_a_shared_subtree(self):
        term = 1
        for _ in range(40):
            term = N("add", term, term)  # 2**41 - 1 nodes in 41 objects
        started = time.perf_counter()
        with self.assertRaises(InvalidInput):
            Claim(N("eq", term, 0))
        self.assertLess(time.perf_counter() - started, 1.0)
        Claim(N("eq", N("min", *([1] * 4093)), 1))  # 4,096 nodes
        with self.assertRaises(InvalidInput):
            Claim(N("eq", N("min", *([1] * 4094)), 1))

    def test_binder_limit(self):
        body = TRUE
        for index in range(16):
            body = forall(f"a{index}", "range", body, 1, 2)
        Claim(body)
        with self.assertRaises(InvalidInput):
            Claim(forall("a16", "range", body, 1, 2))

    def test_integer_leaves(self):
        Claim(N("eq", 10 ** 1024 - 1, -(10 ** 1024 - 1)))
        for value in (10 ** 1024, -(10 ** 1024)):
            with self.assertRaises(InvalidInput):
                Claim(N("eq", value, 0))

    def test_a_claim_whose_canonical_text_is_too_long_is_refused(self):
        names = [f"n{i:02d}" + "x" * 997 for i in range(15)]
        term = V(names[0])
        for name in names[1:]:
            term = N("add", term, V(name))
        body = N("eq", term, 0)
        for name in reversed(names):
            body = forall(name, "R", body)
        with self.assertRaises(InvalidInput):
            Claim(body)
        short = N("eq", V(names[0]), 0)
        Claim(forall(names[0], "R", short))

    def test_a_tree_changed_after_its_construction_is_checked_again(self):
        inner = N("eq", 1, 1)
        body = N("not", inner)
        object.__setattr__(inner, "head", "sin")
        with self.assertRaises(InvalidInput):
            Claim(body)
        inner = N("eq", 1, 1)
        object.__setattr__(inner, "parts", (1, True))
        with self.assertRaises(InvalidInput):
            Claim(N("not", inner))
        forged = object.__new__(ClaimNode)
        object.__setattr__(forged, "head", "neg")
        object.__setattr__(forged, "parts", (3,))
        holder = N("eq", 1, 1)
        object.__setattr__(holder, "parts", (forged, 1))
        with self.assertRaises(InvalidInput):
            Claim(holder)

    def test_records_forged_without_their_fields_are_invalid_input(self):
        """A record made by object.__new__ has none of its fields; every check reads them as missing and refuses the
        record as InvalidInput, never as AttributeError."""
        def bare(cls, **fields):
            record = object.__new__(cls)
            for name, value in fields.items():
                object.__setattr__(record, name, value)
            return record

        def quantified(binder):
            return bare(ClaimNode, head="forall", parts=(binder, TRUE))

        n = V("n")
        builds = {
            "a bare body": lambda: Claim(bare(ClaimNode)),
            "a bare part": lambda: ClaimNode("is_even", (bare(ClaimNode),)),
            "a bare part of a claim": lambda: Claim(bare(ClaimNode, head="not", parts=(bare(ClaimNode),))),
            "a node without parts": lambda: Claim(bare(ClaimNode, head="not")),
            "a bare variable": lambda: Claim(forall("n", "Z", bare(ClaimNode, head="is_even",
                                                                    parts=(bare(ClaimVariable),)))),
            "a bare binder": lambda: Claim(quantified(bare(ClaimBinder))),
            "a binder without a name": lambda: Claim(quantified(bare(ClaimBinder, quantifier="forall", domain="Z"))),
            "a range binder without high": lambda: Claim(quantified(bare(ClaimBinder, quantifier="forall", name="n",
                                                                         domain="range", low=1))),
            "a quantifier node in a bare claim's place": lambda: ClaimNode("forall", (bare(ClaimBinder), TRUE)),
            "a verdict on a bare claim": lambda: ClaimVerdict(bare(Claim), "proved", "evaluation", ()),
            "a scan of a bare claim": lambda: ClaimScan(bare(Claim), 1, 1, 0, (), ()),
            "a verdict whose head binder is bare": lambda: ClaimVerdict(
                bare(Claim, body=quantified(bare(ClaimBinder))), "proved", "exhaustion", ()),
            "a scan whose head binder lacks high": lambda: ClaimScan(
                bare(Claim, body=quantified(bare(ClaimBinder, quantifier="forall", name="n", domain="range", low=1))),
                1, 1, 0, (), ()),
            "the text of a bare claim": lambda: __import__("mathforge.claims", fromlist=["claim_text"]).claim_text(
                bare(Claim)),
        }
        for label, build in builds.items():
            with self.subTest(label):
                with self.assertRaises(InvalidInput):
                    build()
        # A binder over Z forged without low and high reads the class defaults, None: it is the binder it imitates.
        twin = bare(ClaimBinder, quantifier="forall", name="n", domain="Z")
        self.assertEqual(Claim(forall("n", "Z", N("is_even", n))), Claim(bare(ClaimNode, head="forall",
                                                                              parts=(twin, N("is_even", n)))))

    def test_parsed_claims_are_claims(self):
        claim = parse_claim("forall n in 1..3: n > 0")
        self.assertIs(type(claim), Claim)
        self.assertEqual(claim, Claim(forall("n", "range", N("gt", V("n"), 0), 1, 3)))

    def test_the_semantics_states_the_rule_of_infinite_domains(self):
        """The normative semantics, the docstring of mathforge.claims, states the rule of a head block with a binder
        over N, Z, Q or R (Kleene's strong three-valued logic, no order of points) with its four examples."""
        import mathforge.claims as language
        text = " ".join(language.__doc__.split())
        for phrase in ("Kleene's strong three-valued logic", "forall x in R: x / x = 1", "exists x in R: x / x = 2",
                       "forall x in R: x / x = 2", "forall n in 0..10: n / n = 2", "no order"):
            self.assertIn(phrase, text)


def scan_claim(text):
    return parse_claim(text)


class ClaimVerdictTests(unittest.TestCase):
    def test_valid_verdicts(self):
        closed = parse_claim("1 + 1 = 2")
        every = parse_claim("forall n in 1..10: n > 0")
        some = parse_claim("exists a in 1..5, b in 1..5: a^2 + b^2 = 25")
        for verdict in (ClaimVerdict(closed, "proved", "evaluation", ()),
                        ClaimVerdict(parse_claim("1 = 2"), "refuted", "evaluation", ()),
                        ClaimVerdict(every, "proved", "exhaustion", ()),
                        ClaimVerdict(every, "refuted", "counterexample", (("n", 3),)),
                        ClaimVerdict(some, "proved", "witness", (("a", 3), ("b", 4))),
                        ClaimVerdict(some, "refuted", "exhaustion", ()),
                        ClaimVerdict(parse_claim("true and (forall n in 1..2: n > 0)"), "proved", "evaluation", ())):
            self.assertEqual(verdict, ClaimVerdict(verdict.claim, verdict.status, verdict.method, verdict.witness))

    def test_bad_verdicts(self):
        closed = parse_claim("1 + 1 = 2")
        every = parse_claim("forall n in 1..10: n > 0")
        pair = parse_claim("forall a in 1..3, b in 1..3: a = b")
        some = parse_claim("exists n in 1..10: n > 5")
        cases = {
            "a node for the claim": lambda: ClaimVerdict(closed.body, "proved", "evaluation", ()),
            "text for the claim": lambda: ClaimVerdict("1 + 1 = 2", "proved", "evaluation", ()),
            "unknown status": lambda: ClaimVerdict(closed, "unknown", "evaluation", ()),
            "unknown method": lambda: ClaimVerdict(closed, "proved", "guess", ()),
            "evaluation of a quantified claim": lambda: ClaimVerdict(every, "proved", "evaluation", ()),
            "exhaustion of a closed claim": lambda: ClaimVerdict(closed, "proved", "exhaustion", ()),
            "exhaustion refuting forall": lambda: ClaimVerdict(every, "refuted", "exhaustion", ()),
            "exhaustion proving exists": lambda: ClaimVerdict(some, "proved", "exhaustion", ()),
            "evaluation with a witness": lambda: ClaimVerdict(closed, "proved", "evaluation", (("n", 1),)),
            "exhaustion with a witness": lambda: ClaimVerdict(every, "proved", "exhaustion", (("n", 1),)),
            "counterexample proving": lambda: ClaimVerdict(every, "proved", "counterexample", (("n", 3),)),
            "counterexample of exists": lambda: ClaimVerdict(some, "refuted", "counterexample", (("n", 3),)),
            "witness refuting": lambda: ClaimVerdict(some, "refuted", "witness", (("n", 6),)),
            "witness of forall": lambda: ClaimVerdict(every, "proved", "witness", (("n", 6),)),
            "counterexample without a point": lambda: ClaimVerdict(every, "refuted", "counterexample", ()),
            "a list of pairs": lambda: ClaimVerdict(every, "refuted", "counterexample", [("n", 3)]),
            "a list pair": lambda: ClaimVerdict(every, "refuted", "counterexample", (["n", 3],)),
            "a bool value": lambda: ClaimVerdict(every, "refuted", "counterexample", (("n", True),)),
            "a float value": lambda: ClaimVerdict(every, "refuted", "counterexample", (("n", 3.0),)),
            "a str value": lambda: ClaimVerdict(every, "refuted", "counterexample", (("n", "3"),)),
            "a Rational value": lambda: ClaimVerdict(every, "refuted", "counterexample", (("n", mf.Rational(3)),)),
            "another name": lambda: ClaimVerdict(every, "refuted", "counterexample", (("m", 3),)),
            "a missing name": lambda: ClaimVerdict(pair, "refuted", "counterexample", (("a", 1),)),
            "names out of order": lambda: ClaimVerdict(pair, "refuted", "counterexample", (("b", 2), ("a", 1))),
            "an extra name": lambda: ClaimVerdict(every, "refuted", "counterexample", (("n", 3), ("m", 1))),
            "a triple": lambda: ClaimVerdict(every, "refuted", "counterexample", (("n", 3, 4),)),
            "a status of another type": lambda: ClaimVerdict(closed, True, "evaluation", ()),
        }
        for label, build in cases.items():
            with self.subTest(label):
                with self.assertRaises(InvalidInput):
                    build()


SQRT2, MINUS_SQRT2 = RealAlgebraicRoot((-2, 0, 1), 1), RealAlgebraicRoot((-2, 0, 1), 0)
CUBE_ROOT2 = RealAlgebraicRoot((-2, 0, 0, 1), 0)
HALF = Rational(1, 2)

# One table row of the methods: valid verdicts, (claim text, status, method, witness), and invalid ones by label.
VALID_VERDICTS = {
    "evaluation and exhaustion": (
        ("1 + 1 = 2", "proved", "evaluation", ()),
        ("forall n in 1..10: n > 0", "proved", "exhaustion", ()),
        ("exists n in 1..10: n > 10", "refuted", "exhaustion", ()),
        # The record checks the form alone: an exhaustion of an infinite domain is the checker's to reject.
        ("forall x in Z: x = x", "proved", "exhaustion", ()),
    ),
    "counterexample": (
        ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", Rational(3, 2)),)),
        ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", Rational(-3, 2)),)),
        ("forall x in R: x^2 >= 1", "refuted", "counterexample", (("x", 0),)),
        ("forall n in Z: (2*n - 1) * (2*n - 3) > 0", "refuted", "counterexample", (("n", 1),)),
        ("forall n in N: n >= 1", "refuted", "counterexample", (("n", 0),)),
        # Membership is the checker's business: the record takes an int for a binder over N, also a negative one.
        ("forall n in N: n >= 1", "refuted", "counterexample", (("n", -1),)),
        ("forall n in 1..3, x in R: n * x != 1", "refuted", "counterexample", (("n", 2), ("x", HALF))),
        ("forall n in 0..10^30: n < 5", "refuted", "counterexample", (("n", 5),)),
    ),
    "witness": (
        ("exists x in Q: 3*x + 1 = 0", "proved", "witness", (("x", Rational(-1, 3)),)),
        ("exists x in R: x^2 = 4", "proved", "witness", (("x", -2),)),
        ("exists n in N: n^2 = 49", "proved", "witness", (("n", 7),)),
        ("exists a in Z, x in Q: a * x = 1/2", "proved", "witness", (("a", 1), ("x", HALF))),
        ("exists x in R: x^3 = 10^40", "proved", "witness", (("x", Rational(10 ** 40 + 1, 10 ** 26)),)),
    ),
    "polynomial_identity": (
        ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2", "proved", "polynomial_identity", ()),
        ("exists x in Q: (x - 1) * (x + 1) != x^2 - 1", "refuted", "polynomial_identity", ()),
        ("forall n in 1..10^30: (n + 1)^2 = n^2 + 2*n + 1", "proved", "polynomial_identity", ()),
        ("forall n in Z, x in R: n * x = x * n", "proved", "polynomial_identity", ()),
    ),
    "real_cells": (
        ("forall x in R: x^2 - 2*x + 1 >= 0", "proved", "real_cells", ()),
        ("forall x in Q: x^2 != 2", "proved", "real_cells", ()),
        ("exists x in Q: x^2 = 2", "refuted", "real_cells", ()),
        ("exists x in R: x^2 = 2", "proved", "real_cells", (("x", SQRT2),)),
        ("forall x in R: x^2 != 2", "refuted", "real_cells", (("x", MINUS_SQRT2),)),
        ("exists x in R: x^3 = 2 and x > 1", "proved", "real_cells", (("x", CUBE_ROOT2),)),
    ),
    "integer_cells": (
        ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", "integer_cells", ()),
        ("exists n in N: 2*n = 7", "refuted", "integer_cells", ()),
        ("forall n in 0..10^30: n^2 >= n", "proved", "integer_cells", ()),
        ("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells", (("n", 7),)),
        ("exists n in -10^30..10^30: is_even(n) and n^2 = 16", "proved", "integer_cells", (("n", 4),)),
    ),
}


def built(text, status, method, witness):
    return ClaimVerdict(parse_claim(text), status, method, witness)


def _bare(cls, fields):
    """An instance made with object.__new__ and the given fields set without its constructor."""
    record = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(record, name, value)
    return record


def forged_root(coefficients, index):
    return _bare(RealAlgebraicRoot, {"integer_coefficients": coefficients, "real_index": index})


INVALID_VERDICTS = {
    "evaluation and exhaustion": {
        "evaluation of a quantified claim": ("forall x in R: x = x", "proved", "evaluation", ()),
        "exhaustion refuting forall": ("forall x in Z: x = x", "refuted", "exhaustion", ()),
        "exhaustion with a witness": ("forall x in Z: x = x", "proved", "exhaustion", (("x", 1),)),
    },
    "counterexample": {
        "a counterexample proving forall": ("forall x in Q: 4*x^2 != 9", "proved", "counterexample",
                                            (("x", Rational(3, 2)),)),
        "a counterexample of exists": ("exists x in Q: 3*x + 1 = 0", "refuted", "counterexample",
                                       (("x", Rational(-1, 3)),)),
        "a Rational for a binder over Z": ("forall n in Z: n != 1", "refuted", "counterexample", (("n", HALF),)),
        "a Rational for a binder over N": ("forall n in N: n != 1", "refuted", "counterexample", (("n", HALF),)),
        "a Rational for a range binder": ("forall n in 0..10^30: n != 1", "refuted", "counterexample",
                                          (("n", HALF),)),
        "a Rational of denominator 1": ("forall x in Q: x != 3", "refuted", "counterexample", (("x", Rational(3)),)),
        "a Rational equal to an integer": ("forall x in R: x != 3", "refuted", "counterexample",
                                           (("x", Rational(6, 2)),)),
        "a bool": ("forall x in Q: x != 1", "refuted", "counterexample", (("x", True),)),
        "a float": ("forall x in R: x != 1.5", "refuted", "counterexample", (("x", 1.5),)),
        "a str": ("forall x in R: x != 1.5", "refuted", "counterexample", (("x", "3/2"),)),
        "a Fraction": ("forall x in R: x != 1.5", "refuted", "counterexample", (("x", Fraction(3, 2)),)),
        "a RealAlgebraicRoot": ("forall x in R: x^2 != 2", "refuted", "counterexample", (("x", SQRT2),)),
        "a forged Rational not in lowest terms": ("forall x in R: x != 1.5", "refuted", "counterexample",
                                                  (("x", _bare(Rational, {"numerator": 6, "denominator": 4})),)),
        "a forged Rational with a negative denominator": (
            "forall x in R: x != -1.5", "refuted", "counterexample",
            (("x", _bare(Rational, {"numerator": 3, "denominator": -2})),)),
        "a forged Rational with a bool numerator": ("forall x in R: x != 1.5", "refuted", "counterexample",
                                                    (("x", _bare(Rational, {"numerator": True, "denominator": 2})),)),
        "a forged Rational without its fields": ("forall x in R: x != 1.5", "refuted", "counterexample",
                                                 (("x", _bare(Rational, {})),)),
        "no point": ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", ()),
        "a binder left out": ("forall n in 1..3, x in R: n * x != 1", "refuted", "counterexample", (("n", 2),)),
    },
    "witness": {
        "a witness refuting": ("exists x in Q: 3*x + 1 = 0", "refuted", "witness", (("x", Rational(-1, 3)),)),
        "a witness of forall": ("forall x in Q: 3*x + 1 = 0", "proved", "witness", (("x", Rational(-1, 3)),)),
        "a Rational for a binder over N": ("exists n in N: 2*n = 7", "proved", "witness", (("n", Rational(7, 2)),)),
        "a Rational of denominator 1": ("exists x in Q: x = 2", "proved", "witness", (("x", Rational(4, 2)),)),
        "a bool": ("exists x in R: x = 1", "proved", "witness", (("x", True),)),
        "a RealAlgebraicRoot": ("exists x in R: x^2 = 2", "proved", "witness", (("x", SQRT2),)),
        "another name": ("exists x in Q: 2*x = 1", "proved", "witness", (("y", HALF),)),
    },
    "polynomial_identity": {
        "refuting forall": ("forall x, y in R: (x + y)^2 = x^2 + y^2", "refuted", "polynomial_identity", ()),
        "proving exists": ("exists x in Q: x^2 != x", "proved", "polynomial_identity", ()),
        "a closed claim": ("(1 + 1)^2 = 4", "proved", "polynomial_identity", ()),
        "a witness": ("forall x, y in R: x * y = y * x", "proved", "polynomial_identity", (("x", 1), ("y", 2))),
        "a point refuting forall": ("forall x in R: x^2 = x", "refuted", "polynomial_identity", (("x", 2),)),
    },
    "real_cells": {
        "two binders": ("forall x, y in R: x^2 + y^2 >= 0", "proved", "real_cells", ()),
        "a binder over Z": ("forall n in Z: n^2 >= 0", "proved", "real_cells", ()),
        "a binder over N": ("forall n in N: n >= 0", "proved", "real_cells", ()),
        "a range binder": ("forall n in 1..5: n > 0", "proved", "real_cells", ()),
        "a closed claim": ("1 < 2", "proved", "real_cells", ()),
        "a RealAlgebraicRoot over Q": ("forall x in Q: x^3 != 2", "refuted", "real_cells", (("x", CUBE_ROOT2),)),
        "a refutation of forall without a point": ("forall x in R: x^2 != 2", "refuted", "real_cells", ()),
        "a proof of exists without a point": ("exists x in R: x^2 = 2", "proved", "real_cells", ()),
        "a proof of forall with a point": ("forall x in R: x^2 + 1 > 0", "proved", "real_cells", (("x", SQRT2),)),
        "a refutation of exists with a point": ("exists x in R: x^2 = -1", "refuted", "real_cells",
                                                (("x", SQRT2),)),
        "a Rational point": ("exists x in R: 2*x = 1", "proved", "real_cells", (("x", HALF),)),
        "an int point": ("exists x in R: x = 1", "proved", "real_cells", (("x", 1),)),
        "a rational root of degree 1": ("exists x in R: 2*x = 1", "proved", "real_cells",
                                        (("x", RealAlgebraicRoot((-1, 2), 0)),)),
        "another name": ("exists x in R: x^2 = 2", "proved", "real_cells", (("y", SQRT2),)),
        "two points": ("exists x in R: x^2 = 2", "proved", "real_cells", (("x", SQRT2), ("x", SQRT2))),
        "a forged root with a bool coefficient": ("exists x in R: x^2 = 2", "proved", "real_cells",
                                                  (("x", forged_root((-2, 0, True), 1)),)),
        "a forged root with a negative leading coefficient": ("exists x in R: x^2 = 2", "proved", "real_cells",
                                                              (("x", forged_root((2, 0, -1), 1)),)),
        "a forged root with a list of coefficients": ("exists x in R: x^2 = 2", "proved", "real_cells",
                                                      (("x", forged_root([-2, 0, 1], 1)),)),
        "a forged root with a negative index": ("exists x in R: x^2 = 2", "proved", "real_cells",
                                                (("x", forged_root((-2, 0, 1), -1)),)),
        "a forged root with a bool index": ("exists x in R: x^2 = 2", "proved", "real_cells",
                                            (("x", forged_root((-2, 0, 1), True)),)),
        "a forged root without its fields": ("exists x in R: x^2 = 2", "proved", "real_cells",
                                             (("x", _bare(RealAlgebraicRoot, {})),)),
    },
    "integer_cells": {
        "a point over Z": ("forall n in Z: n^2 != 49", "refuted", "integer_cells", (("n", 7),)),
        "a point over N": ("exists n in N: n^2 = 49", "proved", "integer_cells", (("n", 7),)),
        "a range refuted without a point": ("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells", ()),
        "a binder over R": ("forall x in R: x^2 >= 0", "proved", "integer_cells", ()),
        "a binder over Q": ("exists x in Q: x^2 = 2", "refuted", "integer_cells", ()),
        "two binders": ("forall a, b in Z: a^2 + b^2 >= 0", "proved", "integer_cells", ()),
        "a closed claim": ("1 < 2", "proved", "integer_cells", ()),
        "a proof of forall with a point": ("forall n in 0..10^30: n >= 0", "proved", "integer_cells", (("n", 1),)),
        "a Rational point": ("exists n in 0..10^30: 2*n = 7", "proved", "integer_cells", (("n", Rational(7, 2)),)),
        "a bool point": ("exists n in 0..10^30: n = 1", "proved", "integer_cells", (("n", True),)),
        "a RealAlgebraicRoot point": ("exists n in 0..10^30: n^2 = 2", "proved", "integer_cells",
                                      (("n", SQRT2),)),
        "another name": ("exists n in 0..10^30: n = 1", "proved", "integer_cells", (("m", 1),)),
    },
}


class MethodTableTests(unittest.TestCase):
    """ClaimVerdict accepts exactly the combinations of the method table: the method, the quantifier of the head
    block and the status, the shape of the head block and the form of the witness. Whether a value lies in its
    domain and whether the witness decides the claim is the checker's business."""

    def test_the_methods_in_order(self):
        self.assertEqual(family.METHODS, ("evaluation", "exhaustion", "counterexample", "witness",
                                          "polynomial_identity", "real_cells", "integer_cells"))

    def test_every_row_has_valid_and_invalid_verdicts(self):
        self.assertEqual(set(VALID_VERDICTS), set(INVALID_VERDICTS))
        for row in VALID_VERDICTS:
            self.assertGreaterEqual(len(INVALID_VERDICTS[row]), 3, row)
        methods = {entry[2] for rows in VALID_VERDICTS.values() for entry in rows}
        self.assertEqual(methods, set(family.METHODS))

    def test_valid_verdicts(self):
        for row, entries in VALID_VERDICTS.items():
            for text, status, method, witness in entries:
                with self.subTest(row, text=text, witness=witness):
                    value = built(text, status, method, witness)
                    self.assertEqual((value.status, value.method, value.witness), (status, method, witness))
                    self.assertEqual(value, ClaimVerdict(value.claim, status, method, witness))

    def test_invalid_verdicts(self):
        for row, cases in INVALID_VERDICTS.items():
            for label, (text, status, method, witness) in cases.items():
                with self.subTest(row, label=label):
                    with self.assertRaises(InvalidInput):
                        built(text, status, method, witness)

    def test_the_message_says_what_the_method_requires(self):
        expected = {
            "polynomial_identity": ("forall x in R: x^2 = x", "refuted", ("proves a forall head block",
                                                                         "refutes an exists head block")),
            "real_cells": ("forall n in Z: n^2 >= 0", "proved", ("one binder over R or Q", "RealAlgebraicRoot")),
            "integer_cells": ("forall x in R: x >= 0", "proved", ("one binder over Z, N or a range",)),
            "counterexample": ("exists x in R: x = 1", "refuted", ("refutes a forall head block",)),
            "witness": ("forall x in R: x = 1", "proved", ("proves an exists head block",)),
        }
        for method, (text, status, phrases) in expected.items():
            with self.subTest(method):
                with self.assertRaises(InvalidInput) as caught:
                    built(text, status, method, (("x", 1),) if method in ("counterexample", "witness") else ())
                message = str(caught.exception)
                self.assertIn(method, message)
                for phrase in phrases:
                    self.assertIn(phrase, message)
        with self.assertRaises(InvalidInput) as caught:
            built("forall x in Q: x != 3", "refuted", "counterexample", (("x", Rational(3)),))
        self.assertIn("denominator", str(caught.exception))
        with self.assertRaises(InvalidInput) as caught:
            built("forall n in Z: n != 1", "refuted", "counterexample", (("n", HALF),))
        self.assertIn("Z", str(caught.exception))

    def test_valid_verdicts_round_trip_through_json(self):
        for row, entries in VALID_VERDICTS.items():
            for text, status, method, witness in entries:
                with self.subTest(row, text=text, witness=witness):
                    value = built(text, status, method, witness)
                    self.assertEqual(mf.loads(mf.dumps(value)), value)
                    self.assertEqual(mf.from_data(mf.to_data(value)), value)

    def test_results_with_the_evidence_of_the_cell_methods_round_trip(self):
        """A Result built by hand around a verdict and its evidence, in the forms of the cell methods ((cuts,
        samples) of Rationals for real_cells, (breakpoints,) of ints for integer_cells without a point), comes back
        from its JSON text equal and encodes to the same text."""
        cases = (
            (built("forall x in R: (2*x - 1)^2 >= 0", "proved", "real_cells", ()),
             ((HALF,), (Rational(0), Rational(1)))),
            (built("exists x in R: x^2 = 2", "proved", "real_cells", (("x", SQRT2),)),
             ((), (Rational(-2), Rational(0), Rational(2)))),
            (built("exists x in Q: x^2 = 2", "refuted", "real_cells", ()),
             ((), (Rational(-2), Rational(0), Rational(2)))),
            (built("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", "integer_cells", ()), ((5, 6),)),
            (built("exists n in N: 2*n = 7", "refuted", "integer_cells", ()), ((3, 4),)),
            (built("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells", (("n", 7),)), ()),
            (built("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", Rational(3, 2)),)), ()),
            (built("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2", "proved", "polynomial_identity", ()), ()),
        )
        base = mf.operations.check_claim(parse_claim("forall n in 1..3: n > 0"))
        for value, evidence in cases:
            with self.subTest(text=mf.claim_text(value.claim), method=value.method):
                result = hand_built_result(base, value, evidence)
                text = mf.dumps(result)
                decoded = mf.loads(text)
                self.assertEqual(decoded, result)
                self.assertEqual(decoded.steps[0].outputs, (value, evidence))
                self.assertEqual(mf.dumps(decoded), text)
                self.assertEqual(mf.from_data(mf.to_data(result)), result)

    def test_the_text_of_a_verdict_shows_its_witness(self):
        """The text of a verdict prints a Rational and a RealAlgebraicRoot as the engine prints them elsewhere and
        names the method; an int witness keeps the text and the LaTeX that it had."""
        texts = {
            ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", Rational(3, 2)),)):
                "refuted by counterexample x = 3/2: forall x in Q: 4 * x^2 != 9",
            ("exists x in Q: 3*x + 1 = 0", "proved", "witness", (("x", Rational(-1, 3)),)):
                "proved by witness x = -1/3: exists x in Q: 3 * x + 1 = 0",
            ("forall n in 1..3, x in R: n * x != 1", "refuted", "counterexample", (("n", 2), ("x", HALF))):
                "refuted by counterexample n = 2, x = 1/2: forall n in 1..3, x in R: n * x != 1",
            ("exists x in R: x^2 = 2", "proved", "real_cells", (("x", SQRT2),)):
                "proved by real_cells x = RootOf(t^2 - 2; real_index=1): exists x in R: x^2 = 2",
            ("forall x in R: x^2 != 2", "refuted", "real_cells", (("x", MINUS_SQRT2),)):
                "refuted by real_cells x = RootOf(t^2 - 2; real_index=0): forall x in R: x^2 != 2",
            ("forall x in R: x^2 - 2*x + 1 >= 0", "proved", "real_cells", ()):
                "proved by real_cells: forall x in R: x^2 - 2 * x + 1 >= 0",
            ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2", "proved", "polynomial_identity", ()):
                "proved by polynomial_identity: forall x, y in R: (x + y)^2 = x^2 + 2 * x * y + y^2",
            ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", "integer_cells", ()):
                "proved by integer_cells: forall n in Z: (n - 5) * (n - 6) >= 0",
            ("forall n in 0..10^30: n^2 != 49", "refuted", "integer_cells", (("n", 7),)):
                "refuted by integer_cells n = 7: forall n in 0..1000000000000000000000000000000: n^2 != 49",
        }
        for (text, status, method, witness), expected in texts.items():
            value = built(text, status, method, witness)
            with self.subTest(expected):
                self.assertEqual(mf.render_text(value), expected)
                self.assertTrue(mf.to_latex(value).startswith(r"\text{" + status + " by "), mf.to_latex(value))
        latex = mf.to_latex(built("forall x in Q: 4*x^2 != 9", "refuted", "counterexample",
                                  (("x", Rational(3, 2)),)))
        self.assertEqual(latex, r"\text{refuted by counterexample x = }\frac{3}{2}\text{: forall x in Q: 4 * "
                                r"x\textasciicircum{}2 != 9}")
        latex = mf.to_latex(built("exists x in R: x^2 = 2", "proved", "real_cells", (("x", SQRT2),)))
        self.assertEqual(latex, r"\text{proved by real\_cells x = }\operatorname{RootOf}_{\mathbb{R}}\left(t^{2} - 2; "
                                r"1\right)\text{: exists x in R: x\textasciicircum{}2 = 2}")
        mixed = mf.to_latex(built("exists a in Z, x in Q: a * x = 1/2", "proved", "witness",
                                  (("a", 1), ("x", HALF))))
        self.assertEqual(mixed, r"\text{proved by witness a = 1, x = }\frac{1}{2}\text{: exists a in Z, x in Q: a * x "
                                r"= 1 / 2}")
        # An int witness renders as one \text{...}, as before.
        value = built("forall n in Z: (2*n - 1) * (2*n - 3) > 0", "refuted", "counterexample", (("n", 1),))
        self.assertEqual(mf.to_latex(value), r"\text{" + mf.render_text(value) + "}")
        # The text of a Result that holds the verdict ends with it, as the MCP answer shows it.
        base = mf.operations.check_claim(parse_claim("forall n in 1..3: n > 0"))
        value = built("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", Rational(3, 2)),))
        self.assertTrue(mf.render_text(hand_built_result(base, value, ())).endswith(mf.render_text(value)))


def hand_built_result(base, value, evidence):
    """A Result built by hand from a completed check_claim Result: support.tampered puts the verdict and the evidence
    in its value and step, and the request and the step's input become the verdict's claim."""
    request = OperationRequest("check_claim", (("claim", value.claim),), 6)
    result = support.tampered(base, value, evidence)
    step = dataclasses.replace(result.steps[0], inputs=(request,))
    return dataclasses.replace(result, request=request, steps=(step,))


class ClaimScanTests(unittest.TestCase):
    def test_valid_scans(self):
        parity = parse_claim("forall n in 1..5: n % 2 = 0")
        ClaimScan(parity, 5, 2, 3, ((("n", 2),), (("n", 4),)), ((("n", 1),), (("n", 3),), (("n", 5),)))
        ClaimScan(parity, 5, 2, 3, (), ())  # limit 0
        ClaimScan(parity, 5, 2, 3, ((("n", 2),),), ((("n", 1),),))  # limit 1
        ClaimScan(parse_claim("forall n in 5..1: n = 0"), 0, 0, 0, (), ())
        pair = parse_claim("forall a in 1..2, b in 1..2: a = b")
        ClaimScan(pair, 4, 2, 2, ((("a", 1), ("b", 1)), (("a", 2), ("b", 2))),
                  ((("a", 1), ("b", 2)), (("a", 2), ("b", 1))))
        ClaimScan(parse_claim("exists n in -2..2: n = 0"), 5, 1, 4, ((("n", 0),),), ((("n", -2),),))
        # Only the head block is scanned: here the binder of a alone.
        ClaimScan(parse_claim("forall a in 1..2: exists b in 1..2: a = b"), 2, 2, 0, ((("a", 1),), (("a", 2),)), ())

    def test_bad_scans(self):
        parity = parse_claim("forall n in 1..5: n % 2 = 0")
        many = parse_claim("forall n in 1..200: n > 0")
        hundred_one = tuple(((("n", value),) for value in range(1, 102)))
        good_holding, good_failing = ((("n", 2),), (("n", 4),)), ((("n", 1),),)
        cases = {
            "a node for the claim": lambda: ClaimScan(parity.body, 5, 2, 3, (), ()),
            "points not the range size": lambda: ClaimScan(parity, 6, 3, 3, (), ()),
            "counts not adding up": lambda: ClaimScan(parity, 5, 2, 2, (), ()),
            "a negative count": lambda: ClaimScan(parity, 5, 6, -1, (), ()),
            "a bool count": lambda: ClaimScan(parse_claim("forall n in 1..1: true"), True, True, 0, (), ()),
            "a float count": lambda: ClaimScan(parity, 5.0, 2, 3, (), ()),
            "examples out of order": lambda: ClaimScan(parity, 5, 2, 3, ((("n", 4),), (("n", 2),)), ()),
            "a repeated example": lambda: ClaimScan(parity, 5, 2, 3, ((("n", 2),), (("n", 2),)), ()),
            "more examples than points": lambda: ClaimScan(parity, 5, 2, 3, good_holding + ((("n", 6),),), ()),
            "more than 100 examples": lambda: ClaimScan(many, 200, 200, 0, hundred_one, ()),
            "examples as a list": lambda: ClaimScan(parity, 5, 2, 3, list(good_holding), good_failing),
            "an example as a list": lambda: ClaimScan(parity, 5, 2, 3, ([("n", 2)],), ()),
            "an example of another name": lambda: ClaimScan(parity, 5, 2, 3, ((("m", 2),),), ()),
            "an example with a bool": lambda: ClaimScan(parse_claim("forall n in 0..1: n = 1"), 2, 1, 1,
                                                        ((("n", True),),), ()),
            "a closed claim": lambda: ClaimScan(parse_claim("1 = 1"), 1, 1, 0, (), ()),
            "an infinite domain": lambda: ClaimScan(parse_claim("forall n in Z: n = n"), 1, 1, 0, (), ()),
            "an infinite domain in the head block": lambda: ClaimScan(
                parse_claim("forall a in 1..2, n in N: a = n"), 2, 0, 2, (), ()),
        }
        for label, build in cases.items():
            with self.subTest(label):
                with self.assertRaises(InvalidInput):
                    build()


class FamilyModuleTests(unittest.TestCase):
    def test_specs(self):
        self.assertEqual([(spec.name, spec.area, spec.version) for spec in family.SPECS],
                         [("check_claim", "logic", 6), ("bounded_search", "logic", 6)])
        check, search = family.SPECS
        self.assertEqual([tuple(vars(argument).values()) for argument in check.arguments],
                         [("claim", "Claim", None, "claim")])
        self.assertEqual([tuple(vars(argument).values()) for argument in search.arguments],
                         [("claim", "Claim", None, "claim"), ("limit", "int", "10", "int")])
        self.assertEqual((check.returns, search.returns), ("ClaimVerdict", "ClaimScan"))
        for spec in family.SPECS:
            self.assertNotIn("TODO", repr(spec))
            self.assertTrue(spec.summary.endswith("."))
        self.assertEqual(family.CHECKER, "mathforge.certify.logic.claims")
        self.assertTrue(all(hasattr(family, name) for name in registry.V6_CONTRACT))
        self.assertNotIn("TODO", SOURCE.read_text(encoding="utf-8"))

    def test_the_texts_of_the_family_state_what_it_decides(self):
        """The scope that the catalogue shows for both operations, and the module docstring, name what check_claim
        decides beyond finite ranges (the domains N, Z, Q and R and the three classes), every method, and the
        evidence of the two cell methods; neither says any longer that every claim over N, Z, Q or R goes
        undecided."""
        scopes = {entry["name"]: entry["scope"] for entry in mf.capabilities()["operations"]
                  if entry["name"] in ("check_claim", "bounded_search")}
        self.assertEqual(set(scopes), {"check_claim", "bounded_search"})
        for name, scope in scopes.items():
            for phrase in ("N, Z, Q and R", "polynomial identities", "one real, rational or integer variable",
                           "counterexample or witness", "other claims without conclusion"):
                self.assertIn(phrase, scope, name)
        text = " ".join(family.__doc__.split())
        for method in family.METHODS:
            self.assertIn(f'"{method}"', text)
        for phrase in ("N, Z, Q or R", "remainders by constants", "(cuts, samples)", "(breakpoints,)",
                       "trusted.claims.SEARCH_POINTS", "decides nothing"):
            self.assertIn(phrase, text)
        for stale in ("such as one quantified over N, Z, Q or R", "The evidence is () for both"):
            self.assertNotIn(stale, text)

    def test_the_area_package_lists_the_registered_family(self):
        """python tools/new_family.py register logic claims wrote FAMILIES into the area package."""
        from mathforge.areas import logic
        self.assertTrue(logic.__doc__)
        self.assertEqual(logic.FAMILIES, (family.__name__,))
        self.assertIn(family.__name__, registry.v6_families())

    def test_produce_hands_the_request_to_the_kernel(self):
        calls = []
        engine = types.ModuleType("mathforge.kernels.claims.engine")
        engine.produce = lambda operation, args: calls.append((operation, args)) or ("value", ())
        package = types.ModuleType("mathforge.kernels.claims")
        package.__path__ = []  # type: ignore[attr-defined]
        package.engine = engine  # type: ignore[attr-defined]
        claim = parse_claim("1 = 1")
        with patch.dict(sys.modules, {"mathforge.kernels.claims": package, "mathforge.kernels.claims.engine": engine}):
            self.assertEqual(family.produce("check_claim", {"claim": claim}), ("value", ()))
        self.assertEqual(calls, [("check_claim", {"claim": claim})])

    def test_importing_the_family_loads_no_kernel_checker_or_trusted_module(self):
        code = ("import sys\nimport mathforge, mathforge.claims\nfrom mathforge.areas.logic import claims\n"
                "layers = ('mathforge.kernels', 'mathforge.certify', 'mathforge.trusted')\n"
                "inside = lambda name: name.startswith(layers)\n"
                "print(sorted(name for name in sys.modules if inside(name)))\n")
        output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                env=support_environment()).stdout.strip()
        self.assertEqual(output, "[]")

    def test_rendering(self):
        every = parse_claim("forall n in 1..10: n > 0")
        verdicts = {
            ClaimVerdict(every, "proved", "exhaustion", ()): "proved by exhaustion: forall n in 1..10: n > 0",
            ClaimVerdict(every, "refuted", "counterexample", (("n", 3),)):
                "refuted by counterexample n = 3: forall n in 1..10: n > 0",
            ClaimVerdict(parse_claim("exists a, b in 1..5: a^2 + b^2 = 25"), "proved", "witness",
                         (("a", 3), ("b", 4))): "proved by witness a = 3, b = 4: exists a, b in 1..5: a^2 + b^2 = 25",
            ClaimVerdict(parse_claim("1 = 2"), "refuted", "evaluation", ()): "refuted by evaluation: 1 = 2",
            ClaimScan(parse_claim("forall n in 1..5: n % 2 = 0"), 5, 2, 3, ((("n", 2),), (("n", 4),)),
                      ((("n", 1),),)): "5 points, 2 holding (first n = 2), 3 failing (first n = 1): "
                                       "forall n in 1..5: n % 2 = 0",
            ClaimScan(parse_claim("forall n in 1..5: n > 0"), 5, 5, 0, (), ()):
                "5 points, 5 holding, 0 failing: forall n in 1..5: n > 0",
            parse_claim("n!=1"): "forall n in R: n != 1",
        }
        with support.registered(family):
            for value, text in verdicts.items():
                with self.subTest(text):
                    self.assertEqual(mf.render_text(value), text)
                    latex = mf.to_latex(value)
                    self.assertTrue(latex.startswith(r"\text{"), latex)
        self.assertLessEqual(set(family.RENDER), set(family.TYPES.values()))


def support_environment():
    import os
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(mf.__file__).resolve().parents[1])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


class TrustedTableTests(unittest.TestCase):
    HEADS = {
        **{name: ("term", 2, 2) for name in ("add", "sub", "mul", "div", "pow", "floordiv", "mod", "binomial")},
        **{name: ("term", 1, 1) for name in ("neg", "abs", "floor", "ceil", "factorial")},
        **{name: ("term", 2, None) for name in ("min", "max", "gcd", "lcm")},
        **{name: ("predicate", 2, 2) for name in ("eq", "ne", "lt", "le", "gt", "ge", "divides")},
        "congruent": ("predicate", 3, 3),
        **{name: ("predicate", 1, 1) for name in ("is_prime", "is_even", "is_odd", "is_square", "is_integer")},
        **{name: ("connective", 2, 2) for name in ("and", "or", "implies", "iff")},
        "not": ("connective", 1, 1), "true": ("connective", 0, 0), "false": ("connective", 0, 0),
        "forall": ("quantifier", 2, 2), "exists": ("quantifier", 2, 2),
    }

    def test_heads_and_limits(self):
        self.assertEqual(dict(trusted.HEADS), self.HEADS)
        self.assertEqual(trusted.INTEGER_HEADS, frozenset({"floordiv", "mod", "gcd", "lcm", "factorial", "binomial",
                                                           "divides", "congruent", "is_prime", "is_even", "is_odd",
                                                           "is_square"}))
        self.assertEqual((trusted.MAX_NODES, trusted.MAX_DEPTH, trusted.MAX_BINDERS, trusted.MAX_EXAMPLES,
                          trusted.BLOCK, trusted.MAX_CHARS, trusted.MAX_DIGITS), (4096, 32, 16, 100, 4096, 16384, 1024))
        self.assertEqual(trusted.QUANTIFIERS, ("forall", "exists"))
        self.assertEqual(trusted.DOMAINS, ("range", "N", "Z", "Q", "R"))

    def test_the_bounds_of_the_methods_over_infinite_domains(self):
        """MAX_CELL_DEGREE bounds the structural degrees of the sign atoms of a body that the cell methods take,
        SEARCH_POINTS the points of the search for a deciding point; both are exported and documented."""
        self.assertEqual((trusted.MAX_CELL_DEGREE, trusted.SEARCH_POINTS), (64, 2048))
        self.assertEqual([type(trusted.MAX_CELL_DEGREE), type(trusted.SEARCH_POINTS)], [int, int])
        for name in ("MAX_CELL_DEGREE", "SEARCH_POINTS"):
            self.assertIn(name, trusted.__all__)
            self.assertIn(name, trusted.__doc__)

    def test_trusted_claims_imports_only_what_a_checker_may(self):
        tree = ast.parse(TRUSTED_SOURCE.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    target = (node.module or "").split(".")[0]
                    self.assertIn(target, ("", "errors", "limits", "model", "integers", "upoly", "primes"), node.module)
                else:
                    self.assertIn(node.module, ("__future__", "math", "types"), node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name, ("math",), alias.name)

    def test_body_cost(self):
        self.assertEqual([trusted.body_cost(n) for n in (1, 2, 16, 17, 32, 33, 4096)], [1, 1, 1, 2, 2, 3, 256])
        for bad in (0, -1, True, 1.0):
            with self.assertRaises(ValueError):
                trusted.body_cost(bad)

    def test_body_nodes_leave_out_the_bodies_of_inner_quantifiers(self):
        claim = parse_claim("forall n in 1..10: n^2 + n > 0 and (exists m in 1..3: m = n)")
        inner = claim.body.parts[1]  # and(gt(add(pow(n, 2), n), 0), exists(...))
        self.assertEqual(trusted.body_nodes(inner), 9)
        self.assertEqual(trusted.body_nodes(inner.parts[1].parts[1]), 3)  # eq(m, n)
        self.assertEqual(trusted.body_nodes(parse_claim("true").body), 1)
        self.assertEqual(trusted.body_nodes(claim.body), 1)  # A quantifier node alone: its body is another's.

    def test_charges_go_to_the_active_budget(self):
        with computation(ComputationLimits()) as budget:
            trusted.charge_points(4096, 3)
            self.assertEqual(budget.work, 4096 * 3)
            work = budget.work
            trusted.charge_power(2, 10)  # 2^10: short, free
            trusted.charge_product(64, 64)
            trusted.charge_is_prime(1)
            self.assertEqual(budget.work, work)
            trusted.charge_product(40_000, 20_000)
            trusted.charge_power(64, 900)
            trusted.charge_factorial(3_000)
            trusted.charge_binomial(5_000, 2_500)
            trusted.charge_lcm(30_000, 30_000)
            trusted.charge_gcd(30_000)
            trusted.charge_division(60_000, 30_000)
            trusted.charge_rational(20_000, 20_000)
            trusted.charge_is_prime(2 ** 61 - 1)
            self.assertGreater(budget.work, work)
        with computation(ComputationLimits(max_work=100)):
            with self.assertRaises(ResourceLimitError):
                trusted.charge_points(101, 1)

    def test_the_same_calls_charge_the_same_work(self):
        def spend():
            with computation(ComputationLimits(), fresh=True) as budget:
                for bits in (10, 1_000, 10_000, 40_000):
                    trusted.charge_product(bits, bits // 2)
                    trusted.charge_power(bits // 8 + 2, 7)
                    trusted.charge_gcd(bits)
                trusted.charge_is_prime(10 ** 18 + 9)
                trusted.charge_factorial(1_000)
                return budget.work
        self.assertEqual(spend(), spend())

    def test_results_beyond_max_integer_bits_are_refused_before_the_work(self):
        cases = {
            "2^(10^9)": lambda: trusted.charge_power(2, 10 ** 9),
            "2^(2^40)": lambda: trusted.charge_power(2, 2 ** 40),
            "2^65536": lambda: trusted.charge_power(2, 65_536),
            "factorial(10^7)": lambda: trusted.charge_factorial(10 ** 7),
            "factorial(10^30)": lambda: trusted.charge_factorial(10 ** 30),
            "binomial(10^6, 5*10^5)": lambda: trusted.charge_binomial(10 ** 6, 5 * 10 ** 5),
            "binomial(10^30, 10^29)": lambda: trusted.charge_binomial(10 ** 30, 10 ** 29),
            "a product of 40,000 by 40,000 bits": lambda: trusted.charge_product(40_000, 40_000),
        }
        for label, charge in cases.items():
            with self.subTest(label):
                started = time.perf_counter()
                with computation(ComputationLimits(), fresh=True):
                    with self.assertRaises(ResourceLimitError):
                        charge()
                self.assertLess(time.perf_counter() - started, 0.5)
        with computation(ComputationLimits(), fresh=True):
            trusted.charge_power(2, 65_535)  # 2^65535 has exactly 65,536 bits
            trusted.charge_power(1, 10 ** 9)  # a power of 1, 0 or -1 never grows
            trusted.charge_power(0, 10 ** 9)
            trusted.charge_factorial(5_000)
            trusted.charge_binomial(10 ** 30, 2)
            trusted.charge_binomial(10, 11)  # zero
            trusted.charge_binomial(10, -1)
        with computation(ComputationLimits(max_integer_bits=100), fresh=True):
            trusted.charge_power(2, 99)
            with self.assertRaises(ResourceLimitError):
                trusted.charge_power(2, 100)
            with self.assertRaises(ResourceLimitError):
                trusted.charge_factorial(40)

    def test_check_size(self):
        with computation(ComputationLimits(max_integer_bits=100), fresh=True):
            trusted.check_size(2 ** 99)
            trusted.check_size(-(2 ** 100) + 1)
            with self.assertRaises(ResourceLimitError):
                trusted.check_size(2 ** 100)

    def test_short_operations_of_a_microsecond_are_charged(self):
        """The share of body_cost, a sixteenth of a unit per node, pays for an operation on short ints only:
        charge_rational charges at least one unit, charge_product and charge_power round their products to the nearest
        unit, and charge_binomial charges the products of a long n."""
        def units(function, *args):
            with computation(ComputationLimits(), fresh=True) as budget:
                function(*args)
                return budget.work

        self.assertEqual(units(trusted.charge_rational, 2, 2), 1)
        self.assertEqual(units(trusted.charge_rational, 0, 64), 1)
        self.assertEqual(units(trusted.charge_rational, 20_000, 20_000), 1 + 3 * (312 * 312 >> 8) + (625 * 625 >> 6))
        self.assertEqual([units(trusted.charge_product, bits, bits) for bits in (64, 724, 768, 1_000, 32_768)],
                         [0, 0, 1, 1, 1_024])  # 1, 121, 144, 225 and 262,144 pairs of 64-bit words
        self.assertEqual(units(trusted.charge_product, 20, 1_000), 0)
        self.assertEqual([units(trusted.charge_power, bits, 2) for bits in (20, 1_000)], [0, 2])
        self.assertEqual(units(trusted.charge_binomial, 2 ** 10_000 - 3, 3), 3 * 30_001 // 8192 + 9 * 156 * 156 // 512)
        self.assertEqual(units(trusted.charge_binomial, 65_000, 32_000), 253_910)  # an n of one word adds nothing

    def test_a_body_of_rationals_is_charged_for_each_rational_operation(self):
        """Both sides charge a unit per operation on rationals: the checker's work counts the sums and the
        comparison at every point, and never exceeds the producer's."""
        from mathforge.certify.logic import claims as checker
        from mathforge.kernels.claims import engine
        claim = parse_claim("forall n in 2..1001: 1/n + 1/(n + 1) + 1/(n + 2) > 0")
        with computation(ComputationLimits(), fresh=True) as budget:
            verdict, evidence = engine.produce("check_claim", {"claim": claim})
            produced = budget.work
        with computation(ComputationLimits(), fresh=True) as budget:
            self.assertIs(checker.check_operation("check_claim", {"claim": claim}, verdict, evidence), True)
            checked = budget.work
        self.assertEqual((verdict.status, verdict.method), ("proved", "exhaustion"))
        self.assertGreaterEqual(checked, 1_000 * 4)  # body_cost 1, two sums and a comparison
        self.assertGreaterEqual(produced, checked)

    def test_a_unit_of_rational_work_takes_about_as_long_as_a_unit_of_a_short_predicate(self):
        """Loose, and relative to the same machine at the same time: the producer's microseconds per unit on bodies of
        rationals and of 1,000-bit products stay within a small factor of those of (n^2 + n) % 2 = 0. Before every
        rational operation was charged, the factor was 6 to 9."""
        from mathforge.kernels.claims import engine
        big, other = "9" * 300, "7" * 300

        def per_unit(body):
            claim = parse_claim(f"forall n in 1..20000: {body}")
            rates = []
            for _ in range(3):
                with computation(ComputationLimits(max_work=10 ** 9), fresh=True) as budget:
                    started = time.perf_counter()
                    engine.produce("check_claim", {"claim": claim})
                    rates.append((time.perf_counter() - started) / budget.work)
            return min(rates)

        short = per_unit("(n^2 + n) % 2 = 0")
        for body in ("n/2 + n/3 + n/5 > 0", "(1/n)^3 + (1/n)^2 > 0", "(n/3)^5 * (n/7)^5 > 0",
                     f"{big} * {other} + {big} * {other} + {big} * {other} > n"):
            with self.subTest(body[:30]):
                self.assertLess(per_unit(body) / short, 4.5)

    def test_without_a_budget_the_default_limits_refuse_and_nothing_is_charged(self):
        self.assertIsNone(__import__("mathforge.limits", fromlist=["current_budget"]).current_budget())
        trusted.charge_points(10 ** 9, 1)
        trusted.charge_product(30_000, 30_000)
        with self.assertRaises(ResourceLimitError):
            trusted.charge_power(2, 10 ** 9)


class DeepClaimTests(unittest.TestCase):
    """Every claim that the records accept has a result that verifies, serializes and loads back, in Python and over
    MCP: at the depth limit a result still fits the depth limits of a budget's inspection and of JSON decoding."""

    DEPTH = trusted.MAX_DEPTH  # the greatest depth that the records accept, whatever it is
    LONG = "-123456789012345678901234567890"  # a literal of more than one machine word, as deep as the claim goes

    def shapes(self):
        depth = self.DEPTH
        total = self.LONG
        for _ in range(depth - 3):
            total = f"(n + {total})"
        absolute = "n"
        for _ in range(depth - 3):
            absolute = f"abs({absolute})"
        names = [f"a{index}" for index in range(16)]
        return {
            # (text, whether bounded_search applies)
            "not": ("not " * (depth - 2) + "1 = 1", False),
            "sums": (f"forall n in 1..2: {total} != 0", True),
            "calls": (f"forall n in 1..2: {absolute} > 0", True),
            "binder": ("not " * (depth - 2) + "exists m in 10^30..10^30 + 1: true", False),
            "binders": ("forall " + ", ".join(names) + " in 1..1: " + "not " * (depth - 19) + "a0 + a15 > 0", True),
            # An odd number of nots over x = x: false at every real, refuted by a counterexample over R.
            "refuted": ("forall x in R: " + "not " * (depth - 3) + "x = x", False),
            # An even number of nots over abs(x) = abs(x): true at every real, but abs is in no decidable class, and
            # no point that a search evaluates decides a forall that holds everywhere, so it gets no conclusion.
            "unevaluated": ("forall x in R: " + "not " * (depth - 4) + "abs(x) = abs(x)", False),
        }

    def depth_of(self, claim):
        deepest, pending = 0, [(claim.body, 1)]
        while pending:
            part, depth = pending.pop()
            deepest = max(deepest, depth)
            if type(part) is ClaimNode:
                if part.head in trusted.QUANTIFIERS:
                    deepest = max(deepest, depth + 1)
                    pending.append((part.parts[1], depth + 1))
                else:
                    pending.extend((child, depth + 1) for child in part.parts)
        return deepest

    def test_claims_of_the_greatest_depth_verify_and_load_back(self):
        from mathforge.mcp.boundary import call_tool
        shapes = self.shapes()
        self.assertEqual(self.DEPTH % 2, 0)  # so that the nots of "unevaluated" cancel and those of "refuted" do not
        for label, (text, scans) in shapes.items():
            claim = parse_claim(text)
            self.assertEqual(self.depth_of(claim), self.DEPTH, label)
            runs = [("check_claim", (claim,), {"claim": text})]
            if scans:
                runs.append(("bounded_search", (claim, 3), {"claim": text, "limit": 3}))
            for operation, args, arguments in runs:
                with self.subTest(label, operation=operation):
                    result = getattr(mf.operations, operation)(*args)
                    self.assertIsNone(result.error)
                    decided = label != "unevaluated"
                    self.assertEqual(result.outcome.name, "VALUE" if decided else "NO_CONCLUSION")
                    if decided:
                        self.assertEqual({check.status.name for check in mf.verify(result).checks}, {"VERIFIED"})
                    if label == "refuted":
                        self.assertEqual((result.unwrap().status, result.unwrap().method),
                                         ("refuted", "counterexample"))
                    self.assertEqual(mf.loads(mf.dumps(result)), result)
                    self.assertEqual(mf.from_data(mf.to_data(result)), result)
                    for claim_argument in (text, mf.to_data(claim)):
                        response = call_tool("mathforge.logic", {"operation": operation,
                                                                 "arguments": {**arguments, "claim": claim_argument}})
                        self.assertIsNone(response.payload["error"])
                        checked = call_tool("mathforge.verify", {"result": response.payload["result"]})
                        self.assertIsNone(checked.payload["error"])
                        if decided:
                            self.assertIn("result.mathematics=verified", checked.payload["text"])


class TestModuleTests(unittest.TestCase):
    def test_the_modules_import_with_tests_as_the_top_level(self):
        """CI runs python -m unittest discover -s tests, where v10 and v09 are top-level packages: these modules
        import there as well as under discover -s tests/v10 -t ."""
        tests = Path(__file__).resolve().parents[2]
        code = "import v10.claims.test_records, v10.claims.test_language\n"
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tests,
                                   env=support_environment())
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])


SIGN_HEADS = ("eq", "ne", "lt", "le", "gt", "ge")
CONNECTIVES = ("and", "or", "implies", "iff", "not", "true", "false")


def term_value(term, point):
    """The exact value of a term of add, sub, mul, neg, pow, div and mod at a point {name: int or Fraction}, in plain
    Python: the tests' own evaluator of the generated classes."""
    if type(term) is int:
        return Fraction(term)
    if type(term) is ClaimVariable:
        return Fraction(point[term.name])
    values = [term_value(part, point) for part in term.parts]
    head = term.head
    if head == "add":
        return values[0] + values[1]
    if head == "sub":
        return values[0] - values[1]
    if head == "mul":
        return values[0] * values[1]
    if head == "neg":
        return -values[0]
    if head == "pow":
        return values[0] ** int(values[1])
    if head == "div":
        return values[0] / values[1]
    if head == "mod":
        return values[0] - values[1] * (values[0] // values[1])
    raise AssertionError(head)


def p_degree(term, names, integral=False):
    """The structural degree bound of a term of the class P over names (a leaf 0, a name 1, a sum the greater of its
    operands', a product their sum, t^e e times t's, -t and t / c t's), None for a term outside the class: another
    head, a name outside names, an exponent that is no int leaf >= 0, a divisor with a name or the value 0. integral
    leaves out every division: the class ZP."""
    if type(term) is int:
        return 0
    if type(term) is ClaimVariable:
        return 1 if term.name in names else None
    head, parts = term.head, term.parts
    if head == "pow":
        degree = p_degree(parts[0], names, integral)
        return None if degree is None or type(parts[1]) is not int or parts[1] < 0 else degree * parts[1]
    if head == "div":
        if integral or p_degree(parts[1], (), False) is None or term_value(parts[1], {}) == 0:
            return None
        return p_degree(parts[0], names, False)
    if head not in ("add", "sub", "mul", "neg"):
        return None
    degrees = [p_degree(part, names, integral) for part in parts]
    if None in degrees:
        return None
    return sum(degrees) if head == "mul" else max(degrees)


def periodic_term(term, name):
    """(in the class PER, holds a mod): int leaves and mod(a, c), a in ZP(name) and c a nonzero int leaf, joined by
    add, sub, mul, neg and pow with an int leaf exponent >= 0; the name occurs only inside the first operand of a
    mod."""
    if type(term) is int:
        return True, False
    if type(term) is not ClaimNode:
        return False, False
    head, parts = term.head, term.parts
    if head == "mod":
        modulus = parts[1]
        valid = p_degree(parts[0], (name,), True) is not None and type(modulus) is int and modulus != 0
        return valid, True
    if head == "pow":
        inside, moded = periodic_term(parts[0], name)
        return inside and type(parts[1]) is int and parts[1] >= 0, moded
    if head not in ("add", "sub", "mul", "neg"):
        return False, False
    found = [periodic_term(part, name) for part in parts]
    return all(inside for inside, _ in found), any(moded for _, moded in found)


def atom_kind(atom, name, periodic):
    """("sign", degree bound) of a sign atom over the name, ("periodic", moduli) of a periodic atom when periodic is
    allowed, None for anything else."""
    head, parts = atom.head, atom.parts
    if head in SIGN_HEADS:
        degrees = [p_degree(part, (name,)) for part in parts]
        if None not in degrees:
            return "sign", max(degrees)
    if not periodic:
        return None
    zp = [p_degree(part, (name,), True) is not None for part in parts]
    if head == "divides" and type(parts[0]) is int and parts[0] != 0 and zp[1]:
        return "periodic", (abs(parts[0]),)
    if head == "congruent" and type(parts[2]) is int and parts[2] != 0 and zp[0] and zp[1]:
        return "periodic", (abs(parts[2]),)
    if head in ("is_even", "is_odd") and zp[0]:
        return "periodic", (2,)
    if head in SIGN_HEADS:
        found = [periodic_term(part, name) for part in parts]
        if all(inside for inside, _ in found) and any(moded for _, moded in found):
            moduli, pending = [], list(parts)
            while pending:
                part = pending.pop()
                if type(part) is ClaimNode:
                    if part.head == "mod":
                        moduli.append(abs(part.parts[1]))
                    pending.extend(part.parts)
            return "periodic", tuple(moduli)
    return None


def signed_moduli(body):
    """The moduli of a body as written: the divisor of every mod, the first operand of divides, the third of
    congruent."""
    found, pending = [], [body]
    while pending:
        node = pending.pop()
        if type(node) is ClaimNode:
            position = {"mod": 1, "divides": 0, "congruent": 2}.get(node.head)
            if position is not None and type(node.parts[position]) is int:
                found.append(node.parts[position])
            pending.extend(node.parts)
    return found


def body_atoms(body, name, periodic):
    """The atoms of a body of the class RC(name) (periodic False) or IC(name) (periodic True) as atom_kind gives
    them, None for a body outside the class."""
    atoms, pending = [], [body]
    while pending:
        node = pending.pop()
        if node.head in CONNECTIVES:
            pending.extend(node.parts)
            continue
        kind = atom_kind(node, name, periodic)
        if kind is None:
            return None
        atoms.append(kind)
    return atoms


class GeneratorTests(unittest.TestCase):
    """The seeded generators of the classes that the methods over infinite domains decide: every text parses, the
    round trip holds, the tree lies in its class and the generators are deterministic."""

    def assertRoundTrip(self, text):
        claim = parse_claim(text)
        self.assertEqual(parse_claim(mf.claim_text(claim)), claim)
        return claim

    def test_polynomial_terms(self):
        rng = random.Random(61)
        seen = {"division": 0, "decimal": 0, "power": 0}
        for index in range(400):
            names = ("x", "y", "z")[:1 + index % 3]
            degree, integral = rng.randint(0, 5), index % 4 == 3
            text = generators.polynomial_term(rng, names, degree=degree, integral=integral)
            domain = "Z" if integral else rng.choice(("R", "Q", "Z", "N"))
            claim = self.assertRoundTrip(f"forall {', '.join(names)} in {domain}: {text} = 0")
            term = claim.body
            while term.head == "forall":
                term = term.parts[1]
            bound = p_degree(term.parts[0], names, integral)
            self.assertIsNotNone(bound, text)
            self.assertLessEqual(bound, degree, text)
            seen["division"] += "/" in text
            seen["decimal"] += "." in text
            seen["power"] += "^" in text
            self.assertFalse(integral and ("/" in text or "." in text), text)
        self.assertGreater(min(seen.values()), 20, seen)

    def test_identity_claims(self):
        """p = q over a grid of the degree bound decides whether two polynomials are the same: an identity is zero
        at every point of {0, ..., d}^k, and a draw that is no identity is nonzero at one of them."""
        rng = random.Random(62)
        for index in range(120):
            names = ("x", "y", "z")[:1 + index % 3]
            holds = index % 2 == 0
            quantifier = rng.choice(("forall", "exists"))
            domain = rng.choice(("R", "Q", "Z", "N", "-3..3"))
            text = generators.identity_claim(rng, names, holds=holds, quantifier=quantifier, domain=domain,
                                             degree=rng.randint(1, 4))
            claim = self.assertRoundTrip(text)
            body, binders = claim.body, []
            while body.head == quantifier:
                binders.append(body.parts[0])
                body = body.parts[1]
            self.assertEqual([binder.name for binder in binders], list(names))
            self.assertEqual(body.head, "eq" if quantifier == "forall" else "ne")
            left, right = body.parts
            bound = max(p_degree(left, names), p_degree(right, names))
            differences = set()
            for values in itertools.product(range(bound + 1), repeat=len(names)):
                point = dict(zip(names, values))
                differences.add(term_value(left, point) - term_value(right, point))
            self.assertEqual(differences == {0}, holds, text)

    def test_rc_bodies(self):
        rng = random.Random(63)
        for index in range(300):
            atoms, degree = rng.randint(1, 5), rng.randint(1, 4)
            quantifier, domain = rng.choice(("forall", "exists")), rng.choice(("R", "Q"))
            text = generators.rc_claim(rng, "x", quantifier=quantifier, domain=domain, atoms=atoms, degree=degree)
            claim = self.assertRoundTrip(text)
            binder, body = claim.body.parts
            self.assertEqual((claim.body.head, binder.name, binder.domain), (quantifier, "x", domain))
            found = body_atoms(body, "x", periodic=False)
            self.assertIsNotNone(found, text)
            self.assertEqual(len(found), atoms, text)
            self.assertLessEqual(sum(bound for _, bound in found), min(atoms * degree, trusted.MAX_CELL_DEGREE))
            self.assertRoundTrip(generators.rc_body(rng, "t", atoms=atoms, degree=degree))  # free t: over R
        with self.assertRaises(ValueError):
            generators.rc_body(rng, "x", atoms=9, degree=8)  # 72 > MAX_CELL_DEGREE

    def test_ic_bodies(self):
        rng = random.Random(64)
        kinds, negative = set(), 0
        for index in range(300):
            atoms, degree, modulus = rng.randint(1, 5), rng.randint(1, 3), rng.randint(1, 7)
            quantifier = rng.choice(("forall", "exists"))
            domain = rng.choice(("Z", "N", "0..10^30", "-5..5"))
            text = generators.ic_claim(rng, "n", quantifier=quantifier, domain=domain, atoms=atoms, degree=degree,
                                       modulus=modulus)
            claim = self.assertRoundTrip(text)
            binder, body = claim.body.parts
            self.assertEqual((claim.body.head, binder.name), (quantifier, "n"))
            found = body_atoms(body, "n", periodic=True)
            self.assertIsNotNone(found, text)
            self.assertEqual(len(found), atoms, text)
            self.assertLessEqual(sum(bound for kind, bound in found if kind == "sign"), trusted.MAX_CELL_DEGREE)
            for kind, detail in found:
                kinds.add(kind)
                if kind == "periodic":
                    self.assertTrue(all(1 <= value <= max(modulus, 2) for value in detail), text)
            negative += any(value < 0 for value in signed_moduli(body))
            # The body alone reads with its name bound in Z.
            self.assertRoundTrip("forall m in Z: " + generators.ic_body(rng, "m", atoms=atoms, modulus=modulus))
        self.assertEqual(kinds, {"sign", "periodic"})
        self.assertGreater(negative, 20)

    def test_the_generators_are_deterministic(self):
        draws = []
        for _ in range(2):
            rng = random.Random(65)
            draws.append([generators.polynomial_term(rng, ("x", "y")),
                          generators.identity_claim(rng, ("a",), holds=True), generators.rc_body(rng),
                          generators.rc_claim(rng), generators.ic_body(rng), generators.ic_claim(rng)])
        self.assertEqual(draws[0], draws[1])


class DeferredKindTests(unittest.TestCase):
    def test_claim_is_a_deferral_kind(self):
        self.assertEqual(deferred.KINDS, frozenset({"integral", "limit", "sum", "product", "series", "ode", "pde",
                                                    "recurrence", "solve", "simplify", "transform", "evaluate",
                                                    "claim"}))
        with support.registered(family):  # A request holds only records of registered families.
            request = OperationRequest("check_claim", (("claim", parse_claim("forall x in R: x = x")),), 6)
            record = deferred.Unevaluated("claim", request, deferred.Reason("outside_decidable_class", "R"))
        self.assertEqual(record.kind, "claim")


if __name__ == "__main__":
    unittest.main()
