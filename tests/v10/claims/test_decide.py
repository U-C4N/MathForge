"""The producer's decisions over infinite domains (mathforge.kernels.claims): the classes of the cell methods, the
methods polynomial_identity, real_cells and integer_cells, the search for a deciding point and the order in which the
producer tries them, all through the kernel's own entry, engine.produce.

The checker of these verdicts is written apart from the producer, so these tests check the producer against truths
computed here on their own: the truth values of the adversarial fixture, brute force over integer windows that the
test proves wide enough for the body at hand, exact evaluation on dense rational samples around the sign changes of
the atom polynomials, and the grid theorem of polynomial identities. A verdict is never given where the semantics
gives none: an undefined point is skipped, never decided.
"""

from __future__ import annotations

from fractions import Fraction
import json
from math import ceil, gcd, lcm
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import unittest

import mathforge
from mathforge.algebraic import RealAlgebraicRoot, sign_at as algebraic_sign
from mathforge.areas.logic import claims as family
from mathforge.areas.logic.claims import ClaimNode, ClaimVariable, ClaimVerdict
from mathforge.claims import parse_claim
from mathforge.deferred import Unevaluated
from mathforge.errors import InvalidInput
from mathforge.kernels.claims import classes, engine
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.model import Rational
from mathforge.polynomial import Polynomial
from mathforge.root_isolation import ROOT_VARIABLE
from mathforge.trusted.claims import MAX_CELL_DEGREE, SEARCH_POINTS

try:
    from ...v09 import support
except ImportError:  # python -m unittest discover -s tests: v10 and v09 are then top-level packages.
    from v09 import support  # type: ignore[no-redef]
from . import generators

FAST = 2.0  # seconds: every fixture claim, and every refusal of a method too large for the budget, ends within this
FIXTURE = Path(__file__).resolve().parents[1] / "data" / "claims_adversarial.json"


def produce(text, limits=None):
    """(value, evidence) of check_claim on the claim text, through the kernel's entry in a fresh budget."""
    claim = parse_claim(text)
    with support.registered(family), computation(limits, fresh=True):
        return engine.produce("check_claim", {"claim": claim})


def verdict(text, limits=None):
    """(status, method, witness, evidence) of a claim that the producer decides."""
    value, evidence = produce(text, limits)
    assert type(value) is ClaimVerdict, (text, value)
    assert value.claim == parse_claim(text)
    return value.status, value.method, value.witness, evidence


def undecided(text, limits=None):
    """The detail of the Unevaluated record of a claim that the producer leaves without a conclusion."""
    value, evidence = produce(text, limits)
    assert type(value) is Unevaluated, (text, value)
    assert evidence == ()
    assert value.kind == "claim" and value.reason.code == "outside_decidable_class", value
    return value.reason.detail


def R(numerator, denominator=1):
    return Rational(numerator, denominator)


def searched(detail):
    """The number of points that the search evaluated, as the detail of an Unevaluated record states it."""
    found = re.search(r"evaluated (\d+) points? of ", detail)
    assert found is not None, detail
    return int(found.group(1))


def balanced(items, operator):
    """The items joined by an operator as a balanced tree of parenthesized pairs, which stays within the claim depth
    limit of 32 where a left-nested chain of more than 31 operands would not."""
    items = list(items)
    while len(items) > 1:
        items = [f"({items[i]} {operator} {items[i + 1]})" if i + 1 < len(items) else items[i]
                 for i in range(0, len(items), 2)]
    return items[0]


# ---------------------------------------------------------------------------------------------------------------
# A reference evaluator, written apart from the producer: exact Fractions, the heads that the tests use.

class _Undefined(Exception):
    pass


def ref_term(node, env):
    if type(node) is int:
        return Fraction(node)
    if type(node) is ClaimVariable:
        return Fraction(env[node.name])
    head, parts = node.head, node.parts
    values = [ref_term(part, env) for part in parts]
    if head == "add":
        return values[0] + values[1]
    if head == "sub":
        return values[0] - values[1]
    if head == "mul":
        return values[0] * values[1]
    if head == "neg":
        return -values[0]
    if head == "div":
        if values[1] == 0:
            raise _Undefined
        return values[0] / values[1]
    if head == "pow":
        base, exponent = values
        if exponent.denominator != 1 or (exponent < 0 and base == 0):
            raise _Undefined
        return base ** int(exponent)
    if head in ("mod", "floordiv"):
        a, b = values
        if a.denominator != 1 or b.denominator != 1 or b == 0:
            raise _Undefined
        return Fraction(int(a) % int(b) if head == "mod" else int(a) // int(b))
    if head == "abs":
        return abs(values[0])
    raise AssertionError(f"no reference for {head}")


def ref_formula(node, env):
    head, parts = node.head, node.parts
    if head == "true":
        return True
    if head == "false":
        return False
    if head == "not":
        return not ref_formula(parts[0], env)
    if head == "and":
        return ref_formula(parts[0], env) and ref_formula(parts[1], env)
    if head == "or":
        return ref_formula(parts[0], env) or ref_formula(parts[1], env)
    if head == "implies":
        return (not ref_formula(parts[0], env)) or ref_formula(parts[1], env)
    if head == "iff":
        left = ref_formula(parts[0], env)
        return left == ref_formula(parts[1], env)
    values = [ref_term(part, env) for part in parts]
    if head in ("eq", "ne", "lt", "le", "gt", "ge"):
        a, b = values
        return {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[head]
    if any(value.denominator != 1 for value in values):
        raise _Undefined
    if head == "divides":
        a, b = (int(value) for value in values)
        return b == 0 if a == 0 else b % a == 0
    if head == "congruent":
        a, b, m = (int(value) for value in values)
        return a - b == 0 if m == 0 else (a - b) % m == 0
    if head == "is_even":
        return int(values[0]) % 2 == 0
    if head == "is_odd":
        return int(values[0]) % 2 == 1
    raise AssertionError(f"no reference for {head}")


def split(claim):
    """(binders, body) of a claim's head block, read here from the record."""
    node, binders = claim.body, []
    quantifier = node.head if node.head in ("forall", "exists") else None
    while node.head == quantifier:
        binders.append(node.parts[0])
        node = node.parts[1]
    return binders, node


def decides(quantifier, body, point):
    """Whether the body is defined and decides the quantifier at the point: false for forall, true for exists."""
    try:
        value = ref_formula(body, dict(point))
    except _Undefined:
        return False
    return value is (quantifier == "exists")


def canonical(value):
    """Whether a value of a point is written in its one form: an int, or a Rational in lowest terms that is no
    integer."""
    if type(value) is int:
        return True
    return type(value) is Rational and value.denominator > 1 and gcd(value.numerator, value.denominator) == 1


def as_fraction(value):
    return Fraction(value) if type(value) is int else Fraction(value.numerator, value.denominator)


def degree(node, name):
    """The structural degree bound of a term in a name, computed here: a leaf 0, the name 1, a sum the greater of its
    operands', a product their sum, a power e times its base's, -t and t / c the operand's, t % c 0 (its value
    depends on the residue alone)."""
    if type(node) is int:
        return 0
    if type(node) is ClaimVariable:
        return 1 if node.name == name else 0
    head, parts = node.head, node.parts
    if head in ("add", "sub"):
        return max(degree(parts[0], name), degree(parts[1], name))
    if head == "mul":
        return degree(parts[0], name) + degree(parts[1], name)
    if head == "pow":
        return parts[1] * degree(parts[0], name)
    if head in ("neg", "div"):
        return degree(parts[0], name)
    if head == "mod":
        return 0
    raise AssertionError(head)


def interpolate(term, name):
    """The coefficients over Q, lowest degree first, of a polynomial term in one name: from its exact values at
    0, 1, ..., its degree bound, by solving the Vandermonde system with Fractions."""
    size = degree(term, name) + 1
    rows = [[Fraction(x) ** k for k in range(size)] + [ref_term(term, {name: x})] for x in range(size)]
    for column in range(size):
        pivot = next(row for row in range(column, size) if rows[row][column] != 0)
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        rows[column] = [value / lead for value in rows[column]]
        for row in range(size):
            if row != column and rows[row][column] != 0:
                factor = rows[row][column]
                rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column])]
    coefficients = [rows[k][size] for k in range(size)]
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()
    return coefficients


def atom_polynomials(body, name):
    """The polynomials t - u of the sign atoms t rel u of a body (comparisons without mod), in order."""
    found, pending = [], [body]
    while pending:
        node = pending.pop()
        if node.head in ("eq", "ne", "lt", "le", "gt", "ge"):
            if not contains_head(node, "mod"):
                left, right = interpolate(node.parts[0], name), interpolate(node.parts[1], name)
                size = max(len(left), len(right))
                difference = [(left[k] if k < len(left) else 0) - (right[k] if k < len(right) else 0)
                              for k in range(size)]
                while difference and difference[-1] == 0:
                    difference.pop()
                found.append(difference)
        elif node.head in ("and", "or", "implies", "iff", "not"):
            pending.extend(reversed(node.parts))
    return found


def contains_head(node, head):
    pending = [node]
    while pending:
        node = pending.pop()
        if type(node) is ClaimNode:
            if node.head == head:
                return True
            pending.extend(part for part in node.parts if type(part) is ClaimNode)
    return False


def moduli(node):
    """The moduli of the periodic atoms of a body, read here: the divisor of each mod, the first operand of divides,
    the third of congruent, 2 for is_even and is_odd."""
    found, pending = [], [node]
    while pending:
        node = pending.pop()
        if type(node) is not ClaimNode:
            continue
        if node.head == "mod":
            found.append(abs(node.parts[1]))
        elif node.head == "divides":
            found.append(abs(node.parts[0]))
        elif node.head == "congruent":
            found.append(abs(node.parts[2]))
        elif node.head in ("is_even", "is_odd"):
            found.append(2)
        pending.extend(node.parts)
    return found


def cauchy(polynomial):
    """An integer bound above the absolute value of every real root of a nonconstant polynomial: 1 + max |c_i / c_n|."""
    lead = abs(polynomial[-1])
    return 1 + ceil(max(abs(c) / lead for c in polynomial[:-1]))


def sign_of(polynomial, point):
    value = Fraction(0)
    for coefficient in reversed(polynomial):
        value = value * point + coefficient
    return (value > 0) - (value < 0)


# ---------------------------------------------------------------------------------------------------------------

class ClassTests(unittest.TestCase):
    """The classes are syntactic: P terms, sign atoms, periodic atoms, RC and IC bodies, recognized before any
    polynomial is built."""

    def term(self, text):
        """The left side of "text = 0" as a term node."""
        return parse_claim(f"forall x in R, y in R: {text} = 0").body.parts[1].parts[1].parts[0]

    def body(self, text, domain):
        name = "n" if domain in ("Z", "N") else "x"
        return parse_claim(f"forall {name} in {domain}: {text}").body.parts[1]

    def test_degree_bounds(self):
        with computation():
            for text, bounds in (("x^3 * y + x", (3, 1)), ("(x + y)^2 / 3", (2, 2)), ("x / (2 - 1)", (1, 0)),
                                 ("x^0", (0, 0)), ("(x^1000000)^0", (0, 0)), ("7", (0, 0)), ("-(x * y)", (1, 1)),
                                 ("x^1000000", (1000000, 0)), ("x / 0.5 - y / 3^2", (1, 1))):
                with self.subTest(text):
                    self.assertEqual(classes.degree_bounds(self.term(text), ("x", "y")), bounds)

    def test_outside_the_polynomial_terms(self):
        with computation():
            for text in ("x / (1 - 1)", "x / (y - y)", "x^(1 + 1)", "x^-1", "x / x", "abs(x)", "x^(1/2)",
                         "floor(x)", "min(x, y)", "x / (2 - 2 * 1)"):
                with self.subTest(text):
                    self.assertIsNone(classes.degree_bounds(self.term(text), ("x", "y")))

    def test_real_bodies(self):
        with computation():
            for text, atoms, degree in (("x^2 > 1 and not (x < 0)", 2, 3),
                                        ("(x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0", 2, 4),
                                        ("1 > 0", 1, 0), ("true or x = 1", 1, 1), ("x^64 > 1", 1, 64),
                                        ("x^32 > 0 and x^32 > 1", 2, 64), ("x^2 = x^2 and x^2 = x^2", 2, 4)):
                with self.subTest(text):
                    body = classes.cell_body(self.body(text, "R"), "x", integer=False)
                    self.assertIs(type(body), classes.CellBody, body)
                    self.assertEqual((len(body.atoms), body.degree, body.moduli), (atoms, degree, ()))

    def test_outside_the_real_bodies(self):
        with computation():
            for text in ("1 / 0 = 1 or x^2 >= 0", "x^(1/2) >= 0", "x^65 > 1", "x^32 > 0 and x^33 > 1",
                         "x^1000000 >= 0", "is_integer(x)", "abs(x) > 1", "x / x = 1", "x^2 >= 0 or 1 / 0 = 1",
                         "exists y in 1..3: x > y", "floor(x) = 1"):
                with self.subTest(text):
                    self.assertIs(type(classes.cell_body(self.body(text, "R"), "x", integer=False)), str)

    def test_integer_bodies(self):
        with computation():
            for text, moduli_, degree in (("n^2 % 4 = 0 or n^2 % 4 = 1", (4, 4), 0), ("6 divides n^3 - n", (6,), 0),
                                          ("congruent(n^5, n, 5)", (5,), 0), ("is_even(n^2 + n)", (2,), 0),
                                          ("n^2 >= n", (), 2), ("n % 2 = 1 implies n^2 % 8 = 1", (2, 8), 0),
                                          ("n % -3 <= 0", (3,), 0), ("-6 divides n", (6,), 0),
                                          ("(n % 2) * (n % 3) = n % 6 or n > 2.5", (2, 3, 6), 1),
                                          ("n^2 % 4 + (n % 3)^2 >= 1", (4, 3), 0)):
                with self.subTest(text):
                    body = classes.cell_body(self.body(text, "Z"), "n", integer=True)
                    self.assertIs(type(body), classes.CellBody, body)
                    self.assertEqual((body.moduli, body.degree), (moduli_, degree))

    def test_outside_the_integer_bodies(self):
        with computation():
            for text in ("n % 2 + n >= n", "(n / 2) % 2 = 0", "(n + 0.5) % 2 = 0", "n % 0 = 0", "n % (2 + 1) = 0",
                         "n divides 6", "congruent(n, 1, 0)", "congruent(n, 1, n)", "0 divides n", "n // 2 <= n",
                         "is_prime(n)", "is_square(n)", "n % 2 = 1/2", "(n % 2)^(1 + 1) = 1", "n^65 > 0",
                         "1 / 0 = 1 or n > 0", "n % 4 = n"):
                with self.subTest(text):
                    self.assertIs(type(classes.cell_body(self.body(text, "Z"), "n", integer=True)), str)


class PolynomialIdentityTests(unittest.TestCase):
    """polynomial_identity: p = q on the grid of the degree bounds proves the identity; a grid point where p != q in
    every domain is a counterexample or a witness."""

    def test_identities_are_proved(self):
        for text in ("forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2", "(x/2 + 1/3)^2 = x^2/4 + x/3 + 1/9",
                     "forall n in Z: (n + 1)^3 - n^3 = 3*n^2 + 3*n + 1", "forall x in R: x^0 = 1",
                     "forall x in R: 2 + 2 = 4", "forall x in R: (x + 1)^20 = (x^2 + 2*x + 1)^10",
                     "forall x in Q, n in Z: (x - n) * (x + n) = x^2 - n^2", "forall x in R: x / 3 * 3 = x",
                     "forall a in 1..10^9, b in 1..10^9: (a + b)^2 = a^2 + 2*a*b + b^2",
                     "forall n in -10^15..10^15: n^3 - n = (n - 1) * n * (n + 1)"):
            with self.subTest(text):
                self.assertEqual(verdict(text), ("proved", "polynomial_identity", (), ()))

    def test_exists_unequal_is_refuted(self):
        for text in ("exists a in Z, b in Z: a * b != b * a", "exists x in R: x + 1 != 1 + x"):
            with self.subTest(text):
                self.assertEqual(verdict(text), ("refuted", "polynomial_identity", (), ()))

    def test_a_grid_point_decides(self):
        self.assertEqual(verdict("forall a in R, b in R: (a + b)^2 = a^2 + b^2"),
                         ("refuted", "counterexample", (("a", 1), ("b", 1)), ()))
        self.assertEqual(verdict("exists a in Z, b in Z: a - b != b - a"),
                         ("proved", "witness", (("a", 0), ("b", 1)), ()))
        self.assertEqual(verdict("forall n in N: n^2 = n"), ("refuted", "counterexample", (("n", 2),), ()))
        self.assertEqual(verdict("forall x in R: 2 + 2 = 5"), ("refuted", "counterexample", (("x", 0),), ()))

    def test_the_grid_point_must_lie_in_every_domain(self):
        # The only grid point where p != q is n = 2, outside 0..1: no verdict, and the search finds none either.
        undecided("forall n in 0..1, x in R: n^2 * x = n * x")
        # Grid points with p != q lie at n = 0 and n = 1, outside 2..3; the search finds n = 3, x = 1.
        self.assertEqual(verdict("forall n in 2..3, x in R: n * x = 2 * x"),
                         ("refuted", "counterexample", (("n", 3), ("x", 1)), ()))

    def test_ranges_alone_take_the_identity_only(self):
        # The grid has p != q at (1, 1), but over ranges alone the points keep their order: the first is (-5, -5).
        self.assertEqual(verdict("forall a in -5..10^9, b in -5..10^9: (a + b)^2 = a^2 + b^2"),
                         ("refuted", "counterexample", (("a", -5), ("b", -5)), ()))

    def test_sixteen_variables(self):
        names = "abcdefghijklmnop"

        def balanced(items):  # a sum of depth 4, so that 16 binders and the sums stay within the depth of a claim
            if len(items) == 1:
                return items[0]
            half = len(items) // 2
            return f"({balanced(items[:half])} + {balanced(items[half:])})"

        left, right = balanced(list(names)), balanced(list(reversed(names)))
        started = time.perf_counter()
        self.assertEqual(verdict(f"forall {', '.join(names)} in R: {left} = {right}"),
                         ("proved", "polynomial_identity", (), ()))
        # Degree 2 in each: a grid of 3^16 points does not fit, so the method is not tried.
        square = f"({left})^2"
        detail = undecided(f"forall {', '.join(names)} in R: {square} = ({left}) * ({right})")
        self.assertIn("polynomial_identity", detail)
        self.assertLess(time.perf_counter() - started, 3 * FAST)

    def test_a_grid_too_large_for_the_budget_is_not_tried(self):
        text = "forall a, b, c, d, e, f, g, h in R: (a*b*c*d*e*f*g*h)^2 = (a*b*c*d)^2 * (e*f*g*h)^2"
        self.assertEqual(verdict(text), ("proved", "polynomial_identity", (), ()))
        undecided(text, ComputationLimits(max_work=5_000))

    def test_a_grid_whose_integers_outgrow_the_limit_is_not_tried(self):
        started = time.perf_counter()
        try:
            value, _ = produce("forall x in R, y in R: x^100000 * y = y * x^100000")
        except ResourceLimitError:
            value = None
        self.assertNotIsInstance(value, ClaimVerdict)
        self.assertLess(time.perf_counter() - started, FAST)


class RealCellsTests(unittest.TestCase):
    """real_cells: the members of the cut of the line at the real roots of the atom polynomials, each of one truth
    value; over Q the cells and the rational points alone."""

    def test_zero_and_constant_atom_polynomials(self):
        self.assertEqual(verdict("forall x in R: (x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0"),
                         ("proved", "real_cells", (), ((R(0),), (R(-1), R(1)))))
        self.assertEqual(verdict("forall x in R: 1 > 0"), ("proved", "real_cells", (), ((), (R(0),))))
        self.assertEqual(verdict("exists x in Q: 1 < 0 or x^2 < 0"),
                         ("refuted", "real_cells", (), ((R(0),), (R(-1), R(1)))))

    def test_q_and_r_differ(self):
        self.assertEqual(verdict("forall x in Q: 4*x^2 != 9"), ("refuted", "counterexample", (("x", R(-3, 2)),), ()))
        self.assertEqual(verdict("forall x in Q: (x^2 - 2) * (2*x - 1) != 0"),
                         ("refuted", "counterexample", (("x", R(1, 2)),), ()))
        status, method, witness, (cuts, samples) = verdict("forall x in Q: (x^2 - 2) * (x^2 - 3) != 0")
        self.assertEqual((status, method, witness, cuts), ("proved", "real_cells", (), ()))
        self.assertEqual(samples, (R(-2), R(-3, 2), R(0), R(3, 2), R(2)))
        self.assertEqual(verdict("forall x in R: (x^2 - 2) * (x^2 - 3) != 0"),
                         ("refuted", "real_cells", (("x", RealAlgebraicRoot((-3, 0, 1), 0)),), ((), samples)))
        self.assertEqual(verdict("exists x in R: x^2 = 2"),
                         ("proved", "real_cells", (("x", RealAlgebraicRoot((-2, 0, 1), 0)),),
                          ((), (R(-2), R(0), R(2)))))
        self.assertEqual(verdict("exists x in Q: x^2 = 2"), ("refuted", "real_cells", (), ((), (R(-2), R(0), R(2)))))
        self.assertEqual(verdict("forall x in Q: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 > 0")[:3],
                         ("proved", "real_cells", ()))

    def test_rational_points_and_cells_decide_first(self):
        self.assertEqual(verdict("exists x in Q: x^2 = 2.25"), ("proved", "witness", (("x", R(-3, 2)),), ()))
        self.assertEqual(verdict("exists x in R: x^2 = 4"), ("proved", "witness", (("x", -2),), ()))
        self.assertEqual(verdict("forall x in R: x^2 >= x"), ("refuted", "counterexample", (("x", R(1, 2)),), ()))
        self.assertEqual(verdict("forall x in R: x^2 - 2*x + 0.9999999 > 0"),
                         ("refuted", "counterexample", (("x", 1),), ()))
        self.assertEqual(verdict("forall x in R: x^2 > 4 implies x > 2"),
                         ("refuted", "counterexample", (("x", -3),), ()))
        self.assertEqual(verdict("forall x in Q: x^2 > 2"), ("refuted", "counterexample", (("x", 0),), ()))
        self.assertEqual(verdict("forall x in R: 1000000*x^2 - 2000001*x + 1000001 > 0"),
                         ("refuted", "counterexample", (("x", 1),), ()))
        self.assertEqual(verdict("exists x in Q: 6*x^2 - 5*x + 1 = 0"), ("proved", "witness", (("x", R(1, 3)),), ()))

    def test_the_least_denominator_of_a_cell(self):
        status, method, ((name, value),), evidence = verdict("forall x in R: x^4 + x + 0.4724 > 0")
        self.assertEqual((status, method, evidence), ("refuted", "counterexample", ()))
        self.assertEqual(type(value), Rational)
        body = parse_claim("forall x in R: x^4 + x + 0.4724 > 0").body.parts[1]
        self.assertTrue(decides("forall", body, ((name, as_fraction(value)),)))
        # No rational of a smaller denominator lies between the two roots: each such rational keeps the body true.
        for denominator in range(1, value.denominator):
            for numerator in range(-3 * denominator, 3 * denominator + 1):
                self.assertFalse(decides("forall", body, (("x", Fraction(numerator, denominator)),)))

    def test_irrational_points_decide_over_r_alone(self):
        for text, polynomial, index in (("exists x in R: x^3 - 2*x + 2 = 0", (2, -2, 0, 1), 0),
                                        ("forall x in R: x^2 != 2", (-2, 0, 1), 0),
                                        ("exists x in R: x^2 = 2 and x > 1.41", (-2, 0, 1), 1),
                                        ("exists x in R: x^2 = 2 and x > 1.4142135623730950", (-2, 0, 1), 1),
                                        ("forall x in R: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 > 0",
                                         (5, -5, 1), 0)):
            with self.subTest(text):
                status, method, witness, (cuts, samples) = verdict(text)
                self.assertEqual(method, "real_cells")
                self.assertEqual(witness, (("x", RealAlgebraicRoot(polynomial, index)),))
                self.assertEqual(status, "proved" if text.startswith("exists") else "refuted")
        status, method, witness, (cuts, samples) = verdict("exists x in R: x^2 = 2 and x > 1.4142135623730951")
        self.assertEqual((status, method, witness), ("refuted", "real_cells", ()))
        self.assertEqual(cuts, (R(14142135623730951, 10 ** 16),))
        self.assertEqual(len(samples), 4)  # -sqrt(2), sqrt(2) and the cut: four cells
        self.assertTrue(R(14142135623730950, 10 ** 16) < samples[2] < cuts[0])

    def test_the_evidence(self):
        for text in ("forall x in R: x^2 - 5*x + 6 > 0 or (2 <= x and x <= 3)", "forall x in R: x^4 + x + 0.4725 > 0",
                     "forall x in R: x^6 - 3*x^4 + 3*x^2 - 1 >= 0 or x^2 < 1", "exists x in R: x^2 + x + 1 <= 0"):
            with self.subTest(text):
                status, method, witness, (cuts, samples) = verdict(text)
                self.assertEqual(method, "real_cells")
                for values in (cuts, samples):
                    self.assertTrue(all(type(value) is Rational for value in values))
                    self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
                body = parse_claim(text).body.parts[1]
                polynomials = [p for p in atom_polynomials(body, "x") if len(p) > 1]
                for cut in cuts:
                    self.assertTrue(any(sign_of(p, as_fraction(cut)) == 0 for p in polynomials))
                for sample in samples:
                    self.assertTrue(all(sign_of(p, as_fraction(sample)) != 0 for p in polynomials))
        self.assertEqual(verdict("forall x in R: x^2 - 5*x + 6 > 0 or (2 <= x and x <= 3)")[3],
                         ((R(2), R(3)), (R(0), R(5, 2), R(4))))

    def test_large_degrees_are_outside(self):
        started = time.perf_counter()
        try:
            value, _ = produce("forall x in R: x^1000000 >= 0")
        except ResourceLimitError:
            value = None
        self.assertNotIsInstance(value, ClaimVerdict)
        self.assertLess(time.perf_counter() - started, FAST)
        self.assertEqual(verdict("forall x in R: x^64 + 1 > 0")[:3], ("proved", "real_cells", ()))


class IntegerCellsTests(unittest.TestCase):
    """integer_cells: the breakpoints at the floors and ceilings of the real roots, a gap's first L integers for the
    rest, L the lcm of the moduli."""

    def test_floors_and_ceilings(self):
        self.assertEqual(verdict("forall n in Z: (n - 5) * (n - 6) >= 0"), ("proved", "integer_cells", (), ((5, 6),)))
        self.assertEqual(verdict("forall n in Z: (2*n - 1) * (2*n - 3) > 0"),
                         ("refuted", "counterexample", (("n", 1),), ()))
        self.assertEqual(verdict("forall n in Z: (3*n - 1) * (3*n - 2) > 0"),
                         ("proved", "integer_cells", (), ((0, 1),)))
        self.assertEqual(verdict("forall n in Z: n^2 != 2"), ("proved", "integer_cells", (), ((-2, -1, 1, 2),)))
        self.assertEqual(verdict("exists n in Z: 100*n^2 - 20*n + 1 = 0"), ("refuted", "integer_cells", (), ((0, 1),)))
        self.assertEqual(verdict("forall n in Z: 2*n != 2000007"),
                         ("proved", "integer_cells", (), ((1000003, 1000004),)))

    def test_integer_roots(self):
        self.assertEqual(verdict("exists n in Z: n^2 - 5*n + 6 = 0"), ("proved", "witness", (("n", 2),), ()))
        self.assertEqual(verdict("exists n in Z: 3*n = 10^18 + 2"),
                         ("proved", "witness", (("n", 333333333333333334),), ()))
        self.assertEqual(verdict("exists n in Z: 3*n = 10^18 + 1")[:3], ("refuted", "integer_cells", ()))

    def test_the_least_absolute_value_decides(self):
        self.assertEqual(verdict("forall n in Z: n^2 != 1000006000009"),
                         ("refuted", "counterexample", (("n", 1000003),), ()))
        self.assertEqual(verdict("exists n in Z: n^2 = 9"), ("proved", "witness", (("n", 3),), ()))
        self.assertEqual(verdict("forall n in Z: n^2 != 1000006000009 or n = 1000003"),
                         ("refuted", "counterexample", (("n", -1000003),), ()))

    def test_the_end_of_n(self):
        self.assertEqual(verdict("forall n in N: n > 0"), ("refuted", "counterexample", (("n", 0),), ()))
        self.assertEqual(verdict("forall n in N: n >= 0"), ("proved", "integer_cells", (), ((0,),)))
        self.assertEqual(verdict("exists n in N: n + 1 = 0"), ("refuted", "integer_cells", (), ((),)))
        self.assertEqual(verdict("forall n in N: n^2 != 1000006000009 or n = 1000003"),
                         ("proved", "integer_cells", (), ((1000003,),)))

    def test_the_ends_of_a_range(self):
        self.assertEqual(verdict("forall n in 4..10^15: n^2 > 4*n"), ("refuted", "integer_cells", (("n", 4),), ()))
        self.assertEqual(verdict("forall n in 5..10^15: n^2 > 4*n"), ("proved", "integer_cells", (), ((),)))
        self.assertEqual(verdict("exists n in -10^15..-7: n^2 = 49"), ("proved", "integer_cells", (("n", -7),), ()))
        self.assertEqual(verdict("forall n in -10^15..7: n <= 6"), ("refuted", "integer_cells", (("n", 7),), ()))
        self.assertEqual(verdict("forall n in 1..10^12: n != 999999999989"),
                         ("refuted", "integer_cells", (("n", 999999999989),), ()))
        self.assertEqual(verdict("forall n in 1..10^12: n^2 >= n"), ("proved", "integer_cells", (), ((1,),)))

    def test_periods(self):
        self.assertEqual(verdict("forall n in Z: n^13 % 2730 = n % 2730"), ("proved", "integer_cells", (), ((),)))
        self.assertEqual(verdict("forall n in Z: n^13 % 2731 = n % 2731"),
                         ("refuted", "counterexample", (("n", 2),), ()))
        self.assertEqual(verdict("exists n in N: n % 7 = 3 and n % 11 = 5"), ("proved", "witness", (("n", 38),), ()))
        self.assertEqual(verdict("forall n in Z: n % -3 <= 0"), ("proved", "integer_cells", (), ((),)))
        self.assertEqual(verdict("forall n in Z: n % 2 = 0 or n^2 >= 1"),
                         ("proved", "integer_cells", (), ((-1, 1),)))
        self.assertEqual(verdict("forall n in Z: n % 2 = 1 or n^2 >= 1"),
                         ("refuted", "counterexample", (("n", 0),), ()))
        self.assertEqual(verdict("forall n in 1..10^12: n^2 % 4 != 2"), ("proved", "integer_cells", (), ((),)))

    def test_a_large_period_is_not_tried(self):
        started = time.perf_counter()
        detail = undecided("forall n in Z: n % 1000000000 >= 0")
        self.assertIn("integer_cells", detail)
        self.assertLess(time.perf_counter() - started, FAST)


class SearchTests(unittest.TestCase):
    """The search over a head block with an infinite domain: small heights first, integers before fractions, the last
    binder fastest inside a shell; undefined and undecided points skipped."""

    def test_the_order(self):
        self.assertEqual(verdict("exists x in Q: 1 / x = 2"), ("proved", "witness", (("x", R(1, 2)),), ()))
        self.assertEqual(verdict("exists x in R: is_integer(2 * x) and not is_integer(x) and x > 2"),
                         ("proved", "witness", (("x", R(5, 2)),), ()))
        self.assertEqual(verdict("exists a in Z, b in Z: a * b = 6 and a + b = -5"),
                         ("proved", "witness", (("a", -2), ("b", -3)), ()))
        self.assertEqual(verdict("exists k in 3..5, x in Q: k * x = 1 and x < 1/3"),
                         ("proved", "witness", (("k", 4), ("x", R(1, 4))), ()))
        self.assertEqual(verdict("exists n in N: factorial(n) > 1000"), ("proved", "witness", (("n", 7),), ()))
        self.assertEqual(verdict("exists n in N: n > 1 and (2^n - 2) % n = 0 and not is_prime(n)"),
                         ("proved", "witness", (("n", 341),), ()))

    def test_undefined_points_are_skipped(self):
        self.assertEqual(verdict("forall x in R: x / x = 2"), ("refuted", "counterexample", (("x", 1),), ()))
        self.assertEqual(verdict("forall n in Z: (n / 2) % 2 = 0"), ("refuted", "counterexample", (("n", 2),), ()))
        self.assertEqual(verdict("exists x in Q: x^-2 = 4"), ("proved", "witness", (("x", R(1, 2)),), ()))
        self.assertEqual(verdict("exists n in Z: 1 / n = 1 / 2"), ("proved", "witness", (("n", 2),), ()))

    def test_unsupported_points_are_skipped(self):
        # An integer above trusted.primes.DETERMINISTIC_BELOW without a factor among the strong tests' bases: is_prime
        # of it is defined but not decided here.
        bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
        big = next(n for n in range(10 ** 30, 10 ** 30 + 1000) if all(n % p for p in bases))
        self.assertEqual(verdict(f"exists n in Z: n = -3 or (n < 0 and is_prime({big}))"),
                         ("proved", "witness", (("n", -3),), ()))
        detail = undecided(f"exists n in Z: n < 0 and is_prime({big})")
        self.assertEqual(searched(detail), SEARCH_POINTS)
        self.assertIn(f"({SEARCH_POINTS // 2 - 1} not decided)", detail)  # 0, 1, -1, ..., 1023, -1023, 1024

    def test_the_record_says_what_was_searched(self):
        detail = undecided("forall x in R: x / x = 1")
        self.assertEqual(searched(detail), SEARCH_POINTS)
        self.assertIn("1 undefined", detail)
        detail = undecided("forall a in R, b in R: a^2 + b^2 >= 2*a*b")
        self.assertEqual(searched(detail), SEARCH_POINTS)
        self.assertIn("R", detail)

    def test_the_search_takes_an_eighth_of_the_work_left(self):
        detail = undecided("forall a in R, b in R: a^2 + b^2 >= 2*a*b", ComputationLimits(max_work=8_000))
        self.assertLess(searched(detail), 1_000)
        self.assertGreater(searched(detail), 100)

    def test_an_inner_range_counts_against_the_eighth(self):
        """A point's inner ranges are charged whole before their loops: the search takes no point whose inner ranges
        alone would carry it past an eighth of the work left, and the record counts one point in the singular."""
        detail = undecided("exists n in Z: forall k in 1..150000: n // 1 + k != 0 and n > 10^6")
        self.assertIn("the search evaluated 1 point of n in Z,", detail)
        detail = undecided("exists n in Z: forall k in 1..1900000: n // 1 + k != 0 and n > 10^6")
        self.assertIn("the search evaluated 0 points of n in Z,", detail)

    def test_inner_quantifiers(self):
        self.assertEqual(verdict("exists n in N: n > 20 and not (exists d in 2..30: d divides n and d < n)"),
                         ("proved", "witness", (("n", 23),), ()))
        detail = undecided("forall n in N: exists d in 1..3: d * n >= n")
        self.assertEqual(searched(detail), SEARCH_POINTS)
        detail = undecided("forall x in R: exists y in R: y > x")
        self.assertIn("y ranges over R", detail)


class OrderTests(unittest.TestCase):
    """The producer's order: the finite path for an empty head block and a range head block that the budget scans,
    then polynomial_identity, the cell methods, and the search or the scan by blocks."""

    def test_the_finite_path_is_unchanged(self):
        self.assertEqual(verdict("1 + 1 = 2"), ("proved", "evaluation", (), ()))
        self.assertEqual(verdict("forall n in 1..100: n^2 >= n"), ("proved", "exhaustion", (), ()))
        self.assertEqual(verdict("forall a in -3..3, b in -3..3: (a + b)^2 = a^2 + 2*a*b + b^2"),
                         ("proved", "exhaustion", (), ()))
        self.assertEqual(verdict("forall n in 4..1000: n^2 > 4*n"), ("refuted", "counterexample", (("n", 4),), ()))
        undecided("forall n in 1..3: exists m in Z: m > n")
        undecided("not (exists n in Z: n = 1 / 0)")
        with self.assertRaises(InvalidInput):
            produce("forall n in 0..10: n / n = 2")

    def test_a_long_range_takes_the_methods(self):
        self.assertEqual(verdict("forall n in 1..10^12: n^2 >= n"), ("proved", "integer_cells", (), ((1,),)))
        self.assertEqual(verdict("exists n in 1..10^30: is_prime(n) and n > 10"),
                         ("proved", "witness", (("n", 11),), ()))
        with self.assertRaises(ResourceLimitError):
            produce("forall n in 1..10^30: is_square(n * n)", ComputationLimits(max_work=100_000))

    def test_identity_before_cells(self):
        self.assertEqual(verdict("forall x in R: (x + 1)^2 = x^2 + 2*x + 1"), ("proved", "polynomial_identity", (), ()))
        self.assertEqual(verdict("forall n in Z: n^3 - n = (n - 1) * n * (n + 1)"),
                         ("proved", "polynomial_identity", (), ()))
        self.assertEqual(verdict("forall x in R: x^2 = x")[:2], ("refuted", "counterexample"))

    def test_cells_before_the_search(self):
        self.assertEqual(verdict("forall x in R: x^2 != 2")[1], "real_cells")
        self.assertEqual(verdict("forall n in Z: n^2 >= n")[1], "integer_cells")

    def test_determinism_across_hash_seeds(self):
        texts = ["forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "exists x in Q: 1 / x = 2",
                 "forall n in Z: n^2 != 1000006000009", "forall x in R: x^4 + x + 0.4724 > 0",
                 "forall a in R, b in R: (a + b)^2 = a^2 + b^2", "forall x in R: x / x = 1",
                 "forall n in Z: n % 2 = 0 or n^2 >= 1", "exists a in Z, b in Z: a * b = 6 and a + b = -5"]
        program = ("import sys\nfrom mathforge.claims import parse_claim\nfrom mathforge.kernels.claims import engine\n"
                   "from mathforge.limits import computation\n"
                   "for text in sys.argv[1:]:\n"
                   "    with computation(fresh=True):\n"
                   "        print(repr(engine.produce('check_claim', {'claim': parse_claim(text)})))\n")
        outputs = []
        for seed in ("0", "4242"):
            environment = dict(os.environ, PYTHONPATH=str(Path(mathforge.__file__).resolve().parents[1]),
                               PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=seed)
            completed = subprocess.run([sys.executable, "-c", program, *texts], env=environment, capture_output=True,
                                       text=True, timeout=300)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            outputs.append(completed.stdout)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(len(outputs[0].splitlines()), len(texts))


class UndefinedTests(unittest.TestCase):
    """Kleene's strong three-valued logic over infinite domains: an undefined point never becomes a verdict."""

    def test_no_verdict(self):
        for text in ("forall x in R: x / x = 1", "exists x in R: x / x = 2", "forall x in R: 1 / 0 = 1 or x^2 >= 0",
                     "forall x in R: x^(1/2) >= 0", "forall x in R: x^-1 * x = 1", "forall n in Z: n % 0 = 0",
                     "forall x in R: x / 0 = x / 0", "forall x in R: x / (1 - 1) = 1",
                     "forall x in R: 1 / x > 0 or x <= 0", "forall x in R: x^2 >= 0 or 1 / 0 = 1"):
            with self.subTest(text):
                undecided(text)

    def test_a_defined_point_decides(self):
        self.assertEqual(verdict("forall x in R: x / x = 2"), ("refuted", "counterexample", (("x", 1),), ()))
        with self.assertRaises(InvalidInput):
            produce("forall n in 0..10: n / n = 2")


class FixtureTests(unittest.TestCase):
    """The adversarial fixture: every claim that must be decided gets its truth, a claim without a truth gets no
    verdict, and every claim ends within two seconds."""

    def test_the_fixture(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        # The fixture's levels besides "never", in order: the claims that the scans decide, then those that the
        # methods and the search must decide.
        scanned, decided_here = sorted({entry["decide"] for entry in data["claims"]} - {"never"})
        decided = 0
        for entry in data["claims"]:
            if entry["decide"] == scanned:
                continue
            text, truth = entry["text"], entry["truth"]
            with self.subTest(entry["id"], text=text):
                started = time.perf_counter()
                try:
                    value, _ = produce(text)
                except (InvalidInput, ResourceLimitError) as error:
                    value = error
                self.assertLess(time.perf_counter() - started, FAST)
                if type(value) is ClaimVerdict:
                    self.assertIsNotNone(truth, value)
                    self.assertEqual(value.status, "proved" if truth else "refuted", value)
                    decided += 1
                elif entry["decide"] == decided_here:
                    self.assertIsNone(truth, value)
                if type(value) is ResourceLimitError:
                    self.assertNotEqual(entry["decide"], decided_here, value)
        self.assertGreaterEqual(decided, 195)


def work_of_both(text):
    """(value, producer's work, checker's work or None): the producer in a fresh budget of the default limits, the
    independent checker in a fresh budget whose max_work is exactly the work that the producer spent (None when it
    runs out of it, with the producer's value still accepted under the default limits)."""
    from mathforge.certify.logic.claims import check_operation  # The checker, run here on the producer's value.
    args = {"claim": parse_claim(text)}
    with support.registered(family), computation(ComputationLimits(), fresh=True) as producing:
        value, evidence = engine.produce("check_claim", args)
    if type(value) is not ClaimVerdict:
        return value, producing.work, None
    try:
        with computation(ComputationLimits(max_work=producing.work), fresh=True) as checking:
            accepted = check_operation("check_claim", args, value, evidence)
    except ResourceLimitError:
        return value, producing.work, None
    assert accepted, text
    return value, producing.work, checking.work


class VerificationBudgetTests(unittest.TestCase):
    """The budget that produces a verdict pays for its verification: the producer charges, before it answers, what
    the independent recomputation of a cell verdict costs beyond its own work (the rationality test of each deciding
    irrational point over the samples around it, the Sturm chains of the integer cells' gaps), and leaves a claim
    without a verdict when that does not fit the work left."""

    def assert_fits(self, text, method):
        value, produced, checked = work_of_both(text)
        self.assertIs(type(value), ClaimVerdict, (text, value))
        self.assertEqual(value.method, method, text)
        self.assertIsNotNone(checked, f"{text}: the checker needs more than the producer's {produced} units")
        self.assertLessEqual(checked, produced, text)

    def test_rationality_tests_with_a_long_leading_coefficient(self):
        for text in ("forall x in Q: 10^400*x^2 - (10^400 + 1) != 0", "forall x in Q: 10^800*x^2 - (10^800 + 1) != 0",
                     "exists x in Q: 10^150*x^2 = 10^150 + 1", "forall x in Q: 10^900*x^2 - (10^900 + 1) != 0",
                     "forall x in Q: (10^120*x^2 - (10^120 + 1)) * (10^120*x^2 - (10^120 + 3)) != 0"):
            with self.subTest(text):
                self.assert_fits(text, "real_cells")

    def test_an_irrational_witness_over_r(self):
        self.assert_fits("forall x in R: (10^300*x^2 - (10^300 + 1)) * (x^2 - 3) != 0", "real_cells")

    def test_master_polynomials_without_real_roots(self):
        for text in ("exists x in R: -(3*x*x + 9)^2 >= 0 or -3*(2*x^2 + 8 + x)^3 > 0",
                     "forall t in R: not ((t*t + 16)*t*t + 64 >= 0) or not ((3*t*t + 6)^2 < 0)",
                     "exists y in R: ((9*y*y + 36)*y*y + 27)^2 < 0",
                     "forall t in Q: 4*t^4 + 8*t^2 + 4 != 0 or (3*t + 6) * (5 + 8*t + 5*t^2) * (3*t*t + 5) * 2 = 0"):
            with self.subTest(text):
                self.assert_fits(text, "real_cells")

    def test_the_gaps_of_a_polynomial_of_degree_64(self):
        self.assert_fits("forall n in Z: n^64 - 3*n^63 + 7 != 0", "integer_cells")
        self.assert_fits("forall n in N: n^64 - 3*n^63 + 7 != 0", "integer_cells")

    def test_subresultant_chains_with_a_long_leading_coefficient(self):
        """The verifier's Sturm chains (subresultants, whose coefficients outgrow those of a primitive sequence when
        the leading coefficient is long) on each gap of more than one integer."""
        a, b = 7 * 10 ** 300 + 1, 9 * 10 ** 299 + 7
        for text in (f"forall n in -7..10^40: ({a}*n^2 - ({a} + 3)) * (n^2 + 4) != 0",
                     f"forall n in -7..10^40: ({a}*n^4 + {b}*n^2 >= -6) implies "
                     f"(({b}*n^2 - ({b} + 3)) * (n^2 - 2) != 0 or {a}*n^2 + {b}*n < 2)",
                     f"forall n in Z: ({b}*n^2 - ({b} + 5)) * (n^2 - 2) = 0 implies {a}*n^2 + {b} != 1"):
            with self.subTest(text):
                self.assert_fits(text, "integer_cells")

    def test_no_verification_runs_out_of_its_budget(self):
        """Under the default limits, a verdict whose verification would need more work than the limits give is not
        given: the claim is left without a conclusion that names the method, or it gets a verified value."""
        for text, method in (("forall x in Q: x^2 != 2 + 1/10^1000", "real_cells"),
                             ("exists x in Q: 10^1000*x^2 = 10^1000 + 1", "real_cells"),
                             ("forall x in Q: (10^150*x^2 - (10^150 + 1)) * (10^150*x^2 - (10^150 + 3)) != 0 and "
                              "10^150*x^2 - (10^150 + 5) != 0", "real_cells")):
            with self.subTest(text):
                result = mathforge.operations.check_claim(parse_claim(text))
                self.assertIsNone(result.error, result.error)
                if result.value is not None:
                    self.assertTrue(mathforge.verify(result).verified)
                else:
                    self.assertIn(f"{method} gives no verdict: its verification needs about",
                                  result.deferred.reason.detail)


class CutTests(unittest.TestCase):
    """The cut of the line: integer_cells finds the floors and ceilings of each polynomial's roots on its own, and
    real_cells takes the roots of the atoms of degree 1 apart from the master polynomial, so that many atoms of small
    degree, or roots of a thousand digits, stay within the budget."""

    def test_many_atoms_of_degree_one_over_r(self):
        atoms = [f"x != {j}/2 + 1/7" for j in range(64)]
        self.assertEqual(verdict("forall x in R: " + balanced(atoms, "and"))[:3],
                         ("refuted", "counterexample", (("x", R(1, 7)),)))
        self.assertEqual(verdict("forall x in R: " + balanced(atoms[1:], "and") + " or x < 1"),
                         ("refuted", "counterexample", (("x", R(8, 7)),), ()))
        status, method, witness, (cuts, samples) = verdict("forall x in R: " + balanced(atoms[::-1][1:], "or"))
        self.assertEqual((status, method, witness), ("proved", "real_cells", ()))
        self.assertEqual(cuts, tuple(R(7 * j + 2, 14) for j in range(63)))
        self.assertEqual(len(samples), 64)

    def test_roots_of_degree_one_inside_an_isolating_interval(self):
        """Roots of degree 1 just below and just above the square root of 2: the root keeps its place between them,
        and an atom of degree 1 keeps its sign there, even where its root ends the root's interval."""
        self.assertEqual(verdict("forall x in R: x^2 != 2 or 10000*x != 14142 and 10000*x != 14143"),
                         ("proved", "real_cells", (), ((R(7071, 5000), R(14143, 10000)),
                                                       (R(-2), R(0), R(239, 169), R(99, 70), R(2)))))
        self.assertEqual(verdict("forall x in R: x^2 != 2 or 10000*x < 14142 or 10000*x > 14143")[:3],
                         ("refuted", "real_cells", (("x", RealAlgebraicRoot((-2, 0, 1), 1)),)))
        self.assertEqual(verdict("forall x in Q: x^2 != 2 or 10000*x < 14142 or 10000*x > 14143")[:3],
                         ("proved", "real_cells", ()))
        self.assertEqual(verdict("forall x in R: (2*x - 1) * (x^2 - 2) != 0 or 2*x = 1 or x < 0")[:3],
                         ("refuted", "real_cells", (("x", RealAlgebraicRoot((-2, 0, 1), 1)),)))
        self.assertEqual(verdict("forall x in R: (2*x - 1) * (x^2 - 2) != 0 or 2*x = 1 or x^2 = 2"),
                         ("proved", "real_cells", (), ((R(1, 2),), (R(-2), R(0), R(1), R(2)))))

    def test_many_atoms_on_a_long_range(self):
        atoms = ["n < 5"] + [f"2*n != {-(2 * j + 1)}" for j in range(54)]
        self.assertEqual(verdict("forall n in 1..10^5: " + balanced(atoms, "and"))[:3],
                         ("refuted", "integer_cells", (("n", 5),)))
        self.assertEqual(verdict("forall n in 1..10^30: " + balanced(atoms[:50], "and"))[:3],
                         ("refuted", "integer_cells", (("n", 5),)))

    def test_sixty_four_atoms_over_z(self):
        status, method, witness, (breakpoints,) = verdict(
            "forall n in Z: " + balanced([f"2*n != {2 * j + 1}" for j in range(64)], "and"))
        self.assertEqual((status, method, witness), ("proved", "integer_cells", ()))
        self.assertEqual(breakpoints, tuple(range(0, 65)))

    def test_roots_of_a_thousand_digits(self):
        big = 10 ** 1000
        self.assertEqual(verdict("forall n in Z: (n - 10^1000) * (n + 10^1000) != 1"),
                         ("proved", "integer_cells", (), ((-big - 1, -big, big, big + 1),)))
        self.assertEqual(verdict("forall n in Z: (10^1000*n - 1) * (10^1000*n + 1) != 0"),
                         ("proved", "integer_cells", (), ((-1, 0, 1),)))
        self.assertEqual(verdict("exists n in Z: n^2 = 10^2000"), ("proved", "witness", (("n", big),), ()))
        self.assertEqual(verdict("forall n in N: n^3 != 10^3000 + 1"),
                         ("proved", "integer_cells", (), ((big, big + 1),)))
        self.assertEqual(verdict("forall x in Q: 4*x^2 != 9*10^2000")[:3],
                         ("refuted", "counterexample", (("x", -3 * big // 2),)))


class FastBody:
    """A body of the classes RC or IC, read here for fast exact evaluation: each sign atom t rel u (a comparison
    without mod) as an integer polynomial with the sign of t - u, interpolated from the reference's exact values; each
    periodic atom evaluated on ints by the tree; the connectives over them."""

    def __init__(self, body, name):
        self.name = name
        self.polynomials = []  # the sign atoms' integer polynomials, in order
        self.tree = self.read(body)

    def read(self, node):
        head = node.head
        if head in ("true", "false"):
            return (head,)
        if head in ("not", "and", "or", "implies", "iff"):
            return (head, *(self.read(part) for part in node.parts))
        if head in ("eq", "ne", "lt", "le", "gt", "ge") and not contains_head(node, "mod"):
            left, right = interpolate(node.parts[0], self.name), interpolate(node.parts[1], self.name)
            size = max(len(left), len(right))
            difference = [(left[k] if k < len(left) else 0) - (right[k] if k < len(right) else 0)
                          for k in range(size)]
            while difference and difference[-1] == 0:
                difference.pop()
            scale = lcm(1, *(c.denominator for c in difference))
            self.polynomials.append(tuple(int(c * scale) for c in difference))
            return ("sign", head, len(self.polynomials) - 1)
        return ("periodic", node)

    def value(self, point):
        """The body's truth at a rational point (an int for the periodic atoms)."""
        numerator, denominator = point.numerator, point.denominator
        signs = []
        for polynomial in self.polynomials:
            total, power = 0, 1
            for coefficient in reversed(polynomial):
                total = total * numerator + coefficient * power
                power *= denominator
            signs.append((total > 0) - (total < 0))
        return self.walk(self.tree, signs, numerator)

    def walk(self, tree, signs, n):
        kind = tree[0]
        if kind in ("true", "false"):
            return kind == "true"
        if kind == "not":
            return not self.walk(tree[1], signs, n)
        if kind in ("and", "or", "implies", "iff"):
            a, b = self.walk(tree[1], signs, n), self.walk(tree[2], signs, n)
            return {"and": a and b, "or": a or b, "implies": (not a) or b, "iff": a == b}[kind]
        if kind == "sign":
            sign = signs[tree[2]]
            return {"eq": sign == 0, "ne": sign != 0, "lt": sign < 0, "le": sign <= 0, "gt": sign > 0,
                    "ge": sign >= 0}[tree[1]]
        return ref_formula(tree[1], {self.name: n})

    def bound(self):
        """An integer above the absolute value of every real root of a nonconstant sign polynomial."""
        return max([cauchy(p) for p in self.polynomials if len(p) > 1], default=1)


class IntegerDifferentialTests(unittest.TestCase):
    """Random IC bodies over Z, N and long ranges against brute force on a window proven wide enough: beyond the
    Cauchy bound B of every sign atom polynomial the signs are constant, and the periodic atoms repeat with the lcm L
    of their moduli, so the integers of [-(B + L), B + L] in the domain meet every value that the body takes there."""

    def test_against_brute_force(self):
        rng = random.Random(20261216)
        compared = draws = decided_by = 0
        methods = set()
        while compared < 2000 and draws < 6000:
            draws += 1
            quantifier = rng.choice(("forall", "exists"))
            domain = rng.choice(("Z", "Z", "N", "N", "-10^12..10^12", "0..10^15", "-7..10^14"))
            text = generators.ic_claim(rng, quantifier=quantifier, domain=domain, atoms=rng.randint(1, 3),
                                       degree=rng.randint(1, 2), modulus=rng.choice((2, 3, 6)))
            claim = parse_claim(text)
            (binder,), body = split(claim)
            fast = FastBody(body, "n")
            reach = fast.bound() + lcm(1, *moduli(body)) + 1
            if reach > 300:
                continue
            low, high = -reach, reach
            if binder.domain == "N":
                low = 0
            elif binder.domain == "range":
                low, high = max(low, binder.low), min(high, binder.high)
            truth = [fast.value(Fraction(n)) for n in range(low, high + 1)]
            holds = all(truth) if quantifier == "forall" else any(truth)
            with self.subTest(text=text):
                value, evidence = produce(text)
                self.assertIs(type(value), ClaimVerdict, value)
                self.assertEqual(value.status, "proved" if holds else "refuted")
                methods.add(value.method)
                if value.witness:
                    ((name, point),) = value.witness
                    self.assertIs(type(point), int)
                    self.assertTrue(decides(quantifier, body, ((name, point),)))
                    if binder.domain == "N":
                        self.assertGreaterEqual(point, 0)
                    elif binder.domain == "range":
                        self.assertTrue(binder.low <= point <= binder.high)
                        self.assertEqual(value.method, "integer_cells")
                    else:
                        self.assertIn(value.method, ("counterexample", "witness"))
                else:
                    self.assertIn(value.method, ("integer_cells", "polynomial_identity"))
                    if value.method == "integer_cells":
                        (breakpoints,) = evidence
                        self.assertTrue(all(type(b) is int for b in breakpoints))
                        self.assertTrue(all(a < b for a, b in zip(breakpoints, breakpoints[1:])))
                compared += 1
                decided_by += value.method == "integer_cells"
        self.assertGreaterEqual(compared, 2000)
        self.assertGreater(decided_by, 500)
        self.assertLessEqual({"integer_cells", "counterexample", "witness"}, methods)


class RealDifferentialTests(unittest.TestCase):
    """Random RC bodies over R and Q, their verdicts checked against exact evaluation on a dense rational sample: the
    multiples of 1/8 up to the Cauchy bound, every rational root of an atom polynomial with rationals 10^-6 on each
    side, and rationals close on both sides of every sign change. A body decided everywhere agrees with every sample,
    a sample that decides the quantifier forbids such a verdict, a rational point of a verdict decides the body, and a
    root of a verdict by real_cells decides it, by exact signs of the atom polynomials there."""

    def test_against_dense_samples(self):
        rng = random.Random(161220)
        compared = draws = 0
        forms = set()
        while compared < 2000 and draws < 6000:
            draws += 1
            quantifier = rng.choice(("forall", "exists"))
            domain = rng.choice(("R", "Q"))
            text = generators.rc_claim(rng, quantifier=quantifier, domain=domain, atoms=rng.randint(1, 3),
                                       degree=rng.randint(1, 3))
            claim = parse_claim(text)
            (binder,), body = split(claim)
            fast = FastBody(body, "x")
            bound = fast.bound()
            if bound > 100:
                continue
            with self.subTest(text=text):
                value, evidence = produce(text)
                self.assertIs(type(value), ClaimVerdict, value)
                compared += 1
                forms.add((value.method, bool(value.witness)))
                wanted = quantifier == "exists"
                deciding = [point for point in self.samples(fast.polynomials, bound) if fast.value(point) is wanted]
                everywhere = value.status == ("refuted" if wanted else "proved")
                if everywhere:
                    self.assertEqual(deciding, [], value)
                    self.assertIn(value.method, ("real_cells", "polynomial_identity"))
                    self.assertEqual(value.witness, ())
                elif value.method == "real_cells":
                    self.assertEqual(domain, "R")
                    ((name, root),) = value.witness
                    self.assertIs(type(root), RealAlgebraicRoot)
                    self.assertTrue(self.decides_at_root(fast, root, wanted))
                else:
                    self.assertIn(value.method, ("counterexample", "witness"))
                    ((name, point),) = value.witness
                    self.assertTrue(canonical(point), point)
                    self.assertTrue(decides(quantifier, body, ((name, as_fraction(point)),)))
        self.assertGreaterEqual(compared, 2000)
        self.assertLessEqual({("real_cells", False), ("real_cells", True), ("counterexample", True),
                              ("witness", True)}, forms)

    @staticmethod
    def samples(polynomials, bound):
        points = {Fraction(k, 8) for k in range(-8 * bound, 8 * bound + 1)}
        for polynomial in polynomials:
            if len(polynomial) < 2:
                continue
            for root in RealDifferentialTests.rational_roots(polynomial):
                points |= {root, root - Fraction(1, 10 ** 6), root + Fraction(1, 10 ** 6)}
        ordered = sorted(points)
        for polynomial in polynomials:
            if len(polynomial) < 2:
                continue
            for left, right in zip(ordered, ordered[1:]):
                a, b = sign_of(polynomial, left), sign_of(polynomial, right)
                if a and b and a != b:
                    for _ in range(40):
                        middle = (left + right) / 2
                        if sign_of(polynomial, middle) == a:
                            left = middle
                        else:
                            right = middle
                    points |= {left, right}
        return sorted(points)

    @staticmethod
    def rational_roots(polynomial):
        """The rational roots of an integer polynomial, by the rational root theorem (0 first divided out)."""
        roots = []
        while polynomial and polynomial[0] == 0:
            roots.append(Fraction(0))
            polynomial = polynomial[1:]
        if len(polynomial) < 2:
            return roots
        for numerator in divisors(polynomial[0]):
            for denominator in divisors(polynomial[-1]):
                for candidate in (Fraction(numerator, denominator), Fraction(-numerator, denominator)):
                    if sign_of(polynomial, candidate) == 0 and candidate not in roots:
                        roots.append(candidate)
        return roots

    @staticmethod
    def decides_at_root(fast, root, wanted):
        """Whether the body decides the quantifier at an irrational root: each sign atom's sign there by
        mathforge.algebraic.sign_at, exact, then the connectives."""
        signs = []
        for polynomial in fast.polynomials:
            coefficients = tuple(Rational(c) for c in polynomial) or (Rational(0),)
            signs.append(algebraic_sign(Polynomial(coefficients, ROOT_VARIABLE), root))
        return fast.walk(fast.tree, signs, None) is wanted


def divisors(n):
    """The positive divisors of a nonzero integer, by trial division up to its square root."""
    n = abs(n)
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + large[::-1]


class LayoutTests(unittest.TestCase):
    """This module loads when the suite is discovered from the tests directory as well."""

    def test_the_module_loads_when_discovered_from_the_tests_directory(self):
        tests = Path(__file__).resolve().parents[2]
        environment = dict(os.environ, PYTHONPATH=str(Path(mathforge.__file__).resolve().parents[1]),
                           PYTHONDONTWRITEBYTECODE="1")
        program = ("import sys, unittest\nloader = unittest.TestLoader()\n"
                   "count = loader.discover(sys.argv[1], pattern='test_decide.py').countTestCases()\n"
                   "print(count, len(loader.errors))\n"
                   "for error in loader.errors:\n    print(error, file=sys.stderr)\n")
        completed = subprocess.run([sys.executable, "-c", program, str(tests)], cwd=tests.parent, env=environment,
                                   capture_output=True, text=True, timeout=300)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        count, errors = completed.stdout.split()
        self.assertEqual(errors, "0", completed.stderr)
        self.assertGreater(int(count), 20)


if __name__ == "__main__":
    unittest.main()
