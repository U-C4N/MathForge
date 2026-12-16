"""The checker of the logic family over infinite domains: polynomial_identity, real_cells, integer_cells, and the
counterexamples and witnesses of a head block that binds a name in N, Z, Q or R.

Every verdict here is built by hand, with evidence written out by hand or computed by the tests' own reference in
plain Python (fractions.Fraction polynomials, Sturm sequences and bisection), which shares no code with the checker.
Correct verdicts are accepted, at least three of every method and form; every corruption that the review names is
rejected: a missing or an extra sample, a cut that is no root, breakpoints that skip a root or leave the domain, a
RealAlgebraicRoot of the wrong index or polynomial, a value outside its domain or not in its one canonical form
(Rational(2, 1), a bool, a float), the evidence of another claim and the status flipped. Zero and constant atoms, Q
against R, Z against R and undefined terms get accepted and rejected verdicts of their own, and the budget traps stop
before their work. A brute-force cross-check draws seeded claims of the classes (tests/v10/claims/generators.py),
decides each with the reference, and requires the checker to accept the reference's verdict with its evidence and to
reject it with the status flipped.
"""

from __future__ import annotations

from fractions import Fraction
from math import ceil, floor, gcd
import random
import time
import unittest

from mathforge.algebraic import RealAlgebraicRoot
from mathforge.areas.logic.claims import ClaimNode, ClaimVariable, ClaimVerdict
from mathforge.certify.logic import claims as checker
from mathforge.certify.logic import interpret
from mathforge.claims import parse_claim
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.model import Rational
from mathforge.trusted import claims as trusted

from . import generators


def forge(cls, **fields):
    """A record of cls made without __init__, so without the checks of __post_init__."""
    record = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(record, name, value)
    return record


def q(value) -> Rational:
    """A canonical Rational of an int, a Fraction or a decimal string."""
    value = Fraction(value)
    return Rational(value.numerator, value.denominator)


def qs(*values) -> tuple:
    return tuple(q(value) for value in values)


def point(value):
    """The canonical form of a value of Q or R: an int when it is an integer, a Rational otherwise."""
    value = Fraction(value)
    return value.numerator if value.denominator == 1 else Rational(value.numerator, value.denominator)


def forged_rational(numerator, denominator):
    """A Rational made without its constructor, holding whatever it is given."""
    value = object.__new__(Rational)
    Rational.__dict__["numerator"].__set__(value, numerator)
    Rational.__dict__["denominator"].__set__(value, denominator)
    return value


def verdict(text, status, method, witness=()):
    return ClaimVerdict(parse_claim(text), status, method, witness)


def forged(text, status, method, witness=()):
    return forge(ClaimVerdict, claim=parse_claim(text), status=status, method=method, witness=witness)


def flipped(value):
    """The verdict with the other status, made without __post_init__."""
    fields = dict(vars(value))
    fields["status"] = "refuted" if fields["status"] == "proved" else "proved"
    return forge(ClaimVerdict, **fields)


def check(value, evidence=(), claim=None):
    """The checker's answer on check_claim; the request's claim is the value's own unless given."""
    claim = vars(value)["claim"] if claim is None else claim
    return checker.check_operation("check_claim", {"claim": claim}, value, evidence)


def root(coefficients, index):
    return RealAlgebraicRoot(tuple(coefficients), index)


def work(function, limits=None):
    """The work that function() charges to a budget of its own."""
    with computation(limits, fresh=True) as budget:
        function()
        return budget.work


def balanced(factors) -> str:
    """The text of a product of the factors as a balanced tree, so that sixteen of them stay within the depth limit."""
    if len(factors) == 1:
        return factors[0]
    middle = len(factors) // 2
    return f"({balanced(factors[:middle])}) * ({balanced(factors[middle:])})"


SQRT2 = (-2, 0, 1)


class CheckerCase(unittest.TestCase):
    def assertAccepted(self, value, evidence=()):
        self.assertIs(check(value, evidence), True)
        self.assertIs(check(value, evidence, claim=parse_claim(_text(value))), True)  # An equal claim, another object.
        self.assertIs(check(flipped(value), evidence), False)

    def assertRejected(self, value, evidence=()):
        self.assertIs(check(value, evidence), False)

    def assertStops(self, value, evidence=(), limits=None):
        start = time.perf_counter()
        with computation(limits, fresh=True):
            with self.assertRaises(ResourceLimitError):
                check(value, evidence)
        self.assertLess(time.perf_counter() - start, 2.0)


def _text(value):
    from mathforge.claims import claim_text
    return claim_text(vars(value)["claim"])


# ---------------------------------------------------------------------------------------------------------------
# polynomial_identity

IDENTITIES = (
    "forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2",
    "(a + b)^2 = a^2 + 2*a*b + b^2",
    "forall x in Q: (x + 0.5)^2 = x^2 + x + 0.25",
    "forall n in Z: (n + 1)^3 - n^3 = 3*n^2 + 3*n + 1",
    "forall n in N, m in N: (n + m)^2 = n^2 + m^2 + 2*n*m",
    "forall x in Q, n in Z: (x - n) * (x + n) = x^2 - n^2",
    "forall x in R: (x^2 - 1) / 2 + 1 / 2 = x^2 / 2",
    "forall x in R: x / 3 * 3 = x",
    "forall x in R: (x + 1) / (1 + 1) = x / 2 + 0.5",
    "forall x in R: x^0 = 1",
    "forall x in R: 2 + 2 = 4",
    "forall a in 1..10^9, b in 1..10^9: (a + b)^2 = a^2 + 2*a*b + b^2",
    "forall n in -10^15..10^15: n^3 - n = (n - 1) * n * (n + 1)",
    "forall n in 0..1, x in R: (n + x)^2 = n^2 + 2*n*x + x^2",
    "forall n in 5..1: n^2 = n * n",
    "forall x in R: (x + 1)^20 = (x^2 + 2*x + 1)^10",
    "forall a in R, b in R, c in R: (a + b + c)^3 = a^3 + b^3 + c^3 + 3*(a + b)*(b + c)*(c + a)",
    "forall x in R: x - x = 0",
)
NON_IDENTITIES = (
    "exists x in R: x + 1 != 1 + x",
    "exists a in Z, b in Z: a * b != b * a",
    "exists x, y in Q: (x - y)^2 != x^2 - 2*x*y + y^2",
    "exists n in N: n * (n + 1) / 2 != (n^2 + n) / 2",
    "exists n in 1..10^12: (n + 1)^2 != n^2 + 2*n + 1",
)


class PolynomialIdentityTests(CheckerCase):
    def test_identities_are_proved(self):
        for text in IDENTITIES:
            with self.subTest(text=text):
                self.assertAccepted(verdict(text, "proved", "polynomial_identity"))

    def test_an_exists_of_a_non_identity_is_refuted(self):
        for text in NON_IDENTITIES:
            with self.subTest(text=text):
                self.assertAccepted(verdict(text, "refuted", "polynomial_identity"))

    def test_what_is_no_identity_is_rejected(self):
        for text in ("forall x in R: x^2 = x", "forall a in R, b in R: (a + b)^2 = a^2 + b^2",
                     "forall x in R: (x + 1)^20 = (x^2 + 2*x + 2)^10", "forall x in R: 2 + 2 = 5",
                     "forall n in 5..1: n^2 = n", "forall x, y in R: x * y = y * x + 1/1000",
                     "forall a in R, b in R, c in R: a^3 + b^3 + c^3 - 3*a*b*c = "
                     "(a + b + c) * (a^2 + b^2 + c^2 - a*b - b*c + c*a)"):
            with self.subTest(text=text):
                self.assertRejected(verdict(text, "proved", "polynomial_identity"))
        for text in ("exists a in Z, b in Z: a - b != b - a", "exists x in R: x^2 != x"):
            with self.subTest(text=text):
                self.assertRejected(verdict(text, "refuted", "polynomial_identity"))

    def test_the_body_is_one_equation_of_polynomial_terms(self):
        """Only forall ...: p = q and exists ...: p != q, with p and q of the class P, whatever the claim's truth."""
        for text in ("forall x in R: x = x and true", "forall x in R: not (x != x)", "forall x in R: x != x + 1",
                     "forall x in R: abs(x) = abs(x)", "forall x in R: x / x = 1", "forall x in R: x / x = x / x",
                     "forall x in R: x / (1 - 1) = x / (1 - 1)", "forall x in R: x^(1/2) = x^(1/2)",
                     "forall x in R: x^-1 = x^-1", "forall x in R: x^(1 + 1) = x^2", "forall n in Z: n % 2 = n % 2",
                     "forall x in R: floor(x) = floor(x)", "forall x in R: min(x, 1) = min(x, 1)",
                     "forall x in R: x <= x", "forall n in 1..3: exists m in 1..3: n = n",
                     "forall x in R: x / (1/0) = 0"):
            with self.subTest(text=text):
                self.assertRejected(forged(text, "proved", "polynomial_identity"))
        for text in ("exists x in R: x = x + 1", "exists x in R: x / x != 1", "exists x in R: not (x = x)"):
            with self.subTest(text=text):
                self.assertRejected(forged(text, "refuted", "polynomial_identity"))

    def test_the_form_of_the_verdict(self):
        text = "forall x in R: (x + 1)^2 = x^2 + 2*x + 1"
        self.assertAccepted(verdict(text, "proved", "polynomial_identity"))
        for evidence in ((), ((), ()), ((),), [], None, (0,)):
            with self.subTest(evidence=evidence):
                self.assertIs(check(verdict(text, "proved", "polynomial_identity"), evidence), evidence == ())
        self.assertRejected(forged(text, "refuted", "polynomial_identity"))
        self.assertRejected(forged(text, "proved", "polynomial_identity", (("x", 0),)))
        self.assertRejected(forged("1 + 1 = 2", "proved", "polynomial_identity"))
        self.assertRejected(forged("exists x in R: x + 1 != 1 + x", "proved", "polynomial_identity"))
        self.assertIs(check(verdict(text, "proved", "polynomial_identity"),
                            claim=parse_claim("forall x in R: (x + 1)^2 = x^2 + 2*x + 2")), False)

    def test_the_grid_is_evaluated_and_charged(self):
        text = "forall x, y in R: (x + y)^2 = x^2 + 2*x*y + y^2"  # degree bounds 2 and 2: 9 points
        cost = trusted.body_cost(trusted.body_nodes(parse_claim(text).body.parts[1].parts[1]))
        value = verdict(text, "proved", "polynomial_identity")
        self.assertGreaterEqual(work(lambda: self.assertIs(check(value), True)), 9 * cost)
        with computation(ComputationLimits(max_work=9 * cost - 1), fresh=True):
            with self.assertRaises(ResourceLimitError):
                check(value)

    def test_budget_traps_stop_before_their_work(self):
        names = [chr(ord("a") + index) for index in range(16)]
        squares = balanced([f"{name}^2" for name in names])
        text = f"forall {', '.join(names)} in R: {squares} = ({balanced(names)})^2"  # 3^16 grid points
        self.assertStops(verdict(text, "proved", "polynomial_identity"))
        self.assertStops(verdict(f"forall x in R: x^{10 ** 1000} * 0 = 0", "proved", "polynomial_identity"))
        # 10^6 + 1 grid points fit the default budget; 2^1000000 at the third is refused before it is computed.
        self.assertStops(verdict("forall x in R: x^1000000 = x^1000000", "proved", "polynomial_identity"))
        # An exponent that is no literal puts the term outside the class P: no grid at all.
        start = time.perf_counter()
        self.assertRejected(verdict("forall x in R: x^(10^6) = x^(10^6)", "proved", "polynomial_identity"))
        self.assertLess(time.perf_counter() - start, 1.0)


# ---------------------------------------------------------------------------------------------------------------
# Counterexamples and witnesses over infinite domains

POINTS = (
    ("forall x in R: x^2 > 0", "refuted", "counterexample", (("x", 0),)),
    ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", q("3/2")),)),
    ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", q("-3/2")),)),
    ("forall n in N: n > 0", "refuted", "counterexample", (("n", 0),)),
    ("forall x in R: x / x = 2", "refuted", "counterexample", (("x", 1),)),
    ("forall x in R: x / x = 2", "refuted", "counterexample", (("x", q("-7/3")),)),
    ("forall n in Z: (n / 2) % 2 = 0", "refuted", "counterexample", (("n", 2),)),
    ("forall n in Z: n^2 != 1000006000009", "refuted", "counterexample", (("n", -1000003),)),
    ("forall a in R, b in R: a^2 + b^2 > 2*a*b", "refuted", "counterexample", (("a", 0), ("b", 0))),
    ("forall n in 0..1, x in R: n^2 * x = x", "refuted", "counterexample", (("n", 0), ("x", 1))),
    ("forall x in Q: (x^2 - 2) * (2*x - 1) != 0", "refuted", "counterexample", (("x", q("1/2")),)),
    ("forall n in Z: n % 2 = 1 implies n^2 % 16 = 1", "refuted", "counterexample", (("n", 3),)),
    ("forall x in R: x^2 * (x - 1)^2 > 0", "refuted", "counterexample", (("x", 1),)),
    ("forall n in N: is_prime(n^2 + n + 41) or n > 40", "refuted", "counterexample", (("n", 40),)),
    ("exists x in Q: x^2 = 2.25", "proved", "witness", (("x", q("3/2")),)),
    ("exists n in Z: n + 1 = 0", "proved", "witness", (("n", -1),)),
    ("exists x in R: 1 / x = 2", "proved", "witness", (("x", q("1/2")),)),
    ("exists n in N: n^2 + n + 41 = 1681", "proved", "witness", (("n", 40),)),
    ("exists n in N: n = 0", "proved", "witness", (("n", 0),)),
    ("exists x in R, n in 1..3: x * n = 6 and x > 2", "proved", "witness", (("x", 3), ("n", 2))),
    ("exists x in Q: 6*x^2 - 5*x + 1 = 0", "proved", "witness", (("x", q("1/3")),)),
    ("exists n in Z: forall m in 1..3: n * m > 2", "proved", "witness", (("n", 3),)),
    ("exists x in Q: x^-2 = 4", "proved", "witness", (("x", q("-1/2")),)),
    ("exists n in Z: 1 / n = 1 / 2", "proved", "witness", (("n", 2),)),
    ("exists x in R: x / x = 2 or x = 5", "proved", "witness", (("x", 5),)),
)


class PointTests(CheckerCase):
    def test_counterexamples_and_witnesses_are_accepted(self):
        for text, status, method, witness in POINTS:
            with self.subTest(text=text, witness=witness):
                self.assertAccepted(verdict(text, status, method, witness))

    def test_no_point_before_is_looked_at(self):
        """No order over an infinite domain: a defined, deciding point decides, whatever another point does."""
        self.assertAccepted(verdict("forall x in R: x / x = 2", "refuted", "counterexample", (("x", 5),)))
        self.assertAccepted(verdict("exists n in Z: 1 / (n - 3) = 1", "proved", "witness", (("n", 4),)))

    def test_a_point_that_does_not_decide_is_rejected(self):
        for text, status, method, witness in (
                ("forall x in R: x^2 > 0", "refuted", "counterexample", (("x", 1),)),
                ("forall x in Q: 4*x^2 != 9", "refuted", "counterexample", (("x", q("2/3")),)),
                ("forall x in R: x / x = 1", "refuted", "counterexample", (("x", 0),)),
                ("forall x in R: x / x = 1", "refuted", "counterexample", (("x", 1),)),
                ("exists x in R: x / x = 2", "proved", "witness", (("x", 0),)),
                ("exists x in R: x / x = 2", "proved", "witness", (("x", 2),)),
                ("forall x in R: 1 / 0 = 1 or x^2 >= 0", "refuted", "counterexample", (("x", 0),)),
                ("forall x in R: x^-1 * x = 1", "refuted", "counterexample", (("x", 0),)),
                ("forall x in R: x^(1/2) >= 0", "refuted", "counterexample", (("x", 2),)),
                ("forall n in Z: n % 0 = 0", "refuted", "counterexample", (("n", 1),)),
                ("exists n in Z: n^2 = 2", "proved", "witness", (("n", 1),)),
                ("forall n in N: is_prime(10^30 + n) or n > 0", "refuted", "counterexample", (("n", 0),))):
            with self.subTest(text=text, witness=witness):
                self.assertRejected(verdict(text, status, method, witness))

    def test_values_outside_their_domain_are_rejected(self):
        for text, status, method, witness in (
                ("forall n in N: n > -1", "refuted", "counterexample", (("n", -1),)),
                ("forall n in 0..1, x in R: n^2 * x = x", "refuted", "counterexample", (("n", 2), ("x", 1))),
                ("forall n in 0..1, x in R: n^2 * x = x", "refuted", "counterexample", (("n", -1), ("x", 1))),
                ("exists n in N, x in Q: n + x = -1", "proved", "witness", (("n", -1), ("x", 0)))):
            with self.subTest(text=text, witness=witness):
                self.assertRejected(verdict(text, status, method, witness))
        self.assertRejected(forged("forall n in Z: 2*n != 1", "refuted", "counterexample", (("n", q("1/2")),)))
        self.assertRejected(forged("forall n in N: 2*n != 1", "refuted", "counterexample", (("n", q("1/2")),)))

    def test_values_in_another_form_are_rejected(self):
        """A value has one form: an int when it is an integer, a Rational in lowest terms with a denominator > 1
        otherwise. Rational(2, 1), a bool, a float, a Fraction, a str, an int subclass, a forged Rational are none."""
        text = "forall x in Q: x^2 != 4"
        self.assertAccepted(verdict(text, "refuted", "counterexample", (("x", 2),)))
        bad = {"Rational(2, 1)": Rational(2, 1), "Rational(2)": Rational(2), "bool": True, "float": 2.0,
               "Fraction": Fraction(2), "str": "2", "int subclass": type("I", (int,), {})(2),
               "forged 4/2": forged_rational(4, 2), "forged 2/1": forged_rational(2, 1),
               "forged -2/-1": forged_rational(-2, -1), "forged float": forged_rational(2.0, 1),
               "None": None, "list": [2]}
        for name, value in bad.items():
            with self.subTest(name):
                self.assertRejected(forged(text, "refuted", "counterexample", (("x", value),)))
        half = "exists x in Q: 2*x = 1"
        self.assertAccepted(verdict(half, "proved", "witness", (("x", q("1/2")),)))
        for name, value in {"forged 2/4": forged_rational(2, 4), "forged -1/-2": forged_rational(-1, -2),
                            "Fraction": Fraction(1, 2), "float": 0.5, "forged bool": forged_rational(True, 2)}.items():
            with self.subTest(name):
                self.assertRejected(forged(half, "proved", "witness", (("x", value),)))
        integer = "forall n in Z: n != 1"
        self.assertAccepted(verdict(integer, "refuted", "counterexample", (("n", 1),)))
        for value in (True, 1.0, Rational(1), Fraction(1), "1"):
            with self.subTest(value=value):
                self.assertRejected(forged(integer, "refuted", "counterexample", (("n", value),)))
        self.assertRejected(forged(text, "refuted", "counterexample", (("x", 2 ** 70000),)))

    def test_the_shape_of_the_point(self):
        text = "forall a in R, b in R: a^2 + b^2 > 2*a*b"
        good = (("a", 0), ("b", 0))
        self.assertAccepted(verdict(text, "refuted", "counterexample", good))
        for witness in ((("a", 0),), (("b", 0), ("a", 0)), (("a", 0), ("b", 0), ("c", 0)), (("a", 0), ("c", 0)),
                        [("a", 0), ("b", 0)], (["a", 0], ("b", 0)), (("a", 0, 0), ("b", 0)), (), None):
            with self.subTest(witness=witness):
                self.assertRejected(forged(text, "refuted", "counterexample", witness))
        self.assertRejected(forged(text, "refuted", "witness", good))
        self.assertRejected(forged(text, "proved", "counterexample", good))
        self.assertRejected(forged(text, "refuted", "exhaustion"))
        for evidence in ((0,), ((), ()), [], None):
            with self.subTest(evidence=evidence):
                self.assertRejected(verdict(text, "refuted", "counterexample", good), evidence)

    def test_a_body_with_an_infinite_quantifier_is_not_evaluated(self):
        self.assertRejected(verdict("exists x in R: forall y in R: x <= y^2", "proved", "witness", (("x", 0),)))
        self.assertRejected(verdict("forall n in N: exists m in Z: m > n", "refuted", "counterexample",
                                    (("n", 0),)))


# ---------------------------------------------------------------------------------------------------------------
# real_cells

REAL_CELLS = (
    # (text, status, witness, cuts, samples)
    ("forall x in R: x^2 - 2*x + 1 >= 0", "proved", (), (1,), (0, 2)),
    ("forall x in R: x^2 - 2*x + 1 >= 0", "proved", (), (), (0, 2)),  # a rational root left in H is accepted
    ("forall x in R: x^4 + 1 > x^2", "proved", (), (), (0,)),
    ("forall x in R: 1 > 0", "proved", (), (), (0,)),
    ("forall x in R: (x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0", "proved", (), (0,), (-1, 1)),
    ("forall x in R: x^2 > 1 iff (x > 1 or x < -1)", "proved", (), (-1, 1), (-2, 0, 2)),
    ("forall x in R: x^2 > 1 iff (x > 1 or x < -1)", "proved", (), (), (-2, 0, 2)),
    ("forall x in R: x^2 >= 2 or x < 1.5", "proved", (), ("3/2",), (-2, 0, "29/20", 2)),
    ("forall x in R: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 >= 0", "proved", (), (), (0, 2, 4)),
    ("forall x in R: x^2 - 2*x + 1.0000001 > 0", "proved", (), (), (1,)),
    ("exists x in R: x^2 + 1 = 0", "refuted", (), (), (0,)),
    ("exists x in R: x^2 < 0", "refuted", (), (0,), (-1, 1)),
    ("exists x in R: x^2 + x + 1 <= 0", "refuted", (), (), (0,)),
    ("forall x in Q: x^2 != 2", "proved", (), (), (-2, 0, 2)),
    ("forall x in Q: (x^2 - 2) * (x^2 - 3) != 0", "proved", (), (), (-2, "-3/2", 0, "3/2", 2)),
    ("forall x in Q: x^3 != 2", "proved", (), (), (1, 2)),
    ("forall x in Q: x^2 - 2*x - 1 != 0", "proved", (), (), (-1, 0, 3)),
    ("forall x in Q: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 > 0", "proved", (), (), (0, 2, 4)),
    ("forall x in Q: x > 0 implies x^2 > 0", "proved", (), (0,), (-1, 1)),
    ("exists x in Q: x^2 = 2", "refuted", (), (), (-2, 0, 2)),
    ("exists x in Q: x^5 - x - 1 = 0", "refuted", (), (), (1, 2)),
    ("exists x in Q: x^4 - 5*x^2 + 6 = 0", "refuted", (), (), (-2, "-3/2", 0, "3/2", 2)),
    ("exists x in Q: x^3 - 2*x + 2 = 0", "refuted", (), (), (-2, 0)),
    ("exists x in R: x^2 = 2", "proved", (("x", root(SQRT2, 1)),), (), (-2, 0, 2)),
    ("exists x in R: x^2 = 2", "proved", (("x", root(SQRT2, 0)),), (), (-2, 0, 2)),
    ("exists x in R: x^2 = 2 and x > 1.41", "proved", (("x", root(SQRT2, 1)),), ("141/100",),
     (-2, 0, "353/250", 2)),
    ("exists x in R: x^3 - 2*x + 2 = 0", "proved", (("x", root((2, -2, 0, 1), 0)),), (), (-2, 0)),
    ("exists x in R: x^5 - x - 1 = 0", "proved", (("x", root((-1, -1, 0, 0, 0, 1), 0)),), (), (1, 2)),
    ("exists x in R: (x - 1) * (x^2 - 2) = 0 and x > 1", "proved", (("x", root(SQRT2, 1)),), (1,),
     (-2, 0, "6/5", 2)),
    ("forall x in R: x^2 != 2", "refuted", (("x", root(SQRT2, 0)),), (), (-2, 0, 2)),
    ("forall x in R: x^2 != 2 or x > 0", "refuted", (("x", root(SQRT2, 0)),), (0,), (-2, -1, 1, 2)),
    ("forall x in R: x^2 - 5*x + 6 > 0 or x^2 != 5", "refuted", (("x", root((-5, 0, 1), 1)),), (2, 3),
     (-3, 0, "21/10", "5/2", 4)),
)


def _real_cells(text, status, witness, cuts, samples):
    return verdict(text, status, "real_cells", witness), (qs(*cuts), qs(*samples))


class RealCellsTests(CheckerCase):
    def test_correct_verdicts_are_accepted(self):
        for text, status, witness, cuts, samples in REAL_CELLS:
            value, evidence = _real_cells(text, status, witness, cuts, samples)
            with self.subTest(text=text, evidence=evidence):
                self.assertAccepted(value, evidence)

    def test_the_last_digits_of_sqrt_2(self):
        """sqrt 2 = 1.41421356237309504880...: the claim holds just above 1.4142135623730950 and not above
        1.4142135623730951; samples between the decimal cut and sqrt 2 are found in plain Fractions."""
        low, high = Fraction("1.4142135623730950"), Fraction("1.41421356237309504")
        self.assertTrue(low < high and high * high < 2)
        text = "exists x in R: x^2 = 2 and x > 1.4142135623730950"
        value, evidence = _real_cells(text, "proved", (("x", root(SQRT2, 1)),), (low,), (-2, 0, high, 2))
        self.assertAccepted(value, evidence)
        top, above = Fraction("1.4142135623730951"), Fraction("1.41421356237309505")
        self.assertTrue(above * above > 2 and above < top)
        text = "exists x in R: x^2 = 2 and x > 1.4142135623730951"
        value, evidence = _real_cells(text, "refuted", (), (top,), (-2, 0, above, 2))
        self.assertAccepted(value, evidence)
        self.assertRejected(forged(text, "proved", "real_cells", (("x", root(SQRT2, 1)),)), evidence)

    def test_samples_and_cuts_that_do_not_certify_the_cut_are_rejected(self):
        text = "forall x in R: x^2 - 2*x + 1 >= 0"
        value = verdict(text, "proved", "real_cells")
        self.assertIs(check(value, (qs(1), qs(0, 2))), True)
        bad = {
            "a sample missing": (qs(1), qs(0)), "a sample too many": (qs(1), qs(0, 2, 3)),
            "no samples": (qs(1), ()), "samples out of order": (qs(1), qs(2, 0)),
            "a sample at the cut": (qs(1), qs(0, 1)), "both samples on one side": (qs(1), qs(2, 3)),
            "a cut that is no root": (qs(2), qs(0, "3/2", 3)), "a cut and a root": (qs(1, 2), qs(0, "3/2", 3)),
            "a repeated sample": (qs(1), qs(0, 0, 2)), "a repeated cut": (qs(1, 1), qs(0, 2)),
            "int samples": (qs(1), (0, 2)), "int cut": ((1,), qs(0, 2)), "float samples": (qs(1), (0.0, 2.0)),
            "Fraction samples": (qs(1), (Fraction(0), Fraction(2))),
            "forged sample": (qs(1), (q(0), forged_rational(4, 2))),
            "bool sample": (qs(1), (q(0), True)),
            "list": [qs(1), qs(0, 2)], "list of samples": (qs(1), [q(0), q(2)]),
            "one tuple": (qs(0, 2),), "three tuples": (qs(1), qs(0, 2), ()), "empty": (), "None": None,
            "breakpoints": ((0, 2),),
            "many samples": ((), qs(*range(200))), "many cuts": (qs(*range(200)), qs(*range(201))),
            "another claim's evidence": ((), qs(-2, 0, 2)),
        }
        for name, evidence in bad.items():
            with self.subTest(name):
                self.assertRejected(value, evidence)

    def test_unsorted_cuts_are_rejected(self):
        text = "forall x in R: x^2 > 1 iff (x > 1 or x < -1)"
        value = verdict(text, "proved", "real_cells")
        self.assertIs(check(value, (qs(-1, 1), qs(-2, 0, 2))), True)
        self.assertRejected(value, (qs(1, -1), qs(-2, 0, 2)))
        self.assertRejected(value, (qs(-1, 1), qs(-2, 0)))
        self.assertRejected(value, (qs(-1, 1), qs(-2, 0, 2, 3)))

    def test_a_wrong_truth_is_rejected(self):
        for text, status, cuts, samples in (
                ("forall x in R: x^2 - 2*x + 1 > 0", "proved", (1,), (0, 2)),
                ("forall x in R: x^2 - 2*x + 1 > 0", "proved", (), (0, 2)),
                ("forall x in R: x^2 - 2*x + 0.9999999 > 0", "proved", (), ("99/100", 1, "101/100")),
                ("forall x in R: x^2 != 2", "proved", (), (-2, 0, 2)),
                ("exists x in R: x^2 <= 0", "refuted", (0,), (-1, 1)),
                ("forall x in R: x^3 >= x", "proved", (-1, 0, 1), ("-2", "-1/2", "1/2", 2)),
                ("forall x in R: 2*x^2 - 3*x + 1 >= 0", "proved", ("1/2", 1), (0, "3/4", 2))):
            with self.subTest(text=text):
                self.assertRejected(verdict(text, status, "real_cells"), (qs(*cuts), qs(*samples)))

    def test_a_real_algebraic_root_of_the_wrong_index_or_polynomial_is_rejected(self):
        text = "exists x in R: x^2 = 2 and x > 1.41"
        evidence = (qs("141/100"), qs(-2, 0, "353/250", 2))
        self.assertIs(check(verdict(text, "proved", "real_cells", (("x", root(SQRT2, 1)),)), evidence), True)
        for name, value in {"index 0": root(SQRT2, 0), "sqrt 3": root((-3, 0, 1), 1),
                            "sqrt 2 times (x^2 + 1)": root((-2, 0, -1, 0, 1), 1),
                            "forged index 2": forge(RealAlgebraicRoot, integer_coefficients=SQRT2, real_index=2),
                            "forged index -1": forge(RealAlgebraicRoot, integer_coefficients=SQRT2, real_index=-1),
                            "forged bool index": forge(RealAlgebraicRoot, integer_coefficients=SQRT2,
                                                       real_index=True),
                            "forged not primitive": forge(RealAlgebraicRoot, integer_coefficients=(-4, 0, 2),
                                                          real_index=1),
                            "forged negative": forge(RealAlgebraicRoot, integer_coefficients=(2, 0, -1),
                                                     real_index=1),
                            "forged list": forge(RealAlgebraicRoot, integer_coefficients=[-2, 0, 1], real_index=1),
                            "forged float": forge(RealAlgebraicRoot, integer_coefficients=(-2.0, 0, 1),
                                                  real_index=1),
                            "forged missing": forge(RealAlgebraicRoot, integer_coefficients=SQRT2),
                            "Rational": q("3/2"), "int": 2, "float": 1.5}.items():
            with self.subTest(name):
                self.assertRejected(forged(text, "proved", "real_cells", (("x", value),)), evidence)

    def test_a_rational_point_is_no_real_algebraic_root(self):
        """A rational point is a counterexample or a witness: a RealAlgebraicRoot that names one is rejected, also
        when its polynomial is reducible and its rational root is left out of the cuts."""
        text = "exists x in R: (x - 1) * (x^2 - 2) = 0"
        rational = root((2, -2, -1, 1), 1)  # (x - 1)(x^2 - 2): roots -sqrt 2, 1, sqrt 2; index 1 is 1
        for evidence in ((qs(1), qs(-2, 0, "6/5", 2)), ((), qs(-2, 0, "6/5", 2))):
            with self.subTest(evidence=evidence):
                self.assertRejected(forged(text, "proved", "real_cells", (("x", rational),)), evidence)
                self.assertIs(check(verdict(text, "proved", "real_cells", (("x", root(SQRT2, 1)),)), evidence),
                              True)
        self.assertAccepted(verdict(text, "proved", "witness", (("x", 1),)))

    def test_the_form_of_the_verdict(self):
        good = ((), qs(-2, 0, 2))
        self.assertRejected(forged("exists x in Q: x^2 = 2", "proved", "real_cells", (("x", root(SQRT2, 1)),)), good)
        self.assertRejected(forged("forall x in Q: x^2 != 2", "refuted", "real_cells", (("x", root(SQRT2, 1)),)),
                            good)
        self.assertRejected(forged("exists x in R: x^2 = 2.25", "proved", "real_cells", (("x", q("3/2")),)),
                            ((), qs(-2, 0, 2)))
        self.assertRejected(forged("exists x in R: x^2 = 2", "proved", "real_cells"), good)
        self.assertRejected(forged("forall x in R: x^2 + 1 > 0", "proved", "real_cells", (("x", root(SQRT2, 1)),)),
                            ((), qs(0)))
        self.assertRejected(forged("forall n in Z: n^2 + 1 > 0", "proved", "real_cells"), ((), qs(0)))
        self.assertRejected(forged("forall n in 1..5: n^2 + 1 > 0", "proved", "real_cells"), ((), qs(0)))
        self.assertRejected(forged("forall x in R, y in R: x^2 + y^2 + 1 > 0", "proved", "real_cells"), ((), qs(0)))
        self.assertRejected(forged("1 + 1 > 0 and 1 > 0", "proved", "real_cells"), ((), qs(0)))
        self.assertRejected(forged("1 > 0", "proved", "real_cells"), ((), qs(0)))
        # A free name is bound over R: this claim has a head block of one binder.
        self.assertAccepted(verdict("x^2 + 1 > 0 and 1 > 0", "proved", "real_cells"), ((), qs(0)))
        value = verdict("exists x in R: x^2 = 2", "proved", "real_cells", (("x", root(SQRT2, 1)),))
        self.assertIs(check(value, good), True)
        self.assertRejected(value, ())
        self.assertRejected(value, (good[1],))

    def test_bodies_outside_the_class_are_rejected(self):
        for text in ("forall x in R: abs(x) >= 0", "forall x in R: x / x = 1 or true",
                     "forall x in R: exists n in 1..2: x < n or true", "forall x in R: floor(x) <= x",
                     "forall x in R: x^(1 + 1) >= 0", "forall x in R: x / (1 - 1) = 1 or x^2 >= 0",
                     "forall x in R: 1 / 0 = 1 or x^2 >= 0", "forall x in R: x^-2 > 0 or x^2 >= 0",
                     "forall x in R: is_integer(x) or x^2 >= 0", "forall x in R: min(x, 0) <= x"):
            with self.subTest(text=text):
                for cuts, samples in (((), (0,)), ((0,), (-1, 1)), ((), (-1, 1)), ((0, 1), (-1, "1/2", 2))):
                    self.assertRejected(forged(text, "proved", "real_cells"), (qs(*cuts), qs(*samples)))

    def test_the_degree_limit(self):
        """The sum of the structural degree bounds of the sign atoms is at most MAX_CELL_DEGREE (64)."""
        self.assertEqual(trusted.MAX_CELL_DEGREE, 64)
        inside = "forall x in R: x^64 >= 0"
        self.assertAccepted(verdict(inside, "proved", "real_cells"), (qs(0), qs(-1, 1)))
        for text in ("forall x in R: x^65 >= 0", "forall x in R: x^32 >= 0 and x^33 >= 0",
                     "forall x in R: x^(10^6) >= 0", f"forall x in R: x^{10 ** 6} >= 0",
                     f"forall x in R: x^{10 ** 1000} >= 0", f"forall x in R: (x^{10 ** 6})^0 >= 0 and x^65 >= 0",
                     f"forall x in R: (x^{10 ** 1000})^{10 ** 1000} >= 0"):
            with self.subTest(text=text[:60]):
                start = time.perf_counter()
                self.assertRejected(verdict(text, "proved", "real_cells"), (qs(0), qs(-1, 1)))
                self.assertLess(time.perf_counter() - start, 1.0)
        # A power with the exponent 0 is the constant 1, whatever its base: x^1000000 under ^0 adds no degree.
        self.assertAccepted(verdict(f"forall x in R: (x^{10 ** 6})^0 >= 0", "proved", "real_cells"), ((), qs(0)))


# ---------------------------------------------------------------------------------------------------------------
# integer_cells

INTEGER_CELLS = (
    # (text, status, witness, breakpoints or None for the evidence ())
    ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", (), (5, 6)),
    ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", (), (4, 5, 6, 7)),  # more breakpoints than needed
    ("forall n in Z: (3*n - 1) * (3*n - 2) > 0", "proved", (), (0, 1)),
    ("forall n in Z: 2*n != 2000007", "proved", (), (1000003, 1000004)),
    ("forall n in Z: n^2 >= n", "proved", (), (0, 1)),
    ("forall n in Z: 6 divides n^3 - n", "proved", (), ()),
    ("forall n in Z: n^7 % 7 = n % 7", "proved", (), ()),
    ("forall n in Z: n % 2 = 0 or n^2 >= 1", "proved", (), (-1, 1)),
    ("forall n in Z: n % -3 <= 0", "proved", (), ()),
    ("forall n in Z: is_even(n) iff is_even(n^3)", "proved", (), ()),
    ("forall n in Z: n % 5 != 0 implies congruent(n^4, 1, 5)", "proved", (), ()),
    ("forall n in N: n^3 >= n^2", "proved", (), (0, 1)),
    ("forall n in N: n^2 - 10*n + 26 > 0", "proved", (), ()),
    ("forall n in N: n >= 0", "proved", (), (0,)),
    ("forall n in N: n + 1 > 0", "proved", (), ()),
    ("forall n in 1..10^12: n^2 >= n", "proved", (), (1,)),
    ("forall n in 5..10^15: n^2 > 4*n", "proved", (), ()),
    ("forall n in 1..10^12: n^2 % 4 != 2", "proved", (), ()),
    ("forall n in -10^15..10^15: n^3 - n = (n - 1) * n * (n + 1)", "proved", (), ()),
    ("forall n in 7..3: n = 0", "proved", (), ()),
    ("exists n in Z: n^2 = 2", "refuted", (), (-2, -1, 1, 2)),
    ("exists n in Z: 100*n^2 - 20*n + 1 = 0", "refuted", (), (0, 1)),
    ("exists n in N: n + 1 = 0", "refuted", (), ()),
    ("exists n in Z: n^2 % 4 = 2", "refuted", (), ()),
    ("exists n in Z: 3*n = 10^18 + 1", "refuted", (), (333333333333333333, 333333333333333334)),
    ("exists n in Z: n % 2 = 0 and n % 2 = 1", "refuted", (), ()),
    ("exists n in 1..10^15: n^2 = 10^21", "refuted", (), (31622776601, 31622776602)),
    ("forall n in 1..10^12: n != 999999999989", "refuted", (("n", 999999999989),), None),
    ("exists n in 1..10^15: n^2 = 10^20", "proved", (("n", 10 ** 10),), None),
    ("forall n in 0..10^30: n^2 != 49", "refuted", (("n", 7),), None),
    ("forall n in 4..10^15: n^2 > 4*n", "refuted", (("n", 4),), None),
    ("exists n in -10^15..0: n^3 = -8", "proved", (("n", -2),), None),
)


def _integer_cells(text, status, witness, breakpoints):
    return verdict(text, status, "integer_cells", witness), (() if breakpoints is None else (breakpoints,))


class IntegerCellsTests(CheckerCase):
    def test_correct_verdicts_are_accepted(self):
        for text, status, witness, breakpoints in INTEGER_CELLS:
            value, evidence = _integer_cells(text, status, witness, breakpoints)
            with self.subTest(text=text, evidence=evidence):
                self.assertAccepted(value, evidence)

    def test_breakpoints_that_skip_a_root_or_leave_the_domain_are_rejected(self):
        value = verdict("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", "integer_cells")
        self.assertIs(check(value, ((5, 6),)), True)
        bad = {
            "root 6 skipped": ((5,),), "root 5 skipped": ((6,),), "no breakpoint": ((),),
            "out of order": ((6, 5),), "repeated": ((5, 5, 6),), "bool": ((5, True),), "float": ((5.0, 6),),
            "Rational": ((q(5), 6),), "int subclass": ((5, type("I", (int,), {})(6)),), "str": (("5", 6),),
            "list": ([5, 6],), "two tuples": ((5,), (6,)), "list evidence": [(5, 6)], "empty": (),
            "None": None, "too many": (tuple(range(-500, 500)),), "too long": ((5, 6, 2 ** 70000),),
            "another claim's breakpoints": ((-2, -1, 1, 2),), "cuts and samples": (qs(5, 6), qs(0, "11/2", 7)),
        }
        for name, evidence in bad.items():
            with self.subTest(name):
                self.assertRejected(value, evidence)
        natural = verdict("forall n in N: n^3 >= n^2", "proved", "integer_cells")
        self.assertIs(check(natural, ((0, 1),)), True)
        for breakpoints in ((-1, 0, 1), (1,), (0,), (-5, 0, 1)):
            with self.subTest(breakpoints=breakpoints):
                self.assertRejected(natural, (breakpoints,))
        ranged = verdict("forall n in 1..10^12: n^2 >= n", "proved", "integer_cells")
        self.assertIs(check(ranged, ((1,),)), True)
        self.assertIs(check(ranged, ((1, 10 ** 12),)), True)
        for breakpoints in ((0, 1), (1, 10 ** 12 + 1), (-3, 1)):
            with self.subTest(breakpoints=breakpoints):
                self.assertRejected(ranged, (breakpoints,))
        ends = verdict("forall n in 4..10^15: n^2 >= 4*n", "proved", "integer_cells")
        self.assertIs(check(ends, ((4,),)), True)
        self.assertRejected(ends, ((),))  # The root 4 is the gap's closed end.
        zero = verdict("forall n in N: n >= 0", "proved", "integer_cells")
        self.assertIs(check(zero, ((0,),)), True)
        self.assertRejected(zero, ((),))  # The root 0 is the closed end of the gap [0, infinity).

    def test_a_root_at_the_end_of_a_gap_is_rejected(self):
        """The gaps are closed real intervals: a root at an integer next to a breakpoint lies in one."""
        value = verdict("forall n in Z: n^2 - 1 != 0 or n^2 = 1", "proved", "integer_cells")
        self.assertIs(check(value, ((-1, 1),)), True)
        self.assertRejected(value, ((-1, 0),))
        self.assertRejected(value, ((0, 1),))
        self.assertRejected(value, ((-2, 2),))

    def test_a_wrong_truth_is_rejected(self):
        for text, status, breakpoints in (
                ("forall n in Z: (2*n - 1) * (2*n - 3) > 0", "proved", (0, 1, 2)),
                ("forall n in Z: n^3 >= n^2", "proved", (0, 1)),
                ("forall n in N: n > 0", "proved", (0,)),
                ("forall n in N: n > 0", "proved", ()),
                ("forall n in Z: 24 divides n^4 - n^2", "proved", ()),
                ("forall n in Z: n^4 % 4 = n % 4", "proved", ()),
                ("exists n in Z: n^2 - 5*n + 6 = 0", "refuted", (2, 3)),
                ("exists n in Z: n^2 % 7 = 2", "refuted", ()),
                ("forall n in 4..10^15: n^2 > 4*n", "proved", (4,)),
                ("forall n in N: n^2 - 10*n + 25 > 0", "proved", (5,))):
            with self.subTest(text=text):
                self.assertRejected(verdict(text, status, "integer_cells"), (breakpoints,))

    def test_the_witness(self):
        text = "forall n in 1..10^12: n != 999999999989"
        self.assertAccepted(verdict(text, "refuted", "integer_cells", (("n", 999999999989),)))
        for value in (999999999988, 0, 10 ** 12 + 1, -999999999989):
            with self.subTest(value=value):
                self.assertRejected(verdict(text, "refuted", "integer_cells", (("n", value),)))
        for value in (True, 999999999989.0, q(999999999989), "999999999989", Fraction(999999999989)):
            with self.subTest(value=value):
                self.assertRejected(forged(text, "refuted", "integer_cells", (("n", value),)))
        self.assertRejected(forged(text, "refuted", "integer_cells", (("m", 999999999989),)))
        self.assertRejected(forged(text, "refuted", "integer_cells", (("n", 999999999989), ("n", 1))))
        self.assertRejected(verdict(text, "refuted", "integer_cells", (("n", 999999999989),)), ((),))
        # Over Z or N a deciding point is a counterexample or a witness.
        self.assertRejected(forged("forall n in Z: n^2 != 4", "refuted", "integer_cells", (("n", 2),)))
        self.assertRejected(forged("exists n in N: n^2 = 4", "proved", "integer_cells", (("n", 2),)))
        self.assertAccepted(verdict("forall n in Z: n^2 != 4", "refuted", "counterexample", (("n", 2),)))

    def test_the_form_of_the_verdict(self):
        self.assertRejected(forged("forall x in R: x^2 >= 0", "proved", "integer_cells"), ((0,),))
        self.assertRejected(forged("forall x in Q: x^2 >= 0", "proved", "integer_cells"), ((0,),))
        self.assertRejected(forged("forall n in Z, m in Z: n^2 + m^2 >= 0", "proved", "integer_cells"), ((0,),))
        self.assertRejected(forged("1 > 0", "proved", "integer_cells"), ((),))
        self.assertRejected(forged("forall n in Z: n^2 >= 0", "refuted", "integer_cells"), ((0,),))

    def test_bodies_outside_the_class_are_rejected(self):
        for text in ("forall n in Z: n % 2 + n >= n", "forall n in N: n // 2 <= n", "forall n in Z: n % 0 = 0 or true",
                     "forall n in Z: (n / 2) % 2 = 0 or true", "forall n in Z: is_prime(n) or true",
                     "forall n in Z: 0 divides n or true", "forall n in Z: congruent(n, n, 0) or true",
                     "forall n in Z: (n % 2) / 2 < 1", "forall n in Z: n % (1 + 1) < 2",
                     "forall n in Z: n % n >= 0 or true", "forall n in Z: abs(n) >= 0",
                     "forall n in Z: exists m in 1..2: n != m or true", "forall n in Z: is_square(n^2)",
                     "forall n in Z: (n / 2) % 1 = 0 or true", "forall n in Z: is_even(n / 1)"):
            with self.subTest(text=text):
                for breakpoints in ((), (0,), (-1, 0, 1)):
                    self.assertRejected(forged(text, "proved", "integer_cells"), (breakpoints,))

    def test_budget_traps_stop_before_their_work(self):
        self.assertStops(verdict("forall n in Z: n % 1000000000 >= 0", "proved", "integer_cells"), ((),))
        self.assertStops(verdict("forall n in N: n % 1000000000 >= 0 and n^2 >= 0", "proved", "integer_cells"),
                         ((0,),))
        # A gap of ten integers needs ten points however long the period is.
        self.assertAccepted(verdict("forall n in 1..10: n % 1000000000 >= 1", "proved", "integer_cells"), ((),))

    def test_lines_are_root_free_on_a_gap_by_their_signs_at_its_ends(self):
        """A sign polynomial of degree 1 needs no Sturm chain: its root 7/3 lies in no gap that (2,), (3,) or (2, 3)
        leave, and in one that (), (1,) or (4,) leave."""
        value = verdict("forall n in Z: 3*n - 7 != 0", "proved", "integer_cells")
        for breakpoints in ((2, 3), (2,), (3,)):
            with self.subTest(breakpoints=breakpoints):
                self.assertIs(check(value, (breakpoints,)), True)
        for breakpoints in ((), (1,), (4,), (0, 4)):
            with self.subTest(breakpoints=breakpoints):
                self.assertRejected(value, (breakpoints,))
        falling = verdict("forall n in N: 10 - 3*n != 0", "proved", "integer_cells")
        for breakpoints in ((3,), (4,), (3, 4)):
            with self.subTest(breakpoints=breakpoints):
                self.assertIs(check(falling, (breakpoints,)), True)
        for breakpoints in ((), (5,), (2,)):
            with self.subTest(breakpoints=breakpoints):
                self.assertRejected(falling, (breakpoints,))
        self.assertAccepted(verdict("forall n in 1..10^12: n + 5 > 0", "proved", "integer_cells"), ((),))
        self.assertRejected(verdict("forall n in -10^12..10^12: n + 5 > 0", "proved", "integer_cells"), ((),))
        line = verdict("forall n in -10^12..10^12: n + 5 != 0 or n = -5", "proved", "integer_cells")
        self.assertAccepted(line, ((-5,),))
        self.assertRejected(line, ((-6,),))  # The root -5 is the closed end of the gap [-5, 10^12].
        self.assertRejected(line, ((-4,),))


class SplitPolynomialTests(CheckerCase):
    """Signs at the points of a cut whose atom polynomials lose their rational roots to the cut points: a rest that is
    a constant (its zeros are cut points alone), one rest form between all of them (it vanishes at every point that
    is no cut point), and several (Cells.root_signs)."""

    def test_a_constant_rest_takes_its_sign_from_the_next_sample(self):
        evidence = (qs(1), qs(-2, 0, "6/5", 2))  # Points -sqrt 2, 1, sqrt 2.
        text = "forall x in R: x^2 - 2 = 0 implies x - 1 > 0"  # False at -sqrt 2 alone.
        self.assertAccepted(verdict(text, "refuted", "real_cells", (("x", root(SQRT2, 0)),)), evidence)
        self.assertRejected(forged(text, "refuted", "real_cells", (("x", root(SQRT2, 1)),)), evidence)
        text = "exists x in R: x^2 - 2 = 0 and x - 1 < 0"
        self.assertAccepted(verdict(text, "proved", "real_cells", (("x", root(SQRT2, 0)),)), evidence)
        self.assertRejected(forged(text, "proved", "real_cells", (("x", root(SQRT2, 1)),)), evidence)

    def test_one_rest_form_vanishes_at_every_point_that_is_no_cut_point(self):
        evidence = (qs(1), qs(-2, 0, "6/5", 2))
        text = "exists x in R: (x - 1) * (x^2 - 2) = 0 and x > 1"
        self.assertAccepted(verdict(text, "proved", "real_cells", (("x", root(SQRT2, 1)),)), evidence)
        self.assertRejected(forged(text, "proved", "real_cells", (("x", root(SQRT2, 0)),)), evidence)
        text = "forall x in R: (x - 1) * (x^2 - 2) != 0 or x <= 1"
        self.assertAccepted(verdict(text, "refuted", "real_cells", (("x", root(SQRT2, 1)),)), evidence)
        for text, status, witness, cuts, samples in (
                ("forall x in R: (x^2 - 2)^2 > 0", "refuted", (("x", root(SQRT2, 0)),), (), (-2, 0, 2)),
                ("forall x in R: (x^2 - 2)^2 >= 0", "proved", (), (), (-2, 0, 2)),
                ("forall x in Q: (x^2 - 2)^2 > 0", "proved", (), (), (-2, 0, 2)),
                ("forall x in R: x^2 - 1 != 0 or x^3 - x = 0", "proved", (), (-1, 0, 1), (-2, "-1/2", "1/2", 2)),
                ("forall x in R: x^2 - 1 != 0 or x^3 - x = 0", "proved", (), (-1, 1), (-2, "-1/2", "1/2", 2))):
            with self.subTest(text=text, cuts=cuts):
                self.assertAccepted(*_real_cells(text, status, witness, cuts, samples))
        self.assertRejected(*_real_cells("forall x in R: x^2 - 1 != 0 or x^3 - x = 0", "proved", (), (-1, 1),
                                         (-2, 0, 2)))  # 0 is a root of the rest x of x^3 - x: no sample.
        self.assertAccepted(verdict("exists x in R: (x^2 - 2)^3 * (x - 3) = 0 and x > 2", "proved", "witness",
                                    (("x", 3),)))

    def test_several_rest_forms_go_through_the_cells(self):
        self.assertAccepted(*_real_cells("forall x in R: x^2 - 2 = 0 implies x^2 - 3 < 0", "proved", (), (),
                                         (-2, "-3/2", 0, "3/2", 2)))
        self.assertRejected(*_real_cells("forall x in R: x^2 - 2 = 0 implies x^2 - 3 > 0", "proved", (), (),
                                         (-2, "-3/2", 0, "3/2", 2)))
        text = "forall x in R: x^2 - 3 = 0 implies x^2 - 2 < 0"
        evidence = ((), qs(-2, "-3/2", 0, "3/2", 2))
        self.assertAccepted(verdict(text, "refuted", "real_cells", (("x", root((-3, 0, 1), 1)),)), evidence)
        self.assertRejected(forged(text, "refuted", "real_cells", (("x", root(SQRT2, 1)),)), evidence)


# ---------------------------------------------------------------------------------------------------------------
# The review's items 1 to 4

class ReviewTests(CheckerCase):
    def test_zero_and_constant_atom_polynomials(self):
        self.assertAccepted(verdict("forall x in R: (x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0", "proved", "real_cells"),
                            (qs(0), qs(-1, 1)))
        self.assertAccepted(verdict("forall x in R: (x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0", "proved", "real_cells"),
                            ((), qs(-1, 1)))
        self.assertAccepted(verdict("forall x in R: 1 > 0", "proved", "real_cells"), ((), qs(0)))
        self.assertAccepted(verdict("forall x in Q: x - x = 0", "proved", "real_cells"), ((), qs(5)))
        self.assertAccepted(verdict("exists x in R: 0 > 1 or x - x != 0", "refuted", "real_cells"), ((), qs(0)))
        self.assertAccepted(verdict("forall n in Z: n - n = 0 and 2 > 1", "proved", "integer_cells"), ((),))
        self.assertRejected(verdict("forall x in R: 1 > 0", "proved", "real_cells"), (qs(0), qs(-1, 1)))
        self.assertRejected(verdict("forall x in R: 1 > 0", "proved", "real_cells"), ((), qs(0, 1)))
        self.assertRejected(verdict("forall x in R: x - x = 0", "proved", "real_cells"), (qs(0), qs(-1, 1)))
        self.assertRejected(verdict("forall x in R: 0 > 1 or x - x = 1", "proved", "real_cells"), ((), qs(0)))

    def test_q_against_r(self):
        """forall x in Q: 4*x^2 != 9 is false (3/2; the leading coefficient is not 1): refused with any evidence."""
        text = "forall x in Q: 4*x^2 != 9"
        value = forged(text, "proved", "real_cells")
        for evidence in ((qs("-3/2", "3/2"), qs(-2, 0, 2)), ((), qs(-2, 0, 2)), (qs("3/2"), qs(-2, 0, 2)),
                         (qs("-3/2"), qs(-2, 0, 2)), ((), qs(-2, "-3/2", 0, "3/2", 2)), ((), qs(0)),
                         ((), qs(-2, 0)), ((), qs(-1, 0, 1)), ((), qs(-2, "-1/2", 0, "1/2", 2))):
            with self.subTest(evidence=evidence):
                self.assertRejected(value, evidence)
        self.assertAccepted(verdict(text, "refuted", "counterexample", (("x", q("3/2")),)))
        self.assertAccepted(verdict("forall x in R: 4*x^2 != 9", "refuted", "counterexample", (("x", q("-3/2")),)))
        text = "forall x in Q: (x^2 - 2) * (2*x - 1) != 0"
        for evidence in ((qs("1/2"), qs(-2, 0, 1, 2)), ((), qs(-2, 0, 1, 2))):
            with self.subTest(evidence=evidence):
                self.assertRejected(verdict(text, "proved", "real_cells"), evidence)
        self.assertAccepted(verdict(text, "refuted", "counterexample", (("x", q("1/2")),)))
        self.assertAccepted(verdict("forall x in Q: (x^2 - 2) * (x^2 - 3) != 0", "proved", "real_cells"),
                            ((), qs(-2, "-3/2", 0, "3/2", 2)))
        self.assertRejected(forged("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "proved", "real_cells"),
                            ((), qs(-2, "-3/2", 0, "3/2", 2)))
        self.assertAccepted(verdict("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "refuted", "real_cells",
                                    (("x", root((-3, 0, 1), 0)),)), ((), qs(-2, "-3/2", 0, "3/2", 2)))
        # x^3 = 3.375 has the rational root 3/2 = (27/8)^(1/3).
        self.assertRejected(forged("forall x in Q: x^3 != 3.375", "proved", "real_cells"), ((), qs(1, 2)))
        self.assertAccepted(verdict("forall x in Q: x^3 != 3.375", "refuted", "counterexample", (("x", q("3/2")),)))

    def test_z_against_r(self):
        """forall n in Z: (n - 5) * (n - 6) >= 0 holds (no integer lies strictly between 5 and 6), (2*n - 1) *
        (2*n - 3) > 0 does not (n = 1); the floor and the ceiling of a root, an integer root, the 0 of N and the two
        ends of a range."""
        self.assertAccepted(verdict("forall n in Z: (n - 5) * (n - 6) >= 0", "proved", "integer_cells"), ((5, 6),))
        self.assertRejected(forged("forall n in Z: (2*n - 1) * (2*n - 3) > 0", "proved", "integer_cells"),
                            ((0, 1, 2),))
        self.assertAccepted(verdict("forall n in Z: (2*n - 1) * (2*n - 3) > 0", "refuted", "counterexample",
                                    (("n", 1),)))
        self.assertRejected(forged("forall x in R: (x - 5) * (x - 6) >= 0", "proved", "real_cells"),
                            (qs(5, 6), qs(0, "11/2", 7)))
        self.assertAccepted(verdict("forall x in R: (x - 5) * (x - 6) >= 0", "refuted", "counterexample",
                                    (("x", q("11/2")),)))
        self.assertAccepted(verdict("forall n in N: n > 0", "refuted", "counterexample", (("n", 0),)))
        self.assertRejected(forged("forall n in N: n > 0", "proved", "integer_cells"), ((0,),))
        self.assertAccepted(verdict("forall n in 5..10^15: n^2 > 4*n", "proved", "integer_cells"), ((),))
        self.assertAccepted(verdict("forall n in 4..10^15: n^2 > 4*n", "refuted", "integer_cells", (("n", 4),)))
        self.assertAccepted(verdict("forall n in -10^15..-5: n^2 > -4*n", "proved", "integer_cells"), ((),))
        self.assertRejected(forged("forall n in -10^15..-4: n^2 > -4*n", "proved", "integer_cells"), ((),))
        self.assertRejected(forged("forall n in -10^15..-4: n^2 > -4*n", "proved", "integer_cells"), ((-4,),))
        self.assertAccepted(verdict("forall n in -10^15..-4: n^2 > -4*n", "refuted", "integer_cells",
                                    (("n", -4),)))

    def test_undefined_terms_get_no_verdict(self):
        """forall x in R: x / x = 1, exists x in R: x / x = 2 and forall x in R: 1 / 0 = 1 or x^2 >= 0 have no
        verdict: none is accepted, whatever its method, witness or evidence."""
        cells = (((), qs(0)), (qs(0), qs(-1, 1)), ((), qs(-1, 1)), (qs(0, 1), qs(-1, "1/2", 2)))
        for text, quantifier in (("forall x in R: x / x = 1", "forall"), ("exists x in R: x / x = 2", "exists"),
                                 ("forall x in R: 1 / 0 = 1 or x^2 >= 0", "forall"),
                                 ("forall x in R: x / (1 - 1) = 1 or x^2 >= 0", "forall"),
                                 ("forall x in R: x^(1/2) >= 0", "forall"),
                                 ("forall x in R: x^-1 * x = 1", "forall"),
                                 ("forall n in Z: n % 0 = 0", "forall")):
            everywhere = "proved" if quantifier == "forall" else "refuted"
            pointed, method = ("refuted", "counterexample") if quantifier == "forall" else ("proved", "witness")
            name = "n" if "n in" in text else "x"
            candidates = [(forged(text, everywhere, method_name), evidence)
                          for method_name in ("polynomial_identity", "real_cells", "integer_cells", "exhaustion")
                          for evidence in cells + (((0,),), ((),), ())]
            for value in (0, 1, -1, 2, q("1/2"), q("-3/2")):
                candidates.append((forged(text, pointed, method, ((name, value),)), ()))
                candidates.append((forged(text, everywhere, "real_cells", ((name, value),)), ((), qs(0))))
            candidates.append((forged(text, pointed, "real_cells", ((name, root(SQRT2, 1)),)), ((), qs(-2, 0, 2))))
            for value, evidence in candidates:
                with self.subTest(text=text, method=vars(value)["method"], witness=vars(value)["witness"],
                                  evidence=evidence):
                    self.assertRejected(value, evidence)


# ---------------------------------------------------------------------------------------------------------------
# The tests' own reference: plain Python on the records with Fractions; no code of the checker is used.

def p_trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def p_add(p, r):
    size = max(len(p), len(r))
    return p_trim([(p[i] if i < len(p) else 0) + (r[i] if i < len(r) else 0) for i in range(size)])


def p_scale(p, c):
    return p_trim([c * a for a in p])


def p_mul(p, r):
    if not p or not r:
        return []
    out = [Fraction(0)] * (len(p) + len(r) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(r):
            out[i + j] += a * b
    return p_trim(out)


def p_divmod(p, r):
    p = [Fraction(a) for a in p]
    quotient = [Fraction(0)] * max(len(p) - len(r) + 1, 0)
    while p and len(p) >= len(r):
        c, shift = p[-1] / r[-1], len(p) - len(r)
        quotient[shift] = c
        for i, b in enumerate(r):
            p[shift + i] -= c * b
        p = p_trim(p)
    return p_trim(quotient), p


def p_monic(p):
    return [a / p[-1] for a in p] if p else []


def p_gcd(p, r):
    while r:
        p, r = r, p_divmod(p, r)[1]
    return p_monic(p)


def p_derivative(p):
    return p_trim([i * a for i, a in enumerate(p)][1:])


def p_value(p, x):
    value = Fraction(0)
    for a in reversed(p):
        value = value * x + a
    return value


def sign(value):
    return (value > 0) - (value < 0)


def p_squarefree(p):
    return p_monic(p_divmod(p, p_gcd(p, p_derivative(p)))[0])


def p_integer(p):
    """The primitive integer multiple of p with a positive leading coefficient."""
    scale = 1
    for a in p:
        scale = scale * a.denominator // gcd(scale, a.denominator)
    values = [int(a * scale) for a in p]
    content = gcd(*values)
    if values[-1] < 0:
        content = -content
    return [value // content for value in values]


def sturm(p):
    chain = [p, p_derivative(p)]
    while len(chain[-1]) > 1:
        rest = p_divmod(chain[-2], chain[-1])[1]
        if not rest:
            break
        chain.append(p_scale(rest, -1))
    return chain


def variations(chain, x):
    signs = [s for s in (sign(p_value(member, x)) for member in chain) if s]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def isolate(p):
    """Disjoint intervals (a, b), increasing, each holding exactly one real root of the square-free p, whose ends are
    no roots."""
    if len(p) < 2:
        return []
    chain = sturm(p)
    bound = 1 + max(abs(a / p[-1]) for a in p[:-1])
    pending, found = [(-bound, bound)], []
    while pending:
        a, b = pending.pop()
        count = variations(chain, a) - variations(chain, b)
        if count == 1:
            found.append((a, b))
        elif count > 1:
            middle, k = (a + b) / 2, 3
            while p_value(p, middle) == 0:
                middle, k = a + (b - a) / k, k + 1
            pending += [(a, middle), (middle, b)]
    return sorted(found)


def refine(p, a, b, width):
    """A subinterval of (a, b) narrower than width around the one root of p in it, or (r, r) at the root r."""
    below = sign(p_value(p, a))
    while b - a >= width:
        middle = (a + b) / 2
        s = sign(p_value(p, middle))
        if s == 0:
            return middle, middle
        if s == below:
            a = middle
        else:
            b = middle
    return a, b


def rational_root(p, a, b):
    """The root of the square-free p in (a, b) when it is rational, else None: a rational root of the integer form
    of p, of leading coefficient l, is m / l (rational root theorem), and an interval narrower than 1 / l holds at
    most one such m / l."""
    lead = p_integer(p)[-1]
    a, b = refine(p, a, b, Fraction(1, lead))
    if a == b:
        return a
    m = floor(a * lead) + 1
    if m < b * lead and p_value(p, Fraction(m, lead)) == 0:
        return Fraction(m, lead)
    return None


def floor_ceiling(p, a, b):
    """(floor, ceiling) of the root of the square-free p in (a, b)."""
    a, b = refine(p, a, b, Fraction(1))
    if a == b:
        return floor(a), ceil(a)
    k = floor(a) + 1
    if k >= b:
        return floor(a), floor(a) + 1
    s = sign(p_value(p, Fraction(k)))
    if s == 0:
        return k, k
    return (k, k + 1) if s == sign(p_value(p, a)) else (k - 1, k)


def ref_term(node, env):
    if type(node) is int:
        return Fraction(node)
    if type(node) is ClaimVariable:
        return env[node.name]
    head, parts = node.head, node.parts
    values = [ref_term(part, env) for part in parts]
    if head == "add":
        return values[0] + values[1]
    if head == "sub":
        return values[0] - values[1]
    if head == "mul":
        return values[0] * values[1]
    if head == "div":
        return values[0] / values[1]
    if head == "neg":
        return -values[0]
    if head == "pow":
        return values[0] ** int(values[1])
    if head == "mod":
        return Fraction(int(values[0]) % int(values[1]))
    raise AssertionError(f"no term {head} in the classes")


RELATION = {"eq": lambda s: s == 0, "ne": lambda s: s != 0, "lt": lambda s: s < 0, "le": lambda s: s <= 0,
            "gt": lambda s: s > 0, "ge": lambda s: s >= 0}


def ref_formula(node, relation):
    """The truth of a quantifier-free formula of the classes; relation(node) answers each atom."""
    head, parts = node.head, node.parts
    if head == "true":
        return True
    if head == "false":
        return False
    if head == "not":
        return not ref_formula(parts[0], relation)
    if head in ("and", "or", "implies", "iff"):
        left, right = ref_formula(parts[0], relation), ref_formula(parts[1], relation)
        return {"and": left and right, "or": left or right, "implies": not left or right,
                "iff": left == right}[head]
    return relation(node)


def ref_at(env):
    """The atoms evaluated at a point of plain Fractions."""
    def relation(node):
        head, parts = node.head, node.parts
        values = [ref_term(part, env) for part in parts]
        if head in RELATION:
            return RELATION[head](sign(values[0] - values[1]))
        if head == "divides":
            return values[1] % values[0] == 0
        if head == "congruent":
            return (values[0] - values[1]) % values[2] == 0
        if head == "is_even":
            return values[0] % 2 == 0
        if head == "is_odd":
            return values[0] % 2 == 1
        raise AssertionError(f"no atom {head} in the classes")
    return relation


def ref_polynomial(node, name):
    """The polynomial over Q, in one name, of a term of the class P."""
    if type(node) is int:
        return p_trim([Fraction(node)])
    if type(node) is ClaimVariable:
        return [Fraction(0), Fraction(1)]
    head, parts = node.head, node.parts
    if head == "pow":
        result, base = [Fraction(1)], ref_polynomial(parts[0], name)
        for _ in range(parts[1]):
            result = p_mul(result, base)
        return result
    if head == "div":
        return p_scale(ref_polynomial(parts[0], name), 1 / ref_term(parts[1], {}))
    values = [ref_polynomial(part, name) for part in parts]
    if head == "add":
        return p_add(values[0], values[1])
    if head == "sub":
        return p_add(values[0], p_scale(values[1], -1))
    if head == "mul":
        return p_mul(values[0], values[1])
    if head == "neg":
        return p_scale(values[0], -1)
    raise AssertionError(f"no polynomial head {head}")


def has_mod(node):
    return type(node) is ClaimNode and (node.head == "mod" or any(has_mod(part) for part in node.parts))


def atoms_of(node, found):
    """The atoms of a quantifier-free formula, in order."""
    if node.head in ("true", "false"):
        return found
    if node.head in ("not", "and", "or", "implies", "iff"):
        for part in node.parts:
            atoms_of(part, found)
        return found
    found.append(node)
    return found


def sign_atom(node):
    return node.head in RELATION and not has_mod(node.parts[0]) and not has_mod(node.parts[1])


def moduli(node, found):
    if type(node) is not ClaimNode:
        return found
    if node.head == "mod":
        found.append(abs(node.parts[1]))
    elif node.head in ("is_even", "is_odd"):
        found.append(2)
    elif node.head == "divides":
        found.append(abs(node.parts[0]))
    elif node.head == "congruent":
        found.append(abs(node.parts[2]))
    for part in node.parts:
        moduli(part, found)
    return found


def canonical(value):
    return point(value)


def reference_real(text):
    """(verdict, evidence) of an RC claim with one binder over R or Q, decided in plain Fractions: the points are the
    real roots of the square-free part S of the product of the nonconstant atom polynomials, each isolated by Sturm
    and bisection; a point's atom signs come from gcd(P, S) and the sign of P beside it."""
    claim = parse_claim(text)
    binder, body = claim.body.parts
    name, quantifier, domain = binder.name, binder.quantifier, binder.domain
    decisive = quantifier == "exists"
    atoms = [atom for atom in atoms_of(body, []) if sign_atom(atom)]
    polynomials = {id(atom): p_add(ref_polynomial(atom.parts[0], name),
                                   p_scale(ref_polynomial(atom.parts[1], name), -1)) for atom in atoms}
    product = [Fraction(1)]
    for polynomial in polynomials.values():
        if len(polynomial) >= 2:
            product = p_mul(product, polynomial)
    square_free = p_squarefree(product) if len(product) >= 2 else [Fraction(1)]
    intervals = isolate(square_free)
    roots = [rational_root(square_free, a, b) for a, b in intervals]
    cuts = tuple(q(r) for r in roots if r is not None)
    samples = [intervals[0][0]] + [b for _, b in intervals] if intervals else [Fraction(0)]
    members = []  # (kind, value, truth): kind "cell", "rational" or "irrational"
    for k, sample in enumerate(samples):
        if k:
            a, b = intervals[k - 1]
            r = roots[k - 1]
            if r is not None:
                members.append(("rational", r, ref_formula(body, ref_at({name: r}))))
            else:
                def relation(node, a=a, b=b):
                    polynomial = polynomials[id(node)]
                    if len(polynomial) < 2:
                        return RELATION[node.head](sign(polynomial[0]) if polynomial else 0)
                    common = p_gcd(polynomial, square_free)
                    zero = len(common) >= 2 and sign(p_value(common, a)) != sign(p_value(common, b))
                    return RELATION[node.head](0 if zero else sign(p_value(polynomial, b)))
                members.append(("irrational", k, ref_formula(body, relation)))
        members.append(("cell", sample, ref_formula(body, ref_at({name: sample}))))
    counted = [member for member in members if domain == "R" or member[0] != "irrational"]
    deciding = [member for member in counted if member[2] == decisive]
    evidence = (cuts, tuple(q(sample) for sample in samples))
    if not deciding:
        return verdict(text, "refuted" if decisive else "proved", "real_cells"), evidence
    status, method = ("proved", "witness") if decisive else ("refuted", "counterexample")
    for kind, value, _ in deciding:
        if kind != "irrational":
            return verdict(text, status, method, ((name, canonical(value)),)), ()
    rest = square_free
    for r in roots:
        if r is not None:
            rest = p_divmod(rest, [-r, Fraction(1)])[0]
    k = deciding[0][1]
    index = sum(1 for r in roots[:k - 1] if r is None)
    return verdict(text, status, "real_cells", ((name, root(p_integer(rest), index)),)), evidence


def domain_bounds(binder):
    if binder.domain == "Z":
        return None, None
    if binder.domain == "N":
        return 0, None
    return binder.low, binder.high


def reference_integer(text, window=60):
    """(verdict, evidence) of an IC claim with one binder over Z, N or a range: breakpoints at the floor and the
    ceiling of every real root of every nonconstant sign polynomial, the points of each gap that the period L needs,
    each evaluated in plain Fractions. The verdict is also tested point by point on a window of integers."""
    claim = parse_claim(text)
    binder, body = claim.body.parts
    name, quantifier = binder.name, binder.quantifier
    decisive = quantifier == "exists"
    low, high = domain_bounds(binder)

    def inside(n):
        return (low is None or n >= low) and (high is None or n <= high)

    atoms = atoms_of(body, [])
    breakpoints = set()
    for atom in atoms:
        if not sign_atom(atom):
            continue
        polynomial = p_add(ref_polynomial(atom.parts[0], name), p_scale(ref_polynomial(atom.parts[1], name), -1))
        if len(polynomial) < 2:
            continue
        square_free = p_squarefree(polynomial)
        for a, b in isolate(square_free):
            breakpoints.update(n for n in floor_ceiling(square_free, a, b) if inside(n))
    breakpoints = sorted(breakpoints)
    period = 1
    for modulus in moduli(body, []):
        period = period * modulus // gcd(period, modulus)
    points = list(breakpoints)
    if low is None or high is None or low <= high:
        edges = [low - 1 if low is not None else None] + breakpoints + [high + 1 if high is not None else None]
        for before, after in zip(edges, edges[1:]):
            u = None if before is None else before + 1
            v = None if after is None else after - 1
            if u is not None and v is not None:
                points.extend(range(u, u + min(period, v - u + 1)))
            elif u is not None:
                points.extend(range(u, u + period))
            elif v is not None:
                points.extend(range(v - period + 1, v + 1))
            else:
                points.extend(range(period))
    found = [n for n in points if ref_formula(body, ref_at({name: Fraction(n)})) == decisive]
    near = [n for n in range(-window, window + 1) if inside(n)]
    if binder.domain == "range":
        near += [n for n in range(low, low + window) if n <= high] + [n for n in range(high - window, high + 1)
                                                                       if n >= low]
    close = [n for n in near if ref_formula(body, ref_at({name: Fraction(n)})) == decisive]
    if not found:
        assert not close, (text, close)  # The reference's own theorem against brute force.
        return verdict(text, "refuted" if decisive else "proved", "integer_cells"), (tuple(breakpoints),)
    n = min(found, key=lambda value: (abs(value), -value))
    status, method = ("proved", "witness") if decisive else ("refuted", "counterexample")
    if binder.domain == "range":
        return verdict(text, status, "integer_cells", ((name, n),)), ()
    return verdict(text, status, method, ((name, n),)), ()


def reference_identity(text):
    """(verdict, evidence) of a claim p = q (p != q under exists): p - q expanded in plain Fractions over a grid of
    integers, the identity when p and q agree on all of it, else a point where they differ."""
    claim = parse_claim(text)
    binders, node = [], claim.body
    quantifier = node.head
    while type(node) is ClaimNode and node.head == quantifier:
        binders.append(node.parts[0])
        node = node.parts[1]
    names = [binder.name for binder in binders]
    size = 5
    for values in __import__("itertools").product(range(size), repeat=len(names)):
        env = {n: Fraction(v) for n, v in zip(names, values)}
        if ref_term(node.parts[0], env) != ref_term(node.parts[1], env):
            status, method = ("proved", "witness") if quantifier == "exists" else ("refuted", "counterexample")
            return verdict(text, status, method, tuple(zip(names, values))), ()
    return verdict(text, "refuted" if quantifier == "exists" else "proved", "polynomial_identity"), ()


class CrossCheckTests(CheckerCase):
    """Seeded claims of the classes, decided by the reference: the checker accepts the reference's verdict with its
    evidence and rejects it with the status flipped."""

    def accept(self, text, value, evidence, counts):
        with self.subTest(text=text, method=value.method, status=value.status):
            self.assertIs(check(value, evidence), True)
            self.assertIs(check(flipped(value), evidence), False)
            counts[(value.method, value.status)] = counts.get((value.method, value.status), 0) + 1

    def test_identities(self):
        rng = random.Random(1612)
        counts: dict = {}
        for index in range(60):
            names = rng.choice((("x",), ("x", "y"), ("a", "b", "c")))
            quantifier = rng.choice(("forall", "exists"))
            holds = rng.random() < 0.6
            text = generators.identity_claim(rng, names, holds=holds, quantifier=quantifier,
                                             domain=rng.choice(("R", "Q", "Z", "N")), degree=rng.choice((2, 3)))
            value, evidence = reference_identity(text)
            self.accept(text, value, evidence, counts)
            if value.method != "polynomial_identity":
                everywhere = "proved" if quantifier == "forall" else "refuted"
                self.assertIs(check(forged(text, everywhere, "polynomial_identity")), False, text)
        self.assertGreaterEqual(len(counts), 4, counts)

    def test_real_claims(self):
        rng = random.Random(16122026)
        counts: dict = {}
        for index in range(80):
            domain = rng.choice(("R", "Q"))
            text = generators.rc_claim(rng, quantifier=rng.choice(("forall", "exists")), domain=domain,
                                       atoms=rng.choice((1, 2, 3)), degree=rng.choice((1, 2, 3)))
            value, evidence = reference_real(text)
            self.accept(text, value, evidence, counts)
            if value.method == "real_cells" and evidence[1] and len(evidence[1]) > 1:
                cuts, samples = evidence
                self.assertIs(check(value, (cuts, samples[:-1])), False, text)
                self.assertIs(check(value, (cuts, samples[1:])), False, text)
        self.assertGreaterEqual(len(counts), 4, counts)
        self.assertTrue(any(method == "real_cells" for method, _ in counts), counts)

    def test_real_claims_over_q_with_rational_roots(self):
        """Products of linear factors with small rational roots and irreducible quadratics, so that rational and
        irrational points both occur, under != and = over Q and R."""
        rng = random.Random(2026)
        counts: dict = {}
        for index in range(60):
            factors = []
            for _ in range(rng.randint(1, 3)):
                if rng.random() < 0.5:
                    factors.append(f"({rng.randint(1, 4)}*x - {rng.randint(-5, 5)})")
                else:
                    factors.append(f"(x^2 - {rng.choice((2, 3, 5, 6, 7))})")
            relation = rng.choice(("!=", "=", ">", "<=", ">="))
            quantifier = "forall" if relation in ("!=", ">", ">=") else "exists"
            text = f"{quantifier} x in {rng.choice(('Q', 'R'))}: {' * '.join(factors)} {relation} 0"
            value, evidence = reference_real(text)
            self.accept(text, value, evidence, counts)
        self.assertGreaterEqual(len(counts), 4, counts)

    def test_integer_claims(self):
        rng = random.Random(1216)
        counts: dict = {}
        for index in range(80):
            domain = rng.choice(("Z", "N", "-10^12..10^12", "-3..10^15", "1..10^12"))
            text = generators.ic_claim(rng, quantifier=rng.choice(("forall", "exists")), domain=domain,
                                       atoms=rng.choice((1, 2, 3)), degree=rng.choice((1, 2)),
                                       modulus=rng.choice((2, 3, 6)))
            value, evidence = reference_integer(text)
            self.accept(text, value, evidence, counts)
            if value.method == "integer_cells" and evidence and evidence[0]:
                breakpoints = evidence[0]
                for skipped in range(len(breakpoints)):  # A true verdict: accepted exactly when no gap holds a root.
                    fewer = breakpoints[:skipped] + breakpoints[skipped + 1:]
                    self.assertIs(check(value, (fewer,)), gaps_root_free(text, fewer), (text, fewer))
        self.assertGreaterEqual(len(counts), 4, counts)
        self.assertTrue(any(method == "integer_cells" for method, _ in counts), counts)


def gaps_root_free(text, breakpoints):
    """Whether no real root of a nonconstant sign polynomial of the claim lies in the closed real interval [u, v] of
    a gap that the breakpoints leave in the binder's domain: an integer root k when u <= k <= v, any other root r
    when u <= floor(r) and ceil(r) <= v."""
    claim = parse_claim(text)
    binder, body = claim.body.parts
    low, high = domain_bounds(binder)
    if low is not None and high is not None and low > high:
        return True
    edges = [None if low is None else low - 1, *breakpoints, None if high is None else high + 1]
    gaps = []
    for before, after in zip(edges, edges[1:]):
        u = None if before is None else before + 1
        v = None if after is None else after - 1
        if u is None or v is None or u <= v:
            gaps.append((u, v))
    for atom in atoms_of(body, []):
        if not sign_atom(atom):
            continue
        polynomial = p_add(ref_polynomial(atom.parts[0], binder.name),
                           p_scale(ref_polynomial(atom.parts[1], binder.name), -1))
        if len(polynomial) < 2:
            continue
        square_free = p_squarefree(polynomial)
        for a, b in isolate(square_free):
            below, above = floor_ceiling(square_free, a, b)
            for u, v in gaps:
                if (u is None or u <= below) and (v is None or above <= v):
                    return False
    return True


class ReadingTests(unittest.TestCase):
    """The reader accepts binders over N, Z, Q and R in the head block only, and only when asked to."""

    def test_the_head_block(self):
        for text in ("forall x in Z: x = x", "forall x in R, n in 1..3: x = x", "exists n in N: n = 0",
                     "forall a, b in Q: a = b"):
            with self.subTest(text=text):
                with self.assertRaises(interpret.Refused):
                    interpret.read_claim(parse_claim(text))
                tree, nodes = interpret.read_claim(parse_claim(text), head=True)
                self.assertEqual(nodes, trusted.body_nodes(parse_claim(text).body))
        for text in ("(forall x in Q: x = x) and true", "forall n in 1..3: exists x in R: x = n",
                     "forall x in R: exists y in R: x = y", "exists n in N: forall x in Q: n = x"):
            with self.subTest(text=text):
                with self.assertRaises(interpret.Refused):
                    interpret.read_claim(parse_claim(text), head=True)

    def test_the_domain_tells_binders_apart(self):
        trees = {text: interpret.read_claim(parse_claim(text), head=True)[0]
                 for text in ("forall x in R: x = x", "forall x in Q: x = x", "forall x in Z: x = x",
                              "forall x in N: x = x", "forall x in 0..0: x = x")}
        self.assertEqual(len(set(trees.values())), len(trees))
        value = verdict("forall x in R: x^2 >= 0", "proved", "real_cells")
        self.assertIs(check(value, ((), qs(0))), False)  # x^2 has the root 0: one point, two samples
        self.assertIs(check(value, (qs(0), qs(-1, 1))), True)
        self.assertIs(check(value, (qs(0), qs(-1, 1)), claim=parse_claim("forall x in Q: x^2 >= 0")), False)


if __name__ == "__main__":
    unittest.main()
