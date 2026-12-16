"""The polynomial and equation exporters (v0.10, Lean bridge): statements, scope, limits and what stays unproved.

The shared checks of test_formal_cases.py run over tests/v10/cases_algebra.py and test_formal_compile.py compiles the
same cases with the real Lean (MATHFORGE_LEAN_TESTS=1, MATHFORGE_LEAN_AREAS=algebra). The tests here pin what those
cannot see: the plan's fixed statements, the inputs outside the plan's table (irrational roots, a factor without real
roots, the universal set, inequalities, root records that repeat a root, a zero divisor, a missing argument) refused as
out_of_scope, the identities behind the root and gcd theorems checked before anything is written, the inputs above a
measured limit refused as too_large, the variables renamed away from the names of the proof scripts, and the theorems'
"not proved" items. Only CompileTests compiles (MATHFORGE_LEAN_TESTS=1): wrong gcd values whose theorems Lean proves,
because the identities leave the normalization that not_proved names open.
"""

import dataclasses
import os
import unittest

import mathforge as mf
from mathforge.algebraic import RootRecord
from mathforge.contracts import FiniteSet
from mathforge.formal import check_lean, combined_source, to_lean
from mathforge.formal.export import evidence_of, export_value
from mathforge.formal.exporters import algebra
from mathforge.formal.runner import find_toolchain, scan_source
from mathforge.formal.syntax import NotExportable
from mathforge.polynomial import Polynomial

from . import formal_cases

ops = mf.operations
R = mf.Rational
LEAN_TESTS = os.environ.get("MATHFORGE_LEAN_TESTS") == "1"


def theorems_of(result):
    return to_lean(result).theorems


def statements(result):
    return tuple(item.statement for item in theorems_of(result))


def polynomial(expression, variable):
    return Polynomial.from_expression(expression, variable)


def export_with(result, value):
    """export_value of a Result's request and evidence with another value."""
    return export_value(result.request.operation, dict(result.request.arguments), value, evidence_of(result))


def scaled(value, factor):
    """A polynomial, or each polynomial of a tuple, times a number."""
    if type(value) is tuple:
        return tuple(scaled(item, factor) for item in value)
    return Polynomial(tuple(coefficient * factor for coefficient in value.coefficients), value.variable)


class StatementTests(unittest.TestCase):
    def test_golden_statements_of_the_plan(self):
        x = mf.symbol("x")
        self.assertEqual(statements(ops.solve(mf.Eq(x ** 2 - 5 * x + 6, 0), for_=x)),
                         (" (x : ℝ) : x ^ 2 - 5 * x + 6 = 0 ↔ x = 2 ∨ x = 3",))
        self.assertEqual(statements(ops.expand((x + 1) ** 3, x)),
                         (" (x : ℚ) : (x + 1) ^ 3 = x ^ 3 + 3 * x ^ 2 + 3 * x + 1",))

    def test_no_real_roots(self):
        x = mf.symbol("x")
        (theorem,) = theorems_of(ops.solve(mf.Eq(x ** 2 + x + 1, 0), for_=x))
        self.assertEqual(theorem.statement, " (x : ℝ) : x ^ 2 + x + 1 ≠ 0")
        self.assertEqual(theorem.proof, "by\n  intro h\n  nlinarith [sq_nonneg (x + (1 / 2))]")

    def test_constant_sides_are_ascribed(self):
        x, y = mf.symbol("x"), mf.symbol("y")
        self.assertEqual(statements(ops.expand(0, x)), (" (x : ℚ) : (0 : ℚ) = 0",))
        self.assertEqual(statements(ops.expand_multivariate(0, (x, y))), (" (x y : ℚ) : (0 : ℚ) = 0",))
        self.assertEqual(statements(ops.factor(polynomial(R(-6), x))), (" (x : ℚ) : ((-6) : ℚ) = (-6)",))
        self.assertEqual(statements(ops.poly_xgcd(polynomial(R(0), x), polynomial(R(0), x))),
                         (" (x : ℚ) : (0 * 0 + 0 * 0 : ℚ) = 0", " (x : ℚ) : (0 : ℚ) = 0 * 0"))

    def test_polynomial_identities(self):
        x = mf.symbol("x")
        self.assertEqual(statements(ops.factor(polynomial(-3 * (x - 1) ** 2 * (x ** 2 + 1), x))),
                         (" (x : ℚ) : (-3) * x ^ 4 + 6 * x ^ 3 - 6 * x ^ 2 + 6 * x - 3 = "
                          "(-3) * (x - 1) ^ 2 * (x ^ 2 + 1)",))
        self.assertEqual(statements(ops.poly_divmod(polynomial(-2 * x ** 3 + x - 5, x),
                                                    polynomial(3 * x - R(1, 2), x))),
                         (" (x : ℚ) : (-2) * x ^ 3 + x - 5 = (3 * x - (1 / 2)) * "
                          "((-2 / 3) * x ^ 2 - (1 / 9) * x + (17 / 54)) + (-523 / 108)",))

    def test_variables_bound_in_the_order_of_the_request(self):
        x, y = mf.symbol("x"), mf.symbol("y")
        (statement,) = statements(ops.expand_multivariate((y - x) ** 3, (y, x)))
        self.assertTrue(statement.startswith(" (y x : ℚ) : "), statement)

    def test_roots_with_multiplicity_negative_and_fractional(self):
        x = mf.symbol("x")
        (theorem,) = theorems_of(ops.real_roots(R(-3, 4) * (x - R(1, 2)) ** 3 * (x + 2), x))
        self.assertEqual(theorem.statement, " (x : ℝ) : (-3 / 4) * (x - (1 / 2)) ^ 3 * (x + 2) = 0 ↔ "
                                            "x = (-2) ∨ x = (1 / 2)")
        self.assertIn("linear_combination (-4 / 3) * h", theorem.proof)
        self.assertIn("(pow_eq_zero_iff (by norm_num)).mp h1", theorem.proof)
        self.assertTrue(theorem.proof.endswith("· rintro (rfl | rfl) <;> norm_num"), theorem.proof)

    def test_solve_with_a_right_side(self):
        x = mf.symbol("x")
        self.assertEqual(statements(ops.solve(mf.Eq(x ** 2, x + 6), for_=x)),
                         (" (x : ℝ) : x ^ 2 = x + 6 ↔ x = (-2) ∨ x = 3",))

    def test_solve_finds_multiplicities_by_division(self):
        x = mf.symbol("x")
        (theorem,) = theorems_of(ops.solve(mf.Eq(x ** 3, 0), for_=x))
        self.assertEqual(theorem.statement, " (x : ℝ) : x ^ 3 = 0 ↔ x = 0")
        self.assertIn("have h0 : (x - 0) ^ 3 = 0 := by linear_combination h", theorem.proof)
        # One root, one goal: no "<;>", which Mathlib's linter flags when it focuses a single goal
        self.assertTrue(theorem.proof.endswith("\n  · rintro rfl\n    norm_num"), theorem.proof)

    def test_one_disjunct_per_root_in_the_order_of_the_value(self):
        x = mf.symbol("x")
        roots = (-3, -2, -1, R(1, 2), 2, 5)
        expression = 1
        for root in roots:
            expression = expression * (x - root)
        (theorem,) = theorems_of(ops.real_roots(expression, x))
        self.assertTrue(theorem.statement.endswith(
            " = 0 ↔ x = (-3) ∨ x = (-2) ∨ x = (-1) ∨ x = (1 / 2) ∨ x = 2 ∨ x = 5"), theorem.statement)
        self.assertEqual(theorem.proof.count("rcases mul_eq_zero.mp"), 5)
        self.assertIn("(Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (by linear_combination h5))))))", theorem.proof)


class ScopeTests(unittest.TestCase):
    def assertOutOfScope(self, result):
        with self.assertRaises(NotExportable) as caught:
            to_lean(result)
        self.assertEqual(caught.exception.reason, "out_of_scope", caught.exception)

    def test_irrational_roots_are_out_of_scope(self):
        x = mf.symbol("x")
        self.assertOutOfScope(ops.solve(mf.Eq(x ** 3 - 2, 0), for_=x))
        self.assertOutOfScope(ops.solve(mf.Eq(x ** 2 - 2, 0), for_=x))
        self.assertOutOfScope(ops.real_roots(x ** 3 - 2 * x, x))

    def test_identity_is_checked_before_export(self):
        x = mf.symbol("x")
        result = ops.solve(mf.Eq(x ** 3 + x, 0), for_=x)
        self.assertEqual(result.value, FiniteSet((R(0),), result.value.domain))
        self.assertOutOfScope(result)

    def test_universal_set_is_out_of_scope(self):
        x = mf.symbol("x")
        self.assertOutOfScope(ops.solve(mf.Eq(x - x, 0), for_=x))

    def test_inequalities_and_rational_functions_are_out_of_scope(self):
        x = mf.symbol("x")
        self.assertOutOfScope(ops.solve(mf.Inequality(x ** 2, "lt", 4), for_=x))
        self.assertOutOfScope(ops.solve(mf.Eq(mf.rational_function(x ** 2 - 1, x - 1, variable=x), 0), for_=x))

    def test_empty_sets_other_than_quadratic_are_out_of_scope(self):
        x = mf.symbol("x")
        self.assertOutOfScope(ops.solve(mf.Eq(x + 1, x + 2), for_=x))
        self.assertOutOfScope(ops.solve(mf.Eq(x ** 4 + 1, 0), for_=x))

    def test_polynomials_without_rational_splitting_are_out_of_scope(self):
        x = mf.symbol("x")
        self.assertOutOfScope(ops.real_roots(x ** 2 + 1, x))
        self.assertOutOfScope(ops.real_roots(5, x))
        self.assertOutOfScope(ops.real_roots((x - 1) * (x ** 2 + 1), x))

    def test_wrong_roots_are_refused(self):
        x = mf.symbol("x")
        roots = ops.real_roots((x - 1) ** 2 * (x + 2), x)
        for value in ((RootRecord(R(-2), 1), RootRecord(R(2), 2)),       # a wrong root
                      (RootRecord(R(-2), 1), RootRecord(R(1), 1)),       # a wrong multiplicity
                      (RootRecord(R(1), 2),),                            # a missing root
                      # The double root split into two records: the factored identity holds, but the statement would
                      # list x = 1 twice and count 3 roots (Lean proved it before the exporter refused it)
                      (RootRecord(R(-2), 1), RootRecord(R(1), 1), RootRecord(R(1), 1)),
                      (RootRecord(R(1), 2), RootRecord(R(-2), 1))):      # the roots in decreasing order
            with self.subTest(value=value), self.assertRaises(NotExportable) as caught:
                export_with(roots, value)
            self.assertEqual(caught.exception.reason, "out_of_scope")
        solved = ops.solve(mf.Eq(x ** 2 - 5 * x + 6, 0), for_=x)
        for values in ((R(2), R(4)), (R(2),), (R(2), R(3), R(4)), (R(2), R(2))):
            with self.subTest(values=values), self.assertRaises(NotExportable) as caught:
                export_with(solved, dataclasses.replace(solved.value, values=values))
            self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_gcd_that_does_not_divide_is_refused(self):
        x = mf.symbol("x")
        result = ops.poly_xgcd(polynomial(x ** 3 - 1, x), polynomial(x ** 2 - 1, x))
        d, s, t = result.value
        with self.assertRaises(NotExportable) as caught:
            export_with(result, (polynomial(x + 1, x), s, t))
        self.assertEqual(caught.exception.reason, "out_of_scope")
        gcd = ops.poly_gcd(polynomial(x ** 3 - 1, x), polynomial(x ** 2 - 1, x))
        with self.assertRaises(NotExportable) as caught:
            export_value("poly_gcd", dict(gcd.request.arguments), gcd.value, ())
        self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_zero_divisor_is_refused(self):
        # MathForge refuses the division (invalid_input), so only export_value reaches it; any quotient would give a
        # true statement f = 0 * q + f.
        x = mf.symbol("x")
        for g in (Polynomial((R(0),), x), Polynomial((R(0), R(0)), x)):
            with self.subTest(g=g), self.assertRaises(NotExportable) as caught:
                export_value("poly_divmod", {"f": polynomial(x ** 2 + 1, x), "g": g},
                             (polynomial(x + 5, x), polynomial(x ** 2 + 1, x)), ())
            self.assertEqual(caught.exception.reason, "out_of_scope")
            self.assertIn("divisor is zero", caught.exception.detail)

    def test_missing_arguments_are_refused(self):
        # The engine records every argument, so only export_value with a partial request reaches this
        x = mf.symbol("x")
        f, g = polynomial(x ** 3 - 1, x), polynomial(x ** 2 - 1, x)
        results = (ops.expand((x + 1) ** 2, x), ops.expand_multivariate((x + 1) ** 2, (x,)), ops.factor(f),
                   ops.poly_divmod(f, g), ops.poly_xgcd(f, g), ops.poly_gcd(f, g), ops.real_roots(x ** 2 - 1, x),
                   ops.solve(mf.Eq(x ** 2 - 1, 0), for_=x))
        self.assertEqual(sorted(result.request.operation for result in results), sorted(algebra.EXPORTERS))
        for result in results:
            arguments = dict(result.request.arguments)
            for name in arguments:
                partial = {key: item for key, item in arguments.items() if key != name}
                with self.subTest(operation=result.request.operation, missing=name), \
                        self.assertRaises(NotExportable) as caught:
                    export_value(result.request.operation, partial, result.value, evidence_of(result))
                self.assertEqual(caught.exception.reason, "out_of_scope")
                self.assertIn(f"no argument {name}", caught.exception.detail)

    def test_equal_polynomials_give_each_statement_once(self):
        x = mf.symbol("x")
        found = statements(ops.poly_gcd(polynomial(x ** 2 - 1, x), polynomial(x ** 2 - 1, x)))
        self.assertEqual(found, (" (x : ℚ) : 0 * (x ^ 2 - 1) + 1 * (x ^ 2 - 1) = x ^ 2 - 1",
                                 " (x : ℚ) : x ^ 2 - 1 = (x ^ 2 - 1) * 1"))

    def test_values_of_the_wrong_shape_are_refused(self):
        x = mf.symbol("x")
        divided = ops.poly_divmod(polynomial(x ** 2, x), polynomial(x + 1, x))
        solved = ops.solve(mf.Eq(x ** 2 - 1, 0), for_=x)
        for result, value in ((divided, divided.value[0]), (divided, (1, 2)), (solved, (R(1), R(-1))),
                              (ops.real_roots(x ** 2 - 1, x), (R(1),)), (ops.factor(polynomial(x, x)), 5)):
            with self.subTest(value=value), self.assertRaises(NotExportable) as caught:
                export_with(result, value)
            self.assertEqual(caught.exception.reason, "out_of_scope")


class LimitTests(unittest.TestCase):
    def assertTooLarge(self, result, detail=""):
        with self.assertRaises(NotExportable) as caught:
            to_lean(result)
        self.assertEqual(caught.exception.reason, "too_large", caught.exception)
        self.assertIn(detail, caught.exception.detail)

    def test_power_limit(self):
        # Lean elaborates a statement in time that grows with the square of its powers: past MAX_POWERS a statement
        # is refused, whatever its degree.
        x, y, z = mf.symbol("x"), mf.symbol("y"), mf.symbol("z")
        (statement,) = statements(ops.expand_multivariate((x + y + z) ** 9, (x, y, z)))
        self.assertLessEqual(statement.count(" ^ "), algebra.MAX_POWERS)
        self.assertTooLarge(ops.expand_multivariate((x + y + z) ** 10, (x, y, z)), "136 powers")
        f = polynomial(sum((k + 2) * x ** k for k in range(61)), x)
        g = polynomial(sum((k + 3) * x ** k for k in range(31)), x)
        self.assertLessEqual(60, algebra.MAX_DEGREE)                      # the degrees are inside their limit
        self.assertTooLarge(ops.poly_divmod(f, g), "145 powers")
        self.assertTooLarge(ops.poly_divmod(f, polynomial(x ** 2 + 1, x)), "117 powers")
        f = polynomial(sum((k + 2) * x ** k for k in range(51)), x)
        (statement,) = statements(ops.poly_divmod(f, polynomial(x ** 2 + 1, x)))
        self.assertEqual(statement.count(" ^ "), 97)

    def test_degree_limits(self):
        x, y = mf.symbol("x"), mf.symbol("y")
        (statement,) = statements(ops.expand((x + 1) ** algebra.MAX_DEGREE, x))
        self.assertTrue(statement.endswith(" + 1"), statement)
        self.assertTooLarge(ops.expand((x + 1) ** (algebra.MAX_DEGREE + 1), x))
        self.assertTooLarge(ops.poly_divmod(polynomial(x ** (algebra.MAX_DEGREE + 1) + 1, x), polynomial(x ** 3, x)))
        self.assertTooLarge(ops.factor(polynomial(3 * x ** (algebra.MAX_DEGREE + 1), x)))
        self.assertEqual(len(statements(ops.expand_multivariate((x - y) ** algebra.MAX_TOTAL_DEGREE, (x, y)))), 1)
        self.assertTooLarge(ops.expand_multivariate((x + y) ** (algebra.MAX_TOTAL_DEGREE + 1), (x, y)))

    def test_expansion_limits(self):
        x = mf.symbol("x")
        names = tuple(mf.symbol(name) for name in "abcdefg")
        cubic = (sum(names, 0) + 1) ** 3                                                      # 120 terms
        self.assertEqual(len(statements(ops.expand_multivariate(cubic, names))), 1)
        self.assertTooLarge(ops.expand_multivariate(cubic * (names[0] - 1), names))            # 240 monomials
        powers = [(x + k) ** 49 for k in range(-4, 6)]                                         # 10 * 50 = 500
        self.assertEqual(algebra.MAX_EXPANSION, 500)
        self.assertEqual(len(statements(ops.expand(sum(powers, 0), x))), 1)
        self.assertTooLarge(ops.expand(sum(powers, 0) + (x - 7) ** 49, x), "500 monomials")      # 550 monomials

    def test_expansion_work_limit(self):
        # A sum of powers of binomials with large coefficients: Lean's time grows with the digits of the expanded
        # terms and with the square of their number (four powers of degree 59: 16 seconds at 32301 digits, 25 at 60621).
        x = mf.symbol("x")

        def powers(count, scale):
            return sum(((x + k * R(scale, 7)) ** 59 for k in range(1, count + 1)), 0)
        self.assertEqual(algebra._expansion_work(powers(4, 10 ** 3)), (32301, 4))
        self.assertEqual(len(statements(ops.expand(powers(4, 10 ** 3), x))), 1)
        self.assertTooLarge(ops.expand(powers(4, 10 ** 7), x), "4 sums")
        self.assertTooLarge(ops.expand(powers(3, 10 ** 10), x), "3 sums")
        self.assertEqual(len(statements(ops.expand(powers(2, 10 ** 14), x))), 1)                # 54403 digits, 2 sums
        # A polynomial already expanded is one monomial per term: its terms do not count as sums
        expanded = ops.expand(powers(1, 10 ** 30), x).value
        self.assertEqual(algebra._expansion_work(expanded)[1], 0)

    def test_root_limits(self):
        x = mf.symbol("x")
        self.assertTooLarge(ops.real_roots((x - 1) ** (algebra.MAX_ROOT_DEGREE + 1), x))
        self.assertTooLarge(ops.solve(mf.Eq((x - 1) ** (algebra.MAX_ROOT_DEGREE + 1), 0), for_=x))
        # The degree is bounded before anything is expanded: a value whose multiplicities stay inside the limit does
        # not get past it (the first input fails fast without the check, the others would expand a huge power).
        one = (RootRecord(R(1), 1),)
        for degree in (algebra.MAX_ROOT_DEGREE + 1, 20000):
            with self.subTest(degree=degree), self.assertRaises(NotExportable) as caught:
                export_value("real_roots", {"expression": (x - 1) ** degree, "variable": x}, one, ())
            self.assertEqual(caught.exception.reason, "too_large")
            self.assertIn(f"degree {degree} is above the limit {algebra.MAX_ROOT_DEGREE}", caught.exception.detail)
        solved = ops.solve(mf.Eq(x - 1, 0), for_=x)
        with self.assertRaises(NotExportable) as caught:
            export_value("solve", {"problem": mf.Eq((x - 1) ** 20000, 0), "for_": x}, solved.value, ())
        self.assertEqual(caught.exception.reason, "too_large")

    def test_digit_limits(self):
        x = mf.symbol("x")
        digits = 10 ** 1800                                                # each literal stays below MAX_DIGITS
        f = polynomial(sum((digits + k) * x ** k for k in range(40)), x)     # 40 literals of 1801 digits
        self.assertTooLarge(ops.poly_divmod(f, polynomial(x - 1, x)))      # with q and r: above 60000 digits
        roots = tuple(RootRecord(R(10 ** 30 * k + 7, 10 ** 30 + 2 * k + 1), 1) for k in range(-17, 17))
        expression = 1
        for record in roots:
            expression = expression * (x - record.root)
        with self.assertRaises(NotExportable) as caught:   # MathForge does not reach this input; the value is true
            export_value("real_roots", {"expression": expression, "variable": x}, roots, ())
        self.assertEqual(caught.exception.reason, "too_large")
        self.assertIn(str(algebra.MAX_ROOT_DIGITS), caught.exception.detail)


class NameTests(unittest.TestCase):
    def test_reserved_names(self):
        at = mf.symbol("at")
        (statement,) = statements(ops.expand((at + 1) ** 2, at))
        self.assertIn("(v1 : ℚ)", statement)
        h = mf.symbol("h")
        (theorem,) = theorems_of(ops.solve(mf.Eq(h ** 2 - 5 * h + 6, 0), for_=h))
        self.assertIn("(v1 : ℝ)", theorem.statement)
        self.assertIn("intro h", theorem.proof)

    def test_names_of_the_proof_scripts_are_renamed(self):
        for name in ("h0", "h2", "mul_eq_zero", "pow_eq_zero_iff", "rfl", "sq_nonneg"):
            variable = mf.symbol(name)
            with self.subTest(name=name):
                (statement,) = statements(ops.solve(mf.Eq(variable ** 3 - variable, 0), for_=variable))
                self.assertTrue(statement.startswith(" (v1 : ℝ) : "), statement)

    def test_names_the_scan_rejects_are_renamed(self):
        oracle = mf.symbol("oracle")
        document = to_lean(ops.real_roots(oracle ** 2 - 1, oracle))
        self.assertIsNone(scan_source(document.source()))
        self.assertTrue(document.theorems[0].statement.startswith(" (v1 : ℝ) : "))


class NotProvedTests(unittest.TestCase):
    def test_factor_lists_what_is_not_proved(self):
        x = mf.symbol("x")
        (theorem,) = theorems_of(ops.factor(polynomial(x ** 4 - 1, x)))
        self.assertIn("irreducibility of the factors", theorem.not_proved)

    def test_not_proved_items(self):
        x = mf.symbol("x")
        f, g = polynomial(x ** 3 - 1, x), polynomial(x ** 2 - 1, x)
        (divided,) = theorems_of(ops.poly_divmod(f, g))
        self.assertEqual(divided.not_proved, ("the degree of the remainder being less than the degree of the divisor",))
        for result in (ops.poly_xgcd(f, g), ops.poly_gcd(f, g)):
            for theorem in theorems_of(result):
                self.assertIn("greatest common divisor", theorem.not_proved[0])
        (roots,) = theorems_of(ops.real_roots((x - 1) ** 2, x))
        self.assertEqual(roots.not_proved, ("the multiplicities of the roots",))
        for result in (ops.expand(x ** 2, x), ops.solve(mf.Eq(x ** 2 - 1, 0), for_=x)):
            self.assertEqual(theorems_of(result)[0].not_proved, ())

    def test_gcd_not_proved_names_the_normalization(self):
        # The three identities hold for every associate c * d with the cofactors c * s and c * t, so they do not
        # make d the monic gcd that MathForge returns; Lean proves the scaled triple (CompileTests below)
        x = mf.symbol("x")
        zero = polynomial(R(0), x)
        gcd = (algebra._NOT_MONIC,)
        for f, g in ((polynomial(x ** 3 - 1, x), polynomial(x ** 2 - 1, x)), (zero, polynomial(2 * x + 2, x)),
                     (polynomial(2 * x + 2, x), zero), (polynomial(R(2), x), polynomial(R(4), x))):
            xgcd = ops.poly_xgcd(f, g)
            for value in (xgcd.value, scaled(xgcd.value, 2), scaled(xgcd.value, -1)):
                for theorem in export_with(xgcd, value).theorems:
                    with self.subTest(f=f, g=g, value=value, statement=theorem.statement):
                        self.assertEqual(theorem.not_proved[1:], gcd)
            result = ops.poly_gcd(f, g)
            d, (s, t) = result.value, evidence_of(result)
            for document in (to_lean(result), export_value("poly_gcd", dict(result.request.arguments), scaled(d, 2),
                                                           scaled((s, t), 2))):
                for theorem in document.theorems:
                    with self.subTest(f=f, g=g, statement=theorem.statement):
                        self.assertEqual(theorem.not_proved[1:], gcd)
        self.assertIn("monic", algebra._NOT_MONIC)
        # Of f = g = 0 the value is d = s = t = 0: the first identity gives d = 0, not s = t = 0
        xgcd = ops.poly_xgcd(zero, zero)
        for value in (xgcd.value, (zero, polynomial(R(1), x), zero)):
            for theorem in export_with(xgcd, value).theorems:
                with self.subTest(value=value, statement=theorem.statement):
                    self.assertEqual(theorem.not_proved[1:], (algebra._NOT_ZERO_COFACTORS,))
        self.assertIn("s and t being zero", algebra._NOT_ZERO_COFACTORS)
        for theorem in theorems_of(ops.poly_gcd(zero, zero)):       # s and t are the certificate, not the value
            self.assertEqual(len(theorem.not_proved), 1, theorem.not_proved)


@unittest.skipUnless(LEAN_TESTS, "set MATHFORGE_LEAN_TESTS=1 to compile with the installed Lean toolchain")
class CompileTests(unittest.TestCase):
    """Wrong values that Lean proves, compiled with the real Lean: what their theorems leave open is in not_proved."""

    def test_identities_do_not_decide_the_normalization(self):
        try:
            if "algebra" not in formal_cases.selected_areas():
                self.skipTest("MATHFORGE_LEAN_AREAS does not name algebra")
        except ValueError as error:
            raise AssertionError(str(error)) from None
        if find_toolchain() is None:
            raise AssertionError("MATHFORGE_LEAN_TESTS=1, but find_toolchain() found no Lean toolchain")
        x = mf.symbol("x")
        f, g, zero = polynomial(x ** 3 - 1, x), polynomial(x ** 2 - 1, x), polynomial(R(0), x)
        xgcd, gcd = ops.poly_xgcd(f, g), ops.poly_gcd(f, g)
        documents = (export_with(xgcd, scaled(xgcd.value, 2)),            # 2x - 2 with the cofactors 2 and -2x
                     export_with(xgcd, scaled(xgcd.value, -1)),
                     export_value("poly_gcd", dict(gcd.request.arguments), scaled(gcd.value, 2),
                                  scaled(evidence_of(gcd), 2)),
                     export_with(ops.poly_xgcd(zero, zero), (zero, polynomial(R(1), x), zero)))
        report = check_lean(combined_source(documents), timeout=900.0)
        for document in documents:
            for theorem in document.theorems:
                audit = report.theorem(theorem.name)
                with self.subTest(statement=theorem.statement):
                    self.assertTrue(audit is not None and audit.proved, (report.status, report.reason, audit))
                    self.assertIn(theorem.not_proved[1], (algebra._NOT_MONIC, algebra._NOT_ZERO_COFACTORS))


if __name__ == "__main__":
    unittest.main()
