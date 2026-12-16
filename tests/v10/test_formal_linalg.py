"""The linear algebra and sum exporters (v0.10, Lean bridge; Task 8 of docs/v0.10/stage-1-lean.md).

The shared checks of tests/v10/test_formal_cases.py run over cases_linalg.py and cases_series.py; these tests cover
what the cases cannot: the statements the plan fixes, the inputs outside the table (out_of_scope), the size limits
(too_large), a system given as equations, symbols named like the statements' own binders, and the shape of the
proofs that depend on the input. Nothing here compiles; MATHFORGE_LEAN_TESTS=1 with MATHFORGE_LEAN_AREAS=linalg,series
runs the real compile of the cases (test_formal_compile.py).
"""

import dataclasses
import unittest

import mathforge as mf
from mathforge import Eq, LinearSystem, Matrix, Polynomial
from mathforge import Rational as R
from mathforge.formal import NotExportable, to_lean
from mathforge.formal.export import export_value
from mathforge.formal.exporters import linalg, series
from mathforge.formal.runner import scan_source
from mathforge.limits import ComputationLimits, computation

from . import formal_cases


def statements(result):
    return tuple(item.statement for item in to_lean(result).theorems)


def diagonal(size, entry=1):
    return Matrix(tuple(tuple(entry if i == j else 0 for j in range(size)) for i in range(size)))


class ExportTests(unittest.TestCase):
    def assertRefused(self, reason, function, *arguments, **keywords):
        with self.assertRaises(NotExportable) as caught:
            function(*arguments, **keywords)
        self.assertEqual(caught.exception.reason, reason, str(caught.exception))


class PlanStatementTests(ExportTests):
    def test_statements_the_plan_fixes(self):
        x, y = mf.symbol("x"), mf.symbol("y")
        self.assertEqual(statements(mf.operations.det(Matrix(((2, 1), (1, 3))))),
                         (" : Matrix.det (!![2, 1; 1, 3] : Matrix (Fin 2) (Fin 2) ℚ) = 5",))
        self.assertEqual(statements(mf.operations.solve_system(LinearSystem(Matrix(((2, 1), (1, 3))), (5, 5),
                                                                            (x, y)))),
                         (" (x y : ℚ) : (2 * x + y = 5 ∧ x + 3 * y = 5) ↔ (x = 2 ∧ y = 1)",))
        self.assertEqual(statements(mf.operations.geometric_sum(3, 2, 5)),
                         (" : ∑ i ∈ Finset.range 5, (3 : ℚ) * 2 ^ i = 93",))

    def test_every_matrix_is_ascribed_to_rationals(self):
        document = to_lean(mf.operations.inverse(Matrix(((2, 1), (1, 3)))))
        statement = document.theorems[0].statement
        self.assertEqual(statement.count(" : Matrix (Fin 2) (Fin 2) ℚ)"), 4)
        self.assertIn("(!![(3 / 5), (-1 / 5); (-1 / 5), (2 / 5)] : Matrix (Fin 2) (Fin 2) ℚ)", statement)
        power = statements(mf.operations.matrix_power(Matrix(((2, -1), (3, 5))), 0))[0]
        self.assertEqual(power, " : (!![2, (-1); 3, 5] : Matrix (Fin 2) (Fin 2) ℚ) ^ 0 = "
                                "(!![1, 0; 0, 1] : Matrix (Fin 2) (Fin 2) ℚ)")

    def test_nothing_is_left_unproved(self):
        x = mf.symbol("x")
        results = (mf.operations.det(Matrix(((2, 1), (1, 3)))), mf.operations.inverse(Matrix(((2, 1), (1, 3)))),
                   mf.operations.matrix_power(Matrix(((1, 1), (1, 0))), 3), mf.operations.trace(diagonal(2)),
                   mf.operations.solve_system(LinearSystem(Matrix(((3,),)), (7,), (x,))),
                   mf.operations.sum_polynomial(Polynomial((1, 0, 1), x)), mf.operations.geometric_sum(3, 2, 5))
        for result in results:
            with self.subTest(result.request.operation):
                document = to_lean(result)
                self.assertEqual([item.not_proved for item in document.theorems], [()])
                self.assertIsNone(scan_source(document.source()))


class SystemTests(ExportTests):
    def test_singular_system_is_out_of_scope(self):
        x, y = mf.symbol("x"), mf.symbol("y")
        family = mf.operations.solve_system(LinearSystem(Matrix(((1, 1), (2, 2))), (1, 2), (x, y)))
        self.assertNotEqual(family.value.basis, ())
        self.assertRefused("out_of_scope", to_lean, family)
        inconsistent = mf.operations.solve_system(LinearSystem(Matrix(((1, 1), (2, 2))), (1, 3), (x, y)))
        self.assertRefused("out_of_scope", to_lean, inconsistent)
        equations = mf.operations.solve_system((Eq(x + y, 1), Eq(2 * x + 2 * y, 2)), for_=(x, y))
        self.assertRefused("out_of_scope", to_lean, equations)
        # A unique value handed in for a singular system: no left inverse, so no proof.
        unique = dataclasses.replace(family.value, basis=())
        self.assertRefused("out_of_scope", export_value, "solve_system", dict(family.request.arguments), unique, ())

    def test_system_given_as_equations(self):
        x, y = mf.symbol("x"), mf.symbol("y")
        given = mf.operations.solve_system((Eq(2 * x + y, 5), Eq(x + 3 * y, 5)), for_=(x, y))
        self.assertEqual(statements(given), (" (x y : ℚ) : (2 * x + y = 5 ∧ x + 3 * y = 5) ↔ (x = 2 ∧ y = 1)",))
        # Each Eq keeps its own sides; the unknowns follow for_, and a side pair without unknowns is ascribed.
        u, v = mf.symbol("u"), mf.symbol("v")
        swapped = mf.operations.solve_system((Eq(u, 3 * v), Eq(5, 2 * u + v), Eq(0, 0)), for_=(v, u))
        self.assertEqual(statements(swapped),
                         (" (v u : ℚ) : (u = 3 * v ∧ 5 = 2 * u + v ∧ (0 : ℚ) = 0) ↔ (v = (5 / 7) ∧ u = (15 / 7))",))
        proof = to_lean(swapped).theorems[0].proof
        self.assertIn("rintro ⟨h1, h2, h3⟩", proof)
        self.assertIn("rintro ⟨rfl, rfl⟩", proof)

    def test_linear_system_rows_are_linear_forms(self):
        x, y, z = mf.symbol("x"), mf.symbol("y"), mf.symbol("z")
        result = mf.operations.solve_system(LinearSystem(Matrix(((0, -1, 1), (R(1, 2), 0, -1), (-1, 1, 0), (0, 0, 0))),
                                                         (1, 0, R(-3, 2), 0), (z, y, x)))
        self.assertEqual(statements(result),
                         (" (z y x : ℚ) : ((-1) * y + x = 1 ∧ (1 / 2) * z - x = 0 ∧ (-1) * z + y = (-3 / 2) ∧ "
                          "(0 : ℚ) = 0) ↔ (z = 1 ∧ y = (-1 / 2) ∧ x = (1 / 2))",))

    def test_one_unknown(self):
        x = mf.symbol("x")
        document = to_lean(mf.operations.solve_system(LinearSystem(Matrix(((-3,),)), (7,), (x,))))
        self.assertEqual(document.theorems[0].statement, " (x : ℚ) : ((-3) * x = 7) ↔ (x = (-7 / 3))")
        self.assertEqual(document.theorems[0].proof, "by\n  constructor\n  · intro h1\n    linear_combination "
                                                     "(-1 / 3) * h1\n  · rintro rfl\n    norm_num")

    def test_nonlinear_or_foreign_equations_are_out_of_scope(self):
        x, y, a = mf.symbol("x"), mf.symbol("y"), mf.symbol("a")
        value = mf.AffineSolutionSet((x, y), (1, 1), ())
        for equations in ((Eq(x * y, 1), Eq(x, 1)), (Eq(x + a, 2), Eq(y, 1)), (Eq(x ** 2, 1), Eq(y, 1))):
            with self.subTest(equations=equations):
                self.assertRefused("out_of_scope", export_value, "solve_system",
                                   {"system_or_equations": equations, "for_": (x, y)}, value, ())
        self.assertRefused("out_of_scope", export_value, "solve_system",
                           {"system_or_equations": (Eq(x, 1), Eq(y, 1)), "for_": None}, value, ())
        self.assertRefused("out_of_scope", export_value, "solve_system",
                           {"system_or_equations": (Eq(x, 1),), "for_": (x,)}, mf.AffineSolutionSet((y,), (1,), ()), ())

    def test_variable_named_like_a_binder(self):
        i, n = mf.symbol("i"), mf.symbol("n")
        result = mf.operations.solve_system(LinearSystem(Matrix(((1, 1), (1, -1))), (3, 1), (i, n)))
        self.assertEqual(statements(result), (" (v1 v2 : ℚ) : (v1 + v2 = 3 ∧ v1 - v2 = 1) ↔ (v1 = 2 ∧ v2 = 1)",))
        h1, h = mf.symbol("h1"), mf.symbol("h")
        result = mf.operations.solve_system((Eq(h1 + h, 3), Eq(h1 - h, 1)), for_=(h1, h))
        self.assertEqual(statements(result), (" (v2 h : ℚ) : (h + v2 = 3 ∧ (-1) * h + v2 = 1) ↔ (v2 = 2 ∧ h = 1)",))
        # sum_polynomial never writes the polynomial's own variable: i is the summation index, n the bound.
        for name in ("i", "n", "k", "ih"):
            with self.subTest(name=name):
                variable = mf.symbol(name)
                self.assertEqual(statements(mf.operations.sum_polynomial(Polynomial((1, 0, 1), variable))),
                                 (" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, ((i : ℚ) ^ 2 + 1) = (1 / 3) * (n : ℚ) ^ 3 + "
                                  "(1 / 2) * (n : ℚ) ^ 2 + (7 / 6) * (n : ℚ)",))

    def test_symbols_that_share_a_name_are_told_apart_by_the_system(self):
        def case():
            first, second = mf.symbol("x"), mf.symbol("x")
            return mf.operations.solve_system(LinearSystem(Matrix(((1, 1), (1, -1))), (3, 1), (first, second)))

        found = set()
        for order in (formal_cases.ASCENDING, formal_cases.DESCENDING, None):
            with formal_cases.symbol_uids(order):
                found.add(statements(case()))
        self.assertEqual(found, {(" (v2 x : ℚ) : (v2 + x = 3 ∧ v2 - x = 1) ↔ (v2 = 2 ∧ x = 1)",)})

    def test_system_over_size_limit_is_too_large(self):
        def system(size):
            unknowns = tuple(mf.symbol(f"x{index}") for index in range(size))
            return mf.operations.solve_system(LinearSystem(diagonal(size), tuple(range(size)), unknowns))

        self.assertRefused("too_large", to_lean, system(linalg.SYSTEM_MAX_UNKNOWNS + 1))
        self.assertTrue(to_lean(system(linalg.SYSTEM_MAX_UNKNOWNS)))

    def test_system_over_equation_limit_is_too_large(self):
        # Consistent systems in two unknowns, x = 1 and y = 2 solving every row x + k * y = 1 + 2 * k: only the
        # number of equations can refuse them, in either argument form.
        def as_system(count):
            x, y = mf.symbol("x"), mf.symbol("y")
            rows = Matrix(tuple((1, k) for k in range(count)))
            return mf.operations.solve_system(LinearSystem(rows, tuple(1 + 2 * k for k in range(count)), (x, y)))

        def as_equations(count):
            x, y = mf.symbol("x"), mf.symbol("y")
            return mf.operations.solve_system(tuple(Eq(x + k * y, 1 + 2 * k) for k in range(count)), for_=(x, y))

        for build in (as_system, as_equations):
            with self.subTest(build.__name__):
                self.assertRefused("too_large", to_lean, build(linalg.SYSTEM_MAX_EQUATIONS + 1))
                document = to_lean(build(linalg.SYSTEM_MAX_EQUATIONS))
                self.assertIn(f"h{linalg.SYSTEM_MAX_EQUATIONS}⟩", document.theorems[0].proof)


class MatrixTests(ExportTests):
    def test_matrix_over_size_limit_is_too_large(self):
        self.assertRefused("too_large", to_lean, mf.operations.det(diagonal(linalg.DET_MAX_ROWS + 1)))
        self.assertRefused("too_large", to_lean, mf.operations.inverse(diagonal(linalg.INVERSE_MAX_ROWS + 1)))
        self.assertRefused("too_large", to_lean, mf.operations.matrix_power(diagonal(linalg.POWER_MAX_ROWS + 1), 2))
        self.assertTrue(to_lean(mf.operations.matrix_power(diagonal(linalg.POWER_MAX_ROWS, 2), 2)))
        # MathForge's default limits build at most 4096 entries, the trace's limit of 64 x 64.
        with computation(ComputationLimits(max_matrix_entries=(linalg.TRACE_MAX_ROWS + 1) ** 2)):
            large = diagonal(linalg.TRACE_MAX_ROWS + 1)
        self.assertRefused("too_large", export_value, "trace", {"A": large}, R(linalg.TRACE_MAX_ROWS + 1), ())
        self.assertTrue(to_lean(mf.operations.trace(diagonal(linalg.TRACE_MAX_ROWS))))
        # The limits themselves export.
        self.assertTrue(to_lean(mf.operations.det(diagonal(linalg.DET_MAX_ROWS))))
        self.assertTrue(to_lean(mf.operations.inverse(diagonal(linalg.INVERSE_MAX_ROWS, 2))))

    def test_power_limits(self):
        fibonacci = Matrix(((1, 1), (1, 0)))
        self.assertRefused("too_large", to_lean, mf.operations.matrix_power(fibonacci, linalg.POWER_MAX_EXPONENT + 1))
        largest = to_lean(mf.operations.matrix_power(fibonacci, linalg.POWER_MAX_EXPONENT))
        self.assertIn(f"set_option maxRecDepth {linalg.POWER_RECURSION_DEPTH} in decide +kernel",
                      largest.theorems[0].proof)
        self.assertEqual(to_lean(mf.operations.matrix_power(fibonacci, 10)).theorems[0].proof, "by\n  decide +kernel")
        # The work limit refuses the 2 x 2 matrix at POWER_MAX_EXPONENT + 1 as well; a 1 x 1 matrix is refused by the
        # exponent limit alone.
        one = Matrix(((-1,),))
        self.assertRefused("too_large", to_lean, mf.operations.matrix_power(one, linalg.POWER_MAX_EXPONENT + 1))
        self.assertTrue(to_lean(mf.operations.matrix_power(one, linalg.POWER_MAX_EXPONENT)))
        # rows ** 3 * k above the work limit, and entries that would outgrow MAX_DIGITS (checked on the arguments,
        # so a wrong value never makes the kernel compute an enormous power).
        cube = Matrix(((1, 1, 0), (0, 1, 1), (0, 0, 1)))
        self.assertRefused("too_large", export_value, "matrix_power", {"M": cube, "k": 889}, cube, ())
        huge = Matrix(((10 ** 40, 1), (1, 0)))
        self.assertRefused("too_large", export_value, "matrix_power", {"M": huge, "k": 200}, huge, ())
        # The entry bound of this shear is 8 bits (2 * 63 = 126 has 7, the denominator 1 has 1), so k * 8 reaches
        # POWER_MAX_BITS exactly at k = POWER_MAX_BITS / 8; its true powers stay small and export up to that k.
        shear = Matrix(((1, 63), (0, 1)))
        self.assertEqual(linalg.POWER_MAX_BITS % 8, 0)
        at_bound = linalg.POWER_MAX_BITS // 8
        self.assertTrue(to_lean(mf.operations.matrix_power(shear, at_bound)))
        self.assertRefused("too_large", to_lean, mf.operations.matrix_power(shear, at_bound + 1))

    def test_inputs_outside_the_table_are_out_of_scope(self):
        square = Matrix(((1, 2), (3, 4)))
        wide = Matrix(((1, 2, 3), (4, 5, 6)))
        self.assertRefused("out_of_scope", export_value, "matrix_power", {"M": square, "k": -1}, square, ())
        self.assertRefused("out_of_scope", export_value, "matrix_power", {"M": square, "k": True}, square, ())
        self.assertRefused("out_of_scope", export_value, "det", {"A": wide}, R(1), ())
        self.assertRefused("out_of_scope", export_value, "det", {"A": ((1, 2), (3, 4))}, R(-2), ())
        self.assertRefused("out_of_scope", export_value, "det", {"A": square}, 2.0, ())
        self.assertRefused("out_of_scope", export_value, "inverse", {"A": square}, diagonal(3), ())
        self.assertRefused("out_of_scope", export_value, "trace", {"A": Matrix((), ncols=0)}, R(0), ())
        self.assertRefused("no_value", to_lean, mf.operations.matrix_power(square, -1))
        self.assertRefused("no_value", to_lean, mf.operations.inverse(Matrix(((1, 2), (2, 4)))))


class SeriesTests(ExportTests):
    def test_constant_term_and_summation_range(self):
        x = mf.symbol("x")
        self.assertEqual(statements(mf.operations.sum_polynomial(Polynomial((1,), x))),
                         (" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, (1 : ℚ) = (n : ℚ)",))
        self.assertEqual(statements(mf.operations.sum_polynomial(Polynomial((R(-1, 2),), x))),
                         (" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, ((-1 / 2) : ℚ) = (-1 / 2) * (n : ℚ)",))
        self.assertEqual(statements(mf.operations.sum_polynomial(Polynomial((0,), x))),
                         (" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, (0 : ℚ) = 0",))
        self.assertEqual(statements(mf.operations.sum_polynomial(Polynomial((0, 1), x))),
                         (" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, ((i : ℚ)) = (1 / 2) * (n : ℚ) ^ 2 + (1 / 2) * (n : ℚ)",))

    def test_sum_polynomial_limits(self):
        x = mf.symbol("x")
        high = Polynomial((0,) * (series.SUM_MAX_DEGREE + 1) + (1,), x)
        self.assertRefused("too_large", to_lean, mf.operations.sum_polynomial(high))
        # The true sum of that polynomial is refused by the value's degree too; a value of degree 1 passes that check,
        # so here only the polynomial's own limit refuses.
        self.assertRefused("too_large", export_value, "sum_polynomial", {"polynomial": high}, Polynomial((0, 1), x), ())
        self.assertTrue(to_lean(mf.operations.sum_polynomial(Polynomial((0,) * series.SUM_MAX_DEGREE + (1,), x))))
        too_high = Polynomial((0,) * (series.SUM_MAX_DEGREE + 2) + (1,), x)
        self.assertRefused("too_large", export_value, "sum_polynomial", {"polynomial": Polynomial((1,), x)},
                           too_high, ())
        self.assertRefused("out_of_scope", export_value, "sum_polynomial", {"polynomial": x ** 2 + 1},
                           Polynomial((0, 1), x), ())

    def test_geometric_proofs(self):
        def proof(*arguments):
            return to_lean(mf.operations.geometric_sum(*arguments)).theorems[0].proof

        self.assertEqual(proof(3, 2, 5), "by\n  rw [← Finset.mul_sum, geom_sum_eq (by norm_num)]\n  norm_num")
        self.assertEqual(proof(3, 2, series.THRESHOLD), proof(3, 2, 5))
        self.assertEqual(proof(3, 2, series.THRESHOLD + 1),
                         "by\n  rw [← Finset.mul_sum, geom_sum_eq (by norm_num)]\n  "
                         f"set_option exponentiation.threshold {series.THRESHOLD + 1} in norm_num")
        self.assertIn("Finset.sum_const", proof(R(1, 2), 1, 10 ** 6))
        self.assertEqual(statements(mf.operations.geometric_sum(R(-1, 2), R(2, 3), 3)),
                         (" : ∑ i ∈ Finset.range 3, ((-1 / 2) : ℚ) * (2 / 3) ^ i = (-19 / 18)",))

    def test_geometric_limits(self):
        self.assertRefused("too_large", export_value, "geometric_sum",
                           {"first": 1, "ratio": -1, "count": series.GEOMETRIC_MAX_COUNT + 1}, R(0), ())
        self.assertTrue(export_value("geometric_sum", {"first": 1, "ratio": -1, "count": series.GEOMETRIC_MAX_COUNT},
                                     R(0), ()))
        # The power ratio ** count is bounded on the arguments, whatever value is handed in.
        self.assertRefused("too_large", export_value, "geometric_sum", {"first": 1, "ratio": 2, "count": 20_000},
                           R(5), ())
        # The ratio 2 has 2 bits, so count * 2 reaches GEOMETRIC_MAX_BITS exactly at count = GEOMETRIC_MAX_BITS / 2.
        self.assertEqual(series.GEOMETRIC_MAX_BITS % 2, 0)
        at_bound = series.GEOMETRIC_MAX_BITS // 2
        self.assertTrue(export_value("geometric_sum", {"first": 1, "ratio": 2, "count": at_bound}, R(5), ()))
        self.assertRefused("too_large", export_value, "geometric_sum", {"first": 1, "ratio": 2, "count": at_bound + 1},
                           R(5), ())
        self.assertRefused("too_large", export_value, "geometric_sum",
                           {"first": 1, "ratio": R(1, 10 ** 30), "count": 300}, R(5), ())
        self.assertRefused("out_of_scope", export_value, "geometric_sum", {"first": 1, "ratio": 2, "count": -1},
                           R(0), ())
        self.assertRefused("out_of_scope", export_value, "geometric_sum", {"first": 1.5, "ratio": 2, "count": 3},
                           R(0), ())


if __name__ == "__main__":
    unittest.main()
