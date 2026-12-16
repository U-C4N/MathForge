"""The counting exporters (v0.10, Lean bridge; Task 6): binomial, factorial, fibonacci, permutations_count, catalan
and derangements.

Each operation becomes one theorem over ℕ that a Mathlib function at the request's arguments equals the value
(Nat.choose, Nat.factorial, Nat.fib, Nat.descFactorial, catalan, numDerangements). These tests pin the statements the
plan fixes, the zero arguments, the limits (the largest argument whose value still fits MAX_DIGITS digits, measured to
prove in well under a second at that size: docs/v0.10/notes/discrete.md), the choice of proof for Nat.choose and the
refusals. The shared checks of every area are test_formal_cases.py; the real compile is test_formal_compile.py with
MATHFORGE_LEAN_AREAS=discrete. Nothing here needs Lean.
"""

import math
import random
import unittest

import mathforge as mf
from mathforge.formal.export import export_value, to_lean
from mathforge.formal.exporters import discrete
from mathforge.formal.syntax import MAX_DIGITS, NotExportable

from . import cases_discrete

ops = mf.operations
OPERATIONS = ("binomial", "factorial", "fibonacci", "permutations_count", "catalan", "derangements")


def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def catalan(n):
    return math.comb(2 * n, n) // (n + 1)


def derangements(n):
    found = [1, 0]
    for count in range(2, n + 1):
        found.append((count - 1) * (found[-1] + found[-2]))
    return found[n]


def permutations(n, k):
    return math.perm(n, k) if k <= n else 0


def digits(value):
    return len(str(value))


def statements(document):
    return tuple(item.statement for item in document.theorems)


class DiscreteExporterTests(unittest.TestCase):
    def assertRefused(self, reason, call, *arguments):
        with self.assertRaises(NotExportable) as caught:
            call(*arguments)
        self.assertEqual(caught.exception.reason, reason, caught.exception)

    def test_exporters_are_registered(self):
        self.assertEqual(tuple(discrete.EXPORTERS), OPERATIONS)
        self.assertEqual(set(cases_discrete.CASES), set(OPERATIONS))

    def test_statements_fixed_by_the_plan(self):
        self.assertEqual(statements(to_lean(ops.binomial(10, 3))), (" : Nat.choose 10 3 = 120",))
        self.assertEqual(statements(to_lean(ops.factorial(10))), (" : Nat.factorial 10 = 3628800",))
        self.assertEqual(statements(to_lean(ops.fibonacci(30))), (" : Nat.fib 30 = 832040",))
        self.assertEqual(statements(to_lean(ops.permutations_count(10, 3))), (" : Nat.descFactorial 10 3 = 720",))
        self.assertEqual(statements(to_lean(ops.catalan(10))), (" : catalan 10 = 16796",))
        self.assertEqual(statements(to_lean(ops.derangements(10))), (" : numDerangements 10 = 1334961",))

    def test_zero_arguments(self):
        expected = ((ops.binomial(0, 0), " : Nat.choose 0 0 = 1"), (ops.factorial(0), " : Nat.factorial 0 = 1"),
                    (ops.fibonacci(0), " : Nat.fib 0 = 0"),
                    (ops.permutations_count(0, 0), " : Nat.descFactorial 0 0 = 1"),
                    (ops.catalan(0), " : catalan 0 = 1"), (ops.derangements(0), " : numDerangements 0 = 1"))
        for result, statement in expected:
            with self.subTest(statement=statement):
                document = to_lean(result)
                self.assertEqual(statements(document), (statement,))
                self.assertIn("theorem mf_", document.source())

    def test_k_above_n_gives_zero(self):
        for result, statement in ((ops.binomial(3, 10), " : Nat.choose 3 10 = 0"),
                                  (ops.binomial(3, 10 ** 30), f" : Nat.choose 3 {10 ** 30} = 0"),
                                  (ops.permutations_count(5, 7), " : Nat.descFactorial 5 7 = 0"),
                                  (ops.permutations_count(3, 10 ** 30), f" : Nat.descFactorial 3 {10 ** 30} = 0")):
            with self.subTest(statement=statement):
                self.assertEqual(statements(to_lean(result)), (statement,))

    def test_binomial_proof_works_on_the_smaller_side(self):
        def proof(n, k):
            return to_lean(ops.binomial(n, k)).theorems[0].proof

        self.assertEqual(proof(200, 100), "by\n  rw [Nat.choose_eq_descFactorial_div_factorial]\n  norm_num")
        self.assertEqual(proof(2000, 1990), "by\n  rw [Nat.choose_symm_of_eq_add (show (2000 : ℕ) = 1990 + 10 by "
                                            "norm_num), Nat.choose_eq_descFactorial_div_factorial]\n  norm_num")
        self.assertEqual(proof(5, 5), "by\n  rw [Nat.choose_symm_of_eq_add (show (5 : ℕ) = 5 + 0 by norm_num), "
                                      "Nat.choose_eq_descFactorial_div_factorial]\n  norm_num")
        self.assertEqual(proof(3, 10 ** 30), "by\n  exact Nat.choose_eq_zero_of_lt (by norm_num)")
        big = 10 ** 30 + 7
        self.assertIn(f"(show ({big} : ℕ) = {big - 3} + 3 by norm_num)", proof(big, big - 3))

    def test_proofs_of_the_other_operations(self):
        self.assertEqual(to_lean(ops.factorial(10)).theorems[0].proof, "by\n  norm_num")
        self.assertEqual(to_lean(ops.fibonacci(30)).theorems[0].proof, "by\n  norm_num")
        self.assertEqual(to_lean(ops.permutations_count(10, 3)).theorems[0].proof, "by\n  norm_num")
        self.assertEqual(to_lean(ops.catalan(10)).theorems[0].proof,
                         "by\n  rw [catalan_eq_centralBinom_div, Nat.centralBinom_eq_two_mul_choose, "
                         "Nat.choose_eq_descFactorial_div_factorial]\n  norm_num")
        self.assertEqual(to_lean(ops.derangements(10)).theorems[0].proof, "by\n  decide +kernel")

    def test_proves_and_not_proved(self):
        expected = ((ops.binomial(10, 3), "C(10, 3) = 120"), (ops.factorial(10), "10! = 3628800"),
                    (ops.fibonacci(30), "F(30) = 832040, where F(0) = 0 and F(1) = 1"),
                    (ops.permutations_count(10, 3),
                     "P(10, 3) = 720, the number of ordered selections of 3 of 10 items"),
                    (ops.catalan(10), "the Catalan number Cat(10) = 16796"),
                    (ops.derangements(10), "D(10) = 1334961, the number of derangements of 10 items"))
        for result, proves in expected:
            with self.subTest(proves=proves):
                item = to_lean(result).theorems[0]
                self.assertEqual(item.proves, proves)
                self.assertEqual(item.not_proved, ())

    def test_limits_follow_the_digit_cap(self):
        for limit, function in ((discrete.FACTORIAL_MAX_N, math.factorial), (discrete.FIBONACCI_MAX_N, fibonacci),
                                (discrete.CATALAN_MAX_N, catalan), (discrete.DERANGEMENTS_MAX_N, derangements)):
            with self.subTest(function=function.__name__):
                self.assertLessEqual(digits(function(limit)), MAX_DIGITS)
                self.assertGreater(digits(function(limit + 1)), MAX_DIGITS)
        smaller = discrete.BINOMIAL_MAX_SMALLER
        self.assertLessEqual(digits(math.comb(2 * smaller, smaller)), MAX_DIGITS)
        self.assertGreater(digits(math.comb(2 * smaller + 2, smaller + 1)), MAX_DIGITS)
        self.assertTrue(2 ** discrete.MAX_VALUE_BITS > 10 ** MAX_DIGITS >= 2 ** (discrete.MAX_VALUE_BITS - 1))

    def test_at_the_limit_exports(self):
        for result in (ops.factorial(807), ops.fibonacci(9571), ops.catalan(3331), ops.derangements(808),
                       ops.binomial(6650, 3325), ops.permutations_count(807, 807)):
            with self.subTest(operation=result.request.operation):
                self.assertEqual(len(to_lean(result).theorems), 1)

    def test_over_limit_is_too_large(self):
        for result in (ops.factorial(808), ops.fibonacci(9572), ops.catalan(3332), ops.derangements(809),
                       ops.binomial(6652, 3326), ops.permutations_count(808, 808), ops.permutations_count(808, 807)):
            with self.subTest(operation=result.request.operation, arguments=dict(result.request.arguments)):
                self.assertRefused("too_large", to_lean, result)

    def test_arguments_alone_bound_the_work(self):
        """A wrong value never makes the proof compute a huge count: the arguments are bounded first."""
        for operation, arguments in (("factorial", {"n": 10 ** 6}), ("fibonacci", {"n": 10 ** 30}),
                                     ("catalan", {"n": 10 ** 5}), ("derangements", {"n": 5000}),
                                     ("binomial", {"n": 10 ** 6, "k": 5 * 10 ** 5}),
                                     ("binomial", {"n": 10 ** 40, "k": 400}),
                                     ("binomial", {"n": 10 ** 40, "k": 10 ** 40 - 400}),
                                     ("permutations_count", {"n": 10 ** 40, "k": 400}),
                                     ("permutations_count", {"n": 10 ** 6, "k": 10 ** 6})):
            with self.subTest(operation=operation, arguments=arguments):
                self.assertRefused("too_large", export_value, operation, arguments, 1, ())

    def test_bounds_refuse_only_values_past_the_digit_cap(self):
        """Near the boundary, the binomial and permutation bounds refuse an input only when its value has more than
        MAX_DIGITS digits; every other value exports."""
        chooser = random.Random(20261214)
        samples = [(2 * m + extra, m) for m in (3320, 3325, 3326, 3330) for extra in (0, 1, 2, 50)]
        samples += [(10 ** 30 + 7, k) for k in range(60, 80)] + [(2 ** 100, k) for k in range(60, 75)]
        for _ in range(60):
            k = chooser.randint(1, 400)
            n = chooser.randint(k, max(k, 10 ** chooser.randint(2, 70)))
            samples += [(n, k), (n, n - k)]
        for n, k in samples:
            # P(n, k) >= k! is far past the cap for k > 900, where math.perm would only take time.
            for operation, count in (("binomial", math.comb), ("permutations_count", permutations)):
                if operation == "permutations_count" and k > 900:
                    continue
                value = count(n, k)
                with self.subTest(operation=operation, n=n, k=k):
                    if value >= 10 ** MAX_DIGITS:
                        self.assertRefused("too_large", export_value, operation, {"n": n, "k": k}, value, ())
                    else:
                        self.assertEqual(len(export_value(operation, {"n": n, "k": k}, value, ()).theorems), 1)

    def test_inputs_outside_the_table_are_out_of_scope(self):
        for operation, arguments, value in (("factorial", {"n": -1}, 1), ("factorial", {"n": True}, 1),
                                            ("factorial", {"n": 3.0}, 6), ("factorial", {}, 1),
                                            ("binomial", {"n": 5, "k": -1}, 0), ("binomial", {"n": 5}, 1),
                                            ("permutations_count", {"n": -5, "k": 2}, 30),
                                            ("factorial", {"n": 3}, -6), ("factorial", {"n": 3}, True),
                                            ("fibonacci", {"n": 3}, 2.0), ("catalan", {"n": 3}, None),
                                            ("derangements", {"n": "3"}, 2)):
            with self.subTest(operation=operation, arguments=arguments, value=value):
                self.assertRefused("out_of_scope", export_value, operation, arguments, value, ())

    def test_wrong_values_are_engine_mistakes(self):
        wrong = cases_discrete.WRONG
        self.assertEqual(wrong["binomial"](120), math.perm(10, 3))
        self.assertEqual(wrong["factorial"](math.factorial(10)), math.factorial(9))
        self.assertEqual(wrong["fibonacci"](832040), fibonacci(31))
        self.assertEqual(wrong["permutations_count"](720), math.comb(10, 3))
        self.assertEqual(wrong["catalan"](16796), math.comb(20, 10))
        self.assertEqual(wrong["derangements"](1334961), math.floor(math.factorial(10) / math.e))
        for operation in OPERATIONS:
            with self.subTest(operation=operation):
                result = cases_discrete.CASES[operation][0]()
                document = export_value(operation, dict(result.request.arguments), wrong[operation](result.value), ())
                self.assertNotEqual(statements(document), statements(to_lean(result)))


if __name__ == "__main__":
    unittest.main()
