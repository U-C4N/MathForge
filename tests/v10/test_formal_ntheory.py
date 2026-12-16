"""The number theory exporters (v0.10, Lean bridge): statement types, scope, limits and what stays unproved.

The shared checks of test_formal_cases.py run over tests/v10/cases_ntheory.py and test_formal_compile.py compiles the
same cases with the real Lean (MATHFORGE_LEAN_TESTS=1, MATHFORGE_LEAN_AREAS=ntheory). The tests here pin what those
cannot see: integer statements stay in ℤ, the inputs outside the plan's table are refused as out_of_scope, the inputs
above a measured limit as too_large, a value of the wrong shape never escapes as a TypeError, the factorization a
totient or divisors proof rests on is checked, and the theorems carry the plan's "not proved" items. The review of
2026-12-15 found wrong values that the plan's statements proved (REVIEWED_*, reviewed_divisors): the statements of
pell_fundamental and sqrt_mod now say more than the table, the tests here pin the clauses that make those values
false, and divisors that are not strictly increasing are refused. Only CompileTests compiles (MATHFORGE_LEAN_TESTS=1):
those wrong values next to the true ones.
"""

import dataclasses
import itertools
import math
import os
import unittest

import mathforge as mf
from mathforge.formal import check_lean, combined_source, to_lean
from mathforge.formal.export import evidence_of, export_value
from mathforge.formal.exporters import ntheory
from mathforge.formal.runner import find_toolchain, scan_source
from mathforge.formal.syntax import MAX_DIGITS, NotExportable, lean_int

from . import formal_cases

ops = mf.operations
LEAN_TESTS = os.environ.get("MATHFORGE_LEAN_TESTS") == "1"
PRIME_30 = 10 ** 30 + 57

# The wrong values that the review of 2026-12-15 found proved by the statements of the plan's table. Pell: (-x, y)
# for these d. sqrt_mod: (a, p, roots), roots outside [0, p), unsorted, repeated or one too many.
REVIEWED_PELL = (61, 2, 13, 991)
REVIEWED_SQRT_MOD = ((2, 7, (10, 4)), (2, 7, (3, 11)), (2, 7, (-4, 4)), (2, 7, (-3, 3)), (2, 7, (4, 3)),
                     (2, 7, (3, 3)), (2, 7, (3, 4, 10)), (2, 7, (3, 3, 4)), (0, 7, (7,)), (0, 7, (0, 7)),
                     (0, 13, (0, 13)), (1, 2, (3,)), (1, 2, (1, 1)), (-3, 7, (9, 5)), (3, 13, (4, -4)),
                     (4, PRIME_30, (2, -2)), (4, PRIME_30, (2, PRIME_30 + 2)))


def reviewed_divisors():
    """(n, value) of the review: divisors listed twice or out of order, which the set literal alone proved."""
    many, power = ops.divisors(720720).value, ops.divisors(2 ** 40).value
    return ((12, (1, 2, 2, 3, 4, 6, 12)), (12, (12, 6, 4, 3, 2, 1)), (12, (1, 3, 2, 4, 6, 12)),
            (12, (1, 1, 2, 3, 4, 6, 12, 12)), (36, (1, 2, 3, 4, 6, 6, 9, 12, 18, 36)), (1, (1, 1)),
            (4, (1, 2, 2, 4)), (4, (4, 2, 1)), (4, (1, 2, 4, 4, 4)), (720720, many[::-1]),
            (2 ** 40, power + power[-1:]))


def statements(result):
    return tuple(item.statement for item in to_lean(result).theorems)


def statements_of(operation, arguments, value, evidence):
    return tuple(item.statement for item in export_value(operation, arguments, value, evidence).theorems)


def theorems_of(result):
    return to_lean(result).theorems


class StatementTests(unittest.TestCase):
    def test_negative_inputs_stay_in_integers(self):
        (gcd,) = statements(ops.integer_gcd(-12, 18))
        self.assertIn("(-12)", gcd)
        self.assertNotIn("ℕ", gcd)
        self.assertEqual(gcd, " : Int.gcd (-12) 18 = 6")
        (pell,) = statements(ops.pell_fundamental(61))
        self.assertIn("ℤ", pell)

    def test_negative_dividends_use_integer_remainders(self):
        self.assertEqual(statements(ops.mod_inverse(-3, 7)),
                         (" : (((-3) : ℤ) * 2) % 7 = 1 ∧ (0 : ℤ) ≤ 2 ∧ (2 : ℤ) < 7",))
        self.assertEqual(statements(ops.crt(((-1, 3), (0, 4)))),
                         (" : (8 : ℤ) % 3 = (-1) % 3 ∧ (8 : ℤ) % 4 = 0 % 4 ∧ (0 : ℤ) ≤ 8 ∧ (8 : ℤ) < 12",))
        self.assertEqual(statements(ops.sqrt_mod(-3, 7)),
                         (" : (2 : ℤ) ^ 2 % 7 = (-3) % 7 ∧ (5 : ℤ) ^ 2 % 7 = (-3) % 7 ∧ (0 : ℤ) ≤ 2 ∧ (2 : ℤ) < 5 ∧ "
                          "(5 : ℤ) < 7",))

    def test_xgcd_with_a_negative_input(self):
        self.assertEqual(statements(ops.integer_xgcd(-240, 46)),
                         (" : Int.gcd (-240) 46 = 2 ∧ ((-240) : ℤ) * 9 + 46 * 47 = 2",))

    def test_modular_powers_live_in_the_naturals(self):
        self.assertEqual(statements(ops.discrete_log(3, 30, 17)), (" : 3 ^ 4 % 17 = 30 % 17",))
        self.assertEqual(statements(ops.powmod(0, 0, 7)), (" : 0 ^ 0 % 7 = 1",))
        self.assertEqual(statements(ops.powmod(2, 10, 1)), (" : 2 ^ 10 % 1 = 0",))

    def test_crt_without_congruences_states_the_bounds(self):
        self.assertEqual(statements(ops.crt(())), (" : (0 : ℤ) ≤ 0 ∧ (0 : ℤ) < 1",))

    def test_diophantine_family(self):
        self.assertEqual(statements(ops.linear_diophantine(-6, 9, 15)),
                         (" : ((-6) : ℤ) * 2 + 9 * 3 = 15 ∧ ∀ t : ℤ, (-6) * (2 + 3 * t) + 9 * (3 + 2 * t) = 15",))

    def test_divisors_and_totient(self):
        self.assertEqual(statements(ops.divisors(1)), (" : Nat.divisors 1 = {1}",))
        self.assertEqual(statements(ops.totient(1)), (" : Nat.totient 1 = 1",))
        self.assertEqual(statements(ops.divisors(999983 * 1000003)),
                         (" : Nat.divisors 999985999949 = {1, 999983, 1000003, 999985999949}",))

    def test_pell_states_the_sign_of_x(self):
        # x enters the equation only as x ^ 2: without 0 < x the value (-x, y) was proved (review of 2026-12-15).
        self.assertEqual(statements(ops.pell_fundamental(2)), (" : (3 : ℤ) ^ 2 - 2 * 2 ^ 2 = 1 ∧ (0 : ℤ) < 3 ∧ "
                                                               "(0 : ℤ) < 2",))
        for d in (61, 2, 13, 991):
            with self.subTest(d=d):
                result = ops.pell_fundamental(d)
                x, y = result.value
                (statement,) = statements_of("pell_fundamental", {"d": d}, (-x, y), evidence_of(result))
                self.assertTrue(statement.endswith(f" ∧ (0 : ℤ) < {lean_int(-x)} ∧ (0 : ℤ) < {lean_int(y)}"),
                                statement)

    def test_sqrt_mod_states_the_range_and_order_of_the_roots(self):
        # Each root squared to a modulo p, but roots outside [0, p), unsorted or repeated were proved (review of
        # 2026-12-15); the chain 0 ≤ r_1 < r_2 < p now states what the sorted tuple of residues claims.
        self.assertEqual(statements(ops.sqrt_mod(0, 7)), (" : (0 : ℤ) ^ 2 % 7 = 0 % 7 ∧ (0 : ℤ) ≤ 0 ∧ (0 : ℤ) < 7",))
        self.assertEqual(statements(ops.sqrt_mod(1, 2)), (" : (1 : ℤ) ^ 2 % 2 = 1 % 2 ∧ (0 : ℤ) ≤ 1 ∧ (1 : ℤ) < 2",))
        for a, p, value in REVIEWED_SQRT_MOD:
            if len(value) > ntheory.SQRT_MOD_MAX_ROOTS:
                continue
            with self.subTest(a=a, p=p, value=value):
                roots = [lean_int(root) for root in value]
                chain = " ∧ ".join([f"(0 : ℤ) ≤ {roots[0]}"] + [f"({low} : ℤ) < {high}" for low, high
                                                                 in zip(roots, roots[1:] + [lean_int(p)])])
                (statement,) = statements_of("sqrt_mod", {"a": a, "p": p}, value, ())
                self.assertTrue(statement.endswith(" ∧ " + chain), statement)


    def test_factorization_proofs(self):
        (item,) = theorems_of(ops.totient(36))
        self.assertEqual(item.proof, "by\n"
                         "  rw [show (36 : ℕ) = 2 ^ 2 * 3 ^ 2 by norm_num]\n"
                         "  rw [Nat.totient_mul (by norm_num : Nat.Coprime (2 ^ 2) (3 ^ 2))]\n"
                         "  rw [Nat.totient_prime_pow (by norm_num : Nat.Prime 2) (by norm_num : 0 < 2)]\n"
                         "  rw [Nat.totient_prime_pow (by norm_num : Nat.Prime 3) (by norm_num : 0 < 2)]\n"
                         "  norm_num")
        (item,) = theorems_of(ops.divisors(12))
        self.assertEqual(item.proof, "by\n"
                         "  rw [show Nat.divisors 12 = Nat.divisors (2 ^ 2 * 3 ^ 1) by norm_num]\n"
                         "  simp only [Nat.divisors_mul]\n"
                         "  rw [Nat.divisors_prime_pow (by norm_num : Nat.Prime 2) 2]\n"
                         "  rw [Nat.divisors_prime_pow (by norm_num : Nat.Prime 3) 1]\n"
                         "  decide +kernel")

    def test_large_exponents_raise_the_exponentiation_threshold(self):
        (item,) = theorems_of(ops.integer_nth_root(10 ** 600, 300))
        self.assertEqual(item.statement, " : (100 : ℤ) ^ 300 ≤ " + "1" + "0" * 600 + " ∧ (" + "1" + "0" * 600
                         + " : ℤ) < (100 + 1) ^ 300")
        self.assertEqual(item.proof, "by\n  set_option exponentiation.threshold 300 in\n  norm_num")
        (small,) = theorems_of(ops.integer_nth_root(30, 3))
        self.assertEqual(small.proof, "by\n  norm_num")
        (edge,) = theorems_of(ops.integer_nth_root(5, ntheory.EXPONENT_THRESHOLD))
        self.assertEqual(edge.proof, "by\n  norm_num")
        (power,) = theorems_of(ops.totient(2 ** 1000 * 3))
        self.assertTrue(power.proof.startswith("by\n  set_option exponentiation.threshold 1000 in\n  rw [show"),
                        power.proof)

    def test_powmod_proof_never_rewrites_with_the_core_power(self):
        for result in (ops.powmod(7, 123456, 1000003), ops.discrete_log(3, 13, 17)):
            with self.subTest(operation=result.request.operation):
                (item,) = theorems_of(result)
                self.assertIn("x ^ y % z = Nat.powMod x y z", item.proof)
                self.assertTrue(item.proof.endswith("rw [key]\n  decide +kernel"), item.proof)
                self.assertNotIn("← Nat.powMod_def", item.proof)

    def test_sources_pass_the_scan(self):
        for result in (ops.totient(10 ** 30), ops.divisors(720720), ops.integer_nth_root(10 ** 600, 300),
                       ops.linear_diophantine(-6, 9, 15), ops.discrete_log(2, 1, 11), ops.totient(2 ** 1000 * 3),
                       ops.crt(((2, 3), (3, 5), (2, 7))), ops.legendre_symbol(2, 7)):
            with self.subTest(operation=result.request.operation):
                self.assertIsNone(scan_source(to_lean(result).source()))


class ScopeTests(unittest.TestCase):
    def assertRefused(self, result, reason="out_of_scope"):
        with self.assertRaises(NotExportable) as caught:
            to_lean(result)
        self.assertEqual(caught.exception.reason, reason, caught.exception)

    def test_out_of_scope(self):
        for result in (ops.mod_inverse(5, 1), ops.powmod(-7, 5, 11), ops.powmod(3, -1, 7),
                       ops.discrete_log(-3, 13, 17), ops.sqrt_mod(3, 7)):
            with self.subTest(operation=result.request.operation, arguments=result.request.arguments):
                self.assertTrue(mf.verify(result).verified)  # The value is right; only the statement is missing.
                self.assertRefused(result)

    def test_results_without_a_solution_are_out_of_scope(self):
        for result in (ops.two_squares(3), ops.crt(((2, 4), (3, 6))), ops.linear_diophantine(6, 9, 14),
                       ops.discrete_log(2, 3, 7), ops.discrete_log(3, -13, 17), ops.divisors(-12)):
            with self.subTest(operation=result.request.operation, arguments=result.request.arguments):
                self.assertTrue(mf.verify(result).verified)
                self.assertRefused(result)

    def test_values_of_the_wrong_shape_are_refused(self):
        refused = (("integer_gcd", {"a": 12, "b": 18}, -6), ("integer_gcd", {"a": 12, "b": 18}, True),
                   ("integer_gcd", {"a": 12}, 6), ("integer_lcm", {"a": 4.0, "b": 6}, 12),
                   ("integer_xgcd", {"a": 240, "b": 46}, (2, -9)),
                   ("mod_inverse", {"a": 3, "modulus": 7}, None),
                   ("powmod", {"base": 2, "exponent": 3, "modulus": 5}, -2),
                   ("powmod", {"base": 2, "exponent": 3, "modulus": 0}, 8),
                   ("discrete_log", {"base": 3, "target": 13, "p": 17}, 4),
                   ("integer_nth_root", {"n": 30, "k": 0}, 1), ("integer_nth_root", {"n": 30, "k": 3}, -3),
                   ("jacobi_symbol", {"a": 2, "n": 14}, 1), ("legendre_symbol", {"a": 2, "p": -7}, 1),
                   ("pell_fundamental", {"d": 2}, (3, None)), ("sqrt_mod", {"a": 2, "p": 7}, [3, 4]),
                   ("divisors", {"n": 12}, (1, -2)), ("divisors", {"n": 0}, ()),
                   ("crt", {"congruences": ((2, 3),)}, (2, 3)), ("crt", {"congruences": 5}, None),
                   ("crt", {"congruences": ((2, 0),)}, ops.crt(((2, 3),)).value),
                   ("two_squares", {"n": 3}, ops.two_squares(3).value),
                   ("linear_diophantine", {"a": 6, "b": 9, "c": 15}, (1, 1, 3, -2)))
        for operation, arguments, value in refused:
            with self.subTest(operation=operation, arguments=arguments, value=value):
                with self.assertRaises(NotExportable) as caught:
                    export_value(operation, arguments, value, ())
                self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_the_factorization_is_checked(self):
        result = ops.totient(36)
        factorization, certificate = evidence_of(result)
        product_12 = dataclasses.replace(factorization, factors=((2, 2), (3, 1)))
        composite = dataclasses.replace(factorization, factors=((4, 1), (9, 1)))
        negative = dataclasses.replace(factorization, sign=-1)
        for evidence in ((), (product_12, certificate), (composite, certificate), (negative, certificate),
                         (None, certificate), ((2, 2), (3, 2))):
            for operation, value in (("totient", 12), ("divisors", (1, 2, 3, 4, 6, 9, 12, 18, 36))):
                with self.subTest(operation=operation, evidence=evidence):
                    with self.assertRaises(NotExportable) as caught:
                        export_value(operation, {"n": 36}, value, evidence)
                    self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_pell_needs_a_d_with_positive_solutions(self):
        # d = 0 makes (1, y) a true statement for every y; d < 0 and squares have no solution with y > 0.
        for d, value in ((0, (1, 5)), (1, (1, 1)), (4, (3, 1)), (-2, (1, 1)), (10 ** 30, (1, 1))):
            with self.subTest(d=d):
                with self.assertRaises(NotExportable) as caught:
                    export_value("pell_fundamental", {"d": d}, value, ())
                self.assertEqual(caught.exception.reason, "out_of_scope")
        with self.assertRaises(NotExportable) as caught:
            export_value("pell_fundamental", {"d": 10 ** MAX_DIGITS}, (1, 1), ())   # before any isqrt
        self.assertEqual(caught.exception.reason, "too_large")

    def test_sqrt_mod_has_at_most_two_roots(self):
        # A prime modulus has at most two square roots; 256 roots of 1 modulo a product of eight primes exceeded
        # Lean's recursion depth (review of 2026-12-15).
        primes = [p for p in range(1001, 1100) if all(p % q for q in range(2, math.isqrt(p) + 1))][:8]
        modulus = math.prod(primes)
        roots = tuple(sorted({sum(sign * (modulus // p) * pow(modulus // p, -1, p) for sign, p in zip(signs, primes))
                              % modulus for signs in itertools.product((1, -1), repeat=len(primes))}))
        self.assertEqual(len(roots), 256)
        self.assertTrue(all(root * root % modulus == 1 for root in roots))
        for a, p, value in ((2, 7, (3, 4, 10)), (2, 7, (3, 3, 4)), (1, modulus, roots)):
            with self.subTest(p=p, roots=len(value)):
                with self.assertRaises(NotExportable) as caught:
                    export_value("sqrt_mod", {"a": a, "p": p}, value, ())
                self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_divisors_out_of_order_or_repeated_are_refused(self):
        # A set literal forgets order and repetition: (1, 2, 2, 3, 4, 6, 12) was proved (review of 2026-12-15).
        for n, value in reviewed_divisors():
            with self.subTest(n=n, value=value[:12]):
                with self.assertRaises(NotExportable) as caught:
                    export_value("divisors", {"n": n}, value, evidence_of(ops.divisors(n)))
                self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_a_huge_exponent_in_the_evidence_is_refused_before_any_power(self):
        factorization, certificate = evidence_of(ops.totient(36))
        huge = dataclasses.replace(factorization, factors=((2, 10 ** 12), (3, 2)))
        with self.assertRaises(NotExportable) as caught:
            export_value("totient", {"n": 36}, 12, (huge, certificate))
        self.assertEqual(caught.exception.reason, "out_of_scope")


class LimitTests(unittest.TestCase):
    def assertTooLarge(self, result):
        self.assertTrue(mf.verify(result).verified)
        with self.assertRaises(NotExportable) as caught:
            to_lean(result)
        self.assertEqual(caught.exception.reason, "too_large", caught.exception)

    def test_limits(self):
        above = 1048583                                                 # the least prime above FACTOR_MAX_PRIME
        self.assertGreater(above, ntheory.FACTOR_MAX_PRIME)
        self.assertTooLarge(ops.totient(2 * above))
        self.assertTooLarge(ops.divisors(2 * above))
        primes = [p for p in range(2, 200) if all(p % q for q in range(2, p))][:ntheory.FACTOR_MAX_FACTORS + 1]
        self.assertTooLarge(ops.totient(math.prod(primes)))
        self.assertTooLarge(ops.divisors(2 ** 4 * 3 ** 2 * 5 * 7 * 11 * 13 * 17))   # 480 divisors
        self.assertTooLarge(ops.divisors(2 ** 141))                     # 142 * 142 > DIVISORS_MAX_WORK
        self.assertTooLarge(ops.divisors(2 ** 119 * 3))                 # 240 * 120, measured 45 s
        self.assertGreater(142 * 142, ntheory.DIVISORS_MAX_WORK)
        self.assertTooLarge(ops.integer_nth_root(5, ntheory.ROOT_MAX_BITS // 2 + 1))
        self.assertTooLarge(ops.crt(tuple((index, 1) for index in range(ntheory.CRT_MAX_CONGRUENCES + 1))))
        self.assertTooLarge(ops.powmod(3, 10 ** MAX_DIGITS, 1000003))   # an exponent of MAX_DIGITS + 1 digits

    def test_the_largest_inputs_within_the_limits_export(self):
        largest = (ops.powmod(3, 10 ** (MAX_DIGITS - 1) + 7, 1000003), ops.totient(1048573 * 2),
                   ops.divisors(2 ** 140), ops.divisors(2 ** 79 * 3 ** 2), ops.divisors(720720),
                   ops.integer_nth_root(5, ntheory.ROOT_MAX_BITS // 2),
                   ops.crt(tuple((index, 1) for index in range(ntheory.CRT_MAX_CONGRUENCES))))
        for result in largest:
            with self.subTest(operation=result.request.operation):
                self.assertEqual(len(to_lean(result).theorems), 1)


class NotProvedTests(unittest.TestCase):
    def test_not_proved_lists(self):
        for result in (ops.linear_diophantine(6, 9, 15), ops.crt(((2, 3), (3, 5), (2, 7))), ops.two_squares(25),
                       ops.discrete_log(3, 13, 17), ops.legendre_symbol(2, 7), ops.pell_fundamental(61),
                       ops.sqrt_mod(2, 7)):
            with self.subTest(operation=result.request.operation):
                for item in theorems_of(result):
                    self.assertTrue(item.not_proved, item)

    def test_complete_statements_claim_nothing_more(self):
        for result in (ops.integer_gcd(12, 18), ops.integer_lcm(4, 6), ops.integer_xgcd(240, 46),
                       ops.mod_inverse(3, 7), ops.powmod(7, 5, 11), ops.integer_nth_root(30, 3),
                       ops.jacobi_symbol(2, 15), ops.totient(36), ops.divisors(12)):
            with self.subTest(operation=result.request.operation):
                for item in theorems_of(result):
                    self.assertEqual(item.not_proved, (), item)

    def test_not_proved_names_the_numbers(self):
        (crt,) = theorems_of(ops.crt(((2, 3), (3, 5), (2, 7))))
        self.assertEqual(crt.not_proved, ("the modulus 105 as the least common multiple of the moduli",
                                          "uniqueness of the solution modulo 105"))
        (log,) = theorems_of(ops.discrete_log(3, 13, 17))
        self.assertEqual(log.not_proved, ("minimality of the exponent 4", "the order 16 of 3 modulo 17"))
        (squares,) = theorems_of(ops.two_squares(25))
        self.assertEqual(squares.not_proved, ("the number of representations, 12",))
        (legendre,) = theorems_of(ops.legendre_symbol(2, 7))
        self.assertEqual(legendre.not_proved, ("primality of 7, which makes the Jacobi symbol the Legendre symbol",))
        (roots,) = theorems_of(ops.sqrt_mod(2, 7))
        self.assertEqual(roots.not_proved, ("absence of other square roots of 2 modulo 7 in [0, 7)",))
        (pell,) = theorems_of(ops.pell_fundamental(61))
        self.assertEqual(pell.not_proved, ("minimality: that no smaller positive solution exists",))


@unittest.skipUnless(LEAN_TESTS, "set MATHFORGE_LEAN_TESTS=1 to compile with the installed Lean toolchain")
class CompileTests(unittest.TestCase):
    """The wrong values of the review and the earlier wrong values, compiled with the real Lean next to the true
    values: no wrong value is proved, every true value is."""

    def test_wrong_values_of_the_review_are_not_proved(self):
        try:
            if "ntheory" not in formal_cases.selected_areas():
                self.skipTest("MATHFORGE_LEAN_AREAS does not name ntheory")
        except ValueError as error:
            raise AssertionError(str(error)) from None
        if find_toolchain() is None:
            raise AssertionError("MATHFORGE_LEAN_TESTS=1, but find_toolchain() found no Lean toolchain")
        true, wrong = [], []
        for d in REVIEWED_PELL:
            result = ops.pell_fundamental(d)
            x, y = result.value
            true.append(to_lean(result))
            wrong.append(export_value("pell_fundamental", {"d": d}, (-x, y), evidence_of(result)))
        wrong.append(export_value("pell_fundamental", {"d": 61}, (29718, 3805), ()))   # 29718 ^ 2 - 61 * 3805 ^ 2 = -1
        for a, p in sorted({(a, p) for a, p, _ in REVIEWED_SQRT_MOD}):
            true.append(to_lean(ops.sqrt_mod(a, p)))
        for a, p, value in REVIEWED_SQRT_MOD + ((2, 7, (3, 5)),):                     # 5 ^ 2 = 4 modulo 7
            if len(value) <= ntheory.SQRT_MOD_MAX_ROOTS:
                wrong.append(export_value("sqrt_mod", {"a": a, "p": p}, value, ()))
        found = {n: ops.divisors(n) for n in sorted({n for n, _ in reviewed_divisors()})}   # refused wrong values
        true += [to_lean(result) for result in found.values()]
        wrong.append(export_value("divisors", {"n": 12}, (1, 2, 3, 4, 6), evidence_of(found[12])))   # proper divisors
        report = check_lean(combined_source(true + wrong), timeout=900.0)
        self.assertIn(report.status, ("ok", "error"), (report.status, report.reason, report.messages[:3]))
        for document in true:
            for item in document.theorems:
                audit = report.theorem(item.name)
                with self.subTest(true=item.statement[:120]):
                    self.assertTrue(audit is not None and audit.proved, (report.status, report.reason, audit))
        for document in wrong:
            audits = [report.theorem(item.name) for item in document.theorems]
            with self.subTest(wrong=document.theorems[0].statement[:160]):
                self.assertFalse(all(audit is not None and audit.proved for audit in audits))


if __name__ == "__main__":
    unittest.main()
