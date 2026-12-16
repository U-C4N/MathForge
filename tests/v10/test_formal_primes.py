"""The primes exporters: Lucas certificates, composite proofs, prime gaps and their limits (v0.10, Lean bridge).

mathforge.formal.exporters.primes writes is_prime, factor_integer, next_prime and prev_prime as theorems about natural
numbers; tests/v10/cases_primes.py holds the cases that test_formal_cases.py checks and test_formal_compile.py compiles.
These tests pin what the shared checks cannot see: the certificate that primality receives, which proof each kind of
composite gets, the limits and the inputs that are out of scope. Nothing here needs Lean.
"""

import dataclasses
import functools
import unittest
from unittest.mock import patch

import mathforge as mf
from mathforge.formal import export_value, to_lean
from mathforge.formal.export import evidence_of
from mathforge.formal.exporters import primes
from mathforge.formal.exporters.primes import (LUCAS_BOUND, MAX_FACTORS, MAX_PRIME_DIGITS, NORM_NUM_PRIME_LIMIT,
                                               lucas_witnesses, prime_proof)
from mathforge.formal.syntax import NotExportable
from mathforge.number_theory import IntegerFactorization

from . import cases_primes

LARGE = 10 ** 30 + 57
# The certificate of docs/v0.10/lean-notes.md ("Asallık"), proved there with the real compiler.
NOTES_WITNESSES = (
    (LARGE, 5, (2, 3, 79043, 3998741, 290240017, 454197539)),
    (79043, 2, (2, 39521)),
    (39521, 3, (2, 5, 13, 19)),
    (3998741, 2, (2, 5, 17, 19, 619)),
    (290240017, 10, (2, 3, 11, 181, 3037)),
    (3037, 2, (2, 3, 11, 23)),
    (454197539, 2, (2, 331, 686099)),
    (686099, 2, (2, 7, 7001)),
    (7001, 3, (2, 5, 7)),
)


def ops():
    return mf.operations


def proof_of(result):
    (item,) = to_lean(result).theorems
    return item.proof


def refused(test, reason, function, *arguments):
    with test.assertRaises(NotExportable) as caught:
        function(*arguments)
    test.assertEqual(caught.exception.reason, reason, caught.exception)


class CertificateTests(unittest.TestCase):
    def test_witnesses_satisfy_lucas(self):
        witnesses = lucas_witnesses(LARGE)
        self.assertEqual(witnesses[0][0], LARGE)
        for p, root, factors in witnesses:
            with self.subTest(p=p):
                self.assertEqual(pow(root, p - 1, p), 1)
                for q in factors:
                    self.assertNotEqual(pow(root, (p - 1) // q, p), 1)
                rest = p - 1
                for q in factors:
                    while rest % q == 0:
                        rest //= q
                self.assertEqual(rest, 1)
                self.assertEqual(list(factors), sorted(factors))

    def test_witnesses_are_depth_first_and_match_the_notes(self):
        self.assertEqual(lucas_witnesses(LARGE), NOTES_WITNESSES)
        listed = [p for p, _, _ in lucas_witnesses(LARGE)]
        self.assertEqual(len(listed), len(set(listed)))
        needed = {q for _, _, factors in NOTES_WITNESSES for q in factors if q >= LUCAS_BOUND}
        self.assertEqual(needed, set(listed) - {LARGE})

    def test_large_primes_use_certificates(self):
        document = to_lean(ops().is_prime(LARGE))
        (item,) = document.theorems
        self.assertEqual(item.statement, " : Nat.Prime 1000000000000000000000000000057")
        self.assertIn("primality (cert := .witnesses [", item.proof)
        self.assertIn(".lucas { root := 5, primeFactors := [2, 3, 79043, 3998741, 290240017, 454197539] },",
                      item.proof)
        self.assertTrue(item.proof.endswith(".lucas { root := 3, primeFactors := [2, 5, 7] }])"), item.proof)
        self.assertEqual(proof_of(ops().is_prime(97)), "by\n  norm_num")

    def test_norm_num_limit(self):
        self.assertEqual(NORM_NUM_PRIME_LIMIT, 2 ** 20)
        self.assertEqual(prime_proof(NORM_NUM_PRIME_LIMIT - 3), "norm_num")       # 1048573, the last prime below
        self.assertTrue(prime_proof(1048583).startswith("primality (cert := .witnesses ["))  # the first above
        for line in prime_proof(LARGE).split("\n")[1:]:
            self.assertTrue(line.startswith("  .lucas { root := "), line)

    def test_factorization_uses_the_same_proof(self):
        result = ops().factor_integer(2 ** 64 + 1)
        large = max(prime for prime, _ in result.value.factors)
        self.assertGreater(large, NORM_NUM_PRIME_LIMIT)
        proof = proof_of(result)
        self.assertIn("primality", proof)
        self.assertIn("\n    ".join(prime_proof(large).split("\n")), proof)
        self.assertTrue(proof.startswith("by\n  refine ⟨by norm_num, ?_, ?_⟩\n  · norm_num\n  · primality"), proof)

    def test_large_exponents_raise_the_threshold(self):
        # norm_num leaves 2 ^ 300 unevaluated under Lean's default exponentiation.threshold of 256.
        (item,) = to_lean(ops().factor_integer(-(2 ** 300) * 3 ** 257 * 1048583)).theorems
        self.assertTrue(item.statement.endswith(" = (-1) * (2 ^ 300 * 3 ^ 257 * 1048583 ^ 1) ∧ Nat.Prime 2 ∧ "
                                                "Nat.Prime 3 ∧ Nat.Prime 1048583"), item.statement)
        self.assertTrue(item.proof.startswith("by\n  refine ⟨by set_option exponentiation.threshold 300 in norm_num, "
                                              "?_, ?_, ?_⟩\n"), item.proof)
        (item,) = to_lean(ops().factor_integer(2 ** 256)).theorems
        self.assertEqual(item.proof, "by\n  refine ⟨by norm_num, ?_⟩\n  · norm_num")
        self.assertEqual(primes.EXPONENT_THRESHOLD, 256)

    def test_too_many_factors(self):
        small = [p for p in range(2, 1000) if all(p % d for d in range(2, p))]
        for count, allowed in ((MAX_FACTORS, True), (MAX_FACTORS + 1, False)):
            with self.subTest(count=count):
                n = 1
                for p in small[:count]:
                    n *= p
                result = ops().factor_integer(n)
                self.assertEqual(len(result.value.factors), count)
                if allowed:
                    (item,) = to_lean(result).theorems
                    self.assertEqual(item.statement.count("Nat.Prime"), count)
                else:
                    refused(self, "too_large", to_lean, result)
        self.assertEqual(MAX_FACTORS, 120)

    def test_limits_and_failures_of_the_certificate(self):
        refused(self, "too_large", lucas_witnesses, 10 ** MAX_PRIME_DIGITS + 1)
        refused(self, "too_large", lucas_witnesses, 10 ** 49 + 9)   # a prime whose p - 1 the engine cannot factor
        refused(self, "out_of_scope", lucas_witnesses, 2 ** 20 + 1)  # 17 * 61681 has no primitive root
        refused(self, "out_of_scope", lucas_witnesses, 1)
        refused(self, "out_of_scope", prime_proof, 2 ** 20 + 1)
        with patch.object(primes, "MAX_PRIME_DIGITS", 20):
            refused(self, "too_large", to_lean, ops().is_prime(LARGE))
            to_lean(ops().is_prime(2 ** 61 - 1))  # 19 digits: still within the limit

    def test_small_values_below_the_limit_leave_the_verdict_to_lean(self):
        self.assertEqual(prime_proof(91), "norm_num")  # A wrong value is written, and Lean refuses it.
        (item,) = export_value("is_prime", {"n": 91}, True, (("factor", 91, 7),)).theorems
        self.assertEqual((item.statement, item.proof), (" : Nat.Prime 91", "by\n  norm_num"))


class CompositeTests(unittest.TestCase):
    def test_small_factors_go_to_norm_num(self):
        for n in (0, 1, 4, 91, 3 * (10 ** 29 + 319)):
            with self.subTest(n=n):
                self.assertEqual(proof_of(ops().is_prime(n)), "by\n  norm_num")

    def test_composites_without_a_small_factor(self):
        mersenne = proof_of(ops().is_prime(cases_primes.MERSENNE_41))   # a pseudoprime to base 2; witness 3
        self.assertIn("have h := Nat.ModEq.pow_card_sub_one_eq_one (n := 3) hp (by norm_num)", mersenne)
        self.assertIn("rw [← Mathlib.Tactic.Primality.powMod_def] at h", mersenne)
        self.assertTrue(mersenne.endswith("revert h\n  decide +kernel"), mersenne)
        semiprime = proof_of(ops().is_prime((10 ** 29 + 319) * (10 ** 30 + 57)))
        self.assertIn("(n := 2)", semiprime)
        self.assertNotIn("norm_num\n", semiprime.replace("(by norm_num)", ""))
        # The Fermat base of the Carmichael number's certificate shares the factor 1171 with it.
        carmichael = proof_of(ops().is_prime(cases_primes.CARMICHAEL))
        self.assertEqual(carmichael, "by\n  exact Nat.not_prime_of_mul_eq "
                                     "(show 1171 * 8219251 = 9624742921 by norm_num) (by norm_num) (by norm_num)")

    def test_evidence_free_export_finds_its_own_proof(self):
        (item,) = export_value("is_prime", {"n": cases_primes.CARMICHAEL}, False, ()).theorems
        self.assertIn("Nat.not_prime_of_mul_eq (show 1171 * 8219251 = 9624742921 by norm_num)", item.proof)
        (item,) = export_value("is_prime", {"n": cases_primes.MERSENNE_41}, False, ()).theorems
        self.assertIn("(n := 3)", item.proof)

    def test_a_prime_called_composite_is_refused_or_left_to_lean(self):
        refused(self, "out_of_scope", export_value, "is_prime", {"n": LARGE}, False, ())
        (item,) = export_value("is_prime", {"n": 97}, False, (("trial", 97),)).theorems
        self.assertEqual((item.statement, item.proof), (" : ¬ Nat.Prime 97", "by\n  norm_num"))


class GapTests(unittest.TestCase):
    def test_every_member_of_the_gap_has_a_bullet(self):
        result = ops().next_prime(10 ** 29)
        proof = proof_of(result)
        members = range(10 ** 29 + 1, result.value)
        hard = {m for m in members if all(m % q for q in range(2, LUCAS_BOUND))}
        self.assertEqual((len(members), len(hard)), (318, 20))
        lines = proof.split("\n")
        start = lines.index("  · interval_cases m")
        bullets = [line for line in lines[start + 1:] if line.startswith("    · ")]
        self.assertEqual(len(bullets), len(members))
        for m, bullet in zip(members, bullets):
            self.assertEqual(bullet, "    · intro hp" if m in hard else "    · norm_num", m)
        self.assertIn("\n    · intro hp\n      have h := Nat.ModEq.pow_card_sub_one_eq_one (n := 2) hp (by norm_num)\n",
                      proof)
        self.assertIn("\n      revert h\n      decide +kernel\n    · norm_num\n", proof)
        self.assertTrue(proof.endswith("\n    · norm_num"), proof[-200:])
        self.assertIn("  refine ⟨?_, by norm_num, fun m h1 h2 => ?_⟩\n  · primality (cert := .witnesses [\n"
                      "      .lucas", proof)
        self.assertNotIn("assumption", proof)

    def test_a_carmichael_number_in_the_gap_uses_the_factor_of_the_evidence(self):
        result = ops().next_prime(cases_primes.CARMICHAEL - 1)
        self.assertEqual(evidence_of(result)[1], (("factor", cases_primes.CARMICHAEL, 4111381),))
        self.assertIn("\n  · interval_cases m\n    · exact Nat.not_prime_of_mul_eq "
                      "(show 4111381 * 2341 = 9624742921 by norm_num) (by norm_num) (by norm_num)\n    · norm_num\n",
                      proof_of(result))

    def test_short_and_empty_gaps(self):
        self.assertEqual(proof_of(ops().next_prime(113)),
                         "by\n  refine ⟨?_, by norm_num, fun m h1 h2 => ?_⟩\n  · norm_num\n"
                         "  · interval_cases m <;> norm_num")
        for result in (ops().next_prime(1), ops().prev_prime(3), ops().prev_prime(2 ** 61)):
            with self.subTest(n=result.request.get("n")):
                proof = proof_of(result)
                self.assertIn("refine ⟨?_, by norm_num, fun m h1 h2 => by omega⟩", proof)
                self.assertNotIn("interval_cases", proof)

    def test_statements_are_typed(self):
        (item,) = to_lean(ops().next_prime(0)).theorems
        self.assertEqual(item.statement, " : Nat.Prime 2 ∧ (0 : ℕ) < 2 ∧ ∀ m : ℕ, 0 < m → m < 2 → ¬ Nat.Prime m")
        (item,) = to_lean(ops().prev_prime(3)).theorems
        self.assertEqual(item.statement, " : Nat.Prime 2 ∧ (2 : ℕ) < 3 ∧ ∀ m : ℕ, 2 < m → m < 3 → ¬ Nat.Prime m")

    def test_gap_above_the_limit_is_too_large(self):
        result = ops().next_prime(113)  # 13 integers lie between 113 and 127
        with patch.object(primes, "MAX_GAP", 12):
            refused(self, "too_large", to_lean, result)
        with patch.object(primes, "MAX_GAP", 13):
            to_lean(result)
        self.assertEqual(primes.MAX_GAP, 1571)
        to_lean(ops().next_prime(18571673432051830099))  # the record gap of 1571 integers

    def test_a_prime_in_the_gap_is_refused_above_the_norm_num_limit(self):
        n, prime = 10 ** 29, 10 ** 29 + 319
        beyond, below = ops().next_prime(prime).value, ops().prev_prime(n).value
        refused(self, "out_of_scope", export_value, "next_prime", {"n": n}, beyond, ((), ()))
        refused(self, "out_of_scope", export_value, "prev_prime", {"n": beyond}, below, ((), ()))
        # Below the limit norm_num decides every member, so the wrong value is written and Lean refuses 127.
        (item,) = export_value("next_prime", {"n": 113}, 131, ((), ())).theorems
        self.assertTrue(item.proof.endswith("interval_cases m <;> norm_num"), item.proof)

    def test_a_value_on_the_wrong_side_is_written(self):
        (item,) = export_value("next_prime", {"n": 113}, 113, ((), ())).theorems
        self.assertEqual(item.statement, " : Nat.Prime 113 ∧ (113 : ℕ) < 113 ∧ ∀ m : ℕ, 113 < m → m < 113 → "
                                         "¬ Nat.Prime m")


class ScopeTests(unittest.TestCase):
    def test_out_of_scope(self):
        refused(self, "out_of_scope", to_lean, ops().is_prime(-7))
        refused(self, "out_of_scope", to_lean, ops().next_prime(-5))
        refused(self, "out_of_scope", export_value, "prev_prime", {"n": -5}, 2, ((), ()))
        refused(self, "out_of_scope", export_value, "next_prime", {"n": 5}, -7, ((), ()))
        refused(self, "out_of_scope", export_value, "factor_integer", {"n": 0},
                ops().factor_integer(1).value, ())

    def test_arguments_and_values_of_other_types_are_out_of_scope(self):
        # Rule 1 of the exporter contract: only NotExportable comes out, never a TypeError or a KeyError.
        factorization = ops().factor_integer(6).value
        for operation, arguments, value in (
                ("is_prime", {"n": 7}, 1), ("is_prime", {"n": 7}, None), ("is_prime", {"n": 7.0}, True),
                ("is_prime", {"n": True}, True), ("is_prime", {"n": None}, False), ("is_prime", {}, True),
                ("factor_integer", {"n": 6}, (1, ((2, 1), (3, 1)))), ("factor_integer", {"n": 6}, None),
                ("factor_integer", {"n": None}, factorization), ("factor_integer", {"n": 6.0}, factorization),
                ("factor_integer", {"n": True}, factorization), ("factor_integer", {}, factorization),
                ("next_prime", {"n": 5}, True), ("next_prime", {"n": 5}, None), ("next_prime", {"n": 5}, 7.0),
                ("next_prime", {"n": 5.0}, 7), ("next_prime", {}, 7),
                ("prev_prime", {"n": 8}, True), ("prev_prime", {"n": 8}, None), ("prev_prime", {"n": 8}, 1.5),
                ("prev_prime", {"n": True}, 7), ("prev_prime", {}, 7)):
            with self.subTest(operation=operation, arguments=arguments, value=value):
                refused(self, "out_of_scope", export_value, operation, arguments, value, ())

    def test_unverified_results_with_values_of_other_types_are_out_of_scope(self):
        for result in (dataclasses.replace(ops().is_prime(7), value=1),
                       dataclasses.replace(ops().next_prime(7), value=True),
                       dataclasses.replace(ops().prev_prime(7), value=mf.Rational(11, 2)),
                       dataclasses.replace(ops().factor_integer(12), value=(2, 2, 3))):
            with self.subTest(operation=result.request.operation, value=result.value):
                refused(self, "out_of_scope", functools.partial(to_lean, verify=False), result)

    def test_a_factorization_changed_past_its_own_checks_is_out_of_scope(self):
        # IntegerFactorization checks its fields only when it is made; object.__setattr__ passes the frozen dataclass.
        for field, wrong in (("sign", 2), ("sign", "-"), ("sign", True), ("factors", ((-3, 1),)),
                             ("factors", ((2, 0),)), ("factors", ((2.0, 1),)), ("factors", ((True, 1),)),
                             ("factors", ((2,),)), ("factors", [(2, 3)]), ("factors", None)):
            record = IntegerFactorization(-1, ((2, 3), (3, 2), (5, 1)))
            object.__setattr__(record, field, wrong)
            with self.subTest(field=field, wrong=wrong):
                refused(self, "out_of_scope", export_value, "factor_integer", {"n": -360}, record, ())

    def test_factorizations_without_factors(self):
        for n, statement in ((1, " : (1 : ℤ) = 1 * 1"), (-1, " : (-1 : ℤ) = (-1) * 1")):
            with self.subTest(n=n):
                (item,) = to_lean(ops().factor_integer(n)).theorems
                self.assertEqual((item.statement, item.proof), (statement, "by\n  norm_num"))

    def test_nothing_is_left_unproved(self):
        for operation, cases in cases_primes.CASES.items():
            for index, case in enumerate(cases):
                with self.subTest(operation=operation, index=index):
                    for item in to_lean(case()).theorems:
                        self.assertEqual(item.not_proved, ())

    def test_proves_is_written_from_numbers(self):
        (item,) = to_lean(ops().factor_integer(-360)).theorems
        self.assertEqual(item.proves, "-360 = -1 * 2^3 * 3^2 * 5^1 and each of 2, 3, 5 is prime")
        (item,) = to_lean(ops().next_prime(113)).theorems
        self.assertEqual(item.proves, "127 is the least prime greater than 113")
        (item,) = to_lean(ops().prev_prime(100)).theorems
        self.assertEqual(item.proves, "97 is the greatest prime less than 100")


if __name__ == "__main__":
    unittest.main()
