"""The claim language: parse_claim reads claim text into the records of mathforge.areas.logic.claims, and claim_text
writes a claim back as the canonical ASCII text that parse_claim reads to the same claim.

A misread claim is a wrong verdict even when it is checked correctly, so these tests pin the precedence table level
by level, the lexical traps (a decimal point beside a range, "n!=1", the Unicode minus), the closure of free
variables, every error class with its position, and the limits. The round trip parse_claim(claim_text(c)) == c,
over thousands of seeded random claims, defines the canonical form.
"""

from __future__ import annotations

import collections
import random
import time
import unittest

from mathforge.areas.logic.claims import Claim, ClaimBinder, ClaimNode, ClaimVariable
from mathforge.claims import claim_text, parse_claim
from mathforge.limits import ComputationLimits, ResourceLimitError, computation
from mathforge.parsing import ParseError, ParseLimits

from . import generators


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


def body(text):
    return parse_claim(text).body


class PrecedenceTests(unittest.TestCase):
    """Each level of the precedence table, weakest to strongest, and the traps of the review list."""

    def test_the_named_examples(self):
        self.assertEqual(body("-2^2 = -4"), N("eq", N("neg", N("pow", 2, 2)), -4))
        self.assertEqual(body("2^3^2 = 512"), N("eq", N("pow", 2, N("pow", 3, 2)), 512))
        self.assertEqual(body("7 - 3 - 2 = 2"), N("eq", N("sub", N("sub", 7, 3), 2), 2))
        self.assertEqual(body("not 1 = 2"), N("not", N("eq", 1, 2)))
        self.assertEqual(body("1 < 2 <= 3"), N("and", N("lt", 1, 2), N("le", 2, 3)))
        self.assertEqual(body("forall n in 1..5: n > 0"), forall("n", "range", N("gt", V("n"), 0), 1, 5))
        self.assertEqual(body("0.25 = 1"), N("eq", N("div", 1, 4), 1))
        self.assertEqual(body("2.0 = 2"), N("eq", 2, 2))
        self.assertEqual(parse_claim("n != 1"), parse_claim("n!=1"))
        self.assertEqual(parse_claim("n!=1"), Claim(forall("n", "R", N("ne", V("n"), 1))))

    def test_level_1_quantifier_bodies_extend_to_the_right(self):
        self.assertEqual(body("forall n in 1..3: n > 0 and n < 4"),
                         forall("n", "range", N("and", N("gt", V("n"), 0), N("lt", V("n"), 4)), 1, 3))
        self.assertEqual(body("true and exists n in 1..3: n = 2 or n = 3"),
                         N("and", TRUE, exists("n", "range", N("or", N("eq", V("n"), 2), N("eq", V("n"), 3)), 1, 3)))
        self.assertEqual(body("(forall n in 1..3: n > 0) and true"),
                         N("and", forall("n", "range", N("gt", V("n"), 0), 1, 3), TRUE))
        self.assertEqual(body("not forall n in 1..3: n > 1"), N("not", forall("n", "range", N("gt", V("n"), 1), 1, 3)))

    def test_level_2_iff_is_weakest_and_does_not_associate(self):
        self.assertEqual(body("true iff false or true"), N("iff", TRUE, N("or", FALSE, TRUE)))
        self.assertEqual(body("true implies false iff true"), N("iff", N("implies", TRUE, FALSE), TRUE))
        self.assertEqual(body("(true iff true) iff true"), N("iff", N("iff", TRUE, TRUE), TRUE))
        with self.assertRaises(ParseError) as caught:
            parse_claim("true iff true iff true")
        self.assertEqual((caught.exception.start, caught.exception.end), (14, 17))

    def test_level_3_implies_associates_to_the_right(self):
        self.assertEqual(body("true implies false implies true"), N("implies", TRUE, N("implies", FALSE, TRUE)))
        self.assertEqual(body("true or false implies true"), N("implies", N("or", TRUE, FALSE), TRUE))

    def test_levels_4_and_5_or_and_and_associate_to_the_left(self):
        self.assertEqual(body("true or false or true"), N("or", N("or", TRUE, FALSE), TRUE))
        self.assertEqual(body("true and false and true"), N("and", N("and", TRUE, FALSE), TRUE))
        self.assertEqual(body("true or false and true"), N("or", TRUE, N("and", FALSE, TRUE)))
        self.assertEqual(body("true and false or true"), N("or", N("and", TRUE, FALSE), TRUE))

    def test_level_6_not_is_a_prefix_between_and_and_the_comparisons(self):
        self.assertEqual(body("not true and false"), N("and", N("not", TRUE), FALSE))
        self.assertEqual(body("not not true"), N("not", N("not", TRUE)))
        self.assertEqual(body("not 1 + 1 = 2"), N("not", N("eq", N("add", 1, 1), 2)))

    def test_level_7_comparisons_chain(self):
        self.assertEqual(body("1 + 2 = 3"), N("eq", N("add", 1, 2), 3))
        self.assertEqual(body("2 divides 4"), N("divides", 2, 4))
        self.assertEqual(body("1 < 2 < 3 < 4"), N("and", N("and", N("lt", 1, 2), N("lt", 2, 3)), N("lt", 3, 4)))
        self.assertEqual(body("1 = 1 = 1"), N("and", N("eq", 1, 1), N("eq", 1, 1)))
        self.assertEqual(body("3 > 2 >= 2 != 1"), N("and", N("and", N("gt", 3, 2), N("ge", 2, 2)), N("ne", 2, 1)))
        self.assertEqual(body("1 == 1"), N("eq", 1, 1))
        self.assertEqual(body("2 divides 4 divides 8"), N("and", N("divides", 2, 4), N("divides", 4, 8)))

    def test_level_8_and_9_arithmetic_associates_to_the_left(self):
        self.assertEqual(body("1 - 2 + 3 = 2"), N("eq", N("add", N("sub", 1, 2), 3), 2))
        self.assertEqual(body("8 / 2 * 3 = 12"), N("eq", N("mul", N("div", 8, 2), 3), 12))
        self.assertEqual(body("7 // 2 % 3 = 0"), N("eq", N("mod", N("floordiv", 7, 2), 3), 0))
        self.assertEqual(body("7 mod 3 = 1"), N("eq", N("mod", 7, 3), 1))
        self.assertEqual(body("1 + 2 * 3 = 7"), N("eq", N("add", 1, N("mul", 2, 3)), 7))

    def test_level_10_unary_minus(self):
        x = V("x")
        self.assertEqual(body("-x * 2 = 0"), forall("x", "R", N("eq", N("mul", N("neg", x), 2), 0)))
        self.assertEqual(body("- 3 * 2 = -6"), N("eq", N("mul", -3, 2), -6))
        self.assertEqual(body("--x = x"), forall("x", "R", N("eq", N("neg", N("neg", x)), x)))
        self.assertEqual(body("-(3) = -3"), N("eq", -3, -3))
        self.assertEqual(body("--3 = 3"), N("eq", 3, 3))
        self.assertEqual(body("-0 = 0"), N("eq", 0, 0))
        self.assertEqual(body("-0.5 = -1/2"), N("eq", N("neg", N("div", 1, 2)), N("div", -1, 2)))
        self.assertEqual(body("1 − 2 = −1"), N("eq", N("sub", 1, 2), -1))  # U+2212, the Unicode minus.

    def test_level_11_powers_associate_to_the_right_and_take_a_negative_exponent(self):
        x = V("x")
        self.assertEqual(body("2^-1 = 1"), N("eq", N("pow", 2, -1), 1))
        self.assertEqual(body("2^-x = 1"), forall("x", "R", N("eq", N("pow", 2, N("neg", x)), 1)))
        self.assertEqual(body("(-2)^2 = 4"), N("eq", N("pow", -2, 2), 4))
        self.assertEqual(body("2**3 = 8"), N("eq", N("pow", 2, 3), 8))
        self.assertEqual(body("-2^-2 = 1"), N("eq", N("neg", N("pow", 2, -2)), 1))
        self.assertEqual(body("2^-1^2 = 1"), N("eq", N("pow", 2, N("neg", N("pow", 1, 2))), 1))
        self.assertEqual(body("2 * 3 ^ 2 = 18"), N("eq", N("mul", 2, N("pow", 3, 2)), 18))

    def test_level_12_atoms(self):
        self.assertEqual(body("true"), TRUE)
        self.assertEqual(body("false"), FALSE)
        self.assertEqual(body("((((2))))^((3)) = 8"), N("eq", N("pow", 2, 3), 8))
        self.assertEqual(body("1.50 = 3/2"), N("eq", N("div", 3, 2), N("div", 3, 2)))
        self.assertEqual(body("0.0 = 0"), N("eq", 0, 0))
        self.assertEqual(body("007 = 7"), N("eq", 7, 7))
        self.assertEqual(body("min(3, 1, 2) = 1"), N("eq", N("min", 3, 1, 2), 1))
        self.assertEqual(body("congruent(17, 5, 12)"), N("congruent", 17, 5, 12))
        self.assertEqual(body("is_prime(7) and is_square(4)"), N("and", N("is_prime", 7), N("is_square", 4)))
        for name in ("abs", "floor", "ceil", "factorial"):
            self.assertEqual(body(f"{name}(2) = 2"), N("eq", N(name, 2), 2))
        for name in ("is_prime", "is_even", "is_odd", "is_square", "is_integer"):
            self.assertEqual(body(f"{name}(2)"), N(name, 2))
        self.assertEqual(body("gcd(4, 6, 8) = lcm(1, 2)"), N("eq", N("gcd", 4, 6, 8), N("lcm", 1, 2)))
        self.assertEqual(body("binomial(5, 2) = max(1, 10)"), N("eq", N("binomial", 5, 2), N("max", 1, 10)))

    def test_ranges_are_not_decimals(self):
        self.assertEqual(body("forall n in 1..5: true"), forall("n", "range", TRUE, 1, 5))
        self.assertEqual(body("forall n in 1 .. 5: true"), forall("n", "range", TRUE, 1, 5))
        self.assertEqual(body("forall n in 5..1: true"), forall("n", "range", TRUE, 5, 1))
        self.assertEqual(body("forall n in -5..-1: true"), forall("n", "range", TRUE, -5, -1))
        self.assertEqual(body("forall n in 3..3: true"), forall("n", "range", TRUE, 3, 3))

    def test_range_bounds_are_integer_constants(self):
        self.assertEqual(body("forall n in 1..10^6: true"), forall("n", "range", TRUE, 1, 10 ** 6))
        self.assertEqual(body("forall n in 0..2^10 - 1: true"), forall("n", "range", TRUE, 0, 1023))
        self.assertEqual(body("forall n in (1 + 2) * 3..10: true"), forall("n", "range", TRUE, 9, 10))
        self.assertEqual(body("forall n in -(2^3)..-2^2: true"), forall("n", "range", TRUE, -8, -4))
        self.assertEqual(body("forall n in 2^3^2..2^0: true"), forall("n", "range", TRUE, 512, 1))
        self.assertEqual(body("forall n in --1..1: true"), forall("n", "range", TRUE, 1, 1))

    def test_domains_and_binder_groups(self):
        a, b, n = V("a"), V("b"), V("n")
        self.assertEqual(body("forall a, b in Z, n in 1..10: a + b = n"),
                         forall("a", "Z", forall("b", "Z", forall("n", "range", N("eq", N("add", a, b), n), 1, 10))))
        self.assertEqual(parse_claim("forall a, b in Z: a = b"), parse_claim("forall a in Z: forall b in Z: a = b"))
        for domain in ("N", "Z", "Q", "R"):
            self.assertEqual(body(f"exists x in {domain}: x = 1"), exists("x", domain, N("eq", V("x"), 1)))
        # N, Z, Q and R name domains only after "in"; elsewhere they are names.
        self.assertEqual(body("forall N in 1..3: N > 0"), forall("N", "range", N("gt", V("N"), 0), 1, 3))
        self.assertEqual(body("forall R in R: R = R"), forall("R", "R", N("eq", V("R"), V("R"))))
        self.assertEqual(body("forall n in N: exists m in Z: m = n"),
                         forall("n", "N", exists("m", "Z", N("eq", V("m"), n))))


class FreeVariableTests(unittest.TestCase):
    def test_free_names_are_bound_outermost_over_the_reals_in_order_of_appearance(self):
        a, b = V("a"), V("b")
        square = N("pow", N("add", a, b), 2)
        expansion = N("add", N("add", N("pow", a, 2), N("mul", N("mul", 2, a), b)), N("pow", b, 2))
        self.assertEqual(parse_claim("(a+b)^2 = a^2 + 2*a*b + b^2"),
                         Claim(forall("a", "R", forall("b", "R", N("eq", square, expansion)))))
        self.assertEqual(parse_claim("b + a = a + b"),
                         Claim(forall("b", "R", forall("a", "R", N("eq", N("add", b, a), N("add", a, b))))))

    def test_free_names_beside_quantifiers(self):
        x, n = V("x"), V("n")
        self.assertEqual(parse_claim("x > 0 and forall n in 1..3: n > x"),
                         Claim(forall("x", "R", N("and", N("gt", x, 0), forall("n", "range", N("gt", n, x), 1, 3)))))
        self.assertEqual(parse_claim("forall n in 1..3: n < y"),
                         Claim(forall("y", "R", forall("n", "range", N("lt", n, V("y")), 1, 3))))

    def test_a_name_both_free_and_bound_is_refused(self):
        with self.assertRaises(ParseError) as caught:
            parse_claim("x > 0 and (forall x in 1..3: x > 0)")
        self.assertEqual((caught.exception.start, caught.exception.end), (18, 19))
        self.assertIn("x", str(caught.exception))


class UnicodeTests(unittest.TestCase):
    PAIRS = (
        ("∀ n ∈ 1..3: n ≥ 1", "forall n in 1..3: n >= 1"),
        ("∃ n ∈ 1..3: n ≤ 1", "exists n in 1..3: n <= 1"),
        ("1 = 1 ∧ 2 = 2", "1 = 1 and 2 = 2"),
        ("1 = 1 ∨ 2 = 2", "1 = 1 or 2 = 2"),
        ("¬ 1 = 1", "not 1 = 1"),
        ("1 = 1 → 2 = 2", "1 = 1 implies 2 = 2"),
        ("1 = 1 ⇒ 2 = 2", "1 = 1 implies 2 = 2"),
        ("1 = 1 ↔ 2 = 2", "1 = 1 iff 2 = 2"),
        ("1 = 1 ⇔ 2 = 2", "1 = 1 iff 2 = 2"),
        ("1 ≠ 2", "1 != 2"),
        ("3 ∣ 9", "3 divides 9"),
        ("2 · 3 = 6", "2 * 3 = 6"),
        ("2 × 3 = 6", "2 * 3 = 6"),
        ("−1 = 0 − 1", "-1 = 0 - 1"),
        ("∀ x ∈ ℕ: x ≥ 0", "forall x in N: x >= 0"),
        ("∀ x ∈ ℤ: x = x", "forall x in Z: x = x"),
        ("∀ x ∈ ℚ: x = x", "forall x in Q: x = x"),
        ("∀ x ∈ ℝ: x = x", "forall x in R: x = x"),
    )

    def test_unicode_equivalents_read_as_their_ascii_forms_and_print_as_ascii(self):
        for unicode_text, ascii_text in self.PAIRS:
            with self.subTest(unicode_text):
                claim = parse_claim(unicode_text)
                self.assertEqual(claim, parse_claim(ascii_text))
                self.assertEqual(claim_text(claim), ascii_text)
                self.assertTrue(claim_text(claim).isascii())


class ErrorTests(unittest.TestCase):
    """Every class of error is a ParseError with the zero-based half-open span of the offending text."""

    CASES = (
        ("1 $ 2", 2, 3),  # an unexpected character
        ("1 +", 3, 3),  # the end where a term belongs
        ("", 0, 0),  # no claim at all
        ("(1 = 1", 6, 6),  # an unclosed parenthesis
        ("1 = 1)", 5, 6),  # a parenthesis that closes nothing
        ("1 2 = 3", 2, 3),  # two terms side by side: no implicit multiplication
        ("f(1) = 1", 0, 1),  # a name that is not a function, called
        ("x(1) = 2", 0, 1),
        ("gcd(1) = 1", 0, 3),  # too few arguments
        ("abs(1, 2) = 1", 0, 3),  # too many arguments
        ("min() = 1", 0, 3),
        ("(1 = 1) + 2 = 3", 0, 7),  # a formula where a term belongs
        ("is_prime(2) + 1 = 3", 0, 11),
        ("1 = true", 4, 8),
        ("1 + 2", 0, 5),  # a term where a formula belongs
        ("not 3", 4, 5),
        ("true and 3", 9, 10),
        ("forall and in Z: true", 7, 10),  # a reserved word as a name
        ("forall in in Z: true", 7, 9),
        ("forall gcd in Z: true", 7, 10),
        ("forall n in X: true", 12, 13),  # an unknown domain
        ("forall n in 1.5..3: true", 12, 15),  # a decimal bound
        ("forall n in 1..k: true", 15, 16),  # a name in a bound
        ("forall n in 1..6/2: true", 16, 17),  # a division in a bound
        ("forall n in 1..abs(2): true", 15, 18),  # a function in a bound
        ("forall n in 1..3 n > 0", 17, 18),  # a missing colon
        ("forall : true", 7, 8),  # a missing name
        ("forall n in 1..3: forall n in 1..3: true", 25, 26),  # a binder that shadows another
        ("forall a, a in Z: true", 10, 11),
        ("1 ! 2", 2, 3),  # a lone "!"
        ("1. + 2 = 3", 1, 2),  # a decimal point without digits
        ("1...5", 3, 4),
        ("forall n in N..3: true", 13, 15),  # a domain letter followed by a range
        ("1..5", 1, 3),  # a range outside a binder
        ("forall n in 1..2^-1: true", 17, 19),  # a negative exponent in a bound
        ("n % 2 = 0", 0, 1),  # an integer operation on a real variable
        ("x = 1 and", 9, 9),
        ("true iff", 8, 8),
        ("forall n in 1..3:", 17, 17),
        ("forall n in 1..: true", 15, 16),
        ("2^", 2, 2),
        ("congruent(1, 2) = 1", 0, 9),
        ("1 = 1 = ", 8, 8),
    )

    def test_each_error_is_a_parse_error_with_its_span(self):
        for text, start, end in self.CASES:
            with self.subTest(text):
                with self.assertRaises(ParseError) as caught:
                    parse_claim(text)
                error = caught.exception
                self.assertEqual((error.start, error.end), (start, end), str(error))
                self.assertEqual((error.line, error.column), (1, start + 1))
                self.assertEqual(error.code, "parse_syntax")

    def test_lines_and_columns_count_from_one(self):
        with self.assertRaises(ParseError) as caught:
            parse_claim("forall n in 1..3:\n  n $ 1")
        error = caught.exception
        self.assertEqual((error.start, error.end, error.line, error.column), (22, 23, 2, 5))

    def test_the_static_type_rule_names_the_variable_its_domain_and_the_remedy(self):
        cases = (("n % 2 = 0", "n", "R"), ("forall x in Q: is_even(x)", "x", "Q"),
                 ("forall x in R: gcd(x, 2) = 1", "x", "R"), ("forall q in Q: 2 divides floor(q) + q", "q", "Q"))
        for text, name, domain in cases:
            with self.subTest(text):
                with self.assertRaises(ParseError) as caught:
                    parse_claim(text)
                message = str(caught.exception)
                self.assertIn(name, message)
                self.assertIn(domain, message)
                self.assertIn("Z or N", message)
        for text in ("forall x in Z: is_even(x) or is_odd(x)", "forall x in N: x % 2 < 2",
                     "forall x in R: floor(x) <= x", "forall x in Q: is_integer(x) or true",
                     "forall n in 1..5: factorial(n) > 0"):
            with self.subTest(text):
                parse_claim(text)

    def test_text_and_limits_must_have_their_types(self):
        for text in (None, b"1 = 1", 1):
            with self.assertRaises(ParseError):
                parse_claim(text)  # type: ignore[arg-type]
        with self.assertRaises(ParseError):
            parse_claim("1 = 1", limits=16)  # type: ignore[arg-type]


class LimitTests(unittest.TestCase):
    def assertLimit(self, text, limits=None):
        started = time.perf_counter()
        with self.assertRaises(ParseError) as caught:
            parse_claim(text, limits=limits)
        self.assertLess(time.perf_counter() - started, 5.0)
        return caught.exception

    def test_characters(self):
        text = "1 = 1" + " " * (16_384 - 5)
        parse_claim(text)
        error = self.assertLimit(text + " ")
        self.assertTrue(error.parse_limit)
        self.assertLimit("1 = 1", ParseLimits(max_chars=4))

    def test_depth(self):
        self.assertEqual(body("not " * 31 + "true").head, "not")  # depth 32
        error = self.assertLimit("not " * 32 + "true")
        self.assertTrue(error.parse_limit)
        self.assertIn("depth of at most 32", str(error))
        self.assertLimit("not not true", ParseLimits(max_depth=2))
        # ParseLimits().max_depth is 64: a call lowers the depth of claims, never raises it.
        self.assertLimit("not " * 32 + "true", ParseLimits(max_depth=64))
        self.assertLimit("forall n in 1..2: " + "-(" * 30 + "n" + ")" * 30 + " = 0")  # forall, eq, 30 negs, n: 33

    def test_nodes(self):
        claim = parse_claim("min(" + ",".join(["1"] * 4093) + ") = 1")  # eq, min, 4093 + 1 integers
        self.assertEqual(len(claim.body.parts[0].parts), 4093)
        error = self.assertLimit("min(" + ",".join(["1"] * 4094) + ") = 1")
        self.assertTrue(error.parse_limit)
        self.assertLimit("1 + 1 = 2", ParseLimits(max_nodes=4))

    def test_binders(self):
        names = [f"a{i}" for i in range(17)]
        parse_claim("forall " + ", ".join(names[:16]) + " in 1..2: true")
        error = self.assertLimit("forall " + ", ".join(names) + " in 1..2: true")
        self.assertTrue(error.parse_limit)
        free = " + ".join(names) + " = 0"  # seventeen free names, each bound over the reals
        self.assertLimit(free)

    def test_integer_digits(self):
        parse_claim("9" * 1024 + " > 0")
        error = self.assertLimit("9" * 1025 + " > 0")
        self.assertEqual((error.start, error.end), (0, 1025))
        parse_claim("0." + "1" * 1023 + " > 0")
        self.assertLimit("0." + "1" * 1024 + " > 0")
        self.assertLimit("12 > 0", ParseLimits(max_integer_digits=1))

    def test_nested_parentheses_and_long_chains_never_recurse_without_bound(self):
        for text in ("(" * 8_192 + "1" + ")" * 8_192, "(" * 16_384, "-" * 16_383 + "1", "not " * 4_096 + "true",
                     "+".join(["1"] * 8_000) + " = 1", "<".join(["1"] * 8_000), " or ".join(["true"] * 3_000),
                     "2^" * 5_000 + "2 = 1", "forall n in " + "(" * 8_000 + "1..2: true",
                     "abs(" * 3_000 + "1" + ")" * 3_000 + " = 1"):
            with self.subTest(text[:20]):
                self.assertLimit(text[:16_384])

    def test_range_bounds_are_evaluated_under_the_integer_limits(self):
        for bound in ("2^(10^9)", "10^1024", "(10^512)^3", "9^9^9^9", "2^1025", "3 * 10^1023 * 10", "1^1025"):
            with self.subTest(bound):
                self.assertLimit(f"forall n in 1..{bound}: true")
        self.assertEqual(body("forall n in 0..2^1024: true"), forall("n", "range", TRUE, 0, 2 ** 1024))
        self.assertEqual(body("forall n in 0..1^1024: true"), forall("n", "range", TRUE, 0, 1))
        self.assertEqual(body("forall n in 0..9 * 10^1023 + (10^1023 - 1): true"),
                         forall("n", "range", TRUE, 0, 10 ** 1024 - 1))

    def test_max_exponent_sets_the_greatest_exponent_of_a_range_end(self):
        """max_exponent sets the exponent limit of a range end, 1,024 by default, and may raise it; the 1,024 digits of
        a range end bound it whatever the exponent."""
        self.assertLimit("forall n in 1..2^1100: true")
        wider = ParseLimits(max_exponent=3_000)
        self.assertEqual(parse_claim("forall n in 1..2^1100: true", limits=wider).body,
                         forall("n", "range", TRUE, 1, 2 ** 1100))
        widest = ParseLimits(max_exponent=10 ** 13)
        for bound in ("2^3500", "10^1024", "2^(2^40)", "(-3)^(10^12)"):
            with self.subTest(bound):
                error = self.assertLimit(f"forall n in 1..{bound}: true", widest)
                self.assertTrue(error.parse_limit)
                self.assertIn("digits", str(error))
        started = time.perf_counter()
        self.assertEqual(parse_claim("forall n in (-1)^(10^12)..1^(10^12): true", limits=widest).body,
                         forall("n", "range", TRUE, 1, 1))  # a base of 0, 1 or -1 never grows
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertLimit("forall n in 1..2^11: true", ParseLimits(max_exponent=10))

    def test_a_budget_that_runs_out_is_no_syntax_error(self):
        """The records of a claim tick the active budget; when it runs out, parse_claim raises its ResourceLimitError,
        as mathforge.parsing does, never a ParseError that would blame the text."""
        with computation(ComputationLimits(max_work=1), fresh=True):
            with self.assertRaises(ResourceLimitError) as caught:
                parse_claim("forall n in 1..5: n + n + n + n > 0 and n*n >= 0")
        self.assertNotIsInstance(caught.exception, ParseError)
        self.assertEqual(caught.exception.code, "resource_limit_exceeded")
        with computation(ComputationLimits(max_work=1_000), fresh=True):
            parse_claim("forall n in 1..5: n + n + n + n > 0 and n*n >= 0")

    def test_a_canonical_text_longer_than_the_limit_is_refused(self):
        # Free names are written out in the binders of the canonical text: fifteen names of 1,000 characters each
        # fit in the input once, and twice over do not.
        names = [f"n{i:02d}" + "x" * 997 for i in range(15)]
        text = " + ".join(names) + " = 0"
        self.assertLessEqual(len(text), 16_384)
        error = self.assertLimit(text)
        self.assertTrue(error.parse_limit)


class ClaimTextTests(unittest.TestCase):
    CANONICAL = (
        ("∀ n ∈ 1..3: n ≥ 1", "forall n in 1..3: n >= 1"),
        ("(a+b)^2 = a^2 + 2*a*b + b^2", "forall a, b in R: (a + b)^2 = a^2 + 2 * a * b + b^2"),
        ("x > 0 and forall n in 1..3: n > x", "forall x in R: x > 0 and (forall n in 1..3: n > x)"),
        ("1 < 2 <= 3", "1 < 2 and 2 <= 3"),
        ("-2^2 = -4", "-2^2 = -4"),
        ("(-2)^2 = 4", "(-2)^2 = 4"),
        ("2^-1 = 0.5", "2^(-1) = 1 / 2"),
        ("2^3^2 = 512", "2^3^2 = 512"),
        ("(2^3)^2 = 64", "(2^3)^2 = 64"),
        ("7 mod 3 = 1", "7 % 3 = 1"),
        ("7 // 2 = 3", "7 // 2 = 3"),
        ("forall a in Z: forall b in Z: a = b", "forall a, b in Z: a = b"),
        ("forall a in Z: forall b in 1..3: a = b", "forall a in Z, b in 1..3: a = b"),
        ("forall a in Z: exists b in Z: a = b", "forall a in Z: exists b in Z: a = b"),
        ("n!=1", "forall n in R: n != 1"),
        ("a - (b - c) = a - b + c", "forall a, b, c in R: a - (b - c) = a - b + c"),
        ("not (true and false)", "not (true and false)"),
        ("not not true", "not not true"),
        ("(true iff false) iff true", "(true iff false) iff true"),
        ("(true implies false) implies true", "(true implies false) implies true"),
        ("true implies (false implies true)", "true implies false implies true"),
        ("true and (false and true)", "true and (false and true)"),
        ("(true or false) and true", "(true or false) and true"),
        ("3 ∣ 9", "3 divides 9"),
        ("a - -3 = a + 3", "forall a in R: a - (-3) = a + 3"),
        ("a * -b = -(a * b)", "forall a, b in R: a * (-b) = -(a * b)"),
        ("--x = x", "forall x in R: -(-x) = x"),
        ("-0.5 = -1/2", "-(1 / 2) = -1 / 2"),
        ("min(3,1,2)=1", "min(3, 1, 2) = 1"),
        ("is_prime(2)∧true", "is_prime(2) and true"),
        ("forall n in 5..1: 1 = 0", "forall n in 5..1: 1 = 0"),
        ("forall n in -5..-1: n < 0", "forall n in -5..-1: n < 0"),
        ("forall n in 1..10^6: n > 0", "forall n in 1..1000000: n > 0"),
        ("(forall n in 1..2: n > 0) and true", "(forall n in 1..2: n > 0) and true"),
        ("not forall n in 1..2: n > 1", "not (forall n in 1..2: n > 1)"),
        ("2 * (3 + 4) = 14", "2 * (3 + 4) = 14"),
        ("1 / (2 * 3) = 1/6", "1 / (2 * 3) = 1 / 6"),
        ("2^(1 + 1) = 4", "2^(1 + 1) = 4"),
        ("-(2 + 3) = -5", "-(2 + 3) = -5"),
        ("(1 + 2) % 3 = 0", "(1 + 2) % 3 = 0"),
        ("(-2) * 3 = -6", "-2 * 3 = -6"),
    )

    def test_canonical_texts(self):
        for text, canonical in self.CANONICAL:
            with self.subTest(text):
                claim = parse_claim(text)
                self.assertEqual(claim_text(claim), canonical)
                self.assertEqual(parse_claim(canonical), claim)

    def test_claim_text_takes_a_claim(self):
        for value in (None, "1 = 1", N("true")):
            with self.assertRaises(TypeError):
                claim_text(value)  # type: ignore[arg-type]


class RoundTripTests(unittest.TestCase):
    """parse_claim(claim_text(c)) == c for every valid claim: the definition of the canonical form."""

    def test_random_claims_round_trip(self):
        rng = random.Random(20261216)
        heads, domains = collections.Counter(), collections.Counter()
        negative = empty = 0
        for index in range(5_000):
            claim = generators.random_claim(rng, bounded=index % 2 == 0, max_nodes=rng.choice((8, 24, 60, 120)))
            text = claim_text(claim)
            with self.subTest(index=index, text=text):
                self.assertEqual(claim_text(claim), text)  # Stable: the same text twice.
                again = parse_claim(text)
                self.assertEqual(again, claim)
                self.assertEqual(claim_text(again), text)
            pending = [claim.body]
            while pending:
                node = pending.pop()
                if type(node) is ClaimNode:
                    heads[node.head] += 1
                    pending.extend(node.parts)
                elif type(node) is ClaimBinder:
                    domains[node.domain] += 1
                    empty += node.domain == "range" and node.low > node.high
                elif type(node) is int:
                    negative += node < 0
        every = {name for name, _ in generators.TERM_HEADS + generators.PREDICATE_HEADS + generators.CONNECTIVE_HEADS}
        self.assertEqual(set(heads), every | set(generators.CONSTANT_HEADS) | set(generators.QUANTIFIERS))
        self.assertEqual(set(domains), {"range", "N", "Z", "Q", "R"})
        self.assertGreater(negative, 100)
        self.assertGreater(empty, 50)

    def test_large_random_claims_round_trip(self):
        rng = random.Random(7)
        for index in range(40):
            claim = generators.random_claim(rng, bounded=index % 2 == 1, max_nodes=900)
            with self.subTest(index=index):
                self.assertEqual(parse_claim(claim_text(claim)), claim)

    def test_hand_built_claims_round_trip(self):
        x = V("x")
        claims = (
            Claim(forall("x", "Z", N("eq", N("div", -1, 4), N("neg", N("div", 1, 4))))),
            Claim(N("eq", N("sub", 1, -2), N("add", -1, N("neg", N("pow", -3, -2))))),
            Claim(N("and", N("lt", 1, 2), N("le", 2, 3))),
            Claim(forall("x", "R", N("implies", N("implies", N("gt", x, 0), FALSE), N("iff", TRUE, N("iff", TRUE,
                                                                                                   FALSE))))),
            Claim(exists("x", "range", N("not", forall("y", "N", N("ge", V("y"), x))), -3, -7)),
            Claim(N("or", forall("x", "Q", N("is_integer", N("mul", x, x))), N("and", TRUE, exists(
                "x", "range", N("divides", x, N("mod", 7, x)), 0, 0)))),
            Claim(N("eq", N("pow", N("pow", 2, 3), N("neg", N("pow", 1, 2))), 10 ** 1023)),
        )
        for claim in claims:
            with self.subTest(claim_text(claim)):
                self.assertEqual(parse_claim(claim_text(claim)), claim)


if __name__ == "__main__":
    unittest.main()
