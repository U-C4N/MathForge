"""Cases of the number theory exporters (v0.10, Lean bridge; filled by Task 5).

The format (tests/v10/formal_cases.py explains how the cases are used):
CASES[operation]: at least three functions with three distinct inputs, each returning a fresh, verified Result, such as
    lambda: mf.operations.integer_gcd(12, 18); with zero, negative and 30-digit inputs wherever the operation takes
    them. A case may be refused as NotExportable("too_large"), except the first. Build every symbol inside the function.
GOLDEN[operation]: the statements of the theorems of to_lean(CASES[operation][0]()), in order, as a tuple of str.
WRONG[operation]: a function from the value of CASES[operation][0]() to a different value of the same type.

The wrong values are mistakes an engine could make, and each makes the statement false: the gcd off by one, the
product instead of the lcm, swapped Bezout coefficients, an inverse not reduced into [0, m), a CRT residue that solves
only the first two congruences, a sign error in the solution family, a Pell solution whose x has the wrong sign, a
second square root not reduced into [0, p), the exponent off by one, the proper divisors instead of the divisors. The
Pell and square root values were proved by the statements of the plan's table, which did not state the sign of x or
the range and order of the roots (review of 2026-12-15); tests/v10/test_formal_ntheory.py compiles them with the
other wrong values of the review and the earlier ones (the negative Pell equation, a wrong second root). Divisors
listed twice or out of order are refused before Lean.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

import mathforge as mf

ops = mf.operations

PRIME_30 = 10 ** 30 + 57                              # prime (docs/v0.10/lean-notes.md)
SMOOTH_PRIME = 2 ** 79 * 3 ** 20 + 1                  # a 34-digit prime whose p - 1 is smooth
BIG_A = 123456789012345678901234567890
BIG_B = -98765432109876543210987654321

CASES: dict[str, tuple[Callable[[], Any], ...]] = {
    "integer_gcd": (
        lambda: ops.integer_gcd(12, 18),
        lambda: ops.integer_gcd(-12, 18),
        lambda: ops.integer_gcd(0, 0),
        lambda: ops.integer_gcd(BIG_A * 1234567, BIG_B * 1234567),
        lambda: ops.integer_gcd(7 ** 700 * 11, -(7 ** 650) * 13),
    ),
    "integer_lcm": (
        lambda: ops.integer_lcm(4, 6),
        lambda: ops.integer_lcm(-4, 6),
        lambda: ops.integer_lcm(0, 5),
        lambda: ops.integer_lcm(BIG_A, BIG_B),
    ),
    "integer_xgcd": (
        lambda: ops.integer_xgcd(240, 46),
        lambda: ops.integer_xgcd(-240, 46),
        lambda: ops.integer_xgcd(0, 0),
        lambda: ops.integer_xgcd(BIG_A, BIG_B),
        lambda: ops.integer_xgcd(3 ** 600 + 1, -(2 ** 900)),
    ),
    "mod_inverse": (
        lambda: ops.mod_inverse(3, 7),
        lambda: ops.mod_inverse(-3, 7),
        lambda: ops.mod_inverse(5, 2),
        lambda: ops.mod_inverse(BIG_B, PRIME_30),
    ),
    "powmod": (
        lambda: ops.powmod(7, 123456, 1000003),
        lambda: ops.powmod(0, 0, 7),
        lambda: ops.powmod(2, 10, 1),
        lambda: ops.powmod(10 ** 30 + 3, 10 ** 30 + 7, 10 ** 30 + 11),
        lambda: ops.powmod(3, 10 ** 300 + 1, 2 ** 1000 + 297),
    ),
    "crt": (
        lambda: ops.crt(((2, 3), (3, 5), (2, 7))),
        lambda: ops.crt(((2, 4), (4, 6))),
        lambda: ops.crt(((-1, 3), (0, 4))),
        lambda: ops.crt(()),
        lambda: ops.crt(((BIG_A, PRIME_30), (BIG_B, 10 ** 29 + 3))),
    ),
    "integer_nth_root": (
        lambda: ops.integer_nth_root(30, 3),
        lambda: ops.integer_nth_root(0, 2),
        lambda: ops.integer_nth_root(5, 100),
        lambda: ops.integer_nth_root(10 ** 30 + 12345, 5),
        lambda: ops.integer_nth_root(BIG_A ** 20, 2),
        lambda: ops.integer_nth_root(5, 256),
        lambda: ops.integer_nth_root(10 ** 600, 300),
    ),
    "linear_diophantine": (
        lambda: ops.linear_diophantine(6, 9, 15),
        lambda: ops.linear_diophantine(-6, 9, 15),
        lambda: ops.linear_diophantine(0, 5, 10),
        lambda: ops.linear_diophantine(BIG_A, BIG_B, 7 * BIG_A + 11 * BIG_B),
    ),
    "jacobi_symbol": (
        lambda: ops.jacobi_symbol(2, 15),
        lambda: ops.jacobi_symbol(-1, 7),
        lambda: ops.jacobi_symbol(0, 1),
        lambda: ops.jacobi_symbol(BIG_B, 10 ** 30 + 1),
    ),
    "legendre_symbol": (
        lambda: ops.legendre_symbol(2, 7),
        lambda: ops.legendre_symbol(0, 7),
        lambda: ops.legendre_symbol(-1, 7),
        lambda: ops.legendre_symbol(10, PRIME_30),
    ),
    "two_squares": (
        lambda: ops.two_squares(25),
        lambda: ops.two_squares(0),
        lambda: ops.two_squares(2),
        lambda: ops.two_squares(10 ** 30),
    ),
    "pell_fundamental": (
        lambda: ops.pell_fundamental(61),
        lambda: ops.pell_fundamental(2),
        lambda: ops.pell_fundamental(991),
        lambda: ops.pell_fundamental(9949),
        lambda: ops.pell_fundamental(10 ** 30 + 1),                            # m ^ 2 + 1: x = 2 m ^ 2 + 1, y = 2 m
    ),
    "sqrt_mod": (
        lambda: ops.sqrt_mod(2, 7),
        lambda: ops.sqrt_mod(0, 7),
        lambda: ops.sqrt_mod(-3, 7),
        lambda: ops.sqrt_mod(1, 2),
        lambda: ops.sqrt_mod(4, PRIME_30),
    ),
    "discrete_log": (
        lambda: ops.discrete_log(3, 13, 17),
        lambda: ops.discrete_log(2, 1, 11),
        lambda: ops.discrete_log(3, 30, 17),
        lambda: ops.discrete_log(5, pow(5, BIG_A, SMOOTH_PRIME), SMOOTH_PRIME),
    ),
    "totient": (
        lambda: ops.totient(36),
        lambda: ops.totient(1),
        lambda: ops.totient(10 ** 30),
        lambda: ops.totient(999983 * 1000003),
        lambda: ops.totient(2 ** 20 * 3 ** 10 * 1000003),
        lambda: ops.totient(2 ** 1000 * 3),
    ),
    "divisors": (
        lambda: ops.divisors(12),
        lambda: ops.divisors(1),
        lambda: ops.divisors(720720),
        lambda: ops.divisors(2 ** 40),
        lambda: ops.divisors(999983 ** 5),
        lambda: ops.divisors(999983 * 1000003),
    ),
}

GOLDEN: dict[str, tuple[str, ...]] = {
    "integer_gcd": (" : Int.gcd 12 18 = 6",),
    "integer_lcm": (" : Int.lcm 4 6 = 12",),
    "integer_xgcd": (" : Int.gcd 240 46 = 2 ∧ (240 : ℤ) * (-9) + 46 * 47 = 2",),
    "mod_inverse": (" : ((3 : ℤ) * 5) % 7 = 1 ∧ (0 : ℤ) ≤ 5 ∧ (5 : ℤ) < 7",),
    "powmod": (" : 7 ^ 123456 % 1000003 = 173848",),
    "crt": (" : (23 : ℤ) % 3 = 2 % 3 ∧ (23 : ℤ) % 5 = 3 % 5 ∧ (23 : ℤ) % 7 = 2 % 7 ∧ (0 : ℤ) ≤ 23 ∧ (23 : ℤ) < 105",),
    "integer_nth_root": (" : (3 : ℤ) ^ 3 ≤ 30 ∧ (30 : ℤ) < (3 + 1) ^ 3",),
    "linear_diophantine": (" : (6 : ℤ) * 1 + 9 * 1 = 15 ∧ ∀ t : ℤ, 6 * (1 + 3 * t) + 9 * (1 + (-2) * t) = 15",),
    "jacobi_symbol": (" : jacobiSym 2 15 = 1",),
    "legendre_symbol": (" : jacobiSym 2 7 = 1",),
    "two_squares": (" : (3 : ℤ) ^ 2 + 4 ^ 2 = 25",),
    "pell_fundamental": (" : (1766319049 : ℤ) ^ 2 - 61 * 226153980 ^ 2 = 1 ∧ (0 : ℤ) < 1766319049 ∧ "
                         "(0 : ℤ) < 226153980",),
    "sqrt_mod": (" : (3 : ℤ) ^ 2 % 7 = 2 % 7 ∧ (4 : ℤ) ^ 2 % 7 = 2 % 7 ∧ (0 : ℤ) ≤ 3 ∧ (3 : ℤ) < 4 ∧ (4 : ℤ) < 7",),
    "discrete_log": (" : 3 ^ 4 % 17 = 13 % 17",),
    "totient": (" : Nat.totient 36 = 12",),
    "divisors": (" : Nat.divisors 12 = {1, 2, 3, 4, 6, 12}",),
}

WRONG: dict[str, Callable[[Any], Any]] = {
    "integer_gcd": lambda value: value + 1,                                    # 7
    "integer_lcm": lambda value: value * 2,                                    # 24 = 4 * 6, the product
    "integer_xgcd": lambda value: (value[0], value[2], value[1]),              # swapped Bezout coefficients
    "mod_inverse": lambda value: value - 7,                                    # -2: an inverse not reduced into [0, 7)
    "powmod": lambda value: value + 1,
    "crt": lambda value: dataclasses.replace(value, residue=value.residue % 15),   # 8: solves only (2, 3), (3, 5)
    "integer_nth_root": lambda value: value + 1,                               # 4 ^ 3 = 64 > 30
    "linear_diophantine": lambda value: dataclasses.replace(value, dy=-value.dy),   # sign error in the family
    "jacobi_symbol": lambda value: -value,
    "legendre_symbol": lambda value: -value,
    "two_squares": lambda value: dataclasses.replace(value, a=value.a + 1),
    "pell_fundamental": lambda value: (-value[0], value[1]),                   # x < 0, with the same square
    "sqrt_mod": lambda value: (value[0], value[1] + 7),                        # (3, 11): 11 is not in [0, 7)
    "discrete_log": lambda value: dataclasses.replace(value, exponent=value.exponent + 1),   # 3 ^ 5 = 5 modulo 17
    "totient": lambda value: value + 1,
    "divisors": lambda value: value[:-1],                                      # the proper divisors
}
