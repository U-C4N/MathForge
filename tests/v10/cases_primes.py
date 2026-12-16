"""Cases of the primes exporters (v0.10, Lean bridge; filled by Task 9).

The format (tests/v10/formal_cases.py explains how the cases are used):
CASES[operation]: at least three functions with three distinct inputs, each returning a fresh, verified Result, such as
    lambda: mf.operations.integer_gcd(12, 18); with zero, negative and 30-digit inputs wherever the operation takes
    them. A case may be refused as NotExportable("too_large"), except the first. Build every symbol inside the function.
GOLDEN[operation]: the statements of the theorems of to_lean(CASES[operation][0]()), in order, as a tuple of str.
WRONG[operation]: a function from the value of CASES[operation][0]() to a different value of the same type.

Every statement of this area is about natural numbers, so a negative input of is_prime, next_prime or prev_prime is
out of scope (tests/v10/test_formal_primes.py checks that) and only factor_integer has negative cases. The cases cover
each kind of proof: norm_num and Lucas certificates for primes (on both sides of NORM_NUM_PRIME_LIMIT and up to 31
digits), composites shown by norm_num, by a Fermat witness to base 2 or 3 and by the factor that a Fermat base shares
with a Carmichael number, factorizations with a large prime factor and with exponents above Lean's exponentiation
threshold of 256, prime gaps that are empty, short, 318 integers
long at 30 digits, and 1131, 1509 and 1571 integers long (the record gaps after 1693182318746371,
6787988999657777797 and 18571673432051830099; 1571 is MAX_GAP), and a gap that holds a Carmichael number, which the
evidence shows composite by a factor.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

import mathforge as mf

CARMICHAEL = 1171 * 2341 * 3511   # 9624742921 = (6k + 1)(12k + 1)(18k + 1) for k = 195: no prime factor below 2^10
MERSENNE_41 = 2 ** 41 - 1         # 13367 * 164511353: a pseudoprime to base 2 without a prime factor below 2^10


def _incomplete(value: Any) -> Any:
    """The factorization with the first square of a prime left as one composite factor: 3 ^ 2 becomes 9 ^ 1, so the
    product still matches n but a factor called prime is not."""
    factors = list(value.factors)
    for index, (prime, exponent) in enumerate(factors):
        if exponent % 2 == 0:
            factors[index] = (prime * prime, exponent // 2)
            break
    return dataclasses.replace(value, factors=tuple(sorted(factors)))


def _ops() -> Any:
    return mf.operations


CASES: dict[str, tuple[Callable[[], Any], ...]] = {
    "is_prime": (
        lambda: _ops().is_prime(91),
        lambda: _ops().is_prime(10 ** 30 + 57),
        lambda: _ops().is_prime(0),
        lambda: _ops().is_prime(1),
        lambda: _ops().is_prime(2),
        lambda: _ops().is_prime(1000003),
        lambda: _ops().is_prime(1048583),
        lambda: _ops().is_prime(2 ** 61 - 1),
        lambda: _ops().is_prime(MERSENNE_41),
        lambda: _ops().is_prime(CARMICHAEL),
        lambda: _ops().is_prime((10 ** 15 + 37) * (10 ** 15 + 91)),
        lambda: _ops().is_prime((10 ** 29 + 319) * (10 ** 30 + 57)),
        lambda: _ops().is_prime(3 * (10 ** 29 + 319)),
    ),
    "factor_integer": (
        lambda: _ops().factor_integer(-360),
        lambda: _ops().factor_integer(1),
        lambda: _ops().factor_integer(-1),
        lambda: _ops().factor_integer(97),
        lambda: _ops().factor_integer(3 ** 40),
        lambda: _ops().factor_integer(2 ** 64 + 1),
        lambda: _ops().factor_integer(24 * (10 ** 30 + 57)),
        lambda: _ops().factor_integer(-(10 ** 29 + 319) * 1000003),
        lambda: _ops().factor_integer(-(2 ** 300) * 3 ** 257 * 1048583),
    ),
    "next_prime": (
        lambda: _ops().next_prime(113),
        lambda: _ops().next_prime(0),
        lambda: _ops().next_prime(1),
        lambda: _ops().next_prime(1048573),
        lambda: _ops().next_prime(CARMICHAEL - 1),
        lambda: _ops().next_prime(10 ** 29),
        lambda: _ops().next_prime(1693182318746371),
        lambda: _ops().next_prime(18571673432051830099),
    ),
    "prev_prime": (
        lambda: _ops().prev_prime(100),
        lambda: _ops().prev_prime(3),
        lambda: _ops().prev_prime(2 ** 61),
        lambda: _ops().prev_prime(10 ** 30),
        lambda: _ops().prev_prime(6787988999657779307),
    ),
}

GOLDEN: dict[str, tuple[str, ...]] = {
    "is_prime": (" : ¬ Nat.Prime 91",),
    "factor_integer": (" : (-360 : ℤ) = (-1) * (2 ^ 3 * 3 ^ 2 * 5 ^ 1) ∧ Nat.Prime 2 ∧ Nat.Prime 3 ∧ Nat.Prime 5",),
    "next_prime": (" : Nat.Prime 127 ∧ (113 : ℕ) < 127 ∧ ∀ m : ℕ, 113 < m → m < 127 → ¬ Nat.Prime m",),
    "prev_prime": (" : Nat.Prime 97 ∧ (97 : ℕ) < 100 ∧ ∀ m : ℕ, 97 < m → m < 100 → ¬ Nat.Prime m",),
}

# Each makes the statement false: 91 called prime; 9 called prime (the product still matches -360); the prime below
# 113 instead of the one above it (113 < 113 fails); the prime above 100 instead of the one below it (101 < 100 fails).
WRONG: dict[str, Callable[[Any], Any]] = {
    "is_prime": lambda value: not value,
    "factor_integer": _incomplete,
    "next_prime": lambda value: _ops().prev_prime(value).value,
    "prev_prime": lambda value: _ops().next_prime(value).value,
}
