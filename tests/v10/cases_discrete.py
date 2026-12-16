"""Cases of the counting exporters (v0.10, Lean bridge; filled by Task 6).

The format (tests/v10/formal_cases.py explains how the cases are used):
CASES[operation]: at least three functions with three distinct inputs, each returning a fresh, verified Result, such as
    lambda: mf.operations.integer_gcd(12, 18); with zero, negative and 30-digit inputs wherever the operation takes
    them. A case may be refused as NotExportable("too_large"), except the first. Build every symbol inside the function.
GOLDEN[operation]: the statements of the theorems of to_lean(CASES[operation][0]()), in order, as a tuple of str.
WRONG[operation]: a function from the value of CASES[operation][0]() to a different value of the same type.

The counting operations take nonnegative integers only (a negative argument has no value), and none takes symbols.
Each operation has a case at its limit, the largest argument whose value still fits MAX_DIGITS digits
(mathforge.formal.exporters.discrete names the limits), and the operations with two arguments have cases with k > n,
with k > n / 2 and with 30-digit arguments. Every WRONG value is a mistake an engine could make (an index off by one,
a division forgotten, a rounding the wrong way), and each makes the statement false.
"""

from collections.abc import Callable
import math
from typing import Any

import mathforge as mf

ops = mf.operations
BIG = 10 ** 30 + 7   # a 31-digit argument


def _next_fibonacci(value: int) -> int:
    """F(n + 1) from F(n) for even n >= 2, where 5 F(n)^2 + 4 is the square of the Lucas number L(n)."""
    return (value + math.isqrt(5 * value * value + 4)) // 2


CASES: dict[str, tuple[Callable[[], Any], ...]] = {
    "binomial": (lambda: ops.binomial(10, 3), lambda: ops.binomial(0, 0), lambda: ops.binomial(BIG, 3),
                 lambda: ops.binomial(3, 10), lambda: ops.binomial(200, 100), lambda: ops.binomial(2000, 1990),
                 lambda: ops.binomial(BIG, BIG - 3), lambda: ops.binomial(3, 10 ** 30),
                 lambda: ops.binomial(6650, 3325)),
    "factorial": (lambda: ops.factorial(10), lambda: ops.factorial(0), lambda: ops.factorial(1),
                  lambda: ops.factorial(100), lambda: ops.factorial(807)),
    "fibonacci": (lambda: ops.fibonacci(30), lambda: ops.fibonacci(0), lambda: ops.fibonacci(1),
                  lambda: ops.fibonacci(500), lambda: ops.fibonacci(9571)),
    "permutations_count": (lambda: ops.permutations_count(10, 3), lambda: ops.permutations_count(0, 0),
                           lambda: ops.permutations_count(5, 7), lambda: ops.permutations_count(BIG, 3),
                           lambda: ops.permutations_count(BIG, 66), lambda: ops.permutations_count(807, 807),
                           lambda: ops.permutations_count(3, 10 ** 30)),
    "catalan": (lambda: ops.catalan(10), lambda: ops.catalan(0), lambda: ops.catalan(1), lambda: ops.catalan(30),
                lambda: ops.catalan(3331)),
    "derangements": (lambda: ops.derangements(10), lambda: ops.derangements(0), lambda: ops.derangements(1),
                     lambda: ops.derangements(20), lambda: ops.derangements(100), lambda: ops.derangements(808)),
}
GOLDEN: dict[str, tuple[str, ...]] = {
    "binomial": (" : Nat.choose 10 3 = 120",),
    "factorial": (" : Nat.factorial 10 = 3628800",),
    "fibonacci": (" : Nat.fib 30 = 832040",),
    "permutations_count": (" : Nat.descFactorial 10 3 = 720",),
    "catalan": (" : catalan 10 = 16796",),
    "derangements": (" : numDerangements 10 = 1334961",),
}
WRONG: dict[str, Callable[[Any], Any]] = {
    "binomial": lambda value: value * 6,            # 720 = P(10, 3): the ordered count, without the division by 3!
    "factorial": lambda value: value // 10,         # 9!: the product stops one factor early
    "fibonacci": _next_fibonacci,                   # F(31): the index shifted by one (F(1) = F(2) = 1 indexing)
    "permutations_count": lambda value: value // 6,  # 120 = C(10, 3): the unordered count
    "catalan": lambda value: value * 11,            # C(20, 10): the central binomial, without the division by n + 1
    "derangements": lambda value: value - 1,        # 10!/e = 1334960.9... rounded down instead of to the nearest
}
