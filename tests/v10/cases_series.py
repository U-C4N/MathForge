"""Cases of the sum exporters (v0.10, Lean bridge; filled by Task 8).

The format (tests/v10/formal_cases.py explains how the cases are used):
CASES[operation]: at least three functions with three distinct inputs, each returning a fresh, verified Result, such as
    lambda: mf.operations.integer_gcd(12, 18); with zero, negative and 30-digit inputs wherever the operation takes
    them. A case may be refused as NotExportable("too_large"), except the first. Build every symbol inside the function.
GOLDEN[operation]: the statements of the theorems of to_lean(CASES[operation][0]()), in order, as a tuple of str.
WRONG[operation]: a function from the value of CASES[operation][0]() to a different value of the same type.

sum_polynomial sums p(k) for k = 1 .. n, so its cases include polynomials with a non-zero constant term (1 and
x ^ 2 + 1): only for those does a statement with the wrong range (k = 0 .. n, or Finset.range n) change its truth.
The wrong values are an engine's likely mistakes: the sum over k = 0 .. n (one p(0) = 1 too many) and a geometric sum
with one term too many.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

import mathforge as mf
from mathforge import Polynomial
from mathforge import Rational as R

D30 = 10 ** 29  # a 30-digit number is D30 + something below 9 * D30


def _polynomial(*coefficients: Any) -> Callable[[], Any]:
    """A case: sum_polynomial of the polynomial with these coefficients (constant term first) in a fresh symbol x."""
    def case():
        return mf.operations.sum_polynomial(Polynomial(coefficients, mf.symbol("x")))
    return case


CASES: dict[str, tuple[Callable[[], Any], ...]] = {
    "sum_polynomial": (
        _polynomial(1, 0, 1),                                   # x ^ 2 + 1
        _polynomial(1),                                         # 1: the sum is n
        _polynomial(0),                                         # the zero polynomial
        _polynomial(R(-3, 4), R(1, 2), 0, -2),                  # -2 x ^ 3 + x / 2 - 3 / 4
        _polynomial(D30 + 7, -(3 * D30 + 1), 2 * D30 + 9),      # 30-digit coefficients
        _polynomial(0, 0, 0, 0, 1),                             # x ^ 4
        _polynomial(R(5, 7), -1, R(-1, 3), 2, 0, 1),            # degree 5 with fractions
    ),
    "geometric_sum": (
        lambda: mf.operations.geometric_sum(3, 2, 5),
        lambda: mf.operations.geometric_sum(3, 2, 0),
        lambda: mf.operations.geometric_sum(-5, -2, 6),
        lambda: mf.operations.geometric_sum(R(1, 2), R(-1, 3), 7),
        lambda: mf.operations.geometric_sum(3, 1, 5),
        lambda: mf.operations.geometric_sum(3, 0, 5),
        lambda: mf.operations.geometric_sum(0, 2, 5),
        lambda: mf.operations.geometric_sum(D30 + 1, -(2 * D30 + 7), 20),
        lambda: mf.operations.geometric_sum(1, 2, 1000),
    ),
}

GOLDEN: dict[str, tuple[str, ...]] = {
    "sum_polynomial": (" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, ((i : ℚ) ^ 2 + 1) = (1 / 3) * (n : ℚ) ^ 3 + "
                       "(1 / 2) * (n : ℚ) ^ 2 + (7 / 6) * (n : ℚ)",),
    "geometric_sum": (" : ∑ i ∈ Finset.range 5, (3 : ℚ) * 2 ^ i = 93",),
}


def _from_zero(value: Polynomial) -> Polynomial:
    """The sum over k = 0 .. n instead of k = 1 .. n for p = x ^ 2 + 1: p(0) = 1 more in the constant term."""
    return dataclasses.replace(value, coefficients=(value.coefficients[0] + 1, *value.coefficients[1:]))


WRONG: dict[str, Callable[[Any], Any]] = {
    "sum_polynomial": _from_zero,
    "geometric_sum": lambda value: 3 + 2 * value,   # six terms instead of five: first + ratio * (the sum of five) = 189
}
