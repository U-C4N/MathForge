"""Cases of the polynomial and equation exporters (v0.10, Lean bridge; filled by Task 7).

The format (tests/v10/formal_cases.py explains how the cases are used):
CASES[operation]: at least three functions with three distinct inputs, each returning a fresh, verified Result, such as
    lambda: mf.operations.integer_gcd(12, 18); with zero, negative and 30-digit inputs wherever the operation takes
    them. A case may be refused as NotExportable("too_large"), except the first. Build every symbol inside the function.
GOLDEN[operation]: the statements of the theorems of to_lean(CASES[operation][0]()), in order, as a tuple of str.
WRONG[operation]: a function from the value of CASES[operation][0]() to a different value of the same type.

The wrong value of solve changes a root, that of real_roots lists the double root twice with its multiplicity split.
The exporter checks the factored identity behind the root theorem, and that the records list each root once in
increasing order, before it writes anything, so such a value is refused (NotExportable, which the compile test counts
as rejected): a value that passed the checks would give a true theorem, as the split double root did before the
second check.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

import mathforge as mf
from mathforge.polynomial import Polynomial

ops = mf.operations
R = mf.Rational
BIG = 10 ** 30  # a 31-digit number


def _polynomial(expression: Any, variable: Any) -> Polynomial:
    return Polynomial.from_expression(expression, variable)


def _poly(make: Callable[[Any], Any]) -> Callable[[], Any]:
    """A case of an operation on one polynomial: make(x) returns (operation, *expressions in x)."""
    def case():
        x = mf.symbol("x")
        operation, *expressions = make(x)
        return operation(*(_polynomial(expression, x) for expression in expressions))
    return case


def _expand(make: Callable[[Any], Any], polynomial: bool = False) -> Callable[[], Any]:
    def case():
        x = mf.symbol("x")
        expression = make(x)
        return ops.expand(_polynomial(expression, x) if polynomial else expression, x)
    return case


def _multivariate(make: Callable[..., Any], names: str) -> Callable[[], Any]:
    def case():
        symbols = tuple(mf.symbol(name) for name in names)
        return ops.expand_multivariate(make(*symbols), symbols)
    return case


def _roots(make: Callable[[Any], Any], polynomial: bool = False) -> Callable[[], Any]:
    def case():
        x = mf.symbol("x")
        expression = make(x)
        return ops.real_roots(_polynomial(expression, x) if polynomial else expression, x)
    return case


def _solve(make: Callable[[Any], tuple[Any, Any]]) -> Callable[[], Any]:
    def case():
        x = mf.symbol("x")
        lhs, rhs = make(x)
        return ops.solve(mf.Eq(lhs, rhs), for_=x)
    return case


def _shifted(polynomial: Polynomial, amount: int) -> Polynomial:
    """The polynomial plus a constant."""
    return Polynomial((polynomial.coefficients[0] + amount, *polynomial.coefficients[1:]), polynomial.variable)


def _scaled(polynomial: Polynomial, factor: int) -> Polynomial:
    return Polynomial(tuple(coefficient * factor for coefficient in polynomial.coefficients), polynomial.variable)


def _split_root(records: tuple[Any, ...]) -> tuple[Any, ...]:
    """The roots with the first multiple root in two records, its multiplicity split between them."""
    index = next(index for index, record in enumerate(records) if record.multiplicity > 1)
    record = records[index]
    return (*records[:index], dataclasses.replace(record, multiplicity=1),
            dataclasses.replace(record, multiplicity=record.multiplicity - 1), *records[index + 1:])


CASES: dict[str, tuple[Callable[[], Any], ...]] = {
    "expand": (
        _expand(lambda x: (x + 1) ** 3),
        _expand(lambda x: 0),
        _expand(lambda x: -(2 * x - 3) ** 2 * (x + R(1, 2))),
        _expand(lambda x: (x + BIG) ** 2 * (x - BIG)),
        _expand(lambda x: (x ** 2 - R(2, 3) * x + 5) * (x - 1), polynomial=True),
    ),
    "expand_multivariate": (
        _multivariate(lambda x, y: (x + y) ** 2, "xy"),
        _multivariate(lambda x, y: 0, "xy"),
        _multivariate(lambda x, y, z: (x - 2 * y + R(3, 4) * z) ** 3 - x * y * z, "xyz"),
        _multivariate(lambda x, y: (x * y - BIG) ** 2 * (x - y), "xy"),
        _multivariate(lambda y, x: (y - x) ** 3, "yx"),
    ),
    "factor": (
        _poly(lambda x: (ops.factor, x ** 4 - 1)),
        _poly(lambda x: (ops.factor, -3 * (x - 1) ** 2 * (x ** 2 + 1))),
        _poly(lambda x: (ops.factor, (x - BIG) * (x + 7) * (2 * x + 1))),
        _poly(lambda x: (ops.factor, R(-6))),
        _poly(lambda x: (ops.factor, R(1, 2) * x ** 3 - R(1, 2) * x)),
    ),
    "poly_divmod": (
        _poly(lambda x: (ops.poly_divmod, x ** 3 + 2 * x + 1, x ** 2 + 1)),
        _poly(lambda x: (ops.poly_divmod, R(0), x + 1)),
        _poly(lambda x: (ops.poly_divmod, -2 * x ** 3 + x - 5, 3 * x - R(1, 2))),
        _poly(lambda x: (ops.poly_divmod, x ** 2 + BIG, x - BIG)),
        _poly(lambda x: (ops.poly_divmod, x ** 2 + 1, R(3))),
    ),
    "poly_xgcd": (
        _poly(lambda x: (ops.poly_xgcd, x ** 3 - 1, x ** 2 - 1)),
        _poly(lambda x: (ops.poly_xgcd, R(0), R(0))),
        _poly(lambda x: (ops.poly_xgcd, -2 * x - 2, 4 * x ** 2 - 4)),
        _poly(lambda x: (ops.poly_xgcd, x - BIG, x + BIG)),
        _poly(lambda x: (ops.poly_xgcd, 2 * x + 2, R(0))),
    ),
    "poly_gcd": (
        _poly(lambda x: (ops.poly_gcd, x ** 3 - 1, x ** 2 - 1)),
        _poly(lambda x: (ops.poly_gcd, R(0), 3 * x ** 2 - 3)),
        _poly(lambda x: (ops.poly_gcd, -x ** 2 + 1, x ** 2 - 1)),
        _poly(lambda x: (ops.poly_gcd, (x - BIG) * (x + 1), (x - BIG) * (x - R(2, 3)))),
        _poly(lambda x: (ops.poly_gcd, x ** 2 - 1, x ** 2 - 1)),
    ),
    "real_roots": (
        _roots(lambda x: (x - 1) ** 2 * (x + 2)),
        _roots(lambda x: x ** 3 - x),
        _roots(lambda x: (x - BIG) * (x + 7)),
        _roots(lambda x: R(-3, 4) * (x - R(1, 2)) ** 3 * (x + 2)),
        _roots(lambda x: 2 * x ** 2 - 3 * x - 2, polynomial=True),
        _roots(lambda x: (x + 3) * (x + 2) * (x + 1) * (x - R(1, 2)) * (x - 2) * (x - 5)),
    ),
    "solve": (
        _solve(lambda x: (x ** 2 - 5 * x + 6, 0)),
        _solve(lambda x: (x ** 2 + x + 1, 0)),
        _solve(lambda x: (x ** 2, x + 6)),
        _solve(lambda x: (2 * x + 1, 0)),
        _solve(lambda x: (x ** 3 - 6 * x ** 2 + 11 * x - 6, 0)),
        _solve(lambda x: (x ** 2 - 2 * x + 1, 0)),
        _solve(lambda x: ((x - BIG) * (x + 3), 0)),
        _solve(lambda x: (x ** 3, 0)),
        _solve(lambda x: (-2 * x ** 2 + x - 1, 0)),
        _solve(lambda x: (R(1, 3) * x ** 4 - R(5, 3) * x ** 2 + R(4, 3), 0)),
    ),
}

GOLDEN: dict[str, tuple[str, ...]] = {
    "expand": (" (x : ℚ) : (x + 1) ^ 3 = x ^ 3 + 3 * x ^ 2 + 3 * x + 1",),
    "expand_multivariate": (" (x y : ℚ) : (x + y) ^ 2 = 2 * x * y + x ^ 2 + y ^ 2",),
    "factor": (" (x : ℚ) : x ^ 4 - 1 = 1 * (x - 1) * (x + 1) * (x ^ 2 + 1)",),
    "poly_divmod": (" (x : ℚ) : x ^ 3 + 2 * x + 1 = (x ^ 2 + 1) * x + (x + 1)",),
    "poly_xgcd": (" (x : ℚ) : 1 * (x ^ 3 - 1) + ((-1) * x) * (x ^ 2 - 1) = x - 1",
                  " (x : ℚ) : x ^ 3 - 1 = (x - 1) * (x ^ 2 + x + 1)",
                  " (x : ℚ) : x ^ 2 - 1 = (x - 1) * (x + 1)"),
    "poly_gcd": (" (x : ℚ) : 1 * (x ^ 3 - 1) + ((-1) * x) * (x ^ 2 - 1) = x - 1",
                 " (x : ℚ) : x ^ 3 - 1 = (x - 1) * (x ^ 2 + x + 1)",
                 " (x : ℚ) : x ^ 2 - 1 = (x - 1) * (x + 1)"),
    "real_roots": (" (x : ℝ) : (x - 1) ^ 2 * (x + 2) = 0 ↔ x = (-2) ∨ x = 1",),
    "solve": (" (x : ℝ) : x ^ 2 - 5 * x + 6 = 0 ↔ x = 2 ∨ x = 3",),
}

WRONG: dict[str, Callable[[Any], Any]] = {
    "expand": lambda value: value + 1,                                    # a wrong constant term
    "expand_multivariate": lambda value: value + 1,
    "factor": lambda value: dataclasses.replace(value, coefficient=-value.coefficient),   # a lost sign
    "poly_divmod": lambda value: (value[0], _shifted(value[1], 1)),       # a wrong remainder
    "poly_xgcd": lambda value: (value[0], value[2], value[1]),            # the Bezout cofactors swapped
    # 2d with the certificate's cofactors for d, so s * f + t * g = 2d fails; with 2s and 2t all three identities
    # hold, and only not_proved names the normalization (test_formal_algebra.CompileTests)
    "poly_gcd": lambda value: _scaled(value, 2),
    "real_roots": _split_root,                                            # refused: a root listed twice
    "solve": lambda value: dataclasses.replace(value, values=(value.values[0], value.values[1] + 1)),   # refused
}
