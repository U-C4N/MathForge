"""Cases of the linear algebra exporters (v0.10, Lean bridge; filled by Task 8).

The format (tests/v10/formal_cases.py explains how the cases are used):
CASES[operation]: at least three functions with three distinct inputs, each returning a fresh, verified Result, such as
    lambda: mf.operations.integer_gcd(12, 18); with zero, negative and 30-digit inputs wherever the operation takes
    them. A case may be refused as NotExportable("too_large"), except the first. Build every symbol inside the function.
GOLDEN[operation]: the statements of the theorems of to_lean(CASES[operation][0]()), in order, as a tuple of str.
WRONG[operation]: a function from the value of CASES[operation][0]() to a different value of the same type.

Every matrix operation has a 1 x 1 case, a case with negative and fractional entries, one with 30-digit entries and
one at 5 x 5 (det, inverse, trace) or with a large exponent (matrix_power). solve_system has both argument forms (a
LinearSystem and a tuple of Eq), one unknown, an overdetermined system and the zero solution. The wrong values are the
mistakes an engine could make: a determinant with the wrong sign, the adjugate in place of the inverse (the division
by det A = 5 forgotten), one multiplication too many in a power, a trace off by one, the solution's values swapped
between the unknowns.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

import mathforge as mf
from mathforge import Eq, LinearSystem, Matrix
from mathforge import Rational as R

D30 = 10 ** 29  # a 30-digit number is D30 + something below 9 * D30


def _det_rational():
    return mf.operations.det(Matrix(((R(1, 2), -3, 0), (4, R(-2, 3), 1), (0, 5, -7))))


def _det_digits():
    return mf.operations.det(Matrix(((D30 + 7, 3, -(D30 + 11), 2), (5, -(4 * D30 + 1), 1, 0),
                                     (2 * D30 + 3, 0, 9, -1), (1, 6 * D30 + 5, -2, 7 * D30 + 13))))


def _det_five():
    return mf.operations.det(Matrix(((2, -1, 0, 3, 1), (1, 4, -2, 0, R(1, 3)), (0, 5, 1, -1, 2),
                                     (-3, 0, 2, 1, 1), (1, 1, 1, 1, -4))))


def _inverse_rational():
    return mf.operations.inverse(Matrix(((R(1, 2), -1, 0), (2, R(-3, 4), 1), (0, 1, -2))))


def _inverse_digits():
    return mf.operations.inverse(Matrix(((D30 + 1, 2, 0), (-3, 4 * D30 + 9, 1), (5, 0, -(2 * D30 + 7)))))


def _inverse_five():
    return mf.operations.inverse(Matrix(((2, -1, 0, 3, 1), (1, 4, -2, 0, 1), (0, 5, 1, -1, 2), (-3, 0, 2, 1, 1),
                                         (1, 1, 1, 1, -4))))


def _power_rational():
    return mf.operations.matrix_power(Matrix(((R(1, 2), -1, 0), (0, R(2, 3), 1), (-1, 0, 1))), 7)


def _power_digits():
    return mf.operations.matrix_power(Matrix(((D30 + 3, -1), (2, -(5 * D30 + 1)))), 3)


def _trace_rational():
    return mf.operations.trace(Matrix(((R(-7, 2), 1, 9), (0, R(1, 3), -4), (8, 2, -1))))


def _trace_digits():
    return mf.operations.trace(Matrix(((D30 + 1, 2, 3, 4), (5, -(3 * D30 + 7), 6, 7), (8, 9, 2 * D30 + 5, 1),
                                       (2, 3, 4, -(8 * D30 + 3)))))


def _trace_five():
    return mf.operations.trace(Matrix(((1, 2, 3, 4, 5), (6, -7, 8, 9, 1), (2, 3, 4, 5, 6), (7, 8, 9, -1, 2),
                                       (3, 4, 5, 6, 2))))


def _system_golden():
    x, y = mf.symbol("x"), mf.symbol("y")
    return mf.operations.solve_system(LinearSystem(Matrix(((2, 1), (1, 3))), (5, 5), (x, y)))


def _system_equations():
    x, y, z = mf.symbol("x"), mf.symbol("y"), mf.symbol("z")
    return mf.operations.solve_system((Eq(x / 2 - y + 3 * z, R(5, 2)), Eq(-x + 4 * y, -7), Eq(2 * x - z, R(1, 3))),
                                      for_=(x, y, z))


def _system_one_unknown():
    x = mf.symbol("x")
    return mf.operations.solve_system(LinearSystem(Matrix(((-3,),)), (7,), (x,)))


def _system_digits():
    x, y, z = mf.symbol("x"), mf.symbol("y"), mf.symbol("z")
    return mf.operations.solve_system(LinearSystem(Matrix(((D30 + 1, 2, -3), (4, -(2 * D30 + 5), 1), (1, 1, D30))),
                                                   (D30, -7, 3 * D30 + 1), (x, y, z)))


def _system_overdetermined():
    x, y = mf.symbol("x"), mf.symbol("y")
    return mf.operations.solve_system(LinearSystem(Matrix(((1, 1), (1, -1), (0, 0), (3, 1))), (3, 1, 0, 7), (x, y)))


def _system_zero_solution():
    u, v = mf.symbol("u"), mf.symbol("v")
    return mf.operations.solve_system((Eq(2 * u + v, 0), Eq(u, 3 * v)), for_=(u, v))


def _system_four():
    a, b, c, d = mf.symbol("a"), mf.symbol("b"), mf.symbol("c"), mf.symbol("d")
    return mf.operations.solve_system(LinearSystem(Matrix(((1, 2, 0, -1), (0, 1, 3, 1), (2, 0, 1, 1), (1, -1, 1, 0))),
                                                   (2, R(-1, 2), 4, 0), (a, b, c, d)))


CASES: dict[str, tuple[Callable[[], Any], ...]] = {
    "det": (
        lambda: mf.operations.det(Matrix(((2, 1), (1, 3)))),
        _det_rational,
        lambda: mf.operations.det(Matrix(((1, 2), (2, 4)))),
        lambda: mf.operations.det(Matrix(((-7,),))),
        _det_digits,
        _det_five,
    ),
    "inverse": (
        lambda: mf.operations.inverse(Matrix(((2, 1), (1, 3)))),
        lambda: mf.operations.inverse(Matrix(((-4,),))),
        _inverse_rational,
        _inverse_digits,
        _inverse_five,
    ),
    "matrix_power": (
        lambda: mf.operations.matrix_power(Matrix(((1, 1), (1, 0))), 10),
        lambda: mf.operations.matrix_power(Matrix(((2, -1), (3, 5))), 0),
        lambda: mf.operations.matrix_power(Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), 1),
        _power_rational,
        _power_digits,
        lambda: mf.operations.matrix_power(Matrix(((1, 1), (1, 0))), 1000),
    ),
    "trace": (
        lambda: mf.operations.trace(Matrix(((1, 2), (3, 4)))),
        _trace_rational,
        lambda: mf.operations.trace(Matrix(((5, 1), (1, -5)))),
        lambda: mf.operations.trace(Matrix(((R(-2, 9),),))),
        _trace_digits,
        _trace_five,
    ),
    "solve_system": (
        _system_golden,
        _system_equations,
        _system_one_unknown,
        _system_digits,
        _system_overdetermined,
        _system_zero_solution,
        _system_four,
    ),
}

GOLDEN: dict[str, tuple[str, ...]] = {
    "det": (" : Matrix.det (!![2, 1; 1, 3] : Matrix (Fin 2) (Fin 2) ℚ) = 5",),
    "inverse": (" : (!![2, 1; 1, 3] : Matrix (Fin 2) (Fin 2) ℚ) * (!![(3 / 5), (-1 / 5); (-1 / 5), (2 / 5)] : "
                "Matrix (Fin 2) (Fin 2) ℚ) = 1 ∧ (!![(3 / 5), (-1 / 5); (-1 / 5), (2 / 5)] : Matrix (Fin 2) (Fin 2) ℚ) "
                "* (!![2, 1; 1, 3] : Matrix (Fin 2) (Fin 2) ℚ) = 1",),
    "matrix_power": (" : (!![1, 1; 1, 0] : Matrix (Fin 2) (Fin 2) ℚ) ^ 10 = (!![89, 55; 55, 34] : "
                     "Matrix (Fin 2) (Fin 2) ℚ)",),
    "trace": (" : Matrix.trace (!![1, 2; 3, 4] : Matrix (Fin 2) (Fin 2) ℚ) = 5",),
    "solve_system": (" (x y : ℚ) : (2 * x + y = 5 ∧ x + 3 * y = 5) ↔ (x = 2 ∧ y = 1)",),
}


def _scaled(matrix: Matrix, factor: int) -> Matrix:
    return Matrix(tuple(tuple(cell * factor for cell in row) for row in matrix.rows))


WRONG: dict[str, Callable[[Any], Any]] = {
    "det": lambda value: -value,                                    # the sign of a row swap lost: -5
    "inverse": lambda value: _scaled(value, 5),                     # the adjugate: the division by det A = 5 forgotten
    "matrix_power": lambda value: value @ Matrix(((1, 1), (1, 0))),  # one multiplication too many: M ^ 11
    "trace": lambda value: value + 1,                               # off by one: 6
    "solve_system": lambda value: dataclasses.replace(value, particular=tuple(reversed(value.particular))),
}   # solve_system: the coordinates swapped between the unknowns, x = 1 and y = 2
