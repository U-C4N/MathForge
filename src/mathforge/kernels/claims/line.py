"""The real line cut at the real roots of a list of integer polynomials, for the cell methods.

The polynomials are the atom polynomials P_j of a body; the zero polynomial and the nonzero constants have no root
and take no part. The primitive square-free part (positive leading coefficient) of a P_j of degree 1, a + b x, gives
its root -a / b at once. The master polynomial M is the primitive square-free part of the product of the square-free
parts of the others ((1,) without any), so that the many atoms of degree 1 of a body never meet in one polynomial of
high degree: the real roots a_1 < ... < a_r of the P_j are those of M, each a simple root of M, and the roots of
degree 1. kernels.upoly.isolate gives each root of M an interval of M: a point interval for a rational root met by
the bisection, otherwise an open interval (lower, upper) that holds that root alone and whose ends are no roots of M,
so that M has the sign of M(lower) on (lower, a) and the other sign on (a, upper). A root of degree 1 that is a root
of M is listed once; one inside the interval of an irrational root of M is no root of M (the interval holds that
root alone), so the interval is shrunk to end at it, on the side where it lies, and then holds no root of degree 1:
its ends are no roots of M, though an end may be the root of a P_j of degree 1.

Exact comparison of a rational r with a root a: if a is known as a rational, directly; otherwise r <= lower or
r >= upper decides at once, and inside the interval the sign of M(r) does: the sign of M(lower) puts r left of a, the
other one right of it, 0 would make r a root (which an irrational a is not).

Rationality of a root (the m / l test): a rational root a/b (lowest terms) of the primitive integer polynomial M has
b dividing the leading coefficient l, so it is m / l for an integer m. For an open interval the integers m with
l * lower < m < l * upper are searched (crossing) for the least one at which the sign of M(m / l) is no longer that
of M(lower) (the sign is that of M(lower) left of the root and the other one right of it); the root is m / l if
M(m / l) = 0, and irrational otherwise, or when no such m exists.

The crossing of such a run of integers is found by exact sign tests alone, each of which is true to the run: a test
at m tells whether m lies before the crossing, so the least m after it is narrowed down whatever chose the m tested.
The choice saves work on wide runs, where a plain bisection would test one integer of thousands of bits per bit of
the answer: powers of two first, while the run's ends differ in their number of bits by more than two (the magnitude
of the crossing), then Newton's iterate of the homogenized polynomial s^n M(y / s) from the last integer tested, with
its floor and the integer next to it tested in turn, and one bisection step in every round that does not halve the
run (so the run shrinks at least by half a round, and Newton's method is left after three such rounds in a row).
Near a simple root Newton's iterates double their correct digits, so a crossing of thousands of bits takes tens of
tests where the bisection took thousands.

The members of the line, from left to right, are cell 0, point 1, cell 1, ..., point r, cell r. Each P_j has one sign
on each member: no root of P_j lies inside a cell. At an irrational point a_k, P_j's sign is 0 when its square-free
part changes sign across the interval of a_k (a part of degree 1 never does: its root is no end's inner point; a part
of higher degree has roots of M alone, so a_k is the only one there and a simple one). Otherwise P_j has no root in
the open interval, and none at a_k, so its sign at a_k is its sign at an end that is no root of its square-free part:
lower, unless lower is the root of a part of degree 1, and then upper (the parts of higher degree vanish at neither
end).

The rational chosen in a cell is the one of least denominator, and among those the one of least absolute value: 0 if
the cell holds 0; otherwise, for a cell right of 0, the first rational of the Stern-Brocot descent that falls inside
(the first node of the tree in an open interval of positive reals has the least denominator and the least numerator
of all rationals there), and for a cell left of 0 the negative of the one chosen in the mirrored cell. The descent
gallops: a run of steps in one direction is found by doubling and bisecting the run's length, with exact comparisons
only, so its cost grows with the logarithm of the rational's size.

integer_cells needs no order of the roots across polynomials, only the floor and the ceiling of each real root
(integer_points). Each nonconstant polynomial's primitive square-free part is computed by Euclid's primitive
pseudo-remainder sequence (kernels.upoly.euclid_gcd of the polynomial and its derivative), and each distinct part is
isolated on its own, so that many atoms of small degree never meet in one polynomial of high degree. A linear part
a + b * x has the root -a / b; a point interval its rational root; an open interval (lower, upper) the root whose
floor is one less than the crossing of the integers m, lower < m < upper, at the sign of the part at lower (scale
1), unless the part vanishes at the crossing, which is then an integer root, its own floor and ceiling.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from fractions import Fraction
from typing import NamedTuple

from .. import upoly as kp
from ...trusted import upoly as tp

__all__ = ["Root", "Line", "cut", "crossing", "integer_points", "side", "simplest", "sign_at_root", "sign_at_value",
           "square_free_parts", "minimal_root"]

_PLAIN = 1 << 32  # A run of at most this many integers is bisected plainly.


class Root(NamedTuple):
    """A real root: its isolating interval (lower, upper) as (numerator, denominator) pairs, equal ends for a root
    that is known as a rational, the sign of M at lower (for an open interval, which holds this root of M alone) and
    the root itself when rational."""
    lower: tuple
    upper: tuple
    lower_sign: int
    value: Fraction | None


class Line(NamedTuple):
    """The master polynomial M ((1,) without a polynomial of degree 2 or more) and the real roots of the polynomials,
    in increasing order."""
    master: tuple
    roots: tuple


def cut(polynomials) -> Line:
    """The Line of a list of integer polynomials (any of them zero or constant)."""
    parts = []
    for polynomial in polynomials:
        if len(polynomial) > 1:
            part = kp.squarefree_part(polynomial)
            if part not in parts:
                parts.append(part)
    values = sorted({Fraction(-part[0], part[1]) for part in parts if len(part) == 2})  # the roots of degree 1
    others = [part for part in parts if len(part) > 2]
    master, roots = (1,), []
    if others:
        product = others[0]
        for part in others[1:]:
            product = tp.mul(product, part)
            tp.check_bits(max(product, key=abs))
        master = kp.squarefree_part(product)
        for lower, upper in kp.isolate(master):
            if lower == upper:
                roots.append(Root(lower, upper, 0, Fraction(*lower)))
                continue
            lower_sign = tp.sign_at(master, *lower)
            root = Root(lower, upper, lower_sign, _rational(master, lower, upper, lower_sign))
            roots.append(_apart(master, root, values))
    merged, index = [], 0
    for value in values:
        where = 1
        while index < len(roots):
            where = side(master, value, roots[index])
            if where <= 0:
                break
            merged.append(roots[index])
            index += 1
        if where != 0:  # not a rational root of M, which is listed once
            merged.append(Root((value.numerator, value.denominator), (value.numerator, value.denominator), 0, value))
    merged.extend(roots[index:])
    return Line(master, tuple(merged))


def _apart(master: tuple, root: Root, values: list) -> Root:
    """The root with its interval shrunk to end at the rationals of the increasing list values that lie inside it
    (none is a root of M: the interval holds this root of M alone), so that it holds none of them."""
    if root.value is not None:
        return root
    first = bisect_right(values, Fraction(*root.lower))
    last = bisect_left(values, Fraction(*root.upper))
    low, high = first, last  # the first value inside that lies right of the root
    while low < high:
        middle = (low + high) // 2
        if side(master, values[middle], root) < 0:
            low = middle + 1
        else:
            high = middle
    if low > first:
        value = values[low - 1]
        root = root._replace(lower=(value.numerator, value.denominator))  # M keeps its sign on (lower, root)
    if low < last:
        value = values[low]
        root = root._replace(upper=(value.numerator, value.denominator))
    return root


def _rational(master: tuple, lower: tuple, upper: tuple, lower_sign: int) -> Fraction | None:
    """The root of master in the open interval (lower, upper) if it is rational, by the m / l test."""
    lead = master[-1]
    first = (lead * lower[0]) // lower[1] + 1  # the least m > l * lower
    last = -((-lead * upper[0]) // upper[1]) - 1  # the greatest m < l * upper
    m = crossing(master, lead, first, last + 1, lower_sign)
    if m <= last and tp.sign_at(master, m, lead) == 0:
        return Fraction(m, lead)
    return None


# ---------------------------------------------------------------------------------------------------------------
# The crossing of a run of integers

def _value(polynomial: tuple, numerator: int, denominator: int) -> int:
    """sum c_i numerator^i denominator^(n - i), n = deg polynomial: denominator^n times the value at the fraction,
    charged as trusted.upoly.sign_at charges the same Horner evaluation."""
    tp.charge(len(polynomial) * tp.evaluation_factor(len(polynomial), numerator, denominator))
    value, power = 0, 1
    for coefficient in reversed(polynomial):
        value = value * numerator + coefficient * power
        power *= denominator
    return value


def crossing(polynomial: tuple, scale: int, low: int, high: int, left_sign: int) -> int:
    """The least integer m, low <= m < high, at which the sign of polynomial(m / scale) is not left_sign, or high when
    there is none; scale > 0. The caller guarantees that the sign is left_sign exactly on an initial run of the
    integers from low to high - 1 (they lie in an isolating interval of a simple root, left_sign the sign left of it),
    so every exact test of one integer m there tells on which side of the crossing m lies (module docstring)."""

    def before(m: int) -> bool:
        return tp.sign_at(polynomial, m, scale) == left_sign

    while high - low > _PLAIN:  # the magnitude: a power of two strictly inside, while the ends' lengths differ by 3
        if low < 0 < high:
            middle = 0
        elif low >= 0 and high.bit_length() - low.bit_length() >= 3:
            middle = 1 << ((low.bit_length() + high.bit_length()) // 2)
        elif high <= 0 and (-low).bit_length() - (-high).bit_length() >= 3:
            middle = -(1 << (((-low).bit_length() + (-high).bit_length()) // 2))
        else:
            break
        if before(middle):
            low = middle + 1
        else:
            high = middle
    if high - low > _PLAIN:
        derivative = tp.derivative(polynomial)
        point, misses = low + (high - low) // 2, 0
        while high - low > 4 and misses < 3:
            width = high - low
            value = _value(polynomial, point, scale)  # scale^n times polynomial(point / scale): the same sign
            slope = _value(derivative, point, scale)  # the derivative of y -> scale^n polynomial(y / scale) at point
            if (value > 0) - (value < 0) == left_sign:
                low = point + 1
            else:
                high = point
            if slope and low < high:
                tp.charge_product(point.bit_length() + slope.bit_length(), slope.bit_length(), 2)
                guess = (point * slope - value) // slope  # the floor of Newton's iterate
                step = abs(guess - point) + 1  # near a simple root, far more than the iterate's error
                point = min(max(guess, low), high - 1)
                if before(point):  # the iterate, then as far again on the other side of it
                    low, mirror = point + 1, point + step
                else:
                    high, mirror = point, point - step
                if low < high:
                    mirror = min(max(mirror, low), high - 1)
                    if before(mirror):
                        low = mirror + 1
                    else:
                        high = mirror
            if low >= high:
                break
            if 2 * (high - low) > width:  # Newton did not halve the run: one bisection step
                misses += 1
                point = low + (high - low) // 2
                if before(point):
                    low = point + 1
                else:
                    high = point
            else:
                misses = 0
            point = min(max(point, low), high - 1) if low < high else low
    while low < high:
        middle = (low + high) // 2
        if before(middle):
            low = middle + 1
        else:
            high = middle
    return low


# ---------------------------------------------------------------------------------------------------------------
# integer_cells: floors and ceilings, polynomial by polynomial

def square_free_parts(polynomials) -> tuple:
    """The primitive square-free part (positive leading coefficient) of each nonconstant polynomial, in order, each
    by Euclid's primitive pseudo-remainder sequence of the polynomial and its derivative."""
    parts = []
    for polynomial in polynomials:
        if len(polynomial) > 1:
            f = tp.primitive(polynomial)
            parts.append(tp.primitive(tp.exact_quotient(f, kp.euclid_gcd(f, tp.derivative(f)))))
    return tuple(parts)


def integer_points(parts) -> tuple[int, ...]:
    """The floors and ceilings of the real roots of the square-free parts (module docstring), increasing."""
    found = set()
    for part in dict.fromkeys(parts):  # each distinct part once, in order
        if len(part) == 2:  # a + b * x, b > 0
            below, rest = divmod(-part[0], part[1])
            found.update((below, below + (rest != 0)))
            continue
        for lower, upper in kp.isolate(part):
            if lower == upper:  # a rational root
                below, rest = divmod(lower[0], lower[1])
                found.update((below, below + (rest != 0)))
                continue
            first = lower[0] // lower[1] + 1  # the least integer > lower
            last = -(-upper[0] // upper[1]) - 1  # the greatest integer < upper
            m = crossing(part, 1, first, last + 1, tp.sign_at(part, *lower))
            if m <= last and tp.sign_at(part, m, 1) == 0:
                found.add(m)
            else:
                found.update((m - 1, m))
    return tuple(sorted(found))


# ---------------------------------------------------------------------------------------------------------------
# real_cells: positions and signs on the line

def side(master: tuple, value: Fraction, root: Root) -> int:
    """-1, 0 or 1 as the rational value lies left of, at or right of the root."""
    if root.value is not None:
        return (value > root.value) - (value < root.value)
    if value <= Fraction(*root.lower):
        return -1
    if value >= Fraction(*root.upper):
        return 1
    sign = tp.sign_at(master, value.numerator, value.denominator)
    if sign == 0:
        return 0
    return -1 if sign == root.lower_sign else 1


def simplest(master: tuple, low: Root | None, high: Root | None) -> Fraction:
    """The rational of least denominator, then of least absolute value, strictly between two consecutive roots (None
    for an infinite end); the module docstring gives the rule."""

    def position(value: Fraction) -> int:  # -1 at or left of the lower end, 1 at or right of the upper end, else 0
        if low is not None and side(master, value, low) <= 0:
            return -1
        if high is not None and side(master, value, high) >= 0:
            return 1
        return 0

    where = position(Fraction(0))
    if where == 0:
        return Fraction(0)
    if where < 0:
        return _descend(position)
    return -_descend(lambda value: -position(-value))


def _descend(position) -> Fraction:
    """The first Stern-Brocot node inside an open interval of positive reals, its ends known through position."""
    a, b, c, d = 0, 1, 1, 0  # the bounds a/b <= lower and c/d >= upper, c/d = 1/0 standing for infinity
    while True:
        mediant = Fraction(a + c, b + d)
        where = position(mediant)
        if where == 0:
            return mediant
        if where < 0:  # the lower bound moves right: a + kc / b + kd stays at or left of the lower end
            k = _gallop(lambda k: position(Fraction(a + k * c, b + k * d)) < 0)
            a, b = a + k * c, b + k * d
        else:  # the upper bound moves left: ka + c / kb + d stays at or right of the upper end
            k = _gallop(lambda k: position(Fraction(k * a + c, k * b + d)) > 0)
            c, d = k * a + c, k * b + d


def _gallop(holds) -> int:
    """The greatest k >= 1 with holds(k), for a predicate true at 1 and true exactly up to some k: doubling, then
    bisection."""
    good = 1
    while holds(2 * good):
        good *= 2
    bad = 2 * good
    while bad - good > 1:
        middle = (good + bad) // 2
        if holds(middle):
            good = middle
        else:
            bad = middle
    return good


def sign_at_value(polynomial: tuple, value: Fraction) -> int:
    """The sign of an integer polynomial at a rational value (0 for the zero polynomial)."""
    if not polynomial:
        return 0
    return tp.sign_at(polynomial, value.numerator, value.denominator)


def sign_at_root(polynomial: tuple, part: tuple, root: Root) -> int:
    """The sign of an integer polynomial at a root of the line; the polynomial is zero, a constant or one of the
    polynomials that cut it (module docstring), and part its primitive square-free part ((1,) for a constant)."""
    if not polynomial:
        return 0
    if len(polynomial) == 1:
        return (polynomial[0] > 0) - (polynomial[0] < 0)
    if root.value is not None:
        return tp.sign_at(polynomial, root.value.numerator, root.value.denominator)
    lower_sign = tp.sign_at(part, *root.lower)
    if lower_sign * tp.sign_at(part, *root.upper) < 0:
        return 0
    return tp.sign_at(polynomial, *(root.lower if lower_sign else root.upper))


def minimal_root(polynomials, root: Root) -> tuple[tuple, int]:
    """(F, i): the irreducible primitive polynomial F (positive leading coefficient) of an irrational root of M and
    the root's index, from 0, among F's real roots in increasing order. F is the irreducible factor, over Z, of the
    square-free part of an atom polynomial of least degree vanishing at the root that changes sign across the root's
    interval; its roots are roots of M, so the interval holds no other one and F's roots left of the root are its
    roots left of lower."""
    candidates = []
    for polynomial in polynomials:
        if len(polynomial) > 1:
            part = kp.squarefree_part(polynomial)
            if sign_at_root(polynomial, part, root) == 0:
                candidates.append(part)
    part = min(candidates, key=len)  # the first of least degree, in the order of the atoms
    for factor, _ in kp.factor_square_free(part):
        if tp.sign_at(factor, *root.lower) * tp.sign_at(factor, *root.upper) < 0:
            return factor, kp.count_open(kp.sturm_chain(factor), None, root.lower)
    raise ArithmeticError("No irreducible factor changes sign across an isolating interval of its root")
