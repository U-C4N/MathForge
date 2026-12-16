"""The classes of the methods over infinite domains, recognized from the claim tree alone, and the polynomials of
their terms.

P(V), the polynomial terms over the names V: an int leaf, a name of V, add, sub, mul, neg, pow(t, e) with e an int
leaf >= 0, and div(t, c) with c a variable-free P term whose value is not zero. Every P term is defined at every point
and its value there is the value of one polynomial of Q[V] (0^0 = 1 agrees with the polynomial x^0 = 1), so a
structural bound of its degree in each name, computed before any polynomial is built, bounds that polynomial's
degree: a leaf 0, its own name 1, add and sub the greater bound, mul the sum, pow(t, e) e times t's bound, neg and div
t's bound. ZP(n) is P({n}) without div: integer coefficients, an integer at every integer.

A sign atom is t rel u with rel in eq ne lt le gt ge and t, u in P; its truth at a point is the sign of t - u there.
A periodic atom, for one integer name n, is divides(c, a), congruent(a, b, c), is_even(a), is_odd(a) (a, b in ZP(n),
c a nonzero int leaf), or t rel u with both sides in PER and a mod on at least one side, PER being the int leaves and
mod(a, c) (a in ZP(n), c a nonzero int leaf) closed under add, sub, mul, neg and pow(., e) with e a leaf >= 0: n
occurs in it only as the first operand of a mod, so its value depends on the residues of n alone, modulo the |c| of
its mods (2 for is_even and is_odd). RC(x) and IC(n) are the quantifier-free formulas of and, or, implies, iff, not,
true and false over sign atoms (V = {x}), and over sign atoms and periodic atoms (V = {n}). A body of either class is
defined at every point, so the closures' left-to-right short circuit gives the plain Boolean value of its atoms.
The sum of the degree bounds of its sign atoms (each atom the greater of its sides' bounds, counted at each
occurrence; periodic atoms not counted) is at most trusted.claims.MAX_CELL_DEGREE, or the body is outside the class.

Everything here is syntactic, plus the exact value of each divisor c (computed by the claim evaluator, which charges
and refuses as it does at any point): a division by a constant that is zero, an exponent that is not an int leaf, a
negative exponent, or any other head puts a term outside P.
"""

from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

from ...areas.logic.claims import ClaimNode, ClaimVariable
from ...limits import current_budget
from ...trusted import upoly as tp
from ...trusted.claims import MAX_CELL_DEGREE
from . import evaluate

__all__ = ["CellBody", "SIGNS", "degree_bounds", "cell_body", "height", "polynomial", "atom_polynomial",
           "constant_value", "max_bits"]

SIGNS = ("eq", "ne", "lt", "le", "gt", "ge")
_CONNECTIVES = ("and", "or", "implies", "iff", "not", "true", "false")
_PERIODIC = ("divides", "congruent", "is_even", "is_odd")
CAP = 1 << 64  # Degree bounds and heights saturate here: a bound this large is refused by every method anyway.
_SPREAD = 7  # bits of the number of terms of a coefficient of a product of polynomials of degree <= 64


def _cap(value: int) -> int:
    return value if value < CAP else CAP


def max_bits() -> int:
    """The integer limit of the active budget (65,536 without one)."""
    budget = current_budget()
    return 65_536 if budget is None else budget.limits.max_integer_bits


class CellBody(NamedTuple):
    """A body of RC(x) or IC(n): the formula, its sign atoms in the order of the text (an atom once per occurrence),
    the moduli |c| of its periodic atoms in the same order, and the sum of the atoms' degree bounds."""
    formula: object
    atoms: tuple
    moduli: tuple
    degree: int


def constant_value(term: object):
    """The exact value (int or Fraction) of a variable-free P term, by the claim evaluator: every power and product is
    charged and refused there as at any point of a claim."""
    function, slots = evaluate.compile_term(term, ())
    return function([0] * slots)


def degree_bounds(term: object, names: tuple) -> tuple | None:
    """The structural degree bounds of a term in each of the names, or None when the term is not in P(names)."""
    names = tuple(names)
    if type(term) is int:
        return (0,) * len(names)
    if type(term) is ClaimVariable:
        if term.name not in names:
            return None
        return tuple(1 if name == term.name else 0 for name in names)
    if type(term) is not ClaimNode:
        return None
    head, parts = term.head, term.parts
    if head in ("add", "sub", "mul"):
        left = degree_bounds(parts[0], names)
        right = None if left is None else degree_bounds(parts[1], names)
        if right is None:
            return None
        if head == "mul":
            return tuple(_cap(a + b) for a, b in zip(left, right))
        return tuple(max(a, b) for a, b in zip(left, right))
    if head == "neg":
        return degree_bounds(parts[0], names)
    if head == "pow":
        base, exponent = parts
        if type(exponent) is not int or exponent < 0:
            return None
        bounds = degree_bounds(base, names)
        if bounds is None:
            return None
        return tuple(_cap(exponent * bound) if bound else 0 for bound in bounds)
    if head == "div":
        bounds = degree_bounds(parts[0], names)
        if bounds is None or degree_bounds(parts[1], ()) is None:
            return None
        if constant_value(parts[1]) == 0:  # sound: the divisor is constant, so it is zero at every point or none
            return None
        return bounds
    return None


def height(term: object, variable_bits: int, spread: int = 0) -> int:
    """An upper bound of the bits of every integer that the evaluation of a P term computes (numerators and
    denominators alike) when each variable is an integer of at most variable_bits bits: a leaf its own bits, a sum
    or difference a + b + 1 (a/b + c/d = (ad + cb)/bd), a product a + b (+ spread, the bits of the number of terms
    of a coefficient, when the values are polynomials), a power e times its base's, a quotient by a constant the sum.
    The same bound holds for the numerators and the common denominator of the term's polynomial when variable_bits
    is 1 and spread is _SPREAD. Saturates at CAP. The term is trusted to be in P."""
    if type(term) is int:
        return abs(term).bit_length()
    if type(term) is ClaimVariable:
        return variable_bits
    head, parts = term.head, term.parts
    if head == "neg":
        return height(parts[0], variable_bits, spread)
    if head == "pow":
        if parts[1] == 0:
            return 1
        return _cap(parts[1] * height(parts[0], variable_bits, spread))
    left = height(parts[0], variable_bits, spread)
    right = height(parts[1], variable_bits, spread)
    if head == "mul":
        return _cap(left + right + spread)
    if head == "div":
        return _cap(left + right)
    return _cap(left + right + 1)


def _sign_atom(node: object, names: tuple) -> int | None:
    """The degree bound of a sign atom over the names (the greater of its sides' bounds), or None."""
    if type(node) is not ClaimNode or node.head not in SIGNS:
        return None
    left = degree_bounds(node.parts[0], names)
    right = None if left is None else degree_bounds(node.parts[1], names)
    if right is None:
        return None
    return max(left + right)


def _zp(term: object, name: str) -> bool:
    """Whether a term is in ZP(name): P({name}) without div."""
    pending = [term]
    while pending:
        node = pending.pop()
        if type(node) is int:
            continue
        if type(node) is ClaimVariable:
            if node.name != name:
                return False
            continue
        if type(node) is not ClaimNode or node.head not in ("add", "sub", "mul", "neg", "pow"):
            return False
        if node.head == "pow":
            if type(node.parts[1]) is not int or node.parts[1] < 0:
                return False
            pending.append(node.parts[0])
        else:
            pending.extend(node.parts)
    return True


def _modulus(c: object) -> int | None:
    return abs(c) if type(c) is int and c != 0 else None


def _per(term: object, name: str, moduli: list) -> bool:
    """Whether a term is in PER(name), appending the moduli of its mods in the order of the text."""
    if type(term) is int:
        return True
    if type(term) is not ClaimNode:
        return False
    head, parts = term.head, term.parts
    if head == "mod":
        modulus = _modulus(parts[1])
        if modulus is None or not _zp(parts[0], name):
            return False
        moduli.append(modulus)
        return True
    if head in ("add", "sub", "mul"):
        return _per(parts[0], name, moduli) and _per(parts[1], name, moduli)
    if head == "neg":
        return _per(parts[0], name, moduli)
    if head == "pow":
        return type(parts[1]) is int and parts[1] >= 0 and _per(parts[0], name, moduli)
    return False


def _has_mod(term: object) -> bool:
    pending = [term]
    while pending:
        node = pending.pop()
        if type(node) is ClaimNode:
            if node.head == "mod":
                return True
            pending.extend(node.parts)
    return False


def _periodic(node: object, name: str, moduli: list) -> bool:
    """Whether a predicate is a periodic atom of name, appending its moduli."""
    head, parts = node.head, node.parts
    if head == "divides":
        modulus = _modulus(parts[0])
        if modulus is None or not _zp(parts[1], name):
            return False
        moduli.append(modulus)
        return True
    if head == "congruent":
        modulus = _modulus(parts[2])
        if modulus is None or not (_zp(parts[0], name) and _zp(parts[1], name)):
            return False
        moduli.append(modulus)
        return True
    if head in ("is_even", "is_odd"):
        if not _zp(parts[0], name):
            return False
        moduli.append(2)
        return True
    if head in SIGNS and (_has_mod(parts[0]) or _has_mod(parts[1])):
        found: list = []
        if _per(parts[0], name, found) and _per(parts[1], name, found):
            moduli.extend(found)
            return True
    return False


def cell_body(body: object, name: str, *, integer: bool) -> CellBody | str:
    """The CellBody of a body of IC(name) (integer) or RC(name), or the reason, as text, that it is in neither.
    The walk visits the formula from left to right, so the atoms and moduli keep the order of the text."""
    atoms, moduli, degree = [], [], 0
    pending = [body]
    while pending:
        node = pending.pop()
        if type(node) is not ClaimNode:
            return "its body is no formula of atoms"
        head = node.head
        if head in _CONNECTIVES:
            pending.extend(reversed(node.parts))
            continue
        if integer and head in _PERIODIC + SIGNS and _periodic(node, name, moduli):
            continue
        bound = _sign_atom(node, (name,))
        if bound is None:
            kind = "a sign or periodic atom" if integer else "a sign atom"
            return f"{_text(node)} is not {kind} of polynomial terms in {name}"
        degree = _cap(degree + bound)
        if degree > MAX_CELL_DEGREE:
            return f"the degree bounds of its sign atoms add up to more than {MAX_CELL_DEGREE}"
        atoms.append(node)
    return CellBody(body, tuple(atoms), tuple(moduli), degree)


def _text(node: object) -> str:
    from ...claims import _body_text  # The printer of claim text, on this path only.
    text = _body_text(node)
    return text if len(text) <= 60 else text[:57] + "..."


# ---------------------------------------------------------------------------------------------------------------
# Polynomials of P terms in one name, over Q: (numerators, denominator), the numerators the integer coefficients
# lowest degree first without trailing zeros (() is zero), the denominator > 0, the pair in lowest terms.

def _reduce(numerators: tuple, denominator: int) -> tuple:
    if not numerators:
        return (), 1
    divisor = tp.content(numerators + (denominator,))
    if divisor != 1:
        tp.charge(len(numerators))
        numerators = tuple([value // divisor for value in numerators])
        denominator //= divisor
    return numerators, denominator


def polynomial(term: object, name: str) -> tuple:
    """The polynomial of a P({name}) term as (numerators, denominator). The caller has bounded its degree and its
    height (height(term, 1, _SPREAD)), so nothing here grows past them; every operation is charged by
    mathforge.trusted.upoly, a constant subterm by the claim evaluator."""
    if type(term) is int:
        return ((term,) if term else ()), 1
    if type(term) is ClaimVariable:
        return (0, 1), 1
    if degree_bounds(term, ()) is not None:  # variable-free: its value, computed as at any point
        value = Fraction(constant_value(term))
        return _reduce(((value.numerator,) if value else ()), value.denominator)
    head, parts = term.head, term.parts
    if head == "neg":
        numerators, denominator = polynomial(parts[0], name)
        return tp.neg(numerators), denominator
    if head == "pow":
        exponent = parts[1]
        result = ((1,), 1)
        if exponent == 0:
            return result
        base = polynomial(parts[0], name)
        while True:  # binary powering, the bits of the exponent from the lowest
            if exponent & 1:
                result = _product(result, base)
            exponent >>= 1
            if not exponent:
                return result
            base = _product(base, base)
    if head == "div":
        numerators, denominator = polynomial(parts[0], name)
        value = Fraction(constant_value(parts[1]))
        numerators = tp.scale(numerators, value.denominator)
        denominator *= value.numerator
        if denominator < 0:
            numerators, denominator = tp.neg(numerators), -denominator
        return _reduce(numerators, denominator)
    left, right = polynomial(parts[0], name), polynomial(parts[1], name)
    if head == "mul":
        return _product(left, right)
    first, second = tp.scale(left[0], right[1]), tp.scale(right[0], left[1])
    numerators = tp.add(first, second) if head == "add" else tp.sub(first, second)
    return _reduce(numerators, left[1] * right[1])


def _product(left: tuple, right: tuple) -> tuple:
    return _reduce(tp.mul(left[0], right[0]), left[1] * right[1])


def atom_polynomial(atom: object, name: str) -> tuple:
    """The integer polynomial c * (t - u) of a sign atom t rel u, c > 0 the denominator over the positive content:
    the sign of t - u at every point, so the atom's truth is read from it. () when t - u is the zero polynomial."""
    left, right = polynomial(atom.parts[0], name), polynomial(atom.parts[1], name)
    numerators = tp.sub(tp.scale(left[0], right[1]), tp.scale(right[0], left[1]))
    if not numerators:
        return ()
    divisor = tp.content(numerators)  # positive, so the sign is kept (trusted.upoly.primitive would flip it)
    if divisor != 1:
        numerators = tuple([value // divisor for value in numerators])
    return numerators
