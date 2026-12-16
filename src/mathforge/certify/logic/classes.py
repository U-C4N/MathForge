"""The classes of claim bodies that the logic checker decides over infinite domains, recognized on the checker's own
tree (interpret.read_claim) and never taken from a verdict or its evidence, and the polynomials of their atoms.

Classes (syntactic; a tree that fits none of them is refused, interpret.Refused, and the checker answers False):

- P(V), a polynomial term over the head variables V: an int literal; a variable of V; add, sub, mul, neg of P
  terms; pow(t, e) with t in P and e an int literal >= 0; div(t, c) with t in P and c a P term without variables
  whose value, computed by the checker's interpreter, is not zero. No other head. Such a term is defined at every
  point, and its value there is the value of its polynomial in Q[V]: the interpreter takes 0^0 to be 1, as the
  polynomial x^0 = 1 does, and divides only by a nonzero constant. A division by a constant of value zero, a
  division by a term with a variable, a negative exponent and an exponent that is no literal are outside P.
- ZP(n): a P({n}) term without div; it has integer coefficients, so its value at an integer is an integer and its
  values at n and n + c are congruent modulo c.
- A sign atom: t rel u with rel one of eq ne lt le gt ge and t, u in P. Its truth at a point is that of the sign of
  A = t - u there.
- A periodic atom, for one integer variable n: divides(c, a), congruent(a, b, c), is_even(a), is_odd(a) with a, b in
  ZP(n) and c a nonzero int literal; or t rel u with t and u in PER and a mod in at least one of them. PER: an int
  literal, mod(a, c) with a in ZP(n) and c a nonzero int literal, and add, sub, mul, neg and pow(., e), e an int
  literal >= 0, of PER terms; n occurs only in the first operand of a mod. The moduli of the atom are its |c|, and 2
  for is_even and is_odd.
- RC(x): a formula of and, or, implies, iff, not, true and false over sign atoms in the one variable x. IC(n): the
  same over sign atoms and periodic atoms in the one variable n. A body of either class is defined at every point,
  and the interpreter's short-circuit evaluation gives there the plain Boolean value of its atoms.
- The degree limit: the structural degree bounds of the sign atoms of an RC or IC body, one for each occurrence,
  add up to at most trusted.claims.MAX_CELL_DEGREE (64); a body beyond it is outside both classes. Periodic atoms do
  not count.

Structural degree bound, in each variable: a literal 0; the variable 1 in its own name and 0 in the others; add and
sub the greater of their operands'; mul the sum; pow(t, e) e times t's; neg and div t's. It bounds the degree of the
polynomial from above (by induction on the term), and it is computed without building any polynomial, so that
x^(10^6) is measured, not expanded. Bounds saturate at CAP = 2^64: a bound beyond it is beyond every limit that uses
it (64 here, and a grid that no budget pays for in polynomial_identity).

Polynomials. sign_polynomial(t, u) builds A = t - u over Q as a pair (integer coefficients, positive denominator)
with trusted.upoly's charged arithmetic, and returns the integer coefficients divided by their positive content: a
positive multiple of A, so with the sign of A at every point (the sign-preserving integer form; trusted.upoly's
primitive, which makes the leading coefficient positive, would reverse the sign of a polynomial whose leading
coefficient is negative). A subterm whose structural bound is 0 has a constant polynomial, since the bound is at
least the degree: its value is computed by the interpreter at the point 0, which is the constant, and an exponent of
0 makes the constant 1 without looking at its base. Every other subterm of a sign atom has a bound of at most the
atom's, hence at most 64, so every power built here has an exponent of at most 64; an integer of a polynomial longer
than max_integer_bits raises ResourceLimitError, as the library refuses every such integer.

This module walks trees by recursion: interpret.read_claim bounds their depth by trusted.claims.MAX_DEPTH (32).
"""

from __future__ import annotations

from math import gcd

from mathforge.certify.logic.interpret import Refused, term
from mathforge.limits import ResourceLimitError, current_budget
from mathforge.trusted import upoly as tp
from mathforge.trusted.claims import MAX_CELL_DEGREE

CAP = 1 << 64  # Structural degree bounds saturate here.
RELATIONS = ("eq", "ne", "lt", "le", "gt", "ge")
CONNECTIVES = ("and", "or", "implies", "iff")
_DEFAULT_BITS = 65_536


def _limit() -> int:
    budget = current_budget()
    return _DEFAULT_BITS if budget is None else budget.limits.max_integer_bits


def has_variable(tree: object) -> bool:
    """Whether a term tree holds a variable."""
    if type(tree) is int:
        return False
    if tree[0] == "var":
        return True
    for part in tree[1:]:
        if has_variable(part):
            return True
    return False


def bounds(tree: object, count: int, env: list, divisions: bool = True) -> tuple[int, ...]:
    """The structural degree bounds, in the head variables of slots 0 .. count - 1, of a term of the class P over
    them (of ZP when divisions is False); Refused for any other term. A divisor is required to be variable-free and
    of class P, and its value is computed by the interpreter in env (it reads no variable) and required to be
    nonzero."""
    if type(tree) is int:
        return (0,) * count
    head = tree[0]
    if head == "var":
        slot = tree[1]
        if slot >= count:
            raise Refused("A polynomial term names only the variables of the head block")
        return tuple([1 if index == slot else 0 for index in range(count)])
    if head in ("add", "sub"):
        left, right = bounds(tree[1], count, env, divisions), bounds(tree[2], count, env, divisions)
        return tuple([max(a, b) for a, b in zip(left, right)])
    if head == "mul":
        left, right = bounds(tree[1], count, env, divisions), bounds(tree[2], count, env, divisions)
        return tuple([min(CAP, a + b) for a, b in zip(left, right)])
    if head == "neg":
        return bounds(tree[1], count, env, divisions)
    if head == "pow":
        exponent = tree[2]
        if type(exponent) is not int or exponent < 0:
            raise Refused("A power of a polynomial term has an int literal exponent >= 0")
        return tuple([min(CAP, exponent * bound) for bound in bounds(tree[1], count, env, divisions)])
    if head == "div" and divisions:
        numerator = bounds(tree[1], count, env, divisions)
        divisor = tree[2]
        if has_variable(divisor):
            raise Refused("A polynomial term divides only by a constant")
        bounds(divisor, count, env, divisions)
        if term(divisor, env) == 0:  # An int 0; a non-integer value is a tuple, never 0.
            raise Refused("A polynomial term divides only by a nonzero constant")
        return numerator
    raise Refused("A polynomial term is built from literals, the variables, + - * and powers and constant divisions")


def _periodic_term(tree: object, env: list, moduli: list) -> bool:
    """Whether a term of the class PER in the variable of slot 0 holds a mod; its moduli |c| are appended to moduli.
    Refused for a term outside PER."""
    if type(tree) is int:
        return False
    head = tree[0]
    if head == "mod":
        bounds(tree[1], 1, env, False)
        _modulus(tree[2], moduli)
        return True
    if head in ("add", "sub", "mul"):
        left = _periodic_term(tree[1], env, moduli)
        return _periodic_term(tree[2], env, moduli) or left
    if head == "neg":
        return _periodic_term(tree[1], env, moduli)
    if head == "pow":
        if type(tree[2]) is not int or tree[2] < 0:
            raise Refused("A periodic term has powers with an int literal exponent >= 0")
        return _periodic_term(tree[1], env, moduli)
    raise Refused("A periodic term is built from literals and remainders a % c by + - * and powers")


def _modulus(tree: object, moduli: list) -> None:
    if type(tree) is not int or tree == 0:
        raise Refused("A modulus is a nonzero int literal")
    moduli.append(abs(tree))


def _has_mod(tree: object) -> bool:
    if type(tree) is int:
        return False
    if tree[0] == "mod":
        return True
    for part in tree[1:]:
        if _has_mod(part):
            return True
    return False


def cells_formula(tree: object, integer: bool, env: list) -> tuple[object, list, int, list]:
    """(formula, atoms, degree, moduli) of a body of the class RC (integer False) or IC (integer True) in the
    variable of slot 0; Refused for any other body.

    formula is the body with each atom replaced by ("atom", index): connectives keep their heads, ("true",) and
    ("false",) stay. atoms lists the sign atoms as (relation, t, u), one entry per occurrence, and the periodic atoms
    as None (their truth comes from the interpreter, never from a sign). degree is the sum of the structural degree
    bounds of the sign atoms, at most MAX_CELL_DEGREE. moduli lists the moduli of the periodic atoms."""
    atoms: list = []
    moduli: list = []
    formula = _formula(tree, integer, env, atoms, moduli)
    degree = 0
    for atom in atoms:
        if atom is not None:
            degree += atom[3]
            if degree > MAX_CELL_DEGREE:
                raise Refused(f"The sign atoms of a body have structural degrees of at most {MAX_CELL_DEGREE}")
    return formula, [None if atom is None else atom[:3] for atom in atoms], degree, moduli


def _formula(tree: object, integer: bool, env: list, atoms: list, moduli: list) -> object:
    head = tree[0]
    if head in ("true", "false"):
        return (head,)
    if head == "not":
        return ("not", _formula(tree[1], integer, env, atoms, moduli))
    if head in CONNECTIVES:
        return (head, _formula(tree[1], integer, env, atoms, moduli), _formula(tree[2], integer, env, atoms, moduli))
    if head in RELATIONS:
        if integer and (_has_mod(tree[1]) or _has_mod(tree[2])):
            _periodic_term(tree[1], env, moduli)
            _periodic_term(tree[2], env, moduli)
            atoms.append(None)
        else:
            left, right = bounds(tree[1], 1, env), bounds(tree[2], 1, env)
            atoms.append((head, tree[1], tree[2], max(left[0], right[0])))
        return ("atom", len(atoms) - 1)
    if integer and head == "divides":
        _modulus(tree[1], moduli)
        bounds(tree[2], 1, env, False)
    elif integer and head == "congruent":
        bounds(tree[1], 1, env, False)
        bounds(tree[2], 1, env, False)
        _modulus(tree[3], moduli)
    elif integer and head in ("is_even", "is_odd"):
        bounds(tree[1], 1, env, False)
        moduli.append(2)
    else:
        raise Refused("A body of the class is built from sign atoms, periodic atoms and connectives")
    atoms.append(None)
    return ("atom", len(atoms) - 1)


def truth(formula: object, values: list) -> bool:
    """The truth of a compiled formula of cells_formula when atom i has the truth values[i]: the plain Boolean value,
    which is the interpreter's value of a body whose atoms are all defined."""
    head = formula[0]
    if head == "atom":
        return values[formula[1]]
    if head == "true":
        return True
    if head == "false":
        return False
    if head == "not":
        return not truth(formula[1], values)
    left, right = truth(formula[1], values), truth(formula[2], values)
    if head == "and":
        return left and right
    if head == "or":
        return left or right
    if head == "implies":
        return not left or right
    return left == right  # iff


def holds(relation: str, sign: int) -> bool:
    """Whether a number of the given sign (-1, 0 or 1) satisfies number relation 0."""
    if relation == "eq":
        return sign == 0
    if relation == "ne":
        return sign != 0
    if relation == "lt":
        return sign < 0
    if relation == "le":
        return sign <= 0
    if relation == "gt":
        return sign > 0
    return sign >= 0  # ge


def period(moduli: list, cap: int) -> int:
    """The least common multiple of the moduli (1 for none), or cap + 1 as soon as it exceeds cap: a period beyond the
    cap is beyond any count of points that the budget pays for, so its exact value is never needed. Not charged, like
    reading the claim: there is one modulus per mod, divides, congruent, is_even or is_odd node (at most MAX_NODES),
    and each step is a gcd of a number of at most cap + 1 with a literal of the claim."""
    result = 1
    for modulus in moduli:
        divisor = gcd(result, modulus)
        result = result // divisor * modulus
        if result > cap:
            return cap + 1
    return result


# ---------------------------------------------------------------------------------------------------------------
# Polynomials of sign atoms

def sign_polynomial(left: object, right: object, env: list) -> tuple[int, ...]:
    """The sign-preserving integer form of A = left - right, both P terms in the variable of slot 0 of a sign atom
    within the degree limit: a positive multiple of A with integer coefficients, lowest degree first, () for zero.
    env is the interpreter's environment, whose slot 0 this sets to 0 (module docstring)."""
    env[0] = 0
    bound, value = _build(("sub", left, right), env)
    if not bound:
        value = _constant(term(("sub", left, right), env))
    coefficients = value[0]
    if not coefficients:
        return ()
    tp.charge_gcd(tp.max_bits(coefficients), len(coefficients))
    content = gcd(*coefficients)  # Positive: dividing by it keeps every sign.
    return tuple([coefficient // content for coefficient in coefficients])


def _build(tree: object, env: list) -> tuple[int, object]:
    """(bound, polynomial) of a P term: its structural bound in the variable and, when the bound is positive, its
    polynomial (coefficients, denominator); None in place of the polynomial of a constant (bound 0), which a caller
    that needs it computes with the interpreter."""
    if type(tree) is int:
        return 0, None
    head = tree[0]
    if head == "var":
        return 1, ((0, 1), 1)
    if head == "pow":
        exponent = tree[2]
        if exponent == 0:
            return 0, None  # The constant 1, whatever the base.
        bound, base = _build(tree[1], env)
        if not bound:
            return 0, None
        if exponent > MAX_CELL_DEGREE:  # Its bound would pass the atom's, which the degree limit bounds.
            raise Refused("A power beyond the degree limit")
        return bound * exponent, _power(base, exponent)
    if head == "neg":
        bound, value = _build(tree[1], env)
        return (bound, (tp.neg(value[0]), value[1])) if bound else (0, None)
    if head == "div":
        bound, value = _build(tree[1], env)
        if not bound:
            return 0, None
        return bound, _quotient(value, term(tree[2], env))
    left_bound, left = _build(tree[1], env)
    right_bound, right = _build(tree[2], env)
    bound = left_bound + right_bound if head == "mul" else max(left_bound, right_bound)
    if not bound:
        return 0, None
    if not left_bound:
        left = _constant(term(tree[1], env))
    if not right_bound:
        right = _constant(term(tree[2], env))
    if head == "mul":
        return bound, _product(left, right)
    return bound, _sum(left, right, head == "sub")


def _constant(value: object) -> tuple[tuple[int, ...], int]:
    """The polynomial of an interpreter value: an int, or (numerator, denominator) with denominator >= 2."""
    if type(value) is int:
        return ((value,) if value else ()), 1
    return (value[0],), value[1]


def _reduced(coefficients: tuple[int, ...], denominator: int) -> tuple[tuple[int, ...], int]:
    """coefficients / denominator with the common factor of all of them and the denominator divided out; the integers
    within max_integer_bits."""
    limit = _limit()
    if tp.max_bits(coefficients) > limit or denominator.bit_length() > limit:
        raise ResourceLimitError("Computation limit exceeded: integer bits")
    if denominator == 1 or not coefficients:
        return coefficients, (1 if not coefficients else denominator)
    tp.charge_gcd(max(tp.max_bits(coefficients), denominator.bit_length()), len(coefficients))
    divisor = gcd(denominator, *coefficients)
    if divisor == 1:
        return coefficients, denominator
    return tuple([coefficient // divisor for coefficient in coefficients]), denominator // divisor


def _sum(left: tuple, right: tuple, subtract: bool) -> tuple[tuple[int, ...], int]:
    (a, b), (c, d) = left, right
    if not c:  # Adding or subtracting zero: the other operand, already in lowest terms.
        return left
    if not a:
        return (tp.neg(c), d) if subtract else right
    if b != d:
        tp.charge_product(b.bit_length(), d.bit_length())
        a, c, b = tp.scale(a, d), tp.scale(c, b), b * d
    return _reduced(tp.sub(a, c) if subtract else tp.add(a, c), b)


def _product(left: tuple, right: tuple) -> tuple[tuple[int, ...], int]:
    (a, b), (c, d) = left, right
    tp.charge_product(b.bit_length(), d.bit_length())
    return _reduced(tp.mul(a, c), b * d)


def _power(base: tuple, exponent: int) -> tuple[tuple[int, ...], int]:
    """base ** exponent for 1 <= exponent <= MAX_CELL_DEGREE. A monomial c x^k / b becomes c^e x^(ke) / b^e at once:
    in lowest terms, as c / b is (every polynomial _build returns is), and refused before it is formed when its
    coefficient or denominator would pass max_integer_bits (|c|^e has at least (bits(c) - 1) e + 1 bits). Any other
    polynomial is raised by repeated squaring, each product charged and reduced by _product."""
    coefficients, denominator = base
    if exponent == 1:
        return base
    if not coefficients:  # A term such as x - x, of a positive bound and the value zero.
        return (), 1
    if not any(coefficients[:-1]):
        lead = coefficients[-1]
        bits = max(abs(lead).bit_length(), denominator.bit_length())
        if (bits - 1) * exponent + 1 > _limit():
            raise ResourceLimitError("Computation limit exceeded: integer bits")
        tp.charge_power(bits, exponent)
        tp.charge(exponent * (len(coefficients) - 1) + 1)
        shifted = (0,) * (exponent * (len(coefficients) - 1)) + (lead ** exponent,)
        return _reduced(shifted, denominator ** exponent)
    result, square = None, base
    while True:
        if exponent & 1:
            result = square if result is None else _product(result, square)
        exponent >>= 1
        if not exponent:
            return result
        square = _product(square, square)


def _quotient(value: tuple, divisor: object) -> tuple[tuple[int, ...], int]:
    """value / divisor for a nonzero interpreter value divisor."""
    coefficients, denominator = value
    numerator, below = (divisor, 1) if type(divisor) is int else divisor
    if numerator < 0:
        numerator, below = -numerator, -below
    tp.charge_product(denominator.bit_length(), numerator.bit_length())
    return _reduced(tp.scale(coefficients, below), denominator * numerator)
