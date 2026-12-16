"""Closures for the formulas and terms of a claim: the producer's evaluator of the logic family.

compile_formula and compile_term walk a claim tree once and build one closure per node. A closure takes env, the list
of the values of the bound variables, and reads a variable from the slot of its binder: the number of binders around
that binder, so that the binders of a head block take the slots 0, 1, ... in order and an inner quantifier the next
free one. Siblings share a slot, as they are never live together. The closures are fixed functions of this module,
parametrized by the tree: no source text is generated, compiled or executed, so claim text never runs.

Values. A term's value is exact: an int whenever it is an integer, a reduced fractions.Fraction with a denominator
above 1 otherwise, never a float. Every operation that leaves the ints makes its result canonical again (_exact),
so that 4/2 is the int 2 and the heads that take integers see an int exactly when the value is an integer. A
formula's value is a bool.

Semantics, as the docstring of mathforge.claims states them. Operands are evaluated from left to right, all of them
before their node applies; and, or and implies skip the right side when the left decides, not and iff evaluate
both; an inner forall or exists tries low, low + 1, ..., high and stops at the first point that decides it. Where a
term has no value (a division by zero, a non-integer exponent, zero to a negative power, a non-integer operand of a
head that takes integers, a negative factorial or binomial), the closure raises Undefined, which carries the reason,
the node and the values of the variables in scope there: no closure ever returns a value for an undefined term, so
an undefined term never becomes a verdict. is_prime of an integer at or above trusted.primes.DETERMINISTIC_BELOW is
defined but not decided here: it raises Unsupported.

Charges. Every charge comes from mathforge.trusted.claims and is taken before the work that it pays for: an inner
quantifier charges its whole range, charge_points(size, body_cost(body_nodes(body))), before its loop starts, even
when a point ends the loop early; a product of ints charge_product, an operation with a non-integer operand (or a
quotient) charge_rational, a division with remainder charge_division, gcd and lcm charge_gcd and charge_lcm, a power
charge_power (for the numerator and the denominator of a fractional base), factorial and binomial their own charges,
and is_prime charge_is_prime. Those of products, powers, factorials and binomials refuse a result that a lower bound
already puts above max_integer_bits, before it is computed, so 2^(2^40) or factorial(10^7) never runs; check_size
checks every computed product, power, factorial, binomial, lcm and fraction afterwards. A power of 0, 1 or -1 is
computed from the exponent's parity, never by the builtin power, as charge_power requires. is_square, for which the
table has no charge of its own, is charged as the division and the product of isqrt: charge_division(bits, half) and
charge_product(half, half), half the bits of the root. Sums, differences, negations, absolute values, minima and
maxima of ints are covered by body_cost: none grows an integer by more than a bit.

Guards. The walk validates every node it reads (its type, head, arity and sort, the literals, the binders and the
scope of every variable) and raises InvalidInput for anything else, so a claim forged around Claim's own checks is
refused as well. It counts the nodes and the depth of the claim as Claim does and stops at MAX_NODES and MAX_DEPTH,
so the walk never recurses deeper than MAX_DEPTH frames, the closures never nest deeper, and a tree whose subtrees
are shared many times stops after MAX_NODES nodes.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from math import comb, factorial, gcd, isqrt, lcm
import operator
from operator import itemgetter
from typing import NamedTuple

from ...areas.logic.claims import RESERVED, ClaimBinder, ClaimNode, ClaimVariable
from ...errors import InvalidInput
from ...trusted.claims import (
    DOMAINS, HEADS, MAX_BINDERS, MAX_DEPTH, MAX_DIGITS, MAX_NODES, QUANTIFIERS, body_cost, body_nodes,
    charge_binomial, charge_division, charge_factorial, charge_gcd, charge_is_prime, charge_lcm, charge_points,
    charge_power, charge_product, charge_rational, check_size)
from ...trusted.primes import DETERMINISTIC_BELOW, is_prime

__all__ = ["Body", "Undefined", "Unsupported", "compile_formula", "compile_term", "check_binder", "assignment_text"]

_LITERAL = 10 ** MAX_DIGITS  # An int literal of a claim has at most MAX_DIGITS digits: |n| < 10**MAX_DIGITS.


def assignment_text(point: tuple[tuple[str, int], ...]) -> str:
    """n = 0, or a = 1, b = 2: the values of the variables of a point, in the order of their binders."""
    return ", ".join(f"{name} = {value}" for name, value in point)


def _node_text(node: object) -> str:
    from ...claims import _body_text  # The printer of claim text, on the failure path only.
    return _body_text(node)


class Undefined(Exception):
    """A term without a value: the reason, the node whose term it is and the point, ((name, value), ...) of the
    variables in scope there. The engine turns it into InvalidInput; it is never a verdict."""

    def __init__(self, reason: str, node: object, point: tuple[tuple[str, int], ...]):
        super().__init__(reason)
        self.reason, self.node, self.point = reason, node, point

    def message(self) -> str:
        """undefined at n = 0: division by zero in n / n; "undefined: ..." for a claim without variables."""
        where = "undefined at " + assignment_text(self.point) if self.point else "undefined"
        return f"{where}: {self.reason} in {_node_text(self.node)}"


class Unsupported(Exception):
    """A defined term that this evaluator does not decide: is_prime of an integer of at least DETERMINISTIC_BELOW,
    where the strong tests of trusted.primes prove nothing. The engine leaves the claim without a conclusion."""

    def __init__(self, reason: str, node: object, point: tuple[tuple[str, int], ...]):
        super().__init__(reason)
        self.reason, self.node, self.point = reason, node, point

    def message(self) -> str:
        where = " at " + assignment_text(self.point) if self.point else ""
        return f"not decided{where}: {self.reason} in {_node_text(self.node)}"


class Body(NamedTuple):
    """A compiled formula: function(env) -> bool, the number of slots that env needs, and the first binder over N,
    Z, Q or R inside it in the order of the text (None when every binder ranges over integers), whose quantifier
    compiles to a closure that is never to be called."""
    function: Callable[[list], bool]
    slots: int
    outside: ClaimBinder | None


def compile_formula(formula: object, names: tuple[str, ...] = (), *, depth: int = 1, nodes: int = 0) -> Body:
    """The closures of a formula whose free variables are the given names, read from the slots 0, 1, ... of env.

    depth is the depth of the formula in its claim (1 for the body, k + 1 below a head block of k binders) and nodes
    the nodes of the claim around it (2 per binder of a head block), so that the guards count as Claim does."""
    compiler = _Compiler(len(names), nodes)
    scope = tuple((name, slot) for slot, name in enumerate(names))
    function = compiler.formula(formula, scope, depth)
    return Body(function, compiler.slots, compiler.outside)


def compile_term(term: object, names: tuple[str, ...] = ()) -> tuple[Callable[[list], object], int]:
    """(function, slots): the closures of a term whose free variables are the given names, and the size of env."""
    compiler = _Compiler(len(names), 0)
    scope = tuple((name, slot) for slot, name in enumerate(names))
    return compiler.term(term, scope, 1), compiler.slots


def _point(scope: tuple[tuple[str, int], ...], env: list) -> tuple[tuple[str, int], ...]:
    return tuple((name, env[slot]) for name, slot in scope)


def _bits(value) -> int:
    """The longest of an exact value's integers, in bits: what charge_rational takes."""
    if type(value) is int:
        return value.bit_length()
    return max(value.numerator.bit_length(), value.denominator.bit_length())


def _exact(value: Fraction):
    """A Fraction result made canonical: both of its integers checked against max_integer_bits, and the int itself
    when its denominator is 1. Fraction keeps every result reduced, with the sign in the numerator."""
    numerator, denominator = value.numerator, value.denominator
    check_size(numerator)
    check_size(denominator)
    return numerator if denominator == 1 else value


def _int_power(base: int, exponent: int) -> int:
    """base ** exponent for an exponent >= 0, charged and bounded before it is computed; a base of 0, 1 or -1 by the
    exponent's parity (0^0 = 1)."""
    charge_power(base.bit_length(), exponent)
    if -1 <= base <= 1:
        if exponent == 0 or base == 1:
            return 1
        if base == 0:
            return 0
        return -1 if exponent & 1 else 1
    result = base ** exponent
    check_size(result)
    return result


def _power(base, exponent: int):
    """base ** exponent for an exact base and an int exponent, base != 0 when exponent < 0: (1/base)^(-exponent)."""
    magnitude = -exponent if exponent < 0 else exponent
    if type(base) is int:
        if exponent >= 0 or -1 <= base <= 1:
            value = _int_power(base, magnitude)
            # 1 / value for a negative exponent: value is 1 or -1 here, its own reciprocal.
            return value
        charge_power(base.bit_length(), magnitude)
        return _exact(Fraction(base) ** exponent)
    charge_power(base.numerator.bit_length(), magnitude)
    charge_power(base.denominator.bit_length(), magnitude)
    # The denominator, at least 2, bounds the exponent: a numerator of 1 or -1 then costs little in **.
    return _exact(base ** exponent)


# Builders of term closures: (node, operand closures, scope) -> closure. A closure that raises Undefined names its
# node and the values of the variables in scope.

def _constant(value: int):
    def constant(env):
        return value
    return constant


def _add(node, operands, scope):
    left, right = operands

    def add(env):
        a = left(env)
        b = right(env)
        if type(a) is int and type(b) is int:
            return a + b
        charge_rational(_bits(a), _bits(b))
        return _exact(a + b)
    return add


def _sub(node, operands, scope):
    left, right = operands

    def sub(env):
        a = left(env)
        b = right(env)
        if type(a) is int and type(b) is int:
            return a - b
        charge_rational(_bits(a), _bits(b))
        return _exact(a - b)
    return sub


def _mul(node, operands, scope):
    left, right = operands

    def mul(env):
        a = left(env)
        b = right(env)
        if type(a) is int and type(b) is int:
            charge_product(a.bit_length(), b.bit_length())
            product = a * b
            check_size(product)
            return product
        charge_rational(_bits(a), _bits(b))
        return _exact(a * b)
    return mul


def _div(node, operands, scope):
    left, right = operands

    def div(env):
        a = left(env)
        b = right(env)
        if b == 0:
            raise Undefined("division by zero", node, _point(scope, env))
        charge_rational(_bits(a), _bits(b))
        return _exact(Fraction(a, b))
    return div


def _neg(node, operands, scope):
    (operand,) = operands

    def neg(env):
        return -operand(env)
    return neg


def _abs(node, operands, scope):
    (operand,) = operands

    def absolute(env):
        return abs(operand(env))
    return absolute


def _extremum(smaller: bool):
    def build(node, operands, scope):
        def extremum(env):
            values = [operand(env) for operand in operands]
            best = values[0]
            for value in values[1:]:
                if type(best) is not int or type(value) is not int:
                    charge_rational(_bits(best), _bits(value))
                if (value < best) if smaller else (value > best):
                    best = value
            return best
        return extremum
    return build


def _pow(node, operands, scope):
    base, exponent = operands

    def power(env):
        a = base(env)
        e = exponent(env)
        if type(e) is not int:
            raise Undefined("a non-integer exponent", node, _point(scope, env))
        if e < 0 and a == 0:
            raise Undefined("zero to a negative power", node, _point(scope, env))
        return _power(a, e)
    return power


def _floordiv(node, operands, scope):
    left, right = operands

    def floordiv(env):
        a = left(env)
        b = right(env)
        if type(a) is not int or type(b) is not int:
            raise Undefined("a non-integer operand", node, _point(scope, env))
        if b == 0:
            raise Undefined("division by zero", node, _point(scope, env))
        charge_division(a.bit_length(), b.bit_length())
        return a // b  # floor(a / b), as Python's ints divide
    return floordiv


def _mod(node, operands, scope):
    left, right = operands

    def mod(env):
        a = left(env)
        b = right(env)
        if type(a) is not int or type(b) is not int:
            raise Undefined("a non-integer operand", node, _point(scope, env))
        if b == 0:
            raise Undefined("division by zero", node, _point(scope, env))
        charge_division(a.bit_length(), b.bit_length())
        return a % b  # a - b*floor(a / b): the remainder takes the divisor's sign, as Python's ints do
    return mod


def _floor(node, operands, scope):
    (operand,) = operands

    def floor(env):
        a = operand(env)
        if type(a) is int:
            return a
        charge_division(a.numerator.bit_length(), a.denominator.bit_length())
        return a.numerator // a.denominator  # the denominator is positive
    return floor


def _ceil(node, operands, scope):
    (operand,) = operands

    def ceil(env):
        a = operand(env)
        if type(a) is int:
            return a
        charge_division(a.numerator.bit_length(), a.denominator.bit_length())
        return -(-a.numerator // a.denominator)
    return ceil


def _integers(values, node, scope, env, what="a non-integer argument"):
    for value in values:
        if type(value) is not int:
            raise Undefined(what, node, _point(scope, env))


def _gcd(node, operands, scope):
    def greatest(env):
        values = [operand(env) for operand in operands]
        _integers(values, node, scope, env)
        result = abs(values[0])
        for value in values[1:]:
            charge_gcd(max(result.bit_length(), value.bit_length()))
            result = gcd(result, value)  # >= 0, and gcd(0, 0) = 0
        return result
    return greatest


def _lcm(node, operands, scope):
    def least(env):
        values = [operand(env) for operand in operands]
        _integers(values, node, scope, env)
        result = abs(values[0])
        for value in values[1:]:
            charge_lcm(result.bit_length(), value.bit_length())
            result = lcm(result, value)  # >= 0, and 0 when an argument is 0
            check_size(result)
        return result
    return least


def _factorial(node, operands, scope):
    (operand,) = operands

    def factorial_(env):
        n = operand(env)
        if type(n) is not int:
            raise Undefined("a non-integer argument", node, _point(scope, env))
        if n < 0:
            raise Undefined("a negative argument", node, _point(scope, env))
        charge_factorial(n)
        result = factorial(n)
        check_size(result)
        return result
    return factorial_


def _binomial(node, operands, scope):
    top, bottom = operands

    def binomial(env):
        n = top(env)
        k = bottom(env)
        if type(n) is not int or type(k) is not int:
            raise Undefined("a non-integer argument", node, _point(scope, env))
        if n < 0:
            raise Undefined("a negative first argument", node, _point(scope, env))
        charge_binomial(n, k)
        if k < 0 or k > n:
            return 0
        result = comb(n, k)
        check_size(result)
        return result
    return binomial


_TERMS = {"add": _add, "sub": _sub, "mul": _mul, "div": _div, "neg": _neg, "abs": _abs, "min": _extremum(True),
          "max": _extremum(False), "pow": _pow, "floordiv": _floordiv, "mod": _mod, "floor": _floor, "ceil": _ceil,
          "gcd": _gcd, "lcm": _lcm, "factorial": _factorial, "binomial": _binomial}


# Builders of predicate closures: (node, operand closures, scope) -> closure returning a bool.

def _comparison(test):
    def build(node, operands, scope):
        left, right = operands

        def compare(env):
            a = left(env)
            b = right(env)
            if type(a) is not int or type(b) is not int:
                charge_rational(_bits(a), _bits(b))
            return test(a, b)  # exact: an int and a Fraction compare by cross-multiplication
        return compare
    return build


def _divides(node, operands, scope):
    left, right = operands

    def divides(env):
        a = left(env)
        b = right(env)
        if type(a) is not int or type(b) is not int:
            raise Undefined("a non-integer operand", node, _point(scope, env))
        if a == 0:
            return b == 0  # b = k*0 for some k only when b = 0
        charge_division(b.bit_length(), a.bit_length())
        return b % a == 0
    return divides


def _congruent(node, operands, scope):
    def congruent(env):
        values = [operand(env) for operand in operands]
        _integers(values, node, scope, env)
        a, b, m = values
        difference = a - b
        if m == 0:
            return difference == 0
        charge_division(difference.bit_length(), m.bit_length())
        return difference % m == 0
    return congruent


def _is_even(node, operands, scope):
    (operand,) = operands

    def is_even(env):
        n = operand(env)
        if type(n) is not int:
            raise Undefined("a non-integer argument", node, _point(scope, env))
        return (n & 1) == 0
    return is_even


def _is_odd(node, operands, scope):
    (operand,) = operands

    def is_odd(env):
        n = operand(env)
        if type(n) is not int:
            raise Undefined("a non-integer argument", node, _point(scope, env))
        return (n & 1) == 1
    return is_odd


def _is_prime(node, operands, scope):
    (operand,) = operands

    def is_prime_(env):
        n = operand(env)
        if type(n) is not int:
            raise Undefined("a non-integer argument", node, _point(scope, env))
        if n < 2:
            return False
        if n >= DETERMINISTIC_BELOW:
            raise Unsupported(f"is_prime of an integer of {n.bit_length()} bits, at least {DETERMINISTIC_BELOW}, the "
                              "bound below which its test is deterministic", node, _point(scope, env))
        charge_is_prime(n)
        return is_prime(n)
    return is_prime_


def _is_square(node, operands, scope):
    (operand,) = operands

    def is_square(env):
        n = operand(env)
        if type(n) is not int:
            raise Undefined("a non-integer argument", node, _point(scope, env))
        if n < 0:
            return False
        bits = n.bit_length()
        half = (bits + 1) >> 1
        charge_division(bits, half)
        charge_product(half, half)
        root = isqrt(n)
        return root * root == n
    return is_square


def _is_integer(node, operands, scope):
    (operand,) = operands

    def is_integer(env):
        return type(operand(env)) is int  # an integral value is always an int here
    return is_integer


_PREDICATES = {"eq": _comparison(operator.eq), "ne": _comparison(operator.ne), "lt": _comparison(operator.lt),
               "le": _comparison(operator.le), "gt": _comparison(operator.gt), "ge": _comparison(operator.ge),
               "divides": _divides, "congruent": _congruent, "is_even": _is_even, "is_odd": _is_odd,
               "is_prime": _is_prime, "is_square": _is_square, "is_integer": _is_integer}


# Builders of connective closures: (operand closures) -> closure returning a bool.

def _not(operands):
    (operand,) = operands

    def negation(env):
        return not operand(env)
    return negation


def _and(operands):
    left, right = operands

    def conjunction(env):
        return left(env) and right(env)  # the right side only when the left is true
    return conjunction


def _or(operands):
    left, right = operands

    def disjunction(env):
        return left(env) or right(env)  # the right side only when the left is false
    return disjunction


def _implies(operands):
    left, right = operands

    def implication(env):
        return (not left(env)) or right(env)  # the right side only when the left is true
    return implication


def _iff(operands):
    left, right = operands

    def equivalence(env):
        a = left(env)
        b = right(env)  # both sides, always
        return a == b
    return equivalence


def _true(operands):
    def true(env):
        return True
    return true


def _false(operands):
    def false(env):
        return False
    return false


_CONNECTIVES = {"not": _not, "and": _and, "or": _or, "implies": _implies, "iff": _iff, "true": _true, "false": _false}


def _forall(slot: int, low: int, high: int, cost: int, body):
    size = high - low + 1 if high >= low else 0
    stop = high + 1

    def forall(env):
        charge_points(size, cost)  # the whole range, before the loop
        for value in range(low, stop):
            env[slot] = value
            if not body(env):
                return False
        return True
    return forall


def _exists(slot: int, low: int, high: int, cost: int, body):
    size = high - low + 1 if high >= low else 0
    stop = high + 1

    def exists(env):
        charge_points(size, cost)  # the whole range, before the loop
        for value in range(low, stop):
            env[slot] = value
            if body(env):
                return True
        return False
    return exists


def _never(env):
    raise AssertionError("A claim over N, Z, Q or R is not evaluated")


def check_binder(binder: object, quantifier: str) -> ClaimBinder:
    """The binder of a quantifier node, its fields checked: InvalidInput for any other shape."""
    if type(binder) is not ClaimBinder or binder.quantifier != quantifier:
        raise InvalidInput(f"A claim node {quantifier} has a ClaimBinder of the quantifier {quantifier} first")
    name, domain = binder.name, binder.domain
    if type(name) is not str or not name.isidentifier() or not name.isascii() or name in RESERVED \
            or name.startswith("_"):
        raise InvalidInput("The name of a claim binder is an ASCII identifier, no keyword or function name")
    if type(domain) is not str or domain not in DOMAINS:
        raise InvalidInput("A claim binder's domain is \"range\", \"N\", \"Z\", \"Q\" or \"R\"")
    if domain == "range":
        for end in (binder.low, binder.high):
            if type(end) is not int or not -_LITERAL < end < _LITERAL:
                raise InvalidInput(f"The ends of a range binder are exact ints of at most {MAX_DIGITS} digits")
    elif binder.low is not None or binder.high is not None:
        raise InvalidInput(f"A claim binder over {domain} has no bounds")
    return binder


class _Compiler:
    """One walk of a claim tree. slots counts the env slots that the closures use, outside keeps the first binder
    over N, Z, Q or R. Recursion is bounded by the depth guard, never by Python's recursion limit."""

    def __init__(self, slots: int, nodes: int):
        self.slots = slots
        self.nodes = nodes
        self.binders = slots
        self.outside: ClaimBinder | None = None

    def visit(self, depth: int) -> None:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise InvalidInput(f"A claim has at most {MAX_NODES} nodes")
        if depth > MAX_DEPTH:
            raise InvalidInput(f"A claim has a depth of at most {MAX_DEPTH}")

    @staticmethod
    def entry(part: object, sorts: tuple[str, ...], what: str):
        """The HEADS entry of a node that builds one of the given sorts, its arity checked."""
        if type(part) is not ClaimNode:
            raise InvalidInput(f"A claim {what} is a ClaimNode here, not a {type(part).__name__}")
        head, parts = part.head, part.parts
        entry = HEADS.get(head) if type(head) is str else None
        if entry is None or type(parts) is not tuple:
            raise InvalidInput("A claim node has a head of the claim language and a tuple of parts")
        kind, least, most = entry
        if kind not in sorts:
            raise InvalidInput(f"A claim {what} has no head {head}")
        if len(parts) < least or (most is not None and len(parts) > most):
            raise InvalidInput(f"A claim node {head} has the wrong number of parts: {len(parts)}")
        return kind

    def term(self, part: object, scope: tuple[tuple[str, int], ...], depth: int):
        self.visit(depth)
        kind = type(part)
        if kind is int:
            if not -_LITERAL < part < _LITERAL:
                raise InvalidInput(f"An int literal of a claim has at most {MAX_DIGITS} digits")
            return _constant(part)
        if kind is ClaimVariable:
            for name, slot in scope:
                if name == part.name:
                    return itemgetter(slot)
            raise InvalidInput(f"The variable {part.name!r} of a claim is bound by no binder around it")
        self.entry(part, ("term",), "term")
        operands = [self.term(child, scope, depth + 1) for child in part.parts]
        return _TERMS[part.head](part, operands, scope)

    def formula(self, part: object, scope: tuple[tuple[str, int], ...], depth: int):
        self.visit(depth)
        kind = self.entry(part, ("predicate", "connective", "quantifier"), "formula")
        head = part.head
        if kind == "predicate":
            operands = [self.term(child, scope, depth + 1) for child in part.parts]
            return _PREDICATES[head](part, operands, scope)
        if kind == "connective":
            return _CONNECTIVES[head]([self.formula(child, scope, depth + 1) for child in part.parts])
        binder, body = part.parts
        check_binder(binder, head)
        self.visit(depth + 1)  # the binder, a leaf of its quantifier
        self.binders += 1
        if self.binders > MAX_BINDERS:
            raise InvalidInput(f"A claim has at most {MAX_BINDERS} binders")
        if any(name == binder.name for name, _ in scope):
            raise InvalidInput(f"A claim binder of {binder.name} lies inside another binder of {binder.name}")
        slot = len(scope)
        self.slots = max(self.slots, slot + 1)
        if binder.domain != "range" and self.outside is None:
            self.outside = binder
        function = self.formula(body, scope + ((binder.name, slot),), depth + 1)
        if binder.domain != "range":
            return _never
        cost = body_cost(body_nodes(body))
        build = _forall if head == "forall" else _exists
        return build(slot, binder.low, binder.high, cost, function)


assert set(_TERMS) | set(_PREDICATES) | set(_CONNECTIVES) | set(QUANTIFIERS) == set(HEADS)
