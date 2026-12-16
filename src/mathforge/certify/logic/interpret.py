"""The claim interpreter of the logic checker: it reads the records of a claim as plain data into a tree of tuples,
validating the whole tree again, and evaluates that tree by walking it, with the semantics of the claim language
implemented here on its own (the docstring of mathforge.claims states them; the producer implements them apart).

Reading (read_claim). The records of mathforge.areas.logic.claims are recognized by the module and qualified name of
their class (RECORDS), never by importing them, and their fields are read from the instance's own __dict__, so that
no method of a record runs and a field that a record forged without __init__ lacks is missing rather than a class
default. The walk is iterative: it carries each part's depth, the names bound around it and whether a formula or a
term belongs there, and it stops at the first node beyond trusted.claims.MAX_NODES (every use of a shared subtree
counts) or deeper than MAX_DEPTH, so that a cycle, a tree of any depth or a subtree shared 2^41 times is refused after
at most MAX_NODES steps. It refuses (Refused) every shape that a valid claim does not have: a head outside
trusted.claims.HEADS or of the wrong arity, a term where a formula belongs or the reverse, a literal that is not an
exact int below 10^1024 in size (a bool, a float, a str, an int subclass or a Rational is none), neg of a literal, a
variable that no binder around it binds, a binder of another quantifier than its node, of a name that a binder around
it binds already or that is no ASCII identifier, more than MAX_BINDERS binders, a part of another class, a list where
a tuple belongs. A binder over N, Z, Q or R (the closure of free names over R included) is read only in the head
block, the run of quantifiers at the top of the claim that carry the quantifier of the first, and only when the
caller asks for it (head=True): every binder below the head block, and every binder at all by default, is a finite
range, which evaluate walks point by point. A binder over N, Z, Q or R holds neither low nor high (both None in the
record); a range binder holds exact int bounds. The tree it returns is lossless, so that two claims are the same
claim exactly when their trees are equal; reading costs at most MAX_NODES steps and is not charged.

    tree     an int literal; ("var", slot, name) for a variable, slot being the number of binders around its binder;
             (head, part, ...) for a term, a predicate or a connective; (head, (name, low, high, slot, domain), body,
             cost) for a quantifier, low and high None unless domain is "range", cost = trusted.claims.body_cost of
             its body's nodes counted as body_nodes counts them.

Values. A term is an exact rational: an int, or a tuple (numerator, denominator) in lowest terms with a denominator of
at least 2. A formula is a bool. Where the semantics leave a term undefined, evaluation raises Stop("undefined");
is_prime of an integer from trusted.primes.DETERMINISTIC_BELOW on raises Stop("unsupported"): no verdict can rest on
either. Every operand of a term or a predicate is evaluated, left to right, before the operation; and, or and implies
evaluate their right operand only when the left one does not decide; a quantifier over lo..hi tries lo, lo + 1, ...,
hi in turn and stops at the first body that decides it (false for forall, true for exists): exactly the order of the
semantics, so that evaluate reaches an undefined term exactly when the claim is undefined. The recursion of evaluate
follows the tree, whose depth read_claim bounds by MAX_DEPTH: at most two frames per level.

    add sub mul div neg abs min max    exact; div undefined by zero
    pow(a, e)                          e an integer; a^e for e >= 0 (0^0 = 1), (1/a)^-e for e < 0 and a != 0
    floordiv mod                       floor(a / b) and a - b floor(a / b) for integers, b != 0
    floor ceil                         to an integer
    gcd lcm                            of integers, >= 0; gcd(0, 0) = 0, lcm with a zero argument 0
    factorial(n) binomial(n, k)        n an integer >= 0; binomial 0 for k < 0 or k > n
    eq ne lt le gt ge                  exact comparison
    divides(a, b) congruent(a, b, m)   b = k a for an integer k; m divides a - b; integers only
    is_prime is_even is_odd is_square  integers only; is_prime false below 2; is_square false below 0
    is_integer                         whether a rational is an integer

Charges (mathforge.trusted.claims, before the work it pays for, under the active budget): a head block costs
charge_points(count, cost) per block of BLOCK points before the block (points); an inner quantifier
charge_points(size of its range, cost of its body) before its loop, though the loop may stop early; a closed formula
body_cost of its nodes, once (by its caller). A product of two ints is charge_product before it and check_size after
it; a sum, difference, product, quotient or comparison with an operand whose denominator is not 1 charge_rational
before it and check_size of the reduced numerator and denominator after it (a quotient of two ints is reduced and
checked, not charged); a power of an int base charge_power(bits of the base, |e|) before it and check_size after it,
of a rational base the same for its numerator and its denominator, a base of 0, 1 or -1 nothing (its power comes from
the parity of e); floordiv and mod charge_division, and so do divides and congruent by a nonzero divisor and floor and
ceil of a rational that is no integer; a gcd and an lcm charge_gcd and charge_lcm for each pair that they fold, left
to right; factorial and binomial charge_factorial and charge_binomial before and check_size after (binomial nothing
when k < 0 or k > n); is_prime charge_is_prime from 2 on. is_even, is_odd, is_square and is_integer are covered by
body_cost alone, and sums, negations, absolute values, minima and maxima of ints are not checked, as the cost model
says. charge_power, charge_product, charge_factorial and
charge_binomial refuse a result whose size, by a lower bound, exceeds max_integer_bits: 2^(2^40), factorial(10^7) and
binomial(10^6, 5 * 10^5) raise ResourceLimitError before any work.
"""

from __future__ import annotations

from math import comb, factorial, gcd, isqrt
import re

from mathforge.limits import computation
from mathforge.trusted.claims import (BLOCK, DOMAINS, HEADS, MAX_BINDERS, MAX_DEPTH, MAX_DIGITS, MAX_NODES,
                                      body_cost, charge_binomial, charge_division, charge_factorial, charge_gcd,
                                      charge_is_prime, charge_lcm, charge_points, charge_power, charge_product,
                                      charge_rational, check_size)
from mathforge.trusted.primes import DETERMINISTIC_BELOW, is_prime

MODULE = "mathforge.areas.logic.claims"  # The records' module: read by name, never imported.
RECORDS = {name: (MODULE, name) for name in ("Claim", "ClaimNode", "ClaimVariable", "ClaimBinder")}
_CLAIM, _NODE, _VARIABLE, _BINDER = (RECORDS[name] for name in ("Claim", "ClaimNode", "ClaimVariable", "ClaimBinder"))
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_LITERAL = 10 ** MAX_DIGITS  # An int literal and a range bound lie strictly between -_LITERAL and _LITERAL.
_MISSING = object()  # A field that a record made without __init__ lacks.
_BUILD = object()  # Marks a node of read_claim's walk whose parts are read.


class Refused(Exception):
    """The records are not a valid claim that this checker reads, or a verdict lies outside what its method decides:
    the checker answers False."""


class Stop(Exception):
    """Evaluation stops: reason "undefined" at an undefined term, "unsupported" at an is_prime that is not decided."""

    def __init__(self, reason: str, what: str):
        super().__init__(f"{reason}: {what}")
        self.reason = reason


def record_class(value: object) -> tuple[str, str]:
    """(module, qualified name) of the value's class, by which a record is recognized."""
    kind = type(value)
    return kind.__module__, kind.__qualname__


def field(record: object, name: str) -> object:
    """A field of a record read as data from its own __dict__; _MISSING when it holds none. getattr would answer the
    class default of a field that a record forged with object.__new__ left unset (ClaimBinder's low and high)."""
    try:
        fields = vars(record)
    except TypeError:
        return _MISSING
    if type(fields) is not dict:
        return _MISSING
    return fields.get(name, _MISSING)


# ---------------------------------------------------------------------------------------------------------------
# Reading

def read_claim(claim: object, head: bool = False) -> tuple[object, int]:
    """(tree, nodes) of a Claim record: the tree of its body (module docstring) and the body's node count as
    trusted.claims.body_nodes counts it. Refused for every shape that is not a valid claim whose binders are finite
    ranges, but for binders over N, Z, Q or R in the head block when head is True.

    The head block is tracked along the walk: the root, when it is a quantifier, opens it, and the body of a
    quantifier of the block continues it exactly when that body is a quantifier of the same kind. Every other part
    lies outside the block, so an infinite binder there is refused whatever head says."""
    if record_class(claim) != _CLAIM:
        raise Refused("A Claim record is required")
    nodes = binders = 0
    results: list[tuple[object, int]] = []  # (tree, body_nodes count) of the parts read so far
    # (record, depth, names bound around it, formula?, block): block is "*" for the root of a head block that the
    # caller admits, the quantifier of the block for the body of one of its quantifiers, "" elsewhere.
    stack: list[tuple] = [(field(claim, "body"), 1, (), True, "*" if head is True else "")]
    while stack:
        item = stack.pop()
        if item[0] is _BUILD:
            _, head, size, binder = item
            parts = results[len(results) - size:]
            del results[len(results) - size:]
            if binder is None:
                results.append(((head,) + tuple([tree for tree, _ in parts]),
                                1 + sum([count for _, count in parts])))
            else:
                body, count = parts[0]
                results.append(((head, binder, body, body_cost(count)), 1))
            continue
        record, depth, scope, formula, block = item
        nodes += 1
        if nodes > MAX_NODES:
            raise Refused(f"A claim has at most {MAX_NODES} nodes")
        if depth > MAX_DEPTH:
            raise Refused(f"A claim has a depth of at most {MAX_DEPTH}")
        if type(record) is int:
            if formula or not -_LITERAL < record < _LITERAL:
                raise Refused("An int literal is a term of at most 1,024 digits")
            results.append((record, 1))
            continue
        kind = record_class(record)
        if kind == _VARIABLE:
            name = field(record, "name")
            if formula or type(name) is not str or name not in scope:
                raise Refused("A variable is a term, bound by a binder around it")
            results.append((("var", scope.index(name), name), 1))
            continue
        if kind != _NODE:
            raise Refused("A claim holds ClaimNode, ClaimVariable and int parts")
        head, parts = field(record, "head"), field(record, "parts")
        if type(head) is not str or type(parts) is not tuple:
            raise Refused("A claim node has a str head and a tuple of parts")
        entry = HEADS.get(head)
        if entry is None:
            raise Refused("A claim node has a head of the claim language")
        sort, least, most = entry
        if len(parts) < least or (most is not None and len(parts) > most) or nodes + len(parts) > MAX_NODES:
            raise Refused(f"A claim node {head} has the parts of its arity, within the node limit")
        if (sort == "term") == formula:
            raise Refused("A term stands where a term belongs, a formula where a formula belongs")
        if sort == "quantifier":
            in_block = block == "*" or block == head
            binder = _binder(parts[0], head, scope, in_block)
            nodes += 1
            binders += 1
            if binders > MAX_BINDERS or nodes > MAX_NODES:
                raise Refused(f"A claim has at most {MAX_BINDERS} binders and {MAX_NODES} nodes")
            stack.append((_BUILD, head, 1, binder))
            stack.append((parts[1], depth + 1, scope + (binder[0],), True, head if in_block else ""))
            continue
        if head == "neg" and type(parts[0]) is int:
            raise Refused("neg of an int literal is not canonical")
        stack.append((_BUILD, head, len(parts), None))
        formulas = sort == "connective"
        for part in reversed(parts):
            stack.append((part, depth + 1, scope, formulas, ""))
    if len(results) != 1:
        raise Refused("A claim has one body")
    return results[0]


def _binder(record: object, quantifier: str, scope: tuple[str, ...], infinite: bool) -> tuple:
    """(name, low, high, slot, domain) of a binder of the given quantifier inside the binders of scope: a range
    binder, or, when infinite is True, a binder over N, Z, Q or R, whose low and high are None. The fields are read
    from the record's own __dict__, so a forged binder that lacks low or high is refused rather than given the class
    default, and one over N, Z, Q or R that holds a bound is refused too: the tree keeps no bound for it."""
    if record_class(record) != _BINDER:
        raise Refused("A quantifier's first part is a ClaimBinder")
    own, name, domain = field(record, "quantifier"), field(record, "name"), field(record, "domain")
    low, high = field(record, "low"), field(record, "high")
    if type(own) is not str or own != quantifier:
        raise Refused("A binder carries the quantifier of its node")
    if type(name) is not str or _NAME.fullmatch(name) is None or name in scope:
        raise Refused("A binder binds an ASCII identifier that no binder around it binds")
    if type(domain) is not str or domain not in DOMAINS:
        raise Refused("A binder's domain is a range, N, Z, Q or R")
    if domain != "range":
        if not infinite:
            raise Refused("A binder over N, Z, Q or R is decided in the head block only")
        if low is not None or high is not None:
            raise Refused("A binder over N, Z, Q or R has no bounds")
        return name, None, None, len(scope), domain
    if type(low) is not int or type(high) is not int or max(abs(low), abs(high)) >= _LITERAL:
        raise Refused("A range binder has exact int bounds of at most 1,024 digits")
    return name, low, high, len(scope), domain


def head_block(tree: object, nodes: int) -> tuple[str | None, tuple, object, int]:
    """(quantifier, binders, body, cost) of a claim's tree: the run of binders at its top that carry the quantifier of
    the first, the formula below them and the cost of one evaluation of it. (None, (), tree, cost of the whole
    formula) when the claim has no quantifier at its top."""
    quantifier = tree[0]
    if quantifier not in ("forall", "exists"):
        return None, (), tree, body_cost(nodes)
    binders = []
    body, cost = tree, 0
    while body[0] == quantifier:
        binders.append(body[1])
        body, cost = body[2], body[3]
    return quantifier, tuple(binders), body, cost


def total_points(binders: tuple) -> int:
    """The number of points of a head block of range binders: the product of its range sizes, 0 when a range is
    empty."""
    total = 1
    for _, low, high, _, _ in binders:
        total *= max(0, high - low + 1)
    return total


def points(binders: tuple, cost: int, total: int, count: int, env: list):
    """Set env to the first count of the total points of a head block in lexicographic order, the last binder turning
    fastest, and yield the index of each; before the first point of each block of BLOCK points, charge
    charge_points(min(BLOCK, total - index), cost). The head binders occupy the slots 0, 1, ... of env."""
    if count <= 0:
        return
    lows = [binder[1] for binder in binders]
    highs = [binder[2] for binder in binders]
    last = len(binders) - 1
    env[:len(lows)] = lows
    index = 0
    while True:
        if index % BLOCK == 0:
            charge_points(min(BLOCK, total - index), cost)
        yield index
        index += 1
        if index == count:
            return
        slot = last
        while env[slot] == highs[slot]:
            env[slot] = lows[slot]
            slot -= 1
        env[slot] += 1


def truth(claim: object) -> bool | str | None:
    """The value of a claim over finite ranges by this interpreter, under the active budget (a new one without):
    True, False, "undefined" or "unsupported"; None for records that read_claim refuses. A head block is decided as
    check_claim decides it, point by point in lexicographic order with the charges of points, up to the first point
    that decides it; a closed formula is charged its cost once."""
    with computation():
        try:
            tree, nodes = read_claim(claim)
        except Refused:
            return None
        quantifier, binders, body, cost = head_block(tree, nodes)
        env: list = [None] * MAX_BINDERS
        try:
            if quantifier is None:
                charge_points(1, cost)
                return evaluate(tree, env)
            decisive = quantifier == "exists"  # The body's value that decides the block: true for exists.
            total = total_points(binders)
            for _ in points(binders, cost, total, total, env):
                if evaluate(body, env) == decisive:
                    return decisive
            return not decisive
        except Stop as stop:
            return stop.reason


# ---------------------------------------------------------------------------------------------------------------
# Evaluation

def evaluate(tree: object, env: list) -> bool:
    """The truth value of a formula tree with the variables' values in env (by slot); Stop where it is undefined or
    not decided."""
    return _FORMULAS[tree[0]](tree, env)


def term(tree: object, env: list) -> object:
    """The value of a term tree with the variables' values in env (by slot): an int, or a tuple (numerator,
    denominator) in lowest terms with a denominator of at least 2; Stop where it is undefined."""
    return _term(tree, env)


def _term(tree: object, env: list) -> object:
    if type(tree) is int:
        return tree
    head = tree[0]
    if head == "var":
        return env[tree[1]]
    return _TERMS[head](tree, env)


def _operands(tree: object, env: list) -> list:
    return [_term(part, env) for part in tree[1:]]


def _integers(values: list, what: str) -> None:
    for value in values:
        if type(value) is not int:
            raise Stop("undefined", f"{what} of a number that is no integer")


def _bits(value: object) -> int:
    if type(value) is int:
        return value.bit_length()
    return max(value[0].bit_length(), value[1].bit_length())


def _fraction(value: object) -> tuple[int, int]:
    return (value, 1) if type(value) is int else value


def _reduced(numerator: int, denominator: int) -> object:
    """numerator / denominator (denominator > 0) in lowest terms, each part within max_integer_bits."""
    divisor = gcd(numerator, denominator)
    if divisor != 1:
        numerator //= divisor
        denominator //= divisor
    check_size(numerator)
    check_size(denominator)
    return numerator if denominator == 1 else (numerator, denominator)


def _sum(left: object, right: object, sign: int) -> object:
    if type(left) is int and type(right) is int:
        return left + sign * right
    charge_rational(_bits(left), _bits(right))
    (a, b), (c, d) = _fraction(left), _fraction(right)
    return _reduced(a * d + sign * c * b, b * d)


def _product(left: object, right: object) -> object:
    if type(left) is int and type(right) is int:
        charge_product(left.bit_length(), right.bit_length())
        value = left * right
        check_size(value)
        return value
    charge_rational(_bits(left), _bits(right))
    (a, b), (c, d) = _fraction(left), _fraction(right)
    return _reduced(a * c, b * d)


def _quotient(left: object, right: object) -> object:
    if right == 0:
        raise Stop("undefined", "division by zero")
    if type(left) is int and type(right) is int:
        return _reduced(-left, -right) if right < 0 else _reduced(left, right)
    charge_rational(_bits(left), _bits(right))
    (a, b), (c, d) = _fraction(left), _fraction(right)
    numerator, denominator = a * d, b * c
    if denominator < 0:
        numerator, denominator = -numerator, -denominator
    return _reduced(numerator, denominator)


def _compare(left: object, right: object) -> int:
    """-1, 0 or 1 as left is below, equal to or above right."""
    if type(left) is not int or type(right) is not int:
        charge_rational(_bits(left), _bits(right))
        (a, b), (c, d) = _fraction(left), _fraction(right)
        left, right = a * d, c * b  # b, d > 0
    return (left > right) - (left < right)


def _int_power(base: int, exponent: int) -> int:
    """base ** exponent for an exponent >= 0; a base of 0, 1 or -1 by the exponent's parity, without the builtin
    power, any other charged by charge_power first (which refuses a result beyond max_integer_bits)."""
    if -1 <= base <= 1:
        if base == 0:
            return 1 if exponent == 0 else 0
        return -1 if base == -1 and exponent % 2 else 1
    charge_power(base.bit_length(), exponent)
    value = base ** exponent
    check_size(value)
    return value


def _add(tree, env):
    return _sum(_term(tree[1], env), _term(tree[2], env), 1)


def _sub(tree, env):
    return _sum(_term(tree[1], env), _term(tree[2], env), -1)


def _mul(tree, env):
    return _product(_term(tree[1], env), _term(tree[2], env))


def _div(tree, env):
    return _quotient(_term(tree[1], env), _term(tree[2], env))


def _neg(tree, env):
    value = _term(tree[1], env)
    return -value if type(value) is int else (-value[0], value[1])


def _abs(tree, env):
    value = _term(tree[1], env)
    return abs(value) if type(value) is int else (abs(value[0]), value[1])


def _min(tree, env):
    values = _operands(tree, env)
    best = values[0]
    for value in values[1:]:
        if _compare(value, best) < 0:
            best = value
    return best


def _max(tree, env):
    values = _operands(tree, env)
    best = values[0]
    for value in values[1:]:
        if _compare(value, best) > 0:
            best = value
    return best


def _pow(tree, env):
    base, exponent = _term(tree[1], env), _term(tree[2], env)
    if type(exponent) is not int:
        raise Stop("undefined", "a power whose exponent is no integer")
    if type(base) is int:
        if exponent >= 0:
            return _int_power(base, exponent)
        if base == 0:
            raise Stop("undefined", "zero to a negative power")
        value = _int_power(base, -exponent)
        if value in (1, -1):
            return value
        return (1, value) if value > 0 else (-1, -value)
    numerator, denominator = base
    if exponent < 0:
        numerator, denominator, exponent = denominator, numerator, -exponent
    top, bottom = _int_power(numerator, exponent), _int_power(denominator, exponent)  # Coprime, as the base's are.
    if bottom < 0:
        top, bottom = -top, -bottom
    return top if bottom == 1 else (top, bottom)


def _floordiv(tree, env):
    values = _operands(tree, env)
    _integers(values, "floor division")
    dividend, divisor = values
    if divisor == 0:
        raise Stop("undefined", "floor division by zero")
    charge_division(dividend.bit_length(), divisor.bit_length())
    return dividend // divisor


def _mod(tree, env):
    values = _operands(tree, env)
    _integers(values, "remainder")
    dividend, divisor = values
    if divisor == 0:
        raise Stop("undefined", "remainder modulo zero")
    charge_division(dividend.bit_length(), divisor.bit_length())
    return dividend % divisor  # Python's remainder takes the divisor's sign, as the semantics say.


def _floor(tree, env):
    value = _term(tree[1], env)
    if type(value) is int:
        return value
    numerator, denominator = value
    charge_division(numerator.bit_length(), denominator.bit_length())
    return numerator // denominator


def _ceil(tree, env):
    value = _term(tree[1], env)
    if type(value) is int:
        return value
    numerator, denominator = value
    charge_division(numerator.bit_length(), denominator.bit_length())
    return -(-numerator // denominator)


def _gcd(tree, env):
    values = _operands(tree, env)
    _integers(values, "gcd")
    result = abs(values[0])
    for value in values[1:]:
        charge_gcd(max(result.bit_length(), value.bit_length()))
        result = gcd(result, value)
    return result


def _lcm(tree, env):
    values = _operands(tree, env)
    _integers(values, "lcm")
    result = abs(values[0])
    for value in values[1:]:
        charge_lcm(result.bit_length(), value.bit_length())
        if result == 0 or value == 0:
            result = 0
        else:
            result = result * abs(value) // gcd(result, value)
            check_size(result)
    return result


def _factorial(tree, env):
    n = _term(tree[1], env)
    if type(n) is not int or n < 0:
        raise Stop("undefined", "factorial of a number that is no integer >= 0")
    charge_factorial(n)
    value = factorial(n)
    check_size(value)
    return value


def _binomial(tree, env):
    values = _operands(tree, env)
    _integers(values, "binomial")
    n, k = values
    if n < 0:
        raise Stop("undefined", "binomial(n, k) for n < 0")
    if k < 0 or k > n:
        return 0
    charge_binomial(n, k)
    value = comb(n, k)
    check_size(value)
    return value


_TERMS = {"add": _add, "sub": _sub, "mul": _mul, "div": _div, "neg": _neg, "abs": _abs, "min": _min, "max": _max,
          "pow": _pow, "floordiv": _floordiv, "mod": _mod, "floor": _floor, "ceil": _ceil, "gcd": _gcd, "lcm": _lcm,
          "factorial": _factorial, "binomial": _binomial}


def _eq(tree, env):
    left, right = _term(tree[1], env), _term(tree[2], env)
    if type(left) is not int or type(right) is not int:
        charge_rational(_bits(left), _bits(right))
    return left == right  # Both in lowest terms: equal rationals are equal ints or equal tuples.


def _ne(tree, env):
    return not _eq(tree, env)


def _lt(tree, env):
    return _compare(_term(tree[1], env), _term(tree[2], env)) < 0


def _le(tree, env):
    return _compare(_term(tree[1], env), _term(tree[2], env)) <= 0


def _gt(tree, env):
    return _compare(_term(tree[1], env), _term(tree[2], env)) > 0


def _ge(tree, env):
    return _compare(_term(tree[1], env), _term(tree[2], env)) >= 0


def _divisible(dividend: int, divisor: int) -> bool:
    """Whether dividend = k * divisor for an integer k: for divisor 0 only dividend 0."""
    if divisor == 0:
        return dividend == 0
    charge_division(dividend.bit_length(), divisor.bit_length())
    return dividend % divisor == 0


def _divides(tree, env):
    values = _operands(tree, env)
    _integers(values, "divides")
    return _divisible(values[1], values[0])


def _congruent(tree, env):
    values = _operands(tree, env)
    _integers(values, "congruent")
    return _divisible(values[0] - values[1], values[2])


def _is_prime(tree, env):
    n = _term(tree[1], env)
    _integers([n], "is_prime")
    if n < 2:
        return False
    if n >= DETERMINISTIC_BELOW:
        raise Stop("unsupported", "is_prime beyond the deterministic bound")
    charge_is_prime(n)
    return is_prime(n)


def _is_even(tree, env):
    n = _term(tree[1], env)
    _integers([n], "is_even")
    return n % 2 == 0


def _is_odd(tree, env):
    n = _term(tree[1], env)
    _integers([n], "is_odd")
    return n % 2 == 1


def _is_square(tree, env):
    n = _term(tree[1], env)
    _integers([n], "is_square")
    if n < 0:
        return False
    root = isqrt(n)
    return root * root == n


def _is_integer(tree, env):
    return type(_term(tree[1], env)) is int


def _and(tree, env):
    return evaluate(tree[1], env) and evaluate(tree[2], env)


def _or(tree, env):
    return evaluate(tree[1], env) or evaluate(tree[2], env)


def _implies(tree, env):
    return not evaluate(tree[1], env) or evaluate(tree[2], env)


def _iff(tree, env):
    left = evaluate(tree[1], env)
    return left == evaluate(tree[2], env)


def _not(tree, env):
    return not evaluate(tree[1], env)


def _true(tree, env):
    return True


def _false(tree, env):
    return False


def _forall(tree, env):
    _, (_, low, high, slot, _), body, cost = tree
    if low is None:  # A head binder over N, Z, Q or R is never walked: its callers decide it by their own methods.
        raise Refused("An infinite domain is not evaluated point by point")
    charge_points(max(0, high - low + 1), cost)  # The whole range, before the loop that may stop early.
    for value in range(low, high + 1):
        env[slot] = value
        if not evaluate(body, env):
            return False
    return True


def _exists(tree, env):
    _, (_, low, high, slot, _), body, cost = tree
    if low is None:
        raise Refused("An infinite domain is not evaluated point by point")
    charge_points(max(0, high - low + 1), cost)
    for value in range(low, high + 1):
        env[slot] = value
        if evaluate(body, env):
            return True
    return False


_FORMULAS = {"eq": _eq, "ne": _ne, "lt": _lt, "le": _le, "gt": _gt, "ge": _ge, "divides": _divides,
             "congruent": _congruent, "is_prime": _is_prime, "is_even": _is_even, "is_odd": _is_odd,
             "is_square": _is_square, "is_integer": _is_integer, "and": _and, "or": _or, "implies": _implies,
             "iff": _iff, "not": _not, "true": _true, "false": _false, "forall": _forall, "exists": _exists}
