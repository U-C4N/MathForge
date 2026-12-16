"""The table, the limits and the cost model of the claim language, shared by the producer of the logic family
(mathforge.kernels.claims) and its independent checker (mathforge.certify.logic.claims).

Both sides read claims as plain data: a node has the attributes head and parts, a binder quantifier, name, domain,
low and high, a variable name, and a literal is an int. This module never imports the record classes of
mathforge.areas.logic.claims, so that tools/check_layering.py, which follows the checker's imports into it, finds only
mathforge.trusted, mathforge.errors, mathforge.limits and mathforge.model behind it.

HEADS maps each head of the claim language to (kind, least arity, greatest arity or None for no bound):

- "term": a number from terms: add sub mul div pow floordiv mod binomial (2), neg abs floor ceil factorial (1),
  min max gcd lcm (2 or more);
- "predicate": a truth value from terms: eq ne lt le gt ge divides (2), congruent (3), is_prime is_even is_odd
  is_square is_integer (1);
- "connective": a truth value from formulas: and or implies iff (2), not (1), true false (0);
- "quantifier": forall and exists, whose two parts are a binder and the formula it binds.

INTEGER_HEADS take integers only; no variable bound in Q or R may occur in their operands (the one static type rule).

Two bounds serve the methods over infinite domains. MAX_CELL_DEGREE (64) bounds the sum of the structural degree
bounds of the sign atoms of a body (the greater of the bounds of an atom's two sides, an atom counted once for each
occurrence, periodic atoms not at all): a body beyond it is outside the classes of real_cells and integer_cells, so
that the polynomials of their cells stay small. SEARCH_POINTS (2048) bounds the points that the producer tries,
after the methods leave a claim over an infinite domain undecided, in its search for a point that decides it; the
search also takes at most an eighth of the remaining work.

Cost model
----------

Work is charged to the active budget (mathforge.limits.current_budget()) before the work it pays for, so that a
runaway evaluation stops at max_work, and a result that would outgrow max_integer_bits is refused before it is
computed whenever a lower bound of its size already exceeds the limit. The producer and the checker call these same
functions, the checker at no point where the producer does not, so that a value that was produced within a budget is
checked within the same limits:

- Every evaluation of a quantifier body costs body_cost(body_nodes(body)): 1 + (nodes - 1) // 16 units, counting
  the body's nodes without the bodies of the quantifiers inside it. The points of the head block are charged in
  blocks of BLOCK points, one charge_points(count, cost) per block, before the block is evaluated; an inner
  quantifier charges its whole range, charge_points(size of the range, cost of its body), before its loop starts. A
  closed formula, evaluated once, costs body_cost(body_nodes(formula)).
- A primitive on long integers costs, beyond its share of body_cost, what its charge function says, charged before it
  runs: charge_product for a product of ints, charge_division for floordiv,
  mod, divides, congruent, floor and ceil, charge_gcd for gcd, charge_lcm for lcm, charge_power for a power (once for
  the numerator and once for the denominator of a rational base), charge_factorial, charge_binomial, charge_rational
  for an operation on rationals whose denominator is not 1, and charge_is_prime for is_prime. The share of body_cost,
  a sixteenth of a unit per node, pays for an operation on short ints and no more: charge_rational charges at least
  one unit, since an operation on exact rationals takes a microsecond or two however short their integers are;
  charge_product and charge_power round their products to the nearest unit, so that a product of two ints of about
  750 bits or more costs at least one; charge_binomial charges the products of a long n; the division, the gcd and
  the lcm charge nothing on operands of a few hundred bits, where they take less than half a microsecond.
- charge_power, charge_factorial, charge_binomial and charge_product refuse a result whose size, by a lower bound
  computed from the operands alone, exceeds max_integer_bits: 2^(10^9), factorial(10^7) and binomial(10^6, 5*10^5)
  are never computed. A result that the bound lets through is checked once computed, by check_size, and so is the
  numerator and the denominator of every rational result of charge_rational and of a quotient; sums, negations,
  absolute values, minima and maxima are not checked.

Without an active budget nothing is charged, and the refusals use the default max_integer_bits, 65,536.

Units. The long-integer charges are on the scale of mathforge.trusted.upoly and mathforge.trusted.integers (their
docstrings). Measured on the development machine (CPython 3.15, Windows 11, December 2026; the machine's speed varied
by up to a factor of two between runs), one unit took, in microseconds: charge_product 0.45 to 0.85 for two factors
of 724 to 1,024 bits, 0.3 to 0.7 at 16,384 bits and 0.25 to 0.5 at 32,768 bits; charge_division 0.03 to 0.16;
charge_gcd 0.8 to 1.6 at 1,024 bits, 0.12 to 0.3 at 65,536 bits; charge_lcm 0.04 to 0.4; charge_power 0.08 to 0.43
(the square and the cube of a 1,000-bit int: 2 and 4 units; 3^40000: 3,052 units, 0.24 to 0.50 ms);
charge_factorial 0.07 to 0.33 (factorial(5000), 54,233 bits: 5,135 units, 0.4 to 0.86 ms); charge_binomial 0.04 to
0.73 (comb(n, 3) of a 997-bit n: 4 units, 2.9 microseconds; of a 10,000-bit n: 437 units, 54 microseconds;
math.comb(10^4, 5000): 6,104 units, 1.2 to 2.6 ms; math.comb(65000, 32000): 253,910 units, 29 to 63 ms);
charge_rational 0.07 to 0.78 (a sum of two rationals of 16 to 32,000 bits); charge_is_prime 0.06 to 0.28 (primes of
31 to 82 bits, 30 to 220 microseconds; a number with a factor among the thirteen bases returns in about 0.2
microseconds and is charged nothing).

The short predicates run on another scale: a unit of body_cost is one evaluation of a body of up to 16 nodes, which
took 0.34 microseconds for the nine-node predicate (n^2 + n) % 2 = 0 written as closures by hand, 0.5 to 0.84 for
closures built from the claim tree and 0.9 to 1.43 for a tree-walking interpreter (10^6 points, the same machine):
about 1 microsecond per unit, five times the engine's usual 0.2, so that the default max_work of 2,000,000 pays for a
scan of 10^6 points of a short predicate and its check. Bodies of rationals took 0.5 to 1.3 microseconds per unit in
each evaluator (n/2 + n/3 + n/5 > 0, (n/3)^5 * (n/7)^5 > 0, n^-1 + n^-2 + n^-3 + n^-4 > 0), and three products of
two 1,000-bit literals 0.8 to 1.1. The operations that no charge function covers, beyond their share of body_cost,
reach 2 microseconds per unit when a body is made of little else: a power, a negation, an absolute value, a floor or
a ceiling of a rational (((n^-1)^-1)^-1 ..., seven powers in seventeen nodes, 1.9 to 2.0), and powers of short ints
(n^7 + n^5 + n^3 > 0, 1.6 to 1.7).
"""

from __future__ import annotations

from types import MappingProxyType

from ..limits import ComputationLimits, ResourceLimitError, current_budget
from .integers import division_work, product_work
from .primes import DETERMINISTIC_BELOW

__all__ = [
    "HEADS", "INTEGER_HEADS", "QUANTIFIERS", "DOMAINS", "MAX_NODES", "MAX_DEPTH", "MAX_BINDERS", "MAX_EXAMPLES",
    "BLOCK", "MAX_CHARS", "MAX_DIGITS", "MAX_CELL_DEGREE", "SEARCH_POINTS", "body_cost", "body_nodes",
    "charge_points", "charge_product",
    "charge_division", "charge_gcd", "charge_lcm", "charge_power", "charge_factorial", "charge_binomial",
    "charge_rational", "charge_is_prime", "check_size",
]


def _heads():
    table = {}
    for names, entry in (
            (("add", "sub", "mul", "div", "pow", "floordiv", "mod", "binomial"), ("term", 2, 2)),
            (("neg", "abs", "floor", "ceil", "factorial"), ("term", 1, 1)),
            (("min", "max", "gcd", "lcm"), ("term", 2, None)),
            (("eq", "ne", "lt", "le", "gt", "ge", "divides"), ("predicate", 2, 2)),
            (("congruent",), ("predicate", 3, 3)),
            (("is_prime", "is_even", "is_odd", "is_square", "is_integer"), ("predicate", 1, 1)),
            (("and", "or", "implies", "iff"), ("connective", 2, 2)),
            (("not",), ("connective", 1, 1)),
            (("true", "false"), ("connective", 0, 0)),
            (("forall", "exists"), ("quantifier", 2, 2))):
        for name in names:
            table[name] = entry
    return MappingProxyType(table)


HEADS = _heads()
INTEGER_HEADS = frozenset({"floordiv", "mod", "gcd", "lcm", "factorial", "binomial", "divides", "congruent",
                           "is_prime", "is_even", "is_odd", "is_square"})
QUANTIFIERS = ("forall", "exists")
DOMAINS = ("range", "N", "Z", "Q", "R")  # A range binder has int low and high; the others have neither.

MAX_NODES = 4_096  # nodes of a claim: every ClaimNode, ClaimVariable, int literal and ClaimBinder, per use
# Nodes on the longest path from the body to a leaf; a binder counts as a leaf of its quantifier. Half of
# ParseLimits.max_depth: a result holds its claim about ten levels down, and the inspection of a budget and the JSON
# decoder (ComputationLimits.max_depth and DecodeLimits.max_depth, 128 each) count two and three levels per level of
# a claim, so that from a depth of about 40 a result no longer loads back and from about 61 it no longer verifies.
MAX_DEPTH = 32
MAX_BINDERS = 16  # binders in a claim, the closure of its free names included
MAX_EXAMPLES = 100  # the greatest limit of bounded_search: assignments listed of each kind
BLOCK = 4_096  # points of the head block per charge
MAX_CHARS = 16_384  # characters of claim text, and of the canonical text of every claim
MAX_DIGITS = 1_024  # decimal digits of an integer literal or a range bound: |n| < 10**1024
MAX_CELL_DEGREE = 64  # the sum of the structural degree bounds of the sign atoms of a body that the cell methods take
SEARCH_POINTS = 2_048  # the points of the producer's search for a deciding point over an infinite domain
_DEFAULT_BITS = ComputationLimits().max_integer_bits
_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)  # trusted.primes.is_prime's trial divisors and bases


def _limit() -> int:
    budget = current_budget()
    return _DEFAULT_BITS if budget is None else budget.limits.max_integer_bits


def _charge(units: int) -> None:
    if units:
        budget = current_budget()
        if budget is not None:
            budget.tick(units)


def _refuse(what: str) -> None:
    raise ResourceLimitError(f"Computation limit exceeded: integer bits ({what})")


def _product_units(left_bits: int, right_bits: int) -> int:
    """A product of integers of the given bit lengths: one unit per 256 pairs of 64-bit words, rounded to the nearest
    unit (trusted.integers.product_work rounds down, and leaves a product of two 1,000-bit ints uncharged)."""
    return ((left_bits >> 6) * (right_bits >> 6) + 128) >> 8


def body_cost(nodes: int) -> int:
    """The units of one evaluation of a quantifier body of the given number of nodes (>= 1): 1 + (nodes - 1) // 16."""
    if type(nodes) is not int or nodes < 1:
        raise ValueError("body_cost takes a node count of at least 1")
    return 1 + (nodes - 1) // 16


def body_nodes(body: object) -> int:
    """The nodes of a formula or term as body_cost counts them: every node, variable and literal, where a quantifier
    inside counts one node and its binder and body none (they cost on their own when its loop runs). A quantifier
    given itself counts one. The tree is walked without recursion; it is trusted to be a valid claim tree."""
    count, pending = 0, [body]
    while pending:
        node = pending.pop()
        count += 1
        if type(node) is int:
            continue
        head = getattr(node, "head", None)
        if head is None or head in QUANTIFIERS:
            continue
        pending.extend(node.parts)
    return count


def charge_points(count: int, cost: int) -> None:
    """Charge count evaluations of a body of the given cost (count >= 0, cost >= 1) in one tick: a block of the head
    block, or the whole range of an inner quantifier before its loop starts."""
    _charge(count * cost)


def check_size(value: int) -> None:
    """Refuse an integer result longer than max_integer_bits: a result whose size no lower bound could refuse
    before it was computed."""
    if value.bit_length() > _limit():
        _refuse("result")


def charge_product(left_bits: int, right_bits: int) -> None:
    """Before a product of integers of the given bit lengths: refuse it when it would exceed max_integer_bits (a
    product of nonzero factors has at least left_bits + right_bits - 1 bits), and charge one unit per 256 pairs of
    64-bit words (trusted.upoly.charge_product's scale), rounded to the nearest unit. The share of body_cost pays for
    the rest: a product of two ints of 724 bits, rounded to nothing, took 0.45 microseconds, one of two 1,024-bit ints
    0.74 for its unit; product_work, which rounds down, left two 1,000-bit factors uncharged."""
    if left_bits and right_bits and left_bits + right_bits - 1 > _limit():
        _refuse("product")
    _charge(_product_units(left_bits, right_bits))


def charge_division(dividend_bits: int, divisor_bits: int) -> None:
    """Before a division with remainder (floordiv, mod, divides, congruent, floor, ceil): trusted.integers's
    division_work, one unit per 32 pairs of 64-bit words beyond one unit. A quotient is never longer than the
    dividend, so nothing is refused."""
    _charge(division_work(dividend_bits, divisor_bits))


def charge_gcd(bits: int) -> None:
    """Before a gcd of integers of at most the given bit length: Lehmer's quadratic cost, one unit per 64 squared
    64-bit words beyond one unit (trusted.upoly.charge_gcd's scale; nothing below 512 bits). Never refused."""
    words = bits >> 6
    _charge(words * words >> 6)


def charge_lcm(left_bits: int, right_bits: int) -> None:
    """Before lcm(a, b) = |a * b| / gcd(a, b): the gcd, the product and the division. The lcm is at least as long as
    the longer operand and at most left_bits + right_bits long, so no bound refuses it; check_size checks the
    result."""
    longer = max(left_bits, right_bits)
    words = longer >> 6
    _charge((words * words >> 6) + product_work(left_bits, right_bits)
            + division_work(left_bits + right_bits, longer))


def charge_rational(left_bits: int, right_bits: int) -> None:
    """Before an operation (sum, difference, product, quotient or comparison) on two exact rationals, at least one
    with a denominator other than 1, whose longest numerator or denominator has left_bits and right_bits bits: one
    unit for the operation itself, and three products of those sizes and a gcd of their sum. The one unit is no
    share of body_cost: an operation on two rationals of short integers, a fractions.Fraction or a pair of ints that
    a gcd reduces, took 1 to 2 microseconds, where an operation on two short ints takes a tenth of that. The size of
    the reduced result cannot be bounded from below, so nothing is refused here: check_size checks its numerator and
    denominator."""
    total = left_bits + right_bits
    words = total >> 6
    _charge(1 + 3 * product_work(left_bits, right_bits) + (words * words >> 6))


def charge_power(base_bits: int, exponent: int) -> None:
    """Before base ** exponent for an integer base of base_bits bits and an int exponent >= 0.

    A base of at most one bit (0, 1 or -1) never grows and costs nothing: its power is 0, 1 or -1 by the exponent's
    parity, which the caller computes without the builtin power. Otherwise |base| >= 2**(base_bits - 1), so the
    power has at least (base_bits - 1) * exponent + 1 bits: refused when that exceeds max_integer_bits, before any
    work. It is charged twice the last squaring of a power of base_bits * exponent bits (its upper bound), rounded as
    charge_product rounds: the squarings before the last add up to a third of it, and the multiplications by the base
    to less."""
    if base_bits <= 1 or exponent <= 1:
        return
    if (base_bits - 1) * exponent + 1 > _limit():
        _refuse("power")
    half = base_bits * exponent >> 1
    _charge(2 * _product_units(half, half))


def _floor_log_sum(n: int) -> int:
    """sum(floor(log2(k)) for k in 1..n), in O(log n): the k with floor(log2(k)) = j are 2**j .. 2**(j+1) - 1."""
    total, j = 0, 1
    while (1 << j) <= n:
        total += j * (min(n, (1 << (j + 1)) - 1) - (1 << j) + 1)
        j += 1
    return total


def charge_factorial(n: int) -> None:
    """Before factorial(n), n an int >= 0.

    n! = prod(k for k in 2..n) has at least 1 + sum(floor(log2(k))) bits and at most sum(bit_length(k)) =
    sum(floor(log2(k))) + n: refused when the lower bound exceeds max_integer_bits (factorial(10**7) is), before any
    work. math.factorial multiplies by binary splitting, about log2(n) levels of products whose sizes add up to the
    result's, so it is charged n // 32 units for the small products and bit_length(n) / 2 last squarings of the upper
    bound beyond them."""
    if n <= 1:
        return
    lower = _floor_log_sum(n)
    if lower + 1 > _limit():
        _refuse("factorial")
    half = (lower + n) >> 1
    _charge(n // 32 + product_work(half, half) * n.bit_length() // 2)


def charge_binomial(n: int, k: int) -> None:
    """Before binomial(n, k), n an int >= 0 and k any int (0 when k < 0 or k > n, which costs nothing).

    With m = min(k, n - k) >= 1, binomial(n, k) = binomial(n, m) >= (n / m)**m >= 2**(m * (bit_length(n // m) - 1)):
    refused when 1 + m * (bit_length(n // m) - 1) exceeds max_integer_bits (binomial(10**6, 5 * 10**5) is), before
    any work. It is charged m * B // 8192 units, B = min(n, m * bit_length(n)) + 1 being an upper bound of the
    result's bits: math.comb took 1.4 to 5.1 * 10**-5 microseconds per unit of m * B on the development machine,
    from comb(10**4, 5000) to comb(10**9, 2000). An n of W >= 1 64-bit words adds m * m * W * W // 512 units, the
    products n * (n - 1) * ... of growing length on charge_product's scale, which the first term misses for a
    small m: comb(n, 3) of a 10,000-bit n took 60 microseconds and its first term was 10 units."""
    if k < 0 or k > n:
        return
    m = min(k, n - k)
    if m == 0:
        return
    if 1 + m * ((n // m).bit_length() - 1) > _limit():
        _refuse("binomial")
    upper = min(n, m * n.bit_length()) + 1
    words = n.bit_length() >> 6
    _charge(m * upper // 8192 + (m * m * words * words >> 9))


def charge_is_prime(n: int) -> None:
    """Before is_prime(n) for an int n below trusted.primes.DETERMINISTIC_BELOW (above it the claim is not decided).

    trusted.primes.is_prime first divides by its thirteen bases and returns when one divides n: that costs nothing
    beyond body_cost, and nor does n < 2. Otherwise it runs thirteen strong tests, an exponentiation modulo n of
    bit_length(n) squarings each: 13 * bit_length(n) units, as trusted.integers.prime_proof_work charges them."""
    if n < 2 or n >= DETERMINISTIC_BELOW:
        return
    for base in _BASES:
        if n % base == 0:
            return
    _charge(13 * n.bit_length())
