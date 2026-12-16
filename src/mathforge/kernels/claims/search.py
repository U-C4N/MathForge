"""The search for a point that decides a claim whose head block has an infinite domain, after the methods leave it
undecided (mathforge.kernels.claims.methods). It is no method: a point that it finds is a counterexample (forall) or a
witness (exists), which the checker evaluates on its own; finding none decides nothing.

Order (fixed, so the same claim always gives the same point). Each binder has a sequence of values:
- N: 0, 1, 2, ...; Z: 0, 1, -1, 2, -2, ...;
- a range lo..hi: its integers by increasing absolute value, the positive one first on a tie;
- Q and R alike, by stages: stage 0 is 0; stage h >= 1 holds the rationals p/q in lowest terms of height
  max(|p|, q) = h: first the integers h and -h, then the fractions (q >= 2) by increasing absolute value, each positive
  one before its negative. So 0, 1, -1, 2, -2, 1/2, -1/2, 3, -3, 1/3, -1/3, 2/3, -2/3, 3/2, -3/2, 4, ...
Small absolute values come first, and integers before the fractions of their stage. A point is a tuple of positions in
these sequences; the points are taken by shells, shell s holding the tuples whose greatest position is s, and inside
a shell in lexicographic order of the positions, the last binder turning fastest. A binder whose short range has no
position s takes all of its positions in shell s, where the others reach s.

Budget. The search takes at most trusted.claims.SEARCH_POINTS points and at most an eighth of the work left, A. The
inner quantifiers of the body (ranges: a binder over N, Z, Q or R inside leaves the claim unsearched) charge their
whole range before their loop, so one evaluation of the body charges at most I, the sum over the inner quantifiers
of their range's size times their body's cost and their body's own I, each node being reached at most once per
evaluation of the formula around it. The search charges min(SEARCH_POINTS, A // (2 * body_cost + I)) points of
body_cost in one charge_points before its loop, which leaves A // 2 or more for what the points cost beyond body_cost
(rationals, powers), and before each point it stops once the work spent since it began, plus I, would exceed A. So
everything the search charges up to its last point is at most A, except the work of one point beyond its body_cost and
I (a power or a product of that point, which the limits of each operation bound), and a body whose inner ranges
outweigh A is not evaluated at all. A point whose body is undefined (Undefined) or not decided here (Unsupported) is
skipped: neither is a verdict. A ResourceLimitError ends the operation; it is not caught.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import gcd
from typing import NamedTuple

from ...areas.logic.claims import ClaimNode
from ...limits import current_budget
from ...trusted.claims import QUANTIFIERS, SEARCH_POINTS, body_cost, body_nodes, charge_points
from . import evaluate

__all__ = ["Outcome", "search", "values", "inner_work"]


class Outcome(NamedTuple):
    """The deciding point found (the binders' values in order) or None, the points evaluated, and how many of them
    were undefined or not decided."""
    point: tuple | None
    evaluated: int
    undefined: int
    unsupported: int


def _rationals(count: int) -> list:
    found = [0]
    height = 1
    while len(found) < count:
        found += [height, -height]
        fractions = [Fraction(height, q) for q in range(2, height) if gcd(height, q) == 1]
        fractions += [Fraction(p, height) for p in range(1, height) if gcd(p, height) == 1]
        fractions.sort()
        for fraction in fractions:
            found += [fraction, -fraction]
        height += 1
    return found[:count]


def values(binder, count: int) -> list:
    """The first count values of a binder's sequence (fewer for a short range)."""
    domain = binder.domain
    if domain == "N":
        return list(range(count))
    if domain in ("Q", "R"):
        return _rationals(count)
    if domain == "Z":
        found = [0]
        k = 1
        while len(found) < count:
            found += [k, -k]
            k += 1
        return found[:count]
    low, high = binder.low, binder.high
    if low > high:
        return []
    if low >= 0:
        return list(range(low, min(high, low + count - 1) + 1))
    if high <= 0:
        return list(range(high, max(low, high - count + 1) - 1, -1))
    found = [0]
    k = 1
    while len(found) < count and (k <= high or -k >= low):
        if k <= high:
            found.append(k)
        if -k >= low:
            found.append(-k)
        k += 1
    return found[:count]


def _positions(lengths: list):
    """The position tuples by shells (module docstring); at least one length is unbounded in practice, as long as
    the caller takes points."""
    shell = 0
    while True:
        ranges = [range(min(shell, length - 1) + 1) for length in lengths]
        if all(shell > length - 1 for length in lengths):
            return
        for positions in product(*ranges):
            if max(positions) == shell:
                yield positions
        shell += 1


def inner_work(formula) -> int:
    """I of the module docstring: an upper bound of what the inner quantifiers of a compiled formula (all of them over
    ranges) charge in one evaluation of it. The recursion follows the claim's depth, which the compiler bounds."""
    if type(formula) is not ClaimNode:
        return 0
    if formula.head in QUANTIFIERS:
        binder, body = formula.parts
        size = binder.high - binder.low + 1 if binder.high >= binder.low else 0
        return size * (body_cost(body_nodes(body)) + inner_work(body)) if size else 0
    return sum(inner_work(part) for part in formula.parts)


def search(binders, body, compiled, cost: int, wanted: bool) -> Outcome:
    """The first point in the search order where the body is defined and has the value wanted (True for exists,
    False for forall), within the budget of the module docstring."""
    budget = current_budget()
    allowance = (budget.limits.max_work - budget.work) // 8
    inner = inner_work(body)
    count = min(SEARCH_POINTS, allowance // (2 * cost + inner))
    sequences = [values(binder, count + 1) for binder in binders]
    if count == 0 or any(not sequence for sequence in sequences):
        return Outcome(None, 0, 0, 0)
    start = budget.work
    charge_points(count, cost)
    env = [0] * compiled.slots
    evaluated = undefined = unsupported = 0
    for positions in _positions([len(sequence) for sequence in sequences]):
        if evaluated == count or budget.work - start + inner > allowance:
            break
        point = tuple(sequence[position] for sequence, position in zip(sequences, positions))
        env[:len(point)] = point
        evaluated += 1
        try:
            holds = compiled.function(env)
        except evaluate.Undefined:
            undefined += 1
            continue
        except evaluate.Unsupported:
            unsupported += 1
            continue
        if holds == wanted:
            return Outcome(point, evaluated, undefined, unsupported)
    return Outcome(None, evaluated, undefined, unsupported)
