"""The points of a head block, in lexicographic order: the first that decides a quantifier, or all of them, counted.

A head block of range binders low_1..high_1, ..., low_k..high_k has the points (v_1, ..., v_k), each v_i in its
range, in lexicographic order: the last binder turns fastest. Both scans walk them as runs of the last binder's
values below one prefix (v_1, ..., v_(k-1)); the prefixes come from an odometer that never materializes a range, so a
range of 10^30 values costs nothing until its points are evaluated. A head block with an empty range has no points.

Charges. The points are charged by blocks of trusted.claims.BLOCK points, the first block from the first point in
lexicographic order and the last one shorter, each with one charge_points(size of the block, cost) before any point
of the block is evaluated: cost is body_cost(body_nodes(body)), the units of one evaluation of the body. A run that
crosses the end of a block is cut there, so every block is charged before its first point runs, whatever the
prefixes. first() may stop inside a block: the rest of the block stays charged. count() evaluates every point, so it
refuses at once a head block whose points cost more than the budget has left: the charges by blocks would exceed
max_work before the scan ended, and a partial scan is no result.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

from ...limits import ResourceLimitError, current_budget
from ...trusted.claims import BLOCK, charge_points

__all__ = ["size", "first", "count"]


def size(bounds: tuple[tuple[int, int], ...]) -> int:
    """The number of points: the product of the range sizes, 0 when a range is empty."""
    total = 1
    for low, high in bounds:
        if high < low:
            return 0
        total *= high - low + 1
    return total


def _prefixes(bounds: tuple[tuple[int, int], ...]) -> Iterator[tuple[int, ...]]:
    """The points of nonempty ranges in lexicographic order, one at a time: () once for no range."""
    current = [low for low, _ in bounds]
    while True:
        yield tuple(current)
        position = len(bounds) - 1
        while position >= 0 and current[position] == bounds[position][1]:
            current[position] = bounds[position][0]
            position -= 1
        if position < 0:
            return
        current[position] += 1


def _runs(bounds: tuple[tuple[int, int], ...], cost: int) -> Iterator[tuple[tuple[int, ...], int, int]]:
    """(prefix, start, stop): the points prefix + (v,) for v in range(start, stop), in lexicographic order, each run
    inside one block of BLOCK points, which is charged before its first run is yielded. The ranges are nonempty."""
    total = size(bounds)
    low, high = bounds[-1]
    done = credit = 0  # points yielded, and points charged but not yet yielded
    for prefix in _prefixes(bounds[:-1]):
        start = low
        while start <= high:
            if not credit:
                credit = min(BLOCK, total - done)
                charge_points(credit, cost)
            stop = min(start + credit, high + 1)
            yield prefix, start, stop
            credit -= stop - start
            done += stop - start
            start = stop


def first(bounds: tuple[tuple[int, int], ...], function: Callable[[list], bool], slots: int, cost: int,
          wanted: bool) -> tuple[int, ...] | None:
    """The first point in lexicographic order where function(env) is wanted, or None when no point is.

    The head block takes the slots 0, ..., k - 1 of env; function is the compiled body below it."""
    if not size(bounds):
        return None
    env = [0] * slots
    last = len(bounds) - 1
    for prefix, start, stop in _runs(bounds, cost):
        env[:last] = prefix
        if wanted:
            for value in range(start, stop):
                env[last] = value
                if function(env):
                    return prefix + (value,)
        else:
            for value in range(start, stop):
                env[last] = value
                if not function(env):
                    return prefix + (value,)
    return None


def count(bounds: tuple[tuple[int, int], ...], function: Callable[[list], bool], slots: int, cost: int,
          limit: int) -> tuple[int, int, list[tuple[int, ...]], list[tuple[int, ...]]]:
    """(points, holding, the first limit holding points, the first limit failing points), every point evaluated."""
    points = size(bounds)
    holding: list[tuple[int, ...]] = []
    failing: list[tuple[int, ...]] = []
    if not points:
        return 0, 0, holding, failing
    budget = current_budget()
    if budget is not None and points * cost > budget.limits.max_work - budget.work:
        raise ResourceLimitError(f"Computation limit exceeded: work ({budget.limits.max_work})")
    env = [0] * slots
    last = len(bounds) - 1
    found = 0
    more_holding = more_failing = limit > 0
    for prefix, start, stop in _runs(bounds, cost):
        env[:last] = prefix
        if more_holding or more_failing:
            for value in range(start, stop):
                env[last] = value
                if function(env):
                    found += 1
                    if more_holding:
                        holding.append(prefix + (value,))
                        more_holding = len(holding) < limit
                elif more_failing:
                    failing.append(prefix + (value,))
                    more_failing = len(failing) < limit
        else:
            for value in range(start, stop):
                env[last] = value
                if function(env):
                    found += 1
    return points, found, holding, failing
