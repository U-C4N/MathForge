"""Independent checker of the family mathforge.areas.logic.claims: check_claim and bounded_search.

It never runs the producer. It reads the request's claim and the value's claim itself (interpret.read_claim: the
records recognized by module and name, every field read as data, the whole tree validated again) and requires the two
to be the same tree, then evaluates the claim with its own tree-walking interpreter (interpret.evaluate), which
implements the semantics of the claim language on its own: exact rationals, operands left to right, and, or and
implies short-circuiting, the points of a range from its lower end up, "undefined" as an outcome of its own. A binder
over N, Z, Q or R, a free name included (bound over R), is read in the head block only; such a claim is decided by
the methods of mathforge.certify.logic.infinite, whose docstring states them and proves them sound
(polynomial_identity, real_cells, integer_cells, and a counterexample or a witness over an infinite domain), and a
claim with such a binder below its head block gets no verdict that this checker accepts.

The head block of a claim is the run of binders at its top that carry the quantifier of the first; its points are the
assignments of their ranges in lexicographic order, the last binder turning fastest, which is the order in which the
nested quantifiers try them. The order semantics give the claim the value of its first point whose body decides the
block (false for forall, true for exists), and leave it undefined when an undefined point comes first.

check_claim(claim) -> ClaimVerdict(claim, status, method, witness), evidence. True requires the value's claim to be
the request's, status "proved" or "refuted", and by the method:
- evaluation: an empty head block, witness (), evidence (), and the closed formula evaluating to true for proved,
  false for refuted. The interpreter's value is the claim's value, and an undefined or undecided evaluation answers
  False.
- exhaustion: a head block of ranges, forall with proved or exists with refuted, witness (), evidence (), and every
  point of the block evaluated, each to true under forall and to false under exists. Then no point decides the
  block, none is undefined, and the block has the value of a block that no point decides: true for forall, false
  for exists.
- counterexample (forall, refuted) and witness (exists, proved) on a head block of ranges, evidence (): the witness
  assigns exactly the head block's names in order, each an exact int (a bool, a float, a str or an int subclass is
  none) inside its range; every point up to it in lexicographic order is evaluated: each before it to the value that
  does not decide the block (true under forall, false under exists), and the witness to the value that does. Then
  the witness is the first deciding point, no point before it is undefined, and the block, so the claim, has the
  stated value. The witness is therefore the first one, as the value's canonical form says; and a verdict on a claim
  that is undefined at an earlier point, such as exists n in 0..5: 1 / (n - 3) = 1 with the witness n = 4, is
  rejected.
- counterexample and witness on a head block with a binder over N, Z, Q or R, evidence (): infinite.check_point,
  which evaluates the body at that one point (no order: Kleene's semantics).
- polynomial_identity, real_cells and integer_cells: infinite.check_method, with evidence () for
  polynomial_identity and for integer_cells with a witness, (cuts, samples) for real_cells and (breakpoints,) for
  integer_cells without a witness.
bounded_search(claim, limit) -> ClaimScan, evidence (). True requires limit an exact int from 0 to MAX_EXAMPLES, the
value's claim to be the request's with a nonempty head block, and every point evaluated, none undefined: points is
the number of points, holding and failing count the points where the body is true and false, and first_holding and
first_failing are exactly the first min(limit, count) such points in lexicographic order, each an assignment
((name, value), ...) over the head block's names in order with exact int values. The six fields are compared with
the scan's own counts and lists, element by element after exact type tests, so nothing else passes.

Budget. Every evaluation is charged as mathforge.trusted.claims prescribes, with its functions, at the points that its
docstring names (interpret's docstring lists them): the points of a head block per block of BLOCK points before the
block, inner quantifiers their whole range before their loop, long integers before the work. The checker evaluates
the points that the producer evaluated (all of them for an exhaustion or a scan, those up to the deciding point for a
counterexample or a witness), so it charges no more than the producer did. Before a scan it compares the charge of its
blocks with the work left and raises ResourceLimitError at once when they cannot fit. Reading the records costs at
most MAX_NODES steps per claim and 100 assignments per list, and is not charged.

Failures. Anything malformed (an unknown operation, arguments other than the operation's, a record of another class or
module, a forged record with a missing field, a tree that read_claim refuses, evidence of another shape than the
method's) answers False, and so does an evaluation that is undefined or not decided, a body outside a method's class
and evidence that mathforge.certify.cells rejects; ResourceLimitError escapes, as the verifier expects of a budget
error, and nothing else is raised.

A checker imports only mathforge.certify, mathforge.trusted, mathforge.errors, mathforge.limits and mathforge.model,
and never the producer, not even to name a record class: it compares (type(value).__module__,
type(value).__qualname__) instead. tools/check_layering.py follows every import, and tests/v08/test_layering.py
rejects importlib, __import__, sys.modules and every import of sys, builtins or importlib.
"""

from __future__ import annotations

from mathforge.certify.cells import Rejected
from mathforge.certify.logic.infinite import METHODS, check_method, check_point
from mathforge.certify.logic.interpret import (MODULE, Refused, Stop, evaluate, field, head_block, points, read_claim,
                                               record_class, total_points)
from mathforge.limits import Budget, ResourceLimitError, computation
from mathforge.trusted.claims import BLOCK, MAX_BINDERS, MAX_EXAMPLES, charge_points

ARGUMENTS = {"check_claim": frozenset({"claim"}), "bounded_search": frozenset({"claim", "limit"})}
RECORDS = {name: (MODULE, name) for name in ("ClaimVerdict", "ClaimScan")}
_VERDICT, _SCAN = RECORDS["ClaimVerdict"], RECORDS["ClaimScan"]


def check_operation(operation, args, value, evidence) -> bool:
    """Whether value, with evidence, is the verified answer of the operation on args, by the module docstring. False
    for anything malformed and for a wrong or unproved value; ResourceLimitError past the budget."""
    if (type(operation) is not str or operation not in ARGUMENTS or type(args) is not dict
            or set(args) != ARGUMENTS[operation] or type(evidence) is not tuple):
        return False
    if operation == "bounded_search" and evidence:
        return False
    with computation() as budget:  # One budget for every charge: without an active one, each would go uncharged.
        try:
            if operation == "check_claim":
                return _check_claim(budget, args["claim"], value, evidence)
            return _bounded_search(budget, args["claim"], args["limit"], value)
        except (Refused, Stop, Rejected):
            return False
        except (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            return False  # A forged field that breaks an operation fails closed (ResourceLimitError is none of them).


def _same_claim(request: object, claimed: object, head: bool = False) -> tuple[object, int]:
    """(tree, nodes) of the request's claim, Refused unless the value's claim is the same tree. Both are read as data:
    no method of a record (its __eq__ included) runs. head admits binders over N, Z, Q and R in the head block."""
    tree, nodes = read_claim(request, head)
    if claimed is not request and read_claim(claimed, head)[0] != tree:
        raise Refused("The value holds another claim than the request")
    return tree, nodes


def _check_claim(budget: Budget, request: object, value: object, evidence: tuple) -> bool:
    if record_class(value) != _VERDICT:
        return False
    claimed, status, method, witness = (field(value, name) for name in ("claim", "status", "method", "witness"))
    tree, nodes = _same_claim(request, claimed, True)
    if type(status) is not str or status not in ("proved", "refuted") or type(method) is not str:
        return False
    if type(witness) is not tuple:
        return False
    proved = status == "proved"
    quantifier, binders, body, cost = head_block(tree, nodes)
    if method in METHODS:
        return check_method(method, quantifier, binders, body, cost, proved, witness, evidence)
    if evidence:
        return False
    if any(binder[4] != "range" for binder in binders):  # An infinite domain: no order, no exhaustion.
        if (method, quantifier, proved) not in (("counterexample", "forall", False), ("witness", "exists", True)):
            return False
        return check_point(quantifier, binders, body, cost, proved, witness)
    env: list = [None] * MAX_BINDERS
    if method == "evaluation":
        if quantifier is not None or witness:
            return False
        charge_points(1, cost)
        return evaluate(tree, env) == proved
    if quantifier is None:
        return False
    total = total_points(binders)
    if method == "exhaustion":
        if witness or (quantifier, proved) not in (("forall", True), ("exists", False)):
            return False
        _afford(budget, total, total, cost)
        holds = quantifier == "forall"  # The value of every point: none decides the block.
        for _ in points(binders, cost, total, total, env):
            if evaluate(body, env) != holds:
                return False
        return True
    if (method, quantifier, proved) not in (("counterexample", "forall", False), ("witness", "exists", True)):
        return False
    values = _assignment(witness, binders)
    if values is None:
        return False
    index = 0
    for number, (_, low, high, _, _) in zip(values, binders):
        index = index * (high - low + 1) + number - low  # The witness's place in lexicographic order.
    decisive = quantifier == "exists"  # The value that decides the block: true for exists, false for forall.
    _afford(budget, total, index + 1, cost)
    for position in points(binders, cost, total, index + 1, env):
        if evaluate(body, env) != (decisive if position == index else not decisive):
            return False
    return tuple(env[:len(binders)]) == values


def _bounded_search(budget: Budget, request: object, limit: object, value: object) -> bool:
    if type(limit) is not int or not 0 <= limit <= MAX_EXAMPLES or record_class(value) != _SCAN:
        return False
    names = ("claim", "points", "holding", "failing", "first_holding", "first_failing")
    claimed, count, holding, failing, first_holding, first_failing = (field(value, name) for name in names)
    tree, nodes = _same_claim(request, claimed)
    quantifier, binders, body, cost = head_block(tree, nodes)
    if quantifier is None or type(count) is not int or type(holding) is not int or type(failing) is not int:
        return False
    total = total_points(binders)
    if count != total or holding < 0 or failing < 0 or holding + failing != total:
        return False
    listed_holding = _assignments(first_holding, binders, min(limit, holding))
    listed_failing = _assignments(first_failing, binders, min(limit, failing))
    if listed_holding is None or listed_failing is None:
        return False
    _afford(budget, total, total, cost)
    width = len(binders)
    env: list = [None] * MAX_BINDERS
    found_holding: list = []
    found_failing: list = []
    true_points = 0
    for _ in points(binders, cost, total, total, env):
        if evaluate(body, env):
            true_points += 1
            if len(found_holding) < limit:
                found_holding.append(tuple(env[:width]))
        elif len(found_failing) < limit:
            found_failing.append(tuple(env[:width]))
    return true_points == holding and found_holding == listed_holding and found_failing == listed_failing


def _assignment(pairs: object, binders: tuple) -> tuple[int, ...] | None:
    """The values of ((name, value), ...) over exactly the head block's names in order, each an exact int inside its
    range; None for anything else."""
    if type(pairs) is not tuple or len(pairs) != len(binders):
        return None
    values = []
    for pair, (name, low, high, _, _) in zip(pairs, binders):
        if type(pair) is not tuple or len(pair) != 2:
            return None
        label, number = pair
        if type(label) is not str or label != name or type(number) is not int or not low <= number <= high:
            return None
        values.append(number)
    return tuple(values)


def _assignments(examples: object, binders: tuple, length: int) -> list | None:
    """The values of a tuple of exactly length assignments (_assignment), None for anything else."""
    if type(examples) is not tuple or len(examples) != length:
        return None
    listed = []
    for example in examples:
        values = _assignment(example, binders)
        if values is None:
            return None
        listed.append(values)
    return listed


def _afford(budget: Budget, total: int, count: int, cost: int) -> None:
    """ResourceLimitError at once when the blocks that evaluating the first count of total points charges cannot fit
    in the work left: the scan would raise it at the block that overflows, after evaluating the points before it."""
    blocks = -(-count // BLOCK)
    units = min(total, blocks * BLOCK) * cost
    limit = budget.limits.max_work
    if budget.work + units > limit:
        raise ResourceLimitError(f"Computation limit exceeded: work ({limit})")
