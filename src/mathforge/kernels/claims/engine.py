"""produce() of the logic family: check_claim decides a claim, bounded_search counts the points of its head block.

produce validates its arguments first: the claim is a Claim of mathforge.areas.logic.claims (any other type, a str
of claim text included, is invalid input) and bounded_search's limit an exact int from 0 to trusted.claims.MAX_EXAMPLES.
It then reads the head block, the binders at the top of the claim that carry the quantifier of the first one, and
compiles the formula below it (mathforge.kernels.claims.evaluate), which checks the whole tree again. bounded_search
needs a nonempty head block of range binders; any other claim is invalid input for it.

A claim that nothing here decides gets Unevaluated(kind="claim", request, Reason("outside_decidable_class", ...)),
which operations_v6.run answers with the outcome NO_CONCLUSION, never a guess; the reason's text says what was tried.

check_claim, in this order (deterministic):

1. A claim without a head block, or whose head block holds ranges alone and whose whole scan fits the work left, takes
   the finite path, unchanged: it is evaluated once ("evaluation"), or the points of the head block are tried in
   lexicographic order (mathforge.kernels.claims.scan) up to the first that decides the quantifier: the first point
   where a forall body fails ("counterexample") or an exists body holds ("witness"); with none, every point was
   evaluated ("exhaustion"). The witness lists the head block's names with the point's values. A binder over N, Z, Q
   or R inside the formula leaves such a claim without a conclusion, and so does is_prime of an integer at or above
   trusted.primes.DETERMINISTIC_BELOW reached before anything else decides it.
2. Otherwise polynomial_identity, when the body has its form; then, for a head block of one binder, real_cells (R,
   Q) or integer_cells (Z, N, a range) when the body is in their class (mathforge.kernels.claims.methods, whose
   docstring gives the methods, their evidence and their budget).
3. If nothing decided: a head block with an infinite domain is searched for a deciding point
   (mathforge.kernels.claims.search), unless the formula holds a binder over N, Z, Q or R, whose body is not
   evaluated point by point; a head block of ranges alone takes the scan of step 1, by blocks, which an early point
   may decide and which may end at the work limit.

The first event decides, in the order of the semantics, on the finite path: a point that decides the quantifier
before any undefined term is reached gives the verdict, and an undefined term reached first fails the operation with
InvalidInput that names the point and the term (undefined at n = 0: division by zero in n / n); undefined is never a
verdict. Over an infinite domain there is no order: an undefined point is skipped by the search, and the methods take
only bodies that are defined everywhere. The evidence is () except for real_cells ((cuts, samples)) and integer_cells
without a witness ((breakpoints,)).

bounded_search: every point of the head block is evaluated and counted, holding or failing; the first
min(limit, count) points of each kind are listed in lexicographic order. A binder over N, Z, Q or R anywhere leaves it
without a conclusion.
"""

from __future__ import annotations

from ...areas.logic.claims import Claim, ClaimNode, ClaimScan, ClaimVerdict
from ...contracts import OperationRequest
from ...deferred import Reason, Unevaluated
from ...errors import InvalidInput, UnsupportedOperation
from ...limits import computation
from ...limits import current_budget
from ...trusted.claims import MAX_BINDERS, MAX_EXAMPLES, QUANTIFIERS, body_cost, body_nodes, charge_points
from . import evaluate, methods, scan, search

__all__ = ["produce", "head_block"]

OPERATIONS = ("check_claim", "bounded_search")


def head_block(claim: Claim) -> tuple[tuple, object]:
    """(binders, body): the binders at the top of the claim that carry the quantifier of the first one, each checked,
    and the formula below them; ((), claim.body) for a claim without a quantifier at its top."""
    binders = []
    node = claim.body
    quantifier = node.head if type(node) is ClaimNode and node.head in QUANTIFIERS else None
    while (quantifier is not None and type(node) is ClaimNode and node.head == quantifier
           and type(node.parts) is tuple and len(node.parts) == 2):
        binders.append(evaluate.check_binder(node.parts[0], quantifier))
        if len(binders) > MAX_BINDERS:
            raise InvalidInput(f"A claim has at most {MAX_BINDERS} binders")
        node = node.parts[1]
    names = [binder.name for binder in binders]
    if len(set(names)) != len(names):
        raise InvalidInput("A claim binder lies inside another binder of its name")
    return tuple(binders), node


def _unevaluated(operation: str, args: dict, detail: str) -> Unevaluated:
    """The record of a claim left without a conclusion, with the request that operations_v6.run builds for the same
    arguments (OperationRequest sorts them, and its version takes no part in equality)."""
    from ...operations_v6 import REQUEST_VERSION
    return Unevaluated("claim", OperationRequest(operation, tuple(args.items()), REQUEST_VERSION),
                       Reason("outside_decidable_class", detail))


def _outside(binder) -> str:
    return (f"{binder.name} ranges over {binder.domain} inside the formula: a quantifier over N, Z, Q or R is decided "
            "at the top of a claim only, and its body is not evaluated point by point")


def _searched(binders, outcome) -> str:
    domains = ", ".join(f"{binder.name} in {_domain(binder)}" for binder in binders)
    skipped = []
    if outcome.undefined:
        skipped.append(f"{outcome.undefined} undefined")
    if outcome.unsupported:
        skipped.append(f"{outcome.unsupported} not decided")
    tail = f" ({', '.join(skipped)})" if skipped else ""
    points = "point" if outcome.evaluated == 1 else "points"
    return (f"the search evaluated {outcome.evaluated} {points} of {domains}, small values first, and none decides "
            f"the claim{tail}")


def _domain(binder) -> str:
    return f"{binder.low}..{binder.high}" if binder.domain == "range" else binder.domain


def produce(operation, args):
    """(value, evidence) of check_claim or bounded_search; see the module docstring."""
    with computation():
        if operation not in OPERATIONS:
            raise UnsupportedOperation(f"The logic family has no operation {operation!r}")
        claim = args.get("claim") if type(args) is dict else None
        if type(claim) is not Claim:
            raise InvalidInput(f"The claim of {operation} is a Claim; mathforge.claims.parse_claim reads one from text")
        limit = None
        if operation == "bounded_search":
            limit = args.get("limit", 10)
            if type(limit) is not int or not 0 <= limit <= MAX_EXAMPLES:
                raise InvalidInput(f"The limit of bounded_search is an exact int from 0 to {MAX_EXAMPLES}")
        binders, body = head_block(claim)
        names = tuple(binder.name for binder in binders)
        compiled = evaluate.compile_formula(body, names, depth=len(binders) + 1, nodes=2 * len(binders))
        if operation == "bounded_search" and (not binders or any(b.domain != "range" for b in binders)):
            raise InvalidInput("bounded_search scans a claim that begins with forall or exists over integer ranges "
                               "lo..hi, such as forall n in 1..100: ...")
        cost = body_cost(body_nodes(body))
        if operation == "check_claim" and binders and not _scans(binders, cost):
            return _decide(claim, args, binders, body, compiled, cost)
        outside = next((binder for binder in binders if binder.domain != "range"), compiled.outside)
        if outside is not None:
            return _unevaluated(operation, args, _outside(outside)), ()
        bounds = tuple((binder.low, binder.high) for binder in binders)
        try:
            if operation == "check_claim":
                value = _check(claim, binders, bounds, compiled, cost)
            else:
                value = _count(claim, names, bounds, compiled, cost, limit)
        except evaluate.Undefined as undefined:
            raise InvalidInput(undefined.message()) from None
        except evaluate.Unsupported as unsupported:
            return _unevaluated(operation, args, unsupported.message()), ()
        return value, ()


def _scans(binders, cost: int) -> bool:
    """Whether the head block holds ranges alone and its whole scan fits the work left: the finite path."""
    if any(binder.domain != "range" for binder in binders):
        return False
    budget = current_budget()
    return scan.size(tuple((binder.low, binder.high) for binder in binders)) * cost \
        <= budget.limits.max_work - budget.work


def _decide(claim, args, binders, body, compiled, cost):
    """Steps 2 and 3 of check_claim (module docstring): (value, evidence)."""
    notes = []
    decided = methods.identity(claim, binders, body, compiled, cost, notes)
    if decided is None and len(binders) == 1:
        method = methods.real_cells if binders[0].domain in ("Q", "R") else methods.integer_cells
        decided = method(claim, binders[0], body, compiled, cost, notes)
    if decided is not None:
        return decided
    if all(binder.domain == "range" for binder in binders):
        if compiled.outside is not None:
            return _unevaluated("check_claim", args, _outside(compiled.outside)), ()
        bounds = tuple((binder.low, binder.high) for binder in binders)
        try:
            return _check(claim, binders, bounds, compiled, cost), ()
        except evaluate.Undefined as undefined:
            raise InvalidInput(undefined.message()) from None
        except evaluate.Unsupported as unsupported:
            return _unevaluated("check_claim", args, unsupported.message()), ()
    if compiled.outside is not None:
        notes.append(_outside(compiled.outside))
        return _unevaluated("check_claim", args, "; ".join(notes)), ()
    quantifier = binders[0].quantifier
    outcome = search.search(binders, body, compiled, cost, quantifier == "exists")
    if outcome.point is None:
        notes.append(_searched(binders, outcome))
        return _unevaluated("check_claim", args, "; ".join(notes)), ()
    witness = tuple((binder.name, methods.canonical(value)) for binder, value in zip(binders, outcome.point))
    if quantifier == "forall":
        return ClaimVerdict(claim, "refuted", "counterexample", witness), ()
    return ClaimVerdict(claim, "proved", "witness", witness), ()


def _check(claim, binders, bounds, compiled, cost) -> ClaimVerdict:
    if not binders:
        charge_points(1, cost)
        holds = compiled.function([0] * compiled.slots)
        return ClaimVerdict(claim, "proved" if holds else "refuted", "evaluation", ())
    quantifier = binders[0].quantifier
    point = scan.first(bounds, compiled.function, compiled.slots, cost, quantifier == "exists")
    if point is None:
        return ClaimVerdict(claim, "proved" if quantifier == "forall" else "refuted", "exhaustion", ())
    witness = tuple(zip((binder.name for binder in binders), point))
    if quantifier == "forall":
        return ClaimVerdict(claim, "refuted", "counterexample", witness)
    return ClaimVerdict(claim, "proved", "witness", witness)


def _count(claim, names, bounds, compiled, cost, limit) -> ClaimScan:
    points, holding, first_holding, first_failing = scan.count(bounds, compiled.function, compiled.slots, cost, limit)
    return ClaimScan(claim, points, holding, points - holding, _assignments(names, first_holding),
                     _assignments(names, first_failing))


def _assignments(names, points) -> tuple:
    """((name, value), ...) for each point, over the head block's names in order."""
    return tuple(tuple(zip(names, point)) for point in points)
