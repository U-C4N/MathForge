"""Claims of a small mathematical language, checked (mathforge.logic): check_claim decides a claim, bounded_search
counts the points of finite integer ranges where its body holds and where it fails.

The language is provisional: it may grow between releases. mathforge.claims reads claim text into the records of
this module (parse_claim) and writes a claim as its canonical ASCII text (claim_text); the text that an answer shows
is the claim that the engine read. A claim is a tree:

- Claim(body): the claim, a formula with no free variable.
- ClaimNode(head, parts): a term or a formula; mathforge.trusted.claims.HEADS lists the heads, what they build and
  their arities. The parts of a term or a predicate are terms (an int literal, a ClaimVariable or a term node), those
  of a connective formulas; a quantifier (forall, exists) has the two parts (ClaimBinder, formula).
- ClaimVariable(name): a bound variable. ClaimBinder(quantifier, name, domain, low, high) binds one name, in the
  domain "range" (the ints low..high, both ends included; empty when low > high) or "N", "Z", "Q", "R" (low and
  high None).

Values are exact rationals; the semantics, with the points where a term is undefined (a division by zero, a
non-integer operand of an integer head, ...), are those that the docstring of mathforge.claims states, which the
producer and the checker implement each on its own.

The canonical form, which parse_claim(claim_text(c)) == c makes the definition of, has these rules beyond the shapes
above. Every record checks its own; Claim checks the whole tree again, without recursion:

- neg never applies to an int literal: a negative number is a negative literal (decimals are div nodes, 0.25 is
  div(1, 4); no Rational leaf exists);
- a name is an ASCII identifier, [A-Za-z][A-Za-z0-9_]*, other than a keyword or function name of the language (N, Z,
  Q and R are names; they name domains only after "in");
- an int literal and a range bound have at most 1,024 digits;
- every variable lies inside a binder of its name, and no binder binds a name that an enclosing binder binds;
- no variable bound in Q or R occurs in an operand of a head that takes integers only (trusted.claims.INTEGER_HEADS):
  bind it in Z or N;
- at most 4,096 nodes, depth 32 and 16 binders (trusted.claims), and a canonical text of at most 16,384 characters,
  the limits of claim text, so that every valid claim prints as text that parses back to it; at depth 32 a result
  that holds the claim still fits the depth limits of a budget's inspection and of JSON decoding (128 each).

Operations. The head block of a claim is the run of binders at its top that carry the same quantifier; a claim
without a quantifier at its top has an empty head block.

- check_claim(claim) -> ClaimVerdict: status "proved" or "refuted" and the method that decided it. A claim with an
  empty head block, or with a head block of ranges whose points fit the budget, is evaluated: "evaluation" (empty
  head block: the formula's value, witness ()), "exhaustion" (every point of a forall head block holds, or no point
  of an exists head block does, witness ()), "counterexample" (a point where the body of a forall head block fails,
  the first in lexicographic order) or "witness" (a point where the body of an exists head block holds). A head block
  with a binder over N, Z, Q or R, or with ranges too long to evaluate point by point, is decided, under the
  semantics of infinite domains that mathforge.claims states, by methods that are sound and incomplete:
  "polynomial_identity" (p = q between polynomials in any number of variables, or an exists of p != q, evaluated on
  the grid of their degree bounds), "real_cells" (one binder over R or Q and a body of comparisons of polynomials,
  evaluated on the cells between the real roots), "integer_cells" (one binder over Z, N or a range and a body of
  comparisons of polynomials and remainders by constants, evaluated between breakpoints and over one period), and a
  "counterexample" or a "witness" that these meet, that a search of at most trusted.claims.SEARCH_POINTS small values
  meets over N, Z, Q or R, or that the evaluation of long ranges in order meets before the budget runs out. The
  witness is ((name, value), ...) over the head block's names in order; ClaimVerdict states each method's form.
  A claim outside what the engine decides, such as an inequality in two real variables or a claim with a quantifier
  over N, Z, Q or R inside its body, gets Unevaluated(kind="claim", ...) and the outcome NO_CONCLUSION, never a guess.
  A claim without a binder over N, Z, Q or R in its head block whose evaluation reaches an undefined term before
  anything decides it is invalid input that names the point and the term; over N, Z, Q or R a point where the body
  is undefined decides nothing.
- bounded_search(claim, limit=10) -> ClaimScan: every point of a head block of range binders, counted: points (the
  product of the range sizes), holding and failing, and the first min(limit, count) assignments of each kind in
  lexicographic order (0 <= limit <= 100). The quantifier itself is not decided.

The evidence is () but for two verdicts of check_claim, which produce() describes: (cuts, samples) for real_cells and
(breakpoints,) for integer_cells without a witness. The checker, mathforge.certify.logic.claims, decides the claim
again with its own interpreter and its own polynomials (every point of an exhaustion or a scan, the point of a
counterexample or a witness and, over ranges, the points before it, the whole grid of an identity, the cells, the
roots and the period of a cell verdict) and trusts the evidence no further than it verifies it. Both sides charge
their work by the cost model of mathforge.trusted.claims. produce() hands the request to the kernel,
mathforge.kernels.claims.engine, which it imports on first use, so that importing mathforge loads no kernel; this
module imports nothing of mathforge.trusted at its top either.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
import re

from ...errors import InvalidInput
from ...limits import computation
from ...model import Rational
from ...registry import Argument, OperationSpec

# The producer rules:
# - Imports at the top come only from modules that `import mathforge` already loads; kernels are imported inside
#   produce(). Never import mathforge.certify, mathforge.lean, mathforge.mcp, mathforge._generated or a generated
#   area module (mathforge.ntheory, ...).
# - produce() validates its inputs first, with tests like `type(x) is int` (a bool, a float or a str is never an
#   exact number), and raises InvalidInput. It builds records only from validated data.
# - The value is never None. The evidence is a tuple of ints, Rationals, tuples, str and records: no list, dict or
#   float. Under the verifier, 23 + 2 * request + 2 * value + evidence nodes stay within max_evidence_items.
# - Every operation takes at least one argument. Only an Expression or a Matrix that Result.expression should hold
#   is named `expression` or `A`.
# - Operation names are new, and nothing is superseded (no SUPERSEDES): tools/new_family.py checked these names.
# - No speed-suite fixture and no hand-written lean module: the generic lean runner serves v6 operations.

_SCOPE = ("claims of the provisional claim language over exact rationals; verdicts by evaluation over finite integer "
          "ranges, by a counterexample or witness at a point, and over N, Z, Q and R on polynomial identities and "
          "claims in one real, rational or integer variable; other claims without conclusion")
SPECS = (
    OperationSpec("check_claim", "logic", (Argument("claim", "Claim", None, "claim"),), "ClaimVerdict",
                  "Decide a mathematical claim: proved or refuted by an independently checked method, or no "
                  "conclusion.", _SCOPE, version=6),
    OperationSpec("bounded_search", "logic",
                  (Argument("claim", "Claim", None, "claim"), Argument("limit", "int", "10", "int")), "ClaimScan",
                  "Count the points of a claim's finite integer ranges where its body holds and where it fails.",
                  _SCOPE, version=6),
)

STATUSES = ("proved", "refuted")
METHODS = ("evaluation", "exhaustion", "counterexample", "witness", "polynomial_identity", "real_cells",
           "integer_cells")
# (quantifier of the head block, status) of a verdict that no single point decides: the body holds at every point of
# a forall head block, or at none of an exists head block.
_EVERYWHERE = (("forall", "proved"), ("exists", "refuted"))
# The pair of a verdict that one point decides, by the method of that point.
_AT_A_POINT = {"counterexample": ("forall", "refuted"), "witness": ("exists", "proved")}
# The cell methods: the domains of their one binder, and the one domain where a point decides.
_CELLS = {"real_cells": (("R", "Q"), "R"), "integer_cells": (("Z", "N", "range"), "range")}
_POINT = ("a point ((name, value), ...) over the head block's names in order: an exact int for a binder over a range, "
          "N or Z, an exact int or a Rational in lowest terms with a denominator greater than 1 for one over Q or R")
# What each method requires, for the message that refuses a verdict.
_REQUIRES = {
    "evaluation": "decides a claim without a head block, with the witness ()",
    "exhaustion": "proves a forall head block or refutes an exists head block, with the witness ()",
    "counterexample": "refutes a forall head block with " + _POINT,
    "witness": "proves an exists head block with " + _POINT,
    "polynomial_identity": "proves a forall head block or refutes an exists head block, with the witness ()",
    "real_cells": "decides a head block of one binder over R or Q: it proves forall or refutes exists with the witness "
                  "(), and refutes forall or proves exists over R alone with the witness ((name, RealAlgebraicRoot),), "
                  "an irrational point",
    "integer_cells": "decides a head block of one binder over Z, N or a range: it proves forall or refutes exists with "
                     "the witness (), and refutes forall or proves exists over a range alone with the witness "
                     "((name, int),)",
}
# Keywords and function names of the language, which no variable may take.
RESERVED = frozenset({"forall", "exists", "in", "and", "or", "not", "implies", "iff", "divides", "mod", "true", "false",
                      "abs", "min", "max", "floor", "ceil", "gcd", "lcm", "factorial", "binomial", "is_prime",
                      "is_even", "is_odd", "is_square", "is_integer", "congruent"})
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_TEN_TO_DIGITS = 10 ** 1024  # An int literal or a range bound has at most 1,024 digits: |n| < 10**1024.
# A field that a record forged without __init__ lacks: the checks read every field through _field, so that such a
# record is refused as InvalidInput rather than raising AttributeError.
_MISSING = object()


def _field(record: object, name: str) -> object:
    return getattr(record, name, _MISSING)


def _table():
    """mathforge.trusted.claims, imported on first use: importing mathforge loads no trusted module."""
    from ...trusted import claims
    return claims


def _name(value: object, what: str) -> None:
    if type(value) is not str or _NAME.fullmatch(value) is None:
        raise InvalidInput(f"The name of a claim {what} is an ASCII identifier: a letter, then letters, digits or _")
    if value in RESERVED:
        raise InvalidInput(f"The name of a claim {what} is no keyword or function name of the claim language: "
                           f"{value}")


def _literal(value: object, what: str) -> None:
    """An exact int of at most 1,024 digits (neither bool nor float is an exact integer)."""
    if type(value) is not int:
        raise InvalidInput(f"{what} is an exact int")
    if not -_TEN_TO_DIGITS < value < _TEN_TO_DIGITS:
        raise InvalidInput(f"{what} has at most 1,024 digits")


def _sort(part: object, heads) -> str | None:
    """"term" or "formula" for a part that a node may hold, None for anything else."""
    kind = type(part)
    if kind is int or kind is ClaimVariable:
        return "term"
    if kind is ClaimNode:
        head = _field(part, "head")
        entry = heads.get(head) if type(head) is str else None
        if entry is None:
            return None
        return "term" if entry[0] == "term" else "formula"
    return None


def _check_node(node: ClaimNode, heads) -> None:
    """The shape of one node, its parts taken as they are: head, arity, what each part must be, the layout of a
    quantifier and the canonical form of neg. The parts' own subtrees are their own records' business."""
    head, parts = _field(node, "head"), _field(node, "parts")
    if type(head) is not str or head not in heads:
        raise InvalidInput("A claim node has a head of the claim language (mathforge.trusted.claims.HEADS)")
    if type(parts) is not tuple:
        raise InvalidInput("The parts of a claim node are a tuple")
    kind, least, most = heads[head]
    if len(parts) < least or (most is not None and len(parts) > most):
        expected = str(least) if least == most else f"at least {least}"
        raise InvalidInput(f"A claim node {head} has {expected} parts, not {len(parts)}")
    if kind == "quantifier":
        binder, body = parts
        if type(binder) is not ClaimBinder or _field(binder, "quantifier") != head:
            raise InvalidInput(f"A claim node {head} has a ClaimBinder of the quantifier {head} as its first part")
        if _sort(body, heads) != "formula":
            raise InvalidInput(f"The body of a claim node {head} is a formula")
        return
    wanted = "formula" if kind == "connective" else "term"
    for part in parts:
        if _sort(part, heads) != wanted:
            what = "formulas" if wanted == "formula" else "terms: int literals, ClaimVariables or term nodes"
            raise InvalidInput(f"The parts of a claim node {head} are {what}")
    if head == "neg" and type(parts[0]) is int:
        raise InvalidInput("neg of an int literal is not canonical: write the negative literal")


def _check_binder(binder: ClaimBinder) -> None:
    quantifier, domain = _field(binder, "quantifier"), _field(binder, "domain")
    if type(quantifier) is not str or quantifier not in ("forall", "exists"):
        raise InvalidInput("A claim binder's quantifier is \"forall\" or \"exists\"")
    _name(_field(binder, "name"), "binder")
    if type(domain) is not str or domain not in ("range", "N", "Z", "Q", "R"):
        raise InvalidInput("A claim binder's domain is \"range\", \"N\", \"Z\", \"Q\" or \"R\"")
    low, high = _field(binder, "low"), _field(binder, "high")
    if domain == "range":
        _literal(low, "The low end of a range binder")
        _literal(high, "The high end of a range binder")
    elif low is not None or high is not None:
        raise InvalidInput(f"A claim binder over {domain} has no bounds: low and high are None")


def _check_claim(body: object) -> int:
    """Check a whole claim tree without recursion and return its node count.

    The walk carries each part's depth, the binders around it and the integer head above it, if any; it stops at
    the first node beyond MAX_NODES or MAX_DEPTH, so that a tree of any size or depth, also one whose subtrees are
    shared, costs at most MAX_NODES steps. Every node is checked again, also those that their own records checked
    at construction: a record forged without __init__ (with fields missing) or changed in place is caught here, as
    InvalidInput, since every field is read through _field."""
    table = _table()
    heads = table.HEADS
    if _sort(body, heads) != "formula":
        raise InvalidInput("The body of a claim is a formula: a ClaimNode of a predicate, connective or quantifier")
    nodes = binders = 0
    pending: list[tuple[object, int, tuple[tuple[str, str], ...], str | None]] = [(body, 1, (), None)]
    while pending:
        part, depth, scope, integer = pending.pop()
        nodes += 1
        if nodes > table.MAX_NODES:
            raise InvalidInput(f"A claim has at most {table.MAX_NODES} nodes")
        if depth > table.MAX_DEPTH:
            raise InvalidInput(f"A claim has a depth of at most {table.MAX_DEPTH}")
        kind = type(part)
        if kind is int:
            _literal(part, "An int literal of a claim")
            continue
        if kind is ClaimVariable:
            variable = _field(part, "name")
            _name(variable, "variable")
            for name, domain in scope:
                if name == variable:
                    break
            else:
                raise InvalidInput(f"The variable {variable} of a claim is bound by no binder around it")
            if integer is not None and domain in ("Q", "R"):
                raise InvalidInput(f"{integer} takes integers, but {variable} is bound in {domain}: bind "
                                   f"{variable} in Z or N")
            continue
        if kind is not ClaimNode:
            raise InvalidInput("A claim holds ClaimNode, ClaimVariable, int and, in a quantifier, ClaimBinder parts")
        _check_node(part, heads)
        head, parts = part.head, part.parts
        if head in table.QUANTIFIERS:
            binder = parts[0]
            _check_binder(binder)
            nodes += 1
            binders += 1
            if binders > table.MAX_BINDERS:
                raise InvalidInput(f"A claim has at most {table.MAX_BINDERS} binders")
            if any(name == binder.name for name, _ in scope):
                raise InvalidInput(f"A claim binder of {binder.name} lies inside another binder of {binder.name}")
            pending.append((parts[1], depth + 1, scope + ((binder.name, binder.domain),), None))
            continue
        below = head if head in table.INTEGER_HEADS else integer
        pending.extend((child, depth + 1, scope, below) for child in reversed(parts))
    return nodes


@dataclass(frozen=True)
class ClaimVariable:
    """A variable of a claim, bound by the ClaimBinder of its name around it."""
    name: str

    def __post_init__(self):
        _name(self.name, "variable")


@dataclass(frozen=True)
class ClaimBinder:
    """One bound name of a quantifier: low..high (both ints, the ends included) for the domain "range", no bounds for
    "N" (the integers >= 0), "Z", "Q" and "R"."""
    quantifier: str
    name: str
    domain: str
    low: int | None = None
    high: int | None = None

    def __post_init__(self):
        _check_binder(self)


@dataclass(frozen=True)
class ClaimNode:
    """A term or a formula of a claim: a head of mathforge.trusted.claims.HEADS and its parts."""
    head: str
    parts: tuple

    def __post_init__(self):
        _check_node(self, _table().HEADS)


@dataclass(frozen=True)
class Claim:
    """A claim: a formula without free variables, in the canonical form of the module docstring."""
    body: ClaimNode

    def __post_init__(self):
        with computation() as budget:
            budget.tick(_check_claim(self.body))
            from ...claims import _body_text  # The printer, on first use: mathforge.claims imports this module.
            if len(_body_text(self.body)) > _table().MAX_CHARS:
                raise InvalidInput(f"The canonical text of a claim has at most {_table().MAX_CHARS} characters")


def _head_block(claim: Claim) -> tuple[ClaimBinder, ...]:
    """The binders at the top of a claim that carry the quantifier of the first one; () without one. The walk reads
    every field through _field and checks every binder of the block, so that a Claim forged without __init__ is
    refused as InvalidInput."""
    node = _field(claim, "body")
    if type(node) is not ClaimNode:
        raise InvalidInput("A claim verdict or a claim scan holds a Claim whose body is a ClaimNode")
    head = _field(node, "head")
    quantifier = head if head in ("forall", "exists") else None
    binders: list[ClaimBinder] = []
    while type(node) is ClaimNode and _field(node, "head") == quantifier:
        parts = _field(node, "parts")
        if type(parts) is not tuple or len(parts) != 2 or type(parts[0]) is not ClaimBinder:
            raise InvalidInput(f"A claim node {quantifier} has the parts (ClaimBinder, formula)")
        _check_binder(parts[0])
        binders.append(parts[0])
        node = parts[1]
    return tuple(binders)


def _assignment(value: object, names: tuple[str, ...], what: str, budget) -> tuple[int, ...]:
    """The values of ((name, value), ...) over exactly the given names in order, each an exact int."""
    if type(value) is not tuple or len(value) != len(names):
        raise InvalidInput(f"{what} is a tuple of (name, value) pairs, one for each binder of the head block")
    values = []
    for pair, name in zip(value, names):
        if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str or pair[0] != name:
            raise InvalidInput(f"{what} names the binders of the head block in order: ({name!r}, value) expected")
        if type(pair[1]) is not int:
            raise InvalidInput(f"The values of {what} are exact ints")
        budget.check_int(pair[1])
        values.append(pair[1])
    return tuple(values)


def _fraction(value: object, what: str, budget) -> None:
    """A Rational in canonical form that is no integer: exact int fields in lowest terms and a denominator greater
    than 1. An integer is written as an int, so that every value has one form (Rational(2, 1) is 2); a Rational made
    with object.__new__ may lack a field or hold anything, and is refused here rather than trusted."""
    if type(value) is not Rational:
        raise InvalidInput(f"{what} is an exact int or a Rational")
    numerator, denominator = _field(value, "numerator"), _field(value, "denominator")
    if type(numerator) is not int or type(denominator) is not int:
        raise InvalidInput(f"{what} is a Rational of exact ints")
    budget.check_int(numerator)
    budget.check_int(denominator)
    if denominator <= 1:
        raise InvalidInput(f"{what} is an int when it is an integer: a Rational of a witness has a denominator greater "
                           "than 1")
    _table().charge_gcd(max(numerator.bit_length(), denominator.bit_length()))
    if gcd(numerator, denominator) != 1:
        raise InvalidInput(f"{what} is a Rational in lowest terms")


def _rational_point(witness: object, block: tuple[ClaimBinder, ...], method: str, budget) -> None:
    """The point of a counterexample or a witness: one (name, value) pair for each binder of the head block, in
    order. A value is an exact int for every domain (neither a bool nor a float is an exact number) and, for a binder
    over Q or R, also a non-integer Rational in canonical form. Whether the value lies in its domain (the ends of a
    range, the 0 of N) is the checker's business, as is its truth."""
    what, where = (f"{article} witness of a claim verdict by {method}" for article in ("The", "the"))
    if type(witness) is not tuple or len(witness) != len(block):
        raise InvalidInput(f"{what} is {_POINT}")
    for pair, binder in zip(witness, block):
        budget.tick()
        name = binder.name
        if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str or pair[0] != name:
            raise InvalidInput(f"{what} names the binders of the head block in order: ({name!r}, value) expected")
        value = pair[1]
        if type(value) is int:
            budget.check_int(value)
        elif binder.domain in ("Q", "R"):
            _fraction(value, f"The value of {name} in {where}", budget)
        else:
            domain = "a range" if binder.domain == "range" else binder.domain
            raise InvalidInput(f"{name} is bound in {domain}: its value in {where} is an exact int")


def _irrational_point(witness: object, name: str, budget) -> None:
    """((name, RealAlgebraicRoot),), the point of a real_cells verdict that a point decides: a root of
    mathforge.algebraic in the form that its constructor makes, read field by field (one made with object.__new__ may
    hold anything), of degree at least 2 with a positive leading coefficient. A rational point is written as a
    counterexample or a witness, never as a root of degree 1. Square-freeness, the index's range, the irrationality
    of the root and its truth are the checker's business."""
    from ...algebraic import RealAlgebraicRoot  # A producer module, imported where it is used.
    what = "The witness of a claim verdict by real_cells"
    if (type(witness) is not tuple or len(witness) != 1 or type(witness[0]) is not tuple or len(witness[0]) != 2
            or type(witness[0][0]) is not str or witness[0][0] != name):
        raise InvalidInput(f"{what} is (({name!r}, RealAlgebraicRoot),)")
    root = witness[0][1]
    if type(root) is not RealAlgebraicRoot:
        raise InvalidInput(f"{what} is an irrational point, a RealAlgebraicRoot: a rational point is a counterexample "
                           "or a witness")
    coefficients, index = _field(root, "integer_coefficients"), _field(root, "real_index")
    if type(coefficients) is not tuple or type(index) is not int or index < 0:
        raise InvalidInput(f"{what} is a RealAlgebraicRoot of a tuple of integer coefficients and an int index >= 0")
    for coefficient in coefficients:
        budget.tick()
        if type(coefficient) is not int:
            raise InvalidInput("The coefficients of the RealAlgebraicRoot of the witness of a claim verdict by "
                               "real_cells are exact ints")
        budget.check_int(coefficient)
    if len(coefficients) < 3 or coefficients[-1] <= 0:
        raise InvalidInput(f"{what} is an irrational point: a RealAlgebraicRoot of degree at least 2 with a positive "
                           "leading coefficient (a rational point is a counterexample or a witness)")


@dataclass(frozen=True)
class ClaimVerdict:
    """A verdict on a claim: status "proved" or "refuted", the method that decided it and its witness, the point
    ((name, value), ...) of a verdict that one point decides, () for the others.

    The canonical form, method by method; the head block is the run of binders at the top of the claim that carry
    the quantifier of the first, and a pair (quantifier, status) names what a verdict decides:

    - "evaluation": a claim with an empty head block, either status; witness ().
    - "exhaustion": (forall, proved) or (exists, refuted), every point of the head block counted; witness ().
    - "counterexample" (forall, refuted) and "witness" (exists, proved): any head block, and a point with one value
      for each of its binders, in order. A value is an exact int (never a bool or a float) for every domain, and for
      a binder over Q or R also a Rational in lowest terms whose denominator is greater than 1: an integer is
      always an int, never Rational(n, 1).
    - "polynomial_identity": (forall, proved) or (exists, refuted), any head block; witness ().
    - "real_cells": a head block of one binder over R or Q. (forall, proved) and (exists, refuted) have the witness
      (); (forall, refuted) and (exists, proved) occur over R alone, with the witness ((name, RealAlgebraicRoot),):
      an irrational point, a mathforge.algebraic.RealAlgebraicRoot of degree at least 2 (a rational point is a
      counterexample or a witness).
    - "integer_cells": a head block of one binder over Z, N or a range. (forall, proved) and (exists, refuted) have
      the witness (); (forall, refuted) and (exists, proved) occur over a range alone, with the witness
      ((name, int),) (over Z or N that point is a counterexample or a witness).

    The record checks the form alone; any other combination is invalid input whose message says what the method
    requires. Whether a value lies in its binder's domain (the ends of a range, the 0 of N), whether a
    RealAlgebraicRoot is the irrational root it stands for, and whether the witness and the method decide the claim
    is the business of the checker, mathforge.certify.logic.claims, which decides the claim again on its own: no
    verdict is sound by its form."""
    claim: Claim
    status: str
    method: str
    witness: tuple

    def __post_init__(self):
        with computation() as budget:
            budget.tick()
            if type(self.claim) is not Claim:
                raise InvalidInput("A claim verdict holds the Claim that it decides")
            if type(self.status) is not str or self.status not in STATUSES:
                raise InvalidInput("A claim verdict's status is \"proved\" or \"refuted\"")
            if type(self.method) is not str or self.method not in METHODS:
                raise InvalidInput("A claim verdict's method is one of " + ", ".join(METHODS))
            if type(self.witness) is not tuple:
                raise InvalidInput("A claim verdict's witness is a tuple")
            block = _head_block(self.claim)
            method, pair = self.method, (block[0].quantifier if block else None, self.status)
            if method == "evaluation":
                pointed, valid = False, not block
            elif method in ("exhaustion", "polynomial_identity"):
                pointed, valid = False, pair in _EVERYWHERE
            elif method in _AT_A_POINT:
                pointed, valid = True, pair == _AT_A_POINT[method]
            else:
                domains, pointed_domain = _CELLS[method]
                pointed = pair in _AT_A_POINT.values()
                valid = len(block) == 1 and block[0].domain in domains and (
                    pair in _EVERYWHERE or (pointed and block[0].domain == pointed_domain))
            if not valid or (not pointed and self.witness):
                raise InvalidInput(f"A claim verdict by {method} {_REQUIRES[method]}")
            if not pointed:
                return
            if method == "real_cells":
                _irrational_point(self.witness, block[0].name, budget)
            elif method == "integer_cells":
                _assignment(self.witness, (block[0].name,), "The witness of a claim verdict by integer_cells", budget)
            else:
                _rational_point(self.witness, block, method, budget)


@dataclass(frozen=True)
class ClaimScan:
    """Every point of a claim's head block of range binders, counted: points (the product of the range sizes),
    holding and failing (the points where the body holds and where it fails), and the first assignments of each
    kind in lexicographic order, the last binder turning fastest.

    The canonical form: a nonempty head block of range binders; points, holding and failing exact ints >= 0 with
    holding + failing = points; each list a tuple of assignments ((name, value), ...) over the head block's names in
    order, strictly increasing, at most min(100, its count) long (which ones they are the checker verifies)."""
    claim: Claim
    points: int
    holding: int
    failing: int
    first_holding: tuple
    first_failing: tuple

    def __post_init__(self):
        with computation() as budget:
            budget.tick()
            if type(self.claim) is not Claim:
                raise InvalidInput("A claim scan holds the Claim that it scans")
            block = _head_block(self.claim)
            if not block or any(binder.domain != "range" for binder in block):
                raise InvalidInput("A claim scan scans a head block of range binders only")
            for count in (self.points, self.holding, self.failing):
                if type(count) is not int:
                    raise InvalidInput("The counts of a claim scan are exact ints")
                budget.check_int(count)
                if count < 0:
                    raise InvalidInput("The counts of a claim scan are at least 0")
            size = 1
            for binder in block:
                size *= max(0, binder.high - binder.low + 1)
            if self.points != size:
                raise InvalidInput("The points of a claim scan are the product of its range sizes")
            if self.holding + self.failing != self.points:
                raise InvalidInput("The holding and failing points of a claim scan add up to its points")
            names = tuple(binder.name for binder in block)
            most = _table().MAX_EXAMPLES
            for examples, count, what in ((self.first_holding, self.holding, "first holding"),
                                          (self.first_failing, self.failing, "first failing")):
                if type(examples) is not tuple or len(examples) > min(most, count):
                    raise InvalidInput(f"The {what} assignments of a claim scan are a tuple of at most "
                                       f"min({most}, count) assignments")
                previous = None
                for example in examples:
                    budget.tick()
                    values = _assignment(example, names, f"A {what} assignment of a claim scan", budget)
                    if previous is not None and values <= previous:
                        raise InvalidInput(f"The {what} assignments of a claim scan increase strictly in "
                                           "lexicographic order")
                    previous = values


TYPES: dict[str, type] = {"claim": Claim, "claim_node": ClaimNode, "claim_variable": ClaimVariable,
                          "claim_binder": ClaimBinder, "claim_verdict": ClaimVerdict, "claim_scan": ClaimScan}
CHECKER = "mathforge.certify.logic.claims"


def produce(operation, args):
    """(value, evidence) of check_claim or bounded_search, from the kernel mathforge.kernels.claims.engine, which
    validates the arguments and decides or scans the claim.

    The evidence is () but for two verdicts of check_claim. A real_cells verdict has (cuts, samples), the form of
    mathforge.areas.equations.piecewise: cuts the rational roots of the polynomials of the body's sign atoms and
    samples a rational of each cell between the real roots, each a strictly increasing tuple of Rationals. An
    integer_cells verdict without a witness has (breakpoints,), a strictly increasing tuple of ints of the binder's
    domain. The checker builds its own polynomials from the claim and trusts neither tuple beyond what it verifies."""
    from ...kernels.claims import engine  # Kernels load on first use: importing mathforge loads none.
    return engine.produce(operation, args)


def _text(claim: Claim) -> str:
    from ...claims import claim_text
    return claim_text(claim)


def _point(pairs, renderer) -> str:
    return renderer.join((name + " = " + renderer.integer(value) for name, value in pairs), ", ")


def _render_claim(claim, renderer, child):
    """The canonical text of the claim, forall n in 1..3: n > 0; in LaTeX the same as \\text{...}."""
    return renderer.label(_text(claim))


def _render_verdict(verdict, renderer, child):
    """proved by exhaustion: forall n in 1..3: n > 0, refuted by counterexample n = 4: ..., one line; in LaTeX the
    same as \\text{...}. A Rational or a RealAlgebraicRoot of the witness renders as the engine renders it elsewhere,
    through child: x = 3/2 and x = RootOf(t^2 - 2; real_index=1) in text; in LaTeX \\frac{3}{2} and the RootOf
    operator between two \\text{...} parts. An int stays inside the text, so that a verdict whose witness holds ints
    only renders as one \\text{...}, as it always did."""
    output, text = [], [verdict.status, " by ", verdict.method]
    for position, (name, value) in enumerate(verdict.witness):
        text.append((" " if position == 0 else ", ") + name + " = ")
        if type(value) is int:
            text.append(renderer.integer(value))
        elif renderer.latex:
            output += [renderer.label(renderer.join(text)), child(value)]
            text = []
        else:
            text.append(child(value))
    text += [": ", _text(verdict.claim)]
    output.append(renderer.label(renderer.join(text)))
    return renderer.join(output)


def _render_scan(scan, renderer, child):
    """5 points, 2 holding (first n = 2), 3 failing (first n = 1): forall n in 1..5: n % 2 = 0, one line; in LaTeX
    the same as \\text{...}."""
    parts = [renderer.integer(scan.points), " points, ", renderer.integer(scan.holding), " holding"]
    if scan.first_holding:
        parts += [" (first ", _point(scan.first_holding[0], renderer), ")"]
    parts += [", ", renderer.integer(scan.failing), " failing"]
    if scan.first_failing:
        parts += [" (first ", _point(scan.first_failing[0], renderer), ")"]
    parts += [": ", _text(scan.claim)]
    return renderer.label(renderer.join(parts))


RENDER = {Claim: _render_claim, ClaimVerdict: _render_verdict, ClaimScan: _render_scan}
