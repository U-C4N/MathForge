"""Seeded random valid claims for the tests of the logic family.

random_claim(rng, bounded=..., max_nodes=...) draws one valid Claim from a random.Random: every head of the claim
language, nested terms and formulas, quantifiers in the head block and inside the body (also as the right or left
operand of a connective), negative and long integer literals, empty and one-point ranges and, unless bounded, the
domains N, Z, Q and R. It builds the records directly, never through the parser, so that a round trip through
claim_text and parse_claim tests both. The draw respects the record rules: variables are bound and never shadow an
enclosing binder, neg never applies to a literal, and an operand of a head that takes integers only names no
variable bound in Q or R.

The classes that the methods over infinite domains decide have generators of claim text of their own, each drawn
from a random.Random and read by parse_claim (fully parenthesized, so that no precedence is left to chance):

- polynomial_term(rng, names, *, degree=3, integral=False): a term of the class P over names: int literals, decimal
  constants, the names, +, -, *, unary minus, powers with an int literal exponent >= 0 and divisions by a constant
  term of nonzero value (a decimal is one); integral=True gives the class ZP (no division, no decimal). Its
  structural degree bound (a literal 0, a name 1, a sum the greater of its operands', a product their sum, t^e e
  times t's, -t and t / c t's) is at most degree. A term, not a claim: put it in one.
- identity_claim(rng, names, *, holds, quantifier="forall", domain="R", degree=3): "forall <names> in <domain>:
  p = q" (or "exists ...: p != q"), p a polynomial_term and q its expansion into monomials with rational
  coefficients, computed here in plain Python; holds=False adds one monomial to q, so that p - q is no zero
  polynomial.
- rc_body(rng, name="x", *, atoms=3, degree=3) and rc_claim(rng, name="x", *, quantifier="forall", domain="R",
  ...): a body of the class RC(name), and the claim that binds it: and, or, implies, iff, not, true and false over
  exactly atoms sign atoms t rel u, t and u polynomial terms over the name of structural degree at most degree.
- ic_body(rng, name="n", *, atoms=3, degree=2, modulus=6) and ic_claim(rng, name="n", *, quantifier="forall",
  domain="Z", ...): a body of the class IC(name) and its claim; domain is "Z", "N" or a range "lo..hi". Its atoms
  are sign atoms and periodic atoms: c divides a, congruent(a, b, c), is_even(a), is_odd(a) and comparisons of terms
  built from int literals and a % c (a and b in ZP(name), c a nonzero int literal with |c| <= modulus, negative
  ones included), at least one mod in each such comparison.

The sum of the degree bounds of the sign atoms of a body stays within mathforge.trusted.claims.MAX_CELL_DEGREE:
atoms * degree may not exceed it (ValueError).
"""

from __future__ import annotations

from fractions import Fraction
import random

from mathforge.areas.logic.claims import Claim, ClaimBinder, ClaimNode, ClaimVariable
from mathforge.trusted.claims import MAX_CELL_DEGREE

# Heads by what they build and take: (name, arity), arity None for two or more operands.
TERM_HEADS = (("add", 2), ("sub", 2), ("mul", 2), ("div", 2), ("neg", 1), ("pow", 2), ("floordiv", 2), ("mod", 2),
              ("abs", 1), ("min", None), ("max", None), ("floor", 1), ("ceil", 1), ("gcd", None), ("lcm", None),
              ("factorial", 1), ("binomial", 2))
PREDICATE_HEADS = (("eq", 2), ("ne", 2), ("lt", 2), ("le", 2), ("gt", 2), ("ge", 2), ("divides", 2),
                   ("congruent", 3), ("is_prime", 1), ("is_even", 1), ("is_odd", 1), ("is_square", 1),
                   ("is_integer", 1))
CONNECTIVE_HEADS = (("and", 2), ("or", 2), ("implies", 2), ("iff", 2), ("not", 1))
CONSTANT_HEADS = ("true", "false")
QUANTIFIERS = ("forall", "exists")
# The heads whose operands must be integers: no variable bound in Q or R may occur in their operands.
INTEGER_HEADS = frozenset({"floordiv", "mod", "gcd", "lcm", "factorial", "binomial", "divides", "congruent",
                           "is_prime", "is_even", "is_odd", "is_square"})
DOMAINS = ("range", "N", "Z", "Q", "R")
# Variable names: short and long identifiers, and the domain letters, which are names everywhere but after "in".
NAMES = ("a", "b", "c", "k", "m", "n", "p", "q", "x", "y", "z", "t1", "n_2", "alpha", "Q", "R", "N", "Z", "x_y_z")
MAX_BINDERS = 8  # Fewer than the record limit of 16, so that a draw stays small.
MAX_DEPTH = 32  # The record limit, trusted.claims.MAX_DEPTH: a draw ends in leaves there and never goes deeper.


def random_claim(rng: random.Random, *, bounded: bool, max_nodes: int) -> Claim:
    """A valid Claim of at most max_nodes nodes (each ClaimNode, ClaimVariable, int and ClaimBinder counts one).

    bounded=True gives a claim whose every binder ranges over a small integer range (possibly empty), or none at
    all: a finite evaluator decides it. bounded=False also draws N, Z, Q and R. max_nodes is at least 3; up to about
    1,000 nodes the claim's text stays well inside the 16,384 characters of the language.
    """
    if type(max_nodes) is not int or max_nodes < 3:
        raise ValueError("max_nodes is an int of at least 3")
    return Claim(_Draw(rng, bounded).formula(rng.randint(max(3, max_nodes // 4), max_nodes), {}, 1))


class _Draw:
    def __init__(self, rng: random.Random, bounded: bool) -> None:
        self.rng = rng
        self.bounded = bounded
        self.binders = 0

    def split(self, total: int, parts: int) -> list[int]:
        """total >= parts as a random sum of parts positive ints."""
        cuts = sorted(self.rng.sample(range(1, total), parts - 1)) if parts > 1 else []
        bounds = [0, *cuts, total]
        return [bounds[i + 1] - bounds[i] for i in range(parts)]

    def literal(self) -> int:
        roll = self.rng.random()
        if roll < 0.7:
            return self.rng.randint(-12, 12)
        if roll < 0.9:
            return self.rng.randint(-10 ** 6, 10 ** 6)
        return self.rng.choice((-1, 1)) * self.rng.randint(10 ** 20, 10 ** 40)

    def stop(self, budget: int, depth: int, least: int) -> bool:
        """Whether to end a branch in a leaf: always below least nodes or at MAX_DEPTH, rarely while the budget is
        large, so that a claim uses most of its budget."""
        if budget < least or depth >= MAX_DEPTH:
            return True
        return self.rng.random() < (0.25 if budget < 8 else 0.03)

    def term(self, budget: int, scope: dict[str, str], depth: int, integer: bool) -> object:
        """A term of at most budget nodes; integer=True keeps out the variables bound in Q or R."""
        names = [name for name, domain in scope.items() if not integer or domain not in ("Q", "R")]
        if self.stop(budget, depth, 2):
            if names and self.rng.random() < 0.55:
                return ClaimVariable(self.rng.choice(names))
            return self.literal()
        head, arity = self.rng.choice(TERM_HEADS)
        if arity is None:
            arity = self.rng.randint(2, 4)
        if budget - 1 < arity:
            head, arity = "neg", 1
        operands = [self.term(share, scope, depth + 1, integer or head in INTEGER_HEADS)
                    for share in self.split(budget - 1, arity)]
        if head == "neg" and type(operands[0]) is int:  # neg of a literal is no canonical form: write the literal.
            return -operands[0]
        return ClaimNode(head, tuple(operands))

    def binder(self, quantifier: str, scope: dict[str, str]) -> ClaimBinder:
        name = self.rng.choice([name for name in NAMES if name not in scope])
        domain = "range" if self.bounded else self.rng.choice(DOMAINS)
        if domain != "range":
            return ClaimBinder(quantifier, name, domain)
        low = self.rng.randint(-4, 4) if self.rng.random() < 0.9 else self.rng.randint(-10 ** 12, 10 ** 12)
        return ClaimBinder(quantifier, name, "range", low, low + self.rng.randint(-2, 3))

    def formula(self, budget: int, scope: dict[str, str], depth: int) -> ClaimNode:
        """A formula of at most budget nodes."""
        roll = self.rng.random()
        if self.stop(budget, depth, 3):
            if budget >= 2 and depth < MAX_DEPTH and self.rng.random() < 0.5:
                return ClaimNode("is_integer", (self.term(budget - 1, scope, depth + 1, False),))
            return ClaimNode(self.rng.choice(CONSTANT_HEADS), ())
        if roll < 0.2 and self.binders < MAX_BINDERS and len(scope) < len(NAMES):
            quantifier = self.rng.choice(QUANTIFIERS)
            binder = self.binder(quantifier, scope)
            self.binders += 1
            inner = dict(scope)
            inner[binder.name] = binder.domain
            return ClaimNode(quantifier, (binder, self.formula(budget - 2, inner, depth + 1)))
        if roll < 0.5:
            head, arity = self.rng.choice(CONNECTIVE_HEADS)
            if budget - 1 < arity:
                head, arity = "not", 1
            return ClaimNode(head, tuple(self.formula(share, scope, depth + 1)
                                         for share in self.split(budget - 1, arity)))
        if roll < 0.52:
            return ClaimNode(self.rng.choice(CONSTANT_HEADS), ())
        head, arity = self.rng.choice(PREDICATE_HEADS)
        if budget - 1 < arity:
            head, arity = "is_integer", 1
        return ClaimNode(head, tuple(self.term(share, scope, depth + 1, head in INTEGER_HEADS)
                                     for share in self.split(budget - 1, arity)))


# The generators of the classes over infinite domains. A term is a tuple tree: ("int", v), ("decimal", text, value),
# ("name", name), ("add" | "sub" | "mul" | "div" | "mod", left, right), ("neg", operand), ("pow", base, exponent).
DECIMALS = ("0.5", "0.25", "1.5", "2.75", "0.125", "3.2", "0.04")
RELATIONS = ("=", "!=", "<", "<=", ">", ">=")
_SYMBOLS = {"add": "+", "sub": "-", "mul": "*", "div": "/", "mod": "%"}


def _text(tree: tuple) -> str:
    """The claim text of a term tree, every composite in parentheses."""
    kind = tree[0]
    if kind == "int":
        return str(tree[1]) if tree[1] >= 0 else f"({tree[1]})"
    if kind in ("decimal", "name"):
        return tree[1]
    if kind == "neg":
        return f"-({_text(tree[1])})"
    if kind == "pow":
        return f"({_text(tree[1])})^{tree[2]}"
    return f"({_text(tree[1])} {_SYMBOLS[kind]} {_text(tree[2])})"


def _value(tree: tuple) -> Fraction:
    """The exact value of a term tree without names."""
    kind = tree[0]
    if kind == "int":
        return Fraction(tree[1])
    if kind == "decimal":
        return tree[2]
    if kind == "neg":
        return -_value(tree[1])
    if kind == "pow":
        return _value(tree[1]) ** tree[2]
    left, right = _value(tree[1]), _value(tree[2])
    if kind == "add":
        return left + right
    if kind == "sub":
        return left - right
    if kind == "mul":
        return left * right
    return left / right  # div: its divisor is never zero


def _leaf(rng: random.Random, names: tuple[str, ...], degree: int, integral: bool) -> tuple:
    roll = rng.random()
    if names and degree >= 1 and roll < 0.5:
        return ("name", rng.choice(names))
    if not integral and roll < 0.62:
        text = rng.choice(DECIMALS)
        return ("decimal", text, Fraction(text))  # A decimal string is read exactly: 0.04 is 1/25.
    return ("int", rng.randint(-9, 9))


def _term(rng: random.Random, names: tuple[str, ...], degree: int, depth: int, integral: bool) -> tuple:
    """A term tree of the class P over names (ZP when integral) of structural degree bound at most degree."""
    roll = rng.random()
    if depth <= 0 or roll < 0.3:
        return _leaf(rng, names, degree, integral)
    if roll < 0.5:
        return (rng.choice(("add", "sub")), _term(rng, names, degree, depth - 1, integral),
                _term(rng, names, degree, depth - 1, integral))
    if roll < 0.68:
        share = rng.randint(0, degree)
        return ("mul", _term(rng, names, share, depth - 1, integral),
                _term(rng, names, degree - share, depth - 1, integral))
    if roll < 0.8:
        exponent = rng.randint(0, 3)
        return ("pow", _term(rng, names, degree // exponent if exponent else degree, depth - 1, integral), exponent)
    if roll < 0.88 or integral:
        operand = _term(rng, names, degree, depth - 1, integral)
        return ("int", -operand[1]) if operand[0] == "int" else ("neg", operand)
    return ("div", _term(rng, names, degree, depth - 1, integral), _constant(rng, depth - 1))


def _constant(rng: random.Random, depth: int) -> tuple:
    """A term tree without names whose value is not zero: a divisor of the class P."""
    while True:
        tree = _term(rng, (), 0, depth, False)
        if _value(tree) != 0:
            return tree


def polynomial_term(rng: random.Random, names, *, degree: int = 3, integral: bool = False) -> str:
    """The text of a random term of the class P over names (ZP when integral): see the module docstring."""
    if type(degree) is not int or degree < 0:
        raise ValueError("degree is an int of at least 0")
    return _text(_term(rng, tuple(names), degree, 4, integral))


def _expand(tree: tuple, names: tuple[str, ...]) -> dict[tuple[int, ...], Fraction]:
    """The polynomial of a term tree of the class P: {exponents of the names: nonzero coefficient}."""
    kind, zero = tree[0], (0,) * len(names)
    if kind in ("int", "decimal"):
        value = Fraction(tree[1]) if kind == "int" else tree[2]
        return {zero: value} if value else {}
    if kind == "name":
        exponents = [0] * len(names)
        exponents[names.index(tree[1])] = 1
        return {tuple(exponents): Fraction(1)}
    if kind == "neg":
        return {key: -value for key, value in _expand(tree[1], names).items()}
    if kind == "div":
        divisor = _value(tree[2])
        return {key: value / divisor for key, value in _expand(tree[1], names).items()}
    if kind == "pow":
        result, base = {zero: Fraction(1)}, _expand(tree[1], names)
        for _ in range(tree[2]):
            result = _product(result, base)
        return result
    left, right = _expand(tree[1], names), _expand(tree[2], names)
    if kind == "mul":
        return _product(left, right)
    sign = 1 if kind == "add" else -1
    total = dict(left)
    for key, value in right.items():
        total[key] = total.get(key, Fraction(0)) + sign * value
    return {key: value for key, value in total.items() if value}


def _product(left: dict, right: dict) -> dict:
    total: dict[tuple[int, ...], Fraction] = {}
    for a, x in left.items():
        for b, y in right.items():
            key = tuple(i + j for i, j in zip(a, b))
            total[key] = total.get(key, Fraction(0)) + x * y
    return {key: value for key, value in total.items() if value}


def _monomials(polynomial: dict, names: tuple[str, ...]) -> str:
    """The text of a polynomial as a sum of monomials (c) * x^a * y^b, in sorted order; 0 for the zero polynomial."""
    parts = []
    for exponents in sorted(polynomial):
        value = polynomial[exponents]
        coefficient = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        factors = [f"({coefficient})"] + [f"{name}^{power}" for name, power in zip(names, exponents) if power]
        parts.append(" * ".join(factors))
    return " + ".join(parts) or "0"


def identity_claim(rng: random.Random, names, *, holds: bool, quantifier: str = "forall", domain: str = "R",
                   degree: int = 3) -> str:
    """The text of a claim p = q over names (p != q under exists): see the module docstring."""
    names = tuple(names)
    tree = _term(rng, names, degree, 4, False)
    polynomial = _expand(tree, names)
    if not holds:
        exponents = [0] * len(names)
        for _ in range(rng.randint(0, degree)):
            exponents[rng.randrange(len(names))] += 1
        key = tuple(exponents)
        polynomial[key] = polynomial.get(key, Fraction(0)) + 1
        polynomial = {key: value for key, value in polynomial.items() if value}
    relation = "=" if quantifier == "forall" else "!="
    return f"{quantifier} {', '.join(names)} in {domain}: {_text(tree)} {relation} {_monomials(polynomial, names)}"


def _check_size(atoms: int, degree: int) -> None:
    if type(atoms) is not int or atoms < 1 or type(degree) is not int or degree < 0:
        raise ValueError("atoms is an int of at least 1 and degree an int of at least 0")
    if atoms * degree > MAX_CELL_DEGREE:
        raise ValueError(f"atoms * degree is at most MAX_CELL_DEGREE, {MAX_CELL_DEGREE}")


def _formula(rng: random.Random, atoms: list[str]) -> str:
    """A random formula of and, or, implies, iff and not over the atom texts, each used once, in order; now and then
    joined with true or false."""
    parts = [f"(not {atom})" if rng.random() < 0.2 else atom for atom in atoms]
    while len(parts) > 1:
        index = rng.randrange(len(parts) - 1)
        connective = rng.choice(("and", "or", "implies", "iff"))
        parts[index:index + 2] = [f"({parts[index]} {connective} {parts[index + 1]})"]
    if rng.random() < 0.1:
        return f"({parts[0]} {rng.choice(('and', 'or'))} {rng.choice(('true', 'false'))})"
    return parts[0]


def _sign_atom(rng: random.Random, name: str, degree: int) -> str:
    left, right = (_text(_term(rng, (name,), degree, 3, False)) for _ in range(2))
    return f"({left} {rng.choice(RELATIONS)} {right})"


def rc_body(rng: random.Random, name: str = "x", *, atoms: int = 3, degree: int = 3) -> str:
    """The text of a body of the class RC(name): see the module docstring."""
    _check_size(atoms, degree)
    return _formula(rng, [_sign_atom(rng, name, degree) for _ in range(atoms)])


def rc_claim(rng: random.Random, name: str = "x", *, quantifier: str = "forall", domain: str = "R", atoms: int = 3,
             degree: int = 3) -> str:
    """quantifier name in domain: rc_body(...)."""
    return f"{quantifier} {name} in {domain}: {rc_body(rng, name, atoms=atoms, degree=degree)}"


def _modulus(rng: random.Random, modulus: int) -> int:
    return rng.choice((-1, 1)) * rng.randint(1, modulus)


def _periodic(rng: random.Random, name: str, degree: int, modulus: int, depth: int, need_mod: bool) -> tuple:
    """A term tree of the class PER: int literals and a % c (a in ZP(name), c a nonzero literal) joined by add, sub,
    mul, neg and pow; with need_mod it holds at least one mod."""
    roll = rng.random()
    if depth <= 0 or roll < 0.5:
        if need_mod or rng.random() < 0.5:
            return ("mod", _term(rng, (name,), degree, 2, True), ("int", _modulus(rng, modulus)))
        return ("int", rng.randint(-9, 9))
    if roll < 0.8:
        first = rng.random() < 0.5
        return (rng.choice(("add", "sub", "mul")), _periodic(rng, name, degree, modulus, depth - 1, need_mod and first),
                _periodic(rng, name, degree, modulus, depth - 1, need_mod and not first))
    if roll < 0.9:
        operand = _periodic(rng, name, degree, modulus, depth - 1, need_mod)
        return ("int", -operand[1]) if operand[0] == "int" else ("neg", operand)
    return ("pow", _periodic(rng, name, degree, modulus, depth - 1, need_mod), rng.randint(0, 3))


def _periodic_atom(rng: random.Random, name: str, degree: int, modulus: int) -> str:
    roll = rng.random()
    first = _text(_term(rng, (name,), degree, 3, True))
    if roll < 0.2:
        return f"({_text(('int', _modulus(rng, modulus)))} divides {first})"
    if roll < 0.4:
        second = _text(_term(rng, (name,), degree, 3, True))
        return f"congruent({first}, {second}, {_modulus(rng, modulus)})"
    if roll < 0.55:
        return f"{rng.choice(('is_even', 'is_odd'))}({first})"
    left = _periodic(rng, name, degree, modulus, 2, True)
    right = _periodic(rng, name, degree, modulus, 1, False)
    if rng.random() < 0.5:
        left, right = right, left
    return f"({_text(left)} {rng.choice(RELATIONS)} {_text(right)})"


def ic_body(rng: random.Random, name: str = "n", *, atoms: int = 3, degree: int = 2, modulus: int = 6) -> str:
    """The text of a body of the class IC(name): see the module docstring."""
    _check_size(atoms, degree)
    if type(modulus) is not int or modulus < 1:
        raise ValueError("modulus is an int of at least 1")
    return _formula(rng, [_sign_atom(rng, name, degree) if rng.random() < 0.4
                          else _periodic_atom(rng, name, degree, modulus) for _ in range(atoms)])


def ic_claim(rng: random.Random, name: str = "n", *, quantifier: str = "forall", domain: str = "Z", atoms: int = 3,
             degree: int = 2, modulus: int = 6) -> str:
    """quantifier name in domain: ic_body(...); domain is "Z", "N" or a range "lo..hi"."""
    return (f"{quantifier} {name} in {domain}: "
            f"{ic_body(rng, name, atoms=atoms, degree=degree, modulus=modulus)}")
