"""Exporters of the polynomial and equation operations (v0.10, Lean bridge; Task 7 of docs/v0.10/stage-1-lean.md).

Polynomial identities are stated over ℚ and solution sets over ℝ, with the variables bound by the theorem: first the
variables that the request names (variable, variables, for_, or the variable of f), in the request's order, then any
other free symbol of the written values in the order of lean_symbols. The request's expressions are written with
lean_expr, Polynomial objects with lean_poly, and an operand of * or ^ that is not a name, a number or a parenthesized
term is put in parentheses. An equation whose two sides name no symbol gets the ascription ": ℚ" on its left side, so
that Lean does not read it over ℕ.

    expand                (x : ℚ) : <expression> = <value>                                        ring
    expand_multivariate   (x y … : ℚ) : <expression> = <value>                                    ring
    factor                (x : ℚ) : f = c * (g₁) * (g₂) ^ m₂ * …   (a multiplicity 1 is not written)   ring
    poly_divmod           (x : ℚ) : f = (g) * (q) + (r)                                           ring
    poly_xgcd, poly_gcd   (x : ℚ) : (s) * (f) + (t) * (g) = d,  f = (d) * (f₁),  g = (d) * (g₁)     ring
    real_roots            (x : ℝ) : p = 0 ↔ x = r₁ ∨ … ∨ x = rₖ                                    the root script
    solve, finite set     (x : ℝ) : lhs = rhs ↔ x = r₁ ∨ … ∨ x = rₖ                                the root script
    solve, empty set      (x : ℝ) : lhs ≠ rhs   (lhs - rhs of degree two)          nlinarith [sq_nonneg (x + b / (2a))]

The gcd theorems: the cofactors f₁ = f / d and g₁ = g / d are derived here by exact division, and a d that does not
divide f and g is refused (out_of_scope); a theorem whose statement repeats an earlier one (f = g) is written once.
poly_gcd takes s and t from its certificate (the evidence). The identities hold for every associate c * d with the
cofactors c * s and c * t, so they make d a greatest common divisor but not the monic one that MathForge returns:
every gcd theorem names that normalization in not_proved, and so does poly_xgcd of f = g = 0 for s = t = 0, which the
identities leave open there. A zero divisor of poly_divmod is out of scope.

The root theorem rests on the identity lhs - rhs = c * (x - r₁) ^ m₁ * … * (x - rₖ) ^ mₖ, which the exporter checks with
exact rational arithmetic: real_roots takes the multiplicities from the value, whose records must list each root once,
in increasing order (otherwise out_of_scope), and solve finds them by dividing by x - rᵢ as often as it goes. An
identity that does not hold (an irrational root, a factor without real roots such as the x ^ 2 + 1 that x ^ 3 + x
leaves, a wrong root) is refused as out_of_scope. The script states that the product, nested
to the right, is zero (linear_combination with the factor 1 / c), splits it with mul_eq_zero and pow_eq_zero_iff into
exactly the disjunction of the statement, closes every branch with linear_combination, and proves the converse with
rintro, one rfl pattern per root, and norm_num (for one root without "<;>", which Mathlib's linter flags when a single
goal is focused). Its hypotheses are h, h0, h1, …; a variable with one of those names, or with the name of a lemma or
tactic of the scripts, is renamed (lean_variable_names, reserved).

Out of scope: irrational or algebraic roots (Sqrt, RealAlgebraicRoot), UniversalSet, interval sets, inequalities,
equations with a symbol other than the unknown or with an unknown that has a domain or assumptions, polynomials whose
real roots do not account for their whole degree (no real root at all included), an empty solution set of an equation
that is not of degree two, any node without a Lean form (Sqrt, a negative exponent, a RationalFunction), and a request
without one of the operation's arguments.

Too large: a statement above one of the limits below, which keep every theorem within about 20 seconds of Lean's time.
Every statement is also held to MAX_POWERS, whatever its operation, because Lean spends its default heartbeats on the
elaboration of a statement with many powers before the proof begins, and a theorem cannot raise them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import comb
from typing import Any

from ...contracts import EmptySet, Eq, FiniteSet
from ...model import Add, Domain, Mul, Pow, Rational, Symbol
from ...polynomial import Polynomial
from . import (Exporter, LeanTheorem, NotExportable, binders, lean_expr, lean_poly, lean_rat, lean_symbols,
               lean_variable_names, tactic, theorem)

# The limits, measured with Lean 4.36.0 and Mathlib v4.36.0 under the load of other compiles; every measured theorem
# inside them took at most about 17 seconds of Lean's time (docs/v0.10/notes/algebra.md). MAX_POWERS binds every
# statement: Lean elaborates a statement in time that grows with the square of the powers (x ^ k) it writes, and a
# statement of 136 powers ran out of Lean's default 200000 heartbeats before any proof began, whatever its numbers.
MAX_POWERS = 110             # every statement: the powers it writes (110 powers: about 13 seconds of elaboration)
MAX_DEGREE = 60              # expand, factor, poly_divmod, poly_xgcd, poly_gcd: the degree of every polynomial
MAX_EXPANSION = 500          # expand: the monomials of the expression before anything cancels (an upper bound)
MAX_TERMS = 120              # expand_multivariate: the terms of the value, and the monomials of the expression
MAX_TOTAL_DEGREE = 40        # expand_multivariate: the total degree of the expression and of the value
MAX_EXPANSION_WORK = 130000  # expand, expand_multivariate: the digits of the terms of the expression, each expanded,
#                              times the number of those terms that expand to a sum (_expansion_work)
MAX_IDENTITY_DIGITS = 60000  # a ring identity: the decimal digits of all its numbers together
MAX_ROOT_DEGREE = 40         # real_roots and solve: the degree of lhs - rhs (a root theorem of 40 roots: 16 seconds)
MAX_ROOT_DIGITS = 55000      # a root theorem: the decimal digits of lhs - rhs (dense) and of the roots together

_RATIONALS = "ℚ"
_REALS = "ℝ"
# Every lowercase identifier that a proof script of this module writes; a variable with one of these names is renamed.
_PROOF_WORDS = ("constructor", "exact", "h", "intro", "linear_combination", "mul_eq_zero", "nlinarith", "norm_num",
                "pow_eq_zero_iff", "rcases", "rfl", "ring", "rintro", "sq_nonneg", "with")
# What a gcd value claims beyond its three identities (_gcd_theorems)
_NOT_MONIC = "d being monic (leading coefficient 1), which the identities do not imply"
_NOT_ZERO_COFACTORS = "s and t being zero, which the identities do not imply when f and g are zero"


class _Limit(Exception):
    """Raised inside a bound computation that has already passed its limit."""


# --- Exact polynomials: lists of Fraction in ascending degree, without trailing zeros ---------------------------------


def _number(value: Any) -> Fraction | None:
    if type(value) is int:
        return Fraction(value)
    if type(value) is Rational:
        return Fraction(value.numerator, value.denominator)
    return None


def _trim(coefficients: list[Fraction]) -> list[Fraction]:
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()
    return coefficients


def _add(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    size = max(len(first), len(second))
    return _trim([(first[i] if i < len(first) else 0) + (second[i] if i < len(second) else 0) for i in range(size)])


def _multiply(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    if not first or not second:
        return []
    product = [Fraction(0)] * (len(first) + len(second) - 1)
    for i, a in enumerate(first):
        if a:
            for j, b in enumerate(second):
                product[i + j] += a * b
    return _trim(product)


def _divide(dividend: Sequence[Fraction], divisor: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    """Quotient and remainder of a division by a nonzero polynomial."""
    remainder = list(dividend)
    quotient = [Fraction(0)] * max(len(dividend) - len(divisor) + 1, 0)
    while remainder and len(remainder) >= len(divisor):
        shift = len(remainder) - len(divisor)
        factor = remainder[-1] / divisor[-1]
        quotient[shift] = factor
        for index, coefficient in enumerate(divisor):
            remainder[shift + index] -= factor * coefficient
        _trim(remainder)
    return _trim(quotient), remainder


def _coefficients(value: Any, uid: str) -> list[Fraction]:
    """The coefficients of a polynomial in the symbol with this uid: a Polynomial, or an expression of numbers, that
    symbol, sums, products and powers. Another symbol or any other node is out of scope. The caller bounds the
    degree first (_degree), so no power is expanded beyond the limits."""
    number = _number(value)
    if number is not None:
        return _trim([number])
    kind = type(value)
    if kind is Polynomial:
        coefficients = [_number(item) for item in value.coefficients]
        if None in coefficients:
            raise NotExportable("out_of_scope", "a polynomial coefficient is not an exact rational")
        coefficients = _trim(coefficients)
        if len(coefficients) > 1 and value.variable.uid != uid:
            raise NotExportable("out_of_scope", "the polynomials do not share one variable")
        return coefficients
    if kind is Symbol:
        if value.uid != uid:
            raise NotExportable("out_of_scope", "the expression has a symbol other than the variable")
        return [Fraction(0), Fraction(1)]
    if kind is Add:
        total: list[Fraction] = []
        for term in value.terms:
            total = _add(total, _coefficients(term, uid))
        return total
    if kind is Mul:
        product = [Fraction(1)]
        for item in value.factors:
            product = _multiply(product, _coefficients(item, uid))
        return product
    if kind is Pow:
        base, power = _coefficients(value.base, uid), [Fraction(1)]
        for _ in range(_exponent(value)):
            power = _multiply(power, base)
        return power
    raise NotExportable("out_of_scope", f"{kind.__name__} has no Lean form here")


def _as_polynomial(coefficients: Sequence[Fraction], variable: Symbol) -> Polynomial:
    return Polynomial(tuple(Rational(item.numerator, item.denominator) for item in coefficients) or (Rational(0),),
                      variable)


def _length(polynomial: Polynomial) -> int:
    """The number of coefficients up to the last nonzero one (0 for the zero polynomial)."""
    return len(_coefficients(polynomial, polynomial.variable.uid))


# --- Sizes ------------------------------------------------------------------------------------------------------------


def _exponent(node: Pow) -> int:
    if type(node.exponent) is not int or node.exponent < 0:
        raise NotExportable("out_of_scope", "only nonnegative integer exponents are written")
    return node.exponent


def _degree(node: Any, uid: str | None = None) -> int:
    """An upper bound of the degree of an expression or a Polynomial (the total degree, or the degree in the symbol
    with this uid), found without expanding anything; a node without a Lean form is out of scope."""
    if _number(node) is not None:
        return 0
    kind = type(node)
    if kind is Symbol:
        return 1 if uid is None or node.uid == uid else 0
    if kind is Add:
        return max(_degree(term, uid) for term in node.terms)
    if kind is Mul:
        return sum(_degree(item, uid) for item in node.factors)
    if kind is Pow:
        return _exponent(node) * _degree(node.base, uid)
    if kind is Polynomial:
        return max(_length(node) - 1, 0) if uid is None or node.variable.uid == uid else 0
    raise NotExportable("out_of_scope", f"{kind.__name__} has no Lean form here")


def _monomials(node: Any, univariate: bool, limit: int) -> int:
    """An upper bound of the monomials that ring writes out for an expression: the terms of a sum add up, a product
    or a power has at most as many as its expansion without cancellation, and in one variable a product or a power
    of degree d has at most d + 1. Raises _Limit above the limit."""
    if _number(node) is not None or type(node) is Symbol:
        found = 1
    elif type(node) is Polynomial:
        found = sum(1 for item in node.coefficients if _number(item))
    elif type(node) is Add:
        found = sum(_monomials(term, univariate, limit) for term in node.terms)
    else:
        if type(node) is Mul:
            found = 1
            for item in node.factors:
                found *= _monomials(item, univariate, limit)
        elif type(node) is Pow:
            exponent = _exponent(node)
            found = comb(_monomials(node.base, univariate, limit) + exponent - 1, exponent) if exponent else 1
        else:
            raise NotExportable("out_of_scope", f"{type(node).__name__} has no Lean form here")
        if univariate:
            found = min(found, _degree(node) + 1)
    if found > limit:
        raise _Limit
    return found


def _expanded(node: Any) -> dict[tuple[tuple[str, int], ...], Fraction]:
    """The expansion of an expression as a map from monomials (pairs of symbol uid and exponent, sorted) to nonzero
    coefficients. The caller bounds the monomials first (_monomials), so nothing grows beyond the limits."""
    number = _number(node)
    if number is not None:
        return {(): number} if number else {}
    kind = type(node)
    if kind is Symbol:
        return {((node.uid, 1),): Fraction(1)}
    if kind is Polynomial:
        return {(((node.variable.uid, power),) if power else ()): coefficient
                for power, coefficient in enumerate(_coefficients(node, node.variable.uid)) if coefficient}
    if kind is Add:
        total: dict[tuple[tuple[str, int], ...], Fraction] = {}
        for term in node.terms:
            for monomial, coefficient in _expanded(term).items():
                total[monomial] = total.get(monomial, Fraction(0)) + coefficient
        return {monomial: coefficient for monomial, coefficient in total.items() if coefficient}
    if kind is Mul:
        product = {(): Fraction(1)}
        for item in node.factors:
            product = _product(product, _expanded(item))
        return product
    if kind is Pow:
        base, power = _expanded(node.base), {(): Fraction(1)}
        for _ in range(_exponent(node)):
            power = _product(power, base)
        return power
    raise NotExportable("out_of_scope", f"{kind.__name__} has no Lean form here")


def _product(first: Mapping[tuple[tuple[str, int], ...], Fraction],
             second: Mapping[tuple[tuple[str, int], ...], Fraction]) -> dict[tuple[tuple[str, int], ...], Fraction]:
    product: dict[tuple[tuple[str, int], ...], Fraction] = {}
    for left, a in first.items():
        for right, b in second.items():
            exponents = dict(left)
            for uid, exponent in right:
                exponents[uid] = exponents.get(uid, 0) + exponent
            monomial = tuple(sorted(exponents.items()))
            product[monomial] = product.get(monomial, Fraction(0)) + a * b
    return {monomial: coefficient for monomial, coefficient in product.items() if coefficient}


def _expansion_work(expression: Any) -> tuple[int, int]:
    """The measure of the work of ring on a sum of products and powers: the digits of the coefficients of every term
    of the sum, each expanded on its own, and the number of terms that expand to more than one monomial. Lean's time
    grows with the first, and with the square of the second when the numbers are large."""
    terms = list(expression.terms) if type(expression) is Add else [expression]
    digits = sums = 0
    for term in terms:
        expansion = _expanded(term)
        digits += _digits(list(expansion.values()))
        sums += len(expansion) > 1
    return digits, sums


def _check_expansion(expression: Any) -> None:
    digits, sums = _expansion_work(expression)
    if digits * max(sums, 1) > MAX_EXPANSION_WORK:
        raise NotExportable("too_large", f"the terms of the expression expand to {sums} sums with numbers of {digits} "
                                         f"digits; {digits} times {max(sums, 1)} is above the limit "
                                         f"{MAX_EXPANSION_WORK}")


def _decimal_digits(number: int) -> int:
    """The decimal digits of a nonnegative int (an estimate within one above 4000 digits, where str() refuses)."""
    if number.bit_length() < 13000:
        return len(str(number))
    return int(number.bit_length() * 0.30102999566398120) + 1


def _digits(*values: Any) -> int:
    """The decimal digits of every number in the values together (tuples, lists, polynomials and expressions are
    searched): the measure of the work that ring and norm_num do on the numbers."""
    count, pending = 0, list(values)
    while pending:
        current = pending.pop()
        number = current if type(current) is Fraction else _number(current)
        if number is not None:
            count += _decimal_digits(abs(number.numerator))
            if number.denominator != 1:
                count += _decimal_digits(number.denominator)
        elif type(current) is Polynomial:
            pending.extend(current.coefficients)
        elif type(current) is Add:
            pending.extend(current.terms)
        elif type(current) is Mul:
            pending.extend(current.factors)
        elif type(current) is Pow:
            pending.append(current.base)
        elif type(current) in (tuple, list):
            pending.extend(current)
    return count


def _check_digits(limit: int, *values: Any) -> None:
    count = _digits(*values)
    if count > limit:
        raise NotExportable("too_large", f"the numbers of the theorem have {count} digits together; the limit is "
                                         f"{limit}")


def _check_root_digits(written: Sequence[Any], polynomial: Sequence[Fraction],
                       roots: Sequence[tuple[Fraction, int]]) -> None:
    """The digits of a root theorem: those of the roots, and the larger of those of the sides as written and those of
    their dense form lhs - rhs, which linear_combination expands even when the sides are written factored."""
    count = max(_digits(*written), _digits(polynomial)) + _digits([root for root, _ in roots])
    if count > MAX_ROOT_DIGITS:
        raise NotExportable("too_large", f"the numbers of the theorem have {count} digits together; the limit is "
                                         f"{MAX_ROOT_DIGITS}")


def _check_degree(degree: int, limit: int, what: str = "degree") -> None:
    if degree > limit:
        raise NotExportable("too_large", f"{what} {degree} is above the limit {limit}")


def _theorem(operation: str, statement: str, proof: str, proves: str,
             not_proved: Sequence[str] = ()) -> LeanTheorem:
    """theorem(...), refused as too_large when the statement writes more than MAX_POWERS powers."""
    powers = statement.count(" ^ ")
    if powers > MAX_POWERS:
        raise NotExportable("too_large", f"the statement writes {powers} powers; the limit is {MAX_POWERS}")
    return theorem(operation, statement, proof, proves, not_proved)


# --- Text -------------------------------------------------------------------------------------------------------------


def _atomic(text: str) -> bool:
    """Whether a text stands as an operand of * or ^ without parentheses: a name, a nonnegative integer, or one term
    that a single pair of parentheses encloses."""
    if text.isidentifier() or text.isdigit():
        return True
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for index, character in enumerate(text):
        depth += (character == "(") - (character == ")")
        if depth == 0 and index != len(text) - 1:
            return False
    return True


def _operand(text: str) -> str:
    return text if _atomic(text) else f"({text})"


def _names(first: Sequence[Any], values: Sequence[Any], reserved: Sequence[str] = ()) -> tuple[list[Symbol],
                                                                                                dict[str, str]]:
    """The symbols to bind, in order (the request's variables, then the other free symbols of the values in the
    order of lean_symbols), and their Lean names."""
    ordered: list[Symbol] = []
    for item in (*first, *lean_symbols(*values)):
        if type(item) is not Symbol:
            raise NotExportable("out_of_scope", "a variable is not a Symbol")
        if all(item.uid != known.uid for known in ordered):
            ordered.append(item)
    return ordered, lean_variable_names(ordered, reserved=(*_PROOF_WORDS, *reserved))


def _write(value: Any, names: Mapping[str, str]) -> str:
    """The Lean text of an expression or a Polynomial (a constant polynomial names no variable, so any name does)."""
    if type(value) is Polynomial:
        return lean_poly(value, names.get(value.variable.uid, "x"))
    return lean_expr(value, names)


def _equation(left: str, right: str, values: Sequence[Any]) -> str:
    """left = right; the left side is ascribed ": ℚ" when the text of none of the values names a symbol."""
    return f"{left} = {right}" if lean_symbols(*values) else f"({left} : {_RATIONALS}) = {right}"


def _head(ordered: Sequence[Symbol], names: Mapping[str, str], lean_type: str) -> str:
    return f" {binders([names[item.uid] for item in ordered], lean_type)} : "


def _count(number: int, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


def _terms(value: Any) -> int:
    return len(value.terms) if type(value) is Add else 1


def _argument(arguments: Mapping[str, Any], name: str) -> Any:
    if name not in arguments:
        raise NotExportable("out_of_scope", f"the request has no argument {name}")
    return arguments[name]


def _polynomial(value: Any, what: str) -> Polynomial:
    if type(value) is not Polynomial:
        raise NotExportable("out_of_scope", f"{what} is not a Polynomial")
    return value


def _operands(arguments: Mapping[str, Any]) -> tuple[Polynomial, Polynomial]:
    """The polynomials f and g of the request."""
    return _polynomial(_argument(arguments, "f"), "f"), _polynomial(_argument(arguments, "g"), "g")


def _univariate(polynomials: Sequence[Polynomial], *others: Any) -> None:
    """The degree and digit limits of a ring identity between univariate polynomials."""
    _check_degree(max(_length(item) - 1 for item in polynomials), MAX_DEGREE)
    _check_digits(MAX_IDENTITY_DIGITS, *polynomials, *others)


# --- Polynomial identities --------------------------------------------------------------------------------------------


def expand(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    expression, variable = _argument(arguments, "expression"), _argument(arguments, "variable")
    if type(variable) is not Symbol:
        raise NotExportable("out_of_scope", "the variable is not a Symbol")
    _check_degree(max(_degree(expression), _degree(value)), MAX_DEGREE)
    univariate = all(item.uid == variable.uid for item in lean_symbols(expression))
    try:
        _monomials(expression, univariate, MAX_EXPANSION)
    except _Limit:
        raise NotExportable("too_large", f"the expression expands to more than {MAX_EXPANSION} monomials") from None
    _check_digits(MAX_IDENTITY_DIGITS, expression, value)
    _check_expansion(expression)
    ordered, names = _names((variable,), (expression, value))
    statement = _head(ordered, names, _RATIONALS) + _equation(_write(expression, names), lean_expr(value, names),
                                                              (expression, value))
    return (_theorem("expand", statement, tactic("ring"),
                     f"for every rational {names[variable.uid]}, the expression equals its expansion of "
                     f"{_count(_terms(value), 'term')}"),)


def expand_multivariate(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    expression, variables = _argument(arguments, "expression"), _argument(arguments, "variables")
    if type(variables) is not tuple or not variables:
        raise NotExportable("out_of_scope", "the variables are not a nonempty tuple")
    _check_degree(max(_degree(expression), _degree(value)), MAX_TOTAL_DEGREE, "total degree")
    _check_degree(_terms(value), MAX_TERMS, "the number of terms")
    try:
        _monomials(expression, False, MAX_TERMS)
    except _Limit:
        raise NotExportable("too_large", f"the expression expands to more than {MAX_TERMS} monomials") from None
    _check_digits(MAX_IDENTITY_DIGITS, expression, value)
    _check_expansion(expression)
    ordered, names = _names(variables, (expression, value))
    statement = _head(ordered, names, _RATIONALS) + _equation(lean_expr(expression, names), lean_expr(value, names),
                                                              (expression, value))
    listed = ", ".join(names[item.uid] for item in ordered)
    return (_theorem("expand_multivariate", statement, tactic("ring"),
                     f"for all rational {listed}, the expression equals its expansion of "
                     f"{_count(_terms(value), 'term')}"),)


def factor(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    f = _polynomial(_argument(arguments, "f"), "f")
    coefficient, factors = getattr(value, "coefficient", None), getattr(value, "factors", None)
    if _number(coefficient) is None or type(factors) is not tuple:
        raise NotExportable("out_of_scope", "the value is not a factorization with a rational coefficient")
    pairs = []
    for item in factors:
        multiplicity = getattr(item, "multiplicity", None)
        if type(multiplicity) is not int or multiplicity < 1:
            raise NotExportable("out_of_scope", "a multiplicity is not a positive int")
        pairs.append((_polynomial(getattr(item, "polynomial", None), "a factor"), multiplicity))
    polynomials = [polynomial for polynomial, _ in pairs]
    _univariate([f, *polynomials], coefficient)
    _check_degree(sum((_length(polynomial) - 1) * multiplicity for polynomial, multiplicity in pairs), MAX_DEGREE)
    ordered, names = _names((f.variable,), (f, *polynomials))
    parts = [lean_rat(coefficient)]
    for polynomial, multiplicity in pairs:
        base = _operand(_write(polynomial, names))
        parts.append(base if multiplicity == 1 else f"{base} ^ {multiplicity}")
    statement = _head(ordered, names, _RATIONALS) + _equation(_write(f, names), " * ".join(parts), (f, *polynomials))
    return (_theorem("factor", statement, tactic("ring"),
                     f"for every rational {names[f.variable.uid]}, the polynomial equals {lean_rat(coefficient)} times "
                     f"the product of its {_count(len(pairs), 'factor')}", ("irreducibility of the factors",)),)


def poly_divmod(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    f, g = _operands(arguments)
    if not _length(g):
        raise NotExportable("out_of_scope", "the divisor is zero")
    if type(value) is not tuple or len(value) != 2:
        raise NotExportable("out_of_scope", "the value is not a pair (q, r)")
    q, r = (_polynomial(item, "the quotient or the remainder") for item in value)
    _univariate([f, g, q, r])
    ordered, names = _names((f.variable,), (f, g, q, r))
    right = f"{_operand(_write(g, names))} * {_operand(_write(q, names))} + {_operand(_write(r, names))}"
    statement = _head(ordered, names, _RATIONALS) + _equation(_write(f, names), right, (f, g, q, r))
    return (_theorem("poly_divmod", statement, tactic("ring"),
                     f"for every rational {names[f.variable.uid]}, the dividend equals the divisor times the quotient "
                     "plus the remainder",
                     ("the degree of the remainder being less than the degree of the divisor",)),)


def _cofactor(polynomial: Polynomial, divisor: Polynomial, uid: str) -> list[Fraction]:
    """polynomial / divisor, exactly; out of scope when the divisor does not divide the polynomial."""
    numerator, denominator = _coefficients(polynomial, uid), _coefficients(divisor, uid)
    if not denominator:
        if numerator:
            raise NotExportable("out_of_scope", "the gcd is zero but a polynomial is not")
        return []
    quotient, remainder = _divide(numerator, denominator)
    if remainder:
        raise NotExportable("out_of_scope", "the gcd does not divide both polynomials")
    return quotient


def _gcd_theorems(operation: str, f: Polynomial, g: Polynomial, d: Polynomial, s: Polynomial,
                  t: Polynomial) -> tuple[LeanTheorem, ...]:
    """s * f + t * g = d, f = d * f₁ and g = d * g₁, each statement once.

    The identities hold for every associate c * d with the cofactors c * s and c * t: they make d a greatest common
    divisor, and not_proved names what MathForge's value claims beyond that, decided by f and g alone. Of nonzero
    polynomials that is the normalization (d monic); of f = g = 0 the value is d = s = t = 0, where the first identity
    gives d = 0 but leaves s and t open, which only poly_xgcd's value claims (poly_gcd's s and t are its certificate)."""
    _univariate([f, g, d, s, t])
    uid = f.variable.uid
    f1, g1 = _as_polynomial(_cofactor(f, d, uid), f.variable), _as_polynomial(_cofactor(g, d, uid), f.variable)
    _check_digits(MAX_IDENTITY_DIGITS, f, g, d, s, t, f1, g1)
    ordered, names = _names((f.variable,), (f, g, d, s, t, f1, g1))
    head = _head(ordered, names, _RATIONALS)
    text = {key: _operand(_write(item, names)) for key, item in
            (("f", f), ("g", g), ("d", d), ("s", s), ("t", t), ("f1", f1), ("g1", g1))}
    x = names[uid]
    not_proved = ("d being a greatest common divisor of f and g, which the three identities imply",)
    if _length(f) or _length(g):
        not_proved += (_NOT_MONIC,)
    elif operation == "poly_xgcd":
        not_proved += (_NOT_ZERO_COFACTORS,)
    candidates = (
        (_equation(f"{text['s']} * {text['f']} + {text['t']} * {text['g']}", _write(d, names), (s, f, t, g, d)),
         f"for every rational {x}, s * f + t * g = d with the stated Bezout cofactors s and t and gcd d"),
        (_equation(_write(f, names), f"{text['d']} * {text['f1']}", (f, d, f1)),
         f"for every rational {x}, the gcd d times the stated cofactor is the first polynomial f"),
        (_equation(_write(g, names), f"{text['d']} * {text['g1']}", (g, d, g1)),
         f"for every rational {x}, the gcd d times the stated cofactor is the second polynomial g"))
    found: list[LeanTheorem] = []
    for statement, proves in candidates:
        if all(item.statement != head + statement for item in found):
            found.append(_theorem(operation, head + statement, tactic("ring"), proves, not_proved))
    return tuple(found)


def poly_xgcd(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    f, g = _operands(arguments)
    if type(value) is not tuple or len(value) != 3:
        raise NotExportable("out_of_scope", "the value is not a triple (d, s, t)")
    d, s, t = (_polynomial(item, "d, s or t") for item in value)
    return _gcd_theorems("poly_xgcd", f, g, d, s, t)


def poly_gcd(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    (f, g), d = _operands(arguments), _polynomial(value, "the gcd")
    if type(evidence) is not tuple or len(evidence) != 2:
        raise NotExportable("out_of_scope", "the certificate does not hold the Bezout cofactors (s, t)")
    s, t = (_polynomial(item, "a Bezout cofactor") for item in evidence)
    return _gcd_theorems("poly_gcd", f, g, d, s, t)


# --- Roots ------------------------------------------------------------------------------------------------------------


def _root_text(root: Fraction) -> str:
    return lean_rat(Rational(root.numerator, root.denominator))


def _root_proof(x: str, scale: Fraction, roots: Sequence[tuple[Fraction, int]]) -> str:
    """The script of "lhs = rhs ↔ x = r₁ ∨ … ∨ x = rₖ" when lhs - rhs = (1 / scale) * ∏ (x - rᵢ) ^ mᵢ."""
    factors = []
    for root, multiplicity in roots:
        base = f"({x} - {_root_text(root)})"
        factors.append(base if multiplicity == 1 else f"{base} ^ {multiplicity}")
    product = factors[-1]
    for item in reversed(factors[:-1]):
        product = f"{item} * {_operand(product)}"
    combination = "h" if scale == 1 else f"{_root_text(scale)} * h"
    steps = ["constructor", "· intro h", f"  have h0 : {product} = 0 := by linear_combination {combination}"]
    current = "h0"
    for index, (_, multiplicity) in enumerate(roots):
        last = index == len(roots) - 1
        hypothesis = current if last else f"h{index + 1}"
        if not last:
            steps.append(f"  rcases mul_eq_zero.mp {current} with {hypothesis} | {hypothesis}")
        fact = hypothesis if multiplicity == 1 else f"(pow_eq_zero_iff (by norm_num)).mp {hypothesis}"
        term = f"(by linear_combination {fact})"
        if not last:
            term = f"(Or.inl {term})"
        for _ in range(index):
            term = f"(Or.inr {term})"
        steps.append(f"  {'exact' if last else '· exact'} {term}")
        current = hypothesis
    if len(roots) == 1:  # One goal: "<;>" would draw Mathlib's linter warning
        steps.append("· rintro rfl\n  norm_num")
    else:
        steps.append("· rintro (" + " | ".join(["rfl"] * len(roots)) + ") <;> norm_num")
    return tactic(*steps)


def _hypotheses(count: int) -> tuple[str, ...]:
    """The names h0 … h<count> of a root script's hypotheses."""
    return tuple(f"h{index}" for index in range(count + 1))


def _factored(polynomial: Sequence[Fraction], roots: Sequence[tuple[Fraction, int]]) -> Fraction:
    """The leading coefficient c of polynomial = c * ∏ (x - r) ^ m; out of scope when the identity does not hold."""
    product = [Fraction(1)]
    for root, multiplicity in roots:
        for _ in range(multiplicity):
            product = _multiply(product, [-root, Fraction(1)])
    if not polynomial or len(product) != len(polynomial):
        raise NotExportable("out_of_scope", "the roots do not account for the whole degree of the polynomial")
    lead = polynomial[-1]
    if [lead * item for item in product] != list(polynomial):
        raise NotExportable("out_of_scope", "the polynomial is not the product of the factors of its listed roots")
    return lead


def _root(value: Any) -> Fraction:
    number = _number(value)
    if number is None:
        raise NotExportable("out_of_scope", f"a root is a {type(value).__name__}, not a rational number")
    return number


def _disjunction(x: str, roots: Sequence[tuple[Fraction, int]]) -> str:
    return " ∨ ".join(f"{x} = {_root_text(root)}" for root, _ in roots)


def real_roots(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    expression, variable = _argument(arguments, "expression"), _argument(arguments, "variable")
    if type(variable) is not Symbol:
        raise NotExportable("out_of_scope", "the variable is not a Symbol")
    if type(value) is not tuple or not value:
        raise NotExportable("out_of_scope", "a polynomial without real roots is not stated")
    roots = []
    for record in value:
        multiplicity = getattr(record, "multiplicity", None)
        if type(multiplicity) is not int or multiplicity < 1:
            raise NotExportable("out_of_scope", "a multiplicity is not a positive int")
        roots.append((_root(getattr(record, "root", None)), multiplicity))
    # The statement lists each root once: records that repeat a root, which _factored would accept with the
    # multiplicity split between them, or list the roots out of order are not a shape of the plan's table.
    if any(later <= earlier for (earlier, _), (later, _) in zip(roots, roots[1:])):
        raise NotExportable("out_of_scope", "the records do not list each root once, in increasing order")
    _check_degree(_degree(expression, variable.uid), MAX_ROOT_DEGREE)
    _check_degree(sum(multiplicity for _, multiplicity in roots), MAX_ROOT_DEGREE, "the sum of the multiplicities")
    polynomial = _coefficients(expression, variable.uid)
    lead = _factored(polynomial, roots)
    _check_root_digits((expression,), polynomial, roots)
    ordered, names = _names((variable,), (expression,), _hypotheses(len(roots)))
    x = names[variable.uid]
    statement = f"{_head(ordered, names, _REALS)}{_write(expression, names)} = 0 ↔ {_disjunction(x, roots)}"
    return (_theorem("real_roots", statement, _root_proof(x, 1 / lead, roots),
                     f"for every real {x}, the polynomial is zero exactly at its {_count(len(roots), 'listed root')}",
                     ("the multiplicities of the roots",)),)


def _multiplicities(polynomial: Sequence[Fraction], values: Sequence[Any]) -> list[tuple[Fraction, int]]:
    """Each value with the number of times x - value divides the polynomial; a value that is not a root is out of
    scope."""
    roots, remaining = [], list(polynomial)
    for item in values:
        root, multiplicity = _root(item), 0
        while remaining:
            quotient, remainder = _divide(remaining, [-root, Fraction(1)])
            if remainder:
                break
            remaining, multiplicity = quotient, multiplicity + 1
        if multiplicity == 0:
            raise NotExportable("out_of_scope", "a listed solution is not a root of lhs - rhs")
        roots.append((root, multiplicity))
    return roots


def solve(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    problem, variable = _argument(arguments, "problem"), _argument(arguments, "for_")
    if type(problem) is not Eq:
        raise NotExportable("out_of_scope", "only an equation is stated, not an inequality")
    if type(variable) is not Symbol or variable.domain is not Domain.REALS or variable.assumptions:
        raise NotExportable("out_of_scope", "the unknown is not an unconstrained real symbol")
    if type(value) not in (FiniteSet, EmptySet) or getattr(value, "domain", None) is not Domain.REALS:
        raise NotExportable("out_of_scope", f"a {type(value).__name__} is not stated as a solution set")
    _check_degree(max(_degree(problem.lhs, variable.uid), _degree(problem.rhs, variable.uid)), MAX_ROOT_DEGREE)
    polynomial = _add(_coefficients(problem.lhs, variable.uid),
                      [-item for item in _coefficients(problem.rhs, variable.uid)])
    if type(value) is FiniteSet:
        if type(value.values) is not tuple or not value.values:
            raise NotExportable("out_of_scope", "an empty finite set is not stated")
        roots = _multiplicities(polynomial, value.values)
        lead = _factored(polynomial, roots)
    elif len(polynomial) != 3:
        raise NotExportable("out_of_scope", "an empty solution set is stated only for an equation of degree two")
    else:
        roots, lead = [], polynomial[2]
    _check_root_digits((problem.lhs, problem.rhs), polynomial, roots)
    ordered, names = _names((variable,), (problem.lhs, problem.rhs), _hypotheses(len(roots)))
    if len(ordered) != 1:
        raise NotExportable("out_of_scope", "the equation has a symbol other than the unknown")
    x = names[variable.uid]
    sides = f"{_head(ordered, names, _REALS)}{lean_expr(problem.lhs, names)}"
    rhs = lean_expr(problem.rhs, names)
    if roots:
        return (_theorem("solve", f"{sides} = {rhs} ↔ {_disjunction(x, roots)}", _root_proof(x, 1 / lead, roots),
                         f"for every real {x}, the equation holds exactly at its "
                         f"{_count(len(roots), 'listed solution')}"),)
    shift = polynomial[1] / (2 * lead)
    proof = tactic("intro h", f"nlinarith [sq_nonneg ({x} + {_root_text(shift)})]")
    return (_theorem("solve", f"{sides} ≠ {rhs}", proof,
                     f"for every real {x}, the two sides of the equation differ"),)


EXPORTERS: dict[str, Exporter] = {
    "expand": expand,
    "expand_multivariate": expand_multivariate,
    "factor": factor,
    "poly_divmod": poly_divmod,
    "poly_gcd": poly_gcd,
    "poly_xgcd": poly_xgcd,
    "real_roots": real_roots,
    "solve": solve,
}
