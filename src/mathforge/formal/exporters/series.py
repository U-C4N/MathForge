"""Exporters of the sum operations (v0.10, Lean bridge).

Filled by Task 8 of docs/v0.10/stage-1-lean.md: sum_polynomial and geometric_sum. EXPORTERS maps an operation name
to its exporter; mathforge.formal.exporters describes the contract and the helpers, and tests/v10/cases_series.py
holds the cases.

Each operation becomes one theorem over ℚ:

    sum_polynomial(p)               (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, (p(i)) = S(n)
    geometric_sum(first, ratio, k)  ∑ i ∈ Finset.range k, (first : ℚ) * ratio ^ i = v

MathForge's sum_polynomial is the polynomial S with S(n) = p(1) + … + p(n) and S(0) = 0 (sum_polynomial(1) is x), so
the statement sums over Finset.Icc 1 n; Finset.range (n + 1) would add p(0) and is true only when p(0) = 0. The
polynomial's own variable is never written: p is written in "(i : ℚ)", the cast of the summation index, and S in
"(n : ℚ)", so every summand and both sides are rationals. The summand is parenthesized, because the body of ∑ is read
at precedence 67 and would stop before a "+"; a constant summand is ascribed, "(1 : ℚ)", as it has no variable to
take the type from. Both theorems say all that the value claims, so not_proved is empty.

Proofs (docs/v0.10/notes/linalg.md has the measurements): sum_polynomial by induction on n, with
Finset.sum_Icc_succ_top, push_cast and ring. geometric_sum pulls the first term out of the sum (Finset.mul_sum),
replaces the sum of powers by Mathlib's closed form geom_sum_eq for a ratio other than 1, and lets norm_num evaluate
ratio ^ k; above k = 256 norm_num leaves a power unevaluated unless exponentiation.threshold is raised, which the
proof then does. A ratio of 1 is the constant sum k * first, rewritten with simp only (plain norm_num ran out of
heartbeats on Finset.range 1000000).

Limits. sum_polynomial: the degree of p, at most SUM_MAX_DEGREE (degree 30 with 30-digit coefficients took about 4 s,
degree 40 with small ones about 9 s); a value of higher degree than p + 1 is refused too, so that a wrong value cannot
make ring work on a larger polynomial. geometric_sum: k at most GEOMETRIC_MAX_COUNT, and for a ratio other than 0, 1
and -1, k times the bits of the ratio's numerator or denominator at most GEOMETRIC_MAX_BITS, a bound taken from the
arguments alone that the power ratio ^ k needs to keep its value within MAX_DIGITS digits (with room to spare).
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ...model import Rational
from ...polynomial import Polynomial
from . import MAX_DIGITS, Exporter, LeanTheorem, NotExportable, lean_nat, lean_poly, lean_rat, tactic, theorem

SUM_MAX_DEGREE = 30                    # degree 30 with 30-digit coefficients: about 4 s
GEOMETRIC_MAX_COUNT = 1_000_000        # k = 10 ** 6 with the ratios -1 and 0, and 1 by its own proof: under 5 s
MAX_VALUE_BITS = (10 ** MAX_DIGITS).bit_length()
GEOMETRIC_MAX_BITS = 2 * MAX_VALUE_BITS   # k * bits of the ratio; 2 ** 6600 and (1 / 2) ** 6600 took under 5 s
THRESHOLD = 256                        # Lean's default exponentiation.threshold

_SUM_PROOF = ("induction n with", "| zero => simp", "| succ k ih =>",
              "  rw [Finset.sum_Icc_succ_top (by omega), ih]", "  push_cast", "  ring")
_GEOMETRIC_PROOF = "rw [← Finset.mul_sum, geom_sum_eq (by norm_num)]"
_CONSTANT_PROOF = ("simp only [one_pow, mul_one, Finset.sum_const, Finset.card_range, nsmul_eq_mul] <;> norm_num",)


def _fraction(value: Any) -> Fraction | None:
    """The value of an exact number (an int that is not a bool, or a Rational), None for anything else."""
    if type(value) is int:
        return Fraction(value)
    if type(value) is Rational and type(value.numerator) is int and type(value.denominator) is int \
            and value.denominator > 0:
        return Fraction(value.numerator, value.denominator)
    return None


def _number(value: Any, what: str) -> Fraction:
    number = _fraction(value)
    if number is None:
        raise NotExportable("out_of_scope", f"{what} is not an exact rational number")
    return number


def _degree(polynomial: Any, what: str) -> int:
    """The degree of a Polynomial with exact rational coefficients (-1 for the zero polynomial)."""
    if type(polynomial) is not Polynomial or type(polynomial.coefficients) is not tuple:
        raise NotExportable("out_of_scope", f"{what} is not a polynomial with rational coefficients")
    coefficients = [_number(item, f"A coefficient of {what}") for item in polynomial.coefficients]
    return max((index for index, item in enumerate(coefficients) if item), default=-1)


def sum_polynomial(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    polynomial = arguments.get("polynomial")
    degree = _degree(polynomial, "the polynomial")
    if degree > SUM_MAX_DEGREE:
        raise NotExportable("too_large", f"the polynomial has degree {degree}; at most {SUM_MAX_DEGREE} is exported")
    if _degree(value, "the sum") > SUM_MAX_DEGREE + 1:
        raise NotExportable("too_large", f"the sum has a degree above {SUM_MAX_DEGREE + 1}")
    if degree >= 1:
        summand = f"({lean_poly(polynomial, '(i : ℚ)')})"
    else:
        constant = polynomial.coefficients[0] if polynomial.coefficients else 0
        summand = f"({lean_rat(constant)} : ℚ)"
    total = lean_poly(value, "(n : ℚ)")
    statement = f" (n : ℕ) : ∑ i ∈ Finset.Icc 1 n, {summand} = {total}"
    proves = f"for every natural number n, the sum of {summand} over the indices i = 1 .. n is {total}"
    return (theorem("sum_polynomial", statement, tactic(*_SUM_PROOF), proves),)


def geometric_sum(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    first, ratio, count = arguments.get("first"), arguments.get("ratio"), arguments.get("count")
    _number(first, "The first term")
    base = _number(ratio, "The ratio")
    _number(value, "The sum")
    if type(count) is not int or count < 0:
        raise NotExportable("out_of_scope", "the number of terms is not a nonnegative integer")
    if count > GEOMETRIC_MAX_COUNT:
        raise NotExportable("too_large", f"{count} terms; at most {GEOMETRIC_MAX_COUNT} are exported")
    if base not in (-1, 0, 1):
        bits = max(abs(base.numerator).bit_length(), base.denominator.bit_length())
        if count * bits > GEOMETRIC_MAX_BITS:
            raise NotExportable("too_large", f"the power of the ratio may have more than {MAX_DIGITS} digits")
    first_text, ratio_text, value_text = lean_rat(first), lean_rat(ratio), lean_rat(value)
    statement = f" : ∑ i ∈ Finset.range {lean_nat(count)}, ({first_text} : ℚ) * {ratio_text} ^ i = {value_text}"
    if base == 1:
        proof = tactic(*_CONSTANT_PROOF)
    elif count > THRESHOLD:
        proof = tactic(_GEOMETRIC_PROOF, f"set_option exponentiation.threshold {count} in norm_num")
    else:
        proof = tactic(_GEOMETRIC_PROOF, "norm_num")
    proves = (f"the sum of {first_text} * {ratio_text} ^ i over the {count} indices 0 <= i < {count} is "
              f"{value_text}")
    return (theorem("geometric_sum", statement, proof, proves),)


EXPORTERS: dict[str, Exporter] = {"sum_polynomial": sum_polynomial, "geometric_sum": geometric_sum}
