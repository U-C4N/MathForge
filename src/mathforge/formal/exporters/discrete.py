"""Exporters of the counting operations (v0.10, Lean bridge).

Filled by Task 6 of docs/v0.10/stage-1-lean.md: binomial, factorial, fibonacci, permutations_count, catalan and
derangements. EXPORTERS maps an operation name to its exporter; mathforge.formal.exporters describes the contract
and the helpers, and tests/v10/cases_discrete.py holds the cases.

Each operation becomes one theorem over ℕ (no subtraction, every magnitude nonnegative) that a Mathlib function at the
request's arguments equals the value; the function's result type gives the value its type:

    binomial(n, k)              Nat.choose n k = v
    factorial(n)                Nat.factorial n = v
    fibonacci(n)                Nat.fib n = v                 (Nat.fib 0 = 0, Nat.fib 1 = 1)
    permutations_count(n, k)    Nat.descFactorial n k = v     (n (n - 1) … (n - k + 1); 0 when k > n)
    catalan(n)                  catalan n = v
    derangements(n)             numDerangements n = v

The theorem says everything the value claims, so not_proved is empty. Proofs (docs/v0.10/notes/discrete.md has the
measurements): norm_num evaluates Nat.factorial, Nat.descFactorial and Nat.fib with its own extensions. Mathlib has
no norm_num extension for Nat.choose, so the proof rewrites it to Nat.descFactorial n k / k ! (after turning k into
n - k when that is smaller, so the falling factorial stays short) and lets norm_num evaluate the quotient; k > n is
Nat.choose_eq_zero_of_lt. catalan is defined by well-founded recursion, which the kernel cannot evaluate past small n,
so its proof goes through catalan n = centralBinom n / (n + 1) and the same quotient. numDerangements is structural
recursion, which decide +kernel evaluates directly.

Limits. Every proof took under a second per theorem at the largest value a statement may hold (MAX_DIGITS digits), so
the limits are those of the digit cap, stated on the arguments: an argument whose value has more than MAX_DIGITS
digits is refused as too_large before any proof is written. The bounds are checked on the arguments alone, so that a
value handed to export_value without verification can never make a proof compute an enormous count.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import MAX_DIGITS, Exporter, LeanTheorem, NotExportable, lean_nat, tactic, theorem

# The largest arguments whose values have at most MAX_DIGITS digits (each proved in under a second at that size).
FACTORIAL_MAX_N = 807          # 807! has 1998 digits, 808! has 2001
FIBONACCI_MAX_N = 9571         # F(9571) has 2000 digits, F(9572) has 2001
CATALAN_MAX_N = 3331           # Cat(3331) has 2000 digits, Cat(3332) has 2001
DERANGEMENTS_MAX_N = 808       # D(808) has 2000 digits, D(809) has 2003
BINOMIAL_MAX_SMALLER = 3325    # C(6650, 3325) has 2000 digits; C(n, m) >= C(2m, m) once m = min(k, n - k)
MAX_VALUE_BITS = (10 ** MAX_DIGITS).bit_length()   # 2 ** MAX_VALUE_BITS > 10 ** MAX_DIGITS, so that value is refused

_DESCENDING = "Nat.choose_eq_descFactorial_div_factorial"
_CATALAN = f"rw [catalan_eq_centralBinom_div, Nat.centralBinom_eq_two_mul_choose, {_DESCENDING}]"


def _argument(arguments: Mapping[str, Any], name: str) -> int:
    """A count argument: a nonnegative int (bool excluded); anything else is outside the table."""
    item = arguments.get(name)
    if type(item) is not int or item < 0:
        raise NotExportable("out_of_scope", f"the argument {name} is not a nonnegative integer")
    return item


def _count(value: Any) -> int:
    """The value: a nonnegative int, as every count is."""
    if type(value) is not int or value < 0:
        raise NotExportable("out_of_scope", "a count is a nonnegative integer")
    return value


def _at_most(argument: int, limit: int, what: str) -> None:
    if argument > limit:
        raise NotExportable("too_large", f"{what} > {limit}: the value has more than {MAX_DIGITS} digits")


def _surely_above(lower_bits: int, what: str) -> None:
    """Refuses a value known to be at least 2 ** lower_bits when that is more than MAX_DIGITS digits."""
    if lower_bits >= MAX_VALUE_BITS:
        raise NotExportable("too_large", f"{what} has more than {MAX_DIGITS} digits")


def binomial(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, k, value = _argument(arguments, "n"), _argument(arguments, "k"), _count(value)
    if k <= n:
        smaller = min(k, n - k)
        _at_most(smaller, BINOMIAL_MAX_SMALLER, "min(k, n - k)")
        if smaller:  # C(n, m) >= (n / m) ** m >= 2 ** (m * (bit_length(n // m) - 1)) for m = min(k, n - k)
            _surely_above(smaller * ((n // smaller).bit_length() - 1), "C(n, k)")
    n_text, k_text, value_text = lean_nat(n), lean_nat(k), lean_nat(value)
    if k > n:
        proof = tactic("exact Nat.choose_eq_zero_of_lt (by norm_num)")
    elif 2 * k <= n:
        proof = tactic(f"rw [{_DESCENDING}]", "norm_num")
    else:  # C(n, k) = C(n, n - k): the falling factorial then has n - k factors, fewer than k.
        proof = tactic(f"rw [Nat.choose_symm_of_eq_add (show ({n_text} : ℕ) = {k_text} + {lean_nat(n - k)} by "
                       f"norm_num), {_DESCENDING}]", "norm_num")
    statement = f" : Nat.choose {n_text} {k_text} = {value_text}"
    return (theorem("binomial", statement, proof, f"C({n_text}, {k_text}) = {value_text}"),)


def factorial(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, value = _argument(arguments, "n"), _count(value)
    _at_most(n, FACTORIAL_MAX_N, "n")
    n_text, value_text = lean_nat(n), lean_nat(value)
    statement = f" : Nat.factorial {n_text} = {value_text}"
    return (theorem("factorial", statement, tactic("norm_num"), f"{n_text}! = {value_text}"),)


def fibonacci(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, value = _argument(arguments, "n"), _count(value)
    _at_most(n, FIBONACCI_MAX_N, "n")
    n_text, value_text = lean_nat(n), lean_nat(value)
    statement = f" : Nat.fib {n_text} = {value_text}"
    return (theorem("fibonacci", statement, tactic("norm_num"),
                    f"F({n_text}) = {value_text}, where F(0) = 0 and F(1) = 1"),)


def permutations_count(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, k, value = _argument(arguments, "n"), _argument(arguments, "k"), _count(value)
    if k <= n:  # P(n, k) >= k! and P(n, k) >= (n - k + 1) ** k; k > n gives 0 whatever the sizes.
        _at_most(k, FACTORIAL_MAX_N, "k")
        _surely_above(k * ((n - k + 1).bit_length() - 1), "P(n, k)")
    n_text, k_text, value_text = lean_nat(n), lean_nat(k), lean_nat(value)
    statement = f" : Nat.descFactorial {n_text} {k_text} = {value_text}"
    proves = f"P({n_text}, {k_text}) = {value_text}, the number of ordered selections of {k_text} of {n_text} items"
    return (theorem("permutations_count", statement, tactic("norm_num"), proves),)


def catalan(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, value = _argument(arguments, "n"), _count(value)
    _at_most(n, CATALAN_MAX_N, "n")
    n_text, value_text = lean_nat(n), lean_nat(value)
    statement = f" : catalan {n_text} = {value_text}"
    return (theorem("catalan", statement, tactic(_CATALAN, "norm_num"),
                    f"the Catalan number Cat({n_text}) = {value_text}"),)


def derangements(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, value = _argument(arguments, "n"), _count(value)
    _at_most(n, DERANGEMENTS_MAX_N, "n")
    n_text, value_text = lean_nat(n), lean_nat(value)
    statement = f" : numDerangements {n_text} = {value_text}"
    return (theorem("derangements", statement, tactic("decide +kernel"),
                    f"D({n_text}) = {value_text}, the number of derangements of {n_text} items"),)


EXPORTERS: dict[str, Exporter] = {"binomial": binomial, "factorial": factorial, "fibonacci": fibonacci,
                                  "permutations_count": permutations_count, "catalan": catalan,
                                  "derangements": derangements}
