"""Exporters of the primes operations (v0.10, Lean bridge): is_prime, factor_integer, next_prime and prev_prime.

The statements (docs/v0.10/stage-1-lean.md, Task 9) live in the naturals, so a negative input is out of scope:

    is_prime(n), value True           Nat.Prime n
    is_prime(n), value False          ¬ Nat.Prime n
    factor_integer(n)                 (n : ℤ) = s * (p₁ ^ e₁ * … * pₖ ^ eₖ) ∧ Nat.Prime p₁ ∧ … ∧ Nat.Prime pₖ
                                      (without factors the product is 1: (1 : ℤ) = 1 * 1)
    next_prime(n), value p            Nat.Prime p ∧ (n : ℕ) < p ∧ ∀ m : ℕ, n < m → m < p → ¬ Nat.Prime m
    prev_prime(n), value p            Nat.Prime p ∧ (p : ℕ) < n ∧ ∀ m : ℕ, p < m → m < n → ¬ Nat.Prime m

Each theorem says everything that the value claims, so not_proved is empty throughout. A missing argument, an n or a
value of another type (a bool, a float, None) and a factorization record whose fields were changed past its own checks
are out of scope too: only NotExportable leaves an exporter.

Primes. prime_proof(p) is norm_num below NORM_NUM_PRIME_LIMIT and Mathlib's primality tactic with a Lucas certificate
from there on: lucas_witnesses(p) lists, depth first from p, every prime of the certificate tree that is at least
LUCAS_BOUND (below it the tactic calls norm_num itself) with a primitive root and the prime factors of the prime minus
one, all taken from the engine's own factor_integer and primitive_root and checked before they are written. A prime
with more than MAX_PRIME_DIGITS digits, or one whose certificate the engine cannot build within its default limits,
is too large.

Factorizations. norm_num proves the product, with Lean's exponentiation.threshold raised to the largest exponent when
that is above EXPONENT_THRESHOLD (norm_num leaves 2 ^ 300 unevaluated otherwise), and each prime gets prime_proof in a
bullet of its own. Lean's cost of elaborating the statement grows with the square of the number of factors and runs
out of heartbeats from about 150 factors on, whatever the proof: more than MAX_FACTORS factors are too large.

Composites. ¬ Nat.Prime m never rests on norm_num's trial division beyond LUCAS_BOUND: below NORM_NUM_PRIME_LIMIT
(where every composite has a prime factor below LUCAS_BOUND) and for any m with such a factor norm_num decides, its
search stopping at that factor; any other m is proved from a factor d (Nat.not_prime_of_mul_eq with
d * (m / d) = m) or from a Fermat witness w coprime to m with w ^ (m - 1) % m ≠ 1 (Fermat's little theorem,
Nat.ModEq.pow_card_sub_one_eq_one, with the power computed by the kernel through Mathlib.Tactic.Primality.powMod).
The factor or witness comes from the evidence when it holds one for m (is_prime's certificate, the witnesses of
next_prime and prev_prime; a Fermat base that shares a factor with m gives that factor), else from the bases
FERMAT_BASES, else from the engine's factor_integer (a Carmichael number). For next_prime and prev_prime,
interval_cases splits the range strictly between n and the value into one goal per integer, in increasing order, and
each goal gets a bullet of its own: norm_num, or the factor or Fermat proof of an integer without a small factor (the
form "interval_cases m <;> first | assumption | norm_num" over haves ran out of heartbeats on the gap of 1571
integers: assumption compares every goal with every have). A range of more than MAX_GAP integers is too large. A
member of the range at or above NORM_NUM_PRIME_LIMIT that nothing shows composite (a wrong value) makes the export
out of scope; below the limit the document is written and norm_num fails on the prime in Lean.

docs/v0.10/notes/primes.md records the measurements behind the limits.
"""

from __future__ import annotations

from collections.abc import Mapping
import functools
from math import gcd, isqrt
from typing import Any

from ... import operations as engine
from ...number_theory import IntegerFactorization
from . import Exporter, LeanTheorem, NotExportable, lean_int, lean_nat, tactic, theorem

NORM_NUM_PRIME_LIMIT = 2 ** 20  # Nat.Prime p below this: norm_num; from here on: primality with a Lucas certificate.
LUCAS_BOUND = 2 ** 10           # Mathlib's normNumBound: the primality tactic proves the primes below it itself.
MAX_PRIME_DIGITS = 550          # the longest prime proved (measured: 550 digits; a gap of 1397 integers there: 11 s)
MAX_GAP = 1571                  # the most integers between n and next_prime(n) or prev_prime(n) (measured: 1571)
MAX_FACTORS = 120               # the most prime factors of a factorization (Lean elaborates the statement in ~7 s)
FERMAT_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
EXPONENT_THRESHOLD = 256        # Lean's default exponentiation.threshold; a larger exponent raises it in the proof

_SMALL_PRIMES = tuple(q for q in range(2, LUCAS_BOUND) if all(q % d for d in range(2, isqrt(q) + 1)))


def _argument(arguments: Mapping[str, Any], name: str) -> Any:
    if name not in arguments:
        raise NotExportable("out_of_scope", f"the request has no argument {name}")
    return arguments[name]


def _integer(value: Any, what: str) -> int:
    """An exact Python int (not a bool); anything else has no statement here."""
    if type(value) is not int:
        raise NotExportable("out_of_scope", f"{what} is a {type(value).__name__}, not an integer")
    return value


def _natural(value: Any, what: str) -> int:
    """An exact int; a negative one is out of scope, since every statement here is about natural numbers."""
    if _integer(value, what) < 0:
        raise NotExportable("out_of_scope", f"{what} is negative; the statements are about natural numbers")
    return value


def _factorization(value: Any) -> tuple[int, tuple[tuple[int, int], ...]]:
    """The sign and the (prime, exponent) pairs of an IntegerFactorization; out_of_scope for anything else, also for
    a record whose fields were changed past its own checks."""
    if type(value) is not IntegerFactorization:
        raise NotExportable("out_of_scope", f"the value is a {type(value).__name__}, not an IntegerFactorization")
    sign, factors = value.sign, value.factors
    if type(sign) is not int or sign not in (-1, 1) or type(factors) is not tuple \
            or not all(type(pair) is tuple and len(pair) == 2 and type(pair[0]) is int and type(pair[1]) is int
                       and pair[0] >= 2 and pair[1] >= 1 for pair in factors):
        raise NotExportable("out_of_scope", "the factorization is not a sign of 1 or -1 with (prime, exponent) pairs")
    return sign, factors


def _indented(text: str, prefix: str) -> str:
    """The first line of text after prefix, every further line indented by as many spaces as prefix is long."""
    lines = text.split("\n")
    pad = " " * len(prefix)
    return "\n".join([prefix + lines[0], *(pad + line for line in lines[1:])])


# --- Primes ------------------------------------------------------------------------------------------------------


def _engine_value(result: Any, what: str) -> Any:
    """The value of an engine Result; too_large when the engine ran out of its default limits, else out_of_scope."""
    if result.value is not None:
        return result.value
    code = getattr(result.error, "code", "")
    if code == "resource_limit_exceeded":
        raise NotExportable("too_large", f"{what} exceeds the engine's default limits")
    raise NotExportable("out_of_scope", f"{what} has no value: {code or 'no error code'}")


@functools.lru_cache(maxsize=1024)
def _witness(q: int) -> tuple[int, int, tuple[int, ...]]:
    """(q, a primitive root of q, the prime factors of q - 1 in increasing order), from the engine and checked as the
    Lucas test of Mathlib.Tactic.Primality checks it."""
    factorization = _engine_value(engine.factor_integer(q - 1), f"the factorization of {q} - 1") if q > 2 else \
        IntegerFactorization(1, ())
    root = _engine_value(engine.primitive_root(q), f"a primitive root of {q}")
    factors = tuple(prime for prime, _ in factorization.factors)
    product = 1
    for prime, exponent in factorization.factors:
        product *= prime ** exponent
    if type(root) is not int or factorization.sign != 1 or product != q - 1:
        raise NotExportable("out_of_scope", f"the engine's factorization of {q} - 1 does not multiply to it")
    if pow(root, q - 1, q) != 1 or any(pow(root, (q - 1) // prime, q) == 1 for prime in factors) \
            or (q > 2 and (q % 2 != 1 or pow(root, (q - 1) // 2, q) != q - 1)):
        raise NotExportable("out_of_scope", f"{root} is not a primitive root of {q}, so {q} has no Lucas certificate")
    return q, root, factors


def lucas_witnesses(p: int) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
    """(prime, primitive root, the sorted prime factors of prime - 1) for p and then, depth first and each once, for
    every prime factor at least LUCAS_BOUND of a listed prime minus one: the certificate that primality takes.

    NotExportable("too_large") for a p of more than MAX_PRIME_DIGITS digits or when the engine cannot factor or find
    a primitive root within its default limits; NotExportable("out_of_scope") for a p that is not prime.
    """
    if type(p) is not int:
        raise TypeError(f"p must be an int, not {type(p).__name__}")
    if p < 2:
        raise NotExportable("out_of_scope", f"{p} is not prime")
    if p >= 10 ** MAX_PRIME_DIGITS:
        raise NotExportable("too_large", f"a prime of more than {MAX_PRIME_DIGITS} digits")
    found: list[tuple[int, int, tuple[int, ...]]] = []
    listed: set[int] = set()  # Only asked for membership: the order is the depth-first order of found.

    def visit(q: int) -> None:
        listed.add(q)
        entry = _witness(q)
        found.append(entry)
        for factor in entry[2]:
            if factor >= LUCAS_BOUND and factor not in listed:
                visit(factor)

    visit(p)
    return tuple(found)


def prime_proof(p: int) -> str:
    """The tactic that closes the goal Nat.Prime p: norm_num below NORM_NUM_PRIME_LIMIT, otherwise primality with the
    witnesses of lucas_witnesses(p), one per line, the further lines indented by two spaces. Below the limit the text
    does not depend on whether p is prime (norm_num then fails in Lean); above it, a p that is not prime raises
    NotExportable("out_of_scope")."""
    if type(p) is not int:
        raise TypeError(f"p must be an int, not {type(p).__name__}")
    if p < NORM_NUM_PRIME_LIMIT:
        return "norm_num"
    witnesses = lucas_witnesses(p)
    lines = ["primality (cert := .witnesses ["]
    for index, (_, root, factors) in enumerate(witnesses):
        end = "])" if index == len(witnesses) - 1 else ","
        lines.append(f"  .lucas {{ root := {lean_nat(root)}, primeFactors := "
                     f"[{', '.join(lean_nat(factor) for factor in factors)}] }}{end}")
    return "\n".join(lines)


# --- Composites --------------------------------------------------------------------------------------------------


def _small_factor(m: int) -> int | None:
    """The least prime below LUCAS_BOUND that divides m and is smaller than m, or None."""
    for prime in _SMALL_PRIMES:
        if prime * prime > m:
            return None
        if m % prime == 0:
            return prime
    return None


def _factor_tactic(m: int, d: int) -> str:
    return (f"exact Nat.not_prime_of_mul_eq (show {lean_nat(d)} * {lean_nat(m // d)} = {lean_nat(m)} by norm_num) "
            "(by norm_num) (by norm_num)")


def _fermat_tactic(w: int) -> str:
    return "\n".join((
        "intro hp",
        f"have h := Nat.ModEq.pow_card_sub_one_eq_one (n := {lean_nat(w)}) hp (by norm_num)",
        "unfold Nat.ModEq at h",
        "rw [← Mathlib.Tactic.Primality.powMod_def] at h",
        "revert h",
        "decide +kernel",
    ))


def _is_fermat_witness(m: int, w: Any) -> bool:
    return type(w) is int and 1 < w < m and gcd(w, m) == 1 and pow(w, m - 1, m) != 1


def _composite_tactic(m: int, witness: Any) -> str | None:
    """A tactic that proves ¬ Nat.Prime m, or None when norm_num decides it: below NORM_NUM_PRIME_LIMIT, where
    norm_num decides Nat.Prime either way (so a prime called composite fails in Lean), and for m with a prime factor
    below LUCAS_BOUND. witness is ("factor", m, d), ("fermat", m, w) or anything else (ignored), usually from the
    evidence. NotExportable("out_of_scope") when nothing shows a larger m composite."""
    if m < NORM_NUM_PRIME_LIMIT or _small_factor(m) is not None:
        return None
    if type(witness) is tuple and len(witness) == 3 and witness[1] == m and type(witness[2]) is int \
            and 1 < witness[2] < m:
        kind, _, number = witness
        if kind == "factor" and m % number == 0:
            return _factor_tactic(m, number)
        if kind == "fermat":
            common = gcd(number, m)
            if common > 1:  # A Fermat base sharing a factor with m (a Carmichael number): the factor proves it.
                return _factor_tactic(m, common)
            if pow(number, m - 1, m) != 1:
                return _fermat_tactic(number)
    for base in FERMAT_BASES:
        if _is_fermat_witness(m, base):
            return _fermat_tactic(base)
    # A Carmichael number without a witness in the evidence: a factor from the engine's own factor_integer.
    factorization = engine.factor_integer(m).value
    if type(factorization) is IntegerFactorization and factorization.factors \
            and factorization.factors[0][0] < m and m % factorization.factors[0][0] == 0:
        return _factor_tactic(m, factorization.factors[0][0])
    raise NotExportable("out_of_scope", f"nothing shows that {m} is composite")


# --- The exporters -----------------------------------------------------------------------------------------------


def is_prime(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _natural(_argument(arguments, "n"), "n")
    if value is True:
        return (theorem("is_prime", f" : Nat.Prime {lean_nat(n)}", tactic(prime_proof(n)), f"{n} is prime"),)
    if value is not False:
        raise NotExportable("out_of_scope", f"the value of is_prime is a {type(value).__name__}, not a bool")
    statement = f" : ¬ Nat.Prime {lean_nat(n)}"
    certificate = evidence[0] if type(evidence) is tuple and len(evidence) == 1 else None
    proof = _composite_tactic(n, certificate)
    return (theorem("is_prime", statement, tactic("norm_num" if proof is None else proof), f"{n} is not prime"),)


def factor_integer(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _integer(_argument(arguments, "n"), "n")
    if n == 0:
        raise NotExportable("out_of_scope", "zero has no prime factorization")
    sign, factors = _factorization(value)
    if len(factors) > MAX_FACTORS:  # The statement alone runs out of Lean's heartbeats from about 150 factors on.
        raise NotExportable("too_large", f"{len(factors)} prime factors; at most {MAX_FACTORS} are written")
    left = f"({'-' if n < 0 else ''}{lean_nat(abs(n))} : ℤ)"
    product = " * ".join(f"{lean_nat(prime)} ^ {lean_nat(exponent)}" for prime, exponent in factors)
    product = f"({product})" if factors else "1"
    primes = "".join(f" ∧ Nat.Prime {lean_nat(prime)}" for prime, _ in factors)
    statement = f" : {left} = {lean_int(sign)} * {product}{primes}"
    if factors:
        # norm_num leaves a power above Lean's exponentiation.threshold unevaluated (measured: 2 ^ 300).
        largest = max(exponent for _, exponent in factors)
        raise_threshold = f"set_option exponentiation.threshold {lean_nat(largest)} in " \
            if largest > EXPONENT_THRESHOLD else ""
        steps = [f"refine ⟨by {raise_threshold}norm_num{', ?_' * len(factors)}⟩"]
        steps += [_indented(prime_proof(prime), "· ") for prime, _ in factors]
        listed = ", ".join(str(prime) for prime, _ in factors)
        powers = " * ".join(f"{prime}^{exponent}" for prime, exponent in factors)
        proves = f"{n} = {sign} * {powers} and each of {listed} is prime"
    else:
        steps = ["norm_num"]
        proves = f"{n} = {sign} * 1, a product of no primes"
    return (theorem("factor_integer", statement, tactic(*steps), proves),)


def _witnesses_by_integer(evidence: Any) -> dict[int, tuple]:
    """m -> the witness entry ("fermat" or "factor", m, number) that the evidence (certificate, witnesses) of
    next_prime or prev_prime holds for m; malformed entries are ignored."""
    found: dict[int, tuple] = {}
    entries = evidence[1] if type(evidence) is tuple and len(evidence) == 2 and type(evidence[1]) is tuple else ()
    for entry in entries:
        if type(entry) is tuple and len(entry) == 3 and type(entry[1]) is int:
            found.setdefault(entry[1], entry)
    return found


def _range_theorem(operation: str, statement: str, p: int, low: int, high: int, evidence: Any,
                   proves: str) -> LeanTheorem:
    """The theorem Nat.Prime p ∧ (bound) ∧ ∀ m : ℕ, low < m → m < high → ¬ Nat.Prime m, proved: interval_cases splits
    the range, and each integer strictly between low and high is shown composite in a bullet of its own, by norm_num
    or, without a small factor, by its own factor or Fermat proof."""
    count = high - low - 1
    if count > MAX_GAP:
        raise NotExportable("too_large", f"{count} integers between {low} and {high}; at most {MAX_GAP} are proved")
    prime = _indented(prime_proof(p), "· ")
    if count <= 0:
        return theorem(operation, statement, tactic("refine ⟨?_, by norm_num, fun m h1 h2 => by omega⟩", prime),
                       proves)
    witnesses = _witnesses_by_integer(evidence)
    proofs = [_composite_tactic(m, witnesses.get(m)) for m in range(low + 1, high)]
    if all(proof is None for proof in proofs):
        cases = "· interval_cases m <;> norm_num"
    else:  # interval_cases leaves one goal per integer, in increasing order: one bullet each.
        cases = _indented("\n".join(["interval_cases m", *("· norm_num" if proof is None else _indented(proof, "· ")
                                                         for proof in proofs)]), "· ")
    return theorem(operation, statement, tactic("refine ⟨?_, by norm_num, fun m h1 h2 => ?_⟩", prime, cases), proves)


def next_prime(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _natural(_argument(arguments, "n"), "n")
    p = _natural(value, "the value")
    statement = (f" : Nat.Prime {lean_nat(p)} ∧ ({lean_nat(n)} : ℕ) < {lean_nat(p)} ∧ ∀ m : ℕ, {lean_nat(n)} < m → "
                 f"m < {lean_nat(p)} → ¬ Nat.Prime m")
    return (_range_theorem("next_prime", statement, p, n, p, evidence, f"{p} is the least prime greater than {n}"),)


def prev_prime(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _natural(_argument(arguments, "n"), "n")
    p = _natural(value, "the value")
    statement = (f" : Nat.Prime {lean_nat(p)} ∧ ({lean_nat(p)} : ℕ) < {lean_nat(n)} ∧ ∀ m : ℕ, {lean_nat(p)} < m → "
                 f"m < {lean_nat(n)} → ¬ Nat.Prime m")
    return (_range_theorem("prev_prime", statement, p, p, n, evidence, f"{p} is the greatest prime less than {n}"),)


EXPORTERS: dict[str, Exporter] = {"is_prime": is_prime, "factor_integer": factor_integer, "next_prime": next_prime,
                                  "prev_prime": prev_prime}
