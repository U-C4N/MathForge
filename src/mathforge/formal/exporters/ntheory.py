"""Exporters of the number theory operations (v0.10, Lean bridge).

Filled by Task 5 of docs/v0.10/stage-1-lean.md: integer_gcd, integer_lcm, integer_xgcd, mod_inverse, powmod, crt,
integer_nth_root, linear_diophantine, jacobi_symbol, legendre_symbol, two_squares, pell_fundamental, sqrt_mod,
discrete_log, totient and divisors. EXPORTERS maps an operation name to its exporter; mathforge.formal.exporters
describes the contract and the helpers, and tests/v10/cases_ntheory.py holds the cases. The scripts and the limits
were measured with Lean 4.36.0 and Mathlib v4.36.0 (docs/v0.10/notes/ntheory.md).

The statements follow the plan's table, except the two marked *, which say more than the table so that they state
everything the value claims beyond not_proved: the review of 2026-12-15 found wrong values that the table's statements
proved, a negative x and roots outside [0, p), unsorted or repeated. It also found divisors listed twice or out of
order proved, since a set literal forgets both; divisors keeps the table's statement and refuses a value that is not
strictly increasing (out_of_scope), because stating the order as List.Pairwise of a list literal made the declaration
of some 140-element lists (the divisors of 2 ^ 139 and 2 ^ 140, not those of 3 ^ 139) exceed the default heartbeats
outside the proof, where no option of a proof applies:

    integer_gcd(a, b) = g                 Int.gcd a b = g
    integer_lcm(a, b) = l                 Int.lcm a b = l
    integer_xgcd(a, b) = (g, s, t)        Int.gcd a b = g ∧ (a : ℤ) * s + b * t = g
    mod_inverse(a, m) = v, m ≥ 2          ((a : ℤ) * v) % m = 1 ∧ (0 : ℤ) ≤ v ∧ (v : ℤ) < m
    powmod(b, e, m) = r, b, e ≥ 0         b ^ e % m = r                                   (ℕ)
    crt(((a_i, m_i), ...)) = (r, M)       (r : ℤ) % m_i = a_i % m_i ∧ ... ∧ (0 : ℤ) ≤ r ∧ (r : ℤ) < M
    integer_nth_root(n, k) = r            (r : ℤ) ^ k ≤ n ∧ (n : ℤ) < (r + 1) ^ k
    linear_diophantine(a, b, c)           (a : ℤ) * x + b * y = c ∧ ∀ t : ℤ, a * (x + dx * t) + b * (y + dy * t) = c
    jacobi_symbol(a, n) = v               jacobiSym a n = v
    legendre_symbol(a, p) = v             jacobiSym a p = v
    two_squares(n) = (count, a, b)        (a : ℤ) ^ 2 + b ^ 2 = n
  * pell_fundamental(d) = (x, y)          (x : ℤ) ^ 2 - d * y ^ 2 = 1 ∧ (0 : ℤ) < x ∧ (0 : ℤ) < y
  * sqrt_mod(a, p) = (r_1, r_2)           (r_1 : ℤ) ^ 2 % p = a % p ∧ (r_2 : ℤ) ^ 2 % p = a % p
                                          ∧ (0 : ℤ) ≤ r_1 ∧ (r_1 : ℤ) < r_2 ∧ (r_2 : ℤ) < p        (one root: r_1 < p)
    discrete_log(g, h, p) = (e, order)    g ^ e % p = h % p                               (ℕ)
    totient(n) = t                        Nat.totient n = t
    divisors(n) = (d_1, ...), d_1 < ...   Nat.divisors n = {d_1, ...}

Integer statements live in ℤ, where % is Int.emod: for a positive modulus the remainder lies in [0, m), also for a
negative dividend ((-3) % 7 = 4), which mod_inverse, crt and sqrt_mod rely on. The modular powers of powmod and
discrete_log live in ℕ, so a negative base, exponent or target is out of scope there. Out of scope as well: a modulus
below 2 for mod_inverse (the engine's inverse modulo 1 is 0, and 0 is not 1 modulo 1), a modulus below 1 for the
modular powers (Nat.powMod b e 0 is b ^ e itself), and every value that states no solution (no square root, no
discrete logarithm, an inconsistent system, no representation as a sum of two squares, no integer solution), a d below
2 or a perfect square for pell_fundamental (no positive solution), more than SQRT_MOD_MAX_ROOTS roots for sqrt_mod (a
prime modulus has at most two) and divisors that are not strictly increasing. The theorems of crt, linear_diophantine,
legendre_symbol, two_squares, pell_fundamental, sqrt_mod and discrete_log list in not_proved what the value claims
beyond them (the plan's last column).

Proofs (measured; notes/ntheory.md):
- norm_num evaluates gcd, lcm, the Jacobi symbol, integer remainders, products and comparisons of literals up to the
  digit cap (MAX_DIGITS) in well under a second; linear_diophantine adds ring for the family. Lean refuses to
  evaluate a power whose exponent is above its exponentiation.threshold (256 by default), so integer_nth_root and
  totient raise the threshold to the largest exponent they write, inside the proof.
- In a Mathlib source, "b ^ e" on ℕ elaborates with Monoid.npow, while Nat.powMod_def is stated with core's
  instPowNat. Rewriting with it directly makes the kernel compare the two instances and evaluate b ^ e itself, which it
  refuses for exponents of 2 ^ 32 and more. The powmod and discrete_log proof therefore first states the bridge
  x ^ y % z = Nat.powMod x y z for variables, in the statement's own instances, rewrites with it and lets the kernel
  evaluate Nat.powMod, whose square-and-multiply recursion takes O(log e) steps on numbers below the modulus squared.
- totient and divisors use the factorization that the Result carries as evidence: the exporter checks that it
  multiplies back to n with distinct primes below FACTOR_MAX_PRIME, the proof rewrites n as the product of the prime
  powers, splits the function over the factors (Nat.totient_mul with coprimality, Nat.divisors_mul), evaluates each
  prime power (Nat.totient_prime_pow, Nat.divisors_prime_pow) with the primality of each factor proved by norm_num,
  and finishes with norm_num (totient) or decide +kernel (divisors). Deciding Nat.divisors n directly does not scale,
  and the kernel's time for the final decision grows steeply with the number of divisors and the largest exponent
  (DIVISORS_MAX_WORK).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isqrt
from typing import Any

from . import Exporter, LeanTheorem, NotExportable, lean_int, lean_nat, tactic, theorem

# Limits: past each one, a proof failed or an input could make Lean compute far more than a statement shows
# (notes/ntheory.md). Every integer literal is also capped at MAX_DIGITS digits by lean_int and lean_nat.
EXPONENT_THRESHOLD = 256      # Lean's default exponentiation.threshold; a larger exponent raises it in the proof
ROOT_MAX_BITS = 20000         # integer_nth_root: k * bit_length(r + 1), a bound on the bits of (r + 1) ^ k
CRT_MAX_CONGRUENCES = 128     # crt: congruences in one statement (256 exceed the recursion depth of elaboration)
FACTOR_MAX_PRIME = 1 << 20    # totient, divisors: every prime factor below this (norm_num proves its primality)
FACTOR_MAX_FACTORS = 32       # totient, divisors: distinct prime factors
DIVISORS_MAX_COUNT = 240      # divisors: elements of the set literal (Lean's default recursion depth elaborates it)
DIVISORS_MAX_WORK = 20000     # divisors: number of divisors times (largest exponent + 1); the kernel's time grows
                              # steeply with both (2 ^ 139: 7 s, 2 ^ 119 * 3 at 28800: 45 s, 2 ^ 239: over 500 s)
# Not a measured limit but the operation's domain: modulo a prime, a number has at most two square roots, so a value
# with more roots is a shape that sqrt_mod never returns (out_of_scope; 256 roots exceed the recursion depth).
SQRT_MOD_MAX_ROOTS = 2

_POWMOD_BRIDGE = ("have key : ∀ x y z : ℕ, x ^ y % z = Nat.powMod x y z := "
                  "fun x y z => (Nat.powMod_def x y z).symm")
_POWMOD_PROOF = tactic(_POWMOD_BRIDGE, "rw [key]", "decide +kernel")


def _integer(value: Any, what: str) -> int:
    """An exact Python int (not a bool); anything else has no statement here."""
    if type(value) is not int:
        raise NotExportable("out_of_scope", f"{what} is a {type(value).__name__}, not an integer")
    return value


def _natural(value: Any, what: str) -> int:
    """A nonnegative exact int."""
    number = _integer(value, what)
    if number < 0:
        raise NotExportable("out_of_scope", f"{what} is negative")
    return number


def _argument(arguments: Mapping[str, Any], name: str) -> Any:
    if name not in arguments:
        raise NotExportable("out_of_scope", f"the request has no argument {name}")
    return arguments[name]


def _record(value: Any, kind: str, fields: Sequence[str]) -> tuple[Any, ...]:
    """The fields of a MathForge record of the given class name, or out_of_scope."""
    if type(value).__name__ != kind or not all(hasattr(value, name) for name in fields):
        raise NotExportable("out_of_scope", f"the value is a {type(value).__name__}, not a {kind}")
    return tuple(getattr(value, name) for name in fields)


def _norm_num(*exponents: int) -> str:
    """norm_num, with Lean's exponentiation threshold raised to the largest exponent when that is above the default."""
    largest = max(exponents, default=0)
    if largest > EXPONENT_THRESHOLD:
        return tactic(f"set_option exponentiation.threshold {lean_nat(largest)} in", "norm_num")
    return tactic("norm_num")


# --- gcd, lcm, Bezout -----------------------------------------------------------------------------------------------


def integer_gcd(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, b = _integer(_argument(arguments, "a"), "a"), _integer(_argument(arguments, "b"), "b")
    g = _natural(value, "the gcd")
    A, B, G = lean_int(a), lean_int(b), lean_nat(g)
    statement = f" : Int.gcd {A} {B} = {G}"
    return (theorem("integer_gcd", statement, tactic("norm_num"), f"gcd({A}, {B}) = {G}"),)


def integer_lcm(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, b = _integer(_argument(arguments, "a"), "a"), _integer(_argument(arguments, "b"), "b")
    lcm = _natural(value, "the lcm")
    A, B, L = lean_int(a), lean_int(b), lean_nat(lcm)
    statement = f" : Int.lcm {A} {B} = {L}"
    return (theorem("integer_lcm", statement, tactic("norm_num"), f"lcm({A}, {B}) = {L}"),)


def integer_xgcd(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, b = _integer(_argument(arguments, "a"), "a"), _integer(_argument(arguments, "b"), "b")
    if type(value) is not tuple or len(value) != 3:
        raise NotExportable("out_of_scope", "the value is not a triple (g, s, t)")
    g, s, t = _natural(value[0], "the gcd"), _integer(value[1], "s"), _integer(value[2], "t")
    A, B, G, S, T = lean_int(a), lean_int(b), lean_nat(g), lean_int(s), lean_int(t)
    statement = f" : Int.gcd {A} {B} = {G} ∧ ({A} : ℤ) * {S} + {B} * {T} = {G}"
    proves = f"gcd({A}, {B}) = {G} and {A} * {S} + {B} * {T} = {G}"
    return (theorem("integer_xgcd", statement, tactic("constructor <;> norm_num"), proves),)


# --- modular arithmetic ---------------------------------------------------------------------------------------------


def mod_inverse(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a = _integer(_argument(arguments, "a"), "a")
    m = _integer(_argument(arguments, "modulus"), "the modulus")
    if m < 2:
        raise NotExportable("out_of_scope", "a modulus below 2: the inverse modulo 1 is 0, and 0 is not 1 modulo 1")
    v = _integer(value, "the inverse")
    A, M, V = lean_int(a), lean_int(m), lean_int(v)
    statement = f" : (({A} : ℤ) * {V}) % {M} = 1 ∧ (0 : ℤ) ≤ {V} ∧ ({V} : ℤ) < {M}"
    proves = f"{A} * {V} = 1 modulo {M}, with 0 ≤ {V} < {M}"
    return (theorem("mod_inverse", statement, tactic("norm_num"), proves),)


def _modulus(arguments: Mapping[str, Any], name: str) -> int:
    m = _natural(_argument(arguments, name), "the modulus")
    if m < 1:
        raise NotExportable("out_of_scope", "a modulus below 1: Nat.powMod b e 0 is the full power b ^ e")
    return m


def powmod(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    b = _natural(_argument(arguments, "base"), "the base")
    e = _natural(_argument(arguments, "exponent"), "the exponent")
    m = _modulus(arguments, "modulus")
    r = _natural(value, "the power")
    B, E, M, R = lean_nat(b), lean_nat(e), lean_nat(m), lean_nat(r)
    statement = f" : {B} ^ {E} % {M} = {R}"
    return (theorem("powmod", statement, _POWMOD_PROOF, f"{B} ^ {E} % {M} = {R}"),)


def discrete_log(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    g = _natural(_argument(arguments, "base"), "the base")
    h = _natural(_argument(arguments, "target"), "the target")
    p = _modulus(arguments, "p")
    exponent, order = _record(value, "DiscreteLogarithm", ("exponent", "order"))
    if exponent is None:
        raise NotExportable("out_of_scope", "no exponent: the target is not a power of the base")
    e = _natural(exponent, "the exponent")
    G, H, P, E = lean_nat(g), lean_nat(h), lean_nat(p), lean_nat(e)
    statement = f" : {G} ^ {E} % {P} = {H} % {P}"
    shown = f"the order {lean_nat(order)} of {G}" if type(order) is int and order >= 0 else f"the order of {G}"
    not_proved = (f"minimality of the exponent {E}", f"{shown} modulo {P}")
    return (theorem("discrete_log", statement, _POWMOD_PROOF, f"{G} ^ {E} = {H} modulo {P}", not_proved),)


def crt(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    congruences = _argument(arguments, "congruences")
    if not isinstance(congruences, (tuple, list)):
        raise NotExportable("out_of_scope", "the congruences are not a sequence of pairs")
    if len(congruences) > CRT_MAX_CONGRUENCES:
        raise NotExportable("too_large", f"more than {CRT_MAX_CONGRUENCES} congruences")
    pairs = []
    for item in congruences:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise NotExportable("out_of_scope", "a congruence is not a (residue, modulus) pair")
        a, m = _integer(item[0], "a residue"), _integer(item[1], "a modulus")
        if m < 1:
            raise NotExportable("out_of_scope", "a modulus below 1")
        pairs.append((lean_int(a), lean_int(m)))
    residue, modulus = _record(value, "CRTResult", ("residue", "modulus"))
    if residue is None or modulus is None:
        raise NotExportable("out_of_scope", "the congruences have no common solution")
    r, big = _integer(residue, "the residue"), _integer(modulus, "the modulus")
    R, BIG = lean_int(r), lean_int(big)
    parts = [f"({R} : ℤ) % {M} = {A} % {M}" for A, M in pairs]
    parts += [f"(0 : ℤ) ≤ {R}", f"({R} : ℤ) < {BIG}"]
    statement = " : " + " ∧ ".join(parts)
    count = len(pairs)
    proves = (f"{R} satisfies the {count} given congruence{'' if count == 1 else 's'}, with 0 ≤ {R} < {BIG}")
    not_proved = (f"the modulus {BIG} as the least common multiple of the moduli",
                  f"uniqueness of the solution modulo {BIG}")
    return (theorem("crt", statement, tactic("norm_num"), proves, not_proved),)


def sqrt_mod(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, p = _integer(_argument(arguments, "a"), "a"), _integer(_argument(arguments, "p"), "p")
    if p < 1:
        raise NotExportable("out_of_scope", "a modulus below 1")
    if type(value) is not tuple:
        raise NotExportable("out_of_scope", "the value is not a tuple of roots")
    if not value:
        raise NotExportable("out_of_scope", "no square root: no theorem to state")
    if len(value) > SQRT_MOD_MAX_ROOTS:
        raise NotExportable("out_of_scope", f"more than {SQRT_MOD_MAX_ROOTS} roots: modulo a prime, a number has at "
                                            f"most {SQRT_MOD_MAX_ROOTS} square roots")
    roots = [lean_int(_integer(root, "a root")) for root in value]
    A, P = lean_int(a), lean_int(p)
    squares = [f"({root} : ℤ) ^ 2 % {P} = {A} % {P}" for root in roots]
    order = [f"(0 : ℤ) ≤ {roots[0]}"] + [f"({low} : ℤ) < {high}" for low, high in zip(roots, roots[1:] + [P])]
    statement = " : " + " ∧ ".join(squares + order)
    squared = f"the square of each of {', '.join(roots)}" if len(roots) > 1 else f"the square of {roots[0]}"
    proves = f"0 ≤ {' < '.join(roots)} < {P}, and {squared} is {A} modulo {P}"
    not_proved = (f"absence of other square roots of {A} modulo {P} in [0, {P})",)
    return (theorem("sqrt_mod", statement, tactic("norm_num"), proves, not_proved),)


# --- roots, equations, symbols --------------------------------------------------------------------------------------


def integer_nth_root(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n, k = _integer(_argument(arguments, "n"), "n"), _integer(_argument(arguments, "k"), "k")
    if n < 0 or k < 1:
        raise NotExportable("out_of_scope", "a negative radicand or an exponent below 1")
    r = _natural(value, "the root")
    if k * (r + 1).bit_length() > ROOT_MAX_BITS:
        raise NotExportable("too_large", f"(r + 1) ^ k may have more than {ROOT_MAX_BITS} bits")
    R, N, K = lean_int(r), lean_int(n), lean_nat(k)
    statement = f" : ({R} : ℤ) ^ {K} ≤ {N} ∧ ({N} : ℤ) < ({R} + 1) ^ {K}"
    proves = f"{R} ^ {K} ≤ {N} < ({R} + 1) ^ {K}"
    return (theorem("integer_nth_root", statement, _norm_num(k), proves),)


def linear_diophantine(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, b, c = (_integer(_argument(arguments, name), name) for name in ("a", "b", "c"))
    x, y, dx, dy = _record(value, "DiophantineSolution", ("x", "y", "dx", "dy"))
    if x is None:
        raise NotExportable("out_of_scope", "no integer solution: no theorem to state")
    A, B, C = lean_int(a), lean_int(b), lean_int(c)
    X, Y, DX, DY = (lean_int(_integer(item, name)) for item, name in ((x, "x"), (y, "y"), (dx, "dx"), (dy, "dy")))
    statement = (f" : ({A} : ℤ) * {X} + {B} * {Y} = {C} ∧ "
                 f"∀ t : ℤ, {A} * ({X} + {DX} * t) + {B} * ({Y} + {DY} * t) = {C}")
    proves = f"{A} * ({X} + {DX} * t) + {B} * ({Y} + {DY} * t) = {C} for every integer t"
    not_proved = ("completeness: that every integer solution has this form",)
    return (theorem("linear_diophantine", statement, tactic("exact ⟨by norm_num, fun t => by ring⟩"), proves,
                    not_proved),)


def _odd_positive(value: Any, what: str) -> int:
    number = _integer(value, what)
    if number < 1 or number % 2 == 0:
        raise NotExportable("out_of_scope", f"{what} is not an odd positive integer")
    return number


def jacobi_symbol(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, n = _integer(_argument(arguments, "a"), "a"), _odd_positive(_argument(arguments, "n"), "n")
    A, N, V = lean_int(a), lean_nat(n), lean_int(_integer(value, "the symbol"))
    statement = f" : jacobiSym {A} {N} = {V}"
    return (theorem("jacobi_symbol", statement, tactic("norm_num"), f"the Jacobi symbol of {A} over {N} is {V}"),)


def legendre_symbol(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    a, p = _integer(_argument(arguments, "a"), "a"), _odd_positive(_argument(arguments, "p"), "p")
    A, P, V = lean_int(a), lean_nat(p), lean_int(_integer(value, "the symbol"))
    statement = f" : jacobiSym {A} {P} = {V}"
    not_proved = (f"primality of {P}, which makes the Jacobi symbol the Legendre symbol",)
    return (theorem("legendre_symbol", statement, tactic("norm_num"), f"the Jacobi symbol of {A} over {P} is {V}",
                    not_proved),)


def two_squares(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _integer(_argument(arguments, "n"), "n")
    count, a, b = _record(value, "SumOfTwoSquares", ("count", "a", "b"))
    if a is None or b is None:
        raise NotExportable("out_of_scope", "no representation as a sum of two squares: no theorem to state")
    A, B, N = lean_int(_integer(a, "a")), lean_int(_integer(b, "b")), lean_int(n)
    statement = f" : ({A} : ℤ) ^ 2 + {B} ^ 2 = {N}"
    shown = f", {lean_nat(count)}" if type(count) is int and count >= 0 else ""
    not_proved = (f"the number of representations{shown}",)
    return (theorem("two_squares", statement, tactic("norm_num"), f"{A} ^ 2 + {B} ^ 2 = {N}", not_proved),)


def pell_fundamental(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    d = _integer(_argument(arguments, "d"), "d")
    D = lean_int(d)  # Before isqrt: a d beyond MAX_DIGITS is too_large.
    if d < 2 or isqrt(d) ** 2 == d:
        raise NotExportable("out_of_scope", "Pell's equation is stated for d ≥ 2 that is not a perfect square")
    if type(value) is not tuple or len(value) != 2:
        raise NotExportable("out_of_scope", "the value is not a pair (x, y)")
    X, Y = lean_int(_integer(value[0], "x")), lean_int(_integer(value[1], "y"))
    statement = f" : ({X} : ℤ) ^ 2 - {D} * {Y} ^ 2 = 1 ∧ (0 : ℤ) < {X} ∧ (0 : ℤ) < {Y}"
    proves = f"{X} ^ 2 - {D} * {Y} ^ 2 = 1 with {X} > 0 and {Y} > 0"
    not_proved = ("minimality: that no smaller positive solution exists",)
    return (theorem("pell_fundamental", statement, tactic("constructor <;> norm_num"), proves, not_proved),)


# --- totient and divisors from the factorization --------------------------------------------------------------------


def _is_small_prime(p: int) -> bool:
    """Primality by trial division; only called below FACTOR_MAX_PRIME."""
    if p < 2:
        return False
    return all(p % divisor for divisor in range(2, isqrt(p) + 1))


def _factorization(n: int, evidence: Any) -> tuple[tuple[int, int], ...]:
    """The prime powers (p, k) of n > 1 from the evidence (IntegerFactorization, certificate), checked here with exact
    arithmetic: increasing primes below FACTOR_MAX_PRIME, positive exponents, product n."""
    found = evidence[0] if type(evidence) is tuple and evidence else None
    if type(found).__name__ != "IntegerFactorization" or not hasattr(found, "factors") \
            or not hasattr(found, "sign"):
        raise NotExportable("out_of_scope", "no factorization of n in the evidence")
    factors = found.factors
    if found.sign != 1 or type(factors) is not tuple or not factors:
        raise NotExportable("out_of_scope", "the evidence does not factor a positive n")
    if len(factors) > FACTOR_MAX_FACTORS:
        raise NotExportable("too_large", f"more than {FACTOR_MAX_FACTORS} distinct prime factors")
    checked = []
    product = 1
    previous = 1
    for item in factors:
        if type(item) is not tuple or len(item) != 2 or type(item[0]) is not int or type(item[1]) is not int:
            raise NotExportable("out_of_scope", "a factor of the evidence is not a (prime, exponent) pair")
        p, k = item
        if p <= previous or k < 1:
            raise NotExportable("out_of_scope", "the factors of the evidence are not increasing prime powers")
        if p >= FACTOR_MAX_PRIME:
            raise NotExportable("too_large", f"a prime factor of at least {FACTOR_MAX_PRIME}, beyond norm_num's "
                                             "primality proofs")
        if not _is_small_prime(p) or k > n.bit_length():
            raise NotExportable("out_of_scope", "the evidence does not factor n into primes")
        previous = p
        checked.append((p, k))
        product *= p ** k
        if product > n:
            break
    if product != n:
        raise NotExportable("out_of_scope", "the factorization of the evidence does not multiply back to n")
    return tuple(checked)


def _power(p: int, k: int) -> str:
    return f"{lean_nat(p)} ^ {lean_nat(k)}"


def _product(factors: Sequence[tuple[int, int]]) -> str:
    """p1 ^ k1 * (p2 ^ k2 * p3 ^ k3): nested to the right, so each split takes the first factor off."""
    text = _power(*factors[-1])
    for p, k in reversed(factors[:-1]):
        text = f"{_power(p, k)} * ({text})" if " * " in text else f"{_power(p, k)} * {text}"
    return text


def _grouped(factors: Sequence[tuple[int, int]]) -> str:
    """The product of the factors as one parenthesized term, an argument of a function."""
    return f"({_product(factors)})"


def _prime(p: int) -> str:
    return f"(by norm_num : Nat.Prime {lean_nat(p)})"


def _threshold(factors: Sequence[tuple[int, int]]) -> list[str]:
    """The step that raises Lean's exponentiation threshold to the largest exponent, when that is above the default;
    the further steps of the proof are its scope."""
    largest = max(k for _, k in factors)
    return [f"set_option exponentiation.threshold {lean_nat(largest)} in"] if largest > EXPONENT_THRESHOLD else []


def totient(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _integer(_argument(arguments, "n"), "n")
    if n < 1:
        raise NotExportable("out_of_scope", "Nat.totient is stated for n ≥ 1")
    t = _natural(value, "the totient")
    N, T = lean_nat(n), lean_nat(t)
    statement = f" : Nat.totient {N} = {T}"
    proves = f"the Euler totient of {N} is {T}"
    if n == 1:
        return (theorem("totient", statement, tactic("decide"), proves),)
    factors = _factorization(n, evidence)
    steps = _threshold(factors) + [f"rw [show ({N} : ℕ) = {_product(factors)} by norm_num]"]
    for index in range(len(factors) - 1):
        steps.append(f"rw [Nat.totient_mul (by norm_num : Nat.Coprime ({_power(*factors[index])}) "
                     f"{_grouped(factors[index + 1:])})]")
    for p, k in factors:
        steps.append(f"rw [Nat.totient_prime_pow {_prime(p)} (by norm_num : 0 < {lean_nat(k)})]")
    steps.append("norm_num")
    return (theorem("totient", statement, tactic(*steps), proves),)


def divisors(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    n = _integer(_argument(arguments, "n"), "n")
    if n < 1:
        raise NotExportable("out_of_scope", "Nat.divisors is stated for n ≥ 1")
    if type(value) is not tuple:
        raise NotExportable("out_of_scope", "the value is not a tuple of divisors")
    if len(value) > DIVISORS_MAX_COUNT:
        raise NotExportable("too_large", f"more than {DIVISORS_MAX_COUNT} divisors")
    numbers = [_natural(item, "a divisor") for item in value]
    if any(low >= high for low, high in zip(numbers, numbers[1:])):
        raise NotExportable("out_of_scope", "the divisors are not strictly increasing: the set literal would hide a "
                                            "repetition or the order")
    shown = [lean_nat(number) for number in numbers]
    N = lean_nat(n)
    written = "{" + ", ".join(shown) + "}" if shown else "∅"
    statement = f" : Nat.divisors {N} = {written}"
    proves = (f"the positive divisors of {N} are exactly the {len(shown)} listed numbers" if len(shown) != 1
              else f"the only positive divisor of {N} is the listed number")
    if n == 1:
        return (theorem("divisors", statement, tactic("decide"), proves),)
    factors = _factorization(n, evidence)
    count = 1
    for _, k in factors:
        count *= k + 1
    if count > DIVISORS_MAX_COUNT:
        raise NotExportable("too_large", f"more than {DIVISORS_MAX_COUNT} divisors")
    if count * (max(k for _, k in factors) + 1) > DIVISORS_MAX_WORK:
        raise NotExportable("too_large", f"the number of divisors times the largest exponent plus one is above "
                                         f"{DIVISORS_MAX_WORK}")
    steps = _threshold(factors) + [f"rw [show Nat.divisors {N} = Nat.divisors ({_product(factors)}) by norm_num]"]
    if len(factors) > 1:
        steps.append("simp only [Nat.divisors_mul]")
    for p, k in factors:
        steps.append(f"rw [Nat.divisors_prime_pow {_prime(p)} {lean_nat(k)}]")
    steps.append("decide +kernel")
    return (theorem("divisors", statement, tactic(*steps), proves),)


EXPORTERS: dict[str, Exporter] = {
    "integer_gcd": integer_gcd,
    "integer_lcm": integer_lcm,
    "integer_xgcd": integer_xgcd,
    "mod_inverse": mod_inverse,
    "powmod": powmod,
    "crt": crt,
    "integer_nth_root": integer_nth_root,
    "linear_diophantine": linear_diophantine,
    "jacobi_symbol": jacobi_symbol,
    "legendre_symbol": legendre_symbol,
    "two_squares": two_squares,
    "pell_fundamental": pell_fundamental,
    "sqrt_mod": sqrt_mod,
    "discrete_log": discrete_log,
    "totient": totient,
    "divisors": divisors,
}
