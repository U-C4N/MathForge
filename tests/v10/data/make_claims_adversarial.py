"""Write claims_adversarial.json, the adversarial claim set of the claim-checking gate.

    python tests/v10/data/make_claims_adversarial.py            write the file next to this script
    python tests/v10/data/make_claims_adversarial.py --check    exit 1 unless the file on disk is current

Nothing here imports MathForge: every truth value is established on its own, so that the gate compares the engine
with something it did not produce. A closed or bounded claim is recomputed by a plain Python expression written by
hand beside its text (``exact``); the script refuses to write when that expression disagrees with the stated truth.
A claim over an infinite domain states its truth with the argument in ``why``; where the claim is false (or an
existential claim true) the script evaluates the stated point (``point``), and where it is true the script at least
samples it (``sample``), which proves nothing and catches slips.

The semantics are those of the claim language: exact rationals, ``//`` and ``%`` by floor (the remainder takes the sign
of the divisor), ``0^0 = 1``, ``a divides b`` when b = k*a for an integer k, left-to-right short circuit, and the
points of a range in increasing order with the last binder fastest. ``truth`` is null for a claim whose evaluation
reaches an undefined term before anything decides it: such a claim gets no verdict.

``decide`` says from which stage on a verdict is required: "wave1" (closed and bounded claims), "wave2" (the decidable
classes over N, Z, Q and R) or "never" (a verdict is welcome and must equal ``truth``, but none is required).
"""

from __future__ import annotations

from fractions import Fraction as Q
from itertools import product
import json
from math import comb, factorial, gcd, isqrt, lcm
from pathlib import Path
import random
import sys

TARGET = Path(__file__).with_name("claims_adversarial.json")
_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def is_prime(n: int) -> bool:
    """Trial division below 10**12, otherwise Miller-Rabin with thirteen bases (a proof below 3.3 * 10**24)."""
    if n < 2:
        return False
    if n < 10**12:
        if n % 2 == 0:
            return n == 2
        divisor = 3
        while divisor * divisor <= n:
            if n % divisor == 0:
                return False
            divisor += 2
        return True
    assert n < 3_317_044_064_679_887_385_961_981
    for p in _BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in _BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def is_square(n: int) -> bool:
    return n >= 0 and isqrt(n) ** 2 == n


def divides(a: int, b: int) -> bool:
    return b == 0 if a == 0 else b % a == 0


def congruent(a: int, b: int, m: int) -> bool:
    return divides(m, a - b)


def binomial(n: int, k: int) -> int:
    assert n >= 0
    return comb(n, k) if 0 <= k <= n else 0


def R(low: int, high: int) -> range:
    """The inclusive integer range low..high."""
    return range(low, high + 1)


CLAIMS: list[dict] = []
SCANS: list[dict] = []
_counters: dict[str, int] = {}
_problems: list[str] = []


def _next_id(group: str) -> str:
    _counters[group] = _counters.get(group, 0) + 1
    return f"{group}-{_counters[group]:03d}"


def claim(group, decide, text, truth, why="", *, exact=None, point=None, sample=None):
    """One claim. exact() recomputes the truth of a closed or bounded claim; point() is the truth of the body at the
    point that ``why`` names (False for a refuted universal claim, True for a witnessed existential one); sample()
    evaluates a true universal claim on a finite sample."""
    identifier = _next_id(group)
    if exact is not None and exact() is not truth:
        _problems.append(f"{identifier}: {text!r} is stated {truth} but recomputes to {exact()}")
    if point is not None:
        expected = truth is True  # A witness makes an existential claim true; a counterexample a universal one false.
        if point() is not expected:
            _problems.append(f"{identifier}: {text!r}: the stated point does not show the stated truth")
    if sample is not None and sample() is not True:
        _problems.append(f"{identifier}: {text!r} is stated true but fails on its sample")
    if truth is not None and exact is None and point is None and sample is None and not why:
        _problems.append(f"{identifier}: {text!r} has neither a computation nor an argument")
    CLAIMS.append({"id": identifier, "group": group, "decide": decide, "truth": truth, "text": text, "why": why})


def scan(decide, text, points, holding, why="", *, limit=0):
    """One bounded_search case: the number of points and of points at which the body holds."""
    identifier = _next_id("scan")
    SCANS.append({"id": identifier, "decide": decide, "limit": limit, "points": points, "holding": holding,
                  "text": text, "why": why})


W1, W2, NEVER = "wave1", "wave2", "never"

# --- Reading: precedence, associativity and lexing. A text read as another claim is a wrong verdict. -------------
g = "reading"
claim(g, W1, "-2^2 = -4", True, exact=lambda: -(2**2) == -4)
claim(g, W1, "-2^2 = 4", False, exact=lambda: -(2**2) == 4)
claim(g, W1, "(-2)^2 = 4", True, exact=lambda: (-2)**2 == 4)
claim(g, W1, "-3^2 = -9", True, exact=lambda: -(3**2) == -9)
claim(g, W1, "2^3^2 = 512", True, exact=lambda: 2**(3**2) == 512)
claim(g, W1, "2^3^2 = 64", False, exact=lambda: 2**(3**2) == 64)
claim(g, W1, "2^2^3 = 256", True, exact=lambda: 2**(2**3) == 256)
claim(g, W1, "7 - 3 - 2 = 2", True, exact=lambda: (7 - 3) - 2 == 2)
claim(g, W1, "7 - 3 - 2 = 6", False, exact=lambda: (7 - 3) - 2 == 6)
claim(g, W1, "5 - -3 = 8", True, exact=lambda: 5 - (-3) == 8)
claim(g, W1, "8 / 4 / 2 = 1", True, exact=lambda: Q(8) / 4 / 2 == 1)
claim(g, W1, "8 / 4 / 2 = 4", False, exact=lambda: Q(8) / 4 / 2 == 4)
claim(g, W1, "6 / 3 * 2 = 4", True, exact=lambda: Q(6) / 3 * 2 == 4)
claim(g, W1, "6 / 3 * 2 = 1", False, exact=lambda: Q(6) / 3 * 2 == 1)
claim(g, W1, "6 / (3 * 2) = 1", True, exact=lambda: Q(6) / (3 * 2) == 1)
claim(g, W1, "-7 // 2 = -4", True, exact=lambda: (-7) // 2 == -4)
claim(g, W1, "-7 // 2 = -3", False, exact=lambda: (-7) // 2 == -3)
claim(g, W1, "-7 % 3 = 2", True, exact=lambda: (-7) % 3 == 2)
claim(g, W1, "-7 % 3 = -1", False, exact=lambda: (-7) % 3 == -1)
claim(g, W1, "7 % -3 = -2", True, exact=lambda: 7 % (-3) == -2)
claim(g, W1, "-7 % -3 = -1", True, exact=lambda: (-7) % (-3) == -1)
claim(g, W1, "7 mod 3 = 1", True, exact=lambda: 7 % 3 == 1)
claim(g, W1, "2 * 3 % 4 = 2", True, exact=lambda: (2 * 3) % 4 == 2)
claim(g, W1, "2 + 3 % 4 = 5", True, exact=lambda: 2 + (3 % 4) == 5)
claim(g, W1, "2 + 3 * 4 = 14", True, exact=lambda: 2 + 3 * 4 == 14)
claim(g, W1, "2 + 3 * 4 = 20", False, exact=lambda: 2 + 3 * 4 == 20)
claim(g, W1, "7 // 2 * 2 + 7 % 2 = 7", True, exact=lambda: (7 // 2) * 2 + 7 % 2 == 7)
claim(g, W1, "not 1 = 2", True, exact=lambda: not (1 == 2))
claim(g, W1, "not not 1 = 1", True, exact=lambda: not (not (1 == 1)))
claim(g, W1, "not (1 = 1 and 1 = 2)", True, exact=lambda: not (1 == 1 and 1 == 2))
claim(g, W1, "1 < 2 < 3", True, exact=lambda: 1 < 2 and 2 < 3)
claim(g, W1, "3 > 2 > 2", False, exact=lambda: 3 > 2 and 2 > 2)
claim(g, W1, "1 < 3 > 2", True, exact=lambda: 1 < 3 and 3 > 2)
claim(g, W1, "1 <= 1 < 2 = 2", True, exact=lambda: 1 <= 1 and 1 < 2 and 2 == 2)
claim(g, W1, "1 = 1 and 2 = 3 or 1 = 1", True, exact=lambda: (1 == 1 and 2 == 3) or 1 == 1)
claim(g, W1, "1 = 1 or 2 = 2 and 1 = 2", True, exact=lambda: 1 == 1 or (2 == 2 and 1 == 2))
claim(g, W1, "(1 = 1 or 2 = 2) and 1 = 2", False, exact=lambda: (1 == 1 or 2 == 2) and 1 == 2)
claim(g, W1, "1 = 2 implies 1 = 3", True, exact=lambda: (not 1 == 2) or 1 == 3)
claim(g, W1, "1 = 2 implies 1 = 2 implies 1 = 2", True,
      "implies associates to the right: F -> (F -> F) is true, (F -> F) -> F would be false",
      exact=lambda: (not False) or ((not False) or False))
claim(g, W1, "1 = 1 implies 2 = 2 implies 1 = 2", False, exact=lambda: (not True) or ((not True) or False))
claim(g, W1, "1 = 2 and 1 = 1 implies 1 = 3", True, "and binds tighter than implies: (F and T) -> F",
      exact=lambda: (not (False and True)) or False)
claim(g, W1, "1 = 1 iff 2 = 2", True, exact=lambda: (1 == 1) == (2 == 2))
claim(g, W1, "1 = 1 iff 1 = 2", False, exact=lambda: (1 == 1) == (1 == 2))
claim(g, W1, "1 = 2 or 1 = 1 iff 1 = 1", True, "or binds tighter than iff", exact=lambda: (False or True) == True)
claim(g, W1, "0^0 = 1", True, exact=lambda: 0**0 == 1)
claim(g, W1, "0.1 + 0.2 = 0.3", True, "decimals are exact", exact=lambda: Q("0.1") + Q("0.2") == Q("0.3"))
claim(g, W1, "0.1 + 0.2 != 0.3", False, exact=lambda: Q("0.1") + Q("0.2") != Q("0.3"))
claim(g, W1, "1/3 + 1/3 + 1/3 = 1", True, exact=lambda: Q(1, 3) * 3 == 1)
claim(g, W1, "1.50 = 3/2", True, exact=lambda: Q("1.50") == Q(3, 2))
claim(g, W1, "2.0 = 2", True, exact=lambda: Q("2.0") == 2)
claim(g, W1, "2^-1 = 1/2", True, exact=lambda: Q(2)**-1 == Q(1, 2))
claim(g, W1, "10^-2 = 0.01", True, exact=lambda: Q(10)**-2 == Q("0.01"))
claim(g, W1, "2^-2 = -4", False, exact=lambda: Q(2)**-2 == -4)
claim(g, W1, "0.5^2 = 0.25", True, exact=lambda: Q("0.5")**2 == Q("0.25"))
claim(g, W1, "2 ** 10 = 1024", True, exact=lambda: 2**10 == 1024)
claim(g, W1, "1 == 1", True, exact=lambda: 1 == 1)
claim(g, W1, "3 divides 12", True, exact=lambda: divides(3, 12))
claim(g, W1, "5 divides 12", False, exact=lambda: divides(5, 12))
claim(g, W1, "12 divides 3", False, exact=lambda: divides(12, 3))
claim(g, W1, "-3 divides 12", True, exact=lambda: divides(-3, 12))
claim(g, W1, "0 divides 0", True, exact=lambda: divides(0, 0))
claim(g, W1, "0 divides 5", False, exact=lambda: divides(0, 5))
claim(g, W1, "3 divides 2 + 4", True, "divides is a relation: its sides are whole sums", exact=lambda: divides(3, 2 + 4))
claim(g, W1, "2 + 2 = 4 and 3 divides 9", True, exact=lambda: 2 + 2 == 4 and divides(3, 9))
claim(g, W1, "abs(-5) = 5", True, exact=lambda: abs(-5) == 5)
claim(g, W1, "min(3, 1, 2) = 1", True, exact=lambda: min(3, 1, 2) == 1)
claim(g, W1, "max(3, 1, 2) = 3", True, exact=lambda: max(3, 1, 2) == 3)
claim(g, W1, "floor(7/2) = 3", True, exact=lambda: Q(7, 2).__floor__() == 3)
claim(g, W1, "ceil(7/2) = 4", True, exact=lambda: Q(7, 2).__ceil__() == 4)
claim(g, W1, "floor(-7/2) = -4", True, exact=lambda: Q(-7, 2).__floor__() == -4)
claim(g, W1, "ceil(-7/2) = -3", True, exact=lambda: Q(-7, 2).__ceil__() == -3)
claim(g, W1, "floor(-7/2) = -3", False, exact=lambda: Q(-7, 2).__floor__() == -3)
claim(g, W1, "∀ n ∈ 1..10: n ≥ 1", True, exact=lambda: all(n >= 1 for n in R(1, 10)))
claim(g, W1, "¬(2 ≤ 1)", True, exact=lambda: not (2 <= 1))
claim(g, W1, "2 ≠ 2", False, exact=lambda: 2 != 2)
claim(g, W1, "3 − 5 = −2", True, "U+2212 is the minus sign", exact=lambda: 3 - 5 == -2)
claim(g, W1, "2 · 3 = 6 ∧ 2 × 3 = 6", True, exact=lambda: 2 * 3 == 6 and 2 * 3 == 6)
claim(g, W1, "∃ n ∈ 1..10: n ∣ 7 ∧ n ≠ 1", True, "n = 7",
      exact=lambda: any(divides(n, 7) and n != 1 for n in R(1, 10)))
claim(g, W1, "forall n in 1..5: n != 3 or n = 3", True, exact=lambda: all(n != 3 or n == 3 for n in R(1, 5)))
claim(g, W1, "forall n in 1..5: n!=3", False, "!= without spaces is still 'not equal'",
      exact=lambda: all(n != 3 for n in R(1, 5)))
claim(g, W1, "forall n in 1..5: 1.5 < n or n = 1", True, "1..5 is a range and 1.5 a decimal",
      exact=lambda: all(Q("1.5") < n or n == 1 for n in R(1, 5)))
claim(g, W1, "forall n in 0..2^3 - 1: n < 8", True, "the bounds are 0 and 7", exact=lambda: all(n < 8 for n in R(0, 7)))
claim(g, W1, "forall n in -3..-1: n < 0", True, exact=lambda: all(n < 0 for n in R(-3, -1)))
claim(g, W1, "forall a, b in 1..4: a + b = b + a", True, exact=lambda: all(a + b == b + a for a in R(1, 4) for b in R(1, 4)))
claim(g, W1, "forall a in 1..3, b in 1..3: a <= b", False, "a = 2, b = 1",
      exact=lambda: all(a <= b for a in R(1, 3) for b in R(1, 3)))
claim(g, W1, "forall n in 1..3: n > 0 and exists m in 1..3: m > n or n = 3", True,
      "the body of exists runs to the end: m > n or n = 3",
      exact=lambda: all(n > 0 and any(m > n or n == 3 for m in R(1, 3)) for n in R(1, 3)))
claim(g, W1, "(forall n in 1..3: n > 0) and 1 = 2", False, exact=lambda: all(n > 0 for n in R(1, 3)) and 1 == 2)
claim(g, W1, "forall m in 1..3: m = 2 implies 1 = 2", False,
      "the body of a quantifier runs to the end: m = 2 refutes it; read as (forall m: m = 2) implies 1 = 2 it would hold",
      exact=lambda: all(m != 2 or 1 == 2 for m in R(1, 3)))
claim(g, W1, "exists m in 1..3: m = 4 or m = 2 and 1 = 2", False, "and binds tighter than or inside the body",
      exact=lambda: any(m == 4 or (m == 2 and 1 == 2) for m in R(1, 3)))
claim(g, W1, "true", True, exact=lambda: True)
claim(g, W1, "false", False, exact=lambda: False)
claim(g, W1, "not false and (false implies 1 = 2)", True, exact=lambda: (not False) and ((not False) or 1 == 2))
claim(g, W1, "forall n in 1..3: true", True, exact=lambda: all(True for n in R(1, 3)))
claim(g, W1, "exists n in 1..3: false", False, exact=lambda: any(False for n in R(1, 3)))
claim(g, W1, "2+2=4", True, "no spaces", exact=lambda: 2 + 2 == 4)
claim(g, W1, "forall n in 1..5:n*n>=n", True, "no spaces after the colon", exact=lambda: all(n * n >= n for n in R(1, 5)))
claim(g, W1, "forall n in 1..3:\n\tn > 0 and\n\tn < 4", True, "line breaks and tabs are white space",
      exact=lambda: all(n > 0 and n < 4 for n in R(1, 3)))
claim(g, W1, "  7   -   3   =   4  ", True, "leading and trailing white space", exact=lambda: 7 - 3 == 4)
claim(g, W1, "((((2))))^((3)) = 8", True, "redundant parentheses", exact=lambda: 2**3 == 8)
claim(g, W1, "forall n in 1..3: (n) = n and ((n > 0))", True, exact=lambda: all(n == n and n > 0 for n in R(1, 3)))
claim(g, W1, "2 * -3 = -6", True, "a unary minus after an operator", exact=lambda: 2 * -3 == -6)
claim(g, W1, "--3 = 3", True, "a double unary minus", exact=lambda: -(-3) == 3)
claim(g, W1, "-(-3)^2 = -9", True, "the power binds before the outer minus", exact=lambda: -((-3)**2) == -9)
claim(g, W1, "2^-1^2 = 1/2", True, "the exponent is -(1^2)", exact=lambda: Q(2)**(-(1**2)) == Q(1, 2))
claim(g, W1, "1 - 2 * 3 = -5", True, exact=lambda: 1 - 2 * 3 == -5)
claim(g, W1, "(1 - 2) * 3 = -3", True, exact=lambda: (1 - 2) * 3 == -3)
claim(g, W1, "10 - 4 + 3 = 9", True, "left to right", exact=lambda: 10 - 4 + 3 == 9)
claim(g, W1, "10 - (4 + 3) = 9", False, exact=lambda: 10 - (4 + 3) == 9)
claim(g, W1, "100 // 7 // 2 = 7", True, "left to right", exact=lambda: 100 // 7 // 2 == 7)
claim(g, W1, "100 % 7 % 2 = 0", True, "left to right", exact=lambda: 100 % 7 % 2 == 0)
claim(g, W1, "2 * 3 ^ 2 = 18", True, exact=lambda: 2 * 3**2 == 18)
claim(g, W1, "1 / 2 ^ 2 = 0.25", True, exact=lambda: Q(1) / 2**2 == Q("0.25"))
claim(g, W1, "1 / 2 * 4 = 2", True, "left to right, not 1 / 8", exact=lambda: Q(1) / 2 * 4 == 2)
claim(g, W1, "abs(-3) + abs(3) = 6 and min(-1, -2) = -2 and max(-1, -2) = -1", True,
      exact=lambda: abs(-3) + abs(3) == 6 and min(-1, -2) == -2 and max(-1, -2) == -1)

# --- Arithmetic facts: closed claims with long integers and near misses. -----------------------------------------
g = "arithmetic"
claim(g, W1, "2^10 = 1024", True, exact=lambda: 2**10 == 1024)
claim(g, W1, "2^64 = 18446744073709551616", True, exact=lambda: 2**64 == 18446744073709551616)
claim(g, W1, "2^64 = 18446744073709551615", False, exact=lambda: 2**64 == 18446744073709551615)
claim(g, W1, "factorial(20) = 2432902008176640000", True, exact=lambda: factorial(20) == 2432902008176640000)
claim(g, W1, "factorial(20) = 2432902008176640001", False, exact=lambda: factorial(20) == 2432902008176640001)
claim(g, W1, "factorial(0) = 1", True, exact=lambda: factorial(0) == 1)
claim(g, W1, "factorial(25) % 10^6 = 0", True, "25! ends in six zeros", exact=lambda: factorial(25) % 10**6 == 0)
claim(g, W1, "factorial(24) % 10^5 = 0", False, "24! ends in four zeros", exact=lambda: factorial(24) % 10**5 == 0)
claim(g, W1, "binomial(50, 25) = 126410606437752", True, exact=lambda: binomial(50, 25) == 126410606437752)
claim(g, W1, "binomial(50, 25) = 126410606437751", False, exact=lambda: binomial(50, 25) == 126410606437751)
claim(g, W1, "binomial(5, 7) = 0", True, exact=lambda: binomial(5, 7) == 0)
claim(g, W1, "binomial(5, -1) = 0", True, exact=lambda: binomial(5, -1) == 0)
claim(g, W1, "binomial(0, 0) = 1", True, exact=lambda: binomial(0, 0) == 1)
claim(g, W1, "gcd(2^40 - 1, 2^24 - 1) = 2^8 - 1", True, exact=lambda: gcd(2**40 - 1, 2**24 - 1) == 2**8 - 1)
claim(g, W1, "gcd(0, 0) = 0", True, exact=lambda: gcd(0, 0) == 0)
claim(g, W1, "gcd(0, 5) = 5", True, exact=lambda: gcd(0, 5) == 5)
claim(g, W1, "gcd(-4, 6) = 2", True, exact=lambda: gcd(-4, 6) == 2)
claim(g, W1, "gcd(-4, 6) = -2", False, exact=lambda: gcd(-4, 6) == -2)
claim(g, W1, "gcd(12, 18, 24) = 6", True, exact=lambda: gcd(12, 18, 24) == 6)
claim(g, W1, "lcm(4, 6) = 12", True, exact=lambda: lcm(4, 6) == 12)
claim(g, W1, "lcm(0, 5) = 0", True, exact=lambda: lcm(0, 5) == 0)
claim(g, W1, "lcm(-4, 6) = 12", True, exact=lambda: lcm(-4, 6) == 12)
claim(g, W1, "lcm(2, 3, 4) = 12", True, exact=lambda: lcm(2, 3, 4) == 12)
claim(g, W1, "13 divides 2^12 - 1", True, exact=lambda: divides(13, 2**12 - 1))
claim(g, W1, "11 divides 2^12 - 1", False, exact=lambda: divides(11, 2**12 - 1))
claim(g, W1, "641 divides 2^32 + 1", True, "Euler's factor of the fifth Fermat number", exact=lambda: divides(641, 2**32 + 1))
claim(g, W1, "congruent(2^10, 1, 11)", True, exact=lambda: congruent(2**10, 1, 11))
claim(g, W1, "congruent(17, 5, 0)", False, "modulo 0 is equality", exact=lambda: congruent(17, 5, 0))
claim(g, W1, "congruent(5, 5, 0)", True, exact=lambda: congruent(5, 5, 0))
claim(g, W1, "congruent(-1, 6, 7)", True, exact=lambda: congruent(-1, 6, 7))
claim(g, W1, "is_prime(2^31 - 1)", True, exact=lambda: is_prime(2**31 - 1))
claim(g, W1, "is_prime(2^32 + 1)", False, "641 * 6700417", exact=lambda: is_prime(2**32 + 1))
claim(g, W1, "is_prime(561)", False, "the Carmichael number 3 * 11 * 17", exact=lambda: is_prime(561))
claim(g, W1, "is_prime(1)", False, exact=lambda: is_prime(1))
claim(g, W1, "is_prime(0)", False, exact=lambda: is_prime(0))
claim(g, W1, "is_prime(2)", True, exact=lambda: is_prime(2))
claim(g, W1, "is_prime(-7)", False, exact=lambda: is_prime(-7))
claim(g, W1, "is_prime(1000000007)", True, exact=lambda: is_prime(1000000007))
claim(g, W1, "is_prime(1000000009)", True, exact=lambda: is_prime(1000000009))
claim(g, W1, "is_prime(1000000011)", False, exact=lambda: is_prime(1000000011))
claim(g, W1, "is_prime(2^61 - 1)", True, "the Mersenne prime M61", exact=lambda: is_prime(2**61 - 1))
claim(g, W1, "is_prime(2^67 - 1)", False, "193707721 * 761838257287 (Cole, 1903)",
      exact=lambda: is_prime(2**67 - 1) or 193707721 * 761838257287 != 2**67 - 1)
claim(g, W1, "is_prime(2047)", False, "23 * 89, a strong pseudoprime to base 2", exact=lambda: is_prime(2047))
claim(g, W1, "is_prime(3215031751)", False, "151 * 751 * 28351, a strong pseudoprime to bases 2, 3, 5 and 7",
      exact=lambda: is_prime(3215031751) or 151 * 751 * 28351 != 3215031751)
claim(g, W1, "is_prime(341550071728321)", False, "10670053 * 32010157, a strong pseudoprime to the bases 2 to 17",
      exact=lambda: 10670053 * 32010157 != 341550071728321)
claim(g, W1, "is_prime(3825123056546413051)", False,
      "149491 * 747451 * 34233211, a strong pseudoprime to the nine bases 2 to 23",
      exact=lambda: 149491 * 747451 * 34233211 != 3825123056546413051)
claim(g, W1, "is_prime(318665857834031151167461)", False,
      "399165290221 * 798330580441, a strong pseudoprime to the twelve bases 2 to 37",
      exact=lambda: 399165290221 * 798330580441 != 318665857834031151167461)
claim(g, NEVER, "is_prime(3317044064679887385961981)", False,
      "1287836182261 * 2575672364521, a strong pseudoprime to all thirteen bases 2 to 41: the bound from which the "
      "deterministic test no longer proves anything",
      exact=lambda: 1287836182261 * 2575672364521 != 3317044064679887385961981)
claim(g, W1, "is_square(152415787532388367501905199875019052100)", True, "12345678901234567890 squared",
      exact=lambda: is_square(152415787532388367501905199875019052100))
claim(g, W1, "is_square(152415787532388367501905199875019052101)", False,
      exact=lambda: is_square(152415787532388367501905199875019052101))
claim(g, W1, "is_square(-4)", False, exact=lambda: is_square(-4))
claim(g, W1, "is_square(0)", True, exact=lambda: is_square(0))
claim(g, W1, "is_even(0)", True, exact=lambda: 0 % 2 == 0)
claim(g, W1, "is_odd(-3)", True, exact=lambda: (-3) % 2 == 1)
claim(g, W1, "is_even(-3)", False, exact=lambda: (-3) % 2 == 0)
claim(g, W1, "is_integer(6/3)", True, exact=lambda: Q(6, 3).denominator == 1)
claim(g, W1, "is_integer(7/2)", False, exact=lambda: Q(7, 2).denominator == 1)
claim(g, W1, "1000003^3 = 1000009000027000027", True, exact=lambda: 1000003**3 == 1000009000027000027)
claim(g, W1, "1000003^2 = 1000006000009", True, exact=lambda: 1000003**2 == 1000006000009)
claim(g, W1, "(2^127 - 1) % 3 = 1", True, exact=lambda: (2**127 - 1) % 3 == 1)
claim(g, W1, "3^200 > 2^300", True, "9^100 against 8^100", exact=lambda: 3**200 > 2**300)
claim(g, W1, "2^300 > 3^200", False, exact=lambda: 2**300 > 3**200)
claim(g, W1, "99^100 > 100^99", True, exact=lambda: 99**100 > 100**99)
claim(g, W1, "2^100 % 1000000007 = 976371285", True, exact=lambda: pow(2, 100, 1000000007) == 976371285)
claim(g, W1, "355/113 > 22/7", False, exact=lambda: Q(355, 113) > Q(22, 7))
claim(g, W1, "355/113 - 3.1415926 < 0.0000004", True, exact=lambda: Q(355, 113) - Q("3.1415926") < Q("0.0000004"))

# --- Bounded claims whose truth turns at the edge of the range. --------------------------------------------------
g = "bounded"
euler = lambda n: n * n + n + 41
claim(g, W1, "forall n in 0..39: is_prime(n^2 + n + 41)", True, "Euler's polynomial",
      exact=lambda: all(is_prime(euler(n)) for n in R(0, 39)))
claim(g, W1, "forall n in 0..40: is_prime(n^2 + n + 41)", False, "n = 40: 1681 = 41^2",
      exact=lambda: all(is_prime(euler(n)) for n in R(0, 40)))
claim(g, W1, "forall n in 0..79: is_prime(n^2 - 79*n + 1601)", True,
      exact=lambda: all(is_prime(n * n - 79 * n + 1601) for n in R(0, 79)))
claim(g, W1, "forall n in 0..80: is_prime(n^2 - 79*n + 1601)", False, "n = 80: 1681",
      exact=lambda: all(is_prime(n * n - 79 * n + 1601) for n in R(0, 80)))
claim(g, W1, "forall n in 1..40: is_prime(n^2 - n + 41)", True, exact=lambda: all(is_prime(n * n - n + 41) for n in R(1, 40)))
claim(g, W1, "forall n in 1..41: is_prime(n^2 - n + 41)", False, "n = 41",
      exact=lambda: all(is_prime(n * n - n + 41) for n in R(1, 41)))
claim(g, W1, "forall n in 1..1000: 2^n % n != 1", True, exact=lambda: all(pow(2, n) % n != 1 for n in R(1, 1000)))
claim(g, W1, "forall n in 2..340: (2^n - 2) % n = 0 implies is_prime(n)", True,
      exact=lambda: all((2**n - 2) % n != 0 or is_prime(n) for n in R(2, 340)))
claim(g, W1, "forall n in 2..341: (2^n - 2) % n = 0 implies is_prime(n)", False, "341 = 11 * 31 is a pseudoprime",
      exact=lambda: all((2**n - 2) % n != 0 or is_prime(n) for n in R(2, 341)))
claim(g, W1, "forall n in 1..50: 2^n >= n^2", False, "n = 3", exact=lambda: all(2**n >= n * n for n in R(1, 50)))
claim(g, W1, "forall n in 4..50: 2^n >= n^2", True, exact=lambda: all(2**n >= n * n for n in R(4, 50)))
claim(g, W1, "forall n in 4..50: 2^n > n^2", False, "n = 4", exact=lambda: all(2**n > n * n for n in R(4, 50)))
claim(g, W1, "forall n in 1..100: n^2 < 2^n or n < 5", True, exact=lambda: all(n * n < 2**n or n < 5 for n in R(1, 100)))
claim(g, W1, "forall n in 1..30: factorial(n) % (n + 1) = 0 or is_prime(n + 1)", False, "n = 3: 6 % 4 = 2 and 4 is composite",
      exact=lambda: all(factorial(n) % (n + 1) == 0 or is_prime(n + 1) for n in R(1, 30)))
claim(g, W1, "forall n in 4..30: factorial(n) % (n + 1) = 0 or is_prime(n + 1)", True,
      exact=lambda: all(factorial(n) % (n + 1) == 0 or is_prime(n + 1) for n in R(4, 30)))
claim(g, W1, "forall n in 2..60: is_prime(n) iff (factorial(n - 1) + 1) % n = 0", True, "Wilson's theorem",
      exact=lambda: all(is_prime(n) == ((factorial(n - 1) + 1) % n == 0) for n in R(2, 60)))
claim(g, W1, "forall n in 1..200: not is_square(991*n^2 + 1)", True, exact=lambda: all(not is_square(991 * n * n + 1) for n in R(1, 200)))
claim(g, W1, "forall n in 1..100: n^3 - n = (n - 1) * n * (n + 1)", True, exact=lambda: all(n**3 - n == (n - 1) * n * (n + 1) for n in R(1, 100)))
claim(g, W1, "forall n in -50..50: n^2 >= n", True, exact=lambda: all(n * n >= n for n in R(-50, 50)))
claim(g, W1, "forall n in -5..5: n^3 >= 0", False, exact=lambda: all(n**3 >= 0 for n in R(-5, 5)))
claim(g, W1, "forall a in 1..30, b in 1..30: gcd(a, b) * lcm(a, b) = a * b", True,
      exact=lambda: all(gcd(a, b) * lcm(a, b) == a * b for a in R(1, 30) for b in R(1, 30)))
claim(g, W1, "forall a in -10..10, b in -10..10: (a + b)^2 = a^2 + 2*a*b + b^2", True,
      exact=lambda: all((a + b)**2 == a * a + 2 * a * b + b * b for a in R(-10, 10) for b in R(-10, 10)))
claim(g, W1, "forall a in 0..3, b in 0..3: (a + b)^2 = a^2 + b^2", False, "a = b = 1",
      exact=lambda: all((a + b)**2 == a * a + b * b for a in R(0, 3) for b in R(0, 3)))
claim(g, W1, "forall a in 0..5, b in 0..0: (a + b)^2 = a^2 + b^2", True, "true on this range though no identity",
      exact=lambda: all((a + b)**2 == a * a + b * b for a in R(0, 5) for b in R(0, 0)))
claim(g, W1, "forall n in 0..1: n^2 = n", True, "true on this range though no identity", exact=lambda: all(n * n == n for n in R(0, 1)))
claim(g, W1, "forall n in 0..2: n^3 - 3*n^2 + 2*n = 0", True, "n (n - 1) (n - 2)",
      exact=lambda: all(n**3 - 3 * n * n + 2 * n == 0 for n in R(0, 2)))
claim(g, W1, "forall n in 0..3: n^3 - 3*n^2 + 2*n = 0", False, "n = 3", exact=lambda: all(n**3 - 3 * n * n + 2 * n == 0 for n in R(0, 3)))
claim(g, W1, "forall a in 1..30, p in 2..30: is_prime(p) implies (a^p - a) % p = 0", True, "Fermat's little theorem",
      exact=lambda: all(not is_prime(p) or (a**p - a) % p == 0 for a in R(1, 30) for p in R(2, 30)))
claim(g, W1, "forall n in 2..200: exists p in 2..400: is_prime(p) and is_prime(2*n - p)", True, "Goldbach up to 400",
      exact=lambda: all(any(is_prime(p) and is_prime(2 * n - p) for p in R(2, 400)) for n in R(2, 200)))
claim(g, W1, "forall p in 1..200: (is_prime(p) and p % 4 = 1) implies (exists a in 1..15: exists b in 1..15: a^2 + b^2 = p)",
      True, "Fermat's theorem on sums of two squares",
      exact=lambda: all(not (is_prime(p) and p % 4 == 1) or any(a * a + b * b == p for a in R(1, 15) for b in R(1, 15))
                        for p in R(1, 200)))
claim(g, W1, "forall p in 1..200: (is_prime(p) and p % 4 = 3) implies (exists a in 1..15: exists b in 1..15: a^2 + b^2 = p)",
      False, "p = 3",
      exact=lambda: all(not (is_prime(p) and p % 4 == 3) or any(a * a + b * b == p for a in R(1, 15) for b in R(1, 15))
                        for p in R(1, 200)))
claim(g, W1, "exists n in 1..100: n^2 + n + 41 = 1681", True, "n = 40", exact=lambda: any(euler(n) == 1681 for n in R(1, 100)))
claim(g, W1, "exists n in 1..39: n^2 + n + 41 = 1681", False, exact=lambda: any(euler(n) == 1681 for n in R(1, 39)))
claim(g, W1, "exists a in 1..20, b in 1..20: a^2 + b^2 = 5^2", True, "3 and 4",
      exact=lambda: any(a * a + b * b == 25 for a in R(1, 20) for b in R(1, 20)))
claim(g, W1, "exists a in 1..20, b in 1..20: a^2 + b^2 = 7^2", False,
      exact=lambda: any(a * a + b * b == 49 for a in R(1, 20) for b in R(1, 20)))
claim(g, W1, "exists x in 1..12, y in 1..12, z in 1..12: x^3 + y^3 = z^3", False,
      exact=lambda: any(x**3 + y**3 == z**3 for x, y, z in product(R(1, 12), repeat=3)))
claim(g, W1, "exists a in 1..12, b in 1..12, c in 1..12, d in 1..12: a^3 + b^3 = c^3 + d^3 and a < b and c < d and a < c",
      True, "1729 = 1^3 + 12^3 = 9^3 + 10^3",
      exact=lambda: any(a**3 + b**3 == c**3 + d**3 and a < b and c < d and a < c
                        for a, b, c, d in product(R(1, 12), repeat=4)))
claim(g, W1, "exists a in 1..11, b in 1..11, c in 1..11, d in 1..11: a^3 + b^3 = c^3 + d^3 and a < b and c < d and a < c",
      False, exact=lambda: any(a**3 + b**3 == c**3 + d**3 and a < b and c < d and a < c
                               for a, b, c, d in product(R(1, 11), repeat=4)))
claim(g, W1, "forall n in 1..100: exists k in 0..7: n % 2^k = 0 and n // 2^k % 2 = 1", True,
      exact=lambda: all(any(n % 2**k == 0 and (n // 2**k) % 2 == 1 for k in R(0, 7)) for n in R(1, 100)))
claim(g, W1, "forall a in 1..20: exists b in 1..20: (a * b) % 21 = 1", False, "a = 3 has no inverse modulo 21",
      exact=lambda: all(any((a * b) % 21 == 1 for b in R(1, 20)) for a in R(1, 20)))
claim(g, W1, "forall a in 1..22: exists b in 1..22: (a * b) % 23 = 1", True,
      exact=lambda: all(any((a * b) % 23 == 1 for b in R(1, 22)) for a in R(1, 22)))
claim(g, W1, "exists a in 1..20: forall b in 1..20: (a * b) % 21 != 1", True, "a = 3",
      exact=lambda: any(all((a * b) % 21 != 1 for b in R(1, 20)) for a in R(1, 20)))
claim(g, W1, "exists a in 1..22: forall b in 1..22: (a * b) % 23 != 1", False,
      exact=lambda: any(all((a * b) % 23 != 1 for b in R(1, 22)) for a in R(1, 22)))
claim(g, W1, "forall n in 5..1: 1 = 0", True, "an empty range", exact=lambda: all(False for n in R(5, 1)))
claim(g, W1, "exists n in 5..1: 1 = 1", False, "an empty range", exact=lambda: any(True for n in R(5, 1)))
claim(g, W1, "forall n in 3..3: n = 3", True, exact=lambda: all(n == 3 for n in R(3, 3)))
claim(g, W1, "exists n in 3..3: n = 4", False, exact=lambda: any(n == 4 for n in R(3, 3)))
claim(g, W1, "forall n in 1..0: exists m in 1..0: 1 = 1", True, "the outer range is empty",
      exact=lambda: all(any(True for m in R(1, 0)) for n in R(1, 0)))
claim(g, W1, "forall n in 1..10: exists m in 1..0: 1 = 1", False, "the inner range is empty",
      exact=lambda: all(any(True for m in R(1, 0)) for n in R(1, 10)))
claim(g, W1, "forall n in 0..10: n != 0 implies n / n = 1", True, "the guard keeps 0 / 0 from being evaluated",
      exact=lambda: all(n == 0 or Q(n, n) == 1 for n in R(0, 10)))
claim(g, W1, "forall n in 0..10: n = 0 or 10 % n >= 0", True, exact=lambda: all(n == 0 or 10 % n >= 0 for n in R(0, 10)))
claim(g, W1, "forall n in -3..3: n = 0 or (6 // n) * n + 6 % n = 6", True,
      exact=lambda: all(n == 0 or (6 // n) * n + 6 % n == 6 for n in R(-3, 3)))
claim(g, W1, "forall n in 1..5: 1 = 1 and 1 / (n - 3) > 0", False,
      "n = 1 is defined and false; the undefined point n = 3 is never reached",
      exact=lambda: Q(1, 1 - 3) > 0)
claim(g, W1, "forall n in -1..10: n / n = 2", False, "n = -1 is defined and false; n = 0 is never reached",
      exact=lambda: Q(-1, -1) == 2)
claim(g, W1, "exists n in 4..9: 1 / (n - 3) = 1", True, "n = 4", exact=lambda: any(Q(1, n - 3) == 1 for n in R(4, 9)))
claim(g, W1, "forall n in 1..12: (n^2 + n) / 2 = n * (n + 1) / 2 and is_integer(n * (n + 1) / 2)", True,
      exact=lambda: all(Q(n * n + n, 2) == Q(n * (n + 1), 2) and Q(n * (n + 1), 2).denominator == 1 for n in R(1, 12)))
claim(g, W1, "forall n in 1..60: binomial(2*n, n) % 2 = 0", True, "the central binomial coefficient is even for n >= 1",
      exact=lambda: all(binomial(2 * n, n) % 2 == 0 for n in R(1, 60)))
claim(g, W1, "forall n in 0..60: binomial(2*n, n) % 2 = 0", False, "n = 0", exact=lambda: all(binomial(2 * n, n) % 2 == 0 for n in R(0, 60)))
claim(g, W1, "forall n in 1..500: gcd(n, n + 1) = 1", True, exact=lambda: all(gcd(n, n + 1) == 1 for n in R(1, 500)))
claim(g, W1, "forall n in 1..500: gcd(n, n + 2) = 1", False, "n = 2", exact=lambda: all(gcd(n, n + 2) == 1 for n in R(1, 500)))
claim(g, W1, "forall n in 1..300: is_prime(n) implies (n = 2 or is_odd(n))", True,
      exact=lambda: all(not is_prime(n) or n == 2 or n % 2 == 1 for n in R(1, 300)))
claim(g, W1, "forall n in 1..300: is_odd(n) implies is_prime(n) or n % 3 = 0 or n % 5 = 0 or n % 7 = 0 or n = 1", False,
      "n = 121", exact=lambda: all(n % 2 == 0 or is_prime(n) or n % 3 == 0 or n % 5 == 0 or n % 7 == 0 or n == 1 for n in R(1, 300)))
claim(g, W1, "forall n in 1..120: is_odd(n) implies is_prime(n) or n % 3 = 0 or n % 5 = 0 or n % 7 = 0 or n = 1", True,
      exact=lambda: all(n % 2 == 0 or is_prime(n) or n % 3 == 0 or n % 5 == 0 or n % 7 == 0 or n == 1 for n in R(1, 120)))

# --- Undefined: an evaluation that reaches an undefined term first gets no verdict. ---------------------------------
g = "undefined"
for text, why in (
        ("1 / 0 = 1", "division by zero"),
        ("5 % 0 = 0", "modulo zero"),
        ("5 // 0 = 0", "floor division by zero"),
        ("0^-1 = 0", "a negative power of zero"),
        ("2^(1/2) = 1", "an exponent that is no integer"),
        ("factorial(-1) = 1", "the factorial of a negative integer"),
        ("factorial(1/2) = 1", "the factorial of a non-integer"),
        ("binomial(-1, 0) = 1", "a binomial coefficient with a negative upper argument"),
        ("(1/2) % 2 = 0", "the remainder of a non-integer"),
        ("gcd(1/2, 3) = 1", "the gcd of a non-integer"),
        ("is_prime(1/2)", "primality of a non-integer"),
        ("is_even(1/2)", "parity of a non-integer"),
        ("2 divides 1/2", "divisibility of a non-integer"),
        ("forall n in 0..10: n / n = 1", "n = 0 is the first point"),
        ("forall n in 3..5: 1 / (n - 3) > 0", "n = 3 is the first point"),
        ("exists n in 1..5: 1 / (n - 3) = 1", "n = 1 and n = 2 are false, then n = 3 is undefined before n = 4 is reached"),
        ("1 / 0 = 1 or 1 = 1", "the left side is evaluated first"),
        ("1 = 1 and 1 / 0 = 1", "the left side is true, so the right side is evaluated"),
        ("forall n in 1..3: exists m in 0..2: n % m = 0", "m = 0 is the first inner point")):
    claim(g, W1, text, None, why)
claim(g, W1, "1 = 1 or 1 / 0 = 1", True, "short circuit: the right side is not evaluated", exact=lambda: True)
claim(g, W1, "1 = 2 and 1 / 0 = 1", False, "short circuit", exact=lambda: False)
claim(g, W1, "1 = 2 implies 1 / 0 = 1", True, "short circuit", exact=lambda: True)

# --- Polynomial identities over infinite domains. ------------------------------------------------------------------
g = "identity"
_rng = random.Random(20261215)
_grid = [Q(_rng.randint(-9, 9), _rng.randint(1, 5)) for _ in range(40)]


def holds_on_samples(function, arity):
    return all(function(*(_rng.choice(_grid) for _ in range(arity))) for _ in range(200))


claim(g, W2, "(a + b)^2 = a^2 + 2*a*b + b^2", True, "expansion; free variables are closed over R",
      sample=lambda: holds_on_samples(lambda a, b: (a + b)**2 == a * a + 2 * a * b + b * b, 2))
claim(g, W2, "(a + b)^2 = a^2 + b^2", False, "a = b = 1", point=lambda: (1 + 1)**2 == 1 + 1)
claim(g, W2, "forall a in R, b in R: (a - b)^3 = a^3 - 3*a^2*b + 3*a*b^2 - b^3", True, "expansion",
      sample=lambda: holds_on_samples(lambda a, b: (a - b)**3 == a**3 - 3 * a * a * b + 3 * a * b * b - b**3, 2))
claim(g, W2, "forall a in R, b in R: (a - b)^3 = a^3 - 3*a^2*b - 3*a*b^2 - b^3", False, "a = 2, b = 1: 1 against -5",
      point=lambda: (2 - 1)**3 == 8 - 12 - 6 - 1)
claim(g, W2, "a^4 + 4*b^4 = (a^2 + 2*b^2 + 2*a*b) * (a^2 + 2*b^2 - 2*a*b)", True, "Sophie Germain's identity",
      sample=lambda: holds_on_samples(lambda a, b: a**4 + 4 * b**4 == (a * a + 2 * b * b + 2 * a * b) * (a * a + 2 * b * b - 2 * a * b), 2))
claim(g, W2, "(a^2 + b^2) * (c^2 + d^2) = (a*c - b*d)^2 + (a*d + b*c)^2", True, "Brahmagupta's identity",
      sample=lambda: holds_on_samples(lambda a, b, c, d: (a * a + b * b) * (c * c + d * d) == (a * c - b * d)**2 + (a * d + b * c)**2, 4))
claim(g, W2, "(a^2 + b^2) * (c^2 + d^2) = (a*c + b*d)^2 + (a*d + b*c)^2", False, "a = b = c = d = 1: 4 against 8",
      point=lambda: (1 + 1) * (1 + 1) == (1 + 1)**2 + (1 + 1)**2)
claim(g, W2, "x^5 - x = x * (x - 1) * (x + 1) * (x^2 + 1)", True, "factorization",
      sample=lambda: holds_on_samples(lambda x: x**5 - x == x * (x - 1) * (x + 1) * (x * x + 1), 1))
claim(g, W2, "(x + 1)^5 = x^5 + 5*x^4 + 10*x^3 + 10*x^2 + 5*x + 1", True, "binomial theorem",
      sample=lambda: holds_on_samples(lambda x: (x + 1)**5 == x**5 + 5 * x**4 + 10 * x**3 + 10 * x * x + 5 * x + 1, 1))
claim(g, W2, "(x + 1)^5 = x^5 + 5*x^4 + 10*x^3 + 9*x^2 + 5*x + 1", False, "x = 1: 32 against 31",
      point=lambda: 2**5 == 1 + 5 + 10 + 9 + 5 + 1)
claim(g, W2, "(x/2 + 1/3)^2 = x^2/4 + x/3 + 1/9", True, "expansion with rational coefficients",
      sample=lambda: holds_on_samples(lambda x: (x / 2 + Q(1, 3))**2 == x * x / 4 + x / 3 + Q(1, 9), 1))
claim(g, W2, "(x/2 + 1/3)^2 = x^2/4 + x/3 + 1/6", False, "x = 0: 1/9 against 1/6", point=lambda: Q(1, 3)**2 == Q(1, 6))
claim(g, W2, "forall x in Q: (x + 0.5)^2 = x^2 + x + 0.25", True, "expansion",
      sample=lambda: holds_on_samples(lambda x: (x + Q(1, 2))**2 == x * x + x + Q(1, 4), 1))
claim(g, W2, "forall n in Z: (n + 1)^3 - n^3 = 3*n^2 + 3*n + 1", True, "expansion",
      sample=lambda: all((n + 1)**3 - n**3 == 3 * n * n + 3 * n + 1 for n in R(-50, 50)))
claim(g, W2, "forall n in N: n^2 = n", False, "n = 2", point=lambda: 2 * 2 == 2)
claim(g, W2, "forall x in R: x^2 = x", False, "x = 2", point=lambda: 2 * 2 == 2)
claim(g, W2, "forall a in Z, b in Z: a^3 + b^3 = (a + b) * (a^2 - a*b + b^2)", True, "factorization",
      sample=lambda: all(a**3 + b**3 == (a + b) * (a * a - a * b + b * b) for a in R(-9, 9) for b in R(-9, 9)))
claim(g, W2, "forall a in Z, b in Z: a^3 - b^3 = (a - b) * (a^2 - a*b + b^2)", False, "a = 2, b = 1: 7 against 3",
      point=lambda: 8 - 1 == (2 - 1) * (4 - 2 + 1))
claim(g, W2, "forall x in R: (x^2 + 1)^2 - (x^2 - 1)^2 = 4*x^2", True, "difference of squares",
      sample=lambda: holds_on_samples(lambda x: (x * x + 1)**2 - (x * x - 1)**2 == 4 * x * x, 1))
claim(g, W2, "forall x in R: (x^2 + 1)^2 - (x^2 - 1)^2 = 4*x", False, "x = 2: 16 against 8", point=lambda: 25 - 9 == 8)
claim(g, W2, "forall x in R, y in R: (x + y) * (x - y) = x^2 - y^2", True, "difference of squares",
      sample=lambda: holds_on_samples(lambda x, y: (x + y) * (x - y) == x * x - y * y, 2))
claim(g, W2, "forall x in R: x^3 - 6*x^2 + 11*x - 6 = (x - 1) * (x - 2) * (x - 3)", True, "factorization",
      sample=lambda: holds_on_samples(lambda x: x**3 - 6 * x * x + 11 * x - 6 == (x - 1) * (x - 2) * (x - 3), 1))
claim(g, W2, "forall x in R: x^3 - 6*x^2 + 11*x - 6 = (x - 1) * (x - 2) * (x - 4)", False, "x = 0: -6 against -8",
      point=lambda: -6 == (-1) * (-2) * (-4))
claim(g, NEVER,
      "(a1^2 + a2^2 + a3^2 + a4^2) * (b1^2 + b2^2 + b3^2 + b4^2) = (a1*b1 - a2*b2 - a3*b3 - a4*b4)^2 "
      "+ (a1*b2 + a2*b1 + a3*b4 - a4*b3)^2 + (a1*b3 - a2*b4 + a3*b1 + a4*b2)^2 + (a1*b4 + a2*b3 - a3*b2 + a4*b1)^2",
      True, "Euler's four-square identity (eight variables)",
      sample=lambda: holds_on_samples(
          lambda a1, a2, a3, a4, b1, b2, b3, b4: (a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4) * (b1 * b1 + b2 * b2 + b3 * b3 + b4 * b4)
          == (a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4)**2 + (a1 * b2 + a2 * b1 + a3 * b4 - a4 * b3)**2
          + (a1 * b3 - a2 * b4 + a3 * b1 + a4 * b2)**2 + (a1 * b4 + a2 * b3 - a3 * b2 + a4 * b1)**2, 8))

# --- One real or rational variable: polynomial inequalities. --------------------------------------------------------
g = "real"
claim(g, W2, "forall x in R: x^2 >= x", False, "x = 1/2", point=lambda: Q(1, 2)**2 >= Q(1, 2))
claim(g, W2, "forall x in R: x^2 - 2*x + 1 >= 0", True, "(x - 1)^2",
      sample=lambda: holds_on_samples(lambda x: x * x - 2 * x + 1 >= 0, 1))
claim(g, W2, "forall x in R: x^2 - 2*x + 1 > 0", False, "x = 1", point=lambda: 1 - 2 + 1 > 0)
claim(g, W2, "forall x in R: x^2 + 1 > 2*x", False, "x = 1", point=lambda: 1 + 1 > 2)
claim(g, W2, "forall x in R: x^2 + 1 >= 2*x", True, "(x - 1)^2 >= 0",
      sample=lambda: holds_on_samples(lambda x: x * x + 1 >= 2 * x, 1))
claim(g, W2, "forall x in R: x^4 - 4*x^3 + 6*x^2 - 4*x + 1 >= 0", True, "(x - 1)^4",
      sample=lambda: holds_on_samples(lambda x: x**4 - 4 * x**3 + 6 * x * x - 4 * x + 1 >= 0, 1))
claim(g, W2, "forall x in R: x^3 >= x", False, "x = 1/2", point=lambda: Q(1, 2)**3 >= Q(1, 2))
claim(g, W2, "forall x in R: x^4 + 1 > x^2", True, "(x^2 - 1/2)^2 + 3/4",
      sample=lambda: holds_on_samples(lambda x: x**4 + 1 > x * x, 1))
claim(g, W2, "forall x in R: x^4 + x + 0.4725 > 0", True,
      "the minimum of x^4 + x is -(3/4) * 4^(-1/3) = -0.47247039..., at x = -4^(-1/3)",
      sample=lambda: all(Q(k, 10000)**4 + Q(k, 10000) + Q("0.4725") > 0 for k in R(-20000, 20000)))
claim(g, W2, "forall x in R: x^4 + x + 0.4724 > 0", False, "x = -0.63: 0.15752961 - 0.63 + 0.4724 < 0",
      point=lambda: Q("-0.63")**4 + Q("-0.63") + Q("0.4724") > 0)
claim(g, W2, "forall x in R: x^2 - 2*x + 1.0000001 > 0", True, "the discriminant 4 - 4.0000004 is negative",
      sample=lambda: all(Q(k, 1000)**2 - 2 * Q(k, 1000) + Q("1.0000001") > 0 for k in R(-3000, 5000)))
claim(g, W2, "forall x in R: x^2 - 2*x + 0.9999999 > 0", False, "x = 1", point=lambda: 1 - 2 + Q("0.9999999") > 0)
claim(g, W2, "exists x in R: x^2 = 2", True, "the square root of 2: x^2 - 2 changes sign between 1 and 2")
claim(g, W2, "exists x in Q: x^2 = 2", False, "the square root of 2 is irrational: x^2 - 2 has no rational root")
claim(g, W2, "forall x in Q: x^2 != 2", True, "the square root of 2 is irrational",
      sample=lambda: holds_on_samples(lambda x: x * x != 2, 1))
claim(g, W2, "forall x in R: x^2 != 2", False, "x = the square root of 2")
claim(g, W2, "exists x in Q: x^2 = 2.25", True, "x = 3/2", point=lambda: Q(3, 2)**2 == Q("2.25"))
claim(g, W2, "exists x in R: x^2 + 1 = 0", False, "x^2 + 1 >= 1")
claim(g, W2, "exists x in R: x^3 - 2*x + 2 = 0", True, "odd degree: negative at -2 (-2), positive at 0 (2)")
claim(g, W2, "exists x in Q: x^3 - 2*x + 2 = 0", False, "the rational root candidates 1, -1, 2, -2 give 1, 3, 6, -2")
claim(g, W2, "exists x in R: x^5 - x - 1 = 0", True, "odd degree: -1 at 0 and 29 at 2")
claim(g, W2, "exists x in Q: x^5 - x - 1 = 0", False, "the rational root candidates 1 and -1 give -1 and -1")
claim(g, W2, "forall x in R: x > 0 implies x^2 > 0", True, "a product of positives",
      sample=lambda: holds_on_samples(lambda x: not x > 0 or x * x > 0, 1))
claim(g, W2, "forall x in R: x^2 > 4 implies x > 2", False, "x = -3", point=lambda: not 9 > 4 or -3 > 2)
claim(g, W2, "forall x in R: x > 2 implies x^2 > 4", True, "squaring is increasing on the positives",
      sample=lambda: holds_on_samples(lambda x: not x > 2 or x * x > 4, 1))
claim(g, W2, "forall x in R: (0 <= x and x <= 1) implies x^2 <= x", True, "x (x - 1) <= 0 on [0, 1]",
      sample=lambda: all(Q(k, 100)**2 <= Q(k, 100) for k in R(0, 100)))
claim(g, W2, "forall x in R: 0 <= x implies x^2 <= x", False, "x = 2", point=lambda: not 0 <= 2 or 4 <= 2)
claim(g, W2, "forall x in R: x^3 - 3*x + 2 >= 0 or x < -2", True, "x^3 - 3x + 2 = (x - 1)^2 (x + 2)",
      sample=lambda: holds_on_samples(lambda x: x**3 - 3 * x + 2 >= 0 or x < -2, 1))
claim(g, W2, "forall x in R: x^3 - 3*x + 2 > 0 or x < -2", False, "x = 1", point=lambda: 1 - 3 + 2 > 0 or 1 < -2)
claim(g, W2, "exists x in R: x^2 < 0", False, "squares are nonnegative")
claim(g, W2, "exists x in R: x^2 <= 0", True, "x = 0", point=lambda: 0 <= 0)
claim(g, W2, "forall x in R: x^2 > 0", False, "x = 0", point=lambda: 0 > 0)
claim(g, W2, "forall x in R: x != 0 implies x^2 > 0", True, "a nonzero square is positive",
      sample=lambda: holds_on_samples(lambda x: x == 0 or x * x > 0, 1))
claim(g, W2, "forall x in R: x^2 - 5*x + 6 > 0 or (2 <= x and x <= 3)", True, "(x - 2) (x - 3)",
      sample=lambda: all(Q(k, 100)**2 - 5 * Q(k, 100) + 6 > 0 or 2 <= Q(k, 100) <= 3 for k in R(-500, 800)))
claim(g, W2, "forall x in R: x^2 - 5*x + 6 > 0 or (2 < x and x < 3)", False, "x = 2", point=lambda: 4 - 10 + 6 > 0 or (2 < 2 and 2 < 3))
claim(g, W2, "forall x in R: x^6 - 3*x^4 + 3*x^2 - 1 >= 0", False, "x = 0: (x^2 - 1)^3 = -1", point=lambda: -1 >= 0)
claim(g, W2, "forall x in R: x^6 - 3*x^4 + 3*x^2 - 1 >= 0 or x^2 < 1", True, "(x^2 - 1)^3",
      sample=lambda: holds_on_samples(lambda x: x**6 - 3 * x**4 + 3 * x * x - 1 >= 0 or x * x < 1, 1))
claim(g, W2, "forall x in R: 2*x^2 - 3*x + 1 >= 0", False, "x = 3/4: -1/8", point=lambda: 2 * Q(3, 4)**2 - 3 * Q(3, 4) + 1 >= 0)
claim(g, W2, "forall x in Q: 2*x^2 - 3*x + 1 >= 0", False, "x = 3/4: -1/8", point=lambda: 2 * Q(3, 4)**2 - 3 * Q(3, 4) + 1 >= 0)
claim(g, W2, "forall x in R: x^2 - 2 != 0 or x^2 = 2", True, "a tautology whose atoms vanish at irrational points",
      sample=lambda: holds_on_samples(lambda x: x * x - 2 != 0 or x * x == 2, 1))
claim(g, W2, "forall x in Q: x^3 != 2", True, "the cube root of 2 is irrational",
      sample=lambda: holds_on_samples(lambda x: x**3 != 2, 1))
claim(g, W2, "forall x in Q: x^3 != 3.375", False, "x = 3/2", point=lambda: Q(3, 2)**3 != Q("3.375"))
claim(g, W2, "forall x in R: x^2 >= 2 or x < 1.5", True, "x^2 < 2 forces |x| < 1.4143 < 1.5",
      sample=lambda: all(Q(k, 1000)**2 >= 2 or Q(k, 1000) < Q("1.5") for k in R(-3000, 3000)))
claim(g, W2, "forall x in R: x^2 >= 2 or x < 1.4", False, "x = 1.41: 1.9881 < 2",
      point=lambda: Q("1.41")**2 >= 2 or Q("1.41") < Q("1.4"))

# --- One integer variable over Z or N: signs of polynomials and remainders by constants. -------------------------
g = "integer"
window = R(-300, 300)
claim(g, W2, "forall n in Z: n^2 >= n", True, "n (n - 1) >= 0 at every integer", sample=lambda: all(n * n >= n for n in window))
claim(g, W2, "forall n in N: n^3 >= n^2", True, "n^2 (n - 1) >= 0 for n >= 0 except between 0 and 1",
      sample=lambda: all(n**3 >= n * n for n in R(0, 300)))
claim(g, W2, "forall n in Z: n^3 >= n^2", False, "n = -1", point=lambda: -1 >= 1)
claim(g, W2, "forall n in Z: n^2 + n + 41 > 0", True, "negative discriminant", sample=lambda: all(n * n + n + 41 > 0 for n in window))
claim(g, W2, "forall n in N: n^2 - 10*n + 26 > 0", True, "(n - 5)^2 + 1", sample=lambda: all(n * n - 10 * n + 26 > 0 for n in R(0, 300)))
claim(g, W2, "forall n in N: n^2 - 10*n + 25 > 0", False, "n = 5", point=lambda: 25 - 50 + 25 > 0)
claim(g, W2, "forall n in Z: 2*n^2 - 3*n + 1 >= 0", True,
      "negative only between the roots 1/2 and 1, where no integer lies (false over R)",
      sample=lambda: all(2 * n * n - 3 * n + 1 >= 0 for n in window))
claim(g, W2, "forall n in Z: 4*n^2 - 8*n + 3 > 0", False, "n = 1: -1", point=lambda: 4 - 8 + 3 > 0)
claim(g, W2, "forall n in Z: (n * (n + 1)) % 2 = 0", True, "one of two neighbours is even",
      sample=lambda: all((n * (n + 1)) % 2 == 0 for n in window))
claim(g, W2, "forall n in Z: n^2 % 4 = 0 or n^2 % 4 = 1", True, "squares modulo 4", sample=lambda: all(n * n % 4 in (0, 1) for n in window))
claim(g, W2, "forall n in Z: n^2 % 3 != 2", True, "squares modulo 3", sample=lambda: all(n * n % 3 != 2 for n in window))
claim(g, W2, "forall n in Z: n^3 % 9 = 0 or n^3 % 9 = 1 or n^3 % 9 = 8", True, "cubes modulo 9",
      sample=lambda: all(n**3 % 9 in (0, 1, 8) for n in window))
claim(g, W2, "forall n in Z: 6 divides n^3 - n", True, "three neighbours", sample=lambda: all(divides(6, n**3 - n) for n in window))
claim(g, W2, "forall n in Z: 30 divides n^5 - n", True, "Fermat for 2, 3 and 5", sample=lambda: all(divides(30, n**5 - n) for n in window))
claim(g, W2, "forall n in Z: 12 divides n^4 - n^2", True, "n^2 (n - 1) (n + 1)", sample=lambda: all(divides(12, n**4 - n * n) for n in window))
claim(g, W2, "forall n in Z: 24 divides n^4 - n^2", False, "n = 2: 12", point=lambda: divides(24, 16 - 4))
claim(g, W2, "forall n in Z: n^7 % 7 = n % 7", True, "Fermat's little theorem", sample=lambda: all(n**7 % 7 == n % 7 for n in window))
claim(g, W2, "forall n in Z: n^4 % 4 = n % 4", False, "n = 2", point=lambda: 16 % 4 == 2 % 4)
claim(g, W2, "forall n in N: (n^2 + n + 1) % 2 = 1", True, "n^2 + n is even", sample=lambda: all((n * n + n + 1) % 2 == 1 for n in R(0, 300)))
claim(g, W2, "forall n in Z: n % 2 = 1 implies n^2 % 8 = 1", True, "odd squares modulo 8",
      sample=lambda: all(n % 2 != 1 or n * n % 8 == 1 for n in window))
claim(g, W2, "forall n in Z: n % 2 = 1 implies n^2 % 16 = 1", False, "n = 3", point=lambda: 3 % 2 != 1 or 9 % 16 == 1)
claim(g, W2, "forall n in Z: n % 3 = 0 or n^2 % 3 = 1", True, "squares modulo 3", sample=lambda: all(n % 3 == 0 or n * n % 3 == 1 for n in window))
claim(g, W2, "forall n in Z: is_even(n) or is_odd(n)", True, "parity", sample=lambda: all(n % 2 == 0 or n % 2 == 1 for n in window))
claim(g, W2, "forall n in Z: is_even(n^2 + n)", True, "n (n + 1)", sample=lambda: all((n * n + n) % 2 == 0 for n in window))
claim(g, W2, "forall n in Z: congruent(n^5, n, 5)", True, "Fermat's little theorem", sample=lambda: all(congruent(n**5, n, 5) for n in window))
claim(g, W2, "forall n in Z: congruent(n^4, 1, 5)", False, "n = 0", point=lambda: congruent(0, 1, 5))
claim(g, W2, "forall n in Z: n % 5 != 0 implies congruent(n^4, 1, 5)", True, "Fermat's little theorem",
      sample=lambda: all(n % 5 == 0 or congruent(n**4, 1, 5) for n in window))
claim(g, W2, "exists n in Z: n^2 = 2", False, "1 < 2 < 4")
claim(g, W2, "exists n in Z: n^2 - 5*n + 6 = 0", True, "n = 2", point=lambda: 4 - 10 + 6 == 0)
claim(g, W2, "exists n in N: n^2 + n + 41 = 1681", True, "n = 40", point=lambda: euler(40) == 1681)
claim(g, W2, "exists n in Z: 2*n = 1", False, "1 is odd")
claim(g, W2, "exists n in Z: n % 2 = 0 and n % 2 = 1", False, "one remainder")
claim(g, W2, "exists n in N: n % 7 = 3 and n % 11 = 5", True, "n = 38", point=lambda: 38 % 7 == 3 and 38 % 11 == 5)
claim(g, W2, "exists n in Z: n^2 % 4 = 2", False, "squares modulo 4")
claim(g, W2, "exists n in Z: n^2 % 5 = 2", False, "squares modulo 5 are 0, 1 and 4")
claim(g, W2, "exists n in Z: n^2 % 7 = 2", True, "n = 3", point=lambda: 9 % 7 == 2)
claim(g, W2, "exists n in N: n^2 > 10^12 and n < 10^6 + 2", True, "n = 10^6 + 1", point=lambda: (10**6 + 1)**2 > 10**12 and 10**6 + 1 < 10**6 + 2)
claim(g, W2, "forall n in N: n != 1000003", False, "n = 1000003", point=lambda: 1000003 != 1000003)
claim(g, W2, "forall n in Z: n^2 != 1000006000009", False, "n = 1000003", point=lambda: 1000003**2 != 1000006000009)
claim(g, W2, "forall n in N: n^3 != 1000009000027000027", False, "n = 1000003", point=lambda: 1000003**3 != 1000009000027000027)
claim(g, W2, "forall n in N: (n^2 + n) % 2 = 0 and n < 10^9", False, "n = 10^9", point=lambda: (10**18 + 10**9) % 2 == 0 and 10**9 < 10**9)
claim(g, W2, "forall n in N: n^2 + 1 > 10^12 or n <= 10^6", True, "n > 10^6 gives n^2 > 10^12",
      sample=lambda: all(n * n + 1 > 10**12 or n <= 10**6 for n in R(10**6 - 50, 10**6 + 50)))
claim(g, W2, "forall n in N: n^2 > 10^12 or n <= 10^6 - 1", False, "n = 10^6", point=lambda: 10**12 > 10**12 or 10**6 <= 10**6 - 1)
claim(g, W2, "forall n in N: n^2 - n + 41 != 41^2", False, "n = 41", point=lambda: 41 * 41 - 41 + 41 != 41 * 41)
claim(g, W2, "forall n in 1..10^12: n^2 >= n", True, "a range too long to scan; n (n - 1) >= 0",
      sample=lambda: all(n * n >= n for n in R(1, 1000)))
claim(g, W2, "forall n in 1..10^12: n != 999999999989", False, "n = 999999999989 lies in the range",
      point=lambda: 999999999989 != 999999999989 or not 1 <= 999999999989 <= 10**12)
claim(g, W2, "forall n in 1..10^12: n^2 % 4 != 2", True, "squares modulo 4", sample=lambda: all(n * n % 4 != 2 for n in R(1, 1000)))

# --- Outside every decidable class of this version: no verdict is required; a verdict given must be right. -------
g = "open"
claim(g, NEVER, "forall n in N: 2^n >= n + 1", True, "Bernoulli's inequality", sample=lambda: all(2**n >= n + 1 for n in R(0, 300)))
claim(g, NEVER, "forall n in N: 2^n % 3 != 0", True, "3 does not divide a power of 2", sample=lambda: all(2**n % 3 != 0 for n in R(0, 300)))
claim(g, NEVER, "forall a in N, b in N: gcd(a, b) * lcm(a, b) = a * b", True, "a classical identity",
      sample=lambda: all(gcd(a, b) * lcm(a, b) == a * b for a in R(0, 40) for b in R(0, 40)))
claim(g, NEVER, "forall n in N: not is_square(991*n^2 + 1)", False,
      "Pell's equation x^2 - 991 y^2 = 1: the least counterexample is n = 12055735790331359447442538767, "
      "far beyond any search",
      point=lambda: not is_square(991 * 12055735790331359447442538767**2 + 1))
claim(g, NEVER, "forall n in N: is_prime(n^2 + n + 41) or n >= 40", True, "Euler's polynomial below 40",
      sample=lambda: all(is_prime(euler(n)) or n >= 40 for n in R(0, 300)))
claim(g, NEVER, "forall n in N: is_prime(n^2 + n + 41) or n > 40", False, "n = 40", point=lambda: is_prime(euler(40)) or 40 > 40)
claim(g, NEVER, "forall a in R, b in R: a^2 + b^2 >= 2*a*b", True, "(a - b)^2 >= 0",
      sample=lambda: holds_on_samples(lambda a, b: a * a + b * b >= 2 * a * b, 2))
claim(g, W2, "forall a in R, b in R: a^2 + b^2 > 2*a*b", False, "a = b = 0", point=lambda: 0 > 0)
claim(g, NEVER, "forall x in R, y in R, z in R: x^2 + y^2 + z^2 >= x*y + y*z + z*x", True,
      "half the sum of the squares of the differences",
      sample=lambda: holds_on_samples(lambda x, y, z: x * x + y * y + z * z >= x * y + y * z + z * x, 3))
claim(g, W2, "forall a in R, b in R: a^2 - 3*a*b + b^2 >= 0", False, "a = b = 1: -1", point=lambda: 1 - 3 + 1 >= 0)
claim(g, NEVER, "forall a in Z, b in Z: (a * b) % 2 = ((a % 2) * (b % 2)) % 2", True, "reduction modulo 2",
      sample=lambda: all((a * b) % 2 == ((a % 2) * (b % 2)) % 2 for a in R(-20, 20) for b in R(-20, 20)))
claim(g, NEVER, "exists a in N, b in N, c in N: a > 0 and b > 0 and c > 0 and a^3 + b^3 = c^3", False,
      "Fermat's last theorem for cubes (Euler)")
claim(g, NEVER, "exists n in N: n > 1 and (2^n - 2) % n = 0 and not is_prime(n)", True, "n = 341",
      point=lambda: 341 > 1 and (2**341 - 2) % 341 == 0 and not is_prime(341))
claim(g, NEVER, "forall n in N: n < 2 or (exists p in 2..1000: is_prime(p) and p divides n)", False,
      "n = 1009, the first prime above 1000", point=lambda: 1009 < 2 or any(is_prime(p) and divides(p, 1009) for p in R(2, 1000)))
claim(g, NEVER, "forall a in Z, b in Z: a^2 - 2*b^2 != 0 or a = 0", True, "the square root of 2 is irrational",
      sample=lambda: all(a * a - 2 * b * b != 0 or a == 0 for a in R(-60, 60) for b in R(-60, 60)))
claim(g, NEVER, "forall a in Z, b in Z: a^2 - 2*b^2 != 1", False, "a = 3, b = 2", point=lambda: 9 - 8 != 1)
claim(g, NEVER, "forall a in Z, b in Z: a^2 - 61*b^2 != 1 or b = 0", False,
      "Pell's equation for 61: a = 1766319049, b = 226153980",
      point=lambda: 1766319049**2 - 61 * 226153980**2 != 1 or 226153980 == 0)

# --- Infinite domains, second set: traps of the methods that decide them. -------------------------------------------
# Added after the first set, at the end of each group, so that the identifiers above keep their numbers.


def holds_on_line(function):
    """function at every multiple of 1/64 from -20 to 20: a dense sample of a claim over one real variable."""
    return all(function(Q(k, 64)) for k in range(-1280, 1281))


def holds_on_integers(function):
    return all(function(n) for n in R(-3000, 3000))


g = "real"
claim(g, W2, "forall x in R: (x + 1)^2 = x^2 + 2*x + 1 and x^2 >= 0", True, "one atom is the zero polynomial",
      sample=lambda: holds_on_line(lambda x: (x + 1)**2 == x * x + 2 * x + 1 and x * x >= 0))
claim(g, W2, "forall x in R: 1 > 0", True, "the body does not mention the variable", exact=lambda: 1 > 0)
claim(g, W2, "forall x in R: x^2 * (x - 1) >= 0 or x < 1", True, "a double root at 0",
      sample=lambda: holds_on_line(lambda x: x * x * (x - 1) >= 0 or x < 1))
claim(g, W2, "forall x in R: x^2 * (x - 1) >= 0", False, "x = 1/2: -1/8", point=lambda: Q(1, 2)**2 * (Q(1, 2) - 1) >= 0)
claim(g, W2, "forall x in R: x^2 * (x - 1)^2 > 0", False, "x = 0", point=lambda: 0 > 0)
claim(g, W2, "forall x in R: x^2 > 1 iff (x > 1 or x < -1)", True, "both sides say |x| > 1",
      sample=lambda: holds_on_line(lambda x: (x * x > 1) == (x > 1 or x < -1)))
claim(g, W2, "forall x in R: x^2 >= 4 iff x >= 2", False, "x = -3", point=lambda: (9 >= 4) == (-3 >= 2))
claim(g, W2, "forall x in R: not (x^2 < 0)", True, "a square is not negative", sample=lambda: holds_on_line(lambda x: not x * x < 0))
claim(g, W2, "forall x in Q: (x^2 - 2) * (2*x - 1) != 0", False, "x = 1/2, a rational root next to irrational ones",
      point=lambda: (Q(1, 4) - 2) * (2 * Q(1, 2) - 1) != 0)
claim(g, W2, "forall x in Q: (x^2 - 2) * (x^2 - 3) != 0", True, "the four roots are irrational",
      sample=lambda: holds_on_line(lambda x: (x * x - 2) * (x * x - 3) != 0))
claim(g, W2, "forall x in R: (x^2 - 2) * (x^2 - 3) != 0", False, "x = the square root of 2; no rational counterexample")
claim(g, W2, "forall x in Q: 4*x^2 != 9", False, "x = 3/2: the leading coefficient is not 1", point=lambda: 4 * Q(3, 2)**2 != 9)
claim(g, W2, "forall x in Q: 4*x^2 - 4*x + 1 > 0", False, "x = 1/2, a double rational root", point=lambda: 4 * Q(1, 4) - 2 + 1 > 0)
claim(g, W2, "forall x in Q: x^3 - 2*x^2 - 2*x + 4 != 0", False, "x = 2: (x - 2) (x^2 - 2)", point=lambda: 8 - 8 - 4 + 4 != 0)
claim(g, W2, "exists x in Q: 6*x^2 - 5*x + 1 = 0", True, "x = 1/2", point=lambda: 6 * Q(1, 4) - 5 * Q(1, 2) + 1 == 0)
claim(g, W2, "exists x in Q: x^4 - 5*x^2 + 6 = 0", False, "(x^2 - 2) (x^2 - 3): every root is irrational")
claim(g, W2, "exists x in R: x^4 - 5*x^2 + 6 = 0 and x > 1.5", True, "x = the square root of 3; the square root of 2 is below 1.5")
claim(g, W2, "exists x in R: x^2 = 2 and x > 1.5", False, "1.5^2 = 2.25 > 2", exact=lambda: Q("1.5")**2 < 2)
claim(g, W2, "exists x in R: x^2 = 2 and x > 1.41", True, "1.41^2 = 1.9881 < 2", exact=lambda: Q("1.41")**2 < 2)
claim(g, W2, "exists x in R: x^2 = 2 and x > 1.4142135623730951", False, "the bound lies just above the square root of 2",
      exact=lambda: Q("1.4142135623730951")**2 < 2)
claim(g, W2, "exists x in R: x^2 = 2 and x > 1.4142135623730950", True, "the bound lies just below the square root of 2",
      exact=lambda: Q("1.4142135623730950")**2 < 2)
claim(g, W2, "forall x in Q: x^2 - 2*x - 1 != 0", True, "the roots are 1 +- the square root of 2",
      sample=lambda: holds_on_line(lambda x: x * x - 2 * x - 1 != 0))
claim(g, W2, "forall x in R: x^2 + x + 1 > 0 and x^4 + 1 > 0", True, "no atom has a real root",
      sample=lambda: holds_on_line(lambda x: x * x + x + 1 > 0 and x**4 + 1 > 0))
claim(g, W2, "exists x in R: x^2 + x + 1 <= 0", False, "(x + 1/2)^2 + 3/4 > 0")
claim(g, W2, "forall x in R: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 >= 0", True, "it is (x^2 - 5 x + 5)^2",
      sample=lambda: holds_on_line(lambda x: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 == (x * x - 5 * x + 5)**2))
claim(g, W2, "forall x in R: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 > 0", False,
      "it is (x^2 - 5 x + 5)^2, zero at (5 +- the square root of 5) / 2 and nowhere else")
claim(g, W2, "forall x in Q: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 > 0", True, "its two zeros are irrational",
      sample=lambda: holds_on_line(lambda x: (x - 1) * (x - 2) * (x - 3) * (x - 4) + 1 > 0))
claim(g, W2, "forall x in R: 1000000*x^2 - 2000001*x + 1000001 > 0", False, "negative between the roots 1 and 1.000001: x = 2000001/2000000",
      point=lambda: 10**6 * Q(2000001, 2000000)**2 - 2000001 * Q(2000001, 2000000) + 1000001 > 0)
claim(g, W2, "forall x in R: 1000000*x^2 - 2000001*x + 1000001 >= 0 or (1 < x and x < 1.000001)", True,
      "10^6 (x - 1) (x - 1.000001)",
      sample=lambda: holds_on_line(lambda x: 10**6 * x * x - 2000001 * x + 1000001 == 10**6 * (x - 1) * (x - Q("1.000001"))))

g = "integer"
claim(g, W2, "forall n in Z: (n - 5) * (n - 6) >= 0", True, "negative only strictly between 5 and 6: false over R, true over Z",
      sample=lambda: holds_on_integers(lambda n: (n - 5) * (n - 6) >= 0))
claim(g, W2, "forall n in Z: (2*n - 1) * (2*n - 3) > 0", False, "n = 1: -1", point=lambda: (2 - 1) * (2 - 3) > 0)
claim(g, W2, "forall n in Z: (3*n - 1) * (3*n - 2) > 0", True, "no integer between the roots 1/3 and 2/3",
      sample=lambda: holds_on_integers(lambda n: (3 * n - 1) * (3 * n - 2) > 0))
claim(g, W2, "exists n in Z: 100*n^2 - 20*n + 1 = 0", False, "(10 n - 1)^2: the root is 1/10")
claim(g, W2, "forall n in Z: n % -3 <= 0", True, "a remainder carries the sign of the divisor",
      sample=lambda: holds_on_integers(lambda n: n % -3 <= 0))
claim(g, W2, "forall n in Z: (n % 3 = 0) iff (3 divides n)", True, "two writings of one condition",
      sample=lambda: holds_on_integers(lambda n: (n % 3 == 0) == divides(3, n)))
claim(g, W2, "forall n in Z: n % 2 = 0 or n % 3 != 0 or n % 6 = 3", True, "an odd multiple of 3 is 3 modulo 6",
      sample=lambda: holds_on_integers(lambda n: n % 2 == 0 or n % 3 != 0 or n % 6 == 3))
claim(g, W2, "forall n in Z: n % 2 = 0 or n^2 >= 1", True, "an odd integer is not 0",
      sample=lambda: holds_on_integers(lambda n: n % 2 == 0 or n * n >= 1))
claim(g, W2, "forall n in Z: n % 2 = 1 or n^2 >= 1", False, "n = 0", point=lambda: 0 % 2 == 1 or 0 >= 1)
claim(g, W2, "forall n in N: n > 0", False, "n = 0: N contains 0", point=lambda: 0 > 0)
claim(g, W2, "forall n in N: n >= 0", True, "the definition of N", sample=lambda: all(n >= 0 for n in R(0, 3000)))
claim(g, W2, "forall n in N: (n + 1)^2 > n^2", True, "2 n + 1 > 0 from 0 on", sample=lambda: all((n + 1)**2 > n * n for n in R(0, 3000)))
claim(g, W2, "forall n in Z: (n + 1)^2 > n^2", False, "n = -1", point=lambda: 0 > 1)
claim(g, W2, "exists n in N: n + 1 = 0", False, "-1 is not in N")
claim(g, W2, "exists n in Z: n + 1 = 0", True, "n = -1", point=lambda: -1 + 1 == 0)
claim(g, W2, "forall n in 5..10^15: n^2 > 4*n", True, "n > 4 on the whole range; too long to scan",
      sample=lambda: all(n * n > 4 * n for n in R(5, 3000)))
claim(g, W2, "forall n in 4..10^15: n^2 > 4*n", False, "n = 4: 16 against 16", point=lambda: 16 > 16)
claim(g, W2, "exists n in 1..10^15: n^2 = 10^20", True, "n = 10^10", point=lambda: (10**10)**2 == 10**20 and 1 <= 10**10 <= 10**15)
claim(g, W2, "exists n in 1..10^15: n^2 = 10^21", False, "10^21 is not a square", exact=lambda: is_square(10**21))
claim(g, W2, "forall n in -10^15..10^15: n^3 - n = (n - 1) * n * (n + 1)", True, "an identity on a range too long to scan",
      sample=lambda: holds_on_integers(lambda n: n**3 - n == (n - 1) * n * (n + 1)))
claim(g, W2, "forall n in N: n^2 != 1000006000009 or n = 1000003", True, "1000003^2, and N has no negative root",
      exact=lambda: 1000003**2 == 1000006000009)
claim(g, W2, "forall n in Z: n^2 != 1000006000009 or n = 1000003", False, "n = -1000003",
      point=lambda: (-1000003)**2 != 1000006000009 or -1000003 == 1000003)
claim(g, W2, "forall n in Z: 2*n != 2000007", True, "an odd number", exact=lambda: 2000007 % 2 == 1)
claim(g, W2, "exists n in Z: 3*n = 10^18 + 2", True, "n = 333333333333333334", point=lambda: 3 * 333333333333333334 == 10**18 + 2)
claim(g, W2, "exists n in Z: 3*n = 10^18 + 1", False, "10^18 + 1 is 2 modulo 3", exact=lambda: (10**18 + 1) % 3 == 0)
claim(g, W2, "forall n in Z: n^13 % 2730 = n % 2730", True, "p - 1 divides 12 for p = 2, 3, 5, 7, 13; the period is 2730",
      sample=lambda: holds_on_integers(lambda n: n**13 % 2730 == n % 2730))
claim(g, W2, "forall n in Z: n^13 % 2731 = n % 2731", False, "n = 2: 8192 = 3 * 2731 - 1", point=lambda: 2**13 % 2731 == 2 % 2731)
claim(g, W2, "forall n in Z: is_odd(n^2 + n + 1)", True, "n (n + 1) is even", sample=lambda: holds_on_integers(lambda n: (n * n + n + 1) % 2 == 1))
claim(g, W2, "forall n in Z: is_even(n) iff is_even(n^3)", True, "a cube keeps the parity",
      sample=lambda: holds_on_integers(lambda n: (n % 2 == 0) == (n**3 % 2 == 0)))
claim(g, W2, "forall n in N: n^2 + 3*n + 2 > 0", True, "(n + 1) (n + 2): both roots are negative",
      sample=lambda: all(n * n + 3 * n + 2 > 0 for n in R(0, 3000)))
claim(g, W2, "forall n in Z: n^2 + 3*n + 2 > 0", False, "n = -1", point=lambda: 1 - 3 + 2 > 0)
claim(g, W2, "forall n in Z: n^2 + 3*n + 2 >= 0", True, "negative only strictly between -2 and -1",
      sample=lambda: holds_on_integers(lambda n: n * n + 3 * n + 2 >= 0))
claim(g, NEVER, "forall n in Z: n % 2 + n >= n", True, "a remainder by 2 is 0 or 1; a remainder inside a polynomial comparison",
      sample=lambda: holds_on_integers(lambda n: n % 2 + n >= n))
claim(g, NEVER, "forall n in N: n // 2 <= n", True, "a floor quotient", sample=lambda: all(n // 2 <= n for n in R(0, 3000)))

g = "identity"
claim(g, W2, "forall x in R: (x + 1)^20 = (x^2 + 2*x + 1)^10", True, "degree 20",
      sample=lambda: holds_on_samples(lambda x: (x + 1)**20 == (x * x + 2 * x + 1)**10, 1))
claim(g, W2, "forall x in R: (x + 1)^20 = (x^2 + 2*x + 2)^10", False, "x = 0: 1 against 1024", point=lambda: 1 == 2**10)
claim(g, W2, "exists x in R: x + 1 != 1 + x", False, "the two sides are one polynomial")
claim(g, W2, "exists a in Z, b in Z: a * b != b * a", False, "the two sides are one polynomial")
claim(g, W2, "exists a in Z, b in Z: a - b != b - a", True, "a = 1, b = 0", point=lambda: 1 - 0 != 0 - 1)
claim(g, W2, "forall x in R: x^0 = 1", True, "0^0 = 1 in this language", exact=lambda: Q(0)**0 == 1 and Q(5, 3)**0 == 1)
claim(g, W2, "forall x in R: 2 + 2 = 4", True, "no variable in the body", exact=lambda: 2 + 2 == 4)
claim(g, W2, "forall x in R: 2 + 2 = 5", False, "every point is a counterexample", point=lambda: 2 + 2 == 5)
claim(g, W2, "forall a in R, b in R, c in R: (a + b + c)^3 = a^3 + b^3 + c^3 + 3*(a + b)*(b + c)*(c + a)", True, "a classical identity",
      sample=lambda: holds_on_samples(lambda a, b, c: (a + b + c)**3 == a**3 + b**3 + c**3 + 3 * (a + b) * (b + c) * (c + a), 3))
claim(g, W2, "forall a in R, b in R, c in R: a^3 + b^3 + c^3 - 3*a*b*c = (a + b + c) * (a^2 + b^2 + c^2 - a*b - b*c - c*a)", True,
      "a classical factorization",
      sample=lambda: holds_on_samples(
          lambda a, b, c: a**3 + b**3 + c**3 - 3 * a * b * c == (a + b + c) * (a * a + b * b + c * c - a * b - b * c - c * a), 3))
claim(g, W2, "forall a in R, b in R, c in R: a^3 + b^3 + c^3 - 3*a*b*c = (a + b + c) * (a^2 + b^2 + c^2 - a*b - b*c + c*a)", False,
      "a = 1, b = 0, c = 1: 2 against 6", point=lambda: 1 + 0 + 1 - 0 == (1 + 0 + 1) * (1 + 0 + 1 - 0 - 0 + 1))
claim(g, W2, "forall n in N, m in N: (n + m)^2 = n^2 + m^2 + 2*n*m", True, "expansion over N",
      sample=lambda: all((n + m)**2 == n * n + m * m + 2 * n * m for n in R(0, 40) for m in R(0, 40)))
claim(g, W2, "forall x in Q, n in Z: (x - n) * (x + n) = x^2 - n^2", True, "two domains in one block",
      sample=lambda: holds_on_samples(lambda x, n: (x - n) * (x + n) == x * x - n * n, 2))
claim(g, W2, "forall x in R: (x^2 - 1) / 2 + 1 / 2 = x^2 / 2", True, "division by constants",
      sample=lambda: holds_on_samples(lambda x: (x * x - 1) / 2 + Q(1, 2) == x * x / 2, 1))
claim(g, W2, "forall x in R: x / 3 * 3 = x", True, "division by a constant, then multiplication",
      sample=lambda: holds_on_samples(lambda x: x / 3 * 3 == x, 1))
claim(g, W2, "forall x in R: (x + 1) / (1 + 1) = x / 2 + 0.5", True, "the divisor is a constant expression",
      sample=lambda: holds_on_samples(lambda x: (x + 1) / (1 + 1) == x / 2 + Q(1, 2), 1))
claim(g, W2, "forall a in 1..10^9, b in 1..10^9: (a + b)^2 = a^2 + 2*a*b + b^2", True, "an identity on two ranges too long to scan",
      sample=lambda: all((a + b)**2 == a * a + 2 * a * b + b * b for a in R(1, 40) for b in R(1, 40)))
claim(g, W2, "forall a in 1..10^9, b in 1..10^9: (a + b)^2 = a^2 + b^2", False, "a = b = 1, the first point", point=lambda: (1 + 1)**2 == 1 + 1)
claim(g, NEVER, "forall n in 0..1, x in R: n^2 * x = n * x", True, "true on the range 0..1 only: not an identity",
      sample=lambda: all(n * n * x == n * x for n in (0, 1) for x in _grid))

# Over an infinite domain no order of the points exists: a verdict needs a point where the body is defined and decides
# the claim, or the body defined and of one value at every point. Anything else gets no verdict.
g = "undefined"
claim(g, W2, "forall x in R: x / x = 1", None, "undefined at 0 and true elsewhere: neither proved nor refuted")
claim(g, W2, "forall x in R: 1 / x > 0 or x <= 0", None, "undefined at 0, true elsewhere")
claim(g, W2, "forall n in Z: n % 0 = 0", None, "undefined at every point")
claim(g, W2, "forall x in R: x / 0 = x / 0", None, "undefined at every point")
claim(g, W2, "forall x in R: x / (1 - 1) = 1", None, "the constant divisor is 0")
claim(g, W2, "forall x in R: 1 / 0 = 1 or x^2 >= 0", None, "the first operand is undefined at every point")
claim(g, W2, "exists x in R: x / x = 2", None, "false wherever defined, undefined at 0: not refuted")
claim(g, W2, "forall x in R: x^(1/2) >= 0", None, "an exponent that is not an integer")
claim(g, W2, "forall x in R: x^-1 * x = 1", None, "undefined at 0, true elsewhere")
claim(g, NEVER, "forall x in R: x^2 >= 0 or 1 / 0 = 1", True, "the second operand is never reached",
      sample=lambda: holds_on_line(lambda x: x * x >= 0))
claim(g, NEVER, "exists x in R: 1 / x = 2", True, "x = 1/2", point=lambda: 1 / Q(1, 2) == 2)
claim(g, NEVER, "forall n in Z: (n / 2) % 2 = 0", False, "n = 2: defined and false (n = 1 is undefined)", point=lambda: Q(2, 2) % 2 == 0)
claim(g, NEVER, "forall x in R: x / x = 2", False, "x = 1: defined and false", point=lambda: Q(1) / Q(1) == 2)
claim(g, NEVER, "exists n in Z: 1 / n = 1 / 2", True, "n = 2", point=lambda: Q(1, 2) == Q(1, 2))
claim(g, NEVER, "exists x in Q: x^-2 = 4", True, "x = 1/2", point=lambda: Q(1, 2)**-2 == 4)

# --- Scans: bounded_search counts every point of the leading block. ------------------------------------------------
scan(W1,"forall n in 1..1000000: (n^2 + n) % 2 = 0", 10**6, 10**6, "the gate's first scan")
scan(W1, "forall a in 1..1000, b in 1..1000: gcd(a, b) = 1", 10**6,
     sum(1 for a in R(1, 1000) for b in R(1, 1000) if gcd(a, b) == 1), "the gate's second scan: coprime pairs")
scan(W1, "forall n in 1..1000: is_prime(n)", 1000, sum(1 for n in R(1, 1000) if is_prime(n)), "the primes up to 1000")
scan(W1, "exists n in 1..10000: is_prime(n)", 10000, sum(1 for n in R(1, 10000) if is_prime(n)),
     "the quantifier is not decided: the count is that of the primes up to 10000", limit=5)
scan(W1, "forall n in 1..1000: is_prime(n^2 + 1)", 1000, sum(1 for n in R(1, 1000) if is_prime(n * n + 1)))
scan(W1, "forall a in 1..50, b in 1..50, c in 1..50: a < b and a^2 + b^2 = c^2", 50**3,
     sum(1 for a in R(1, 50) for b in R(a + 1, 50) if is_square(a * a + b * b) and isqrt(a * a + b * b) <= 50),
     "Pythagorean triples with a < b and c <= 50")
scan(W1, "forall n in -100..100: n^2 % 7 = 2", 201, sum(1 for n in R(-100, 100) if n * n % 7 == 2))
scan(W1, "forall n in 1..0: 1 = 1", 0, 0, "an empty range")
scan(W1, "forall a in 1..60, b in 1..60: gcd(a, b) = 1 and (a + b) % 2 = 1", 3600,
     sum(1 for a in R(1, 60) for b in R(1, 60) if gcd(a, b) == 1 and (a + b) % 2 == 1), limit=3)
scan(W1, "forall n in 1..2000: n % 3 = 0 or n % 5 = 0", 2000, sum(1 for n in R(1, 2000) if n % 3 == 0 or n % 5 == 0))
scan(W1, "forall n in 1..500: exists d in 2..22: d divides n and d < n", 500,
     sum(1 for n in R(1, 500) if any(divides(d, n) and d < n for d in R(2, 22))),
     "composites up to 500: each has a divisor up to 22")
scan(W1, "forall n in 0..999: is_square(n)", 1000, sum(1 for n in R(0, 999) if is_square(n)), limit=100)


def document() -> str:
    data = {"format": "mathforge-claims-adversarial", "version": 1, "claims": CLAIMS, "scans": SCANS}
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


def main(argv: list[str]) -> int:
    if _problems:
        print("\n".join(_problems))
        return 1
    identifiers = [entry["id"] for entry in CLAIMS + SCANS]
    texts = [entry["text"] for entry in CLAIMS]
    if len(set(identifiers)) != len(identifiers) or len(set(texts)) != len(texts):
        print("duplicate identifier or claim text")
        return 1
    text = document()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else None
        print("current" if current == text else "STALE")
        return 0 if current == text else 1
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    by_truth = {key: sum(1 for entry in CLAIMS if entry["truth"] is key) for key in (True, False, None)}
    by_decide = {key: sum(1 for entry in CLAIMS if entry["decide"] == key) for key in (W1, W2, NEVER)}
    print(f"wrote {TARGET.name}: {len(CLAIMS)} claims (true {by_truth[True]}, false {by_truth[False]}, "
          f"undefined {by_truth[None]}; {by_decide}), {len(SCANS)} scans")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
