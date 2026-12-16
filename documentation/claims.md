# Check mathematical claims

Claim checking is new in v0.10. A claim is a statement written in a small claim language, such as
`forall n in 0..40: is_prime(n^2 + n + 41)`. Two operations of the area `logic` take one:

- `check_claim(claim)` answers "proved" or "refuted", with the method that decided it, or leaves the claim without
  a conclusion.
- `bounded_search(claim, limit=10)` evaluates the claim's body at every point of its finite integer ranges and counts
  where it holds and where it fails.

`mf.parse_claim(text)` reads the text into a `Claim` record, and `mf.claim_text(claim)` writes a claim back as text.
As for every operation added since v0.8, the value functions live in the area module, `mf.logic`, and the whole
`Result` comes from `mathforge.operations`. The records, `Claim` with the parts of its tree, `ClaimNode`,
`ClaimVariable` and `ClaimBinder`, and the values `ClaimVerdict` and `ClaimScan`, are in `mathforge` and `mf.logic`.
An independent checker evaluates every verdict and every count again before you see it.

```python
import mathforge as mf

claim = mf.parse_claim("forall n in 0..40: is_prime(n^2 + n + 41)")
verdict = mf.logic.check_claim(claim)
assert (verdict.status, verdict.method, verdict.witness) == ("refuted", "counterexample", (("n", 40),))
assert mf.render_text(verdict) == "refuted by counterexample n = 40: forall n in 0..40: is_prime(n^2 + n + 41)"

result = mf.operations.check_claim(claim)
assert result.outcome is mf.Outcome.VALUE and result.request.version == 6
assert mf.verify(mf.loads(mf.dumps(result))).verified
```

At n = 40 the value is 1681 = 41², which is not prime.

## What the operations are for

They settle concrete claims about exact numbers. By evaluation they settle an identity between closed expressions, a
statement about every integer of a range, the existence of a solution in a range, or how often a property holds
there. Over the natural numbers N, the integers Z, the rationals Q and the reals R, and over ranges too long to
evaluate point by point, `check_claim` decides three kinds of claims by methods that cover infinitely many points at
once: polynomial identities in any number of variables, claims about one rational or real variable built from
comparisons of polynomials, and claims about one integer variable built from comparisons of polynomials and from
remainders by constants. For other claims over these domains whose body it can evaluate point by point, it searches
small values for a counterexample or a witness. The answer comes with what decided it: a counterexample, a witness,
the evaluation of every point, or the method that covered them all.

They are not a theorem prover. Every method is sound but incomplete: a claim that none of them decides gets no
conclusion, true or false, and the engine does not guess. Nor do the operations compute with floating point: every
value is an exact rational, and an irrational witness an exact real algebraic number. Claim text is never run as
Python code; a parser reads it into a record tree, which the producer and the checker each evaluate with code of
their own.

## Write a claim

The claim language is **provisional**: it may grow between releases. Its constructs, weakest binding first:

| Level | Construct | Grouping |
| --- | --- | --- |
| 1 | `forall B: F`, `exists B: F` | The body `F` extends as far to the right as it can |
| 2 | `F iff G` | Does not associate: `a iff b iff c` is an error |
| 3 | `F implies G` | To the right |
| 4 | `F or G` | To the left |
| 5 | `F and G` | To the left |
| 6 | `not F` | Prefix |
| 7 | `t = u`, `t != u`, `t < u`, `t <= u`, `t > u`, `t >= u`, `t divides u` | A chain `a < b <= c` means `a < b and b <= c` |
| 8 | `t + u`, `t - u` | To the left |
| 9 | `t * u`, `t / u`, `t // u`, `t % u` (`t mod u` is `t % u`) | To the left |
| 10 | `-t` | Prefix |
| 11 | `t ^ u` (`t ** u` is the same) | To the right; an exponent may carry a minus, `2^-1`, and `-2^2` is `-(2^2)` |
| 12 | Integers, decimals, names, `f(t, ...)`, `(...)`, `true`, `false` | |

A decimal is exact: `0.25` is 1/4. Multiplication is explicit, `2*n`, never `2n`. `==` is `=`.

A binder `B` lists names and their domains: `forall a, b in Z, n in 1..10: F` binds `a` and `b` in Z and `n` in
1..10, in that order. The domains are:

| Domain | Values |
| --- | --- |
| `lo..hi` | The integers from `lo` to `hi`, both included; empty when `lo > hi` |
| `N` | The integers from 0 |
| `Z` | The integers |
| `Q` | The rationals |
| `R` | The reals |

The ends of a range are integer constants, computed while the claim is read: integers, `+`, `-`, `*`, `^` with a
constant exponent from 0 to 1,024, a unary minus and parentheses, as in `1..10^6`, `-5..5` or `0..2^10 - 1`. They take
no names, divisions or functions.

| Functions | Predicates |
| --- | --- |
| `abs(t)`, `floor(t)`, `ceil(t)`, `factorial(n)`, `binomial(n, k)` | `is_prime(n)`, `is_even(n)`, `is_odd(n)`, `is_square(n)`, `is_integer(t)` |
| `min`, `max`, `gcd` and `lcm`, of two or more arguments | `congruent(a, b, m)`: `a` and `b` are congruent modulo `m` |

The parser also reads these Unicode forms; the canonical text is ASCII:

| Unicode | ASCII |
| --- | --- |
| `∀`, `∃`, `∈` | `forall`, `exists`, `in` |
| `∧`, `∨`, `¬` | `and`, `or`, `not` |
| `→` or `⇒`, `↔` or `⇔` | `implies`, `iff` |
| `≤`, `≥`, `≠` | `<=`, `>=`, `!=` |
| `∣` | `divides` |
| `·` or `×`, `−` | `*`, `-` |
| `ℕ`, `ℤ`, `ℚ`, `ℝ` | `N`, `Z`, `Q`, `R` |

A name is an ASCII identifier, a letter followed by letters, digits or `_`. The keywords (`forall`, `exists`, `in`,
`and`, `or`, `not`, `implies`, `iff`, `divides`, `mod`, `true`, `false`) and the names of the functions and
predicates are no names. `N`, `Z`, `Q` and `R` name a domain only right after `in`; elsewhere they are names. Their
Unicode forms `ℕ`, `ℤ`, `ℚ` and `ℝ` are domains only: anywhere but right after `in` they are an error, never a name.
A binder may not bind a name that a binder around it binds already.

A name that no binder binds is bound over the reals, at the top of the claim, in the order of its first appearance:
`(a+b)^2 = a^2 + 2*a*b + b^2` reads as `forall a, b in R: (a + b)^2 = a^2 + 2 * a * b + b^2`. `mf.claim_text` always
writes the binders out, and a verdict and a scan show their claim in this canonical text, so a claim that was read
otherwise than you meant is visible in the answer.

`//`, `%`, `divides`, `gcd`, `lcm`, `factorial`, `binomial`, `congruent`, `is_prime`, `is_even`, `is_odd` and
`is_square` take integers only. A variable bound in Q or R, an unbound name included, may not appear anywhere in
their operands; the parser refuses it and says to bind the variable in Z or N.

```python
assert mf.claim_text(mf.parse_claim("∀ n ∈ 1..5: n·n ≥ n")) == "forall n in 1..5: n * n >= n"
assert mf.claim_text(mf.parse_claim("1 < 2 <= 2")) == "1 < 2 and 2 <= 2"
assert mf.claim_text(mf.parse_claim("0.25 = 1/4")) == "1 / 4 = 1 / 4"
assert mf.claim_text(mf.parse_claim("forall a in 1..3, b in 1..3: a*b = b*a")) == "forall a, b in 1..3: a * b = b * a"
assert mf.claim_text(mf.parse_claim("x ≠ x")) == "forall x in R: x != x"
assert mf.parse_claim("forall n in 1..10^3: n > 0") == mf.parse_claim("forall n in 1..1000: n > 0")
assert mf.claim_text(mf.parse_claim("Z = R")) == "forall Z, R in R: Z = R"
assert mf.claim_text(mf.parse_claim("∀ n ∈ ℤ: n = n")) == "forall n in Z: n = n"

try:
    mf.parse_claim("x % 2 = 0")
except mf.ParseError as error:
    assert str(error) == "mod takes integers, but x, being free, is bound in R: bind x in Z or N"
    assert error.code == "parse_syntax" and (error.start, error.end) == (0, 1)
else:
    raise AssertionError("x % 2 = 0 parsed")

try:
    mf.parse_claim("ℤ = ℝ")
except mf.ParseError as error:
    assert str(error) == "Z names a domain only after in" and (error.start, error.end) == (0, 1)
else:
    raise AssertionError("ℤ = ℝ parsed")
```

The canonical text reads back to the same claim: `mf.parse_claim(mf.claim_text(claim)) == claim` for every `Claim`.

A claim text has at most 16,384 characters, 4,096 nodes, a depth of 32, 16 binders and 1,024 digits per integer.
`mf.parse_claim(text, limits=mf.ParseLimits(...))` may lower the characters, nodes, depth and digits, never raise
them, and sets the greatest exponent of a range end, 1,024 by default. Text that is no valid claim raises a
`ParseError`, an `InvalidInput` with the code `parse_syntax` and the zero-based, half-open `start` and `end` of the
offending text.

The depth counts the nodes on the longest path from the top of the claim to a leaf, a binder counting as a leaf of its
quantifier. At a depth of 32, the result of the deepest claim still loads back from its JSON text and verifies.

```python
deep = mf.parse_claim("not " * 30 + "1 = 1")  # 30 nots, the equation and its operands: a depth of 32
assert mf.verify(mf.loads(mf.dumps(mf.operations.check_claim(deep)))).verified

try:
    mf.parse_claim("not " * 31 + "1 = 1")
except mf.ParseError as error:
    assert str(error) == "Claim limit exceeded: a claim has a depth of at most 32"
else:
    raise AssertionError("a claim of depth 33 parsed")
```

## What a claim means

Values are exact rationals. A term can be undefined; undefined is no value, and evaluation stops where it occurs:

| Construct | Value | Undefined when |
| --- | --- | --- |
| `+`, `-`, `*`, `abs`, `min`, `max` | Exact | Never |
| `a / b` | a/b | `b = 0` |
| `a ^ e` | a to the power e for `e >= 0`, with `0^0 = 1`; (1/a) to the power −e for `e < 0` | `e` is not an integer, or `e < 0` and `a = 0` |
| `a // b`, `a % b` | ⌊a/b⌋ and a − b⌊a/b⌋: the remainder takes the divisor's sign, `-7 % 3 = 2` and `7 % -3 = -2` | `a` or `b` is not an integer, or `b = 0` |
| `floor(q)`, `ceil(q)` | ⌊q⌋ and ⌈q⌉ | Never |
| `gcd`, `lcm` | At least 0; `gcd(0, 0) = 0`, and `lcm` is 0 when an argument is 0 | An argument is not an integer |
| `factorial(n)` | n! | `n` is not an integer, or `n < 0` |
| `binomial(n, k)` | The binomial coefficient; 0 when `k < 0` or `k > n` | An argument is not an integer, or `n < 0` |
| `=`, `!=`, `<`, `<=`, `>`, `>=` | Exact comparison | Never |
| `a divides b` | Some integer k has `b = k*a`: `0 divides 0`, but not `0 divides 5` | An operand is not an integer |
| `congruent(a, b, m)` | `m divides a - b` | An argument is not an integer |
| `is_even(n)`, `is_odd(n)` | Whether n is even, or odd | The argument is not an integer |
| `is_square(n)` | `n >= 0` and n is the square of an integer | The argument is not an integer |
| `is_prime(n)` | Whether n is prime; false below 2. From 3,317,044,064,679,887,385,961,981 on it is not decided, and the claim gets no conclusion | The argument is not an integer |
| `is_integer(q)` | Whether q is an integer | Never |

`not` and `iff` evaluate both sides. `and`, `or` and `implies` evaluate from left to right and skip the right side
when the left side decides. `forall v in lo..hi: F` tries v = lo, lo + 1, ..., hi in turn and is false at the first
point where `F` is false; on an empty range it is true. `exists v in lo..hi: F` is true at the first point where `F`
is true; on an empty range it is false. Every truth value reached in this order equals the claim's value in Kleene's
strong three-valued logic; the order only decides when an undefined term stops the evaluation.

A claim whose evaluation reaches an undefined term before anything decides it gets no verdict. The operation fails
with invalid input, and the message names the point and the term. To state a claim that holds wherever its terms
are defined, guard it: `n != 0 implies n / n = 1` evaluates `n / n` only where `n != 0`. The order makes these three
claims differ:

```python
guarded = mf.logic.check_claim(mf.parse_claim("forall n in 0..10: n != 0 implies n/n = 1"))
assert (guarded.status, guarded.method) == ("proved", "exhaustion")

undefined = mf.operations.check_claim(mf.parse_claim("forall n in 0..10: n/n = 1"))
assert undefined.execution_status is mf.ExecutionStatus.INVALID_INPUT and undefined.value is None
assert undefined.error.message == "undefined at n = 0: division by zero in n / n"

early = mf.logic.check_claim(mf.parse_claim("forall n in -1..10: n/n = 2"))
assert (early.status, early.method, early.witness) == ("refuted", "counterexample", (("n", -1),))
```

The first is true. The second is undefined at n = 0, so it has no verdict. The third is false: at n = −1, where
`n / n` is 1, the body is false, and the evaluation stops before it reaches n = 0.

These are the semantics of this page, which other systems do not all share; Lean's `/` and `%`, for example, differ
from them. Read the canonical text and the table above to make sure that a claim says what you mean.

### Claims over N, Z, Q and R

The *head block* of a claim is the run of binders at its top that carry the quantifier of the first one. When it binds
a name in N, Z, Q or R, its points have no order, and the claim has the value that Kleene's strong three-valued logic
gives it:

- `forall` is true when the body is defined and true at every point, and false when the body is defined and false at
  some point; otherwise the claim has no verdict.
- `exists` is true when the body is defined and true at some point, and false when the body is defined and false at
  every point; otherwise the claim has no verdict.

The body's value at a point follows the rules above: `and`, `or` and `implies` from left to right, and a range
quantifier inside the body in turn. A head block of ranges alone keeps the order of its ranges, however long they
are. So a `forall` whose body is undefined at one point and true at every other has no verdict, and one point where
the body is defined and false refutes a `forall`, whatever the body does elsewhere:

```python
for text in ("forall x in R: x/x = 1", "exists x in R: x/x = 2"):
    assert mf.operations.check_claim(mf.parse_claim(text)).outcome is mf.Outcome.NO_CONCLUSION
anywhere = mf.logic.check_claim(mf.parse_claim("forall x in R: x/x = 2"))
assert (anywhere.status, anywhere.method, anywhere.witness) == ("refuted", "counterexample", (("x", 1),))
in_order = mf.operations.check_claim(mf.parse_claim("forall n in 0..10: n/n = 2"))
assert in_order.error.message == "undefined at n = 0: division by zero in n / n"
```

`x / x = 1` is undefined at 0 and true elsewhere, and `x / x = 2` is undefined at 0 and false elsewhere, so over R
neither the first `forall` nor the `exists` has a verdict. Both complete without a conclusion, not with an error:
over N, Z, Q and R an undefined point is no failure, and the engine never turns it into a verdict. At x = 1 the body
`x / x = 2` is defined and false, which refutes the second `forall`. Over the range 0..10 the order still applies:
n = 0 comes first, and the same body is undefined there.

A point of a verdict has one form: an integer value is an exact `int`, whatever its domain; a rational value that is
no integer is a `Rational` in lowest terms, such as `mf.Rational(1, 2)`; and an irrational value is a
`RealAlgebraicRoot`, which only the method `real_cells` gives.

## Read the verdict

`check_claim` has three outcomes.

**Proved** and **refuted** come as a `ClaimVerdict` with the `claim` as the engine read it, the `status`, the
`method` and the `witness`. The method depends on the claim's head block: in `forall a in 1..5: forall b in 1..5: F`
both `a` and `b`, in `forall n in 1..3: exists m in 0..3: F` only `n`, whose body is the `exists` claim. A claim
without a quantifier at its top, and a claim whose head block binds ranges alone and whose points all fit the work
budget, are evaluated point by point. The points of a head block run in lexicographic order, the last binder turning
fastest.

| Claim | Status | `method` | `witness` | What the independent checker did |
| --- | --- | --- | --- | --- |
| No quantifier at the top | `proved` or `refuted`, by its value | `evaluation` | `()` | Evaluated the claim again |
| `forall` head block, true at every point | `proved` | `exhaustion` | `()` | Evaluated every point again: each holds |
| `forall` head block, false at a point | `refuted` | `counterexample` | The first point where the body is false | Evaluated every point up to it: each earlier point holds, and this one fails |
| `exists` head block, true at a point | `proved` | `witness` | The first point where the body is true | Evaluated every point up to it: each earlier point fails, and this one holds |
| `exists` head block, true at no point | `refuted` | `exhaustion` | `()` | Evaluated every point again: none holds |

A witness lists the head block's names with the point's values, `(("a", 5), ("b", 12))`. Over N, Z, Q and R, and
over ranges too long to evaluate point by point, three more methods decide claims, `polynomial_identity`, `real_cells`
and `integer_cells`, and a counterexample or a witness may come from them or from a search; the
[next section](#decide-claims-over-n-z-q-and-r) describes them.

So, on these claims, "proved" is a proof by the stated method, which the checker repeated with an interpreter of its
own: the closed claim evaluated to true, every point of a `forall` head block evaluated to true, or a witness
evaluated to true after every earlier point evaluated to false. "Refuted" is the same for the claim's negation, and
its counterexample is a point that the checker evaluated itself and found false, after every earlier point held. The
checker shares no code with the producer beyond the trusted layer, `mathforge.trusted`, which holds the table and the
cost model of the language and arithmetic such as the primality test. The check is algorithmic, not a formal proof,
and both sides apply the semantics of this page; the [Lean bridge](lean.md) exports no claim verdict in this version.

```python
pythagoras = mf.logic.check_claim(mf.parse_claim("exists a in 1..20, b in 1..20: a^2 + b^2 = 13^2"))
assert (pythagoras.status, pythagoras.method, pythagoras.witness) == ("proved", "witness", (("a", 5), ("b", 12)))
assert mf.render_text(pythagoras) == "proved by witness a = 5, b = 12: exists a, b in 1..20: a^2 + b^2 = 13^2"

none = mf.logic.check_claim(mf.parse_claim("exists n in 1..10: n^2 = 50"))
assert (none.status, none.method, none.witness) == ("refuted", "exhaustion", ())
closed = mf.logic.check_claim(mf.parse_claim("1/3 + 1/6 = 1/2"))
assert (closed.status, closed.method) == ("proved", "evaluation")
nested = mf.logic.check_claim(mf.parse_claim("forall n in 1..3: exists m in 0..3: m * n = 3"))
assert (nested.status, nested.witness) == ("refuted", (("n", 2),))
```

**No conclusion** is neither a proof nor a refutation. The `Result` from `mathforge.operations` completes with the
outcome `NO_CONCLUSION`, no value, and an `Unevaluated` record of the kind `claim` in `deferred`. Its reason has the
code `outside_decidable_class`, and its detail says what the engine tried and which part of the claim fell outside
what this version decides:

- a quantifier over N, Z, Q or R inside the body, below the head block;
- a head block over N, Z, Q or R whose claim no method decides and in which the search found no deciding point
  ([below](#what-gets-no-verdict));
- `is_prime` of an integer at or above 3,317,044,064,679,887,385,961,981, below which its test is deterministic,
  reached before anything else decides the claim.

It says nothing about the claim's truth: `forall x, y in R: x^2 + y^2 >= 2*x*y` is true and
`exists x, y in R: x^2 + y^2 < 2*x*y` false, and both get no conclusion. `mf.verify` reports such a result as not
verified, with an `UNKNOWN` check of its mathematics, and the value function `mf.logic.check_claim` raises
`OperationError`, since there is no value.

```python
for text in ("forall x, y in R: x^2 + y^2 >= 2*x*y", "exists x, y in R: x^2 + y^2 < 2*x*y",
             "forall n in Z: exists m in Z: m > n"):
    open_claim = mf.operations.check_claim(mf.parse_claim(text))
    assert open_claim.execution_status is mf.ExecutionStatus.COMPLETED
    assert open_claim.outcome is mf.Outcome.NO_CONCLUSION and open_claim.value is None
    assert open_claim.deferred.kind == "claim"
    assert open_claim.deferred.reason.code == "outside_decidable_class"
    assert not mf.verify(open_claim).verified
assert "m ranges over Z inside the formula" in open_claim.deferred.reason.detail

try:
    mf.logic.check_claim(mf.parse_claim("forall x, y in R: x^2 + y^2 >= 2*x*y"))
except mf.OperationError as error:
    assert error.result.outcome is mf.Outcome.NO_CONCLUSION
else:
    raise AssertionError("a claim without a conclusion returned a value")

large = mf.operations.check_claim(mf.parse_claim("is_prime(2^89 - 1)"))
assert large.outcome is mf.Outcome.NO_CONCLUSION
assert mf.logic.check_claim(mf.parse_claim("is_prime(2^61 - 1)")).status == "proved"
```

Two failures are none of the three outcomes: a claim that reaches an undefined term is invalid input, as above, and
a claim that needs more than the budget fails with `resource_limit_exceeded` ([below](#limits-and-the-budget)).
Neither is a verdict.

## Decide claims over N, Z, Q and R

When the head block binds a name in N, Z, Q or R, or binds ranges whose points cost more than the work left,
`check_claim` tries, in this order:

1. `polynomial_identity`, when the body is one equation `p = q` under `forall`, or one `p != q` under `exists`, between
   polynomials;
2. for a head block of one binder, `real_cells` over R or Q, or `integer_cells` over Z, N or a range, when the body
   is in its class;
3. if neither decides, over N, Z, Q or R a search of small values for a counterexample or a witness, and over ranges
   alone the evaluation of the points in order.

A *polynomial* here is a term built from integers, decimals, the head block's names, `+`, `-`, `*`, a unary minus, a
power `t^e` whose exponent is an integer written out, 0 or more, and a division `t / c` by a term without names whose
value is not zero. Such a term is defined at every point. Anything else is no polynomial: `abs`, `floor` or another
function, `//`, `%`, a name in a divisor or in an exponent, and an exponent that is computed, as in `x^(1 + 1)`, or
negative. `integer_cells` takes remainders in atoms of their own.

| `method` | Claims it decides | What its verdict proves, and why | What the independent checker recomputes | `witness`; evidence |
| --- | --- | --- | --- | --- |
| `polynomial_identity` | `forall` with the body `p = q`, or `exists` with `p != q`, for polynomials `p` and `q` in any number of the head block's names, over any domains | `forall` proved or `exists` refuted: `p` and `q` are one polynomial, so they agree everywhere. A polynomial of degree at most d_i in its i-th name that is zero on the grid {0, ..., d_1} × ... × {0, ..., d_k} is the zero polynomial | The degree bounds d_i, from the claim's tree, and both sides at every point of the grid | `()`; `()` |
| `real_cells` | One binder over R or Q, and a body that joins comparisons of polynomials in its name with `and`, `or`, `not`, `implies` and `iff` | The real roots of the comparisons cut the line into points and open intervals, on each of which the body has one value. `forall` proved or `exists` refuted: no member decides. `forall` refuted or `exists` proved, over R: an irrational point decides | The polynomials; the cut, certified from the evidence; the body's value on every member; which points are rational | `()`, or an irrational point as a `RealAlgebraicRoot`; `(cuts, samples)`, the rational roots and one rational in each interval |
| `integer_cells` | One binder over Z, N or a range, and a body that joins comparisons of polynomials in its name and atoms of remainders by constants | No polynomial changes sign between the breakpoints, and the remainders repeat with a period L, so the breakpoints and min(L, length) consecutive integers of each gap decide every integer. `forall` proved or `exists` refuted: none of them decides | That no polynomial has a root in a gap, by Sturm sequences; the period; the body at every breakpoint and at min(L, length) integers of each gap | `()`; `(breakpoints,)`. Over a range, a deciding integer; `()` |
| `counterexample`, `witness` | A claim that one point decides, found by a method or by the search | `forall` refuted or `exists` proved: the body is defined at the point, and false or true there | That each value lies in its domain and has its one form, and the body at that point | One value per binder; `()` |

The evidence is not part of the verdict: it is the second output of the result's step,
`result.steps[0].outputs[1]`, which the checker reads with the verdict.

### Polynomial identities

`polynomial_identity` never expands a polynomial. It computes from the claim's tree a bound d_i on the degree of
`p - q` in each name: 0 for a constant, 1 for the name itself, the greater bound for `+` and `-`, the sum for `*`, and
e times the bound for `t^e`. Then it evaluates both sides at every point of the grid
{0, 1, ..., d_1} × ... × {0, 1, ..., d_k}. A polynomial whose degree in each name is at most d_i and which is zero on
that grid is the zero polynomial, by induction on the number of names. So when `p = q` at every point of the grid, `p`
and `q` are the same polynomial and agree at every point of every domain: the `forall` is proved, or the `exists` of
`p != q` refuted. The checker computes the degree bounds itself and evaluates the whole grid again with its own
interpreter.

When the sides differ at a point of the grid, the first such point in lexicographic order that lies in every domain
of the head block is a counterexample or a witness. Over ranges alone the method only proves identities; a false one
goes on to the next method.

```python
cube = mf.logic.check_claim(mf.parse_claim("(a+b)^3 = a^3 + 3*a^2*b + 3*a*b^2 + b^3"))
assert (cube.status, cube.method, cube.witness) == ("proved", "polynomial_identity", ())
assert mf.render_text(cube) == ("proved by polynomial_identity: "
                                "forall a, b in R: (a + b)^3 = a^3 + 3 * a^2 * b + 3 * a * b^2 + b^3")

wrong = mf.logic.check_claim(mf.parse_claim("forall a, b in R: (a + b)^2 = a^2 + b^2"))
assert (wrong.status, wrong.method, wrong.witness) == ("refuted", "counterexample", (("a", 1), ("b", 1)))
```

The cube has the degree bounds 3 and 3, so its grid has 16 points. On the grid of `(a + b)^2 = a^2 + b^2` the sides
first differ at a = 1, b = 1, where they are 4 and 2.

### One rational or real variable

`real_cells` takes a head block of one binder over R or Q whose body joins comparisons `t = u`, `t != u`, `t < u`,
`t <= u`, `t > u` and `t >= u` of polynomials in that name with `and`, `or`, `not`, `implies`, `iff`, `true` and
`false`. The degrees of the comparisons, each the greater degree bound of its two sides and counted at each
occurrence, add up to at most 64.

A comparison's truth is the sign of `t - u`. The real roots of all these differences, α_1 < ... < α_r, cut the line
into 2r + 1 members: the open interval below α_1, the point α_1, the interval between α_1 and α_2, and so on up to
the interval above α_r. No difference changes sign inside a member, so the body has one value on each, and the engine
evaluates it once per member. Over R every member counts. Over Q every interval counts, since each holds rationals,
and of the points only the rational ones. A member decides the claim when the body is false there under `forall`, or
true under `exists`.

- When no member decides, the `forall` is proved or the `exists` refuted, by `real_cells`. The evidence is
  `(cuts, samples)`: the rational roots, and one rational in each interval, both in increasing order.
- When an interval or a rational point decides, the leftmost such member gives a counterexample or a witness: the
  point itself, or the rational of the interval with the least denominator, the one nearest 0 on a tie.
- Over R, when only irrational points decide, the verdict is by `real_cells`, and its witness is the leftmost of them
  as a `RealAlgebraicRoot`: the point's minimal polynomial over the integers, with a positive leading coefficient, and
  the index of the point among that polynomial's real roots, from 0 at the left. Its text is
  `RootOf(t^2 - 2; real_index=0)`.

The checker builds the polynomials from the claim itself. From the evidence it reads the cuts and the samples, and
`mathforge.certify.cells`, the cell engine of the v0.9 checkers, certifies that the samples separate every root; then
the checker computes the body's value on every member. It decides on its own whether a point is rational: if a root
of an integer polynomial whose leading coefficient is ℓ is a fraction a/b in lowest terms, b divides ℓ, so the root
is m/ℓ for an integer m, which a bisection over the integers between ℓ times the two neighbouring samples finds or
rules out. An algebraic witness must be one of the points, be irrational and decide the claim there.

```python
half = mf.logic.check_claim(mf.parse_claim("forall x in R: x^2 >= x"))
assert (half.status, half.method, half.witness) == ("refuted", "counterexample", (("x", mf.Rational(1, 2)),))
assert mf.render_text(half) == "refuted by counterexample x = 1/2: forall x in R: x^2 >= x"

sqrt2 = mf.operations.check_claim(mf.parse_claim("exists x in R: x^2 = 2"))
(name, root), = sqrt2.value.witness
assert (sqrt2.value.status, sqrt2.value.method, name) == ("proved", "real_cells", "x")
assert root == mf.RealAlgebraicRoot((-2, 0, 1), 0) and mf.compare_real(root, -mf.sqrt(2)) == 0
assert mf.render_text(sqrt2.value) == "proved by real_cells x = RootOf(t^2 - 2; real_index=0): exists x in R: x^2 = 2"
assert sqrt2.steps[0].outputs[1] == ((), (mf.Rational(-2), mf.Rational(0), mf.Rational(2)))
assert mf.verify(mf.loads(mf.dumps(sqrt2))).verified

rationals = mf.operations.check_claim(mf.parse_claim("exists x in Q: x^2 = 2"))
assert (rationals.value.status, rationals.value.method) == ("refuted", "real_cells")
assert mf.verify(rationals).verified
```

`x^2 >= x` fails strictly between 0 and 1, and 1/2 is the rational of least denominator there. `x^2 - 2` has the roots
−√2 and √2, which the samples −2, 0 and 2 separate; neither root is rational, so there are no cuts. Over R the
leftmost deciding member is −√2, root 0 of t² − 2. Over Q both points are irrational and no interval decides: no
rational squares to 2.

### One integer variable

`integer_cells` takes a head block of one binder over Z, N or a range whose body joins two kinds of atoms with the same
connectives:

- comparisons of polynomials in that name, such as `(n - 5) * (n - 6) >= 0`;
- periodic atoms: `c divides a`, `congruent(a, b, c)`, `is_even(a)`, `is_odd(a)`, and comparisons whose sides combine
  integers and remainders `a % c` with `+`, `-`, `*` and constant powers, such as `n^2 % 4 = 1`. Here `a` and `b` are
  polynomials with integer coefficients, without division, and `c` is a nonzero integer constant.

A periodic atom depends on n only through its remainders modulo the constants `c`, and modulo 2 for `is_even` and
`is_odd`, so it repeats with the period L, the least common multiple of those constants. A comparison that adds a
remainder to a polynomial, such as `n % 2 + n >= n`, is of neither kind. The degrees of the comparisons add up to at
most 64, as for `real_cells`; the periodic atoms do not count.

The breakpoints are the floors and the ceilings of the real roots of the comparisons' polynomials that lie in the
domain. The integers of the domain between them form gaps, the first and the last unbounded over Z. The real interval
of a gap holds no root, so every polynomial keeps one sign on it, and the body's value along the gap repeats with the
period L: min(L, length) consecutive integers of the gap give the value at all of its integers. The engine evaluates
the body at every breakpoint and at those integers:

- When none of them decides, the `forall` is proved or the `exists` refuted, by `integer_cells`, with the evidence
  `(breakpoints,)`.
- When some of them decide, the one of least absolute value, the positive one on a tie, is a counterexample or a
  witness over Z and N, and the witness of a verdict by `integer_cells` over a range.

The checker proves with Sturm sequences, in exact integer arithmetic, that no polynomial has a root in the closed real
interval of any gap, computes the period itself, and evaluates the body at every breakpoint and at min(L, length)
consecutive integers of each gap with its own interpreter. Any breakpoints that leave no root in a gap will do; it does
not require the floors and the ceilings.

```python
integers = mf.operations.check_claim(mf.parse_claim("forall n in Z: (n - 5) * (n - 6) >= 0"))
assert (integers.value.status, integers.value.method) == ("proved", "integer_cells")
assert integers.steps[0].outputs[1] == ((5, 6),) and mf.verify(integers).verified
reals = mf.logic.check_claim(mf.parse_claim("forall x in R: (x - 5) * (x - 6) >= 0"))
assert reals.witness == (("x", mf.Rational(11, 2)),)

fermat = mf.logic.check_claim(mf.parse_claim("forall n in Z: congruent(n^5, n, 30)"))
assert (fermat.status, fermat.method) == ("proved", "integer_cells")
fourth = mf.logic.check_claim(mf.parse_claim("forall n in Z: congruent(n^4, 1, 5)"))
assert (fourth.status, fourth.method, fourth.witness) == ("refuted", "counterexample", (("n", 0),))
```

(n − 5)(n − 6) is negative only strictly between 5 and 6, where no integer lies: the breakpoints are 5 and 6, and the
gaps below 5 and above 6 hold no root. Over R, 11/2 refutes the same claim. n⁵ − n is a multiple of 30 at every
integer n: the period is 30, and the body holds at 30 consecutive integers. n⁴ ≡ 1 modulo 5 fails at n = 0, a
multiple of 5.

### Ranges too long to scan

A head block of ranges alone is evaluated point by point, in order, when its points times the cost of one evaluation
of the body fit the work left, 2,000,000 units by default. A longer one goes to `polynomial_identity` and, for one
binder, to `integer_cells`. Both take only bodies that are defined at every point, so the order of the range would
give the same verdict. A claim that neither decides is evaluated in order, which an early point may decide and which
may run out of work ([below](#limits-and-the-budget)). A counterexample or a witness from `integer_cells` is the
deciding integer of least absolute value that it evaluated, which need not come first in the range.

```python
short_range = mf.logic.check_claim(mf.parse_claim("forall n in 1..10: (n + 1)^2 = n^2 + 2*n + 1"))
assert (short_range.status, short_range.method) == ("proved", "exhaustion")
long_range = mf.logic.check_claim(mf.parse_claim("forall n in 1..10^30: (n + 1)^2 = n^2 + 2*n + 1"))
assert (long_range.status, long_range.method) == ("proved", "polynomial_identity")
seven = mf.logic.check_claim(mf.parse_claim("forall n in -10..10^30: n^2 != 49"))
assert (seven.status, seven.method, seven.witness) == ("refuted", "integer_cells", (("n", 7),))
```

### Counterexamples, witnesses and the search

Over N, Z, Q and R one point decides a claim, whichever way it was found: a point where the body is defined and false
refutes a `forall`, and one where it is defined and true proves an `exists`. The checker requires each value to lie
in its domain and to have its one form, an `int` or a `Rational` in lowest terms that is no integer, and evaluates the
body at that point with its own interpreter; it looks at no other point.

When no method decides a claim whose head block binds a name in N, Z, Q or R, and its body holds no quantifier over
those domains, the engine searches for such a point. It evaluates at most 2,048 points, small values first, and stops
once it has spent an eighth of the work that was left when it began:

- N: 0, 1, 2, ...;
- Z: 0, 1, −1, 2, −2, ...;
- Q and R alike: 0, 1, −1, 2, −2, 1/2, −1/2, 3, −3, 1/3, −1/3, 2/3, −2/3, 3/2, −3/2, 4, ...: the fractions p/q of
  height max(|p|, q) = 1, 2, 3, ... in turn, in each height the integers first and then the other fractions by
  increasing absolute value, each positive one before its negative;
- a range: its integers by increasing absolute value, the positive one first.

Over several binders the points come in growing boxes: for s = 0, 1, 2, ..., the points whose values all lie among the
first s + 1 of their sequences come before the others, and those of one box that are new in it come in lexicographic
order of their positions, the last binder turning fastest. A point where the body is undefined, or where `is_prime`
meets an integer too large to decide, is skipped. When no point decides, the claim gets no conclusion, and the reason
says how many points the search evaluated.

```python
pair = mf.logic.check_claim(mf.parse_claim("exists a, b in Z: a * b = 6 and a + b = -5"))
assert (pair.status, pair.method, pair.witness) == ("proved", "witness", (("a", -2), ("b", -3)))
circle = mf.logic.check_claim(mf.parse_claim("exists x, y in Q: x^2 + y^2 = 1 and x > 0 and y > 0"))
assert circle.witness == (("x", mf.Rational(3, 5)), ("y", mf.Rational(4, 5)))
euler = mf.logic.check_claim(mf.parse_claim("forall n in N: is_prime(n^2 + n + 41)"))
assert (euler.status, euler.method, euler.witness) == ("refuted", "counterexample", (("n", 40),))
```

### What gets no verdict

These claims are true, but they lie outside every method, so each of them gets no conclusion:

- an inequality in two or more variables over N, Z, Q or R: `forall x, y in R: x^2 + y^2 >= 2*x*y`;
- a quantifier over N, Z, Q or R inside the body, alternating quantifiers included, which the search does not
  evaluate either: `forall n in Z: exists m in Z: m > n` and `forall x in R: exists y in R: y > x`;
- a term that is no polynomial of the variable, such as a power with the variable in its exponent or an absolute
  value: `forall n in N: 2^n > n` and `forall x in R: abs(x) >= 0`;
- a remainder mixed into a comparison of polynomials: `forall n in Z: n % 2 + n >= n`;
- comparisons whose degrees add up to more than 64: `forall x in R: x^70 + 1 > 0`;
- a period that costs more points than the work left pays for: `forall n in Z: n % 1000000000 >= 0`.

The search evaluates the others and, among its small values, finds no deciding point, since none exists. The detail of
the reason says what was tried. A claim outside the classes is still refuted when the search meets a counterexample,
as x = y = 0 refutes the strict inequality:

```python
for text in ("forall x, y in R: x^2 + y^2 >= 2*x*y", "forall n in Z: exists m in Z: m > n",
             "forall x in R: exists y in R: y > x", "forall n in N: 2^n > n", "forall x in R: abs(x) >= 0",
             "forall n in Z: n % 2 + n >= n", "forall x in R: x^70 + 1 > 0", "forall n in Z: n % 1000000000 >= 0"):
    assert mf.operations.check_claim(mf.parse_claim(text)).outcome is mf.Outcome.NO_CONCLUSION

exponential = mf.operations.check_claim(mf.parse_claim("forall n in N: 2^n > n"))
assert exponential.deferred.reason.detail == (
    "integer_cells does not apply: 2^n > n is not a sign or periodic atom of polynomial terms in n; "
    "the search evaluated 2048 points of n in N, small values first, and none decides the claim")

strict = mf.logic.check_claim(mf.parse_claim("forall x, y in R: x^2 + y^2 > 2*x*y"))
assert (strict.status, strict.method, strict.witness) == ("refuted", "counterexample", (("x", 0), ("y", 0)))
```

## Count with bounded_search

`bounded_search(claim, limit=10)` takes a claim whose head block is not empty and ranges over integer ranges only;
any other claim is invalid input. It does not decide the quantifier: it evaluates the body at **every** point of
the head block and returns a `ClaimScan`:

- `points`: the number of points, the product of the sizes of the ranges;
- `holding` and `failing`: the points where the body is true and where it is false, which add up to `points`;
- `first_holding` and `first_failing`: the first `min(limit, holding)` and `min(limit, failing)` points of each kind,
  in lexicographic order, each written as a witness is.

`limit` is an integer from 0 through 100. The checker evaluates every point again with its own interpreter and
compares all six fields. A point where the body is undefined fails the whole scan as invalid input, and a claim
that `check_claim` leaves without a conclusion, for a binder over N, Z, Q or R inside the body or for a large
`is_prime`, gets no scan either.

```python
scan = mf.logic.bounded_search(mf.parse_claim("forall n in 1..20: is_prime(n) implies is_odd(n)"), 3)
assert (scan.points, scan.holding, scan.failing) == (20, 19, 1)
assert scan.first_holding == ((("n", 1),), (("n", 3),), (("n", 4),)) and scan.first_failing == ((("n", 2),),)
assert mf.render_text(scan) == ("20 points, 19 holding (first n = 1), 1 failing (first n = 2): "
                                "forall n in 1..20: is_prime(n) implies is_odd(n)")

pairs = mf.operations.bounded_search(mf.parse_claim("forall a, b in 1..100: gcd(a, b) = 1"), 0)
assert (pairs.value.points, pairs.value.holding) == (10000, 6087)
assert pairs.value.first_holding == () and mf.verify(pairs).verified

for text in ("2 + 2 = 4", "forall n in Z: n^2 >= 0", "forall n in 0..3: n/n = 1"):
    assert mf.operations.bounded_search(mf.parse_claim(text)).execution_status is mf.ExecutionStatus.INVALID_INPUT
inner = mf.operations.bounded_search(mf.parse_claim("forall n in 1..3: exists m in Z: m > n"))
assert inner.outcome is mf.Outcome.NO_CONCLUSION
```

The text of a scan reads as a sentence: the points, the holding points with the first of them, the failing points
with the first of them, and the claim as the engine read it. 2 is the only even prime, so the claim above fails at
n = 2 and holds at the 19 other points. Of the 10,000 pairs from 1 to 100, 6,087 are coprime. Under the default
limits, the 1,000,000 pairs from 1 to 1,000 scan too: 608,383 of them are coprime.

## Limits and the budget

Every operation runs under the `ComputationLimits` of its request, and claims are charged by one cost model, which
the producer and the checker share:

- One evaluation of a body costs `1 + (nodes - 1) // 16` units of work. `nodes` counts the nodes, variables and
  literals of the body, a quantifier inside it counting as one: a body of up to 16 nodes costs one unit per point.
  The points of the head block are charged in blocks of 4,096, before each block runs. A quantifier inside the body
  charges its whole range before its loop starts, even when the loop stops early.
- Operations on long integers cost more, charged before they run. A result longer than `max_integer_bits`, 65,536
  bits by default, fails with `resource_limit_exceeded`, and a power, factorial, binomial coefficient or product
  that would certainly be too long is refused before it is computed: `2^(10^9) > 0` fails at once.
- `is_prime(n)` costs 13 units per bit of `n` beyond the cost of its body, unless `n < 2` or one of the primes from
  2 to 41 divides `n`. It is decided below 3,317,044,064,679,887,385,961,981 only; at or above that bound the claim
  gets no conclusion.
- A method over N, Z, Q and R counts its points before it starts: the grid of `polynomial_identity`, the members of
  `real_cells`, and the breakpoints and gap integers of `integer_cells`. A method whose points, at one evaluation of
  the body each, cost more than the work left, or whose integers could grow longer than `max_integer_bits`, is not
  tried, and the next one is; otherwise all its points are charged before the first is evaluated. The search
  evaluates at most 2,048 points and stops once it has spent an eighth of the work left.

The default `max_work` of 2,000,000 units pays for evaluating a short body at up to about two million points, and
the check has a budget of its own with the same limits. A unit of a short body is about a microsecond, five times
the engine's usual unit: on the development machine, the scan of `forall n in 1..1000000: (n^2 + n) % 2 = 0` took
1.6 seconds, its check included.

When the work runs out, the operation fails with `resource_limit_exceeded`, and nothing that it evaluated so far is
a verdict or a count. `bounded_search` refuses at once when its points cost more than the work available.
`check_claim` decides a range too long to scan by `polynomial_identity` or `integer_cells` when its body is in their
class. Otherwise it tries the points in order until one decides the claim, so such a range can still give a witness
or a counterexample early, and it fails once the work is spent. Lower the limits with `limits=`:

```python
huge = mf.logic.check_claim(mf.parse_claim("forall n in 1..10^30: n > 0"))
assert (huge.status, huge.method) == ("proved", "integer_cells")
coprime = mf.operations.check_claim(mf.parse_claim("forall n in 1..10^30: gcd(n, n + 1) = 1"))
assert coprime.execution_status is mf.ExecutionStatus.ERROR and coprime.error.code == "resource_limit_exceeded"
early = mf.logic.check_claim(mf.parse_claim("exists n in 1..10^30: is_prime(n) and n > 100"))
assert (early.status, early.method, early.witness) == ("proved", "witness", (("n", 101),))

tight = mf.ComputationLimits(max_work=500)
small = mf.operations.bounded_search(mf.parse_claim("forall n in 1..1000: n^2 >= n"), 0, limits=tight)
assert small.error.code == "resource_limit_exceeded" and small.value is None
power = mf.operations.check_claim(mf.parse_claim("2^(10^9) > 0"))
assert power.error.code == "resource_limit_exceeded"
```

`gcd(n, n + 1) = 1` is true for every n, but `gcd` lies outside the class of `integer_cells`, so the claim is
evaluated in order until the work runs out.

## Check a claim through MCP

The MCP area tool `mathforge.logic` runs both operations. Its `claim` argument takes the claim text, or the
canonical envelope of a `Claim`, `mf.to_data(claim)`. The claim binds its own names, so `symbol_ids` does not apply
to it. A request:

```json
{
  "operation": "check_claim",
  "arguments": {"claim": "forall n in 0..40: is_prime(n^2 + n + 41)"}
}
```

The response is the wrapper of every computation tool (see the [MCP guide](mcp.md)): `result` is the verified
`Result` as a JSON v6 envelope, `handle` names it, and `text` shows the outcome, the verdict with its method and
witness, and the claim as the engine read it:

```text
completed / value [exact; complete]: refuted by counterexample n = 40: forall n in 0..40: is_prime(n^2 + n + 41)
```

```python
from mathforge.mcp.boundary import call_tool

reply = call_tool("mathforge.logic", {"operation": "check_claim",
                                      "arguments": {"claim": "forall n in 0..40: is_prime(n^2 + n + 41)"}})
assert not reply.is_error and reply.payload["error"] is None
assert reply.payload["text"] == ("completed / value [exact; complete]: refuted by counterexample n = 40: "
                                 "forall n in 0..40: is_prime(n^2 + n + 41)")
assert mf.from_data(reply.payload["result"]).value == verdict

scan_reply = call_tool("mathforge.logic", {"operation": "bounded_search",
                                           "arguments": {"claim": "forall a, b in 1..100: gcd(a, b) = 1", "limit": 2}})
assert mf.from_data(scan_reply.payload["result"]).value.holding == 6087
```

A claim without a conclusion is no error: the response has the outcome `no_conclusion` and the `Unevaluated` record
with its reason. Text that does not parse is the error `parse_syntax` at the field `arguments.claim`, with the
`start` and `end` of the offending text; a claim that reaches an undefined term is the error `invalid_input`, whose
message names the point and the term; and an exhausted budget is `resource_limit_exceeded`.

```python
unknown = call_tool("mathforge.logic", {"operation": "check_claim",
                                        "arguments": {"claim": "forall x, y in R: x^2 + y^2 >= 2*x*y"}})
assert not unknown.is_error
assert unknown.payload["text"].startswith("completed / no_conclusion [not_applicable; unknown]: Unevaluated(claim, ")

broken = call_tool("mathforge.logic", {"operation": "check_claim", "arguments": {"claim": "forall n in 1..3 n > 0"}})
error = broken.payload["error"]
assert broken.is_error and (error["code"], error["field"], error["start"], error["end"]) == (
    "parse_syntax", "arguments.claim", 17, 18)

undefined_reply = call_tool("mathforge.logic", {"operation": "check_claim",
                                                "arguments": {"claim": "forall n in 0..10: n/n = 1"}})
assert undefined_reply.payload["error"]["message"] == "undefined at n = 0: division by zero in n / n"
```
