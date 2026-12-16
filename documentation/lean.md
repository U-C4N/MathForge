# Check results with Lean

MathForge computes with its own engine, and an independent checker confirms every answer. The Lean bridge, the
package `mathforge.formal` (new in v0.10), adds a formal check on top: it writes a verified result as Lean 4
theorems, and Lean 4 with the Mathlib library compiles them and reports which theorems it proved. Lean only checks
what MathForge exports; it never computes an answer. A Lean proof adds to `mf.verify`; it does not replace it.

Three functions do the work:

- `to_lean(result)` verifies a result again and writes it as a `LeanDocument` of theorems.
- `check_lean(source)` compiles a Lean source with the installed Lean, after a security scan, and audits the axioms
  of its theorems.
- `prove(result)` does both.

The bridge is optional. `import mathforge` does not load it, it adds no Python dependency, and Lean is a separate
installation. Without Lean, documents are still written, but nothing is ever called proved: a compile reports the
status `unavailable`. Every example on this page runs with or without Lean.

## Install Lean

The bridge uses Lean 4.36.0 and Mathlib v4.36.0: the workspace pins the Lean release, and Mathlib and its
dependencies at exact commits. It needs elan, Lean's toolchain manager, which provides `lake`, and git. Then two
commands install and check everything else:

```sh
python -m mathforge.formal setup
python -m mathforge.formal doctor
```

`setup` first prints where everything goes and how large it is. It then writes the three files that pin Lean and
Mathlib, `lakefile.toml`, `lean-toolchain` and `lake-manifest.json`, into the workspace directory, runs
`lake exe cache get` there, which downloads Mathlib, its dependencies and its prebuilt files, and checks that the
prebuilt `Mathlib.olean` exists. When `lake` is elan's, elan installs the pinned Lean release the first time it runs
in the workspace, if that release is not installed yet. `setup` never installs elan and changes neither PATH nor any
other setting:

- When `lake` is not on PATH, in `$ELAN_HOME/bin` or in `~/.elan/bin`, it prints the command of elan's official
  installer for your platform and exits with status 1. Run `setup` again afterwards.
- When git is not on PATH, it looks in the directories where git is usually installed and adds the one it finds to
  the PATH of the `lake` process only.
- When the workspace already holds one of the three files with other contents, it exits with status 1 and changes
  nothing; `--force` overwrites those files. `--workspace PATH` installs elsewhere.

The installation measured about 10.5 GB on the first machine that ran it:

| Part | Where | Size |
| --- | --- | --- |
| elan with the Lean 4.36.0 toolchain | `~/.elan` (`%USERPROFILE%\.elan` on Windows), or `$ELAN_HOME` | about 3.21 GB |
| The workspace: Mathlib, its dependencies and its prebuilt files | `%LOCALAPPDATA%\mathforge\lean` on Windows, `$XDG_CACHE_HOME/mathforge/lean` or `~/.cache/mathforge/lean` elsewhere | about 6.83 GB |
| Mathlib's download cache | `~/.cache/mathlib`, or `$MATHLIB_CACHE_DIR` or `$XDG_CACHE_HOME/mathlib` | about 0.43 GB |

The environment variable `MATHFORGE_LEAN_WORKSPACE` names another workspace directory for every command and
function of the bridge. To remove the installation, delete the workspace and the download cache, and run
`elan self uninstall`, which removes elan and its toolchains.

`doctor` prints one line per check, each ending in `ok` or `missing`: `lake`, the Lean toolchain against the pinned
release, the workspace's pins, Mathlib's checkout and prebuilt files, and a trial compile of a one-line theorem. It
exits with status 0 only when every line is `ok`; otherwise it suggests running `setup`. To read the Lean version
it runs the pinned toolchain's own `lean`, never elan's proxy, which would download a missing toolchain. The trial
compile runs `lake`, so `doctor` runs it only when the four lines before it are `ok`. Otherwise its line names the
checks to repair first, as in `trial compile: skipped until lean and mathlib are ok ... missing`, and `doctor`
downloads nothing. A healthy installation looks like this:

```text
lake: C:\Users\you\.elan\bin\lake.EXE ... ok
lean: Lean 4.36.0, pinned 4.36.0 ... ok
workspace: C:\Users\you\AppData\Local\mathforge\lean ... ok
mathlib: v4.36.0 (fc4f59e577feb1a4956671bc04ac18aaaf8cd842) with prebuilt files ... ok
trial compile: proved in 19.0 s ... ok
```

The trial compile may take up to `--timeout` seconds, 300 by default. In Python, `find_toolchain()` returns the
`Toolchain` that compiles, with its `workspace`, `command` and a `description` such as
`"Lean 4.36.0, Mathlib v4.36.0"`, or `None` when the installation is missing or incomplete. It never raises for a
missing installation, and what it finds is kept for the rest of the process:

```python
from mathforge.formal import find_toolchain

toolchain = find_toolchain()
assert toolchain is None or toolchain.description.startswith("Lean ")
```

## Export a result

`to_lean(result)` takes a `Result` of an operation that has an exporter (see
[the table](#exportable-operations)). It verifies the result again with `mf.verify`, then writes its theorems:

```python
import mathforge as mf
from mathforge.formal import NotExportable, to_lean

result = mf.operations.integer_gcd(12, 18)
document = to_lean(result)
assert document.operation == "integer_gcd" and document.imports == ("Mathlib",)
theorem, = document.theorems
assert theorem.statement == " : Int.gcd 12 18 = 6"
assert theorem.proves == "gcd(12, 18) = 6" and theorem.not_proved == ()
assert theorem.name.startswith("mf_integer_gcd_") and len(theorem.name) == len("mf_integer_gcd_") + 10
print(document.source())
```

`document.source()` is the Lean file. It imports Mathlib, gives each theorem a doc comment and its proof, and ends
with one `#print axioms` line per theorem:

```lean
import Mathlib

/-- MathForge integer_gcd. Proves: gcd(12, 18) = 6. -/
theorem mf_integer_gcd_2e896e01d7 : Int.gcd 12 18 = 6 := by
  norm_num

#print axioms mf_integer_gcd_2e896e01d7
```

A `LeanDocument` has the `operation`, the `imports` and the `theorems`; most operations write one theorem, and
`poly_xgcd` and `poly_gcd` write up to three. Each `LeanTheorem` has:

- `name`: `mf_<operation>_` and the first ten hexadecimal digits of the SHA-256 of the statement, so the same
  statement always has the same name.
- `statement`: the text between the name and `:=`. It is built from the request's own arguments and the value,
  never from a recomputation. Integers live in ℤ; counts, primes and modular powers in ℕ; fractions, matrices and
  polynomial identities in ℚ; and solution sets in ℝ. A term that Lean would otherwise read in ℕ carries an explicit
  type, as in `((3 : ℤ) * 5) % 7 = 1`.
- `proof`: `by` and the tactic script.
- `proves`: the one English sentence that the theorem states.
- `not_proved`: what the MathForge result claims beyond the theorem, possibly nothing (see
  [Read what was proved](#read-what-was-proved)). The doc comment repeats it after "Not proved:".

`to_lean` refuses anything else with `NotExportable`, whose `reason` is one of seven codes and whose `detail` says
more:

| Reason | When |
| --- | --- |
| `not_a_result` | The argument is no `Result` |
| `no_request` | The `Result` names no operation request |
| `no_value` | The `Result` has no value, as a failed or deferred one |
| `unsupported_operation` | No exporter states the result's operation; `exportable_operations()` lists those that have one |
| `not_verified` | `mf.verify` does not verify the result, so it states nothing to prove |
| `out_of_scope` | The operation's statement does not cover this input or value |
| `too_large` | An input or the document is beyond a fixed limit of the export |

```python
refusals = {}
for refused in (mf.operations.mean((1, 2)), mf.operations.mod_inverse(5, 1), mf.operations.factorial(900)):
    try:
        to_lean(refused)
    except NotExportable as error:
        refusals[refused.request.operation] = error.reason
assert refusals == {"mean": "unsupported_operation", "mod_inverse": "out_of_scope", "factorial": "too_large"}
```

The inverse of 5 modulo 1 is 0, and 0 is not 1 modulo 1, so no statement of the table holds there; 900! has more
than the 2000 digits that a number of a statement may have. `to_lean(result, verify=False)` skips the new
verification, for a result that you have just verified yourself. `export_value(operation, arguments, value,
evidence)` writes the document of a value without any check of the value, for tests that a wrong value gives a
statement that Lean refuses. `combined_source(documents)` joins several documents into one source, with each import
once and without the `#print` lines, so that one compile, and one import of Mathlib, checks them all:

```python
from mathforge.formal import combined_source

documents = [to_lean(mf.operations.binomial(10, 3)), to_lean(mf.operations.factorial(10))]
source = combined_source(documents)
assert source.count("import Mathlib") == 1 and "#print" not in source
assert "Nat.choose 10 3 = 120" in source and "Nat.factorial 10 = 3628800" in source
```

## Compile

`prove(result, *, workspace=None, timeout=120.0)` exports a result with `to_lean`, verifying it, compiles the
document with `check_lean` and returns both:

```python
from mathforge.formal import prove

document, report = prove(mf.operations.integer_gcd(12, 18))
assert report.status in ("ok", "unavailable")
assert report.proved == (report.status == "ok")
if report.proved:
    audit = report.theorem(document.theorems[0].name)
    assert audit.proved and set(audit.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
else:
    assert report.reason == "no_toolchain" and report.theorems == () and report.seconds is None
```

`check_lean(source, *, workspace=None, timeout=120.0, memory_mb=8192, command=None)` compiles any Lean source of at
most 262,144 bytes of UTF-8 and returns a `LeanReport`. `memory_mb` is the memory limit that Lean receives, in
megabytes, and `command` is for tests ([below](#test-without-lean)). As in `prove`, every argument after the first
is keyword-only:

```python
import inspect

from mathforge.formal import check_lean

def shown(function):
    """The signature as this page writes it: without the type annotations."""
    parameters = inspect.signature(function).parameters.values()
    return function.__name__ + str(inspect.Signature([p.replace(annotation=p.empty) for p in parameters]))

assert shown(prove) == "prove(result, *, workspace=None, timeout=120.0)"
assert shown(check_lean) == "check_lean(source, *, workspace=None, timeout=120.0, memory_mb=8192, command=None)"
```

`check_lean` never raises for a bad source, a missing installation, a time-out or unreadable compiler output. These
sources import nothing, so each compiles in about a second; the import of Mathlib, which every exported document
makes, took 18 to 50 seconds alone on the machine where it was measured, depending on its load:

```python
report = check_lean("theorem two : 2 + 2 = 4 := rfl\n\ntheorem gap : 2 + 2 = 5 := sorry\n")
assert not report.proved and report.status in ("ok", "unavailable")
if report.status == "ok":
    assert report.reason == "sorry"
    assert [(audit.name, audit.proved) for audit in report.theorems] == [("gap", False), ("two", True)]
    warning = report.messages[0]
    assert (warning.severity, warning.line, warning.text) == ("warning", 3, "declaration uses `sorry`")

rejected = check_lean("#eval 1")
assert (rejected.status, rejected.reason, rejected.seconds) == ("rejected", "unsafe_source:#eval", None)
assert rejected.theorems == ()

cut = check_lean("theorem whole : True := trivial\n\n/- a comment that never ends\n")
assert not cut.proved and cut.status in ("error", "unavailable") and cut.theorems == ()
if cut.status == "error":
    assert cut.reason == "compile_error" and cut.messages[0].text == "unterminated comment"
```

A report has these fields:

- `status`: `ok` (Lean compiled the file without an error), `error` (it did not), `rejected` (the source was refused
  before Lean started), `unavailable` (no Lean installation was found) or `timeout`.
- `proved`: the verdict on the whole file; see [what "proved" means](#what-proved-means).
- `reason`: empty when proved, otherwise the first of the reasons below that applies.
- `messages`: what Lean reported, errors first, then warnings, then information, at most 100. A text longer than
  4,000 characters is cut after its first 4,000, and ` […]` marks the cut. A `LeanMessage` has `severity`, `line`
  (from 1) and `column` (from 0, in characters), both in the submitted source, `end_line`, `end_column` and `text`.
  Texts name the workspace, the source file and the toolchain as `<workspace>`, `<source>` and `<toolchain>`.
- `theorems`: one `TheoremAudit` per theorem of the file, sorted by name, with its `axioms` and whether they are all
  standard (`proved`). A theorem whose proof failed depends on `sorryAx`, and one that Lean's kernel refused is
  missing from the list; either way it is not proved. `report.theorem(name)` finds an entry, or returns `None`. The
  list comes from the audit lines that `check_lean` appends to the source, so it is empty when they did not run:
  when nothing was compiled, after a time-out, and after a compile that stopped before the end of the file, as the
  unclosed comment of `cut` above makes Lean do, although `whole` has a proof.
- `seconds`: the compile's wall time, `None` when nothing was compiled.
- `toolchain`: the versions used, such as `"Lean 4.36.0, Mathlib v4.36.0"`, with the pinned ones added when the
  workspace differs from them; empty when no toolchain was used.

| Reason | Status | When |
| --- | --- | --- |
| `source_too_large` | `rejected` | The source has more than 262,144 bytes of UTF-8 |
| `unsafe_source:<token>` | `rejected` | The security scan found `<token>` (see [the security boundary](#the-security-boundary)), or the text has a character without a UTF-8 form |
| `no_toolchain` | `unavailable` | No Lean installation was found, or the source could not be written to the workspace or the compiler could not start |
| `timeout` | `timeout` | The compile did not finish within `timeout` seconds |
| `compile_error` | `error` | Lean reported an error, exited with another status than 0, or wrote output that is no Lean message or more than 8 MiB of output |
| `axiom_audit_failed` | `ok` | Lean's list of the file's theorems and axioms did not arrive complete |
| `no_theorem` | `ok` | The file defines no theorem |
| `sorry` | `ok` | A theorem uses `sorry` |
| `nonstandard_axiom:<name>` | `ok` | A theorem depends on another axiom, such as one that the file declares or one that `native_decide` adds, or the file declares an axiom |

A compile writes the source to a file of its own under `.mathforge-check` in the workspace and runs Lean there
directly, with your user's rights. The file is removed afterwards, also after an error, a time-out or an interrupt.
At `timeout` the compiler and every process it started are stopped. Lean's usual limit of 100 errors is lifted, so
that a file with many errors still gets the verdict on each of its theorems. If the Python process itself is killed
during a compile, Lean may run on until it finishes, and its source file stays behind until a compile a day later
removes it.

The first compile of a process asks `lake` once where the toolchain is, with `lake env` in the workspace; `prove`,
`check FILE` (below) and the MCP tools compile through `check_lean`, so this holds for them too. When that `lake` is
elan's and the pinned Lean release is not installed, elan downloads and installs the release at that moment, as it
does for `setup`. Run `doctor` first to see whether anything is missing: it downloads nothing.

From a shell, `check FILE` compiles a Lean file with `check_lean` and prints the report as JSON. Its exit status is
0 when the file is proved, 1 when it is not (also when Lean is unavailable) and 2 for a usage error or a file that
cannot be read as UTF-8:

```sh
python -m mathforge.formal check theorem.lean --timeout 300
```

### Test without Lean

`command` replaces the installed Lean, so that a test can control what the compiler says. `check_lean` scans and
writes the source as usual, appends the source file's path to the command and runs it in `workspace`, by default
the bridge's workspace, without `memory_mb`; the report's `toolchain` is `custom command`. Its output is read as
Lean's `--json` messages, one per line. This fake compiler prints one message of 5,000 characters, which the report cuts:

```python
import json
import sys
import tempfile

message = json.dumps({"severity": "warning", "pos": {"line": 1, "column": 0}, "data": "x" * 5000})
with tempfile.TemporaryDirectory() as workspace:
    faked = check_lean("theorem t : True := trivial", workspace=workspace,
                       command=[sys.executable, "-c", f"print({message!r})"])
assert (faked.toolchain, faked.status, faked.proved) == ("custom command", "ok", False)
assert faked.reason == "axiom_audit_failed"
text = faked.messages[0].text
assert len(text) == 4004 and text == "x" * 4000 + " […]"
```

No message is an error, so the status is `ok`; but the fake compiler does not print the audit lines, so the report
is not proved, with the reason `axiom_audit_failed`.

## Read what was proved

A proved document proves its statements, and only them. Each theorem says in `proves` what it states and lists in
`not_proved` what the MathForge result claims beyond it. A factorization shows why that matters:

```python
import dataclasses

x = mf.symbol("x")
polynomial = mf.Polynomial.from_expression(x**4 - 1, x)
result = mf.operations.factor(polynomial)
theorem, = to_lean(result).theorems
assert theorem.statement == " (x : ℚ) : x ^ 4 - 1 = 1 * (x - 1) * (x + 1) * (x ^ 2 + 1)"
assert theorem.not_proved == ("irreducibility of the factors",)

from mathforge.formal import export_value

coarse = mf.PolynomialFactorization(mf.Rational(1), (
    mf.PolynomialFactor(mf.Polynomial.from_expression(x**2 - 1, x), 1),
    mf.PolynomialFactor(mf.Polynomial.from_expression(x**2 + 1, x), 1)))
other, = export_value("factor", dict(result.request.arguments), coarse, ()).theorems
assert other.statement == " (x : ℚ) : x ^ 4 - 1 = 1 * (x ^ 2 - 1) * (x ^ 2 + 1)"
incomplete = dataclasses.replace(result, value=coarse)
assert not mf.verify(incomplete).verified
try:
    to_lean(incomplete)
except NotExportable as error:
    assert error.reason == "not_verified"
else:
    raise AssertionError("an unverified result was exported")
```

Lean proves that the product of the factors is the polynomial. The same identity holds for the incomplete
factorization `(x ^ 2 - 1) * (x ^ 2 + 1)`, and Lean proves that statement as well. What tells the two apart is the
irreducibility of the factors, which the theorem does not state: MathForge's own checker verifies it from the
irreducibility certificates in the result's evidence, so `mf.verify` refuses the incomplete factorization and
`to_lean` refuses to export it. A claim listed in `not_proved` is therefore checked by `mf.verify`, not by Lean.

Other operations leave out the minimality of an answer (`discrete_log`, `pell_fundamental`), the completeness of a
list or family (`sqrt_mod`, `linear_diophantine`), a count (`two_squares`) or a normalization (`poly_gcd`). The
table below lists every item; the items of a theorem name its own numbers:

```python
theorem, = to_lean(mf.operations.discrete_log(3, 13, 17)).theorems
assert theorem.statement == " : 3 ^ 4 % 17 = 13 % 17"
assert theorem.not_proved == ("minimality of the exponent 4", "the order 16 of 3 modulo 17")
```

## Exportable operations

The exporters cover 41 operations in six areas. Each table gives the statement of an operation's theorem, written
with the request's values (`a`, `b`, …) and the result's value, what that theorem does not prove, and the inputs it
covers; outside them, `to_lean` refuses with `out_of_scope` for a shape the statement does not cover and with
`too_large` beyond a limit. In every area an integer of a statement has at most 2000 digits and a document at most
262,144 bytes. The limits were measured with Lean 4.36.0 and Mathlib v4.36.0, keeping each theorem within about 20
seconds of Lean's time. A value that states nothing to prove, such as an empty set of square roots, an equation
without integer solution or a system without solution, is `out_of_scope`.

### Number theory

| Operation | Statement | Not proved | Scope and limits |
| --- | --- | --- | --- |
| `integer_gcd` | `Int.gcd a b = g` | — | — |
| `integer_lcm` | `Int.lcm a b = l` | — | — |
| `integer_xgcd` | `Int.gcd a b = g ∧ (a : ℤ) * s + b * t = g` | — | — |
| `mod_inverse` | `((a : ℤ) * v) % m = 1 ∧ (0 : ℤ) ≤ v ∧ (v : ℤ) < m` | — | modulus at least 2 |
| `powmod` | `b ^ e % m = r`, in ℕ | — | base and exponent at least 0, modulus at least 1 |
| `crt` | `(r : ℤ) % mᵢ = aᵢ % mᵢ` for each congruence, `∧ (0 : ℤ) ≤ r ∧ (r : ℤ) < M` | that M is the least common multiple of the moduli; uniqueness of r modulo M | at most 128 congruences, moduli at least 1 |
| `integer_nth_root` | `(r : ℤ) ^ k ≤ n ∧ (n : ℤ) < (r + 1) ^ k` | — | n at least 0, k at least 1, k times the bits of r + 1 at most 20,000 |
| `linear_diophantine` | `(a : ℤ) * x + b * y = c ∧ ∀ t : ℤ, a * (x + dx * t) + b * (y + dy * t) = c` | that every integer solution has this form | — |
| `jacobi_symbol` | `jacobiSym a n = v` | — | n odd and positive |
| `legendre_symbol` | `jacobiSym a p = v` | that p is prime, which makes the Jacobi symbol the Legendre symbol | p odd and positive |
| `two_squares` | `(a : ℤ) ^ 2 + b ^ 2 = n` | the number of representations | — |
| `pell_fundamental` | `(x : ℤ) ^ 2 - d * y ^ 2 = 1 ∧ (0 : ℤ) < x ∧ (0 : ℤ) < y` | that no smaller positive solution exists | d at least 2 and no perfect square |
| `sqrt_mod` | `(rᵢ : ℤ) ^ 2 % p = a % p` for each root, `∧ (0 : ℤ) ≤ r₁ ∧ (r₁ : ℤ) < r₂ ∧ (r₂ : ℤ) < p` (with one root, `∧ (0 : ℤ) ≤ r₁ ∧ (r₁ : ℤ) < p`) | that a has no other square root in [0, p) | one or two roots |
| `discrete_log` | `g ^ e % p = h % p`, in ℕ | that e is the least such exponent; the order of g modulo p | base and target at least 0, modulus at least 1 |
| `totient` | `Nat.totient n = t` | — | n at least 1; at most 32 distinct prime factors, each below 2^20 |
| `divisors` | `Nat.divisors n = {d₁, …, dₖ}` | — | n at least 1; the divisors strictly increasing, at most 240 of them; at most 32 distinct prime factors, each below 2^20; the number of divisors times the largest exponent plus one at most 20,000 |

### Primes

| Operation | Statement | Not proved | Scope and limits |
| --- | --- | --- | --- |
| `is_prime` | `Nat.Prime n` when the value is true, `¬ Nat.Prime n` when it is false | — | n at least 0; a prime of at most 550 digits, and from 2^20 on one whose Lucas certificate the engine builds within its default limits |
| `factor_integer` | `(n : ℤ) = s * (p₁ ^ e₁ * … * pₖ ^ eₖ) ∧ Nat.Prime p₁ ∧ … ∧ Nat.Prime pₖ`, with the sign s | — | n other than 0; at most 120 distinct prime factors, each as for `is_prime` |
| `next_prime` | `Nat.Prime p ∧ (n : ℕ) < p ∧ ∀ m : ℕ, n < m → m < p → ¬ Nat.Prime m` | — | n at least 0; at most 1571 integers between n and p |
| `prev_prime` | `Nat.Prime p ∧ (p : ℕ) < n ∧ ∀ m : ℕ, p < m → m < n → ¬ Nat.Prime m` | — | at most 1571 integers between p and n |

Below 2^20 `norm_num` proves a prime; from there on Mathlib's `primality` tactic checks a Lucas certificate that
MathForge builds with its own `factor_integer` and `primitive_root` and tests before writing it.

### Counting

| Operation | Statement | Not proved | Scope and limits |
| --- | --- | --- | --- |
| `binomial` | `Nat.choose n k = v` | — | min(k, n − k) at most 3325, and a value of at most 2000 digits |
| `factorial` | `Nat.factorial n = v` | — | n at most 807 |
| `fibonacci` | `Nat.fib n = v` | — | n at most 9571 |
| `permutations_count` | `Nat.descFactorial n k = v` | — | k at most 807, and a value of at most 2000 digits |
| `catalan` | `catalan n = v` | — | n at most 3331 |
| `derangements` | `numDerangements n = v` | — | n at most 808 |

The limits on the arguments keep the value within 2000 digits; they are checked on the arguments alone.

### Polynomials and equations

| Operation | Statement | Not proved | Scope and limits |
| --- | --- | --- | --- |
| `expand` | `(x : ℚ) : expression = value` | — | degree at most 60; at most 500 monomials before anything cancels; an expansion work of at most 130,000 (below) |
| `expand_multivariate` | `(x y … : ℚ) : expression = value` | — | total degree at most 40; at most 120 terms; an expansion work of at most 130,000 (below) |
| `factor` | `(x : ℚ) : f = c * g₁ * g₂ ^ m₂ * …` | that the factors are irreducible | degree at most 60 |
| `poly_divmod` | `(x : ℚ) : f = g * q + r` | that the degree of the remainder is less than the degree of the divisor | a nonzero divisor; degree at most 60 |
| `poly_xgcd` | three theorems in `(x : ℚ)`: `s * f + t * g = d`, `f = d * f₁` and `g = d * g₁`, with the cofactors f₁ and g₁ | that d is a greatest common divisor, which the three identities imply; that d is monic, or, for f = g = 0, that s and t are 0 | degree at most 60 |
| `poly_gcd` | the three theorems of `poly_xgcd`, with s and t from the result's certificate | that d is a greatest common divisor, which the three identities imply; that d is monic | degree at most 60 |
| `real_roots` | `(x : ℝ) : p = 0 ↔ x = r₁ ∨ … ∨ x = rₖ` | the multiplicities of the roots | rational roots that, with their multiplicities, account for the whole degree; degree at most 40 |
| `solve` | `(x : ℝ) : lhs = rhs ↔ x = r₁ ∨ … ∨ x = rₖ`, or `(x : ℝ) : lhs ≠ rhs` for an equation of degree two without a real solution | — | a polynomial equation in one real unknown and no other symbol, whose rational roots account for its whole degree; degree at most 40 |

Every statement of this area writes at most 110 powers, and the numbers of an identity have at most 60,000 digits
together (55,000 for the roots of `real_roots` and `solve`). Irrational roots, inequalities, interval sets, square
roots and negative powers are out of scope. A symbol is renamed `v1`, `v2`, … when its name is a Lean keyword or a
name that a proof or the security scan uses.

The expansion work of `expand` and `expand_multivariate` measures the work of Lean's `ring` on the expression: each
term of the expression is expanded on its own, and the digits of the coefficients of all these expansions together
are multiplied by the number of terms that expand to more than one monomial, or by 1 when none does. A sum of 30
cubes `(x + k·10^40)^3` is within the other limits, with degree 3 and 120 monomials, but its expansion work is 7497
digits times 30, so `to_lean` refuses it with `too_large`:

```python
from mathforge.formal.exporters import algebra

cubes = [(x + mf.Rational(k * 10**40)) ** 3 for k in range(1, 31)]
wide = mf.operations.expand(sum(cubes[1:], cubes[0]), x)
assert mf.verify(wide).verified
try:
    to_lean(wide)
except NotExportable as error:
    assert error.reason == "too_large" and "7497 times 30 is above the limit 130000" in error.detail
else:
    raise AssertionError("the expansion work was not bounded")
assert (algebra.MAX_POWERS, algebra.MAX_IDENTITY_DIGITS, algebra.MAX_ROOT_DIGITS) == (110, 60_000, 55_000)
assert algebra.MAX_EXPANSION_WORK == 130_000
```

### Linear algebra

| Operation | Statement | Not proved | Scope and limits |
| --- | --- | --- | --- |
| `det` | `Matrix.det (A : Matrix (Fin n) (Fin n) ℚ) = d` | — | n at most 24 |
| `inverse` | `A * B = 1 ∧ B * A = 1` | — | n at most 16 |
| `matrix_power` | `A ^ k = B` | — | n at most 6, k at most 3000, n³ times k at most 24,000, and k times the bits of a bound on the entries of A at most 13,288 |
| `trace` | `Matrix.trace A = t` | — | n at most 64 |
| `solve_system` | `(x y … : ℚ) : (e₁ ∧ … ∧ eₘ) ↔ (x = a ∧ y = b ∧ …)` | — | a unique solution; at most 12 unknowns and 24 equations |

Every matrix is written with the type `Matrix (Fin r) (Fin c) ℚ`. `solve_system` writes the equations as the request
gives them, as equations or as the rows of a `LinearSystem`.

### Sums

| Operation | Statement | Not proved | Scope and limits |
| --- | --- | --- | --- |
| `sum_polynomial` | `(n : ℕ) : ∑ i ∈ Finset.Icc 1 n, p(i) = S(n)`, in ℚ | — | p of degree at most 30 |
| `geometric_sum` | `∑ i ∈ Finset.range k, (a : ℚ) * r ^ i = v` | — | k at most 1,000,000; for a ratio r other than 0, 1 and −1, k times the bits of the numerator or the denominator of r at most 13,288 |

The tables are checked against the installed package: the block below lists the same operations, area by area, and
fails when an exporter is added or removed. `mathforge.formal.exportable_operations()` returns the sorted names, and
each exporter module's `EXPORTERS` maps its operations to their exporters:

```python
from mathforge.formal import exportable_operations
from mathforge.formal.exporters import algebra, discrete, linalg, ntheory, primes, series

listed = {
    ntheory: ("integer_gcd", "integer_lcm", "integer_xgcd", "mod_inverse", "powmod", "crt", "integer_nth_root",
              "linear_diophantine", "jacobi_symbol", "legendre_symbol", "two_squares", "pell_fundamental",
              "sqrt_mod", "discrete_log", "totient", "divisors"),
    primes: ("is_prime", "factor_integer", "next_prime", "prev_prime"),
    discrete: ("binomial", "factorial", "fibonacci", "permutations_count", "catalan", "derangements"),
    algebra: ("expand", "expand_multivariate", "factor", "poly_divmod", "poly_xgcd", "poly_gcd", "real_roots",
              "solve"),
    linalg: ("det", "inverse", "matrix_power", "trace", "solve_system"),
    series: ("sum_polynomial", "geometric_sum"),
}
for module, operations in listed.items():
    assert sorted(module.EXPORTERS) == sorted(operations), module.__name__
assert sorted(sum(listed.values(), ())) == list(exportable_operations())
assert len(exportable_operations()) == 41
```

From a checkout, `python tools/check_lean.py` exports every test case of every exporter, compiles one source per
area with the installed Lean and prints one row per operation; it exits with status 0 only when Lean proves every
theorem. `--list` prints the operations and their cases without compiling.

## The security boundary

MathForge's own documents are safe to compile. Their text is written by the exporters from numbers and from the
request's objects; the only text that comes from the caller is the names of symbols, and an exporter renames a
symbol whose name is a Lean keyword or a word that the scan below rejects. `to_lean` refuses a document that does
not pass the scan, so `prove` and `mathforge.lean_export` compile only text that MathForge wrote.

A Lean source written by someone else is another matter. Lean runs code while it compiles, by design: commands
such as `#eval` and `run_cmd`, macros, new syntax, elaborators and attributes that register code all run inside the
compiler, with your user's rights. Compiling a Lean source written by someone else therefore gives that source a
chance to run code on your machine. Before Lean starts, `check_lean` scans the source and rejects, with the status
`rejected` and the reason `unsafe_source:<token>`, every construct that it knows to run code:

- `#` commands other than `#check`, `#print`, `#synth` and `#reduce`, such as `#eval`;
- syntax and macro definitions: `syntax`, `macro`, `macro_rules`, `notation`, `infix` and their kin, `elab` and
  `elab_rules`;
- meta programming: `run_cmd`, `run_tac` and their kin, `initialize`, `extern`, `implemented_by`, any name that
  contains `unsafe`, simprocs, Lean's own namespaces such as `Lean`, `Elab` and `Meta`, effect monads such as `IO`
  and `MetaM`, and the Mathlib structures that carry code, such as the extensions of `norm_num`;
- attributes outside a list of known ones, such as `simp`, `ext` and `instance`;
- options outside a list of known ones, such as `maxHeartbeats`, `maxRecDepth` and the `pp.` and `trace.` options;
  `set_option debug.skipKernelTC true`, which would turn off the kernel's check, is rejected with the rest;
- imports from outside `Mathlib`, `Batteries`, `Aesop`, `Std` and `Init`.

The scan reads every keyword wherever it stands, in comments and strings too, so it may reject a harmless source,
but it never has to understand one. It is not a sandbox: Lean and Mathlib offer more ways to run code than any list
can name, and a way that the scan does not know would run. That is why the MCP tool `mathforge.lean_check`, which
compiles a source that the client wrote, is disabled unless the server's environment sets
`MATHFORGE_LEAN_SOURCES=1`, while `mathforge.lean_export` with `check`, which compiles only MathForge's own
documents, stays enabled. `check_lean` and `python -m mathforge.formal check` are not gated, since calling them on a
file is your own deliberate act; compile a source written by someone else only where its author may run code on
your machine.

### What "proved" means

A report is proved only when all of these hold:

- Lean compiled the file without an error;
- no theorem uses `sorry`;
- the file defines at least one theorem, and every theorem of the file, the internal ones that the report does not
  list included, depends only on the standard axioms `propext`, `Classical.choice` and `Quot.sound`;
- the file declares no axiom of its own.

Anything else is not proved, and every doubt resolves to "not proved". The audit trusts neither the scan nor the
source: theorem names are never read from the source, since `check_lean` appends lines that make Lean itself list
every theorem of the file with its axioms, marked with a fresh random token on every call. A proof that the scan
lets through but that rests on another axiom is not proved; `native_decide`, for one, adds an axiom of its own.

"Proved" does not mean that a statement says what its author intended: Lean checks the theorem as it is written.
For MathForge's documents, `proves` says what each statement means and `not_proved` what it leaves out; for a
source written by someone else, read its statements.

## Use the MCP tools

The [MCP server](mcp.md) offers the bridge as two tools, the last two of its list:

- `mathforge.lean_export` takes a result, as the handle of an earlier response or as its whole Result document, and
  returns its `lean` document: `source`, `operation`, `imports`, and each theorem's `name`, `proves` and
  `not_proved`. With `check: true` it also compiles the document and returns the `report`, with the fields
  described above. It is always enabled.
- `mathforge.lean_check` compiles a Lean source that the client wrote and returns its `report`. It is disabled unless
  the server's environment sets `MATHFORGE_LEAN_SOURCES=1`; otherwise it returns the error `disabled` with the reason
  `lean_sources_disabled`, without scanning or compiling anything.

For example, these arguments of `mathforge.lean_export` export the result of an earlier call by the `handle` of its
response and have Lean check it, within at most 300 seconds:

```json
{"result": "mf:sha256:<64 hexadecimal digits>", "check": true, "timeout_seconds": 300}
```

A result that cannot be exported is the error `not_exportable` with the `NotExportable` reason above. The
[MCP guide](mcp.md#check-results-with-lean) describes both tools in full, with runnable examples, the client
configuration that sets `MATHFORGE_LEAN_SOURCES` and how a long compile is handled.
