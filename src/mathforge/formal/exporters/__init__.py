"""Exporters: one function per operation that writes a MathForge value as Lean theorems, and the helpers they use.

Each area of export.AREAS has a module here (ntheory, primes, discrete, algebra, linalg, series) with a dict
EXPORTERS from operation name to exporter; export.to_lean finds the exporter through result.request.operation, the
name of the function in mathforge.operations. An area task writes only its own module and its own case module
(tests/v10/cases_<area>.py); everything shared is here, in export.py, document.py, syntax.py and
tests/v10/formal_cases.py, and does not change.

The exporter
------------
    def integer_gcd(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]

- arguments is a fresh dict of the request's arguments by parameter name: dict(result.request.arguments), such as
  {"a": 12, "b": 18}. The keys are the operation's parameter names (a, b, modulus, n, k, congruences, expression,
  variable, f, g, problem, for_, system_or_equations, A, M, polynomial, first, ratio, count, ...).
- value is result.value: an int, a bool, a Rational, an expression, a Polynomial, a record such as CRTResult or
  PolynomialFactorization (docs/v0.10/lean-notes.md, "MathForge nesneleri", lists the types).
- evidence is the certificate, result.steps[0].outputs[1], when the Result has exactly one step with two outputs,
  and () otherwise (solve has three steps and no certificate).
- It returns a tuple of LeanTheorem (a list is accepted), one or more; to_lean puts them in one LeanDocument that
  imports Mathlib. Returning no theorem means NotExportable("out_of_scope").

    from . import Exporter, lean_int, lean_nat, tactic, theorem

    def integer_gcd(arguments, value, evidence):
        a, b = arguments["a"], arguments["b"]
        statement = f" : Int.gcd {lean_int(a)} {lean_int(b)} = {lean_nat(value)}"
        return (theorem("integer_gcd", statement, tactic("norm_num"), f"gcd({a}, {b}) = {value}"),)

    EXPORTERS: dict[str, Exporter] = {"integer_gcd": integer_gcd}

The contract (docs/v0.10/stage-1-lean.md, "Dışa aktarıcı sözleşmesi")
---------------------------------------------------------------------
1. The statement is built from arguments and value only, with the functions of mathforge.formal.syntax (re-exported
   below); it follows the plan's table for the operation and is not changed to make a proof compile (a proof may be
   changed). An input shape the table does not cover raises NotExportable("out_of_scope"); an input above a limit
   that the module names as a constant raises NotExportable("too_large"). A TypeError or ValueError that escapes is
   a bug, and the shared tests report it.
2. The exporter never re-verifies the value: to_lean does that before, and Lean after. The one exception is an
   identity that the proof needs and the exporter derives itself (a factored form, say): check it with exact
   arithmetic and raise NotExportable("out_of_scope") when it does not hold.
3. The statement must change with the value. export_value (no check of the value) is called with wrong values by the
   shared tests and by the compile test, where the wrong statement must not be proved.
4. Types: integers over ℤ (subtraction in ℕ truncates at zero); ℕ only for statements without subtraction whose
   magnitudes are all nonnegative (Nat.Prime, Nat.choose, Nat.factorial, Nat.fib, modular powers). Anything with a
   fraction is over ℚ or ℝ. Lean gives an unascribed numeral the type ℕ, or ℤ when the text has a negative literal,
   and "/" is then integer division: when neither side of an equation has a bound variable or a typed term, ascribe
   the left side, as in "((1 / 2) + (1 / 3) : ℚ) = (5 / 6)" or "(!![2, 1; 1, 3] : Matrix (Fin 2) (Fin 2) ℚ)".
5. Symbols: symbols = lean_symbols(<every value the statement writes>), then names = lean_variable_names(symbols,
   reserved=<the names your proof and binders use, such as "h", "h'", "i", "n">); lean_expr(e, names) and
   lean_poly(p, names[variable.uid]) write the values. The text then depends neither on the symbols' random uids nor
   on the order in which MathForge stores operands. Use the lean_variable_names of this module: it also renames a
   symbol whose own name the runner's security scan would reject ("oracle", "extern", "delab", "add", "config"), so
   the caller's names never make a document fail the scan. Never write text in the order of a set (or of anything
   filled from one): the order of a set of strings or symbols changes with PYTHONHASHSEED, and the shared tests
   export every case under several seeds.
6. Names: theorem(operation, statement, ...) names the theorem lean_name(operation, statement); export_value refuses
   any other name.
7. proves and not_proved are English, one line each, without the final period, and without words that the runner's
   security scan rejects, because the scan reads comments too: "prefix", "notation", "syntax", "macro", "elab",
   "initialize", "extern", "unsafe", "IO", "#eval", "Lean.<name>" and the rest of runner.scan_source. Write them from
   numbers and from Lean text that the functions below return (lean_int, lean_expr with the names of rule 5), never
   from str() or repr() of a MathForge value or from a symbol's own name: those come from the caller, who may name a
   symbol "a-/b", "#eval" or "oracle". A source that the scan rejects is refused with NotExportable("out_of_scope")
   naming the token, and the shared tests report every case refused so. not_proved lists what the MathForge result
   claims and the theorem does not say (the plan's "Kanıtlanmayan" column).

Formats that document.py checks when a LeanTheorem is made (ValueError otherwise): a statement starts with a space, is
one line and has no comment mark (" : Int.gcd 12 18 = 6", " (x : ℚ) : x ^ 2 = x * x"); a proof is "by" followed by
lines indented by two spaces, which tactic() writes; neither holds "/-", "-/", a string quote or a name quote ("«",
"»"); no tabs anywhere.

Helpers (defined or re-exported here)
-------------------------------------
    theorem(operation: str, statement: str, proof: str, proves: str, not_proved: Sequence[str] = ()) -> LeanTheorem
    tactic(*steps: str) -> str            # tactic("norm_num") == "by\n  norm_num"; a step may span lines
    binders(names: Sequence[str], lean_type: str) -> str   # binders(["x", "y"], "ℚ") == "(x y : ℚ)"
    LeanTheorem(name, statement, proof, proves, not_proved=())   # mathforge.formal.document
    NotExportable(reason, detail="")      # reasons "out_of_scope" and "too_large" are the exporter's
    MAX_DIGITS                            # the longest integer literal, 2000 digits (more is too_large)
    lean_int(n: int) -> str               # 12 -> "12", -7 -> "(-7)"
    lean_nat(n: int) -> str               # n >= 0, else ValueError
    lean_rat(q: Rational | int) -> str    # "(3 / 4)", "(-3 / 4)", "5", "(-5)"
    lean_expr(expression, names: Mapping[str, str]) -> str
    lean_poly(polynomial: Polynomial, variable: str) -> str   # descending degree
    lean_matrix(matrix: Matrix) -> str    # "!![2, 1; 1, 3]", without an element type
    lean_symbols(*values) -> tuple[Symbol, ...]
    lean_variable_names(symbols, reserved=()) -> dict[str, str]   # Symbol.uid -> Lean name; defined here (rule 5)
    lean_name(operation: str, statement: str) -> str   # "mf_<operation>_<10 hex digits of SHA-256>"
    Exporter                              # Callable[[Mapping[str, Any], Any, Any], tuple[LeanTheorem, ...]]

Cases and tests
---------------
tests/v10/cases_<area>.py holds the area's CASES, GOLDEN and WRONG; tests/v10/formal_cases.py describes the format.
From the repository root (Git Bash: export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1):

    python -m unittest tests.v10.test_formal_cases -v
    MATHFORGE_LEAN_TESTS=1 MATHFORGE_LEAN_AREAS=<area> python -m unittest tests.v10.test_formal_compile -v

(PowerShell: $env:PYTHONPATH = 'src'; $env:MATHFORGE_LEAN_TESTS = '1'; $env:MATHFORGE_LEAN_AREAS = '<area>'; then
python -m unittest tests.v10.test_formal_compile -v.) The compile test compiles all of the area's case documents in
one source, where every theorem must be proved, and the wrong-value documents in another, where every operation needs
a theorem that is not proved; its failures name the case, the theorem and Lean's messages for it.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import functools
import re

from ...model import Symbol
from .. import syntax
from ..document import LeanTheorem
from ..export import Exporter
from ..runner import scan_source
from ..syntax import (
    KEYWORDS,
    MAX_DIGITS,
    NotExportable,
    lean_expr,
    lean_int,
    lean_matrix,
    lean_name,
    lean_nat,
    lean_poly,
    lean_rat,
    lean_symbols,
)

__all__ = ["Exporter", "LeanTheorem", "MAX_DIGITS", "NotExportable", "binders", "lean_expr", "lean_int", "lean_matrix",
           "lean_name", "lean_nat", "lean_poly", "lean_rat", "lean_symbols", "lean_variable_names", "tactic", "theorem"]

_BINDER = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_PAIRS = {")": "(", "]": "[", "}": "{"}
# Where a variable's name stands in a statement: a binder, after "(", alone, before ":=" in a source that uses
# linarith, and before "[". The scan judges some names only by what stands around them ("(add", "config :=" with
# linarith, "xattribute ["), so a name is kept only when it passes in every one of these places.
_NAME_PROBES = ("theorem t ({0} : ℚ) : ({0}) = {0} := by\n  linarith", "example : f {0} [{0}] := rfl")


@functools.lru_cache(maxsize=4096)
def _scan_rejects(name: str) -> bool:
    return any(scan_source(probe.format(name)) is not None for probe in _NAME_PROBES)


def lean_variable_names(symbols: Sequence[Symbol], reserved: Collection[str] = ()) -> dict[str, str]:
    """syntax.lean_variable_names, except that a symbol whose own name the runner's security scan would reject in a
    statement ("oracle", "extern", "delab", "add", "config") is renamed as a keyword is: v<k>, or v<k>_<j>."""
    if isinstance(reserved, str):
        raise TypeError("reserved must be a collection of names, not one str")
    symbols, reserved = tuple(symbols), tuple(reserved)
    rejected = sorted({item.name for item in symbols if type(item) is Symbol and _scan_rejects(item.name)})
    return syntax.lean_variable_names(symbols, (*reserved, *rejected))



def theorem(operation: str, statement: str, proof: str, proves: str, not_proved: Sequence[str] = ()) -> LeanTheorem:
    """A LeanTheorem named lean_name(operation, statement)."""
    if isinstance(not_proved, str):
        raise TypeError("not_proved is a sequence of items, not one str")
    return LeanTheorem(name=lean_name(operation, statement), statement=statement, proof=proof, proves=proves,
                       not_proved=tuple(not_proved))


def tactic(*steps: str) -> str:
    """"by" and the steps of a tactic proof, one per line, each line indented by two spaces.

    A step may span several lines; its further lines keep their own indentation on top of the two spaces, so a
    nested block is written as "· intro t\\n  ring". Blank lines, tabs and carriage returns raise ValueError.
    """
    if not steps:
        raise ValueError("A tactic proof needs at least one step")
    lines = []
    for step in steps:
        if type(step) is not str:
            raise TypeError(f"A tactic step must be a str, not {type(step).__name__}")
        if "\t" in step or "\r" in step:
            raise ValueError(f"A tactic step must not contain a tab or a carriage return: {step!r}")
        for line in step.split("\n"):
            if not line.strip():
                raise ValueError(f"A tactic step must not contain a blank line: {step!r}")
            lines.append("  " + line)
    return "by\n" + "\n".join(lines)


def binders(names: Sequence[str], lean_type: str) -> str:
    """Distinct variable names bound to one type: binders(["x", "y"], "ℚ") == "(x y : ℚ)"."""
    if isinstance(names, str) or not isinstance(names, Sequence):
        raise TypeError("names is a sequence of names, not one str")
    if not names:
        raise ValueError("binders needs at least one name")
    for name in names:
        if type(name) is not str:
            raise TypeError(f"A name must be a str, not {type(name).__name__}")
        if not _BINDER.fullmatch(name) or name in KEYWORDS:
            raise ValueError(f"A binder is a Lean identifier that is not a keyword: {name!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"A name is bound twice: {list(names)!r}")
    if type(lean_type) is not str:
        raise TypeError(f"lean_type must be a str, not {type(lean_type).__name__}")
    if not lean_type.strip() or lean_type != lean_type.strip() or any(mark in lean_type for mark in
                                                                       ("\n", "\r", "\t", "--", "/-", "-/")):
        raise ValueError(f"A type is one line without comment marks or surrounding spaces: {lean_type!r}")
    depth: list[str] = []
    for character in lean_type:
        if character in "([{":
            depth.append(character)
        elif character in _PAIRS:
            if not depth or depth.pop() != _PAIRS[character]:
                raise ValueError(f"The brackets of a type do not match: {lean_type!r}")
    if depth:
        raise ValueError(f"The brackets of a type do not match: {lean_type!r}")
    return f"({' '.join(names)} : {lean_type})"
