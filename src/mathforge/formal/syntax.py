"""Lean 4 text of exact values: integers, rationals, expressions, polynomials, matrices, and the names that hold them.

A theorem is only as true as its statement, so every function here returns text that denotes exactly the value of
its argument, for every input it accepts, and raises for every input it cannot write so: NotExportable("out_of_scope")
for a node with no Lean form here (a square root, a negative or non-integer exponent, any unknown object),
NotExportable("too_large") for an integer literal of more than MAX_DIGITS digits, TypeError for a wrong Python type
(True and 1.0 are not exact integers), ValueError for an inconsistent argument.

The text is deterministic: it depends only on the structure of a value and on the Lean names given to its symbols,
never on the random uids that decide how MathForge stores the operands of a sum or a product, nor on the uids of
symbols that share a name, as long as the names come from lean_variable_names(lean_symbols(...)) over every value that
the statement writes. The rules (docs/v0.10/stage-1-lean.md, Task 3):

- Symbols. lean_symbols orders the free symbols by name. Symbols that share a name are told apart by structure, not
  by their uids: of all their orderings, it takes the one under which the texts of the values, written with the names
  lean_variable_names gives, are smallest. Two orderings with the same texts differ by a symmetry of the values, so they
  give the same text under any names. A value with more than MAX_ORDERINGS such orderings is out of scope.
- Names. A symbol keeps its own name when the name matches ``[a-z][a-z0-9_]{0,15}``, is not in KEYWORDS, is not
  reserved by the caller and was not given to an earlier symbol; otherwise the symbol at 1-based position k is named
  ``v<k>``, or ``v<k>_<j>`` with the least j >= 1 when ``v<k>`` is already taken.
- Order. lean_expr keeps the tree (nothing is expanded, cancelled or simplified) and orders only the operands of
  every Add and Mul. Nested products and nested sums are flattened (both operations are associative). In a product
  the numeric factors are folded into one coefficient that is written first, and the other factors follow in the
  order of their own texts. In a sum the terms are ordered by descending total degree (a number 0, a symbol 1,
  ``b ^ k`` k times the degree of b, a product the sum of its factors' degrees, a sum the largest of its terms'),
  then by the text of the term without its coefficient, then by the coefficient.
- Signs. The first term of a sum is written with its coefficient, so a negative one appears as a parenthesized
  numeral (``(-1) * x ^ 3``). Every later term is joined with `` + `` or, when its coefficient is negative, with
  `` - `` and the coefficient's absolute value. A coefficient 1 in front of a non-numeric factor is not written.
- Parentheses. Nonnegative integers and names stand bare; negative numbers and fractions are parenthesized
  (``(-7)``, ``(3 / 4)``); a sum inside a product, and a sum, a product or a power as the base of a power, are
  parenthesized. A unary minus occurs only inside a parenthesized numeric constant.

Lean reads these operators with its own precedences (Init/Notation.lean): ``+`` and ``-`` infixl 65, ``*`` and ``/``
infixl 70, ``^`` infixr 80 with a natural-number exponent. The text has no type of its own: Lean gives a numeral the
type of its context and, without one, ℕ, or ℤ when the text holds a negative literal; in both, ``/`` is integer
division, so ``(1 / 2)`` is 0 and ``(-7 / 2)`` is -4 (measured with Lean 4.36.0 and Mathlib: an unascribed statement
with a negative literal compiles in ℤ, it does not fail). A caller whose statement has no bound variable or typed term
on either side ascribes the type itself, a matrix included: ``(!![(3 / 5), (-1 / 5)] : Matrix (Fin 1) (Fin 2) ℚ)``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from fractions import Fraction
import hashlib
from itertools import groupby, permutations, product
from math import factorial, prod
import re
from typing import Any

from ..contracts import Eq
from ..matrices import Matrix
from ..model import Add, Mul, Pow, Rational, Symbol
from ..polynomial import Polynomial

REASONS = ("not_a_result", "no_request", "no_value", "not_verified", "unsupported_operation", "out_of_scope",
           "too_large")
MAX_DIGITS = 2000  # The most decimal digits of an integer literal; a longer one raises NotExportable("too_large").
MAX_ORDERINGS = 720  # The most orderings of same-named symbols that lean_symbols compares; more are out of scope.

# Every identifier-like token of Lean 4.36.0 with Mathlib v4.36.0 (Lean.Parser.getTokenTable after `import Mathlib`,
# measured on 2026-12-14): the tokenizer reads such a word as a keyword, never as a variable. It contains every word
# that the plan lists (at, in, fun, let, have, show, from, by, do, if, then, else, end, open, with, match, where,
# theorem, lemma, def, example, variable, import); e and π are the plan's own additions.
KEYWORDS = frozenset("""
GL PiType Prop Sort StateRefT Type abbrev add_aesop_rules add_decl_doc alias allow_unused_tactic assert_no_sorry
assert_not_exists assert_not_imported assumeInstancesCommuteDummy at attribute axiom bif binder_predicate break
builtin_cbv_simproc builtin_cbv_simproc_decl builtin_dsimproc builtin_dsimproc_decl builtin_grind_propagator
builtin_initialize builtin_simproc builtin_simproc_decl by by_elab calc catch cbv_eval cbv_simproc cbv_simproc_decl
class coinductive coinductive_fixpoint continue dbg_trace declare_aesop_rule_sets declare_bitwise_int_theorems
declare_bitwise_uint_theorems declare_command_config_elab declare_command_config_elab_legacy declare_config_elab
declare_config_elab_legacy declare_core_config_elab declare_decidable_int_quantifiers
declare_decidable_uint_quantifiers declare_eval_bin declare_eval_bin_bitwise declare_eval_bin_bool_pred
declare_int_theorems declare_simp_like_tactic declare_sint_simprocs declare_syntax_cat declare_term_config_elab
declare_uint_simprocs declare_uint_theorems decreasing_by def def_eval_config_item def_wanted deprecate
deprecated_module deprecated_syntax deriving distTriang do docs_to_verso dsimproc dsimproc_decl elab elab_rules
elab_stx_quot else end erase_aesop_rules eval_prec eval_prio example exists export extend_docs extends finally for
forall from from_lrat fun generalizing grind_annotated grind_pattern grind_propagator guard_min_heartbeats have
haveI haveI' hiding idbg if import in include include_str inductive inductive_fixpoint inferInstanceAs infix infixl
infixr init_grind_norm init_quot initialize initialize_simps_projections insert_to_additive_translation
insert_to_dual_translation instance instance_wanted irreducible_def kerodon leading_parser lemma let letI letI'
let_delayed let_expr let_fun let_impl_detail let_tmp library_note local logNamedError logNamedErrorAt
logNamedWarning logNamedWarningAt lrat_proof macro macro_rules match match_expr matches max_prec meta
mk_iff_of_inductive_prop mod_cast monotonicity_by mut mutual name_poly_vars name_power_vars namespace nat_lit
no_index nofun nomatch noncomputable nonrec norm_cast_add_elim nosimp notation notation3 omit opaque open over
partial partial_fixpoint postfix prefix private proof_wanted protected public recall recommended_spelling
register_builtin_option register_error_explanation register_grind_attr register_hint register_label_attr
register_linter_set register_option register_parser_alias register_simp_attr register_sym_dsimp register_sym_simp
register_tactic_tag renaming repeat return run_cmd run_elab run_meta says scoped seal section
set_library_suggestions set_option show show_panel_widgets show_term show_term_elab simproc simproc_decl sorry
stacks structure sudo suffices suppress_compilation syntax tactic_alt tactic_extension tactic_name tactic_tag
termination_by then theorem theorem_wanted throwError throwErrorAt throwNamedError throwNamedErrorAt to
to_additive_name_hint to_dual_for to_dual_insert_cast to_dual_insert_cast_fun to_dual_name_hint trailing_parser try
unif_hint universe unless unlock_limits unsafe unseal unset_option unsuppress_compilation until using variable
variables whatsnew where while with with_annotate_term with_weak_namespace without_expected_type
e π
""".split())

_NAME = re.compile(r"[a-z][a-z0-9_]{0,15}")  # A symbol name that is kept; fullmatch only, so no trailing newline.
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_']*")  # A caller's Lean name: "x", "v1", "h'".
_OPERATION = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_UNSAFE = ("--", "/-", "\n", "\r", '"')  # Inside a parenthesized name, these could end the term or open a comment.
_NUMBER, _ATOM, _POWER, _PRODUCT, _SUM = range(5)  # The kind of a rendered node decides its parentheses.


class NotExportable(Exception):
    """A value that cannot be written as a Lean statement; ``reason`` is one of REASONS."""

    def __init__(self, reason: str, detail: str = ""):
        if reason not in REASONS:
            raise ValueError(f"Unknown reason {reason!r}; expected one of {', '.join(REASONS)}")
        super().__init__(reason, detail)
        self.reason = reason
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.reason}: {self.detail}" if self.detail else self.reason


def _integer(value: Any) -> int:
    if type(value) is not int:
        raise TypeError(f"Expected an exact Python int, not {type(value).__name__}")
    return value


def _digits(value: int) -> str:
    """The decimal digits of a nonnegative integer that has at most MAX_DIGITS of them.

    The size is checked before str() runs, which would itself refuse integers above Python's digit limit.
    """
    if value.bit_length() > 3 * MAX_DIGITS and value >= 10 ** MAX_DIGITS:  # Below 8 ** MAX_DIGITS it always fits.
        raise NotExportable("too_large", f"an integer literal has more than {MAX_DIGITS} digits")
    return str(value)


def _ratio(numerator: int, denominator: int) -> str:
    if denominator == 1:
        return _digits(numerator) if numerator >= 0 else f"(-{_digits(-numerator)})"
    sign = "-" if numerator < 0 else ""
    return f"({sign}{_digits(abs(numerator))} / {_digits(denominator)})"


def _fraction_text(value: Fraction) -> str:
    return _ratio(value.numerator, value.denominator)


def lean_int(n: int) -> str:
    """An integer: 12 -> "12", -7 -> "(-7)"."""
    n = _integer(n)
    return _ratio(n, 1)


def lean_nat(n: int) -> str:
    """A natural number, such as an exponent; a negative n raises ValueError."""
    n = _integer(n)
    if n < 0:
        raise ValueError("A natural-number literal cannot be negative")
    return _digits(n)


def _number(value: Any) -> Fraction | None:
    """The value of an exact number, None for anything else; a bool or float raises TypeError."""
    if type(value) is int:
        return Fraction(value)
    if type(value) is Rational:
        numerator, denominator = value.numerator, value.denominator
        if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
            raise ValueError("A Rational needs integer parts and a positive denominator")
        return Fraction(numerator, denominator)
    if isinstance(value, (int, float)):
        raise TypeError(f"Expected an exact Python int or Rational, not {type(value).__name__}")
    return None


def lean_rat(q: Rational | int) -> str:
    """A rational: 3/4 -> "(3 / 4)", -3/4 -> "(-3 / 4)", 5 -> "5", -5 -> "(-5)"."""
    if type(q) is not int and type(q) is not Rational:
        raise TypeError(f"Expected an exact Python int or Rational, not {type(q).__name__}")
    return _fraction_text(_number(q))


def _out_of_scope(value: Any) -> NotExportable:
    return NotExportable("out_of_scope", f"{type(value).__name__} has no Lean form here")


def _exponent(node: Pow) -> int:
    exponent = node.exponent
    if type(exponent) is not int or exponent < 0:
        raise NotExportable("out_of_scope", "only nonnegative integer exponents are written")
    return exponent


def _enclosed(text: str) -> bool:
    """Whether the opening parenthesis of the text is closed by its last character and by no earlier one."""
    if len(text) < 2 or text[0] != "(" or text[-1] != ")":
        return False
    depth = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and index != len(text) - 1:
                return False
    return depth == 0


def _atom(text: Any, what: str) -> str:
    """A name that the text may use where a variable stands: an identifier or one parenthesized term."""
    if type(text) is not str:
        raise TypeError(f"{what} must be a str, not {type(text).__name__}")
    if _IDENTIFIER.fullmatch(text):
        if text in KEYWORDS:
            raise ValueError(f"{what} is a Lean keyword: {text!r}")
        return text
    if _enclosed(text) and not any(mark in text for mark in _UNSAFE):
        return text
    raise ValueError(f"{what} must be a Lean identifier or one parenthesized term: {text!r}")


def _flatten(node: Any, kind: type, field: str) -> Iterator[Any]:
    """The operands of a sum or a product, with nested sums or products of the same kind opened."""
    pending = [node]
    while pending:
        current = pending.pop()
        if type(current) is kind:
            pending.extend(reversed(getattr(current, field)))
        else:
            yield current


def _product(node: Mul, names: Mapping[str, str]) -> tuple[Fraction, str, int]:
    """A product as (coefficient, the text of its other factors in order, total degree)."""
    coefficient = Fraction(1)
    factors = []
    degree = 0
    for factor in _flatten(node, Mul, "factors"):
        value = _number(factor)
        if value is not None:
            coefficient *= value
            continue
        text, factor_degree, kind = _render(factor, names)
        degree += factor_degree
        factors.append((text, f"({text})" if kind == _SUM else text))
    factors.sort()
    return coefficient, " * ".join(shown for _, shown in factors), degree


def _term(coefficient: Fraction, rest: str, first: bool) -> str:
    """One term of a sum: its coefficient and the text of its other factors, with the sign rule applied."""
    if first:
        if not rest:
            return _fraction_text(coefficient)
        return rest if coefficient == 1 else f"{_fraction_text(coefficient)} * {rest}"
    magnitude = abs(coefficient)
    if not rest:
        body = _fraction_text(magnitude)
    else:
        body = rest if magnitude == 1 else f"{_fraction_text(magnitude)} * {rest}"
    return (" - " if coefficient < 0 else " + ") + body


def _summands(node: Add, names: Mapping[str, str]) -> list[tuple[int, str, Fraction]]:
    """The terms of a sum as (degree, text without the coefficient, coefficient)."""
    terms = []
    for term in _flatten(node, Add, "terms"):
        value = _number(term)
        if value is not None:
            terms.append((0, "", value))
        elif type(term) is Mul:
            coefficient, rest, degree = _product(term, names)
            terms.append((degree, rest, coefficient))
        else:
            text, degree, _ = _render(term, names)
            terms.append((degree, text, Fraction(1)))
    return terms


def _render(node: Any, names: Mapping[str, str]) -> tuple[str, int, int]:
    """(text, total degree, kind) of an expression node."""
    value = _number(node)
    if value is not None:
        return _fraction_text(value), 0, _NUMBER
    kind = type(node)
    if kind is Symbol:
        try:
            name = names[node.uid]
        except KeyError:
            raise ValueError(f"No Lean name for the symbol {node.name!r} ({node.uid})") from None
        return _atom(name, "The Lean name of a symbol"), 1, _ATOM
    if kind is Pow:
        exponent = _exponent(node)
        base, degree, base_kind = _render(node.base, names)
        if base_kind in (_POWER, _PRODUCT, _SUM):
            base = f"({base})"
        return f"{base} ^ {lean_nat(exponent)}", degree * exponent, _POWER
    if kind is Mul:
        coefficient, rest, degree = _product(node, names)
        return _term(coefficient, rest, True), degree, _PRODUCT
    if kind is Add:
        terms = sorted(_summands(node, names), key=lambda term: (-term[0], term[1], term[2]))
        text = "".join(_term(coefficient, rest, index == 0) for index, (_, rest, coefficient) in enumerate(terms))
        return text, max(degree for degree, _, _ in terms), _SUM
    raise _out_of_scope(node)


def lean_expr(expression: Any, names: Mapping[str, str]) -> str:
    """An expression of Rational, int, Symbol, Add, Mul and Pow (exponent an int >= 0).

    names maps the uid of every symbol in the expression to its Lean name: an identifier that is not in KEYWORDS, or
    one parenthesized term such as "(n : ℚ)".
    """
    return _render(expression, names)[0]


def lean_poly(polynomial: Polynomial, variable: str) -> str:
    """A polynomial in descending degree, written in the given variable (a name or one parenthesized term)."""
    if type(polynomial) is not Polynomial:
        raise TypeError(f"Expected a Polynomial, not {type(polynomial).__name__}")
    variable = _atom(variable, "The polynomial's variable")
    terms = []
    for index, coefficient in enumerate(polynomial.coefficients):
        value = _number(coefficient)
        if value is None:
            raise _out_of_scope(coefficient)
        if value:
            terms.append((index, value))
    if not terms:
        return "0"
    parts = []
    for position, (index, value) in enumerate(reversed(terms)):
        rest = "" if index == 0 else variable if index == 1 else f"{variable} ^ {lean_nat(index)}"
        parts.append(_term(value, rest, position == 0))
    return "".join(parts)


def lean_matrix(matrix: Matrix) -> str:
    """A rational matrix in Mathlib's row notation: "!![2, 1; 1, 3]"; an empty dimension is out of scope.

    The text has no element type: unascribed, Lean reads it over ℕ or, with a negative entry, over ℤ, where
    "(-1 / 5)" is -1. The caller ascribes it, as in "(!![(3 / 5), (-1 / 5)] : Matrix (Fin 1) (Fin 2) ℚ)".
    """
    if type(matrix) is not Matrix:
        raise TypeError(f"Expected a Matrix, not {type(matrix).__name__}")
    if matrix.nrows == 0 or matrix.ncols == 0:
        raise NotExportable("out_of_scope", "a matrix with no rows or no columns")
    if any(len(row) != matrix.ncols for row in matrix.rows):
        raise ValueError("Every row of a matrix must have ncols entries")
    return "!![" + "; ".join(", ".join(lean_rat(cell) for cell in row) for row in matrix.rows) + "]"


def _free(value: Any) -> Iterator[Symbol]:
    """The symbols that the Lean text of a value names; the same values as lean_expr and lean_poly are accepted."""
    pending = [value]
    while pending:
        current = pending.pop()
        if _number(current) is not None:
            continue
        kind = type(current)
        if kind is Symbol:
            yield current
        elif kind is Add:
            pending.extend(current.terms)
        elif kind is Mul:
            pending.extend(current.factors)
        elif kind is Pow:
            _exponent(current)
            pending.append(current.base)
        elif kind is Polynomial:
            values = [_number(coefficient) for coefficient in current.coefficients]
            if None in values:
                raise NotExportable("out_of_scope", "a polynomial coefficient is not an exact number")
            if any(values[1:]):
                yield current.variable
        elif kind is Eq:
            pending.extend((current.rhs, current.lhs))
        else:
            raise _out_of_scope(current)


def _texts(value: Any, names: Mapping[str, str], texts: list[str]) -> None:
    """Appends the texts that name symbols in a value that _free accepted, written with the given names."""
    if _number(value) is not None:
        return
    kind = type(value)
    if kind is Eq:
        _texts(value.lhs, names, texts)
        _texts(value.rhs, names, texts)
    elif kind is Polynomial:
        variable = names.get(value.variable.uid)
        if variable is not None:  # Otherwise the polynomial is a constant, whose text names no symbol.
            texts.append(lean_poly(value, variable))
    else:
        texts.append(_render(value, names)[0])


def _order_by_structure(expressions: Sequence[Any], groups: Sequence[tuple[Symbol, ...]]) -> tuple[Symbol, ...]:
    """The symbols of the groups (each one name, in uid order) in the ordering whose texts are smallest.

    The texts are written with the names that lean_variable_names gives each candidate ordering. Orderings with equal
    texts differ only by a symmetry of the values, so the first of them in uid order is as good as any other.
    """
    if prod(factorial(len(group)) for group in groups) > MAX_ORDERINGS:
        raise NotExportable("out_of_scope", f"more than {MAX_ORDERINGS} orderings of symbols that share a name")
    best_texts: list[str] | None = None
    best: tuple[Symbol, ...] = ()
    for choice in product(*(permutations(group) for group in groups)):
        candidate = tuple(item for group in choice for item in group)
        names = lean_variable_names(candidate)
        texts: list[str] = []
        try:
            for expression in expressions:
                _texts(expression, names, texts)
        except NotExportable:  # A literal is too large: no text of these values exists, so no ordering shows.
            return tuple(item for group in groups for item in group)
        if best_texts is None or texts < best_texts:
            best_texts, best = texts, candidate
    return best


def lean_symbols(*expressions: Any) -> tuple[Symbol, ...]:
    """The free symbols of expressions, polynomials and equations, without repeats, ordered by name.

    Symbols that share a name are ordered by structure, never by their random uids: of their orderings, the one under
    which the texts of the given values, written with lean_variable_names' names, are smallest (see the module notes).
    So pass every value whose text the statement writes. More than MAX_ORDERINGS such orderings raise
    NotExportable("out_of_scope").
    A polynomial contributes its variable when its degree is at least 1, as only then does its text name it.
    Two different symbols with one uid raise ValueError: Lean names are keyed by uid, so they would share a name.
    """
    found: dict[str, Symbol] = {}
    for expression in expressions:
        for item in _free(expression):
            known = found.setdefault(item.uid, item)
            if known != item:
                raise ValueError(f"The symbols {known.name!r} and {item.name!r} share the uid {item.uid}")
    ordered = sorted(found.values(), key=lambda item: (item.name, item.uid))
    groups = [tuple(group) for _, group in groupby(ordered, key=lambda item: item.name)]
    if len(groups) == len(ordered):
        return tuple(ordered)
    return _order_by_structure(expressions, groups)


def lean_variable_names(symbols: Sequence[Symbol], reserved: Collection[str] = ()) -> dict[str, str]:
    """Symbol.uid -> a distinct Lean name; reserved holds the names that the caller's own proof text uses."""
    if isinstance(reserved, str):
        raise TypeError("reserved must be a collection of names, not one str")
    used = set()
    for name in reserved:
        if type(name) is not str:
            raise TypeError(f"A reserved name must be a str, not {type(name).__name__}")
        used.add(name)
    names: dict[str, str] = {}
    seen: dict[str, Symbol] = {}
    for position, item in enumerate(symbols, 1):
        if type(item) is not Symbol:
            raise TypeError(f"Expected a Symbol, not {type(item).__name__}")
        known = seen.get(item.uid)
        if known is not None:  # A repeated symbol keeps its first name.
            if known != item:
                raise ValueError(f"The symbols {known.name!r} and {item.name!r} share the uid {item.uid}")
            continue
        seen[item.uid] = item
        name = item.name
        if not _NAME.fullmatch(name) or name in KEYWORDS or name in used:
            name = f"v{position}"
            suffix = 0
            while name in used:
                suffix += 1
                name = f"v{position}_{suffix}"
        used.add(name)
        names[item.uid] = name
    return names


def lean_name(operation: str, statement: str) -> str:
    """"mf_<operation>_" and the first ten hexadecimal digits of the SHA-256 of the statement's UTF-8 bytes."""
    if type(operation) is not str or type(statement) is not str:
        raise TypeError("lean_name takes an operation name and a statement, both str")
    if not _OPERATION.fullmatch(operation):
        raise ValueError(f"An operation name must be an ASCII identifier: {operation!r}")
    digest = hashlib.sha256(statement.encode("utf-8")).hexdigest()
    return f"mf_{operation}_{digest[:10]}"
