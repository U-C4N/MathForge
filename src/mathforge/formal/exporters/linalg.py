"""Exporters of the linear algebra operations (v0.10, Lean bridge).

Filled by Task 8 of docs/v0.10/stage-1-lean.md: det, inverse, matrix_power, trace and solve_system. EXPORTERS maps
an operation name to its exporter; mathforge.formal.exporters describes the contract and the helpers, and
tests/v10/cases_linalg.py holds the cases.

Each operation becomes one theorem. A matrix is written with lean_matrix and ascribed, so that every entry is read in
ℚ (unascribed, Lean reads "!![(3 / 5)]" over ℕ, where 3 / 5 is 0); M stands for Matrix (Fin n) (Fin n) ℚ:

    det(A)                      Matrix.det (A : M) = d
    inverse(A)                  (A : M) * (B : M) = 1 ∧ (B : M) * (A : M) = 1
    matrix_power(M, k)          (M : M) ^ k = (B : M)              (k = 0 gives the identity)
    trace(A)                    Matrix.trace (A : M) = t
    solve_system(problem)       (x y … : ℚ) : (e₁ ∧ … ∧ eₘ) ↔ (x = a ∧ y = b ∧ …)

solve_system is exported only for a unique solution (value.basis == ()); its equations are written as the caller gave
them: an Eq through lean_expr on both sides (a side pair without any unknown gets the ascription "(… : ℚ)"), a row of
a LinearSystem as a linear form in the system's order of the unknowns ("2 * x - y = 5": a zero coefficient is left
out, a coefficient 1 is not written, a row of zeros is "(0 : ℚ)"). The unknowns are bound in the order of the
LinearSystem or of for_, and the solution is listed in that order. Every theorem says all that the value claims, so
not_proved is empty.

Proofs (docs/v0.10/notes/linalg.md has the measurements): det is norm_num with Mathlib's norm_det simproc (an echelon
certificate over a field; eval_det alone leaves a goal -(a / b) = -a / b for a negative fractional determinant).
inverse, matrix_power and trace are decided by the kernel (decide +kernel), which evaluates the products, the power
by repeated multiplication and the diagonal sum with arbitrary-precision arithmetic; it was faster than norm_matmul
and than norm_num with Fin.sum_univ_succ at every size measured, and simp with pow_succ stops at the recursion limit
near k = 300. solve_system proves the forward direction one unknown at a time with linear_combination, whose
coefficients are a row of a left inverse of the coefficient matrix that the exporter computes with exact arithmetic
(so the hypotheses combine to "x = a" exactly when a is the solution), and the backward direction by substituting the
solution (rintro with rfl) and norm_num.

Limits. Each is the largest size measured with the real compiler under the load of five parallel compiles, at a
proof time near or below 20 s per theorem with 30-digit or fractional entries. matrix_power is bounded by the work of
the repeated multiplication (rows ** 3 * k) and, so that no proof is asked to compute an enormous power, by an a-priori
bound on the size of the entries of M ** k taken from the arguments alone: a wrong value handed to export_value never
makes the kernel compute more than a true one could need.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ...contracts import Eq
from ...matrices import AffineSolutionSet, LinearSystem, Matrix
from ...model import Add, Mul, Pow, Rational, Symbol
from . import (MAX_DIGITS, Exporter, LeanTheorem, NotExportable, binders, lean_expr, lean_matrix, lean_nat, lean_rat,
               lean_symbols, lean_variable_names, tactic, theorem)

DET_MAX_ROWS = 24              # 24 x 24 with 30-digit entries: about 7 s
INVERSE_MAX_ROWS = 16          # 16 x 16: about 6 s; 12 x 12 with fractions: about 3 s
TRACE_MAX_ROWS = 64            # 64 x 64, the largest matrix of MathForge's default limits (4096 entries): about 4 s
POWER_MAX_ROWS = 6
POWER_MAX_EXPONENT = 3000      # 2 x 2 ** 3000: about 12 s, with maxRecDepth raised (the default stops near 3000)
POWER_MAX_WORK = 24_000        # rows ** 3 * k: 6 x 6 ** 111, 3 x 3 ** 888 and 2 x 2 ** 3000 took about 12 to 15 s
POWER_DEEP_EXPONENT = 1000     # above this exponent the proof raises maxRecDepth (2000 passed without, 3000 did not)
POWER_RECURSION_DEPTH = 100_000
MAX_VALUE_BITS = (10 ** MAX_DIGITS).bit_length()
POWER_MAX_BITS = 2 * MAX_VALUE_BITS   # k * (bits of an entry bound of M): more cannot give entries of MAX_DIGITS digits
SYSTEM_MAX_UNKNOWNS = 12       # 12 unknowns with 30-digit coefficients: about 6 s
SYSTEM_MAX_EQUATIONS = 24      # 24 equations in 12 unknowns with 30-digit coefficients: about 10 s

_DET_PROOF = "norm_num [norm_det]"
_KERNEL_PROOF = "decide +kernel"
_BINDERS = ("i", "n")          # the binder names of this area's statements, reserved for every caller's symbol
_MAX_EXPANDED_DEGREE = 8       # an equation is expanded to read its coefficients; past this degree it is not linear
_SHOWN_CHARS = 200             # proves repeats a matrix up to this length; a longer one is named by its size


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


def _text(number: Fraction) -> str:
    """lean_rat of a Fraction."""
    if number.denominator == 1:
        return lean_rat(number.numerator)
    return lean_rat(Rational(number.numerator, number.denominator))


def _matrix(value: Any, what: str) -> Matrix:
    """A nonempty Matrix whose entries are exact rationals."""
    if type(value) is not Matrix or not value.rows or value.ncols <= 0:
        raise NotExportable("out_of_scope", f"{what} is not a nonempty rational matrix")
    for row in value.rows:
        if len(row) != value.ncols or any(_fraction(cell) is None for cell in row):
            raise NotExportable("out_of_scope", f"{what} is not a nonempty rational matrix")
    return value


def _square(value: Any, what: str, limit: int) -> int:
    """The size n of an n x n Matrix of exact rationals; above the limit, too_large."""
    matrix = _matrix(value, what)
    size = len(matrix.rows)
    if size != matrix.ncols:
        raise NotExportable("out_of_scope", f"{what} is not a square matrix")
    if size > limit:
        raise NotExportable("too_large", f"{what} has {size} rows; at most {limit} are exported")
    return size


def _typed(matrix: Matrix) -> str:
    """A matrix literal ascribed to Matrix (Fin r) (Fin c) ℚ."""
    return f"({lean_matrix(matrix)} : Matrix (Fin {len(matrix.rows)}) (Fin {matrix.ncols}) ℚ)"


def _shown(matrix: Matrix, where: str) -> str:
    """A matrix in proves: "the 2 x 2 matrix !![2, 1; 1, 3]", or for a long one "the 24 x 24 matrix of the left
    side", so that the doc comment does not double the size of the document."""
    text = lean_matrix(matrix)
    shape = f"the {len(matrix.rows)} x {matrix.ncols} matrix"
    return f"{shape} {text}" if len(text) <= _SHOWN_CHARS else f"{shape} {where}"


def _same_size(value: Any, size: int, what: str, limit: int) -> None:
    if _square(value, what, limit) != size:
        raise NotExportable("out_of_scope", f"{what} does not have the size of the argument")


def det(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    matrix = arguments.get("A")
    _square(matrix, "A", DET_MAX_ROWS)
    _number(value, "The determinant")
    statement = f" : Matrix.det {_typed(matrix)} = {lean_rat(value)}"
    proves = f"the determinant of {_shown(matrix, 'of the statement')} is {lean_rat(value)}"
    return (theorem("det", statement, tactic(_DET_PROOF), proves),)


def inverse(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    matrix = arguments.get("A")
    size = _square(matrix, "A", INVERSE_MAX_ROWS)
    _same_size(value, size, "The inverse", INVERSE_MAX_ROWS)
    left, right = _typed(matrix), _typed(value)
    statement = f" : {left} * {right} = 1 ∧ {right} * {left} = 1"
    proves = f"{_shown(value, 'written second')} is the inverse of {_shown(matrix, 'written first')} on both sides"
    return (theorem("inverse", statement, tactic(_KERNEL_PROOF), proves),)


def _entry_bits(matrix: Matrix) -> int:
    """Bits of a bound on the growth of the entries of a power: M = Z / D with Z integral, and every entry of M ** k
    is an integer of at most k * bits(n * max |Z|) bits over D ** k."""
    cells = [_fraction(cell) for row in matrix.rows for cell in row]
    denominator = 1
    for cell in cells:
        denominator = denominator * cell.denominator // _gcd(denominator, cell.denominator)
    largest = max(abs(cell * denominator) for cell in cells)
    return (len(matrix.rows) * int(largest)).bit_length() + denominator.bit_length()


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def matrix_power(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    matrix, exponent = arguments.get("M"), arguments.get("k")
    if type(exponent) is not int or exponent < 0:
        raise NotExportable("out_of_scope", "only a nonnegative integer exponent has a power")
    size = _square(matrix, "M", POWER_MAX_ROWS)
    if exponent > POWER_MAX_EXPONENT:
        raise NotExportable("too_large", f"the exponent {exponent} is above {POWER_MAX_EXPONENT}")
    if size ** 3 * exponent > POWER_MAX_WORK:
        raise NotExportable("too_large", f"a {size} x {size} matrix to the power {exponent} is more work than "
                                         f"{POWER_MAX_WORK} (rows ** 3 * k)")
    if exponent * _entry_bits(matrix) > POWER_MAX_BITS:
        raise NotExportable("too_large", f"the entries of the power may have more than {MAX_DIGITS} digits")
    _same_size(value, size, "The power", POWER_MAX_ROWS)
    statement = f" : {_typed(matrix)} ^ {lean_nat(exponent)} = {_typed(value)}"
    proves = f"{_shown(matrix, 'on the left')} to the power {exponent} is {_shown(value, 'on the right')}"
    proof = _KERNEL_PROOF
    if exponent > POWER_DEEP_EXPONENT:
        proof = f"set_option maxRecDepth {POWER_RECURSION_DEPTH} in {_KERNEL_PROOF}"
    return (theorem("matrix_power", statement, tactic(proof), proves),)


def trace(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    matrix = arguments.get("A")
    _square(matrix, "A", TRACE_MAX_ROWS)
    _number(value, "The trace")
    statement = f" : Matrix.trace {_typed(matrix)} = {lean_rat(value)}"
    proves = f"the trace of {_shown(matrix, 'of the statement')} is {lean_rat(value)}"
    return (theorem("trace", statement, tactic(_KERNEL_PROOF), proves),)


# --- solve_system --------------------------------------------------------------------------------------------------


def _symbols(values: Any, what: str) -> tuple[Symbol, ...]:
    """A tuple or list of distinct symbols."""
    if type(values) not in (tuple, list) or not values or any(type(item) is not Symbol for item in values):
        raise NotExportable("out_of_scope", f"{what} is not a sequence of symbols")
    if len({item.uid for item in values}) != len(values):
        raise NotExportable("out_of_scope", f"{what} names a symbol twice")
    return tuple(values)


def _times(first: dict[tuple[int, ...], Fraction],
           second: dict[tuple[int, ...], Fraction]) -> dict[tuple[int, ...], Fraction]:
    product: dict[tuple[int, ...], Fraction] = {}
    for one, a in first.items():
        for two, b in second.items():
            monomial = tuple(sorted(one + two))
            if len(monomial) > _MAX_EXPANDED_DEGREE:
                raise NotExportable("out_of_scope", "an equation of the system is not linear")
            product[monomial] = product.get(monomial, Fraction(0)) + a * b
    return {monomial: c for monomial, c in product.items() if c}


def _expand(node: Any, positions: Mapping[str, int]) -> dict[tuple[int, ...], Fraction]:
    """An expression as a polynomial in the unknowns: a monomial is the sorted tuple of the positions of its factors."""
    number = _fraction(node)
    if number is not None:
        return {(): number} if number else {}
    kind = type(node)
    if kind is Symbol:
        position = positions.get(node.uid)
        if position is None:
            raise NotExportable("out_of_scope", "an equation holds a symbol that is not an unknown")
        return {(position,): Fraction(1)}
    if kind is Add:
        total: dict[tuple[int, ...], Fraction] = {}
        for term in node.terms:
            for monomial, c in _expand(term, positions).items():
                total[monomial] = total.get(monomial, Fraction(0)) + c
        return {monomial: c for monomial, c in total.items() if c}
    if kind is Mul:
        product: dict[tuple[int, ...], Fraction] = {(): Fraction(1)}
        for factor in node.factors:
            product = _times(product, _expand(factor, positions))
        return product
    if kind is Pow and type(node.exponent) is int and node.exponent >= 0:
        base = _expand(node.base, positions)
        if node.exponent > _MAX_EXPANDED_DEGREE and any(base.keys() - {()}):
            raise NotExportable("out_of_scope", "an equation of the system is not linear")
        power: dict[tuple[int, ...], Fraction] = {(): Fraction(1)}
        for _ in range(node.exponent):
            power = _times(power, base)
        return power
    raise NotExportable("out_of_scope", f"an equation holds a {kind.__name__}, which has no linear form here")


def _linear_row(equation: Eq, positions: Mapping[str, int]) -> tuple[list[Fraction], Fraction]:
    """The coefficients of the unknowns and the right side of an equation lhs = rhs, read as a linear equation."""
    difference = _expand(equation.lhs, positions)
    for monomial, c in _expand(equation.rhs, positions).items():
        difference[monomial] = difference.get(monomial, Fraction(0)) - c
    row = [Fraction(0)] * len(positions)
    for monomial, c in difference.items():
        if not c:
            continue
        if len(monomial) > 1:
            raise NotExportable("out_of_scope", "an equation of the system is not linear")
        if monomial:
            row[monomial[0]] = c
    return row, -difference.get((), Fraction(0))


def _linear_form(row: Sequence[Fraction], names: Sequence[str]) -> str:
    """A row of a LinearSystem: zero coefficients left out, a coefficient 1 not written, signs as lean_expr writes
    them (the first coefficient with its sign, every later one joined with " + " or " - ")."""
    parts = []
    for c, name in zip(row, names):
        if not c:
            continue
        if not parts:
            parts.append(name if c == 1 else f"{_text(c)} * {name}")
        else:
            magnitude = abs(c)
            body = name if magnitude == 1 else f"{_text(magnitude)} * {name}"
            parts.append((" - " if c < 0 else " + ") + body)
    return "".join(parts) if parts else "(0 : ℚ)"


def _left_inverse(rows: Sequence[Sequence[Fraction]], unknowns: int) -> list[list[Fraction]]:
    """C with C A = I for the m x n matrix A of the rows (rank n): Gauss-Jordan elimination of [A | I] with the first
    nonzero entry of each column as pivot. A singular system is out of scope."""
    count = len(rows)
    table = [list(row) + [Fraction(int(i == j)) for j in range(count)] for i, row in enumerate(rows)]
    for column in range(unknowns):
        pivot = next((i for i in range(column, count) if table[i][column]), None)
        if pivot is None:
            raise NotExportable("out_of_scope", "the system is singular")
        table[column], table[pivot] = table[pivot], table[column]
        lead = table[column][column]
        table[column] = [entry / lead for entry in table[column]]
        for i in range(count):
            factor = table[i][column]
            if i != column and factor:
                table[i] = [entry - factor * pivot_entry for entry, pivot_entry in zip(table[i], table[column])]
    return [table[j][unknowns:] for j in range(unknowns)]


def _combination(coefficients: Sequence[Fraction]) -> str:
    terms = [f"{_text(c)} * h{i}" for i, c in enumerate(coefficients, 1) if c]
    return " + ".join(terms) if terms else "0"


def _system_proof(inverse_rows: Sequence[Sequence[Fraction]], equations: int) -> str:
    unknowns = len(inverse_rows)
    steps = ["constructor"]
    if equations == 1:
        steps.append("· intro h1")
    else:
        steps.append(f"· rintro ⟨{', '.join(f'h{i}' for i in range(1, equations + 1))}⟩")
    if unknowns == 1:
        steps.append(f"  linear_combination {_combination(inverse_rows[0])}")
    else:
        steps.append(f"  refine ⟨{', '.join(['?_'] * unknowns)}⟩")
        steps += [f"  · linear_combination {_combination(row)}" for row in inverse_rows]
    steps.append("· rintro rfl" if unknowns == 1 else f"· rintro ⟨{', '.join(['rfl'] * unknowns)}⟩")
    steps.append("  norm_num")
    return tactic(*steps)


def _row_equation(row: Sequence[Fraction], right: Fraction, variables: Sequence[Symbol]) -> Eq:
    """A row of a LinearSystem as an Eq, so that lean_symbols orders symbols that share a name by the system."""
    left: Any = 0
    for c, variable in zip(row, variables):
        if c:
            left = left + Rational(c.numerator, c.denominator) * variable
    return Eq(left, Rational(right.numerator, right.denominator))


def solve_system(arguments: Mapping[str, Any], value: Any, evidence: Any) -> tuple[LeanTheorem, ...]:
    problem = arguments.get("system_or_equations")
    if type(value) is not AffineSolutionSet:
        raise NotExportable("out_of_scope", "only a system with a unique solution is exported")
    if value.basis:
        raise NotExportable("out_of_scope", "the system has a family of solutions")
    if type(problem) is LinearSystem:
        variables = _symbols(problem.variables, "The unknowns of the system")
        coefficients = _matrix(problem.coefficients, "The coefficient matrix")
        rows = [[_fraction(cell) for cell in row] for row in coefficients.rows]
        rights = [_number(item, "A right side") for item in problem.rhs]
        if len(rights) != len(rows) or coefficients.ncols != len(variables):
            raise NotExportable("out_of_scope", "the system's shapes do not match")
        equations: tuple[Eq, ...] = ()
    elif type(problem) in (tuple, list) and problem and all(type(item) is Eq for item in problem):
        variables = _symbols(arguments.get("for_"), "for_")
        equations = tuple(problem)
        positions = {variable.uid: index for index, variable in enumerate(variables)}
        read = [_linear_row(equation, positions) for equation in equations]
        rows, rights = [row for row, _ in read], [right for _, right in read]
    else:
        raise NotExportable("out_of_scope", "the system is neither a LinearSystem nor a sequence of Eq")
    if len(variables) > SYSTEM_MAX_UNKNOWNS or len(rows) > SYSTEM_MAX_EQUATIONS:
        raise NotExportable("too_large", f"{len(rows)} equations in {len(variables)} unknowns; at most "
                                         f"{SYSTEM_MAX_EQUATIONS} equations in {SYSTEM_MAX_UNKNOWNS} unknowns are "
                                         "exported")
    solved = _symbols(value.variables, "The solution's unknowns")
    if {item.uid for item in solved} != {item.uid for item in variables} or len(value.particular) != len(solved):
        raise NotExportable("out_of_scope", "the solution does not name the system's unknowns")
    solution = {item.uid: _number(entry, "A coordinate of the solution")
                for item, entry in zip(solved, value.particular)}
    inverse_rows = _left_inverse(rows, len(variables))
    written = equations or tuple(_row_equation(row, right, variables) for row, right in zip(rows, rights))
    hypotheses = tuple(f"h{i}" for i in range(1, len(rows) + 1))
    names = lean_variable_names(lean_symbols(*variables, *written), reserved=(*_BINDERS, *hypotheses))
    order = [names[item.uid] for item in variables]
    if equations:
        texts = []
        for equation in equations:
            left, right = lean_expr(equation.lhs, names), lean_expr(equation.rhs, names)
            if not lean_symbols(equation.lhs) and not lean_symbols(equation.rhs):
                left = f"({left} : ℚ)"
            texts.append(f"{left} = {right}")
    else:
        texts = [f"{_linear_form(row, order)} = {_text(right)}" for row, right in zip(rows, rights)]
    system = " ∧ ".join(texts)
    answer = " ∧ ".join(f"{name} = {_text(solution[item.uid])}" for name, item in zip(order, variables))
    statement = f" {binders(order, 'ℚ')} : ({system}) ↔ ({answer})"
    proves = f"over the rationals, {system} holds exactly when {answer}"
    return (theorem("solve_system", statement, _system_proof(inverse_rows, len(rows)), proves),)


EXPORTERS: dict[str, Exporter] = {"det": det, "inverse": inverse, "matrix_power": matrix_power, "trace": trace,
                                  "solve_system": solve_system}
