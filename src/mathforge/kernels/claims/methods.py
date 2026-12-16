"""The methods of check_claim over head blocks that the scan does not cover: polynomial_identity, real_cells and
integer_cells. Each returns (ClaimVerdict, evidence), or None and a note in notes that says what it tried, so that the
record of a claim that nothing decides says it. The classes and the polynomials come from
mathforge.kernels.claims.classes, the cut of the line from mathforge.kernels.claims.line.

Budget. Whether a method is tried is computed before its work, from the number of its points: the grid of the degree
bounds, the members of the line, the integers that integer_cells evaluates. A method whose points times body_cost do
not fit the work left, or whose integers may outgrow max_integer_bits by the bound classes.height computes from the
tree, is not tried; otherwise its points are charged in one charge_points before its loop. A ResourceLimitError that
the work raises all the same ends the operation: no method catches it to try another.

A verdict with evidence is also charged what its verification will cost, so that the work that produces it is enough
to verify it: a verdict whose reserve does not fit the work left is not given (a note says so, and the search may
still find a deciding point). The reserve of real_cells is the method's own work once more (the verifier cuts the
line again), the work of a Sturm chain of the master without its rational roots when some of its roots are not real
(_chain_work), and the m / l tests that prove each deciding irrational point irrational over Q, or the one named over
R (_rationality_work). The reserve of integer_cells, needed when no evaluated integer decides, is for each atom
polynomial its Sturm chains and their values at the ends of the gaps (_gaps_work). A chain whose members may pass
max_integer_bits, which the verifier would refuse, gives no verdict either. The estimates follow trusted.upoly's
charges for exact sizes or bounds of them (Hadamard's inequality for the chains), so they are upper bounds of the
verifier's work as long as it charges as they assume.

polynomial_identity. The body is eq(p, q) under forall or ne(p, q) under exists, p and q in P over the head block's
names. With d_i the degree bound of p - q in the i-th name (the greater of p's and q's), a polynomial of degree at
most d_i in each name that vanishes on the grid G = {0..d_1} x ... x {0..d_k} is zero (by induction on the number of
names: its coefficients of the powers of the last name vanish on the grid of the others, being a polynomial of
degree d_k with d_k + 1 roots at each of their points). So p = q on G proves p = q everywhere: forall proved, or
exists refuted, with method polynomial_identity, witness () and evidence (). Otherwise p != q at some point of G; when
the head block has an infinite domain, the first such point in lexicographic order (the last name fastest) that lies
in every domain is a counterexample or a witness, with evidence (). A head block of ranges alone takes the first
result only.

real_cells. One binder over R or Q, a body of RC(x). The atom polynomials cut the line (mathforge.kernels.claims.line)
into members; each atom, so the body, has one truth value on each. A deciding member is one where the body is false
under forall and true under exists. Over R every member counts, over Q the cells and the rational points alone.
- No deciding member: method real_cells, witness (), evidence (cuts, samples): cuts the rational roots, samples the
  chosen rational of each cell, both canonical Rationals in increasing order.
- A deciding cell or rational point: the leftmost one, its value the cell's chosen rational or the point; method
  counterexample or witness, evidence ().
- Over R, only irrational points deciding: the leftmost one as RealAlgebraicRoot(F, i), F its irreducible primitive
  polynomial with a positive leading coefficient and i its index among F's real roots; method real_cells, evidence
  (cuts, samples).

integer_cells. One binder over Z, N or a range whose scan does not fit, a body of IC(n). L is the lcm of the moduli
of the periodic atoms (1 without any). The breakpoints are the floors and ceilings of the real roots of the atom
polynomials that lie in the domain D; a gap is a maximal run of integers of D that are no breakpoint. No root lies in
the real interval [u, v] of a gap (the floor and the ceiling of a root in it would be breakpoints inside it), so each
atom polynomial keeps one sign on the gap, the periodic atoms repeat with period L, and the body's value on the gap is
read from min(L, length) consecutive integers of it: from u for a finite gap, u .. u + L - 1 when v is infinite,
v - L + 1 .. v when u is, 0 .. L - 1 for the whole of Z. The breakpoints are evaluated one by one. The body is
evaluated by the closures of mathforge.kernels.claims.evaluate (every point is defined: the body is in IC). The
deciding integer chosen is the one of least absolute value among those evaluated, the positive one on a tie.
- None deciding: method integer_cells, witness (), evidence (breakpoints,), the breakpoints increasing ints.
- A deciding integer over Z or N: counterexample or witness, evidence (); over a range: method integer_cells, witness
  ((n, value),), evidence ().
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import lcm

from ...areas.logic.claims import ClaimVerdict
from ...limits import current_budget
from ...model import Rational
from ...trusted import upoly as tp
from ...trusted.claims import charge_points
from .. import upoly as kp
from . import classes, line

__all__ = ["identity", "real_cells", "integer_cells", "remaining", "canonical"]

_FIRST = {"forall": ("refuted", "counterexample"), "exists": ("proved", "witness")}
_EVERYWHERE = {"forall": "proved", "exists": "refuted"}
_DECIDED = {"forall": "refuted", "exists": "proved"}


def remaining() -> int:
    """The work left in the active budget."""
    budget = current_budget()
    return budget.limits.max_work - budget.work


def canonical(value):
    """A value of a point in its one form: an int, or a Rational in lowest terms that is no integer."""
    if type(value) is int:
        return value
    if value.denominator == 1:
        return value.numerator
    return Rational(value.numerator, value.denominator)


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _first(claim, quantifier: str, witness: tuple) -> tuple:
    status, method = _FIRST[quantifier]
    return ClaimVerdict(claim, status, method, witness), ()


def _env(compiled, values) -> list:
    env = [0] * compiled.slots
    env[:len(values)] = values
    return env


# ---------------------------------------------------------------------------------------------------------------

def identity(claim, binders, body, compiled, cost, notes):
    """polynomial_identity, or None when its form does not fit or it decides nothing (module docstring)."""
    quantifier = binders[0].quantifier
    if body.head != ("eq" if quantifier == "forall" else "ne"):
        return None
    names = tuple(binder.name for binder in binders)
    left = classes.degree_bounds(body.parts[0], names)
    right = None if left is None else classes.degree_bounds(body.parts[1], names)
    if right is None:
        return None
    bounds = tuple(max(a, b) for a, b in zip(left, right))
    affordable = remaining() // cost
    size = 1
    for bound in bounds:
        size *= bound + 1
        if size > affordable:
            notes.append(f"polynomial_identity was not tried: its grid has more than {affordable} points, beyond "
                         "the work left")
            return None
    variable_bits = max(bounds).bit_length()
    if max(classes.height(body.parts[0], variable_bits), classes.height(body.parts[1], variable_bits)) \
            > classes.max_bits():
        notes.append("polynomial_identity was not tried: the values on its grid may exceed the integer limit")
        return None
    charge_points(size, cost)
    infinite = any(binder.domain != "range" for binder in binders)
    equal_everywhere = True
    for point in product(*(range(bound + 1) for bound in bounds)):
        holds = compiled.function(_env(compiled, point))
        if holds == (quantifier == "forall"):
            continue  # p = q here
        equal_everywhere = False
        if not infinite:
            break
        if all(binder.domain != "range" or binder.low <= value <= binder.high
               for binder, value in zip(binders, point)):
            return _first(claim, quantifier, tuple(zip(names, point)))
    if equal_everywhere:
        return ClaimVerdict(claim, _EVERYWHERE[quantifier], "polynomial_identity", ()), ()
    where = "no point of it lies in every domain" if infinite else "the ranges keep their order"
    notes.append(f"polynomial_identity found the two sides different on its grid of {size} points, and {where}")
    return None


# ---------------------------------------------------------------------------------------------------------------

def _polynomials(cell_body, name: str, method: str, notes):
    """The atom polynomials of a CellBody, or None with a note when their integers may outgrow the limit."""
    for atom in cell_body.atoms:
        bits = max(classes.height(atom.parts[0], 1, 7), classes.height(atom.parts[1], 1, 7))
        if 2 * bits + 1 > classes.max_bits():
            notes.append(f"{method} was not tried: the coefficients of its polynomials may exceed the integer limit")
            return None
    return [classes.atom_polynomial(atom, name) for atom in cell_body.atoms]


_RELATIONS = {"eq": lambda s: s == 0, "ne": lambda s: s != 0, "lt": lambda s: s < 0, "le": lambda s: s <= 0,
              "gt": lambda s: s > 0, "ge": lambda s: s >= 0}


def _truth(formula, signs: list) -> bool:
    """The value of an RC body from the signs of its atoms' polynomials, in the order of the atoms (every part is
    read, so the order of the walk is the order in which classes.cell_body listed the atoms)."""
    position = [0]

    def walk(node) -> bool:
        head = node.head
        if head == "true" or head == "false":
            return head == "true"
        if head == "not":
            return not walk(node.parts[0])
        if head in ("and", "or", "implies", "iff"):
            a, b = walk(node.parts[0]), walk(node.parts[1])
            return {"and": a and b, "or": a or b, "implies": (not a) or b, "iff": a == b}[head]
        sign = signs[position[0]]
        position[0] += 1
        return _RELATIONS[head](sign)

    return walk(formula)


def real_cells(claim, binder, body, compiled, cost, notes):
    """real_cells over one binder of R or Q (module docstring), or None with a note."""
    name, quantifier = binder.name, binder.quantifier
    start = current_budget().work
    cell_body = classes.cell_body(body, name, integer=False)
    if type(cell_body) is str:
        notes.append(f"real_cells does not apply: {cell_body}")
        return None
    polynomials = _polynomials(cell_body, name, "real_cells", notes)
    if polynomials is None:
        return None
    cut = line.cut(polynomials)
    master, roots = cut.master, cut.roots
    members = 2 * len(roots) + 1
    if members * cost > remaining():
        notes.append(f"real_cells was not tried: its {members} members do not fit the work left")
        return None
    charge_points(members, cost)
    parts = [kp.squarefree_part(p) if len(p) > 1 else (1,) for p in polynomials]
    wanted = quantifier == "exists"
    samples, deciding = [], []  # deciding: the indices of the deciding irrational points (over R the first alone)
    for index in range(len(roots) + 1):
        sample = line.simplest(master, roots[index - 1] if index else None,
                               roots[index] if index < len(roots) else None)
        samples.append(sample)
        if _truth(body, [line.sign_at_value(p, sample) for p in polynomials]) == wanted:
            return _first(claim, quantifier, ((name, canonical(sample)),))
        if index == len(roots):
            break
        root = roots[index]
        if root.value is None and binder.domain == "R" and deciding:
            continue  # a later irrational point over R: the first deciding one is named
        if _truth(body, [line.sign_at_root(p, part, root) for p, part in zip(polynomials, parts)]) == wanted:
            if root.value is not None:
                return _first(claim, quantifier, ((name, canonical(root.value)),))
            deciding.append(index)  # over Q a point that does not count, which the verifier proves irrational
    rest = master  # the master without its rational roots, which the verifier cuts the line with
    for root in roots:
        value = root.value
        if value is not None and tp.sign_at(master, value.numerator, value.denominator) == 0:
            rest = tp.exact_quotient(rest, (-value.numerator, value.denominator))
    reserve = _rationality_work(master, rest, samples, deciding)
    if sum(1 for root in roots if root.value is None) < len(rest) - 1:  # roots off the line: a Sturm chain counts
        sizes, chain = _chain_work(rest, tuple(len(member) for member in kp.sturm_chain(rest)))
        if max(bits for _, bits in sizes) > classes.max_bits():
            notes.append("real_cells gives no verdict: the Sturm chain of its verification may outgrow the integer "
                         "limit")
            return None
        reserve += chain
    reserve += current_budget().work - start
    if reserve > remaining():
        notes.append(f"real_cells gives no verdict: its verification needs about {reserve} units of work, more than "
                     "is left")
        return None
    tp.charge(reserve)
    evidence = (tuple(_rational(root.value) for root in roots if root.value is not None),
                tuple(_rational(sample) for sample in samples))
    if binder.domain == "Q" or not deciding:
        return ClaimVerdict(claim, _EVERYWHERE[quantifier], "real_cells", ()), evidence
    from ...algebraic import RealAlgebraicRoot  # The producer's own algebraic numbers, on this path only.
    factor, index = line.minimal_root(polynomials, roots[deciding[0]])
    return ClaimVerdict(claim, _DECIDED[quantifier], "real_cells", ((name, RealAlgebraicRoot(factor, index)),)), \
        evidence


def _evaluation_work(length: int, bits: int, point_bits: int) -> int:
    """The work that an exact evaluation of a polynomial of length coefficients, the longest of bits bits, at a
    fraction whose numerator and denominator have at most point_bits bits costs a verifier that charges the size of
    the coefficients as well: trusted.upoly.sign_at's own charge, a linear pass over each coefficient longer than
    16,384 bits, and the products of the coefficients by the point's numerator and by the powers of its denominator
    (trusted.upoly.charge_product, of up to length times the point's bits)."""
    work = length * (bits >> 14)
    work += length * ((bits >> 6) * (point_bits >> 6) >> 8)
    work += length * ((bits >> 6) * ((length * point_bits) >> 6) >> 8)
    return work + length * (1 if point_bits < 64 else tp.size_factor(length * point_bits, point_bits, 2))


def _rationality_work(master: tuple, rest: tuple, samples: list, deciding: list) -> int:
    """The work of the verifier's m / l tests at the deciding irrational points: at the point between the samples
    rho_(k-1) and rho_k, a bisection over the integers m with l * rho_(k-1) < m < l * rho_k, one unit and one
    evaluation at m / l per step, and a step more at either end. l is taken as the leading coefficient of the master
    polynomial, which the leading coefficient of the master without its rational roots (rest) divides, and the
    coefficients as the longer of the two polynomials' (an upper bound of the verifier's work, whichever of them it
    tests)."""
    if not deciding:
        return 0
    lead, length, bits = master[-1], len(master), max(tp.max_bits(master), tp.max_bits(rest))
    work = 0
    for k in deciding:
        below, above = samples[k], samples[k + 1]
        first = lead * below.numerator // below.denominator + 1
        last = -(-lead * above.numerator // above.denominator) - 1
        point_bits = max(abs(first).bit_length(), abs(last).bit_length(), lead.bit_length())
        work += (max(last - first + 1, 0).bit_length() + 2) * (1 + _evaluation_work(length, bits, point_bits))
    return work


# ---------------------------------------------------------------------------------------------------------------

def integer_cells(claim, binder, body, compiled, cost, notes):
    """integer_cells over one binder of Z, N or a range (module docstring), or None with a note."""
    name, quantifier = binder.name, binder.quantifier
    cell_body = classes.cell_body(body, name, integer=True)
    if type(cell_body) is str:
        notes.append(f"integer_cells does not apply: {cell_body}")
        return None
    period = lcm(1, *cell_body.moduli)
    if period * cost > remaining():
        notes.append(f"integer_cells was not tried: the period {period} of its atoms is more points than the work "
                     "left pays for")
        return None
    polynomials = _polynomials(cell_body, name, "integer_cells", notes)
    if polynomials is None:
        return None
    parts = line.square_free_parts(polynomials)
    low = 0 if binder.domain == "N" else binder.low  # None for Z
    high = binder.high
    breakpoints = [value for value in line.integer_points(parts)
                   if (low is None or value >= low) and (high is None or value <= high)]
    gaps = []  # (u, v): each gap's first and last integer, None for no end
    for u, v in zip([low] + [b + 1 for b in breakpoints], [b - 1 for b in breakpoints] + [high]):
        if u is None or v is None or u <= v:
            gaps.append((u, v))
    runs = []  # (first, count): the consecutive integers of each gap that are evaluated, counted before they are built
    for u, v in gaps:
        if u is not None and v is not None:
            runs.append((u, min(v - u + 1, period)))
        elif u is not None:
            runs.append((u, period))
        elif v is not None:
            runs.append((v - period + 1, period))
        else:
            runs.append((0, period))
    count = len(breakpoints) + sum(length for _, length in runs)
    if count * cost > remaining():
        notes.append(f"integer_cells was not tried: its {count} points do not fit the work left")
        return None
    points = list(breakpoints)
    for first, length in runs:
        points.extend(range(first, first + length))
    charge_points(len(points), cost)
    wanted = quantifier == "exists"
    points.sort(key=lambda value: (abs(value), value < 0))
    for value in points:
        if compiled.function(_env(compiled, (value,))) == wanted:
            if binder.domain == "range":
                return ClaimVerdict(claim, _DECIDED[quantifier], "integer_cells", ((name, value),)), ()
            return _first(claim, quantifier, ((name, value),))
    reserve, widest = _gaps_work(parts, gaps)  # no integer decides: the verdict rests on the gaps
    if widest > classes.max_bits():
        notes.append("integer_cells gives no verdict: the Sturm chains of its verification may outgrow the integer "
                     "limit")
        return None
    if reserve > remaining():
        notes.append(f"integer_cells gives no verdict: its verification needs about {reserve} units of work, more "
                     "than is left")
        return None
    tp.charge(reserve)
    return ClaimVerdict(claim, _EVERYWHERE[quantifier], "integer_cells", ()), (tuple(breakpoints),)


def _gaps_work(parts: tuple, gaps: list) -> tuple[int, int]:
    """(work, bits): the work of the verifier's proof that no polynomial has a root in a gap, and the bound of the
    bits of its chains' members. For each nonconstant atom polynomial (each occurrence, by its square-free part), a
    Sturm chain of the part by the subresultant remainder sequence (_chain_work) for each gap of more than one integer
    (once at least: a chain fetched from a cache charges its work again), and the chain and the part evaluated at the
    gaps' finite ends (_evaluation_work of each member). The degrees of the chain's members are those of the chain
    that kernels.upoly builds (every remainder sequence of the part and its derivative has the same degrees),
    fetched once per distinct part from the cache that its isolation filled, which charges its work again as it
    fetches it."""
    chains: dict = {}
    work = widest = 0
    fetches = max(1, sum(1 for u, v in gaps if u is None or v is None or u < v))
    for part in parts:
        if part not in chains:
            chains[part] = _chain_work(part, tuple(len(member) for member in kp.sturm_chain(part)))
        sizes, chain_work = chains[part]
        work += fetches * chain_work
        widest = max(widest, max(bits for _, bits in sizes))
        for u, v in gaps:
            for end in (u, v):
                if end is not None:
                    point_bits = end.bit_length()
                    work += sum(_evaluation_work(length, bits, point_bits) for length, bits in sizes)
            if u is not None:
                work += _evaluation_work(len(part), sizes[0][1], u.bit_length())
    return work, widest


def _chain_work(part: tuple, lengths: tuple) -> tuple[tuple, int]:
    """((length, bits) of each member, work): an upper bound of the sizes of the members of the subresultant remainder
    sequence of a square-free part p of degree n and its derivative p' (degree n - 1), and of the work of computing
    it with trusted.upoly's charges: the derivative, a pseudo-remainder of each member by the next (none by the last,
    a constant) and a power of the subresultant scalar before and after each drop of degree.

    The member that follows one of degree d is, up to sign, the subresultant S_(d - 1) of p and p'. Each coefficient
    of S_k is a determinant of order 2n - 1 - 2k formed from n - 1 - k rows of p's coefficients and n - k rows of
    p''s, so by Hadamard's inequality at most |p|^(n - 1 - k) |p'|^(n - k) (Euclidean norms). After a drop of degree
    the scalar is the leading coefficient of S_j, j the new member's degree, and otherwise that of the member, so its
    bits are bounded alike."""
    derivative = tp.derivative(part)
    n = len(part) - 1
    a = tp.max_bits(part) + (len(part).bit_length() + 1) // 2  # log2 |p| <= max_bits + log2(len) / 2
    b = tp.max_bits(derivative) + (len(derivative).bit_length() + 1) // 2

    def hadamard(k: int) -> int:  # the bits of the coefficients of S_k
        return (n - 1 - k) * a + (n - k) * b + 1

    sizes = [(len(part), tp.max_bits(part)), (len(derivative), tp.max_bits(derivative))]
    for before, length in zip(lengths[1:], lengths[2:]):
        sizes.append((length, hadamard(before - 2)))  # S_(d - 1), d = before - 1 the degree of the member before
    work = len(part) + _remainder_work(sizes[0], sizes[1])  # the derivative, then the first pseudo-remainder
    scalar = sizes[1][1]
    for index in range(2, len(sizes)):
        if sizes[index][0] == 1:
            break
        drop = sizes[index - 1][0] - sizes[index][0]
        if scalar * drop >= 2048:
            work += _power_work(scalar, drop)
        work += _remainder_work(sizes[index - 1], sizes[index])
        if drop > 1:
            work += _power_work(max(scalar, sizes[index][1]), drop)
            scalar = hadamard(sizes[index][0] - 1)
        else:
            scalar = sizes[index][1]
    return tuple(sizes), work


def _remainder_work(f: tuple, g: tuple) -> int:
    """trusted.upoly.pseudo_remainder's charge for polynomials of the given (length, bits)."""
    (length_f, bits_f), (length_g, bits_g) = f, g
    exponent = length_f - length_g + 1
    if bits_g < 64:
        return exponent * length_f
    return exponent * length_f * (1 + 2 * (((bits_f + exponent * bits_g) >> 6) * (bits_g >> 6) >> 8))


def _power_work(bits: int, exponent: int) -> int:
    """trusted.upoly.charge_power's charge."""
    half = bits * exponent >> 1
    return (half >> 6) * (half >> 6) >> 8 if half >= 1024 else 0
