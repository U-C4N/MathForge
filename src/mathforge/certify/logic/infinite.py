"""The checks of the logic family's methods over infinite domains: polynomial_identity, real_cells, integer_cells,
and a counterexample or a witness of a head block that binds a name in N, Z, Q or R.

Semantics. With a binder over N, Z, Q or R in the head block, the points of the block carry no order, and the claim
has the value of strong Kleene logic: forall is true when the body is defined and true at every point, false when it
is defined and false at one point, and has no value otherwise; exists is the mirror image. A head block of ranges
alone keeps the order rule of the finite checker (mathforge.certify.logic.claims). A point's value is that of the
checker's interpreter (interpret.evaluate): the body's inner quantifiers, finite ranges by interpret.read_claim, are
walked in order.

Every check recomputes what it proves from the claim's tree: the class of the body (classes), the structural degree
bounds, the polynomials of the atoms, the grid, the period, the gaps and the points. From the evidence it reads only
what the method's proof takes as given and verifies: the cut points and samples of real_cells, which
mathforge.certify.cells certifies against the checker's own polynomials, and the breakpoints of integer_cells, whose
gaps it proves free of roots itself. A method that does not fit the claim, a body outside the method's class, a
verdict of another form and evidence of another shape answer False (Refused), before any work that the evidence
would cause: the lengths of the evidence are bounded by the degree of the body first.

1. polynomial_identity: forall ...: p = q with status proved, or exists ...: p != q with status refuted, p and q in
   P over the head variables x_1 .. x_k (any domains, ranges included); witness and evidence (). With d_i the
   greater of the structural bounds of p and q in x_i, the grid G = {0, ..., d_1} x ... x {0, ..., d_k}.
   Theorem: a polynomial f in Q[x_1, ..., x_k] of degree at most d_i in each x_i that vanishes on G is zero. By
   induction on k: write f = sum_j c_j(x_1 .. x_(k-1)) x_k^j; for each grid point of the first k - 1 coordinates
   the one-variable polynomial in x_k has degree at most d_k and d_k + 1 roots, so all its coefficients c_j vanish
   there; each c_j has degree at most d_i in x_i and vanishes on the smaller grid, so it is zero. The checker
   evaluates p = q at every point of G with its own interpreter (the value of a P term is its polynomial's): when
   every one holds, p - q vanishes on G, so p and q are one polynomial and agree at every point of every domain,
   where both are defined; the forall is true and the exists of p != q is false, under either semantics. The |G|
   evaluations are charged at once, charge_points(|G|, cost), before the first: a grid that cannot fit raises
   ResourceLimitError before any work.
2. Counterexample (forall, refuted) and witness (exists, proved) with an infinite domain in the head block: one
   (name, value) pair per binder in order; each value in its domain (lo <= v <= hi for a range, v >= 0 for N, an
   int for N, Z and a range) and in its one canonical form (an exact int; for Q and R also a Rational of exact ints
   in lowest terms with a denominator > 1, never Rational(n, 1)), its integers within max_integer_bits. The body is
   evaluated at that point: it must be defined (no Stop) and decide the block (false for forall, true for exists).
   Then, by the Kleene semantics, that one defined deciding point decides the claim; no other point is looked at.
3. real_cells: a head block of one binder over R or Q and an RC body. The atom polynomials A_j are the sign-
   preserving integer forms of t_j - u_j (classes.sign_polynomial). The evidence is (cuts, samples): at most D cut
   points and from 1 to D + 1 samples, D the degree sum of the body, which bounds the number of real roots of the
   distinct nonconstant atom polynomials (their degrees add up to at most D). Every cut point must be a root of some
   nonconstant A_j, which exact evaluation decides; it is split off every A_j that it is a root of
   (cells.split_rational_roots), and the product of the distinct rests is the master polynomial H (_product; the
   zero polynomial and the constants have no root and stay out of it; Cells takes H's square-free part itself).
   cells.Cells(H, samples, cuts) certifies the cut:
   the points alpha_1 < ... < alpha_r are the real roots of the nonconstant A_j, and the open cells between them
   hold the samples rho_0 < ... < rho_r (proof in mathforge.certify.cells, items 1 and 2). The sign of each A_j at
   alpha_k and on cell k comes from Cells.root_signs and Cells.sample_signs (a constant's is its own everywhere);
   when the rest of A_j is a nonzero constant, its zeros are exactly the cut points that are its roots, so its sign
   at a cut point is that of the exact evaluation there, and at any other alpha_k it is its sign at rho_k: the only
   point in (rho_(k-1), rho_k) is alpha_k, no cut point, and rho_k is none either, so A_j has no zero on
   [alpha_k, rho_k] (the numbers k of the cut points come from Cells.locate). When the nonconstant rests have one
   primitive form P between them, H is P: every point that is no cut point is a root of Cells.master, the
   square-free part of H, so a root of P, and every A_j with a nonconstant rest vanishes there; at a cut point its
   sign is again that of the exact evaluation. So
   the truth of each atom, and of the body (a Boolean function of its atoms), is known on every member: cell 0,
   alpha_1, cell 1, ..., alpha_r, cell r, which partition the line. A member decides the claim when the body there
   is false under forall and true under exists.
   - (forall, proved) and (exists, refuted), witness (): over R, no member decides. Over Q, no cell decides (each
     open cell holds its rational sample), and every deciding point is irrational: it is no cut point, and the
     bisection below proves it no rational. Then no rational point decides.
   - (forall, refuted) and (exists, proved), over R only, witness ((x, RealAlgebraicRoot(P, i)),): Cells.locate
     names the point alpha_k that the root is (P without its zeros at cut points dividing H, so its real roots are
     points, and i counting them), and the body decides at alpha_k; the point must be irrational (no cut point, and
     no rational by the bisection), since a rational point is written as a counterexample or a witness.
   Rationality of a point alpha_k that is no cut point. S = Cells.master is the primitive square-free part of H with
   a positive leading coefficient l, and alpha_k is its only root in (rho_(k-1), rho_k), simple, with S of opposite
   nonzero signs at the two samples (Cells counts one sign change of S there for each of its roots). If alpha_k = a/b
   in lowest terms, b divides l (rational root theorem: b divides the leading coefficient of an integer polynomial
   with the root a/b), so alpha_k = m/l for the integer m = a * (l / b), with l rho_(k-1) < m < l rho_k, and |m| <= l
   + max |S_i| (Cauchy: every root of S has |z| <= 1 + max |S_i| / l, i below the degree). On the integers m of that
   range the sign of S(m/l) is the sign at rho_(k-1) below alpha_k * l, 0 at it and the opposite above it, a
   monotone pattern; the bisection keeps every m below low under alpha_k * l and every m above high over it, so it
   meets S(m/l) = 0 exactly when alpha_k is one of the m/l, and otherwise ends with an empty range: then no m/l is
   alpha_k, and alpha_k is irrational. The checker never takes rationality from the evidence.
4. integer_cells: a head block of one binder over Z, N or a range, and an IC body. D is the domain's integers.
   - (forall, proved) and (exists, refuted), witness (), evidence (breakpoints,): strictly increasing exact ints
     inside D, at most 2 * degree of them (the floor and the ceiling of each real root of the sign polynomials). A
     gap is a maximal run [u, v] of integers of D that are no breakpoint (u = -infinity, v = +infinity allowed). For
     every nonconstant sign polynomial A_j the checker proves that it has no real root in the closed real interval
     [u, v] of any gap, on its square-free part p (certify.upoly.squarefree_part; a line is its own), which has the
     roots of A_j: for u = v, p(u) != 0; for a line, one nonzero sign at both ends; otherwise p(u) != 0 at a finite
     u and no root in (u, v] by Sturm's theorem on the chain of certify.upoly.sturm_chain (_root_free). By the
     intermediate value theorem A_j then has one nonzero sign on
     [u, v], so every sign atom has one truth value on the gap's integers (a constant's sign is the same
     everywhere). A periodic atom's truth depends only on n modulo its moduli: a ZP term has integer coefficients,
     so a(n + c) = a(n) modulo c, and a % c, divides, congruent, is_even and is_odd read only that residue; so on a
     gap the body's truth at n is a function of n modulo L, the least common multiple of the moduli (1 without
     periodic atoms). The checker evaluates the body with its interpreter at every breakpoint and, per gap, at
     min(L, length) consecutive integers: from u when u is finite, v - L + 1 .. v when only v is, 0 .. L - 1 when
     the gap is all of Z. Those cover every residue modulo L that the gap holds, so every integer of D has the value
     of an evaluated point; when none of them decides, none of D does, the body is defined everywhere (IC), and the
     claim has the value that no deciding point gives (true for forall, false for exists), under the order rule of
     a range as under Kleene's. All the points are charged at once, charge_points(count, cost), before the first
     evaluation, so that a period too long for the budget (n % 10^9 over Z) raises ResourceLimitError before any
     work; the period itself is computed only up to max_work + 1, beyond which no count fits.
   - (forall, refuted) and (exists, proved), over a range only, witness ((n, value),), evidence (): value an exact
     int in the range, and the IC body (defined at every point, so the first deciding point of the range is defined
     too and the order rule gives the claim the same value) decides at it.

Points, polynomial operations and Sturm chains are charged through trusted.claims, trusted.upoly and the certify
modules before the work they pay for; reading the tree and recognizing the class are bounded by the node limit and
not charged.
"""

from __future__ import annotations

from math import gcd

from mathforge.certify import cells
from mathforge.certify.logic import classes
from mathforge.certify.logic.interpret import Refused, evaluate, record_class
from mathforge.certify.upoly import squarefree_part, sturm_chain
from mathforge.limits import ResourceLimitError, current_budget
from mathforge.model import Rational
from mathforge.trusted import upoly as tp
from mathforge.trusted.claims import MAX_BINDERS, charge_points

METHODS = ("polynomial_identity", "real_cells", "integer_cells")
EVERYWHERE = (("forall", True), ("exists", False))  # (quantifier, proved) of a verdict that no point decides
AT_A_POINT = (("forall", False), ("exists", True))  # (quantifier, proved) of a verdict that a point decides
ALGEBRAIC_ROOT = ("mathforge.algebraic", "RealAlgebraicRoot")  # Recognized by module and name, never imported.
_DEFAULT_BITS = 65_536


def _limits() -> tuple[int, int]:
    """(max_integer_bits, max_work) of the active budget."""
    budget = current_budget()
    if budget is None:
        return _DEFAULT_BITS, 2_000_000
    return budget.limits.max_integer_bits, budget.limits.max_work


def check_method(method: str, quantifier: object, binders: tuple, body: object, cost: int, proved: bool,
                 witness: tuple, evidence: tuple) -> bool:
    """Whether a verdict by one of METHODS, on a claim of the head block (quantifier, binders) over body, is proved
    (module docstring, items 1, 3 and 4)."""
    if quantifier is None:
        return False
    if method == "polynomial_identity":
        return _identity(quantifier, binders, body, cost, proved, witness, evidence)
    if method == "real_cells":
        return _real_cells(quantifier, binders, body, proved, witness, evidence)
    return _integer_cells(quantifier, binders, body, cost, proved, witness, evidence)


# ---------------------------------------------------------------------------------------------------------------
# 1. polynomial_identity

def _identity(quantifier: str, binders: tuple, body: object, cost: int, proved: bool, witness: tuple,
              evidence: tuple) -> bool:
    if witness or evidence or (quantifier, proved) not in EVERYWHERE:
        return False
    relation = "eq" if quantifier == "forall" else "ne"
    if body[0] != relation:
        return False
    count = len(binders)
    env: list = [0] * MAX_BINDERS
    left, right = classes.bounds(body[1], count, env), classes.bounds(body[2], count, env)
    degrees = [max(a, b) for a, b in zip(left, right)]
    total = 1
    for degree in degrees:
        total *= degree + 1
    charge_points(total, cost)  # The whole grid, before its first point: ResourceLimitError when it cannot fit.
    holds = quantifier == "forall"  # The body's value at every point: p = q holds, p != q fails.
    point = [0] * count
    while True:
        env[:count] = point
        if evaluate(body, env) != holds:
            return False
        slot = count - 1
        while slot >= 0 and point[slot] == degrees[slot]:
            point[slot] = 0
            slot -= 1
        if slot < 0:
            return True
        point[slot] += 1


# ---------------------------------------------------------------------------------------------------------------
# 2. A counterexample or a witness over an infinite domain

def check_point(quantifier: str, binders: tuple, body: object, cost: int, proved: bool, witness: tuple) -> bool:
    """Whether a counterexample (forall, refuted) or a witness (exists, proved) of a head block with a binder over N,
    Z, Q or R is proved (module docstring, item 2); the caller has matched the method with the status."""
    values = _point(witness, binders)
    if values is None:
        return False
    env: list = [None] * MAX_BINDERS
    env[:len(values)] = values
    charge_points(1, cost)
    return evaluate(body, env) == (quantifier == "exists")


def _point(witness: object, binders: tuple) -> list | None:
    """The interpreter's values of ((name, value), ...) over exactly the head block's names in order, each in its
    domain and in its canonical form; None for anything else."""
    if type(witness) is not tuple or len(witness) != len(binders):
        return None
    limit = _limits()[0]
    values = []
    for pair, (name, low, high, _, domain) in zip(witness, binders):
        if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str or pair[0] != name:
            return None
        value = pair[1]
        if type(value) is int:
            if value.bit_length() > limit:
                return None
            if domain == "range" and not low <= value <= high or domain == "N" and value < 0:
                return None
            values.append(value)
        elif domain in ("Q", "R"):
            fraction = _fraction(value, limit)
            if fraction is None:
                return None
            values.append(fraction)
        else:
            return None
    return values


def _fraction(value: object, limit: int) -> tuple[int, int] | None:
    """(numerator, denominator) of a Rational in canonical form that is no integer: exact int fields in lowest terms,
    a denominator > 1, each within max_integer_bits; None for anything else. The fields are read with getattr, as
    Rational keeps them in slots; a Rational made with object.__new__ may lack one or hold anything."""
    if type(value) is not Rational:
        return None
    numerator, denominator = getattr(value, "numerator", None), getattr(value, "denominator", None)
    if type(numerator) is not int or type(denominator) is not int or denominator <= 1:
        return None
    bits = max(numerator.bit_length(), denominator.bit_length())
    if bits > limit:
        return None
    tp.charge_gcd(bits)
    if gcd(numerator, denominator) != 1:
        return None
    return numerator, denominator


# ---------------------------------------------------------------------------------------------------------------
# 3. real_cells

def _real_cells(quantifier: str, binders: tuple, body: object, proved: bool, witness: tuple,
                evidence: tuple) -> bool:
    if len(binders) != 1 or binders[0][4] not in ("R", "Q"):
        return False
    name, domain = binders[0][0], binders[0][4]
    pair = (quantifier, proved)
    root = None
    if pair in AT_A_POINT:
        if domain != "R" or type(witness) is not tuple or len(witness) != 1:
            return False
        entry = witness[0]
        if type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not str or entry[0] != name:
            return False
        root = entry[1]
        if record_class(root) != ALGEBRAIC_ROOT:
            return False
    elif witness:
        return False
    env: list = [0] * MAX_BINDERS
    formula, atoms, degree, _ = classes.cells_formula(body, False, env)
    if type(evidence) is not tuple or len(evidence) != 2:
        return False
    cuts, samples = evidence
    if type(cuts) is not tuple or type(samples) is not tuple:
        return False
    if len(cuts) > degree or not 1 <= len(samples) <= degree + 1:
        return False
    limit = _limits()[0]
    for cut in cuts:
        if not _canonical(cut, limit):
            return False
    polynomials, index_of = _atom_polynomials(atoms, env)
    nonconstant = [polynomial for polynomial in polynomials if len(polynomial) > 1]
    split = _rests(nonconstant, cuts)
    if split is None:
        return False  # A cut point that is no root of an atom polynomial.
    master, factors = _product([rest for rest, _ in split])
    grid = cells.Cells(master, samples, cuts)
    count = grid.root_count
    numbers = [grid.locate(cut) for cut in cuts]  # The number k of the point alpha_k at each cut point.
    cut_points = set(numbers)  # The points that are cut points: rational.
    of = dict(zip(nonconstant, split))
    at_points, at_cells = [], []
    for polynomial in polynomials:
        if len(polynomial) < 2:
            sign = (polynomial[0] > 0) - (polynomial[0] < 0) if polynomial else 0
            at_points.append((sign,) * count)
            at_cells.append((sign,) * (count + 1))
            continue
        rest, at_cuts = of[polynomial]
        at_samples = grid.sample_signs(polynomial)
        if len(rest) < 2 or factors == 1:  # Its zeros are the cut points, or all points (module docstring, item 3).
            tp.charge(count)
            signs = list(at_samples[1:]) if len(rest) < 2 else [0] * count
            for position, k in enumerate(numbers):
                signs[k - 1] = at_cuts[position]
            at_points.append(tuple(signs))
        else:
            at_points.append(grid.root_signs(polynomial))
        at_cells.append(at_samples)
    decisive = quantifier == "exists"  # The body's value at a member that decides the claim.
    if root is not None:
        k = grid.locate(root)
        if _member_truth(formula, atoms, index_of, at_points, k - 1) != decisive:
            return False
        return k not in cut_points and not _rational_point(grid, k)
    tp.charge((2 * count + 1) * (1 + (len(atoms) - 1) // 16))  # One Boolean body per member, as body_cost charges.
    for k in range(count + 1):
        if _member_truth(formula, atoms, index_of, at_cells, k) == decisive:
            return False
    for k in range(1, count + 1):
        if _member_truth(formula, atoms, index_of, at_points, k - 1) == decisive:
            if domain == "R" or k in cut_points or _rational_point(grid, k):
                return False
    return True


def _rests(polynomials: list, cuts: tuple) -> list | None:
    """For each nonconstant atom polynomial A, (rest, signs): what remains of A with every cut point that is a root
    of it split off (cells.split_rational_roots, which verifies each root by exact evaluation and rejects a candidate
    that is none), and the signs of A at the cut points (0 at a root), each by exact evaluation. None when some cut
    point is a root of none of them. Without cut points nothing is split; with one polynomial every cut point must be
    its root, so all of them are its candidates and its signs there are 0; with several, exact evaluation sorts them."""
    if not cuts:
        return [(polynomial, ()) for polynomial in polynomials]
    if len(polynomials) == 1:
        return [(cells.split_rational_roots(polynomials[0], cuts)[1], (0,) * len(cuts))]
    used = [False] * len(cuts)
    split = []
    for polynomial in polynomials:
        tp.charge(1 + len(cuts))
        roots, signs = [], []
        for position, cut in enumerate(cuts):
            sign = _sign_at(polynomial, cut.numerator, cut.denominator)
            signs.append(sign)
            if not sign:
                roots.append(cut)
                used[position] = True
        split.append((cells.split_rational_roots(polynomial, tuple(roots))[1], tuple(signs)))
    return split if all(used) else None


def _product(rests: list) -> tuple[tuple[int, ...], int]:
    """(H, factors): H the product of the distinct primitive forms of the nonconstant rests ((1,) for none), whose
    real roots are those of the rests, and factors the number of those forms. cells.Cells takes the square-free part
    S of the polynomial it is given itself (its Sturm chain ends in a constant multiple of gcd(H, H'), module
    docstring of mathforge.certify.cells, item 1), so H goes in without a square-free pass of its own: when H is
    square-free, as it usually is, that pass would only repeat the chain's work. Each product is charged by
    trusted.upoly.mul, and a coefficient beyond max_integer_bits stops the check."""
    limit = _limits()[0]
    product = None
    seen = set()
    for rest in rests:
        if len(rest) < 2:
            continue
        tp.charge_gcd(tp.max_bits(rest), len(rest))
        factor = tp.primitive(rest)
        if factor in seen:
            continue
        seen.add(factor)
        product = factor if product is None else tp.mul(product, factor)
        if tp.max_bits(product) > limit:
            raise ResourceLimitError("Computation limit exceeded: integer bits")
    return ((1,) if product is None else product), len(seen)


def _canonical(value: object, limit: int) -> bool:
    """Whether value is a canonical Rational: exact int fields in lowest terms, a positive denominator, each within
    max_integer_bits (an integer as Rational(n, 1) is canonical here: cut points and samples are Rationals)."""
    if type(value) is not Rational:
        return False
    numerator, denominator = getattr(value, "numerator", None), getattr(value, "denominator", None)
    if type(numerator) is not int or type(denominator) is not int or denominator < 1:
        return False
    bits = max(numerator.bit_length(), denominator.bit_length())
    if bits > limit:
        return False
    if denominator == 1:
        return True
    tp.charge_gcd(bits)
    return gcd(numerator, denominator) == 1


def _atom_polynomials(atoms: list, env: list) -> tuple[list, list]:
    """(polynomials, index_of): the distinct sign-preserving integer forms of the sign atoms, and for each atom the
    index of its polynomial (None for a periodic atom)."""
    polynomials: list = []
    seen: dict = {}
    index_of: list = []
    for atom in atoms:
        if atom is None:
            index_of.append(None)
            continue
        polynomial = classes.sign_polynomial(atom[1], atom[2], env)
        position = seen.get(polynomial)
        if position is None:
            position = seen[polynomial] = len(polynomials)
            polynomials.append(polynomial)
        index_of.append(position)
    return polynomials, index_of


def _member_truth(formula: object, atoms: list, index_of: list, signs: list, k: int) -> bool:
    """The body's truth at member k of a column of signs (the points or the cells): each atom's relation read on the
    sign of its polynomial there."""
    values = [classes.holds(atom[0], signs[index_of[position]][k]) for position, atom in enumerate(atoms)]
    return classes.truth(formula, values)


def _sign_at(polynomial: tuple[int, ...], numerator: int, denominator: int) -> int:
    """The sign of an integer polynomial at numerator / denominator (denominator > 0), by exact evaluation, charged
    by the sizes of the coefficients and of the point before it runs, as mathforge.certify.cells charges its own."""
    if not polynomial:
        return 0
    length, bits = len(polynomial), tp.max_bits(polynomial)
    point_bits = max(numerator.bit_length(), denominator.bit_length())
    tp.charge(length * (bits >> 14))
    tp.charge_product(bits, point_bits, length)
    if denominator != 1:
        tp.charge_product(bits, length * point_bits, length)
    return tp.sign_at(polynomial, numerator, denominator)


def _rational_point(grid: object, k: int) -> bool:
    """Whether the point alpha_k of the cut, no cut point, is rational: the bisection on m / l of the module
    docstring (item 3), on the master polynomial S of the cut and its leading coefficient l."""
    master = grid.master
    if len(master) < 2:
        raise Refused("A point that is no cut point is a root of the master polynomial")
    lead = master[-1]
    lower, upper = grid.samples[k - 1], grid.samples[k]
    below = _sign_at(master, lower.numerator, lower.denominator)
    if not below or _sign_at(master, upper.numerator, upper.denominator) != -below:
        raise Refused("The master polynomial changes sign across a point that is no cut point")
    reach = lead + max([abs(coefficient) for coefficient in master[:-1]])
    tp.charge_product(lead.bit_length(), max(lower.numerator.bit_length(), lower.denominator.bit_length(),
                                             upper.numerator.bit_length(), upper.denominator.bit_length()), 2)
    low = max(lead * lower.numerator // lower.denominator + 1, -reach)  # The least m above l * rho_(k-1).
    high = min(-(-lead * upper.numerator // upper.denominator) - 1, reach)  # The greatest m below l * rho_k.
    while low <= high:
        tp.charge(1)
        middle = (low + high) // 2
        sign = _sign_at(master, middle, lead)
        if not sign:
            return True
        if sign == below:
            low = middle + 1
        else:
            high = middle - 1
    return False


# ---------------------------------------------------------------------------------------------------------------
# 4. integer_cells

def _integer_cells(quantifier: str, binders: tuple, body: object, cost: int, proved: bool, witness: tuple,
                   evidence: tuple) -> bool:
    if len(binders) != 1 or binders[0][4] not in ("Z", "N", "range"):
        return False
    name, low, high, _, domain = binders[0]
    if domain == "N":
        low = 0
    env: list = [None] * MAX_BINDERS
    formula, atoms, degree, moduli = classes.cells_formula(body, True, env)
    decisive = quantifier == "exists"
    limit, max_work = _limits()
    if (quantifier, proved) in AT_A_POINT:
        if domain != "range" or evidence or type(witness) is not tuple or len(witness) != 1:
            return False
        entry = witness[0]
        if type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not str or entry[0] != name:
            return False
        value = entry[1]
        if type(value) is not int or value.bit_length() > limit or not low <= value <= high:
            return False
        charge_points(1, cost)
        env[0] = value
        return evaluate(body, env) == decisive
    if witness or type(evidence) is not tuple or len(evidence) != 1:
        return False
    breakpoints = evidence[0]
    if type(breakpoints) is not tuple or len(breakpoints) > 2 * degree:
        return False
    previous = None  # At most 2 * MAX_CELL_DEGREE comparisons of bounded ints: not charged, like reading the claim.
    for breakpoint in breakpoints:
        if type(breakpoint) is not int or breakpoint.bit_length() > limit:
            return False
        if previous is not None and breakpoint <= previous:
            return False
        if low is not None and breakpoint < low or high is not None and breakpoint > high:
            return False
        previous = breakpoint
    gaps = _gaps(breakpoints, low, high)
    length = classes.period(moduli, max_work)
    points = len(breakpoints)
    for u, v in gaps:
        points += length if u is None or v is None else min(length, v - u + 1)
    charge_points(points, cost)  # Every point, before the first: ResourceLimitError when they cannot fit.
    polynomials, _ = _atom_polynomials(atoms, env)
    for polynomial in polynomials:
        if len(polynomial) < 2:
            continue
        square_free = polynomial if len(polynomial) == 2 else squarefree_part(polynomial)  # A line is square-free.
        for u, v in gaps:
            if not _root_free(square_free, u, v):
                return False
    holds = not decisive  # The body's value at every point when no point decides.
    for breakpoint in breakpoints:
        env[0] = breakpoint
        if evaluate(body, env) != holds:
            return False
    for u, v in gaps:
        if u is None and v is None:
            start, size = 0, length
        elif v is None:
            start, size = u, length
        elif u is None:
            start, size = v - length + 1, length
        else:
            start, size = u, min(length, v - u + 1)
        for n in range(start, start + size):
            env[0] = n
            if evaluate(body, env) != holds:
                return False
    return True


def _gaps(breakpoints: tuple, low: int | None, high: int | None) -> list:
    """The gaps (u, v) of the domain [low, high] (None for an infinite end) cut at the breakpoints: the maximal runs
    of its integers that are no breakpoint, u or v None when the run is unbounded; none for an empty range."""
    if low is not None and high is not None and low > high:
        return []
    edges = [None if low is None else low - 1, *breakpoints, None if high is None else high + 1]
    gaps = []
    for before, after in zip(edges, edges[1:]):
        u = None if before is None else before + 1
        v = None if after is None else after - 1
        if u is None or v is None or u <= v:
            gaps.append((u, v))
    return gaps


def _root_free(square_free: tuple[int, ...], u: int | None, v: int | None) -> bool:
    """Whether the square-free polynomial p, of degree >= 1, has no real root in the closed real interval [u, v] (an
    end None is infinite). A gap of one integer u = v needs p(u) != 0 alone. A line a x + b is monotone, so it has
    no root on [u, v] exactly when it has one nonzero sign at both ends, its sign at an infinite end being its limit
    there (that of a at plus infinity, of -a at minus infinity). Otherwise, with the Sturm chain
    p = f_0, f_1, ..., f_m of certify.upoly.sturm_chain: p(u) != 0 at a finite u (f_0 is p, so its sign is the first
    of the signs at u), and V(u) - V(v) = 0, the number of distinct real roots in (u, v] by Sturm's theorem, with
    V(t) the sign variations of the chain at t, zeros skipped, and at an infinite end the signs of the leading
    coefficients (reversed at minus infinity for an odd degree). Charged as certify.upoly.count_roots charges the
    same count: the chain's length once and each evaluation by trusted.upoly.sign_at."""
    if u is not None and u == v:
        return tp.sign_at(square_free, u, 1) != 0
    if len(square_free) == 2:  # A line is monotone: no root on [u, v] when its signs at both ends agree, nonzero.
        lower = _sign_at_infinity(square_free, False) if u is None else tp.sign_at(square_free, u, 1)
        upper = _sign_at_infinity(square_free, True) if v is None else tp.sign_at(square_free, v, 1)
        return lower != 0 and lower == upper
    chain = sturm_chain(square_free)
    tp.charge(sum([len(member) for member in chain]))
    if u is None:
        below = _variations([_sign_at_infinity(member, False) for member in chain])
    else:
        signs = [tp.sign_at(member, u, 1) for member in chain]
        if not signs[0]:
            return False
        below = _variations(signs)
    if v is None:
        above = _variations([_sign_at_infinity(member, True) for member in chain])
    else:
        above = _variations([tp.sign_at(member, v, 1) for member in chain])
    return below == above


def _sign_at_infinity(member: tuple[int, ...], positive: bool) -> int:
    """The sign of a nonzero polynomial at plus or minus infinity: its leading coefficient's, reversed at minus
    infinity when its degree is odd."""
    sign = 1 if member[-1] > 0 else -1
    return sign if positive or len(member) % 2 else -sign


def _variations(signs: list) -> int:
    """The sign changes along a list of signs, zeros skipped."""
    changes = previous = 0
    for sign in signs:
        if sign:
            if sign == -previous:
                changes += 1
            previous = sign
    return changes
