"""The producer of the logic family (mathforge.areas.logic.claims): it evaluates claims, scans their ranges and decides
claims over infinite domains.

- evaluate: compile_formula and compile_term walk a claim tree once and build one closure per node, which evaluate
  the semantics that the docstring of mathforge.claims states; no source text is generated or executed.
- scan: the points of a head block in lexicographic order, charged by blocks of trusted.claims.BLOCK points; the
  first point that decides a quantifier (check_claim) or every point, counted (bounded_search).
- classes: the syntactic classes P, ZP, the sign and periodic atoms, RC and IC, the structural degree bounds and the
  polynomials of P terms.
- line: the real line cut at the real roots of integer polynomials: rationality of the roots, exact comparisons, the
  rational of least denominator in a cell, floors of roots, signs at roots and minimal polynomials.
- methods: polynomial_identity, real_cells and integer_cells.
- search: the bounded search, in a fixed order, for a point that decides a claim over an infinite domain.
- engine: produce(operation, args) of check_claim and bounded_search, which validates the arguments, tries the finite
  path and the methods in a fixed order, and builds the verdict, the scan or the record of a claim left without a
  conclusion.

The independent checker, mathforge.certify.logic.claims, never imports this package: it evaluates claims with its
own interpreter, and both charge their work by the shared cost model of mathforge.trusted.claims.
"""
