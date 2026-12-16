# MathForge user guide

MathForge is a bounded, dependency-free exact mathematics core for Python
applications, with an optional local MCP adapter for agents. This is an alpha
release: verification is algorithmic checking, not formal proof. The optional
Lean bridge of v0.10 adds a formal check for the results of 41 operations: it
writes them as Lean 4 theorems, which Lean and Mathlib, a separate installation,
compile and audit.

## Start with a task

- [Solve your first problem](quickstart.md)
- [Use elementary analysis, complex algebra and discrete mathematics](v07-mathematics.md)
- [Use the v0.9 mathematics: number theory, roots and radicals, piecewise equations, interval sets, decimal digits, sums and power series, trigonometric integrals, matrix powers and eigenvectors, vectors, plane geometry, bivariate statistics and counting](v09-mathematics.md)
- [Factor polynomials and compute with real algebraic numbers](exact-algebra.md)
- [Read mathematical text](parsing.md)
- [Check mathematical claims: proved, refuted or no conclusion](claims.md)
- [Compute limits and analyze real functions](function-analysis.md)
- [Expand and differentiate multivariate polynomials](multivariate.md)
- [Inspect measured performance and reproduce benchmarks](performance.md)
- [Show exact results as text or LaTeX](formatting.md)
- [Check results with Lean 4 and read what Lean proved](lean.md)
- [Connect a local MCP client and call its area tools](mcp.md)
- [Choose a Python operation](api.md)
- [Find operations by mathematical area](areas.md)
- [Add an operation family to the registry](families.md)
- [Understand compatibility and limits](compatibility.md)

Operations belong to mathematical areas. Each area is a module that loads on first use, such as `mf.ntheory`
or `mf.discrete`, and the MCP adapter serves the operations of an area through one tool per group of areas, next
to a catalog that finds them. Results of operations added since v0.8 use mathematical JSON v6.
Version 0.8 also lowers the fixed cost of exact computation without changing values,
errors or v1–v5 documents; see [measured performance](performance.md).

The library separates **representing**, **solving**, and **verifying** an object.
A representable expression is not a promise that every operation supports it.
For example, `sqrt(2)` is exact, but polynomial calculus requires rational
coefficients. The API reference and capabilities metadata describe these limits.

The mathematical path is shared: text is parsed into existing MathForge objects,
the existing operations compute and check results, and independent presentation
helpers display them. Neither LaTeX nor explanatory text is mathematical evidence.
