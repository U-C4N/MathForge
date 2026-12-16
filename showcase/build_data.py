"""Compute the point sets of the MathForge showcase with MathForge itself.

Run from a checkout:  python showcase/build_data.py

It writes showcase/data.js, which showcase/index.html draws. Each of the three scenes has 16,384 points:

- primes:  the first 16,384 primes, each found by mf.is_prime;
- roots:   real roots of quartics z^4 - 5 z^2 + c for rational c, each isolated by mf.real_roots, which together trace
           the surface x^4 - 5 x^2 + y^4 - 5 y^2 + z^4 - 5 z^2 + 59/5 = 0;
- pyramid: the odd trinomial coefficients of Pascal's pyramid, each computed by mf.multinomial.

The captions quote what MathForge printed when this script ran. Coordinates are rounded for drawing only.
"""
from __future__ import annotations

import base64
import json
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import mathforge as mf  # noqa: E402
from mathforge.formal import to_lean  # noqa: E402

POINTS = 16384
LAYERS = 128        # Pascal's pyramid: layers n = 0..127 hold 4^7 = 16,384 odd coefficients
GRID = 12           # the surface is sampled where x and y are multiples of 1/12
REACH = 28          # ... up to 28/12; the surface ends near 2.27
SCALE = 12000       # stored coordinate = round(coordinate * SCALE), a 16-bit integer
CLAIM = "forall n in 0..40: is_prime(n^2 + n + 41)"
ARM = "forall n in 0..424: is_prime(n^2 + n + 41)"


def encode(fmt: str, values) -> str:
    return base64.b64encode(struct.pack(f"<{len(values)}{fmt}", *values)).decode("ascii")


def first_primes() -> list[int]:
    found, n = [], 2
    while len(found) < POINTS:
        if mf.is_prime(n):
            found.append(n)
        n += 1
    return found


def odd_trinomials() -> tuple[list[int], int]:
    cells, computed = [], 0
    for n in range(LAYERS):
        for i in range(n + 1):
            for j in range(n + 1 - i):
                computed += 1
                if mf.multinomial((i, j, n - i - j)) % 2:
                    cells += (i, j, n - i - j)
    return cells, computed


def as_float(root) -> float:
    return float(mf.render_text(mf.numeric.digits(root, 6)).rstrip("."))


def surface() -> tuple[list[int], int, int]:
    z = mf.symbol("z")
    rational = mf.Rational
    quartics = roots_found = 0
    points = set()
    for a in range(REACH + 1):
        for b in range(REACH + 1):
            x, y = rational(a, GRID), rational(b, GRID)
            c = x**4 - 5 * x**2 + y**4 - 5 * y**2 + rational(59, 5)
            records = mf.real_roots(z**4 - 5 * z**2 + c, z)
            quartics += 1
            roots_found += len(records)
            for record in records:
                height = as_float(record.root)
                if height < 0:
                    continue
                # The surface is unchanged by sign changes and by permutations of x, y and z.
                for sx in (1, -1):
                    for sy in (1, -1):
                        for sz in (1, -1):
                            p = (sx * a / GRID, sy * b / GRID, sz * height)
                            for q in (p, (p[2], p[0], p[1]), (p[1], p[2], p[0])):
                                points.add(tuple(round(v * SCALE) for v in q))
    chosen = sorted(points)
    random.Random(2026).shuffle(chosen)
    if len(chosen) < POINTS:
        raise SystemExit(f"the surface has only {len(chosen)} points; raise GRID")
    return [v for point in chosen[:POINTS] for v in point], quartics, roots_found


def main() -> int:
    primes = first_primes()
    cells, computed = odd_trinomials()
    if len(cells) != 3 * POINTS:
        raise SystemExit(f"expected {POINTS} odd coefficients, found {len(cells) // 3}")
    coordinates, quartics, roots_found = surface()
    verdict = mf.logic.check_claim(mf.parse_claim(CLAIM))
    arm = mf.logic.bounded_search(mf.parse_claim(ARM))
    theorem = to_lean(mf.operations.is_prime(1601)).source()
    lean = " ".join(theorem[theorem.index("theorem"):theorem.index("#print")].split())
    data = {
        "version": mf.__version__,
        "points": POINTS,
        "primes": {
            "data": encode("I", primes),
            "last": primes[-1],
            "claim": CLAIM,
            "verdict": mf.render_text(verdict).split(":")[0],
            "counterexample": dict(verdict.witness)["n"],
            "arm": {"points": arm.points, "holding": arm.holding},
            "lean": lean,
        },
        "roots": {"data": encode("h", coordinates), "scale": SCALE, "quartics": quartics, "roots": roots_found},
        "pyramid": {"data": encode("B", cells), "layers": LAYERS, "coefficients": computed},
    }
    text = ("// Computed by showcase/build_data.py with MathForge " + mf.__version__ + ". Do not edit by hand.\n"
            "window.MATHFORGE_SHOW = " + json.dumps(data, indent=1, sort_keys=True) + ";\n")
    target = Path(__file__).with_name("data.js")
    target.write_text(text, encoding="ascii", newline="\n")
    print(f"{target.name}: {len(text)} bytes; primes up to {primes[-1]}; {quartics} quartics with {roots_found} real "
          f"roots; {computed} trinomial coefficients; verdict: {data['primes']['verdict']}; Lean: {lean}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
