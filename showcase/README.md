# The MathForge showcase

A three.js page with three scenes of 16,384 points. MathForge computed every
point, and the page only draws them. A spark is amber while it is only computed
and turns violet when the independent checker has accepted it.

| Scene | Computed by |
| --- | --- |
| The first 16,384 primes on a Sacks spiral, with Euler's polynomial n² + n + 41 as the bright arm | `mf.is_prime`, `mf.logic.check_claim`, `mf.logic.bounded_search` |
| The 1,858 real roots of 841 quartics, which lie on the surface x⁴ − 5x² + y⁴ − 5y² + z⁴ − 5z² + 59/5 = 0 | `mf.real_roots` |
| The 16,384 odd coefficients of Pascal's pyramid, a Sierpinski tetrahedron | `mf.multinomial` |

## Open it

Open `index.html` in a browser. It loads three.js and two fonts from the web, so
it needs a connection. Drag to turn a scene, and use the buttons to move between
scenes or to pause. With reduced motion set in the system, the page shows each
scene finished and does not animate.

## Compute the points again

```sh
python showcase/build_data.py
```

The script calls MathForge from this checkout and writes `data.js`. The captions
quote what MathForge printed when the script ran. Coordinates are rounded for
drawing only; the surface's symmetries carry its roots to 16,384 points.

## Files

| File | What it is |
| --- | --- |
| `index.html` | The page: layout, the scenes and the drawing code |
| `data.js` | The points and caption facts, written by `build_data.py` |
| `build_data.py` | Computes the points with MathForge |
| `../assets/hero.webp` | The recording at the top of the main README |
| `../assets/hero.png` | A still frame, shown when the browser has no WebGL |
