# blaker-gaffke

**Blaker–Gaffke** two-sided confidence intervals for the mean of a discrete bounded random variable, together with a self-contained `gaffke_ci` implementation for arbitrary `k ≥ 1`.

- **Exact theory (real arithmetic):** For every discrete distribution `p ∈ Δₖ` and every `n ≥ 1`, the mathematical Blaker–Gaffke interval `I_BG(x)` reduces identically to Blaker's (2000) binomial interval at `k = 2`, satisfies `P_p(μ ∈ I_BG(X)) ≥ 1 − α`, and satisfies `I_BG(x) ⊆ I_G(x)` for every outcome `x` (strictly shorter on some outcomes, with equality possible on others).
- **Numerical implementation:** A standalone C99 shared library ([bg_engine.c](bg_engine.c)) and Python wrapper ([blaker_gaffke.py](blaker_gaffke.py)) executing in IEEE-754 double precision with explicit tri-state branch-and-bound verdicts (`BG_STATUS_EXCLUDED`, `BG_STATUS_WITNESS`, `BG_STATUS_UNRESOLVED`), leftmost-first continuous-`μ` exclusion sweeps, outward quantile brackets, symmetric upper-endpoint reflection, and exact-rational outward endpoint rescaling. Only `numpy` and the Python standard library are required (no `scipy` or external `gaffke` dependency).
- **Empirical performance:** On the exact enumeration designs of Abraham (2026) for `k = 3` and `k = 5` at `α = 0.05`, `I_BG` reduces lattice-averaged expected width by **6.4% to 13.9%** relative to Gaffke (and up to **16.8%** across `k ∈ {2, 3, 4, 5}`, `α ∈ {0.10, 0.05, 0.01}`), while maintaining lattice minimum coverage at least `1 − α`. On those discrete supports, Ming et al.'s (2026, arXiv:2607.18661v2, Proposition 4.5) distribution-free refinement gives zero shortening, and at most `0.0020%` on its own constructed three-point laws for `n ∈ {3, 5, 10}`.

See [paper/main.pdf](paper/main.pdf) ([paper/main.tex](paper/main.tex)) for the full manuscript and proofs, or [THEORY.md](THEORY.md) for a plain-Unicode summary. After building the library, install Matplotlib for the figures and run `python3 paper/reproduce.py`. The script computes the new results and includes eight published rows from [Abraham’s Table 1](https://arxiv.org/abs/2611.29512). Run `cd paper && tectonic main.tex` to rebuild the PDF.

## Build

```sh
clang -O3 -Wall -Wextra -Werror -pthread -fPIC -shared bg_engine.c -lm -o bg_engine.so
```

(On Linux, `gcc` with the same flags works as well.)

## Usage

```python
from blaker_gaffke import blaker_gaffke_ci, gaffke_ci

# 1 to 5 star ratings: counts = [1, 2, 4, 7, 6]
res = blaker_gaffke_ci([1, 2, 4, 7, 6], [1, 2, 3, 4, 5], alpha=0.05)
print(res["lower"], res["upper"], res["width_reduction_pct"])
print(res["stats"].sweep_adjustments, res["stats"].unresolved_boxes)

# Self-contained Gaffke CI works for any k >= 1 and any n >= 0
g = gaffke_ci([3, 5, 2], [1, 2, 3], alpha=0.05)
print(g["lower"], g["upper"])
```

## Verify

```sh
# Pure numpy-only suite (dependency isolation, floating edge cases, adversarial
# tri-state regressions, forced-LMI fuzzer, 15-config exhaustive lattice checks)
python3 test_blaker_gaffke.py

# Optional parity cross-check against scipy.special.betainc and louisabraham/gaffke
GAFFKE_SRC=/path/to/gaffke/python/src python3 test_blaker_gaffke.py --parity
```

## Scope and Limits

Keep the default `certify_islands=True` for inference. Pointwise bisection alone can miss accepted means and yield coverage below the nominal level. The parameter `tol` controls the sweep resolution. An unresolved interval can leave the endpoint farther than `tol` from its mathematical value.

For three to five categories the solver checks both orientations of the normalized support. A `ValueError` indicates that distinct values coincide in double precision after scaling. An overflowing support range is handled by rational rescaling. The former `stats.islands_found` field is now `stats.sweep_adjustments`. Each count represents an endpoint movement exceeding 1.5 times the tolerance.

- `blaker_gaffke_ci` supports `k ∈ {1, 2, 3, 4, 5}` distinct support values (`n ≥ 1` for `k = 2`; `n ≤ 256` for `k = 3, 4, 5`). Tested runtime regimes cover up to `n = 200` for `k ≤ 3`, `n = 40` for `k = 4`, and `n = 30` for `k = 5`.
- `gaffke_ci` supports arbitrary `k ≥ 1` and `n ≥ 0`. Use plain Gaffke for continuous bounded data, `k ≥ 6` distinct values, or large interior samples when the lower cost of the Gaffke calculation matters.
- Mathematical guarantees hold in exact real arithmetic; the C99/Python implementation runs in IEEE-754 double precision without interval-arithmetic verification of internal quadrature or floating-point sums. Unresolved branch-and-bound boxes are handled conservatively (never discarded as excluded) and tracked in `res["stats"].unresolved_boxes`; `res["stats"].sweep_adjustments` counts conservative sweep extensions rather than verified disconnected islands.
