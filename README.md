# blaker-gaffke

Certified exact **Blaker–Gaffke** two-sided confidence intervals for the mean of a discrete bounded random variable (plus a self-contained `gaffke_ci` for arbitrary `k ≥ 1`).

- **Exact coverage:** `P_p(μ ∈ I_BG(X)) ≥ 1 − α` for every discrete distribution `p ∈ Δₖ` and every sample size `n`.
- **Zero trade-off vs Gaffke:** `I_BG(x) ⊆ I_Gaffke(x)` pointwise for *every* outcome `x`, never wider than Gaffke.
- **Shorter on discrete scales:** On `k = 2, 3, 4, 5` buckets (binary, NPS −1/0/+1, 4-point rubrics, 1–5 star ratings) and small-to-moderate `n`, cuts expected interval width by **6–17%** vs equal-tail Gaffke (reducing identically to Blaker's 2000 binomial interval at `k = 2`).
- **Self-contained:** Single C99 shared library ([bg_engine.c](bg_engine.c)) + Python wrapper ([blaker_gaffke.py](blaker_gaffke.py)) requiring only `numpy` and Python stdlib (no `scipy`, no external `gaffke` dependency).

See [paper/main.pdf](paper/main.pdf) ([paper/main.tex](paper/main.tex)) for the full paper and proofs, or [THEORY.md](THEORY.md) for a compact plain-Unicode summary. To regenerate every paper table and figure from scratch, run `python3 paper/reproduce.py`.

## Build

```sh
clang -O3 -Wall -Wextra -pthread -fPIC -shared bg_engine.c -lm -o bg_engine.so
```

(On Linux, `gcc` with the same flags works as well.)

## Usage

```python
from blaker_gaffke import blaker_gaffke_ci, gaffke_ci

# 1-5 star ratings: counts = [1, 2, 4, 7, 6]
res = blaker_gaffke_ci([1, 2, 4, 7, 6], [1, 2, 3, 4, 5], alpha=0.05)
print(res["lower"], res["upper"], res["width_reduction_pct"])

# Self-contained Gaffke CI works for any k >= 1 and any n >= 0
g = gaffke_ci([3, 5, 2], [1, 2, 3], alpha=0.05)
print(g["lower"], g["upper"])
```

## Verify

```sh
# Pure numpy-only suite (dependency isolation, edge cases, LMI fuzzer, 15-config exhaustive coverage)
python3 test_blaker_gaffke.py

# Optional parity cross-check against scipy.special.betainc and louisabraham/gaffke
GAFFKE_SRC=/path/to/gaffke/python/src python3 test_blaker_gaffke.py --parity
```

## Scope & Limits

- `blaker_gaffke_ci` supports `k ∈ {1, 2, 3, 4, 5}` distinct buckets (`n ≥ 1` unbounded for `k = 2`; `n ≤ 256` for `k = 3, 4, 5`).
- `gaffke_ci` supports arbitrary `k ≥ 1` and `n ≥ 0` (use it directly for continuous data, `k ≥ 6`, or large `n ≫ 100` where discrete two-sided savings vanish).
