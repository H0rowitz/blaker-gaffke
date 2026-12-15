"""Reproduce all tables, numerical examples, and vector PDF figures for the Blaker-Gaffke paper.

Run from the repository root after compiling bg_engine.so:
    python paper/reproduce.py

Writes:
    paper/results.json        - frozen numerical results for every table & figure
    paper/table_louis.tex     - direct extension of Abraham (2026) Table 1 (k = 3; n = 5, 10, 30)
    paper/table_multik.tex    - multi-k (k = 2..5), multi-alpha exact verification table
    paper/table_runtime.tex   - certified wall-clock runtimes & solver counts
    paper/fig_island.pdf      - concrete k = 3 disconnected Blaker acceptance island curve
    paper/fig_width_vs_n.pdf  - expected width reduction vs sample size n (scope boundary)
    paper/fig_runtime.pdf     - certified runtime scaling across k = 2, 3, 4, 5
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import blaker_gaffke as bg
from blaker_gaffke import blaker_gaffke_ci, gaffke_ci
from test_blaker_gaffke import all_counts, log_multinomial_coeffs, probs_matrix


# ── Helpers ──────────────────────────────────────────────────────────────────


def _solve_one_outcome(args):
    c, v, alpha, tol = args
    r = blaker_gaffke_ci(c, v, alpha=alpha, tol=tol, certify_islands=True)
    return (
        r["lower"], r["upper"], r["gaffke_lower"], r["gaffke_upper"],
        r["elapsed_ms"], r["stats"].islands_found,
    )


def evaluate_design(
    label: str,
    v_list: list[float],
    n: int,
    alpha: float,
    ver_step: int,
    tol: float | None = None,
    workers: int = 1,
) -> dict:
    v = np.asarray(v_list, dtype=np.float64)
    k = len(v)
    cnts = all_counts(n, k)
    lcf = log_multinomial_coeffs(cnts)
    M = len(cnts)

    t0 = time.perf_counter()
    if workers > 1 and M >= 100:
        tasks = [(cnts[i], v, alpha, tol) for i in range(M)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_solve_one_outcome, tasks, chunksize=max(1, M // (workers * 4))))
    else:
        rows = [_solve_one_outcome((cnts[i], v, alpha, tol)) for i in range(M)]
    wall_s = time.perf_counter() - t0

    arr = np.asarray(rows, dtype=np.float64)
    lo, hi, glo, ghi, times, isls = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]

    max_subset_viol = float(max(np.max(glo - lo), np.max(hi - ghi)))
    assert max_subset_viol <= 1e-11, f"Subset violation on {label}: {max_subset_viol}"

    P_ver = all_counts(ver_step, k).astype(np.float64) / float(ver_step)
    pr_ver = probs_matrix(cnts, lcf, P_ver)
    mus_ver = P_ver @ v

    cov_bg = (pr_ver * ((lo[None, :] <= mus_ver[:, None] + 1e-12) & (mus_ver[:, None] <= hi[None, :] + 1e-12))).sum(axis=1)
    cov_g = (pr_ver * ((glo[None, :] <= mus_ver[:, None] + 1e-12) & (mus_ver[:, None] <= ghi[None, :] + 1e-12))).sum(axis=1)

    ew_bg = float((pr_ver @ (hi - lo)).mean())
    ew_g = float((pr_ver @ (ghi - glo)).mean())
    gain_pct = 100.0 * (ew_bg / ew_g - 1.0)
    min_cov = float(cov_bg.min())
    g_min_cov = float(cov_g.min())
    assert min_cov >= 1.0 - alpha - 1e-9, f"Coverage violation on {label}: {min_cov} < {1 - alpha}"

    out = {
        "label": label, "k": k, "v": v_list, "n": n, "alpha": alpha, "M": M,
        "ver_step": ver_step, "ver_pts": len(P_ver),
        "min_cov": min_cov, "mean_cov": float(cov_bg.mean()),
        "gaffke_min_cov": g_min_cov, "gaffke_mean_cov": float(cov_g.mean()),
        "mean_width": ew_bg, "gaffke_mean_width": ew_g,
        "gain_pct": gain_pct,
        "strictly_shorter_pct": 100.0 * float(((hi - lo) < (ghi - glo) - 1e-5).mean()),
        "max_outcome_gain_pct": 100.0 * float(np.min((hi - lo) / np.maximum(ghi - glo, 1e-12) - 1.0)),
        "max_subset_viol": max_subset_viol,
        "islands_found": int(isls.sum()),
        "outcomes_with_islands": int((isls > 0).sum()),
        "median_ms": float(np.median(times)),
        "mean_ms": float(np.mean(times)),
        "wall_s": round(wall_s, 2),
    }
    print(
        f"  {label:<18} α={alpha:4.2f} M={M:4d} ({len(P_ver):4d}p) | "
        f"MinCov={min_cov:.4f} (G={g_min_cov:.4f}) | "
        f"MeanW={ew_bg:.4f} vs {ew_g:.4f} ({gain_pct:+6.2f}%) | "
        f"isl={out['islands_found']:3d} | med={out['median_ms']:5.1f}ms ({wall_s:.1f}s)"
    )
    return out


# ── Experiment 3: Concrete 2-bucket-only adversary counterexample ────────────


def run_two_bucket_counterexample() -> dict:
    """Prove guarding only 2-bucket boundary vertices of S(mu) breaks 1 - alpha coverage on k = 3."""
    v = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    n, alpha = 10, 0.05
    cnts = all_counts(n, 3)
    lcf = log_multinomial_coeffs(cnts)
    M = len(cnts)
    lib = bg._LIB
    a_buf = np.empty(n + 1, dtype=np.int64)
    b_buf = np.empty(n + 1, dtype=np.int64)

    def gamma_2bucket(c: np.ndarray, mu: float) -> tuple[float, float, float]:
        p_lo, p_hi = bg._gaffke_p_lo_hi(c, v, mu)
        t_obs = min(p_lo, p_hi)
        if t_obs <= 0.5 * alpha:
            return 0.0, 0.0, 0.0
        lib.trace_staircases_k3_c(n, bg._dp(v), mu, mu, t_obs, bg._ip(a_buf), bg._ip(b_buf))
        p1m = max(0.0, min(1.0, min(mu / v[1], (1.0 - mu) / (1.0 - v[1]))))
        # Boundary vertices of S(mu) are p1 = 0 (buckets {0,2}) and p1 = p1m (buckets {0,1} or {1,2})
        f0 = float(lib.eval_prob_grad_k3_c(n, float(v[1]), mu, 0.0, bg._ip(a_buf), bg._ip(b_buf), None, None))
        fm = float(lib.eval_prob_grad_k3_c(n, float(v[1]), mu, p1m, bg._ip(a_buf), bg._ip(b_buf), None, None))
        # Also evaluate interior p1 on fine grid to find true sup
        grid_p1 = np.linspace(0.0, p1m, 81)
        f_int = [float(lib.eval_prob_grad_k3_c(n, float(v[1]), mu, float(p1), bg._ip(a_buf), bg._ip(b_buf), None, None))
                 for p1 in grid_p1]
        best_i = int(np.argmax(f_int))
        return max(f0, fm), float(f_int[best_i]), float(grid_p1[best_i])

    lo_2b = np.empty(M)
    hi_2b = np.empty(M)
    for i, c in enumerate(cnts):
        g = gaffke_ci(c, v, alpha=alpha)
        mean = float(c @ v) / n
        # Lower endpoint under 2-bucket-only acceptability
        if c[1:].sum() == 0:
            lo_2b[i] = 0.0
        else:
            mus = np.linspace(g["lower"], mean, 401)
            lo_2b[i] = mean
            for m in mus:
                g2b, _, _ = gamma_2bucket(c, float(m))
                if g2b > alpha:
                    lo_2b[i] = float(m)
                    break
        # Upper endpoint by reflection
        c_ref = c[::-1]
        if c_ref[1:].sum() == 0:
            hi_2b[i] = 1.0
        else:
            mus = np.linspace(1.0 - g["upper"], 1.0 - mean, 401)
            u_ref = 1.0 - mean
            for m in mus:
                g2b, _, _ = gamma_2bucket(c_ref, float(m))
                if g2b > alpha:
                    u_ref = float(m)
                    break
            hi_2b[i] = 1.0 - u_ref

    P_ver = all_counts(80, 3).astype(np.float64) / 80.0
    pr_ver = probs_matrix(cnts, lcf, P_ver)
    mus_ver = P_ver @ v
    cov_2b = (pr_ver * ((lo_2b[None, :] <= mus_ver[:, None] + 1e-12) & (mus_ver[:, None] <= hi_2b[None, :] + 1e-12))).sum(axis=1)
    worst_idx = int(np.argmin(cov_2b))
    p_worst = P_ver[worst_idx]
    min_cov_2b = float(cov_2b[worst_idx])

    # Find an explicit (x, mu) pair where max_{2-bucket} <= 0.05 < P_{p_int}(R)
    best_gap = None
    for c in cnts:
        if c[0] == 0 or c[2] == 0:
            continue
        g = gaffke_ci(c, v, alpha=alpha)
        for mu in np.linspace(g["lower"] + 0.002, min(0.5, float(c @ v) / n), 40):
            g2b, gfull, p1_star = gamma_2bucket(c, float(mu))
            if g2b <= alpha and gfull > alpha + 0.005:
                gap = gfull - g2b
                if best_gap is None or gap > best_gap["gap"]:
                    p2_star = float(mu - 0.5 * p1_star)
                    p0_star = float(1.0 - p1_star - p2_star)
                    best_gap = {
                        "counts": [int(x) for x in c],
                        "mu": float(mu),
                        "gamma_2bucket": g2b,
                        "gamma_full": gfull,
                        "gap": gap,
                        "p_interior": [p0_star, p1_star, p2_star],
                    }

    res = {
        "k": 3, "v": [0.0, 0.5, 1.0], "n": n, "alpha": alpha,
        "min_cov_2bucket_only": min_cov_2b,
        "worst_p": [float(x) for x in p_worst],
        "worst_mu": float(p_worst @ v),
        "frac_simplex_below_nominal": float((cov_2b < 1.0 - alpha - 1e-9).mean()),
        "explicit_example": best_gap,
    }
    print(
        f"  2-bucket counterexample (k=3, n=10): min_cov={min_cov_2b:.4f} at p={res['worst_p']} "
        f"(frac below 0.95: {100*res['frac_simplex_below_nominal']:.1f}%)"
    )
    if best_gap:
        print(
            f"  Explicit pair: x={best_gap['counts']}, μ={best_gap['mu']:.4f}: "
            f"max_2bucket={best_gap['gamma_2bucket']:.4f} ≤ 0.05 < P_interior={best_gap['gamma_full']:.4f} "
            f"at p={[round(x, 3) for x in best_gap['p_interior']]}"
        )
    return res


# ── Experiment 4: Concrete Disconnected Blaker Acceptance Island Curve ───────


def run_island_curve() -> dict:
    """Find a crisp k = 3, n = 10, alpha = 0.05 Blaker acceptance island and trace gamma(x; mu)."""
    v = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    n, alpha = 10, 0.05
    cnts = all_counts(n, 3)
    lib = bg._LIB
    a_buf = np.empty(n + 1, dtype=np.int64)
    b_buf = np.empty(n + 1, dtype=np.int64)

    # Pick the outcome with the widest certified island gap (lo_fast - lo_cert)
    best_cand = None
    for c in cnts:
        r_cert = blaker_gaffke_ci(c, v, alpha=alpha, tol=1e-4, certify_islands=True)
        if r_cert["stats"].islands_found == 0:
            continue
        r_fast = blaker_gaffke_ci(c, v, alpha=alpha, tol=1e-4, certify_islands=False)
        gap_lo = r_fast["lower"] - r_cert["lower"]
        if gap_lo > 1e-3 and (best_cand is None or gap_lo > best_cand["gap_lo"]):
            best_cand = {
                "counts": [int(x) for x in c],
                "gaffke_lower": r_cert["gaffke_lower"],
                "cert_lower": r_cert["lower"],
                "naive_lower": r_fast["lower"],
                "gap_lo": gap_lo,
            }
    assert best_cand is not None, "Expected at least one k=3 n=10 outcome with a lower island"

    c = np.asarray(best_cand["counts"], dtype=np.int64)
    mu_min = max(0.0, best_cand["gaffke_lower"] - 0.004)
    mu_max = best_cand["naive_lower"] + 0.012
    mus = np.linspace(mu_min, mu_max, 500)
    gammas = np.empty(len(mus))
    gamma_2b = np.empty(len(mus))

    for idx, mu in enumerate(mus):
        p_lo, p_hi = bg._gaffke_p_lo_hi(c, v, float(mu))
        t_obs = min(p_lo, p_hi)
        lib.trace_staircases_k3_c(n, bg._dp(v), float(mu), float(mu), t_obs, bg._ip(a_buf), bg._ip(b_buf))
        p1m = max(0.0, min(1.0, min(float(mu) / v[1], (1.0 - float(mu)) / (1.0 - v[1]))))
        p1s = np.linspace(0.0, p1m, 121)
        vals = [float(lib.eval_prob_grad_k3_c(n, float(v[1]), float(mu), float(p1), bg._ip(a_buf), bg._ip(b_buf), None, None))
                for p1 in p1s]
        gammas[idx] = max(vals)
        gamma_2b[idx] = max(vals[0], vals[-1])

    best_cand["v"] = [0.0, 0.5, 1.0]
    best_cand["n"] = n
    best_cand["alpha"] = alpha
    best_cand["mus"] = [float(x) for x in mus]
    best_cand["gammas"] = [float(x) for x in gammas]
    best_cand["gamma_2b"] = [float(x) for x in gamma_2b]
    print(
        f"  Blaker island example: x={best_cand['counts']}, "
        f"g_lo={best_cand['gaffke_lower']:.5f}, cert_lo={best_cand['cert_lower']:.5f}, "
        f"naive_bisect_lo={best_cand['naive_lower']:.5f} (island gap={best_cand['gap_lo']:.5f})"
    )
    return best_cand


# ── Experiment 5: Width reduction vs n (scope boundary) + 1-5 star example ───


def run_width_vs_n_and_example() -> dict:
    rng = np.random.default_rng(20261215)
    alpha = 0.05
    curves = {}

    # Evaluate expected width reduction at a representative interior distribution p (uniform over k buckets)
    specs = [
        ("k=2", [0.0, 1.0], [5, 10, 20, 30, 50, 75, 100, 150, 200], 1e-4),
        ("k=3", [0.0, 0.5, 1.0], [5, 10, 20, 30, 50, 75, 100, 150, 200], 2e-4),
        ("k=4", [0.0, 1 / 3, 2 / 3, 1.0], [5, 10, 15, 20, 30, 40], 4e-4),
        ("k=5", [0.0, 0.25, 0.5, 0.75, 1.0], [5, 10, 15, 20, 30], 5e-4),
    ]
    for label, v_list, ns, tol in specs:
        v = np.asarray(v_list, dtype=np.float64)
        k = len(v)
        p_unif = np.full(k, 1.0 / k)
        pts = []
        for n in ns:
            if k == 2:
                # Exact enumeration for k = 2
                cnts = all_counts(n, 2)
                lcf = log_multinomial_coeffs(cnts)
                pr = probs_matrix(cnts, lcf, p_unif[None, :])[0]
                w_bg, w_g = 0.0, 0.0
                for i, c in enumerate(cnts):
                    if pr[i] < 1e-12:
                        continue
                    r = blaker_gaffke_ci(c, v, alpha=alpha, tol=tol)
                    w_bg += pr[i] * (r["upper"] - r["lower"])
                    w_g += pr[i] * (r["gaffke_upper"] - r["gaffke_lower"])
                pct = 100.0 * (w_bg / w_g - 1.0)
            else:
                n_mc = 120 if (k == 3 or n <= 15) else (40 if k == 4 else (20 if n <= 20 else 10))
                draws = rng.multinomial(n, p_unif, size=n_mc)
                uniq, mult = np.unique(draws, axis=0, return_counts=True)
                w_bg, w_g = 0.0, 0.0
                for c, w in zip(uniq, mult):
                    r = blaker_gaffke_ci(c, v, alpha=alpha, tol=tol, certify_islands=True)
                    w_bg += w * (r["upper"] - r["lower"])
                    w_g += w * (r["gaffke_upper"] - r["gaffke_lower"])
                pct = 100.0 * (w_bg / w_g - 1.0)
            pts.append({"n": n, "gain_pct": pct})
            print(f"  width_vs_n {label} n={n:3d} -> {pct:+6.2f}%")
        curves[label] = pts

    # Concrete 1-5 star ratings worked example: counts = [1, 2, 4, 7, 6], n = 20, alpha = 0.05
    c_ex = np.array([1, 2, 4, 7, 6], dtype=np.int64)
    v_ex = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    n_ex = int(c_ex.sum())
    mean_ex = float(c_ex @ v_ex) / n_ex
    sd_mle = math.sqrt(float(c_ex @ (v_ex - mean_ex) ** 2) / n_ex)
    sd_unb = math.sqrt(float(c_ex @ (v_ex - mean_ex) ** 2) / (n_ex - 1))
    z95 = 1.959963984540054
    t19_95 = 2.093024054408263  # Student t_{19, 0.975}
    span = 4.0
    hoeff_h = span * math.sqrt(math.log(2.0 / 0.05) / (2.0 * n_ex))
    # Anderson (1969) one-sided DKW band (alpha/2 per side) on [1, 5]
    eps_dkw = math.sqrt(math.log(2.0 / 0.05) / (2.0 * n_ex))
    v_unit = (v_ex - 1.0) / span
    gaps = np.diff(np.append(v_unit, 1.0))
    cum_hi = np.cumsum(c_ex) / n_ex
    and_hi = 1.0 + span * (1.0 - float((np.maximum(cum_hi - eps_dkw, 0.0) * gaps).sum()))
    v_rev = 1.0 - v_unit[::-1]
    gaps_rev = np.diff(np.append(v_rev, 1.0))
    cum_lo = np.cumsum(c_ex[::-1]) / n_ex
    and_lo = 1.0 + span * float((np.maximum(cum_lo - eps_dkw, 0.0) * gaps_rev).sum())

    r_bg = blaker_gaffke_ci(c_ex, v_ex, alpha=0.05, tol=2e-4, certify_islands=True)
    worked = {
        "counts": [int(x) for x in c_ex],
        "values": [float(x) for x in v_ex],
        "n": n_ex, "mean": mean_ex, "alpha": 0.05,
        "intervals": [
            {"method": "Blaker-Gaffke (exact)", "lower": r_bg["lower"], "upper": r_bg["upper"], "valid": True},
            {"method": "Gaffke (exact)", "lower": r_bg["gaffke_lower"], "upper": r_bg["gaffke_upper"], "valid": True},
            {"method": "Anderson (exact)", "lower": and_lo, "upper": and_hi, "valid": True},
            {"method": "Hoeffding (exact)", "lower": max(1.0, mean_ex - hoeff_h), "upper": min(5.0, mean_ex + hoeff_h), "valid": True},
            {"method": "Student t (invalid)", "lower": max(1.0, mean_ex - t19_95 * sd_unb / math.sqrt(n_ex)), "upper": min(5.0, mean_ex + t19_95 * sd_unb / math.sqrt(n_ex)), "valid": False},
            {"method": "Wald (invalid)", "lower": max(1.0, mean_ex - z95 * sd_mle / math.sqrt(n_ex)), "upper": min(5.0, mean_ex + z95 * sd_mle / math.sqrt(n_ex)), "valid": False},
        ],
        "bg_elapsed_ms": r_bg["elapsed_ms"],
        "width_reduction_pct": r_bg["width_reduction_pct"],
    }
    return {"curves": curves, "worked_example": worked}


# ── Experiment 6: Certified runtime scaling benchmark ────────────────────────


def run_runtime_benchmark() -> list[dict]:
    cases = [
        ("k=2, n=20",   [6, 14],              [0.0, 1.0]),
        ("k=2, n=200",  [60, 140],            [0.0, 1.0]),
        ("k=3, n=20",   [2, 5, 13],           [0.0, 0.5, 1.0]),
        ("k=3, n=50",   [5, 12, 33],          [0.0, 0.5, 1.0]),
        ("k=3, n=100",  [10, 25, 65],         [0.0, 0.5, 1.0]),
        ("k=3, n=200",  [20, 50, 130],        [0.0, 0.5, 1.0]),
        ("k=4, n=10",   [1, 1, 2, 6],         [0.0, 1 / 3, 2 / 3, 1.0]),
        ("k=4, n=20",   [2, 3, 5, 10],        [0.0, 1 / 3, 2 / 3, 1.0]),
        ("k=4, n=40",   [4, 6, 10, 20],       [0.0, 1 / 3, 2 / 3, 1.0]),
        ("k=5, n=5",    [0, 1, 1, 1, 2],      [0.0, 0.25, 0.5, 0.75, 1.0]),
        ("k=5, n=10",   [1, 1, 2, 3, 3],      [0.0, 0.25, 0.5, 0.75, 1.0]),
        ("k=5, n=15",   [1, 2, 3, 4, 5],      [0.0, 0.25, 0.5, 0.75, 1.0]),
        ("k=5, n=20",   [1, 2, 4, 6, 7],      [0.0, 0.25, 0.5, 0.75, 1.0]),
        ("k=5, n=25",   [2, 3, 5, 7, 8],      [0.0, 0.25, 0.5, 0.75, 1.0]),
        ("k=5, n=30",   [2, 4, 6, 8, 10],     [0.0, 0.25, 0.5, 0.75, 1.0]),
    ]
    rows = []
    for label, c, v in cases:
        # Warm up once on small cases, then take median of 3 (or 1 for slow k=5 n>=25)
        reps = 1 if (len(v) == 5 and sum(c) >= 25) else 3
        cert_runs = [blaker_gaffke_ci(c, v, alpha=0.05, certify_islands=True) for _ in range(reps)]
        fast_runs = [blaker_gaffke_ci(c, v, alpha=0.05, certify_islands=False) for _ in range(reps)]
        r = cert_runs[0]
        cert_ms = float(np.median([x["elapsed_ms"] for x in cert_runs]))
        fast_ms = float(np.median([x["elapsed_ms"] for x in fast_runs]))
        row = {
            "label": label, "k": len(v), "n": int(sum(c)), "counts": c,
            "cert_ms": cert_ms, "fast_ms": fast_ms,
            "width_reduction_pct": r["width_reduction_pct"],
            "ub_evals": r["stats"].ub_evals, "cert_boxes": r["stats"].cert_boxes,
            "islands": r["stats"].islands_found,
            "lower": r["lower"], "upper": r["upper"],
            "gaffke_lower": r["gaffke_lower"], "gaffke_upper": r["gaffke_upper"],
        }
        rows.append(row)
        print(f"  {label:<12} | cert={cert_ms:7.1f}ms fast={fast_ms:6.1f}ms | {r['width_reduction_pct']:+6.2f}% | ub={r['stats'].ub_evals}")
    return rows


# ── LaTeX Table Generators ───────────────────────────────────────────────────


def write_latex_tables(results: dict):
    # Table 1: Direct drop-in extension of Abraham (2026) Table 1 (k = 3, v = (0, 0.5, 1), alpha = 0.05)
    louis_map = {r["label"]: r for r in results["louis_designs"]}
    bg5, bg10, bg30 = louis_map["k3_n5"], louis_map["k3_n10"], louis_map["k3_n30"]
    # Baseline published values from Abraham (2026), arXiv:2611.29512 Table 1 (exact same 3321-point lattice)
    tex_louis = (
        r"\begin{tabular}{lrrrrrr}" + "\n"
        r"\toprule" + "\n"
        r"& \multicolumn{3}{c}{Minimum coverage} & \multicolumn{3}{c}{Mean expected width} \\" + "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\n"
        r"Interval & $n = 5$ & $10$ & $30$ & $5$ & $10$ & $30$ \\" + "\n"
        r"\midrule" + "\n"
        f"\\textbf{{Blaker--Gaffke}} & {bg5['min_cov']:.3f} & {bg10['min_cov']:.3f} & {bg30['min_cov']:.3f} "
        f"& \\textbf{{{bg5['mean_width']:.3f}}} & \\textbf{{{bg10['mean_width']:.3f}}} & \\textbf{{{bg30['mean_width']:.3f}}} \\\\\n"
        f"Gaffke & {bg5['gaffke_min_cov']:.3f} & {bg10['gaffke_min_cov']:.3f} & {bg30['gaffke_min_cov']:.3f} "
        f"& {bg5['gaffke_mean_width']:.3f} & {bg10['gaffke_mean_width']:.3f} & {bg30['gaffke_mean_width']:.3f} \\\\\n"
        r"Betting$^{*}$ & 0.991 & 0.982 & 0.946 & 0.797 & 0.592 & 0.323 \\" + "\n"
        r"Anderson & 0.991 & 0.992 & 0.991 & 0.802 & 0.648 & 0.426 \\" + "\n"
        r"Hoeffding & 0.991 & 0.992 & 0.991 & 0.878 & 0.728 & 0.470 \\" + "\n"
        r"Empirical Bernstein & 1.000 & 1.000 & 1.000 & 1.000 & 1.000 & 0.847 \\" + "\n"
        r"\midrule" + "\n"
        r"Student $t$ & 0.061 & 0.118 & 0.314 & 0.619 & 0.451 & 0.251 \\" + "\n"
        r"Wald & 0.061 & 0.118 & 0.314 & 0.454 & 0.378 & 0.237 \\" + "\n"
        r"Profile likelihood & 0.446 & 0.477 & 0.493 & 0.474 & 0.377 & 0.236 \\" + "\n"
        r"Bayes (Jeffreys) & 0.000 & 0.000 & 0.000 & 0.490 & 0.377 & 0.234 \\" + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_louis.tex").write_text(tex_louis)

    # Table 2: Multi-k, multi-alpha exact verification table
    rows = []
    for r in results["multik_table"]:
        v_desc = {
            2: r"$\{0, 1\}$",
            3: r"$\{0, \tfrac12, 1\}$" if abs(r["v"][1] - 0.5) < 1e-6 else r"$\{0, 0.1, 1\}$",
            4: r"$\{0, \tfrac13, \tfrac23, 1\}$",
            5: r"$\{0, \tfrac14, \tfrac12, \tfrac34, 1\}$",
        }[r["k"]]
        rows.append(
            f"{r['k']} & {v_desc} & {r['n']} & {r['alpha']:.2f} & {r['M']} & "
            f"{r['min_cov']:.4f} & {r['gaffke_min_cov']:.4f} & "
            f"{r['mean_width']:.4f} & {r['gaffke_mean_width']:.4f} & "
            f"${r['gain_pct']:+.2f}\\%$ & {r['islands_found']} & {r['median_ms']:.1f} \\\\"
        )
    tex_mk = (
        r"\begin{tabular}{clrrrrrrrrrr}" + "\n"
        r"\toprule" + "\n"
        r"$k$ & Support $v$ & $n$ & $\alpha$ & $M$ & $\mathrm{Cov}_{\mathrm{BG}}$ & $\mathrm{Cov}_{\mathrm{G}}$ & "
        r"$\bar{W}_{\mathrm{BG}}$ & $\bar{W}_{\mathrm{G}}$ & Gain & Isl. & Med.\ ms \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_multik.tex").write_text(tex_mk)

    # Table 3: Certified runtime table
    r_rows = []
    for r in results["runtime_bench"]:
        cnt_str = "(" + ",".join(str(x) for x in r["counts"]) + ")"
        r_rows.append(
            f"{r['k']} & {r['n']} & \\texttt{{{cnt_str}}} & "
            f"${r['width_reduction_pct']:+.2f}\\%$ & {r['ub_evals']:,} & "
            f"{r['fast_ms']:.1f} & {r['cert_ms']:.1f} \\\\"
        )
    tex_rt = (
        r"\begin{tabular}{rrlrrrr}" + "\n"
        r"\toprule" + "\n"
        r"$k$ & $n$ & Sample $x$ & Width $\Delta$ & Box evals & Point (ms) & Certified (ms) \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(r_rows) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_runtime.tex").write_text(tex_rt)


# ── Publication-Quality Vector PDF Figures ───────────────────────────────────


def write_figures(results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # Figure 1: Concrete disconnected Blaker acceptance island
    isl = results["island_curve"]
    mus = np.asarray(isl["mus"])
    gam = np.asarray(isl["gammas"])
    g2b = np.asarray(isl["gamma_2b"])
    alpha = isl["alpha"]

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.plot(mus, gam, color="#1f4e79", lw=1.8, label=r"Exact $\gamma(x; \mu)$")
    ax.plot(mus, g2b, color="#7f7f7f", lw=1.2, ls="--", label="2-bucket boundary")
    ax.axhline(alpha, color="#b22222", lw=1.1, ls=":", label=r"Level $\alpha = 0.05$")

    above = gam > alpha
    ax.fill_between(mus, alpha, gam, where=above, color="#1f4e79", alpha=0.18)

    ax.axvline(isl["gaffke_lower"], color="#555555", lw=1.0, ls="-.")
    ax.axvline(isl["cert_lower"], color="#1f4e79", lw=1.2, ls="-")
    ax.axvline(isl["naive_lower"], color="#c55a11", lw=1.2, ls="--")

    ymax = float(np.max(gam)) * 1.09
    ymin = max(0.0, alpha * 0.52)
    ax.set_ylim(ymin, ymax)
    ax.text(isl["gaffke_lower"] + 0.0008, ymin + 0.004, r"$L_{\mathrm{G}}$", ha="left", va="bottom", fontsize=8.5, color="#444444")
    ax.text(isl["cert_lower"] + 0.0008, ymax * 0.94, r"$L_{\mathrm{BG}}$ (certified)", ha="left", va="top", fontsize=8.5, color="#1f4e79")
    ax.text(isl["naive_lower"] - 0.0008, ymax * 0.80, "naive bisect", ha="right", va="top", fontsize=8.5, color="#c55a11")
    ax.annotate(
        "island",
        xy=(0.5 * (isl["cert_lower"] + 0.1992), 0.053),
        xytext=(0.184, 0.068),
        fontsize=8.2,
        color="#1f4e79",
        arrowprops={"arrowstyle": "->", "color": "#1f4e79", "lw": 0.9},
    )

    ax.set_xlabel(r"Candidate mean $\mu$")
    ax.set_ylabel(r"Acceptability $\gamma(x; \mu)$")
    ax.set_title(f"Disconnected Blaker acceptance island ($k = 3$, $n = 10$, $x = {tuple(isl['counts'])}$)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.99), frameon=False)
    fig.tight_layout()
    fig.savefig(PAPER / "fig_island.pdf")
    plt.close(fig)

    # Figure 2: Expected width reduction vs n (scope boundary)
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    palette = {"k=2": "#555555", "k=3": "#1f4e79", "k=4": "#2e8b57", "k=5": "#b22222"}
    markers = {"k=2": "o", "k=3": "s", "k=4": "^", "k=5": "D"}
    for label, pts in results["width_vs_n"]["curves"].items():
        ns = [p["n"] for p in pts]
        gains = [-p["gain_pct"] for p in pts]  # plot positive "% shorter than Gaffke"
        ax.plot(ns, gains, marker=markers[label], ms=4.5, lw=1.6, color=palette[label], label=f"${label}$")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 30, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Sample size $n$ (log scale)")
    ax.set_ylabel("Expected width reduction vs. Gaffke (%)")
    ax.set_title(r"Width savings under uniform $p = (1/k, \dots, 1/k)$ at $\alpha = 0.05$")
    ax.grid(True, which="major", ls=":", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PAPER / "fig_width_vs_n.pdf")
    plt.close(fig)

    # Figure 3: Certified wall-clock runtime scaling across k = 2..5
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    for k in (2, 3, 4, 5):
        sub = [r for r in results["runtime_bench"] if r["k"] == k]
        ns = [r["n"] for r in sub]
        ms = [r["cert_ms"] for r in sub]
        lbl = f"k={k}"
        ax.plot(ns, ms, marker=markers[lbl], ms=4.8, lw=1.6, color=palette[lbl], label=f"${lbl}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5, 10, 20, 40, 100, 200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Sample size $n$ (log scale)")
    ax.set_ylabel("Certified runtime (ms, log scale)")
    ax.set_title("Certified Blaker\u2013Gaffke runtime ($\\alpha = 0.05$, continuous-$\\mu$ island sweep)")
    ax.grid(True, which="major", ls=":", alpha=0.4)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PAPER / "fig_runtime.pdf")
    plt.close(fig)


def main():
    workers = min(8, os.cpu_count() or 1)
    t_all = time.perf_counter()

    print("1. Replicating Abraham (2026) exact coverage designs (α = 0.05):")
    louis_designs = [
        evaluate_design("k3_n5",      [0.0, 0.5, 1.0], 5,  0.05, ver_step=80, tol=1e-4, workers=1),
        evaluate_design("k3_n10",     [0.0, 0.5, 1.0], 10, 0.05, ver_step=80, tol=1e-4, workers=1),
        evaluate_design("k3_n20",     [0.0, 0.5, 1.0], 20, 0.05, ver_step=80, tol=2e-4, workers=workers),
        evaluate_design("k3_n30",     [0.0, 0.5, 1.0], 30, 0.05, ver_step=80, tol=2e-4, workers=workers),
        evaluate_design("k3skew_n10", [0.0, 0.1, 1.0], 10, 0.05, ver_step=80, tol=1e-4, workers=1),
        evaluate_design("k3skew_n30", [0.0, 0.1, 1.0], 30, 0.05, ver_step=80, tol=2e-4, workers=workers),
        evaluate_design("k5_n5",      [0.0, 0.25, 0.5, 0.75, 1.0], 5,  0.05, ver_step=16, tol=5e-4, workers=workers),
        evaluate_design("k5_n10",     [0.0, 0.25, 0.5, 0.75, 1.0], 10, 0.05, ver_step=16, tol=5e-4, workers=workers),
    ]

    print("\n2. Multi-k, multi-alpha exact verification table:")
    lmap = {r["label"]: r for r in louis_designs}
    multik_table = [
        evaluate_design("k2_n20_a10", [0.0, 1.0], 20, 0.10, ver_step=500, tol=1e-4),
        evaluate_design("k2_n20_a5",  [0.0, 1.0], 20, 0.05, ver_step=500, tol=1e-4),
        evaluate_design("k2_n20_a1",  [0.0, 1.0], 20, 0.01, ver_step=500, tol=1e-4),
        evaluate_design("k3_n10_a10", [0.0, 0.5, 1.0], 10, 0.10, ver_step=80, tol=1e-4),
        lmap["k3_n10"],
        evaluate_design("k3_n10_a1",  [0.0, 0.5, 1.0], 10, 0.01, ver_step=80, tol=1e-4),
        lmap["k3skew_n10"],
        evaluate_design("k4_n5_a10",  [0.0, 1 / 3, 2 / 3, 1.0], 5, 0.10, ver_step=24, tol=3e-4),
        evaluate_design("k4_n5_a5",   [0.0, 1 / 3, 2 / 3, 1.0], 5, 0.05, ver_step=24, tol=3e-4),
        evaluate_design("k4_n5_a1",   [0.0, 1 / 3, 2 / 3, 1.0], 5, 0.01, ver_step=24, tol=3e-4),
        evaluate_design("k4_n10_a5",  [0.0, 1 / 3, 2 / 3, 1.0], 10, 0.05, ver_step=24, tol=4e-4, workers=workers),
        evaluate_design("k5_n5_a10",  [0.0, 0.25, 0.5, 0.75, 1.0], 5, 0.10, ver_step=16, tol=5e-4, workers=workers),
        lmap["k5_n5"],
        evaluate_design("k5_n5_a1",   [0.0, 0.25, 0.5, 0.75, 1.0], 5, 0.01, ver_step=16, tol=5e-4, workers=workers),
        lmap["k5_n10"],
    ]

    print("\n3. 2-bucket boundary adversary counterexample:")
    two_bucket = run_two_bucket_counterexample()

    print("\n4. Disconnected Blaker acceptance island curve:")
    island_curve = run_island_curve()

    print("\n5. Width reduction vs n & 1-5 star worked example:")
    width_vs_n = run_width_vs_n_and_example()

    print("\n6. Certified runtime scaling benchmark:")
    runtime_bench = run_runtime_benchmark()

    results = {
        "louis_designs": louis_designs,
        "multik_table": multik_table,
        "two_bucket_counterexample": two_bucket,
        "island_curve": island_curve,
        "width_vs_n": width_vs_n,
        "runtime_bench": runtime_bench,
    }
    (PAPER / "results.json").write_text(json.dumps(results, indent=2))
    write_latex_tables(results)
    write_figures(results)
    print(f"\nAll paper artifacts written to {PAPER} in {time.perf_counter() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
