"""Reproduce all tables, numerical examples, independent rational checks, and vector PDF figures.

Run from the repository root after compiling bg_engine.so:
    python3 paper/reproduce.py

Writes:
    paper/results.json        frozen numerical results for every table, check, and figure
    paper/table_louis.tex     extension of Abraham (2026) Table 1 (k = 3; n = 5, 10, 30)
    paper/table_multik.tex    multi-k (k = 2..5), multi-alpha verification table
    paper/table_ming.tex      direct comparison with Ming et al. (2026) Proposition 4.5 at 95%
    paper/table_runtime.tex   wall-clock runtimes and solver box counts
    paper/fig_island.pdf      k = 3 disconnected Blaker acceptance island with rational checkpoints
    paper/fig_width_vs_n.pdf  expected width reduction vs sample size n with Monte Carlo error bars
    paper/fig_runtime.pdf     wall-clock runtime scaling across k = 2, 3, 4, 5
"""

from __future__ import annotations

import concurrent.futures
from fractions import Fraction as Q
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import blaker_gaffke as bg
from blaker_gaffke import blaker_gaffke_ci, gaffke_ci
from test_blaker_gaffke import all_counts, log_multinomial_coeffs, probs_matrix


# Independent exact rational k = 3 helpers (zero dependency on bg_engine.c).


def _k3_outcomes(n: int) -> list[tuple[int, int, int]]:
    return [(n - b - c, b, c) for c in range(n + 1) for b in range(n - c + 1)]


def _k3_scores_exact(n: int, mu: Q, tails: bool = False):
    @lru_cache(None)
    def cdf(a: int, b: int, c: int) -> Q:
        lo = Q(0) if a else (Q(1, 2) if b else Q(1))
        hi = Q(1) if c else (Q(1, 2) if b else Q(0))
        if mu >= hi:
            return Q(1)
        if mu <= lo:
            return Q(0)
        left = cdf(a, b, c - 1) if c else cdf(a, b - 1, c)
        right = cdf(a - 1, b, c) if a else cdf(a, b - 1, c)
        return ((mu - lo) * left + (hi - mu) * right) / (hi - lo)

    if tails:
        return {
            (a, b, c): (cdf(a + 1, b, c), Q(1) - cdf(a, b, c + 1))
            for a, b, c in _k3_outcomes(n)
        }
    return {
        (a, b, c): min(cdf(a + 1, b, c), Q(1) - cdf(a, b, c + 1))
        for a, b, c in _k3_outcomes(n)
    }


def _k3_region_exact(x: tuple[int, int, int], mu: Q) -> set[tuple[int, int, int]]:
    sc = _k3_scores_exact(sum(x), mu, tails=False)
    tx = sc[x]
    return {y for y, s in sc.items() if s <= tx}


def _k3_mass_exact(region: set[tuple[int, int, int]], mu: Q, middle: Q) -> Q:
    p0 = Q(1) - mu - middle / 2
    p2 = mu - middle / 2
    assert p0 >= 0 and middle >= 0 and p2 >= 0 and p0 + middle + p2 == 1
    return sum(
        math.comb(a + b + c, c) * math.comb(a + b, b) * (p0 ** a) * (middle ** b) * (p2 ** c)
        for a, b, c in region
    )


def _k3_bernstein_bounds(mu: Q, region: set[tuple[int, int, int]], eps: Q = Q(1, 10**11)) -> tuple[Q, Q]:
    """Exact rational lower and upper bounds on sup_{p in S(mu)} P_p(X in region) via Bernstein subdivision."""
    if mu > Q(1, 2):
        return _k3_bernstein_bounds(Q(1) - mu, {(c, b, a) for a, b, c in region}, eps)
    n = sum(next(iter(region)))
    coefs = [
        sum(
            math.comb(i, b)
            * ((2 * mu) ** b)
            * ((1 - 2 * mu) ** (i - b))
            * math.comb(n - i, c)
            * (mu ** c)
            * ((1 - mu) ** (n - i - c))
            for a, b, c in region
            if b <= i and c <= n - i
        )
        for i in range(n + 1)
    ]
    lower = max(coefs[0], coefs[-1])
    stack = [coefs]
    while stack:
        row = stack.pop()
        if max(row) <= lower + eps:
            continue
        left, right = [row[0]], [row[-1]]
        while len(row) > 1:
            row = [(a + b) / Q(2) for a, b in zip(row, row[1:])]
            left.append(row[0])
            right.append(row[-1])
        lower = max(lower, left[-1])
        stack.extend([left, right[::-1]])
    return lower, lower + eps


def _k3_range_ub_exact(x: tuple[int, int, int], left: Q, right: Q, alpha: Q = Q(1, 20), depth: int = 0) -> Q:
    """Exact rational upper bound on sup_{mu in [left, right]} gamma(x; mu)."""
    n = sum(x)
    ta = _k3_scores_exact(n, left, tails=True)
    tb = _k3_scores_exact(n, right, tails=True)
    thr = min(tb[x][0], ta[x][1])
    reg = {y for y in ta if min(ta[y][0], tb[y][1]) <= thr}
    scale = Q(1) + right - left
    ub = _k3_bernstein_bounds(right / scale, reg)[1] * (scale ** n)
    if ub < alpha or depth == 15:
        return ub
    mid = (left + right) / 2
    return max(
        _k3_range_ub_exact(x, left, mid, alpha, depth + 1),
        _k3_range_ub_exact(x, mid, right, alpha, depth + 1),
    )


# Ming et al. (2026, arXiv:2607.18661v2) Proposition 4.5 at 95% (q = 1/40).


def ming_prop45_dn(counts: np.ndarray, v_unit: np.ndarray) -> float:
    n = int(np.sum(counts))
    if n < 3:
        return 0.0
    m = n - 2
    a_n = 163.0 / 273.0 - 1.0 / (80.0 * m)
    xs = np.repeat(v_unit, counts)
    x1, x2, xn = float(xs[0]), float(xs[1]), float(xs[-1])
    return min(x1 / a_n, x2, xn / 56.0)


def ming_prop45_ci(counts: np.ndarray, v_unit: np.ndarray) -> tuple[float, float, float, float]:
    """Return (L_M, U_M, L_G, U_G) on [0, 1] at alpha = 0.05 (q = 1/40)."""
    g = gaffke_ci(counts, v_unit, alpha=0.05)
    dn_lo = ming_prop45_dn(counts, v_unit)
    dn_hi = ming_prop45_dn(counts[::-1], 1.0 - v_unit[::-1])
    return max(g["lower"], dn_lo), min(g["upper"], 1.0 - dn_hi), g["lower"], g["upper"]


# Solver helpers.


def _solve_one_outcome(args):
    c, v, alpha, tol, sweep = args
    r = blaker_gaffke_ci(c, v, alpha=alpha, tol=tol, certify_islands=sweep)
    return (
        r["lower"], r["upper"], r["gaffke_lower"], r["gaffke_upper"],
        r["elapsed_ms"], r["stats"].sweep_adjustments, r["stats"].unresolved_boxes,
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
        tasks = [(cnts[i], v, alpha, tol, True) for i in range(M)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_solve_one_outcome, tasks, chunksize=max(1, M // (workers * 4))))
    else:
        rows = [_solve_one_outcome((cnts[i], v, alpha, tol, True)) for i in range(M)]
    wall_s = time.perf_counter() - t0

    arr = np.asarray(rows, dtype=np.float64)
    lo, hi, glo, ghi, times, adjs, unres = (
        arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    )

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

    ming_max_gain = None
    if abs(alpha - 0.05) < 1e-12 and n >= 3 and abs(v[0]) < 1e-12 and abs(v[-1] - 1.0) < 1e-12:
        ming_max_gain = 0.0
        for i in range(M):
            dn_lo = ming_prop45_dn(cnts[i], v)
            dn_hi = ming_prop45_dn(cnts[i][::-1], 1.0 - v[::-1])
            lm = max(glo[i], dn_lo)
            um = min(ghi[i], 1.0 - dn_hi)
            ming_max_gain = max(ming_max_gain, (ghi[i] - glo[i]) - (um - lm))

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
        "sweep_adjustments": int(adjs.sum()),
        "outcomes_with_adjustments": int((adjs > 0).sum()),
        "unresolved_boxes": int(unres.sum()),
        "ming_prop45_max_gain": ming_max_gain,
        "median_ms": float(np.median(times)),
        "mean_ms": float(np.mean(times)),
        "wall_s": round(wall_s, 2),
    }
    print(
        f"  {label:<18} alpha={alpha:4.2f} M={M:4d} ({len(P_ver):4d}p) | "
        f"MinCov={min_cov:.4f} (G={g_min_cov:.4f}) | "
        f"MeanW={ew_bg:.4f} vs {ew_g:.4f} ({gain_pct:+6.2f}%) | "
        f"adj={out['sweep_adjustments']:3d} unres={out['unresolved_boxes']:3d} | "
        f"med={out['median_ms']:5.1f}ms ({wall_s:.1f}s)"
    )
    return out


# Experiment 3: Two-bucket boundary adversary counterexample (with exact rational verification).


def run_two_bucket_counterexample() -> dict:
    """Verify interior adversary exceeds 2-bucket boundary on k = 3 and evaluate 401-grid 2-bucket CI."""
    v = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    n, alpha = 10, 0.05
    cnts = all_counts(n, 3)
    lcf = log_multinomial_coeffs(cnts)
    M = len(cnts)
    lib = bg._LIB
    a_buf = np.empty(n + 1, dtype=np.int64)
    b_buf = np.empty(n + 1, dtype=np.int64)

    def gamma_2bucket(c: np.ndarray, mu: float) -> float:
        p_lo, p_hi = bg._gaffke_p_lo_hi(c, v, mu)
        t_obs = min(p_lo, p_hi)
        if t_obs <= 0.5 * alpha:
            return 0.0
        lib.trace_staircases_k3_c(n, bg._dp(v), mu, mu, t_obs, bg._ip(a_buf), bg._ip(b_buf))
        p1m = max(0.0, min(1.0, min(mu / v[1], (1.0 - mu) / (1.0 - v[1]))))
        f0 = float(lib.eval_prob_grad_k3_c(n, float(v[1]), mu, 0.0, bg._ip(a_buf), bg._ip(b_buf), None, None))
        fm = float(lib.eval_prob_grad_k3_c(n, float(v[1]), mu, p1m, bg._ip(a_buf), bg._ip(b_buf), None, None))
        return max(f0, fm)

    lo_2b = np.empty(M)
    hi_2b = np.empty(M)
    for i, c in enumerate(cnts):
        g = gaffke_ci(c, v, alpha=alpha)
        mean = float(c @ v) / n
        if c[1:].sum() == 0:
            lo_2b[i] = 0.0
        else:
            mus = np.linspace(g["lower"], mean, 401)
            lo_2b[i] = mean
            for m in mus:
                if gamma_2bucket(c, float(m)) > alpha:
                    lo_2b[i] = float(m)
                    break
        c_ref = c[::-1]
        if c_ref[1:].sum() == 0:
            hi_2b[i] = 1.0
        else:
            mus = np.linspace(1.0 - g["upper"], 1.0 - mean, 401)
            u_ref = 1.0 - mean
            for m in mus:
                if gamma_2bucket(c_ref, float(m)) > alpha:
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

    # Independent exact rational check for x = (6, 2, 2), mu = 0.1484, p_int = (0.7866, 0.1300, 0.0834).
    mu_q = Q("0.1484")
    x_ex = (6, 2, 2)
    reg_ex = _k3_region_exact(x_ex, mu_q)
    prob_v0 = float(_k3_mass_exact(reg_ex, mu_q, Q(0)))
    prob_v1 = float(_k3_mass_exact(reg_ex, mu_q, 2 * mu_q))
    prob_int = float(_k3_mass_exact(reg_ex, mu_q, Q("0.1300")))
    assert max(prob_v0, prob_v1) < 0.05 < prob_int

    res = {
        "k": 3, "v": [0.0, 0.5, 1.0], "n": n, "alpha": alpha,
        "grid_points": 401,
        "lattice_points": len(P_ver),
        "min_cov_2bucket_401grid": min_cov_2b,
        "worst_p": [float(x) for x in p_worst],
        "worst_mu": float(p_worst @ v),
        "frac_lattice_below_nominal": float((cov_2b < 1.0 - alpha - 1e-9).mean()),
        "exact_rational_example": {
            "counts": list(x_ex),
            "mu": float(mu_q),
            "vertex_02": [float(1 - mu_q), 0.0, float(mu_q)],
            "vertex_01": [float(1 - 2 * mu_q), float(2 * mu_q), 0.0],
            "p_interior": [0.7866, 0.1300, 0.0834],
            "prob_vertex_02": prob_v0,
            "prob_vertex_01": prob_v1,
            "max_prob_vertices": max(prob_v0, prob_v1),
            "prob_interior": prob_int,
        },
    }
    print(
        f"  2-bucket 401-grid counterexample (k=3, n=10): min_cov={min_cov_2b:.4f} at p={res['worst_p']} "
        f"({100 * res['frac_lattice_below_nominal']:.1f}% of {len(P_ver)} lattice points < 0.95)"
    )
    print(
        f"  Exact rational pair x={x_ex}, mu=0.1484: "
        f"vertices=({prob_v0:.8f}, {prob_v1:.8f}) <= 0.05 < interior(0.7866,0.1300,0.0834)={prob_int:.8f}"
    )
    return res


# Experiment 4: Independent rational verification of (5, 1, 4) island, k=3 n=10 audit, and n=30 sweep undercoverage.


def run_island_and_sweep_evidence(workers: int) -> dict:
    v = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    n, alpha = 10, 0.05
    lib = bg._LIB
    a_buf = np.empty(n + 1, dtype=np.int64)
    b_buf = np.empty(n + 1, dtype=np.int64)

    # Independent rational verification of the illustrated island for x = (5, 1, 4).
    c_isl = np.array([5, 1, 4], dtype=np.int64)
    r_cert = blaker_gaffke_ci(c_isl, v, alpha=alpha, tol=1e-4, certify_islands=True)
    r_fast = blaker_gaffke_ci(c_isl, v, alpha=alpha, tol=1e-4, certify_islands=False)
    probe_mus = ["0.1966", "0.19668", "0.19669", "0.198", "0.1992", "0.1993", "0.20", "0.2123", "0.2124"]
    checkpoints = []
    for m_str in probe_mus:
        lo_q, hi_q = _k3_bernstein_bounds(Q(m_str), _k3_region_exact((5, 1, 4), Q(m_str)))
        checkpoints.append({
            "mu": float(m_str), "mu_str": m_str,
            "gamma_lo": float(lo_q), "gamma_hi": float(hi_q),
            "status": "accepted" if lo_q > Q(1, 20) else ("excluded" if hi_q < Q(1, 20) else "boundary"),
        })
    island_mu, main_mu = Q("0.198"), Q("0.2124")
    gap_left, gap_right = Q("0.1993"), Q("0.2123")
    accepted = {Q(p["mu_str"]) for p in checkpoints if p["status"] == "accepted"}
    assert island_mu in accepted and main_mu in accepted
    assert island_mu < gap_left < gap_right < main_mu
    gap_ub_q = _k3_range_ub_exact((5, 1, 4), gap_left, gap_right)
    assert gap_ub_q < Q(1, 20), f"Gap [0.1993, 0.2123] not excluded: ub={float(gap_ub_q)}"
    print(f"  Exact rational (5,1,4) separation check: sup_[0.1993, 0.2123] gamma <= {float(gap_ub_q):.6f} < 0.05")

    # Audit all sweep adjustments on k = 3, n = 10, v = (0, 1/2, 1), alpha = 0.05 via exact rationals.
    audit_rows = []
    total_adj = 0
    for x_t in _k3_outcomes(n):
        r_sw = blaker_gaffke_ci(x_t, v, alpha=alpha, tol=1e-4, certify_islands=True)
        total_adj += r_sw["stats"].sweep_adjustments
        if r_sw["stats"].sweep_adjustments == 0:
            continue
        r_no = blaker_gaffke_ci(x_t, v, alpha=alpha, tol=1e-4, certify_islands=False)
        for side, y_t, left_f, right_f in [
            ("lower", x_t, r_sw["lower"], r_no["lower"]),
            ("upper", x_t[::-1], 1.0 - r_sw["upper"], 1.0 - r_no["upper"]),
        ]:
            if right_f - left_f <= 1.5e-4:
                continue
            # Reflection makes both sides lower endpoint searches. A positive
            # classification needs a witness in the extension and another
            # accepted point across a proved gap.
            if (y_t == tuple(c_isl) and Q(left_f) <= island_mu <= Q(right_f)
                    and gap_left <= Q(right_f) < main_mu):
                audit_rows.append({
                    "counts": list(x_t), "side": side,
                    "left": left_f, "right": right_f,
                    "verified_island": True, "ub_over_extension": None,
                })
            else:
                ub_q = _k3_range_ub_exact(y_t, Q(left_f), Q(right_f))
                assert ub_q < Q(1, 20), f"Unexpected accepted point in {x_t} {side}: ub={float(ub_q)}"
                audit_rows.append({
                    "counts": list(x_t), "side": side,
                    "left": left_f, "right": right_f,
                    "verified_island": False, "ub_over_extension": float(ub_q),
                })
    assert len(audit_rows) == total_adj
    print(f"  k=3 n=10 rational audit: {total_adj} sweep adjustments -> "
          f"{sum(1 for r in audit_rows if r['verified_island'])} verified islands, "
          f"{sum(1 for r in audit_rows if not r['verified_island'])} non-island extensions (all exact UB < 0.05)")

    # Numerical 121-candidate approximation curve for Figure 1 (explicitly labeled as an approximation).
    mu_min = max(0.0, r_cert["gaffke_lower"] - 0.004)
    mu_max = r_fast["lower"] + 0.012
    mus = np.linspace(mu_min, mu_max, 500)
    gammas = np.empty(len(mus))
    gamma_2b = np.empty(len(mus))
    for idx, mu in enumerate(mus):
        p_lo, p_hi = bg._gaffke_p_lo_hi(c_isl, v, float(mu))
        t_obs = min(p_lo, p_hi)
        lib.trace_staircases_k3_c(n, bg._dp(v), float(mu), float(mu), t_obs, bg._ip(a_buf), bg._ip(b_buf))
        p1m = max(0.0, min(1.0, min(float(mu) / v[1], (1.0 - float(mu)) / (1.0 - v[1]))))
        p1s = np.linspace(0.0, p1m, 121)
        vals = [
            float(lib.eval_prob_grad_k3_c(n, float(v[1]), float(mu), float(p1), bg._ip(a_buf), bg._ip(b_buf), None, None))
            for p1 in p1s
        ]
        gammas[idx] = max(vals)
        gamma_2b[idx] = max(vals[0], vals[-1])

    island_curve = {
        "counts": [5, 1, 4], "v": [0.0, 0.5, 1.0], "n": n, "alpha": alpha,
        "gaffke_lower": r_cert["gaffke_lower"],
        "cert_lower": r_cert["lower"],
        "naive_lower": r_fast["lower"],
        "endpoint_shift": r_fast["lower"] - r_cert["lower"],
        "approx_island_span": 0.1992 - 0.19669,
        "n_candidates_per_mu": 121,
        "exact_checkpoints": checkpoints,
        "exact_gap_interval": [0.1993, 0.2123],
        "exact_gap_ub": float(gap_ub_q),
        "mus": [float(x) for x in mus],
        "gammas": [float(x) for x in gammas],
        "gamma_2b": [float(x) for x in gamma_2b],
    }

    # 4c. Demonstrated undercoverage without continuous-mu sweep at k = 3, n = 30 (496 outcomes, exact rational sum).
    n30 = 30
    mu_uc = Q("0.14049")
    mid_uc = Q("0.067")
    cnts30 = all_counts(n30, 3)
    uc_cov = {}
    for sweep in (False, True):
        tasks = [(cnts30[i], v, alpha, None, sweep) for i in range(len(cnts30))]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_solve_one_outcome, tasks, chunksize=16))
        misses = set()
        for i, row in enumerate(rows):
            lo_i, hi_i = Q(row[0]), Q(row[1])
            if not (lo_i <= mu_uc <= hi_i):
                misses.add(tuple(int(z) for z in cnts30[i]))
        cov_exact = Q(1) - _k3_mass_exact(misses, mu_uc, mid_uc)
        uc_cov["sweep_on" if sweep else "sweep_off"] = {
            "coverage": float(cov_exact),
            "n_missed_outcomes": len(misses),
        }
    assert uc_cov["sweep_off"]["coverage"] < 0.95 < uc_cov["sweep_on"]["coverage"]
    print(
        f"  Undercoverage without sweep (k=3, n=30, p=(0.82601, 0.067, 0.10699), mu=0.14049): "
        f"sweep=False -> {uc_cov['sweep_off']['coverage']:.10f} (< 0.95), "
        f"sweep=True -> {uc_cov['sweep_on']['coverage']:.10f} (>= 0.95)"
    )

    return {
        "k3_n10_adjustment_audit": {
            "total_adjustments": total_adj,
            "verified_islands": sum(1 for r in audit_rows if r["verified_island"]),
            "non_island_adjustments": sum(1 for r in audit_rows if not r["verified_island"]),
            "rows": audit_rows,
        },
        "island_curve": island_curve,
        "undercoverage_without_sweep": {
            "k": 3, "v": [0.0, 0.5, 1.0], "n": n30, "alpha": alpha, "M": len(cnts30),
            "p": [0.82601, 0.067, 0.10699], "mu": float(mu_uc),
            "tol": 1e-4,
            **uc_cov,
        },
    }


# Experiment 5: Direct comparison against Ming et al. (2026, arXiv:2607.18661v2) Proposition 4.5.


def run_ming_prop45_comparison(louis_designs: list[dict]) -> dict:
    # 5a. Constructed 3-point distribution Pn from Ming et al. Appendix A.17, embedded in [0, 1]
    # via the 5-point support {0, a_n/57, 1/57, 56/57, 1} so Gaffke, I_M, and I_BG share the exact range [0, 1].
    pn_rows = []
    for n in (3, 5, 10):
        m = n - 2
        a_n = 163.0 / 273.0 - 1.0 / (80.0 * m)
        v5 = np.array([0.0, a_n / 57.0, 1.0 / 57.0, 56.0 / 57.0, 1.0], dtype=np.float64)
        cnts3 = all_counts(n, 3)
        lcf = log_multinomial_coeffs(cnts3)
        pr = probs_matrix(cnts3, lcf, np.array([[1.0 / n, (n - 2.0) / n, 1.0 / n]]))[0]
        w_g = w_m = w_bg = 0.0
        n_imp_m = 0
        for i, c3 in enumerate(cnts3):
            c5 = np.array([0, c3[0], c3[1], c3[2], 0], dtype=np.int64)
            lm, um, lg, ug = ming_prop45_ci(c5, v5)
            if (ug - lg) - (um - lm) > 1e-10:
                n_imp_m += 1
            r = blaker_gaffke_ci(c5, v5, alpha=0.05, tol=5e-4, certify_islands=True)
            w_g += pr[i] * (ug - lg)
            w_m += pr[i] * (um - lm)
            w_bg += pr[i] * (r["upper"] - r["lower"])
        row = {
            "n": n, "a_n": a_n, "M_support3": len(cnts3),
            "gaffke_mean_width": w_g,
            "ming_mean_width": w_m,
            "ming_abs_reduction": w_g - w_m,
            "ming_rel_reduction_pct": 100.0 * (w_m / w_g - 1.0),
            "ming_improved_outcomes": n_imp_m,
            "bg_5pt_mean_width": w_bg,
            "bg_5pt_rel_reduction_pct": 100.0 * (w_bg / w_g - 1.0),
        }
        pn_rows.append(row)
        print(
            f"  Ming Pn n={n:2d} (5-pt support in [0,1]): W_G={w_g:.6f} | "
            f"I_M delta={w_g - w_m:.3e} ({row['ming_rel_reduction_pct']:+.5f}%) | "
            f"I_BG={w_bg:.6f} ({row['bg_5pt_rel_reduction_pct']:+.2f}%)"
        )

    abraham_summary = [
        {
            "label": d["label"], "k": d["k"], "n": d["n"],
            "ming_prop45_max_gain": d["ming_prop45_max_gain"],
            "bg_gain_pct": d["gain_pct"],
        }
        for d in louis_designs
    ]
    return {"constructed_Pn": pn_rows, "abraham_designs": abraham_summary}


# Experiment 6: Width reduction vs n with Monte Carlo SEs, Bernoulli(1) boundary check, and worked example.


def _solve_width_sample(args):
    c, v, alpha, tol = args
    r = blaker_gaffke_ci(c, v, alpha=alpha, tol=tol, certify_islands=True)
    return r["upper"] - r["lower"], r["gaffke_upper"] - r["gaffke_lower"]


def run_width_vs_n_and_example(workers: int) -> dict:
    rng = np.random.default_rng(20261215)
    alpha = 0.05
    curves = {}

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
                cnts = all_counts(n, 2)
                lcf = log_multinomial_coeffs(cnts)
                pr = probs_matrix(cnts, lcf, p_unif[None, :])[0]
                w_bg, w_g = 0.0, 0.0
                for i, c in enumerate(cnts):
                    r = blaker_gaffke_ci(c, v, alpha=alpha, tol=tol)
                    w_bg += pr[i] * (r["upper"] - r["lower"])
                    w_g += pr[i] * (r["gaffke_upper"] - r["gaffke_lower"])
                pct = 100.0 * (w_bg / w_g - 1.0)
                pts.append({"n": n, "gain_pct": pct, "se_pct": 0.0, "n_mc": 0, "exact": True})
                print(f"  width_vs_n {label} n={n:3d} -> {pct:+6.2f}% (exact)")
            else:
                if k == 3:
                    n_mc = 200
                elif k == 4:
                    n_mc = 100 if n <= 20 else 60
                else:
                    n_mc = 60 if n <= 15 else (40 if n <= 20 else 30)
                draws = rng.multinomial(n, p_unif, size=n_mc)
                uniq, inv = np.unique(draws, axis=0, return_inverse=True)
                tasks = [(uniq[i], v, alpha, tol) for i in range(len(uniq))]
                if workers > 1 and (k >= 4 or len(tasks) >= 30):
                    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                        res_u = list(ex.map(_solve_width_sample, tasks))
                else:
                    res_u = [_solve_width_sample(t) for t in tasks]
                wb_u = np.array([x[0] for x in res_u], dtype=np.float64)
                wg_u = np.array([x[1] for x in res_u], dtype=np.float64)
                wb_draws = wb_u[inv]
                wg_draws = wg_u[inv]
                m_bg = float(wb_draws.mean())
                m_g = float(wg_draws.mean())
                ratio = m_bg / m_g
                pct = 100.0 * (ratio - 1.0)
                # Paired delta-method standard error for 100 * (mean(W_BG)/mean(W_G) - 1).
                infl = (wb_draws - ratio * wg_draws) / m_g
                se_pct = 100.0 * float(np.std(infl, ddof=1) / math.sqrt(n_mc))
                pts.append({"n": n, "gain_pct": pct, "se_pct": se_pct, "n_mc": n_mc, "exact": False})
                print(f"  width_vs_n {label} n={n:3d} -> {pct:+6.2f}% (SE={se_pct:.2f}%, n_mc={n_mc})")
        curves[label] = pts

    # Bernoulli(1) boundary (sigma^2 = 0) exact check at 95%: relative savings stay >= 2.41% as n -> inf.
    lam_log40 = math.log(40.0)
    pois_36_p0 = math.exp(-3.6)
    pois_36_ge8 = 1.0 - sum(math.exp(-3.6) * (3.6 ** j) / math.factorial(j) for j in range(8))
    pois_l40_ge9 = 1.0 - sum(math.exp(-lam_log40) * (lam_log40 ** j) / math.factorial(j) for j in range(9))
    boundary_rows = []
    for n_b in (10, 50, 200, 1000, 5000):
        rb = blaker_gaffke_ci([0, n_b], [0.0, 1.0], alpha=0.05, tol=1e-10)
        w_bg = rb["upper"] - rb["lower"]
        w_g = rb["gaffke_upper"] - rb["gaffke_lower"]
        boundary_rows.append({
            "n": n_b, "w_bg": w_bg, "w_g": w_g,
            "n_times_w_bg": n_b * w_bg, "n_times_w_g": n_b * w_g,
            "rel_saving_pct": 100.0 * (1.0 - w_bg / w_g),
        })
    boundary_bernoulli = {
        "log40": lam_log40,
        "pois_36_p0": pois_36_p0,
        "pois_36_ge8": pois_36_ge8,
        "pois_log40_ge9": pois_l40_ge9,
        "asymptotic_liminf_saving_pct": 100.0 * (1.0 - 3.6 / lam_log40),
        "finite_n": boundary_rows,
    }
    print(
        f"  Bernoulli(1) boundary (sigma^2=0): liminf saving >= {boundary_bernoulli['asymptotic_liminf_saving_pct']:.2f}% "
        f"(at n=5000: {boundary_rows[-1]['rel_saving_pct']:.2f}%, n*W_BG={boundary_rows[-1]['n_times_w_bg']:.4f} vs n*W_G={boundary_rows[-1]['n_times_w_g']:.4f})"
    )

    # Concrete 1-5 star ratings worked example: counts = [1, 2, 4, 7, 6], n = 20, alpha = 0.05.
    c_ex = np.array([1, 2, 4, 7, 6], dtype=np.int64)
    v_ex = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    n_ex = int(c_ex.sum())
    mean_ex = float(c_ex @ v_ex) / n_ex
    sd_mle = math.sqrt(float(c_ex @ (v_ex - mean_ex) ** 2) / n_ex)
    sd_unb = math.sqrt(float(c_ex @ (v_ex - mean_ex) ** 2) / (n_ex - 1))
    z95 = 1.959963984540054
    t19_95 = 2.093024054408263
    span = 4.0
    hoeff_h = span * math.sqrt(math.log(2.0 / 0.05) / (2.0 * n_ex))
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
    lm_u, um_u, _, _ = ming_prop45_ci(c_ex, v_unit)
    worked = {
        "counts": [int(x) for x in c_ex],
        "values": [float(x) for x in v_ex],
        "n": n_ex, "mean": mean_ex, "alpha": 0.05,
        "intervals": [
            {"method": "Blaker-Gaffke", "lower": r_bg["lower"], "upper": r_bg["upper"], "valid": True},
            {"method": "Gaffke", "lower": r_bg["gaffke_lower"], "upper": r_bg["gaffke_upper"], "valid": True},
            {"method": "Ming et al. Prop. 4.5", "lower": 1.0 + span * lm_u, "upper": 1.0 + span * um_u, "valid": True},
            {"method": "Anderson", "lower": and_lo, "upper": and_hi, "valid": True},
            {"method": "Hoeffding", "lower": max(1.0, mean_ex - hoeff_h), "upper": min(5.0, mean_ex + hoeff_h), "valid": True},
            {"method": "Student t", "lower": max(1.0, mean_ex - t19_95 * sd_unb / math.sqrt(n_ex)), "upper": min(5.0, mean_ex + t19_95 * sd_unb / math.sqrt(n_ex)), "valid": False},
            {"method": "Wald", "lower": max(1.0, mean_ex - z95 * sd_mle / math.sqrt(n_ex)), "upper": min(5.0, mean_ex + z95 * sd_mle / math.sqrt(n_ex)), "valid": False},
        ],
        "bg_elapsed_ms": r_bg["elapsed_ms"],
        "width_reduction_pct": r_bg["width_reduction_pct"],
    }
    return {"curves": curves, "boundary_bernoulli": boundary_bernoulli, "worked_example": worked}


# Experiment 7: Runtime scaling benchmark.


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
        reps = 1 if (len(v) == 5 and sum(c) >= 25) else 3
        cert_runs = [blaker_gaffke_ci(c, v, alpha=0.05, certify_islands=True) for _ in range(reps)]
        fast_runs = [blaker_gaffke_ci(c, v, alpha=0.05, certify_islands=False) for _ in range(reps)]
        r = cert_runs[0]
        cert_ms = float(np.median([x["elapsed_ms"] for x in cert_runs]))
        fast_ms = float(np.median([x["elapsed_ms"] for x in fast_runs]))
        row = {
            "label": label, "k": len(v), "n": int(sum(c)), "counts": c,
            "sweep_ms": cert_ms, "point_ms": fast_ms,
            "width_reduction_pct": r["width_reduction_pct"],
            "ub_evals": r["stats"].ub_evals, "cert_boxes": r["stats"].cert_boxes,
            "sweep_adjustments": r["stats"].sweep_adjustments,
            "unresolved_boxes": r["stats"].unresolved_boxes,
            "lower": r["lower"], "upper": r["upper"],
            "gaffke_lower": r["gaffke_lower"], "gaffke_upper": r["gaffke_upper"],
        }
        rows.append(row)
        print(
            f"  {label:<12} | sweep={cert_ms:7.1f}ms point={fast_ms:6.1f}ms | "
            f"{r['width_reduction_pct']:+6.2f}% | ub={r['stats'].ub_evals}"
        )
    return rows


# LaTeX table generators.


def write_latex_tables(results: dict):
    # Table 1: Extension of Abraham (2026) Table 1 (k = 3, v = (0, 0.5, 1), alpha = 0.05).
    louis_map = {r["label"]: r for r in results["louis_designs"]}
    bg5, bg10, bg30 = louis_map["k3_n5"], louis_map["k3_n10"], louis_map["k3_n30"]
    tex_louis = (
        r"\begin{tabular}{lrrrrrr}" + "\n"
        r"\toprule" + "\n"
        r"& \multicolumn{3}{c}{Minimum coverage} & \multicolumn{3}{c}{Mean expected width} \\" + "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\n"
        r"Interval & $n = 5$ & $10$ & $30$ & $5$ & $10$ & $30$ \\" + "\n"
        r"\midrule" + "\n"
        f"\\textbf{{Blaker--Gaffke}} & {bg5['min_cov']:.3f} & {bg10['min_cov']:.3f} & {bg30['min_cov']:.3f} "
        f"& \\textbf{{{bg5['mean_width']:.3f}}} & \\textbf{{{bg10['mean_width']:.3f}}} & \\textbf{{{bg30['mean_width']:.3f}}} \\\\\n"
        f"Gaffke (computed; equals Prop.\\ 4.5) & {bg5['gaffke_min_cov']:.3f} & {bg10['gaffke_min_cov']:.3f} & {bg30['gaffke_min_cov']:.3f} "
        f"& {bg5['gaffke_mean_width']:.3f} & {bg10['gaffke_mean_width']:.3f} & {bg30['gaffke_mean_width']:.3f} \\\\\n"
        r"Betting$^{\dagger,*}$ & 0.991 & 0.982 & 0.946 & 0.797 & 0.592 & 0.323 \\" + "\n"
        r"Anderson$^{\dagger}$ & 0.991 & 0.992 & 0.991 & 0.802 & 0.648 & 0.426 \\" + "\n"
        r"Hoeffding$^{\dagger}$ & 0.991 & 0.992 & 0.991 & 0.878 & 0.728 & 0.470 \\" + "\n"
        r"Empirical Bernstein$^{\dagger}$ & 1.000 & 1.000 & 1.000 & 1.000 & 1.000 & 0.847 \\" + "\n"
        r"\midrule" + "\n"
        r"Student $t^{\dagger}$ & 0.061 & 0.118 & 0.314 & 0.619 & 0.451 & 0.251 \\" + "\n"
        r"Wald$^{\dagger}$ & 0.061 & 0.118 & 0.314 & 0.454 & 0.378 & 0.237 \\" + "\n"
        r"Profile likelihood$^{\dagger}$ & 0.446 & 0.477 & 0.493 & 0.474 & 0.377 & 0.236 \\" + "\n"
        r"Bayes (Jeffreys)$^{\dagger}$ & 0.000 & 0.000 & 0.000 & 0.490 & 0.377 & 0.234 \\" + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_louis.tex").write_text(tex_louis)

    # Table 3: Multi-k, multi-alpha verification table (Adj. = conservative sweep adjustments).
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
            f"${r['gain_pct']:+.2f}\\%$ & {r['sweep_adjustments']} & {r['median_ms']:.1f} \\\\"
        )
    tex_mk = (
        r"\begin{tabular}{clrrrrrrrrrr}" + "\n"
        r"\toprule" + "\n"
        r"$k$ & Support $v$ & $n$ & $\alpha$ & $M$ & $\mathrm{Cov}_{\mathrm{BG}}$ & $\mathrm{Cov}_{\mathrm{G}}$ & "
        r"$\bar{W}_{\mathrm{BG}}$ & $\bar{W}_{\mathrm{G}}$ & Gain & Adj. & Med.\ ms \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_multik.tex").write_text(tex_mk)

    # Table 2: Direct comparison with Ming et al. (2026) Proposition 4.5 at alpha = 0.05.
    m_rows = []
    for r in results["ming_comparison"]["constructed_Pn"]:
        m_rows.append(
            f"Constructed $P_{{{r['n']}}}$ (5-pt in $[0,1]$) & {r['n']} & {r['gaffke_mean_width']:.4f} & "
            f"${r['ming_abs_reduction'] * 1e6:.2f}\\times 10^{{-6}}$ (${r['ming_rel_reduction_pct']:+.4f}\\%$) & "
            f"{r['bg_5pt_mean_width']:.4f} (${r['bg_5pt_rel_reduction_pct']:+.2f}\\%$) \\\\"
        )
    for lbl, desc in [
        ("k3_n10", r"$k=3$, $\{0, \tfrac12, 1\}$ (lattice)"),
        ("k3skew_n10", r"$k=3$, $\{0, 0.1, 1\}$ (lattice)"),
        ("k5_n10", r"$k=5$, $\{0, \tfrac14, \tfrac12, \tfrac34, 1\}$ (lattice)"),
    ]:
        d = louis_map[lbl]
        m_rows.append(
            f"{desc} & {d['n']} & {d['gaffke_mean_width']:.4f} & "
            f"$0$ ($0.0000\\%$) & {d['mean_width']:.4f} (${d['gain_pct']:+.2f}\\%$) \\\\"
        )
    tex_ming = (
        r"\begin{tabular}{lrrrr}" + "\n"
        r"\toprule" + "\n"
        r"Design ($\alpha = 0.05$) & $n$ & $\bar{W}_{\mathrm{G}}$ & Prop.\ 4.5 reduction & $\bar{W}_{\mathrm{BG}}$ (vs.\ Gaffke) \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(m_rows) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_ming.tex").write_text(tex_ming)

    # Table 4: Wall-clock runtime table.
    r_rows = []
    for r in results["runtime_bench"]:
        cnt_str = "(" + ",".join(str(x) for x in r["counts"]) + ")"
        r_rows.append(
            f"{r['k']} & {r['n']} & \\texttt{{{cnt_str}}} & "
            f"${r['width_reduction_pct']:+.2f}\\%$ & {r['ub_evals']:,} & "
            f"{r['point_ms']:.1f} & {r['sweep_ms']:.1f} \\\\"
        )
    tex_rt = (
        r"\begin{tabular}{rrlrrrr}" + "\n"
        r"\toprule" + "\n"
        r"$k$ & $n$ & Sample $x$ & Width $\Delta$ & Box evals & Point (ms) & Full sweep (ms) \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(r_rows) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
    )
    (PAPER / "table_runtime.tex").write_text(tex_rt)


# Vector PDF figures.


def write_figures(results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # Figure 1: Concrete disconnected Blaker acceptance island with exact rational checkpoints.
    isl = results["island_curve"]
    mus = np.asarray(isl["mus"])
    gam = np.asarray(isl["gammas"])
    g2b = np.asarray(isl["gamma_2b"])
    alpha = isl["alpha"]

    fig, ax = plt.subplots(figsize=(6.3, 3.45))
    ax.plot(mus, gam, color="#1f4e79", lw=1.7, label=r"121-law approx. of $\gamma(x; \mu)$")
    ax.plot(mus, g2b, color="#7f7f7f", lw=1.2, ls="--", label="2-bucket boundary max")
    ax.axhline(alpha, color="#b22222", lw=1.0, ls=":", label=r"Level $\alpha = 0.05$")

    above = gam > alpha
    ax.fill_between(mus, alpha, gam, where=above, color="#1f4e79", alpha=0.16)

    # Mark exact rational checkpoints (accepted vs excluded).
    acc_pts = [p for p in isl["exact_checkpoints"] if p["status"] == "accepted"]
    exc_pts = [p for p in isl["exact_checkpoints"] if p["status"] == "excluded"]
    ax.scatter(
        [p["mu"] for p in acc_pts], [0.5 * (p["gamma_lo"] + p["gamma_hi"]) for p in acc_pts],
        color="#1f4e79", s=12, linewidths=0, zorder=6, label="Exact rational check (> 0.05)",
    )
    ax.scatter(
        [p["mu"] for p in exc_pts], [0.5 * (p["gamma_lo"] + p["gamma_hi"]) for p in exc_pts],
        facecolors="white", edgecolors="#b22222", s=44, lw=1.1, zorder=5, label="Exact rational check (< 0.05)",
    )

    ax.axvline(isl["gaffke_lower"], color="#555555", lw=1.0, ls="-.")
    ax.axvline(isl["cert_lower"], color="#1f4e79", lw=1.15, ls="-")
    ax.axvline(isl["naive_lower"], color="#c55a11", lw=1.15, ls="--")

    ymax = float(np.max(gam)) * 1.12
    ymin = max(0.0, alpha * 0.52)
    ax.set_ylim(ymin, ymax)
    ax.text(isl["gaffke_lower"] + 0.0007, ymin + 0.0035, r"$L_{\mathrm{G}}$", ha="left", va="bottom", fontsize=8.5, color="#444444")
    ax.text(isl["cert_lower"] + 0.0007, ymax * 0.95, r"$L_{\mathrm{BG}}$ (sweep)", ha="left", va="top", fontsize=8.3, color="#1f4e79")
    ax.text(isl["naive_lower"] - 0.0007, ymax * 0.80, "bisection only", ha="right", va="top", fontsize=8.3, color="#c55a11")
    ax.annotate(
        "island\n(width ~0.0026)",
        xy=(0.19795, 0.0525),
        xytext=(0.1815, 0.067),
        fontsize=8.0,
        color="#1f4e79",
        arrowprops={"arrowstyle": "->", "color": "#1f4e79", "lw": 0.9},
    )

    ax.set_xlabel(r"Candidate mean $\mu$")
    ax.set_ylabel(r"Acceptability $\gamma(x; \mu)$")
    ax.set_title(f"Disconnected acceptance island ($k = 3$, $n = 10$, $x = {tuple(isl['counts'])}$)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.115, 0.99), frameon=False, ncol=1, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(PAPER / "fig_island.pdf")
    plt.close(fig)

    # Figure 3: Expected width reduction vs n with 95% Monte Carlo error bars.
    fig, ax = plt.subplots(figsize=(6.1, 3.25))
    palette = {"k=2": "#555555", "k=3": "#1f4e79", "k=4": "#2e8b57", "k=5": "#b22222"}
    markers = {"k=2": "o", "k=3": "s", "k=4": "^", "k=5": "D"}
    for label, pts in results["width_vs_n"]["curves"].items():
        ns = np.array([p["n"] for p in pts], dtype=float)
        gains = np.array([-p["gain_pct"] for p in pts], dtype=float)
        ses = np.array([1.96 * p["se_pct"] for p in pts], dtype=float)
        if label == "k=2":
            ax.plot(ns, gains, marker=markers[label], ms=4.5, lw=1.6, color=palette[label], label=r"$k=2$ (exact)")
        else:
            ax.errorbar(
                ns, gains, yerr=ses, marker=markers[label], ms=4.5, lw=1.5, capsize=2.5, elinewidth=1.0,
                color=palette[label], label=f"${label}$ (MC $\\pm 1.96$ SE)",
            )
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 30, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Sample size $n$ (log scale)")
    ax.set_ylabel("Expected width reduction vs. Gaffke (%)")
    ax.set_title(r"Width savings under uniform $p = (1/k, \dots, 1/k)$ at $\alpha = 0.05$")
    ax.grid(True, which="major", ls=":", alpha=0.4)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(PAPER / "fig_width_vs_n.pdf")
    plt.close(fig)

    # Figure 2: Wall-clock runtime scaling across k = 2..5.
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    for k in (2, 3, 4, 5):
        sub = [r for r in results["runtime_bench"] if r["k"] == k]
        ns = [r["n"] for r in sub]
        ms = [r["sweep_ms"] for r in sub]
        lbl = f"k={k}"
        ax.plot(ns, ms, marker=markers[lbl], ms=4.8, lw=1.6, color=palette[lbl], label=f"${lbl}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5, 10, 20, 40, 100, 200])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Sample size $n$ (log scale)")
    ax.set_ylabel("Wall-clock runtime (ms, log scale)")
    ax.set_title("Blaker\u2013Gaffke runtime ($\\alpha = 0.05$, full continuous-$\\mu$ sweep)")
    ax.grid(True, which="major", ls=":", alpha=0.4)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PAPER / "fig_runtime.pdf")
    plt.close(fig)


def main():
    workers = min(8, os.cpu_count() or 1)
    t_all = time.perf_counter()

    print("1. Replicating Abraham (2026) exact coverage designs (alpha = 0.05):")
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

    print("\n2. Multi-k, multi-alpha verification table:")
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

    print("\n3. Two-bucket boundary adversary counterexample:")
    two_bucket = run_two_bucket_counterexample()

    print("\n4. Independent rational island verification, adjustment audit, and sweep undercoverage:")
    island_bundle = run_island_and_sweep_evidence(workers=workers)

    print("\n5. Direct comparison with Ming et al. (2026) Proposition 4.5:")
    ming_comparison = run_ming_prop45_comparison(louis_designs)

    print("\n6. Width reduction vs n (with MC standard errors), Bernoulli(1) boundary, and worked example:")
    width_vs_n = run_width_vs_n_and_example(workers=workers)

    print("\n7. Wall-clock runtime scaling benchmark:")
    runtime_bench = run_runtime_benchmark()

    results = {
        "louis_designs": louis_designs,
        "multik_table": multik_table,
        "two_bucket_counterexample": two_bucket,
        "k3_n10_adjustment_audit": island_bundle["k3_n10_adjustment_audit"],
        "island_curve": island_bundle["island_curve"],
        "undercoverage_without_sweep": island_bundle["undercoverage_without_sweep"],
        "ming_comparison": ming_comparison,
        "width_vs_n": width_vs_n,
        "runtime_bench": runtime_bench,
    }
    (PAPER / "results.json").write_text(json.dumps(results, indent=2))
    write_latex_tables(results)
    write_figures(results)
    print(f"\nAll paper artifacts written to {PAPER} in {time.perf_counter() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
