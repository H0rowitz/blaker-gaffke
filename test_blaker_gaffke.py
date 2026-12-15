"""Self-contained verification, fuzzing, edge-case, and benchmark suite for blaker_gaffke.

Runs with ONLY numpy + Python stdlib (verifying zero scipy / gaffke dependencies).
Pass `--parity` (with scipy installed) to also cross-check against scipy.special.betainc
and the reference louisabraham/gaffke package.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import blaker_gaffke as bg
from blaker_gaffke import MAX_PASCAL_N, blaker_gaffke_ci, c_reg_betainc, gaffke_ci


# ── Multinomial simplex helpers (inline, zero external imports) ──────────────


def all_counts(n: int, k: int) -> np.ndarray:
    out = []

    def rec(rem: int, left: int, cur: list[int]):
        if left == 1:
            out.append(cur + [rem])
            return
        for c in range(rem + 1):
            rec(rem - c, left - 1, cur + [c])

    rec(n, k, [])
    return np.asarray(out, dtype=np.int64)


def log_multinomial_coeffs(counts: np.ndarray) -> np.ndarray:
    n = int(counts[0].sum())
    lfact = np.array([math.lgamma(i + 1) for i in range(n + 1)], dtype=np.float64)
    return lfact[n] - lfact[counts].sum(axis=1)


def probs_matrix(counts: np.ndarray, lcoeff: np.ndarray, P: np.ndarray) -> np.ndarray:
    P_arr = np.asarray(P, dtype=np.float64)
    with np.errstate(divide="ignore"):
        logP = np.log(P_arr)
    zero_mask = P_arr <= 0.0
    safe_logP = np.where(zero_mask, 0.0, logP)
    impossible = (zero_mask.astype(np.int64) @ (counts > 0).astype(np.int64).T) > 0
    log_probs = safe_logP @ counts.T + lcoeff[None, :]
    return np.where(impossible, 0.0, np.exp(np.minimum(log_probs, 0.0)))


# ── 1. Dependency isolation & edge-case tests ────────────────────────────────


def test_dependency_isolation():
    assert "scipy" not in sys.modules, "blaker_gaffke must not import scipy"
    assert "gaffke" not in sys.modules, "blaker_gaffke must not import external gaffke"
    print("[PASS] Dependency isolation: zero scipy, zero external gaffke")


def _expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {fn.__name__}({args}, {kwargs})")


def test_validation_and_edges():
    # Bad inputs must raise ValueError
    _expect_raises(ValueError, blaker_gaffke_ci, [], [])
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0])
    _expect_raises(ValueError, blaker_gaffke_ci, [[1, 2]], [[0.0, 1.0]])
    _expect_raises(ValueError, blaker_gaffke_ci, [-1, 5], [0.0, 1.0])
    _expect_raises(ValueError, blaker_gaffke_ci, [0, 0], [0.0, 1.0])
    _expect_raises(ValueError, blaker_gaffke_ci, [1.5, 2.5], [0.0, 1.0])
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, float("nan")])
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, float("inf")])
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, 1.0], alpha=0.0)
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, 1.0], alpha=1.0)
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, 1.0], alpha=float("nan"))
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, 1.0], tol=0.0)
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, 1.0], tol=-1e-4)
    _expect_raises(ValueError, blaker_gaffke_ci, [1, 2], [0.0, 1.0], tol=float("inf"))
    _expect_raises(ValueError, blaker_gaffke_ci, [100, 100, 57], [0.0, 0.5, 1.0])  # n = 257 > MAX_PASCAL_N
    _expect_raises(NotImplementedError, blaker_gaffke_ci, [1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5])

    _expect_raises(ValueError, gaffke_ci, [], [])
    _expect_raises(ValueError, gaffke_ci, [-1, 2], [0, 1])
    _expect_raises(ValueError, gaffke_ci, [1, 2], [0, 1], alpha=0.0)
    _expect_raises(ValueError, gaffke_ci, [1, 2], [0, 1], tol=0.0)

    # k = 1 and merged duplicates
    r1 = blaker_gaffke_ci([7], [3.5])
    assert r1["lower"] == 3.5 and r1["upper"] == 3.5
    r1m = blaker_gaffke_ci([2, 5], [3.5, 3.5])
    assert r1m["lower"] == 3.5 and r1m["upper"] == 3.5
    g0 = gaffke_ci([0, 0, 0], [-2.0, 0.0, 5.0])
    assert g0["lower"] == -2.0 and g0["upper"] == 5.0

    # Large k > 32 exercises heap path in C dirichlet_cdf_sf_c & gaffke_ci_c
    for k_big in (6, 20, 40, 80):
        vals = np.linspace(-10.0, 10.0, k_big)
        cnts = np.arange(1, k_big + 1, dtype=np.float64)
        g_big = gaffke_ci(cnts, vals, alpha=0.05)
        mean_big = float(cnts @ vals) / float(cnts.sum())
        assert -10.0 < g_big["lower"] < mean_big < g_big["upper"] < 10.0

    # Unsorted / duplicate / shifted & scaled invariance
    r_canon = blaker_gaffke_ci([2, 3, 5], [0.0, 0.5, 1.0], alpha=0.05, tol=1e-4)
    r_perm = blaker_gaffke_ci([5, 1, 2, 2], [10.0, 0.0, -10.0, 0.0], alpha=0.05, tol=1e-4)
    assert abs((r_perm["lower"] + 10.0) / 20.0 - r_canon["lower"]) < 1e-12
    assert abs((r_perm["upper"] + 10.0) / 20.0 - r_canon["upper"]) < 1e-12

    # n = 1 across k = 2, 3, 4, 5 (catches 0/0 NaN regression!)
    for k in (2, 3, 4, 5):
        v = np.linspace(0.0, 1.0, k)
        cnts = all_counts(1, k)
        lo = np.empty(len(cnts)); hi = np.empty(len(cnts))
        for i, c in enumerate(cnts):
            r = blaker_gaffke_ci(c, v, alpha=0.05, tol=1e-4)
            assert math.isfinite(r["lower"]) and math.isfinite(r["upper"])
            assert r["gaffke_lower"] - 1e-11 <= r["lower"] <= r["upper"] <= r["gaffke_upper"] + 1e-11
            lo[i], hi[i] = r["lower"], r["upper"]
        P = all_counts(10, k).astype(np.float64) / 10.0
        pr = probs_matrix(cnts, log_multinomial_coeffs(cnts), P)
        mus = P @ v
        cov = (pr * ((lo[None, :] <= mus[:, None] + 1e-12) & (mus[:, None] <= hi[None, :] + 1e-12))).sum(axis=1)
        assert float(cov.min()) >= 0.95 - 1e-9, f"n=1 k={k} coverage failed: {cov.min()}"

    # k = 2 at large n = 500 with tiny tol = 1e-10 (must finish in milliseconds!)
    t0 = time.perf_counter()
    r500 = blaker_gaffke_ci([180, 320], [0.0, 1.0], alpha=0.05, tol=1e-10)
    dt500 = (time.perf_counter() - t0) * 1000.0
    assert r500["gaffke_lower"] <= r500["lower"] < 320 / 500 < r500["upper"] <= r500["gaffke_upper"]
    assert dt500 < 100.0, f"k=2 n=500 tol=1e-10 took too long: {dt500:.1f}ms"

    # Cross-check exact Klaschka-Blaker k = 2 against brute-force acceptability scan on n = 1..25
    def brute_blaker_accept(x: int, n: int, p: float) -> float:
        p1 = bg._binom_sf(x, n, p)
        p2 = bg._binom_cdf(x, n, p)
        t = min(p1, p2)
        if p1 <= p2:
            opp = 0.0
            for j in range(x):
                pj = bg._binom_cdf(j, n, p)
                if pj <= t + 1e-13:
                    opp = pj
            return min(1.0, p1 + opp)
        opp = 0.0
        for j in range(x + 1, n + 1):
            pj = bg._binom_sf(j, n, p)
            if pj <= t + 1e-13:
                opp = pj
                break
        return min(1.0, p2 + opp)

    for n in (1, 5, 12, 20):
        for alpha in (0.10, 0.05, 0.01):
            for x in range(n + 1):
                r = blaker_gaffke_ci([n - x, x], [0.0, 1.0], alpha=alpha, tol=1e-7)
                lo, hi = r["lower"], r["upper"]
                if x > 0:
                    # Strictly inside (g_lo, lo - 1e-5) must have acceptability <= alpha!
                    if lo > r["gaffke_lower"] + 2e-5:
                        pts = np.linspace(r["gaffke_lower"] + 1e-6, lo - 1e-5, 25)
                        for p in pts:
                            assert brute_blaker_accept(x, n, float(p)) <= alpha + 1e-10
                    # Just above lo must be accepted
                    assert brute_blaker_accept(x, n, min(1.0, lo + 1e-5)) > alpha - 1e-10
                if x < n:
                    assert brute_blaker_accept(x, n, max(0.0, hi - 1e-5)) > alpha - 1e-10

    # Concurrent multi-threaded Python calls (tests pthread_once + concurrent k=5 pthread pools)
    jobs = [
        ([3, 4, 3], [0.0, 0.5, 1.0]),
        ([1, 2, 3, 2], [0.0, 1 / 3, 2 / 3, 1.0]),
        ([1, 1, 2, 3, 3], [1.0, 2.0, 3.0, 4.0, 5.0]),
        ([0, 2, 3, 4, 3], [1.0, 2.0, 3.0, 4.0, 5.0]),
    ] * 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda j: blaker_gaffke_ci(j[0], j[1], alpha=0.05), jobs))
    for i in range(4):
        assert abs(res[i]["lower"] - res[i + 4]["lower"]) < 1e-12
        assert abs(res[i]["upper"] - res[i + 4]["upper"]) < 1e-12

    print("[PASS] Validation, edge cases (n=1, k=1, k=2..80, n=500, n=257 guard), Klaschka k=2, concurrency")


# ── 2. Forced-LMI + full gradient-interval soundness fuzzer ──────────────────


def test_lmi_soundness_fuzzer():
    rng = np.random.default_rng(20261215)
    lib = bg._LIB
    cd, ci = ctypes.c_double, ctypes.c_int

    total_boxes = 0
    total_grad_checks = 0

    # k = 3
    for n, v1 in [(2, 0.5), (10, 0.5), (30, 0.25), (60, 0.7)]:
        v = np.array([0.0, v1, 1.0], dtype=np.float64)
        a = np.empty(n + 1, dtype=np.int64); b = np.empty(n + 1, dtype=np.int64)
        for vary_mu in (False, True):
            for _ in range(80):
                mu0 = float(rng.uniform(0.08, 0.85))
                mu1 = min(0.95, mu0 + float(rng.uniform(0.002, 0.05))) if vary_mu else mu0
                thr = float(rng.uniform(0.01, 0.08))
                lib.trace_staircases_k3_c(n, bg._dp(v), mu0, mu1, thr, bg._ip(a), bg._ip(b))
                p1m = max(min(mu0 / v1, (1 - mu0) / (1 - v1)), min(mu1 / v1, (1 - mu1) / (1 - v1)))
                t0 = float(rng.uniform(0.0, max(1e-6, 0.85 * p1m)))
                if rng.random() < 0.25:
                    t0 = 0.0
                t1 = min(p1m, t0 + float(rng.uniform(0.005, 0.25)))
                fm = cd(0.0); mf = ci(0)
                ub = lib.eval_box_ub_lmi_k3_c(n, v1, mu0, mu1, t0, t1, bg._ip(a), bg._ip(b), ctypes.byref(fm), ctypes.byref(mf))
                assert math.isfinite(ub)
                total_boxes += 1
                for _ in range(20):
                    mu = float(rng.uniform(mu0, mu1)) if vary_mu else mu0
                    pm_mu = min(mu / v1, (1 - mu) / (1 - v1))
                    if t0 > pm_mu + 1e-12:
                        continue
                    t = float(rng.uniform(t0, min(t1, pm_mu)))
                    fval = lib.eval_prob_grad_k3_c(n, v1, mu, t, bg._ip(a), bg._ip(b), None, None)
                    assert fval <= ub + 1e-10, f"k=3 LMI violation: f={fval} > ub={ub}"

    # k = 4 (tests LMI UB AND both gradient intervals [G_lo[0..1], G_hi[0..1]])
    for n, (v1, v2) in [(2, (1 / 3, 2 / 3)), (10, (1 / 3, 2 / 3)), (25, (0.2, 0.75))]:
        v = np.array([0.0, v1, v2, 1.0], dtype=np.float64)
        a = np.empty((n + 1, n + 1), dtype=np.int64); b = np.empty((n + 1, n + 1), dtype=np.int64)
        for vary_mu in (False, True):
            for _ in range(80):
                mu0 = float(rng.uniform(0.12, 0.82))
                mu1 = min(0.92, mu0 + float(rng.uniform(0.002, 0.04))) if vary_mu else mu0
                thr = float(rng.uniform(0.01, 0.07))
                lib.trace_staircases_k4_c(n, bg._dp(v), mu0, mu1, thr, bg._ip(a), bg._ip(b))
                x0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.4))
                y0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.4))
                if mu1 - v1 * x0 - v2 * y0 < 0.02 or (1 - mu0) - (1 - v1) * x0 - (1 - v2) * y0 < 0.02:
                    x0 *= 0.3; y0 *= 0.3
                x1 = min(1.0, x0 + float(rng.uniform(0.01, 0.18)))
                y1 = min(1.0, y0 + float(rng.uniform(0.01, 0.18)))
                f_c, ax, ay = cd(0.0), cd(0.0), cd(0.0)
                glo = np.zeros(2, dtype=np.float64); ghi = np.zeros(2, dtype=np.float64)
                hg, ha = ci(0), ci(0)
                ub = lib.eval_box_ub_lmi_k4_c(
                    n, v1, v2, mu0, mu1, x0, x1, y0, y1, bg._ip(a), bg._ip(b),
                    ctypes.byref(f_c), ctypes.byref(ax), ctypes.byref(ay),
                    bg._dp(glo), bg._dp(ghi), ctypes.byref(hg), ctypes.byref(ha),
                )
                assert math.isfinite(ub)
                total_boxes += 1
                for _ in range(20):
                    mu = float(rng.uniform(mu0, mu1)) if vary_mu else mu0
                    x = float(rng.uniform(x0, x1)); y = float(rng.uniform(y0, y1))
                    p3 = mu - v1 * x - v2 * y; p0 = 1.0 - x - y - p3
                    if p3 < -1e-12 or p0 < -1e-12:
                        continue
                    g1, g2 = cd(0.0), cd(0.0)
                    fval = lib.eval_prob_grad_k4_c(n, v1, v2, mu, x, y, bg._ip(a), bg._ip(b), ctypes.byref(g1), ctypes.byref(g2), None)
                    assert fval <= ub + 1e-10, f"k=4 LMI violation: f={fval} > ub={ub}"
                    if hg.value:
                        assert glo[0] - 1e-9 <= g1.value <= ghi[0] + 1e-9, f"k=4 g1 OOB: {g1.value} not in [{glo[0]}, {ghi[0]}]"
                        assert glo[1] - 1e-9 <= g2.value <= ghi[1] + 1e-9, f"k=4 g2 OOB: {g2.value} not in [{glo[1]}, {ghi[1]}]"
                        total_grad_checks += 2

    # k = 5 (tests LMI UB AND all 3 gradient intervals [G_lo[0..2], G_hi[0..2]])
    for n in (2, 10, 20):
        v1, v2, v3 = 0.25, 0.5, 0.75
        v = np.array([0.0, v1, v2, v3, 1.0], dtype=np.float64)
        a = np.empty((n + 1, n + 1, n + 1), dtype=np.int64); b = np.empty((n + 1, n + 1, n + 1), dtype=np.int64)
        for vary_mu in (False, True):
            for _ in range(60):
                mu0 = float(rng.uniform(0.15, 0.80))
                mu1 = min(0.90, mu0 + float(rng.uniform(0.002, 0.03))) if vary_mu else mu0
                thr = float(rng.uniform(0.01, 0.07))
                lib.trace_staircases_k5_c(n, bg._dp(v), mu0, mu1, thr, bg._ip(a), bg._ip(b))
                x0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.25))
                y0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.25))
                z0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.25))
                if mu1 - v1 * x0 - v2 * y0 - v3 * z0 < 0.02 or (1 - mu0) - (1 - v1) * x0 - (1 - v2) * y0 - (1 - v3) * z0 < 0.02:
                    x0 *= 0.25; y0 *= 0.25; z0 *= 0.25
                x1 = min(1.0, x0 + float(rng.uniform(0.01, 0.14)))
                y1 = min(1.0, y0 + float(rng.uniform(0.01, 0.14)))
                z1 = min(1.0, z0 + float(rng.uniform(0.01, 0.14)))
                f_c, ax, ay, az = cd(0.0), cd(0.0), cd(0.0), cd(0.0)
                glo = np.zeros(3, dtype=np.float64); ghi = np.zeros(3, dtype=np.float64)
                hg, ha = ci(0), ci(0)
                ub = lib.eval_box_ub_lmi_k5_c(
                    n, v1, v2, v3, mu0, mu1, x0, x1, y0, y1, z0, z1, bg._ip(a), bg._ip(b),
                    ctypes.byref(f_c), ctypes.byref(ax), ctypes.byref(ay), ctypes.byref(az),
                    bg._dp(glo), bg._dp(ghi), ctypes.byref(hg), ctypes.byref(ha),
                )
                assert math.isfinite(ub)
                total_boxes += 1
                for _ in range(20):
                    mu = float(rng.uniform(mu0, mu1)) if vary_mu else mu0
                    x = float(rng.uniform(x0, x1)); y = float(rng.uniform(y0, y1)); z = float(rng.uniform(z0, z1))
                    p4 = mu - v1 * x - v2 * y - v3 * z; p0 = 1.0 - x - y - z - p4
                    if p4 < -1e-12 or p0 < -1e-12:
                        continue
                    g1, g2, g3 = cd(0.0), cd(0.0), cd(0.0)
                    fval = lib.eval_prob_grad_k5_c(n, v1, v2, v3, mu, x, y, z, bg._ip(a), bg._ip(b), ctypes.byref(g1), ctypes.byref(g2), ctypes.byref(g3), None)
                    assert fval <= ub + 1e-10, f"k=5 LMI violation: f={fval} > ub={ub}"
                    if hg.value:
                        for d, gv in enumerate((g1.value, g2.value, g3.value)):
                            assert glo[d] - 1e-9 <= gv <= ghi[d] + 1e-9, f"k=5 g{d+1} OOB: {gv} not in [{glo[d]}, {ghi[d]}]"
                        total_grad_checks += 3

    print(f"[PASS] Forced-LMI soundness fuzzer: {total_boxes} boxes, {total_grad_checks} gradient-interval checks, 0 violations")


# ── 3. Exhaustive 15-config coverage + subset + island suite ─────────────────


def verify_config(label: str, v_list: list[float], n: int, alpha: float, ver_step: int, tol: float | None = None):
    v = np.asarray(v_list, dtype=np.float64)
    k = len(v)
    cnts = all_counts(n, k)
    lcf = log_multinomial_coeffs(cnts)
    M = len(cnts)

    lo = np.empty(M); hi = np.empty(M)
    glo = np.empty(M); ghi = np.empty(M)
    times = np.empty(M)
    total_islands = 0

    for i in range(M):
        r = blaker_gaffke_ci(cnts[i], v, alpha=alpha, tol=tol, certify_islands=True)
        lo[i], hi[i] = r["lower"], r["upper"]
        glo[i], ghi[i] = r["gaffke_lower"], r["gaffke_upper"]
        times[i] = r["elapsed_ms"]
        total_islands += r["stats"].islands_found

    max_lo_viol = float(np.max(glo - lo))
    max_hi_viol = float(np.max(hi - ghi))
    subset_ok = (max_lo_viol <= 1e-11) and (max_hi_viol <= 1e-11)

    P_ver = all_counts(ver_step, k).astype(np.float64) / float(ver_step)
    pr_ver = probs_matrix(cnts, lcf, P_ver)
    mus_ver = P_ver @ v

    cov_bg = (pr_ver * ((lo[None, :] <= mus_ver[:, None] + 1e-12) & (mus_ver[:, None] <= hi[None, :] + 1e-12))).sum(axis=1)
    cov_g  = (pr_ver * ((glo[None, :] <= mus_ver[:, None] + 1e-12) & (mus_ver[:, None] <= ghi[None, :] + 1e-12))).sum(axis=1)

    ew_bg = float((pr_ver @ (hi - lo)).mean())
    ew_g  = float((pr_ver @ (ghi - glo)).mean())
    gain_pct = 100.0 * (ew_bg / ew_g - 1.0)
    min_cov = float(cov_bg.min())
    g_min_cov = float(cov_g.min())

    print(
        f"  {label:<20} α={alpha:4.2f} M={M:3d} ({len(P_ver):4d}p) | "
        f"MinCov={min_cov:.4f} (G={g_min_cov:.4f}) | "
        f"MeanW={ew_bg:.4f} vs {ew_g:.4f} ({gain_pct:+6.2f}%) | "
        f"sub={subset_ok} isl={total_islands:2d} | med={float(np.median(times)):5.1f}ms"
    )
    assert subset_ok, f"Subset violation on {label}: lo={max_lo_viol}, hi={max_hi_viol}"
    assert min_cov >= 1.0 - alpha - 1e-9, f"Coverage violation on {label}: {min_cov} < {1 - alpha}"


def test_exhaustive_suite():
    print("Running 15-config exhaustive coverage & subset suite:")
    t0 = time.perf_counter()
    for alpha in (0.10, 0.05, 0.01):
        verify_config(f"k2_n20_a{int(alpha * 100)}", [0.0, 1.0], 20, alpha, ver_step=500, tol=1e-4)
    for alpha in (0.10, 0.05, 0.01):
        verify_config(f"k3_sym_n10_a{int(alpha * 100)}", [0.0, 0.5, 1.0], 10, alpha, ver_step=80, tol=1e-4)
    verify_config("k3_sym_n20_a5", [0.0, 0.5, 1.0], 20, 0.05, ver_step=80, tol=2e-4)
    verify_config("k3_asym_n10_a5", [0.0, 0.25, 1.0], 10, 0.05, ver_step=80, tol=1e-4)
    for alpha in (0.10, 0.05, 0.01):
        verify_config(f"k4_n5_a{int(alpha * 100)}", [0.0, 1 / 3, 2 / 3, 1.0], 5, alpha, ver_step=24, tol=3e-4)
    verify_config("k4_n10_a5", [0.0, 1 / 3, 2 / 3, 1.0], 10, 0.05, ver_step=24, tol=5e-4)
    for alpha in (0.10, 0.05, 0.01):
        verify_config(f"k5_n5_a{int(alpha * 100)}", [1.0, 2.0, 3.0, 4.0, 5.0], 5, alpha, ver_step=12, tol=5e-4)
    print(f"[PASS] All 15 exhaustive configurations passed in {time.perf_counter() - t0:.1f}s")


# ── 4. Speed regression check (k = 3, 4, 5) ──────────────────────────────────


def test_speed_regression():
    print("Speed check (certified, α = 0.05):")
    cases = [
        ("k=3 n=200", [40, 80, 80], [0.0, 0.5, 1.0], 1e-4),
        ("k=4 n=40 ", [5, 10, 15, 10], [0.0, 1 / 3, 2 / 3, 1.0], 3e-4),
        ("k=5 n=15 ", [1, 2, 3, 5, 4], [1.0, 2.0, 3.0, 4.0, 5.0], 5e-4),
        ("k=5 n=20 ", [1, 2, 4, 7, 6], [1.0, 2.0, 3.0, 4.0, 5.0], 5e-4),
        ("k=5 n=30 ", [2, 3, 6, 10, 9], [1.0, 2.0, 3.0, 4.0, 5.0], 5e-4),
    ]
    for label, c, v, tol in cases:
        r = blaker_gaffke_ci(c, v, alpha=0.05, tol=tol, certify_islands=True)
        print(
            f"  {label} | [{r['lower']:.4f}, {r['upper']:.4f}] vs Gaffke [{r['gaffke_lower']:.4f}, {r['gaffke_upper']:.4f}] "
            f"({r['width_reduction_pct']:+.2f}%) | {r['elapsed_ms']:7.1f} ms | ub={r['stats'].ub_evals}"
        )


# ── 5. Optional parity check vs scipy & reference gaffke ─────────────────────


def test_external_parity():
    from scipy.special import betainc

    gaffke_src = os.environ.get("GAFFKE_SRC")
    if gaffke_src:
        sys.path.insert(0, gaffke_src)
    from gaffke import gaffke_ci as ref_gaffke_ci

    rng = np.random.default_rng(42)

    # reg_betainc_c vs scipy.special.betainc (up to n = 500 extreme tails)
    max_beta_err = 0.0
    for a, b, x in [
        (1, 1, 0.5), (1, 500, 1e-4), (500, 1, 1 - 1e-4), (250, 250, 0.45), (250, 250, 0.55),
        (5, 495, 0.005), (495, 5, 0.995), (0.5, 0.5, 0.1), (100, 400, 0.2),
    ]:
        err = abs(c_reg_betainc(a, b, x) - float(betainc(a, b, x)))
        max_beta_err = max(max_beta_err, err)
    for _ in range(200):
        n = int(rng.integers(1, 501))
        x_cnt = int(rng.integers(1, n + 1))
        p = float(rng.uniform(1e-5, 1.0 - 1e-5))
        err = abs(c_reg_betainc(x_cnt, n - x_cnt + 1, p) - float(betainc(x_cnt, n - x_cnt + 1, p)))
        max_beta_err = max(max_beta_err, err)
    assert max_beta_err < 1e-12, f"reg_betainc_c max err {max_beta_err}"

    # Standalone gaffke_ci vs louisabraham/gaffke across k = 2..50, n = 0..5000, varied alpha
    max_g_err = 0.0
    for k in (2, 3, 4, 5, 10, 20, 50):
        for alpha in (1e-4, 0.01, 0.05, 0.2, 0.5, 0.9):
            for _ in range(5):
                v = np.sort(rng.uniform(-50.0, 100.0, size=k))
                if rng.random() < 0.3:
                    v = rng.permutation(v)
                scale = int(rng.choice([1, 5, 25, 200, 2000]))
                c = rng.integers(0, scale + 1, size=k)
                if rng.random() < 0.3:
                    c[rng.random(k) < 0.5] = 0
                ours = gaffke_ci(c, v, alpha=alpha, tol=1e-12)
                ref = ref_gaffke_ci(c, v, alpha=alpha, tol=1e-12)
                span = max(1.0, float(v.max() - v.min()))
                err = max(abs(ours["lower"] - ref["lower"]), abs(ours["upper"] - ref["upper"])) / span
                max_g_err = max(max_g_err, err)
    # Extreme high-count / narrow-tail / high-k stress cases (N = 100k, k = 100, alpha = 1e-6 & 0.99)
    for c_ex, v_ex, a_ex in [
        ([1, 100000, 1], [0.0, 0.5, 1.0], 0.05),
        ([100000, 1, 0, 1], [0.0, 0.2, 0.8, 1.0], 1e-6),
        ([1, 0, 100000], [-1000.0, 0.0, 1000.0], 0.99),
        (np.ones(100) * 1000, np.linspace(0.0, 1.0, 100), 0.05),
        ([0.1, 0.5, 10.0, 0.2], [1.0, 2.0, 3.0, 4.0], 0.05),
        ([0, 0, 0, 0], [0.0, 1.0, 2.0, 3.0], 0.05),
    ]:
        ours = gaffke_ci(c_ex, v_ex, alpha=a_ex, tol=1e-12)
        ref = ref_gaffke_ci(c_ex, v_ex, alpha=a_ex, tol=1e-12)
        span = max(1.0, float(np.max(v_ex) - np.min(v_ex)))
        err = max(abs(ours["lower"] - ref["lower"]), abs(ours["upper"] - ref["upper"])) / span
        max_g_err = max(max_g_err, err)
    assert max_g_err < 1e-11, f"gaffke_ci max relative err {max_g_err}"
    print(f"[PASS] External parity: reg_betainc max err={max_beta_err:.2e}, gaffke_ci max rel err={max_g_err:.2e} (216 cases, k=2..100)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity", action="store_true", help="Cross-check against scipy & reference gaffke")
    args = parser.parse_args()

    test_dependency_isolation()
    test_validation_and_edges()
    test_lmi_soundness_fuzzer()
    test_exhaustive_suite()
    test_speed_regression()
    if args.parity:
        test_external_parity()


if __name__ == "__main__":
    main()
