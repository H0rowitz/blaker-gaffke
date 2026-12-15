"""Self-contained verification, adversarial regression, fuzzing, and benchmark suite for blaker_gaffke.

Runs with ONLY numpy + Python stdlib (verifying zero scipy / gaffke dependencies).
Pass `--parity` (with scipy and reference gaffke installed) to also cross-check against
scipy.special.betainc and the reference louisabraham/gaffke package.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
from fractions import Fraction as Q
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import blaker_gaffke as bg
from blaker_gaffke import (
    BG_STATUS_EXCLUDED,
    BG_STATUS_UNRESOLVED,
    BG_STATUS_WITNESS,
    MAX_PASCAL_N,
    blaker_gaffke_ci,
    c_reg_betainc,
    gaffke_ci,
)


# Multinomial simplex helpers (inline, zero external imports).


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


def _exact_k3_scores(n: int, mu: Q) -> dict[tuple[int, int, int], Q]:
    """Independent exact rational Gaffke scores on v = (0, 1/2, 1)."""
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

    out = {}
    for c in range(n + 1):
        for b in range(n - c + 1):
            a = n - b - c
            out[(a, b, c)] = min(cdf(a + 1, b, c), Q(1) - cdf(a, b, c + 1))
    return out


def _exact_k3_mass(region: set[tuple[int, int, int]], mu: Q, middle: Q) -> Q:
    p0 = Q(1) - mu - middle / 2
    p2 = mu - middle / 2
    assert p0 >= 0 and middle >= 0 and p2 >= 0 and p0 + middle + p2 == 1
    return sum(
        math.comb(a + b + c, c) * math.comb(a + b, b) * (p0 ** a) * (middle ** b) * (p2 ** c)
        for a, b, c in region
    )


# 1. Dependency isolation and edge-case tests.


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
    # Bad inputs must raise ValueError.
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

    # k = 1 and merged duplicates.
    r1 = blaker_gaffke_ci([7], [3.5])
    assert r1["lower"] == 3.5 and r1["upper"] == 3.5
    r1m = blaker_gaffke_ci([2, 5], [3.5, 3.5])
    assert r1m["lower"] == 3.5 and r1m["upper"] == 3.5
    g0 = gaffke_ci([0, 0, 0], [-2.0, 0.0, 5.0])
    assert g0["lower"] == -2.0 and g0["upper"] == 5.0

    # Floating-point endpoint edge cases: adjacent doubles and tiny alpha.
    v_adj = [1.0, float(np.nextafter(1.0, 2.0))]
    r_adj = blaker_gaffke_ci([0, 6], v_adj, alpha=0.05)
    g_adj = gaffke_ci([0, 6], v_adj, alpha=0.05)
    assert r_adj["lower"] == v_adj[0] and r_adj["upper"] == v_adj[1], f"Adjacent-double inward rounding: {r_adj}"
    assert g_adj["lower"] == v_adj[0] and g_adj["upper"] == v_adj[1], f"Gaffke adjacent-double rounding: {g_adj}"
    r_adj_lo = blaker_gaffke_ci([6, 0], v_adj, alpha=0.05)
    assert r_adj_lo["lower"] == v_adj[0] and r_adj_lo["upper"] == v_adj[1]

    r_tiny_hi = blaker_gaffke_ci([0, 1], [0.0, 1.0], alpha=1e-14)
    g_tiny_hi = gaffke_ci([0, 1], [0.0, 1.0], alpha=1e-14)
    assert r_tiny_hi["lower"] <= 1e-14 and r_tiny_hi["upper"] == 1.0, f"Tiny alpha lower > alpha: {r_tiny_hi}"
    assert g_tiny_hi["lower"] <= 5e-15 and g_tiny_hi["upper"] == 1.0, f"Gaffke tiny alpha lower > alpha/2: {g_tiny_hi}"
    r_tiny_lo = blaker_gaffke_ci([1, 0], [0.0, 1.0], alpha=1e-14)
    assert r_tiny_lo["lower"] == 0.0 and r_tiny_lo["upper"] >= 1.0 - 1e-14

    # Strictness counterexample (n = 2, x = (0, 0, 2), alpha = 0.5 -> I_BG == I_G == [0.5, 1])
    # and strict improvement example (n = 1, x = (0, 0, 1), alpha = 0.05 -> L_BG = 0.05 > 0.025 = L_G).
    r_eq = blaker_gaffke_ci([0, 0, 2], [0.0, 0.5, 1.0], alpha=0.5, tol=1e-6)
    assert abs(r_eq["lower"] - 0.5) < 1e-5 and r_eq["upper"] == 1.0
    assert abs(r_eq["gaffke_lower"] - 0.5) < 1e-10 and r_eq["gaffke_upper"] == 1.0
    r_strict = blaker_gaffke_ci([0, 0, 1], [0.0, 0.5, 1.0], alpha=0.05, tol=1e-5)
    assert 0.0499 <= r_strict["lower"] <= 0.0501 and abs(r_strict["gaffke_lower"] - 0.025) < 1e-10

    # High alpha where sample mean is outside A(x): verify mu_eq bracketing and coverage.
    r_hi = blaker_gaffke_ci([7, 3, 0], [0.0, 0.1, 1.0], alpha=0.70, tol=2e-4)
    assert r_hi["gaffke_lower"] <= r_hi["lower"] < r_hi["upper"] <= r_hi["gaffke_upper"]
    assert r_hi["lower"] > 0.031  # sample mean 0.030 is excluded at alpha = 0.70
    v_skew = np.array([0.0, 0.1, 1.0])
    cnts5 = all_counts(5, 3)
    lo5 = np.empty(len(cnts5))
    hi5 = np.empty(len(cnts5))
    for i, c in enumerate(cnts5):
        rr = blaker_gaffke_ci(c, v_skew, alpha=0.70, tol=2e-4)
        assert rr["gaffke_lower"] <= rr["lower"] <= rr["upper"] <= rr["gaffke_upper"]
        lo5[i], hi5[i] = rr["lower"], rr["upper"]
    P5 = all_counts(40, 3).astype(np.float64) / 40.0
    pr5 = probs_matrix(cnts5, log_multinomial_coeffs(cnts5), P5)
    mus5 = P5 @ v_skew
    cov5 = (pr5 * ((lo5[None, :] <= mus5[:, None] + 1e-12) & (mus5[:, None] <= hi5[None, :] + 1e-12))).sum(axis=1)
    assert float(cov5.min()) >= 0.30 - 1e-9

    # Large k > 32 exercises heap path in C dirichlet_cdf_sf_c and gaffke_ci_c.
    for k_big in (6, 20, 40, 80):
        vals = np.linspace(-10.0, 10.0, k_big)
        cnts = np.arange(1, k_big + 1, dtype=np.float64)
        g_big = gaffke_ci(cnts, vals, alpha=0.05)
        mean_big = float(cnts @ vals) / float(cnts.sum())
        assert -10.0 < g_big["lower"] < mean_big < g_big["upper"] < 10.0

    # Unsorted / duplicate / shifted and scaled invariance.
    r_canon = blaker_gaffke_ci([2, 3, 5], [0.0, 0.5, 1.0], alpha=0.05, tol=1e-4)
    r_perm = blaker_gaffke_ci([5, 1, 2, 2], [10.0, 0.0, -10.0, 0.0], alpha=0.05, tol=1e-4)
    assert abs((r_perm["lower"] + 10.0) / 20.0 - r_canon["lower"]) < 1e-12
    assert abs((r_perm["upper"] + 10.0) / 20.0 - r_canon["upper"]) < 1e-12

    # n = 1 across k = 2, 3, 4, 5.
    for k in (2, 3, 4, 5):
        v = np.linspace(0.0, 1.0, k)
        cnts = all_counts(1, k)
        lo = np.empty(len(cnts))
        hi = np.empty(len(cnts))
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

    # k = 2 at n = 500 with tol = 1e-10.
    t0 = time.perf_counter()
    r500 = blaker_gaffke_ci([180, 320], [0.0, 1.0], alpha=0.05, tol=1e-10)
    dt500 = (time.perf_counter() - t0) * 1000.0
    assert r500["gaffke_lower"] <= r500["lower"] < 320 / 500 < r500["upper"] <= r500["gaffke_upper"]
    assert dt500 < 100.0, f"k=2 n=500 tol=1e-10 took too long: {dt500:.1f}ms"

    # Cross-check Klaschka-Blaker k = 2 against brute-force acceptability scan.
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
                    if lo > r["gaffke_lower"] + 2e-5:
                        pts = np.linspace(r["gaffke_lower"] + 1e-6, lo - 1e-5, 25)
                        for p in pts:
                            assert brute_blaker_accept(x, n, float(p)) <= alpha + 1e-10
                    assert brute_blaker_accept(x, n, min(1.0, lo + 1e-5)) > alpha - 1e-10
                if x < n:
                    assert brute_blaker_accept(x, n, max(0.0, hi - 1e-5)) > alpha - 1e-10

    # Concurrent multi-threaded Python calls.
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

    print("[PASS] Validation, floating edge cases (adjacent doubles, alpha=1e-14, high-alpha), strictness cases, k=2, concurrency")


# 2. Adversarial regression tests for tri-state search, both branches, small-box & budget exits, and skipped sweep.


def test_narrow_slices_and_extreme_supports():
    lib = bg._LIB
    cd, ci, ref = ctypes.c_double, ctypes.c_int, ctypes.byref
    v = np.array([0., .5, 1.])
    pe, ue, w = ci(), ci(), cd()
    n = 100
    lo, hi = .15, .15 + 9e-16
    alpha = .1339604125278027
    x = np.array([75, 10, 15])
    a = np.empty(n + 1, dtype=np.int64)
    b = np.empty_like(a)
    threshold = min(bg._gaffke_p_lo_hi(x, v, hi)[0], bg._gaffke_p_lo_hi(x, v, lo)[1])
    lib.trace_staircases_k3_c(n, bg._dp(v), lo, hi, threshold, bg._ip(a), bg._ip(b))
    # Verify a witness for the supplied staircase at the right edge.
    region = {(n - j - k, j, k) for k in range(n + 1) for j in range(n + 1 - k)
              if j >= a[k] or j <= b[k]}
    assert _exact_k3_mass(region, Q(hi), Q("0.01146717266437567")) > Q(alpha)
    status = lib.certify_mubox_k3_c(
        n, .5, lo, hi, alpha, bg._ip(a), bg._ip(b), -1., 600, ref(w), ref(pe), ref(ue)
    )
    assert status in (BG_STATUS_UNRESOLVED, BG_STATUS_WITNESS), (status, ue.value)

    # At zero interior mass the event of at least one top observation
    # has probability 1 - (1 - mu)^n, even for an interval narrower than 1e-15.
    hi = 9e-16
    for k in (3, 4, 5):
        d = k - 2
        n = 100 if k != 5 else 10
        a = np.zeros((n + 1,) * d, dtype=np.int64)
        a[0] = n + 1
        b = np.full_like(a, -1)
        vals = tuple(i / (k - 1) for i in range(1, k - 1))
        args = (n, *vals, 0., hi)
        stairs = (bg._ip(a), bg._ip(b))
        f, has_anchor, has_grad = cd(), ci(), ci()
        aux = [ref(cd()) for _ in range(d)] + [None, None, ref(has_grad)] if d > 1 else []
        bound = getattr(lib, f"eval_box_ub_lmi_k{k}_c")(
            *args, *([0., 0.] * d), *stairs, ref(f), *aux, ref(has_anchor)
        )
        exact = 1 - (1 - Q(hi)) ** n
        assert has_anchor.value and bound >= float(exact) * (1 - 1e-12), (k, bound, float(exact))
        inputs = [-1.] if d == 1 else [None] * d + [0]
        status = getattr(lib, f"certify_mubox_k{k}_c")(
            *args, float(exact * 2 / 3), *stairs, *inputs, 600,
            *[ref(cd()) for _ in range(d)], ref(pe), ref(ue)
        )
        assert status in (BG_STATUS_UNRESOLVED, BG_STATUS_WITNESS), (k, status)

    # With one middle observation, gamma = 2*mu below the first jump.
    a = np.array([1, 0], dtype=np.int64)
    b = np.array([-1, -1], dtype=np.int64)
    status = lib.certified_point_k3_c(
        1, .5, 4e-16, 6e-16, bg._ip(a), bg._ip(b), -1., 100, ref(w), ref(pe), ref(ue)
    )
    assert status == BG_STATUS_WITNESS and w.value == 8e-16
    for sweep in (True, False):
        out = blaker_gaffke_ci([0, 1, 0], v, alpha=6e-16, tol=1e-17, certify_islands=sweep)
        assert out["lower"] <= 3e-16

    with np.errstate(over="raise", invalid="raise"):
        for middle in (5e307, 9e307, -9e307):
            support = [-1e308, middle, 1e308]
            for solver in (gaffke_ci, blaker_gaffke_ci):
                result = solver([0, 3, 0], support)
                assert support[0] <= result["lower"] <= middle <= result["upper"] <= support[-1]
        wide = blaker_gaffke_ci([1, 1], [-1e308, 1e308])
        assert math.isfinite(wide["width_reduction_pct"])
    _expect_raises(ValueError, blaker_gaffke_ci, [0, 1, 0], [0., 1e-20, 1.])
    assert bg.c_dirichlet_cdf_sf(np.array([1.]), np.array([.5]), .5) == (1., 1.)
    print("[PASS] Narrow mean boxes, tiny feasible slices, inclusive tails and extreme support ranges")


def test_adversarial_solver_regressions():
    lib = bg._LIB
    cd, ci = ctypes.c_double, ctypes.c_int

    # 2a. k = 3 independent witness from REVIEW.md (last pending box, child 1 branch).
    x3 = (20, 1, 9)
    n3 = sum(x3)
    v3 = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    a3 = np.empty(n3 + 1, dtype=np.int64)
    b3 = np.empty(n3 + 1, dtype=np.int64)
    mu0, mu1 = Q("0.1742"), Q("0.1743")
    thr3 = min(bg._gaffke_p_lo_hi(np.array(x3), v3, float(mu1))[0], bg._gaffke_p_lo_hi(np.array(x3), v3, float(mu0))[1])
    lib.trace_staircases_k3_c(n3, bg._dp(v3), float(mu0), float(mu1), thr3, bg._ip(a3), bg._ip(b3))
    w = cd(0.0)
    pe, ue = ci(0), ci(0)
    rc_k3_c1 = lib.certify_mubox_k3_c(
        n3, 0.5, float(mu0), float(mu1), 0.05, bg._ip(a3), bg._ip(b3),
        -1.0, 600, ctypes.byref(w), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k3_c1 == BG_STATUS_WITNESS, f"k=3 child-1 witness false verdict: {rc_k3_c1}"
    assert ue.value == 17, f"Expected last-box child-1 hit at ue=17, got {ue.value}"
    # Independent exact rational verification of the returned witness at midpoint mu = 0.17425.
    mid3 = (mu0 + mu1) / 2
    sc_mid = _exact_k3_scores(n3, mid3)
    reg_mid = {y for y, s in sc_mid.items() if s <= sc_mid[x3]}
    exact_p_mid = _exact_k3_mass(reg_mid, mid3, Q(w.value))
    assert exact_p_mid > Q(1, 20), f"Exact rational witness mass <= 0.05: {float(exact_p_mid)}"
    # Exhausted node budget (max_nodes = 0) on the same box must return BG_STATUS_UNRESOLVED.
    rc_k3_bud = lib.certify_mubox_k3_c(
        n3, 0.5, float(mu0), float(mu1), 0.05, bg._ip(a3), bg._ip(b3),
        -1.0, 0, ctypes.byref(w), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k3_bud == BG_STATUS_UNRESOLVED, f"k=3 budget=0 must be UNRESOLVED, got {rc_k3_bud}"
    # Excluded threshold above true supremum must return BG_STATUS_EXCLUDED.
    rc_k3_exc = lib.certify_mubox_k3_c(
        n3, 0.5, float(mu0), float(mu1), 0.20, bg._ip(a3), bg._ip(b3),
        -1.0, 600, ctypes.byref(w), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k3_exc == BG_STATUS_EXCLUDED, f"k=3 excluded must return EXCLUDED, got {rc_k3_exc}"

    # 2b. k = 3 last pending box, child 2 branch (child 1 pruned so heap is empty when child 2 hits).
    x3b = (6, 2, 2)
    n3b = sum(x3b)
    a3b = np.empty(n3b + 1, dtype=np.int64)
    b3b = np.empty(n3b + 1, dtype=np.int64)
    mu_c2 = Q("0.14")
    thr_c2 = min(bg._gaffke_p_lo_hi(np.array(x3b), v3, float(mu_c2)))
    lib.trace_staircases_k3_c(n3b, bg._dp(v3), float(mu_c2), float(mu_c2), thr_c2, bg._ip(a3b), bg._ip(b3b))
    alp_c2 = 0.07687906
    rc_k3_c2 = lib.certify_mubox_k3_c(
        n3b, 0.5, float(mu_c2), float(mu_c2), alp_c2, bg._ip(a3b), bg._ip(b3b),
        -1.0, 600, ctypes.byref(w), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k3_c2 == BG_STATUS_WITNESS, f"k=3 child-2 witness false verdict: {rc_k3_c2}"
    assert ue.value == 18, f"Expected last-box child-2 hit at ue=18, got {ue.value}"
    sc_c2 = _exact_k3_scores(n3b, mu_c2)
    reg_c2 = {y for y, s in sc_c2.items() if s <= sc_c2[x3b]}
    assert float(_exact_k3_mass(reg_c2, mu_c2, Q(w.value))) > alp_c2

    # 2c. k = 3 genuine small-box exit before node budget exhaustion.
    mu_s0, mu_s1 = 0.1484, 0.148402
    thr_s = min(bg._gaffke_p_lo_hi(np.array(x3b), v3, mu_s1)[0], bg._gaffke_p_lo_hi(np.array(x3b), v3, mu_s0)[1])
    lib.trace_staircases_k3_c(n3b, bg._dp(v3), mu_s0, mu_s1, thr_s, bg._ip(a3b), bg._ip(b3b))
    gs = np.linspace(0.129, 0.131, 2001)
    f_mid_s = max(lib.eval_prob_grad_k3_c(n3b, 0.5, 0.5 * (mu_s0 + mu_s1), float(t), bg._ip(a3b), bg._ip(b3b), None, None) for t in gs)
    f_hi_s = max(lib.eval_prob_grad_k3_c(n3b, 0.5, mu_s1, float(t), bg._ip(a3b), bg._ip(b3b), None, None) for t in gs)
    rc_k3_sb = lib.certify_mubox_k3_c(
        n3b, 0.5, mu_s0, mu_s1, 0.5 * (f_mid_s + f_hi_s), bg._ip(a3b), bg._ip(b3b),
        -1.0, 2000, ctypes.byref(w), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k3_sb == BG_STATUS_UNRESOLVED and ue.value < 2 * 2000, f"k=3 small-box exit failed: rc={rc_k3_sb}, ue={ue.value}"

    # 2d. k = 4 last-pending-box child 1, child 2, small-box exit, exhausted budget, and excluded.
    v4 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    n4 = 6
    x4 = np.array([3, 1, 1, 1], dtype=np.int64)
    a4 = np.empty((n4 + 1, n4 + 1), dtype=np.int64)
    b4 = np.empty((n4 + 1, n4 + 1), dtype=np.int64)
    emp = np.array([], dtype=np.float64)
    op1, op2 = cd(0.0), cd(0.0)

    # Child 1 witness on k = 4.
    thr4_c1 = min(bg._gaffke_p_lo_hi(x4, v4, 0.22))
    lib.trace_staircases_k4_c(n4, bg._dp(v4), 0.22, 0.22, thr4_c1, bg._ip(a4), bg._ip(b4))
    rc_k4_c1 = lib.certify_mubox_k4_c(
        n4, 1.0 / 3.0, 2.0 / 3.0, 0.22, 0.22, 0.4240, bg._ip(a4), bg._ip(b4),
        bg._dp(emp), bg._dp(emp), 0, 100, ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k4_c1 == BG_STATUS_WITNESS
    f_w4_c1 = lib.eval_prob_grad_k4_c(n4, 1.0 / 3.0, 2.0 / 3.0, 0.22, op1.value, op2.value, bg._ip(a4), bg._ip(b4), None, None, None)
    assert f_w4_c1 > 0.4240
    # Exhausted budget on k = 4.
    rc_k4_bud = lib.certify_mubox_k4_c(
        n4, 1.0 / 3.0, 2.0 / 3.0, 0.22, 0.22, 0.4240, bg._ip(a4), bg._ip(b4),
        bg._dp(emp), bg._dp(emp), 0, 0, ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k4_bud == BG_STATUS_UNRESOLVED
    # Excluded on k = 4.
    rc_k4_exc = lib.certify_mubox_k4_c(
        n4, 1.0 / 3.0, 2.0 / 3.0, 0.22, 0.22, 0.60, bg._ip(a4), bg._ip(b4),
        bg._dp(emp), bg._dp(emp), 0, 1000, ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k4_exc == BG_STATUS_EXCLUDED

    # Child 2 witness on k = 4.
    v4_c2 = np.array([0.0, 0.4, 0.8, 1.0], dtype=np.float64)
    thr4_c2 = min(bg._gaffke_p_lo_hi(x4, v4_c2, 0.19))
    lib.trace_staircases_k4_c(n4, bg._dp(v4_c2), 0.19, 0.19, thr4_c2, bg._ip(a4), bg._ip(b4))
    rc_k4_c2 = lib.certify_mubox_k4_c(
        n4, 0.4, 0.8, 0.19, 0.19, 0.135112, bg._ip(a4), bg._ip(b4),
        bg._dp(emp), bg._dp(emp), 0, 100, ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k4_c2 == BG_STATUS_WITNESS
    f_w4_c2 = lib.eval_prob_grad_k4_c(n4, 0.4, 0.8, 0.19, op1.value, op2.value, bg._ip(a4), bg._ip(b4), None, None, None)
    assert f_w4_c2 > 0.135112

    # Small-box exit on k = 4 before budget exhaustion.
    thr4_sb = min(bg._gaffke_p_lo_hi(x4, v4, 0.224)[0], bg._gaffke_p_lo_hi(x4, v4, 0.220)[1])
    lib.trace_staircases_k4_c(n4, bg._dp(v4), 0.220, 0.224, thr4_sb, bg._ip(a4), bg._ip(b4))
    rc_k4_sb = lib.certify_mubox_k4_c(
        n4, 1.0 / 3.0, 2.0 / 3.0, 0.220, 0.224, 0.4278409, bg._ip(a4), bg._ip(b4),
        bg._dp(emp), bg._dp(emp), 0, 50000, ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k4_sb == BG_STATUS_UNRESOLVED and ue.value < 2 * 50000

    # 2e. k = 5 witness, excluded, exhausted budget, and genuine small-box exit.
    v5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    n5 = 5
    x5 = np.array([2, 1, 1, 0, 1], dtype=np.int64)
    a5 = np.empty((n5 + 1, n5 + 1, n5 + 1), dtype=np.int64)
    b5 = np.empty((n5 + 1, n5 + 1, n5 + 1), dtype=np.int64)
    thr5 = min(bg._gaffke_p_lo_hi(x5, v5, 0.2501)[0], bg._gaffke_p_lo_hi(x5, v5, 0.2500)[1])
    lib.trace_staircases_k5_c(n5, bg._dp(v5), 0.2500, 0.2501, thr5, bg._ip(a5), bg._ip(b5))
    op3 = cd(0.0)
    rc_k5_wit = lib.certify_mubox_k5_c(
        n5, 0.25, 0.5, 0.75, 0.2500, 0.2501, 0.05, bg._ip(a5), bg._ip(b5),
        bg._dp(emp), bg._dp(emp), bg._dp(emp), 0, 5000,
        ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(op3), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k5_wit == BG_STATUS_WITNESS
    rc_k5_exc = lib.certify_mubox_k5_c(
        n5, 0.25, 0.5, 0.75, 0.2500, 0.2501, 0.99, bg._ip(a5), bg._ip(b5),
        bg._dp(emp), bg._dp(emp), bg._dp(emp), 0, 5000,
        ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(op3), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k5_exc == BG_STATUS_EXCLUDED
    rc_k5_bud = lib.certify_mubox_k5_c(
        n5, 0.25, 0.5, 0.75, 0.2500, 0.2501, 0.6045318, bg._ip(a5), bg._ip(b5),
        bg._dp(emp), bg._dp(emp), bg._dp(emp), 0, 0,
        ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(op3), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k5_bud == BG_STATUS_UNRESOLVED
    rc_k5_sb = lib.certify_mubox_k5_c(
        n5, 0.25, 0.5, 0.75, 0.2500, 0.2501, 0.6045318, bg._ip(a5), bg._ip(b5),
        bg._dp(emp), bg._dp(emp), bg._dp(emp), 0, 50000,
        ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(op3), ctypes.byref(pe), ctypes.byref(ue),
    )
    assert rc_k5_sb == BG_STATUS_UNRESOLVED and ue.value < 50000

    # 2f. Skipped-sweep regression: lo_br strictly above g_lo and within tol of g_lo must still
    # invoke continuous-mu sweep and return the outer endpoint if [g_lo, lo_br] is not excluded.
    r_no = blaker_gaffke_ci([3, 4, 3], [0.0, 0.5, 1.0], alpha=0.05, tol=0.03, certify_islands=False)
    r_sw = blaker_gaffke_ci([3, 4, 3], [0.0, 0.5, 1.0], alpha=0.05, tol=0.03, certify_islands=True)
    assert 0.0 < (r_no["lower"] - r_no["gaffke_lower"]) <= 0.03
    assert r_sw["stats"].cert_boxes > 0, "Continuous-mu sweep was skipped when lo_br <= g_lo + tol"
    assert r_sw["lower"] == r_sw["gaffke_lower"]

    # A fallback search can reach adjacent doubles before the requested tolerance.
    from unittest.mock import patch

    with patch.object(bg, "_gaffke_p_lo_hi", return_value=(0.5, 0.5)), patch.object(
        lib, "certified_point_k3_c", return_value=BG_STATUS_EXCLUDED
    ), patch.object(lib, "certify_mubox_k3_c", side_effect=[BG_STATUS_UNRESOLVED] * 150):
        fallback = blaker_gaffke_ci([5, 1, 4], [0.0, 0.5, 1.0], tol=1e-20)
        assert fallback["stats"].unresolved_boxes > 0
        assert fallback["lower"] == fallback["gaffke_lower"]
        assert fallback["upper"] == fallback["gaffke_upper"]
        assert fallback["stats"].sweep_adjustments == 0

    # 2g. Lemma 2 infeasible-corner box check: v = (0, 0.5, 1), mu = 0.1, u in [0, 0.5] (feasible up to 0.2).
    a_ic = np.empty(11, dtype=np.int64)
    b_ic = np.empty(11, dtype=np.int64)
    thr_ic = min(bg._gaffke_p_lo_hi(np.array([7, 2, 1], dtype=np.int64), v3, 0.1))
    lib.trace_staircases_k3_c(10, bg._dp(v3), 0.1, 0.1, thr_ic, bg._ip(a_ic), bg._ip(b_ic))
    fm_ic = cd(0.0)
    mf_ic = ci(0)
    ub_ic = lib.eval_box_ub_lmi_k3_c(10, 0.5, 0.1, 0.1, 0.0, 0.5, bg._ip(a_ic), bg._ip(b_ic), ctypes.byref(fm_ic), ctypes.byref(mf_ic))
    for u_feas in np.linspace(0.0, 0.2, 41):
        fv = lib.eval_prob_grad_k3_c(10, 0.5, 0.1, float(u_feas), bg._ip(a_ic), bg._ip(b_ic), None, None)
        assert fv <= ub_ic + 1e-12, f"Infeasible-corner box UB violated: {fv} > {ub_ic}"

    print("[PASS] Adversarial solver regressions (k=3,4,5 witnesses on both branches, small-box, budgets, skipped sweep, infeasible corner)")


# 3. Forced-LMI and gradient-interval soundness fuzzer with instrumented maxima.


def test_lmi_soundness_fuzzer():
    rng = np.random.default_rng(20261215)
    lib = bg._LIB
    cd, ci = ctypes.c_double, ctypes.c_int

    total_boxes = 0
    total_grad_checks = 0
    max_ub_excess = 0.0
    max_grad_excess = 0.0

    # k = 3
    for n, v1 in [(2, 0.5), (10, 0.5), (30, 0.25), (60, 0.7)]:
        v = np.array([0.0, v1, 1.0], dtype=np.float64)
        a = np.empty(n + 1, dtype=np.int64)
        b = np.empty(n + 1, dtype=np.int64)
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
                fm = cd(0.0)
                mf = ci(0)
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
                    excess = fval - ub
                    if excess > max_ub_excess:
                        max_ub_excess = excess
                    assert excess <= 1e-10, f"k=3 LMI violation: f={fval} > ub={ub}"

    # k = 4 (LMI UB and both gradient intervals [G_lo[0..1], G_hi[0..1]])
    for n, (v1, v2) in [(2, (1 / 3, 2 / 3)), (10, (1 / 3, 2 / 3)), (25, (0.2, 0.75))]:
        v = np.array([0.0, v1, v2, 1.0], dtype=np.float64)
        a = np.empty((n + 1, n + 1), dtype=np.int64)
        b = np.empty((n + 1, n + 1), dtype=np.int64)
        for vary_mu in (False, True):
            for _ in range(80):
                mu0 = float(rng.uniform(0.12, 0.82))
                mu1 = min(0.92, mu0 + float(rng.uniform(0.002, 0.04))) if vary_mu else mu0
                thr = float(rng.uniform(0.01, 0.07))
                lib.trace_staircases_k4_c(n, bg._dp(v), mu0, mu1, thr, bg._ip(a), bg._ip(b))
                x0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.4))
                y0 = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.0, 0.4))
                if mu1 - v1 * x0 - v2 * y0 < 0.02 or (1 - mu0) - (1 - v1) * x0 - (1 - v2) * y0 < 0.02:
                    x0 *= 0.3
                    y0 *= 0.3
                x1 = min(1.0, x0 + float(rng.uniform(0.01, 0.18)))
                y1 = min(1.0, y0 + float(rng.uniform(0.01, 0.18)))
                f_c, ax, ay = cd(0.0), cd(0.0), cd(0.0)
                glo = np.zeros(2, dtype=np.float64)
                ghi = np.zeros(2, dtype=np.float64)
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
                    x = float(rng.uniform(x0, x1))
                    y = float(rng.uniform(y0, y1))
                    p3 = mu - v1 * x - v2 * y
                    p0 = 1.0 - x - y - p3
                    if p3 < -1e-12 or p0 < -1e-12:
                        continue
                    g1, g2 = cd(0.0), cd(0.0)
                    fval = lib.eval_prob_grad_k4_c(n, v1, v2, mu, x, y, bg._ip(a), bg._ip(b), ctypes.byref(g1), ctypes.byref(g2), None)
                    excess = fval - ub
                    if excess > max_ub_excess:
                        max_ub_excess = excess
                    assert excess <= 1e-10, f"k=4 LMI violation: f={fval} > ub={ub}"
                    if hg.value:
                        for d, gv in enumerate((g1.value, g2.value)):
                            gex = max(glo[d] - gv, gv - ghi[d])
                            if gex > max_grad_excess:
                                max_grad_excess = gex
                            assert gex <= 1e-9, f"k=4 g{d+1} OOB: {gv} not in [{glo[d]}, {ghi[d]}]"
                        total_grad_checks += 2

    # k = 5 (LMI UB and all 3 gradient intervals [G_lo[0..2], G_hi[0..2]])
    for n in (2, 10, 20):
        v1, v2, v3 = 0.25, 0.5, 0.75
        v = np.array([0.0, v1, v2, v3, 1.0], dtype=np.float64)
        a = np.empty((n + 1, n + 1, n + 1), dtype=np.int64)
        b = np.empty((n + 1, n + 1, n + 1), dtype=np.int64)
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
                    x0 *= 0.25
                    y0 *= 0.25
                    z0 *= 0.25
                x1 = min(1.0, x0 + float(rng.uniform(0.01, 0.14)))
                y1 = min(1.0, y0 + float(rng.uniform(0.01, 0.14)))
                z1 = min(1.0, z0 + float(rng.uniform(0.01, 0.14)))
                f_c, ax, ay, az = cd(0.0), cd(0.0), cd(0.0), cd(0.0)
                glo = np.zeros(3, dtype=np.float64)
                ghi = np.zeros(3, dtype=np.float64)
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
                    x = float(rng.uniform(x0, x1))
                    y = float(rng.uniform(y0, y1))
                    z = float(rng.uniform(z0, z1))
                    p4 = mu - v1 * x - v2 * y - v3 * z
                    p0 = 1.0 - x - y - z - p4
                    if p4 < -1e-12 or p0 < -1e-12:
                        continue
                    g1, g2, g3 = cd(0.0), cd(0.0), cd(0.0)
                    fval = lib.eval_prob_grad_k5_c(
                        n, v1, v2, v3, mu, x, y, z, bg._ip(a), bg._ip(b),
                        ctypes.byref(g1), ctypes.byref(g2), ctypes.byref(g3), None,
                    )
                    excess = fval - ub
                    if excess > max_ub_excess:
                        max_ub_excess = excess
                    assert excess <= 1e-10, f"k=5 LMI violation: f={fval} > ub={ub}"
                    if hg.value:
                        for d, gv in enumerate((g1.value, g2.value, g3.value)):
                            gex = max(glo[d] - gv, gv - ghi[d])
                            if gex > max_grad_excess:
                                max_grad_excess = gex
                            assert gex <= 1e-9, f"k=5 g{d+1} OOB: {gv} not in [{glo[d]}, {ghi[d]}]"
                        total_grad_checks += 3

    print(
        f"[PASS] Forced-LMI soundness fuzzer: {total_boxes} boxes, {total_grad_checks} gradient-interval checks, "
        f"max_ub_excess={max_ub_excess:.3e}, max_grad_excess={max_grad_excess:.3e}"
    )


# 4. Exhaustive 15-config coverage and subset suite.


def verify_config(label: str, v_list: list[float], n: int, alpha: float, ver_step: int, tol: float | None = None):
    v = np.asarray(v_list, dtype=np.float64)
    k = len(v)
    cnts = all_counts(n, k)
    lcf = log_multinomial_coeffs(cnts)
    M = len(cnts)

    lo = np.empty(M)
    hi = np.empty(M)
    glo = np.empty(M)
    ghi = np.empty(M)
    times = np.empty(M)
    total_adj = 0
    total_unres = 0

    for i in range(M):
        r = blaker_gaffke_ci(cnts[i], v, alpha=alpha, tol=tol, certify_islands=True)
        lo[i], hi[i] = r["lower"], r["upper"]
        glo[i], ghi[i] = r["gaffke_lower"], r["gaffke_upper"]
        times[i] = r["elapsed_ms"]
        total_adj += r["stats"].sweep_adjustments
        total_unres += r["stats"].unresolved_boxes

    max_lo_viol = float(np.max(glo - lo))
    max_hi_viol = float(np.max(hi - ghi))
    subset_ok = (max_lo_viol <= 1e-11) and (max_hi_viol <= 1e-11)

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

    print(
        f"  {label:<20} alpha={alpha:4.2f} M={M:3d} ({len(P_ver):4d}p) | "
        f"MinCov={min_cov:.4f} (G={g_min_cov:.4f}) | "
        f"MeanW={ew_bg:.4f} vs {ew_g:.4f} ({gain_pct:+6.2f}%) | "
        f"sub={subset_ok} adj={total_adj:2d} unres={total_unres:2d} | med={float(np.median(times)):5.1f}ms"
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


# 5. Speed check (k = 3, 4, 5).


def test_speed_regression():
    print("Speed check (with continuous-mu sweep, alpha = 0.05):")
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


# 6. Optional parity check vs scipy and reference gaffke.


def test_external_parity():
    from scipy.special import betainc

    gaffke_src = os.environ.get("GAFFKE_SRC")
    if gaffke_src:
        sys.path.insert(0, gaffke_src)
    from gaffke import gaffke_ci as ref_gaffke_ci

    rng = np.random.default_rng(42)

    # reg_betainc_c vs scipy.special.betainc (up to n = 500 extreme tails).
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

    # Standalone gaffke_ci vs louisabraham/gaffke: measures absolute endpoint difference
    # divided by max(1, support range), not relative tail probability error.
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
    assert max_g_err < 1e-11, f"gaffke_ci max scaled endpoint discrepancy {max_g_err}"
    print(
        f"[PASS] External parity: reg_betainc max abs err={max_beta_err:.2e}, "
        f"gaffke_ci max endpoint diff / max(1, range)={max_g_err:.2e} (216 cases, k=2..100)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity", action="store_true", help="Cross-check against scipy and reference gaffke")
    args = parser.parse_args()

    test_dependency_isolation()
    test_validation_and_edges()
    test_narrow_slices_and_extreme_supports()
    test_adversarial_solver_regressions()
    test_lmi_soundness_fuzzer()
    test_exhaustive_suite()
    test_speed_regression()
    if args.parity:
        test_external_parity()


if __name__ == "__main__":
    main()
