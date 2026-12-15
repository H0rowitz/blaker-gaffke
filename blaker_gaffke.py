"""Certified Exact Blaker–Gaffke and Gaffke Confidence Intervals for Discrete Bounded Means.

Self-contained Python + C99 (`bg_engine.so`) engine with zero external statistical dependencies
(only `numpy` and Python stdlib):
  - `gaffke_ci`: exact Gaffke confidence interval for any k >= 1 buckets and any n >= 0.
  - `blaker_gaffke_ci`: certified exact Blaker–Gaffke confidence interval for k in {2, 3, 4, 5}:
      * k = 2: exact Klaschka–Blaker (2000) binomial interval (any n >= 1, zero grid scan).
      * k = 3, 4, 5: C99 monotone staircase + singularity-free gradient + Log-Concave Integral
        MVT (UB_LMI) branch-and-bound + monotone face collapse + leftmost-first continuous-mu
        Blaker island certification (n <= 256).

Mathematical guarantees:
  1. Coverage >= 1 - alpha for EVERY discrete distribution p in Delta_k.
  2. Strict subset of Gaffke: [L_BG, U_BG] subseteq [L_Gaffke, U_Gaffke] for EVERY sample.
  3. Zero missed Blaker islands on k = 2, 3, 4, 5.
"""

from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Must match MAX_PASCAL_N in bg_engine.c.
# shortcut: MAX_PASCAL_N = 256 for k in {3,4,5}, raise table size or fall back to gaffke_ci when n > 256
MAX_PASCAL_N = 256

# ── Load standalone C99 engine ───────────────────────────────────────────────

_LIB = ctypes.CDLL(str(Path(__file__).parent / "bg_engine.so"))
_cd = ctypes.c_double
_ci = ctypes.c_int
_cdp = ctypes.POINTER(ctypes.c_double)
_cip = ctypes.POINTER(ctypes.c_int)
_ci64p = ctypes.POINTER(ctypes.c_int64)

_LIB.reg_betainc_c.argtypes = [_cd, _cd, _cd]
_LIB.reg_betainc_c.restype = _cd

_LIB.dirichlet_cdf_sf_c.argtypes = [_ci, _cdp, _cdp, _cd, _cdp, _cdp]
_LIB.dirichlet_cdf_sf_c.restype = None

_LIB.gaffke_ci_c.argtypes = [_ci, _cdp, _cdp, _cd, _cd, _cdp, _cdp]
_LIB.gaffke_ci_c.restype = _ci

_LIB.trace_staircases_k3_c.argtypes = [_ci, _cdp, _cd, _cd, _cd, _ci64p, _ci64p]
_LIB.trace_staircases_k3_c.restype = _ci
_LIB.trace_staircases_k4_c.argtypes = [_ci, _cdp, _cd, _cd, _cd, _ci64p, _ci64p]
_LIB.trace_staircases_k4_c.restype = _ci
_LIB.trace_staircases_k5_c.argtypes = [_ci, _cdp, _cd, _cd, _cd, _ci64p, _ci64p]
_LIB.trace_staircases_k5_c.restype = _ci

_LIB.eval_prob_grad_k3_c.argtypes = [_ci, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp]
_LIB.eval_prob_grad_k3_c.restype = _cd
_LIB.eval_box_ub_lmi_k3_c.argtypes = [_ci, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cip]
_LIB.eval_box_ub_lmi_k3_c.restype = _cd
_LIB.certified_point_k3_c.argtypes = [_ci, _cd, _cd, _cd, _ci64p, _ci64p, _cd, _ci, _cdp, _cip, _cip]
_LIB.certified_point_k3_c.restype = _ci
_LIB.certify_mubox_k3_c.argtypes = [_ci, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cd, _ci, _cdp, _cip, _cip]
_LIB.certify_mubox_k3_c.restype = _ci

_LIB.eval_prob_grad_k4_c.argtypes = [_ci, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp, _cdp]
_LIB.eval_prob_grad_k4_c.restype = _cd
_LIB.eval_box_ub_lmi_k4_c.argtypes = [
    _ci, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p,
    _cdp, _cdp, _cdp, _cdp, _cdp, _cip, _cip,
]
_LIB.eval_box_ub_lmi_k4_c.restype = _cd
_LIB.certified_point_k4_c.argtypes = [
    _ci, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp, _ci, _ci, _cdp, _cdp, _cip, _cip,
]
_LIB.certified_point_k4_c.restype = _ci
_LIB.certify_mubox_k4_c.argtypes = [
    _ci, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp, _ci, _ci, _cdp, _cdp, _cip, _cip,
]
_LIB.certify_mubox_k4_c.restype = _ci

_LIB.eval_prob_grad_k5_c.argtypes = [_ci, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp, _cdp, _cdp]
_LIB.eval_prob_grad_k5_c.restype = _cd
_LIB.eval_box_ub_lmi_k5_c.argtypes = [
    _ci, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p,
    _cdp, _cdp, _cdp, _cdp, _cdp, _cdp, _cip, _cip,
]
_LIB.eval_box_ub_lmi_k5_c.restype = _cd
_LIB.certified_point_k5_c.argtypes = [
    _ci, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp, _cdp, _ci, _ci, _cdp, _cdp, _cdp, _cip, _cip,
]
_LIB.certified_point_k5_c.restype = _ci
_LIB.certify_mubox_k5_c.argtypes = [
    _ci, _cd, _cd, _cd, _cd, _cd, _cd, _ci64p, _ci64p, _cdp, _cdp, _cdp, _ci, _ci, _cdp, _cdp, _cdp, _cip, _cip,
]
_LIB.certify_mubox_k5_c.restype = _ci


def _dp(arr: np.ndarray):
    return arr.ctypes.data_as(_cdp)


def _ip(arr: np.ndarray):
    return arr.ctypes.data_as(_ci64p)


def c_reg_betainc(a: float, b: float, x: float) -> float:
    return float(_LIB.reg_betainc_c(float(a), float(b), float(x)))


def c_dirichlet_cdf_sf(a: np.ndarray, w: np.ndarray, y: float) -> tuple[float, float]:
    a_c = np.ascontiguousarray(a, dtype=np.float64)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    cdf, sf = _cd(0.0), _cd(0.0)
    _LIB.dirichlet_cdf_sf_c(len(a_c), _dp(a_c), _dp(w_c), float(y), ctypes.byref(cdf), ctypes.byref(sf))
    return float(cdf.value), float(sf.value)


def _validate_and_merge(counts, values, alpha: float, tol: float | None, *, require_int: bool):
    """Validate inputs, sort ascending by value, and merge duplicate values."""
    c_f = np.asarray(counts, dtype=np.float64)
    v_f = np.asarray(values, dtype=np.float64)
    if c_f.ndim != 1 or v_f.ndim != 1 or len(c_f) != len(v_f) or len(c_f) == 0:
        raise ValueError("counts and values must be 1-D arrays of equal nonzero length")
    if not np.all(np.isfinite(c_f)) or np.any(c_f < 0.0):
        raise ValueError("counts must be finite and nonnegative")
    if require_int and not np.all(c_f == np.floor(c_f)):
        raise ValueError("counts must be integer-valued for blaker_gaffke_ci")
    if require_int and float(c_f.sum()) <= 0.0:
        raise ValueError("counts must have positive sum")
    if not np.all(np.isfinite(v_f)):
        raise ValueError("values must be finite")
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("alpha must be finite and in (0, 1)")
    if tol is not None and not (math.isfinite(tol) and tol > 0.0):
        raise ValueError("tol must be positive and finite")

    order = np.argsort(v_f, kind="mergesort")
    vs = v_f[order]
    cs = c_f[order]
    if len(vs) > 1:
        diff = np.empty(len(vs), dtype=bool)
        diff[0] = True
        np.not_equal(vs[1:], vs[:-1], out=diff[1:])
        if not np.all(diff):
            idx = np.flatnonzero(diff)
            cs = np.add.reduceat(cs, idx)
            vs = vs[idx]
    return np.ascontiguousarray(cs, dtype=np.float64), np.ascontiguousarray(vs, dtype=np.float64)


def gaffke_ci(counts, values, alpha: float = 0.05, *, tol: float = 1e-12) -> dict[str, float]:
    """Self-contained exact Gaffke confidence interval for any k >= 1 discrete buckets."""
    cs, vs = _validate_and_merge(counts, values, float(alpha), float(tol), require_int=False)
    lo, hi = _cd(0.0), _cd(0.0)
    rc = _LIB.gaffke_ci_c(len(vs), _dp(cs), _dp(vs), float(alpha), float(tol), ctypes.byref(lo), ctypes.byref(hi))
    if rc != 0:
        raise RuntimeError(f"gaffke_ci_c failed (rc={rc})")
    return {"lower": float(lo.value), "upper": float(hi.value)}


def _gaffke_p_lo_hi(c: np.ndarray, v: np.ndarray, mu: float) -> tuple[float, float]:
    a_lo = c.astype(np.float64); a_lo[0] += 1.0
    a_hi = c.astype(np.float64); a_hi[-1] += 1.0
    p_lo = (
        1.0 if mu >= 1.0 else
        (1.0 if (mu <= 0.0 and c[1:].sum() == 0) else
         (0.0 if mu <= 0.0 else c_dirichlet_cdf_sf(a_lo, v, mu)[0]))
    )
    p_hi = (
        1.0 if mu <= 0.0 else
        (1.0 if (mu >= 1.0 and c[:-1].sum() == 0) else
         (0.0 if mu >= 1.0 else c_dirichlet_cdf_sf(a_hi, v, mu)[1]))
    )
    return p_lo, p_hi


@dataclass
class Stats:
    mu_evals: int = 0
    dirichlet_calls: int = 0
    prob_evals: int = 0
    ub_evals: int = 0
    cert_boxes: int = 0
    islands_found: int = 0


# ── Exact k = 2 (Klaschka–Blaker 2000 binomial interval, O(log(1/tol))) ──────


def _binom_sf(x: int, n: int, p: float) -> float:
    """P(Bin(n, p) >= x)."""
    if x <= 0:
        return 1.0
    if x > n:
        return 0.0
    return c_reg_betainc(float(x), float(n - x + 1), p)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) <= k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return c_reg_betainc(float(n - k), float(k + 1), 1.0 - p)


def _blaker_lower_k2(x: int, n: int, alpha: float, tol: float, g_lo: float) -> float:
    """Exact Blaker lower endpoint on [g_lo, 1] using quasiconvexity between jumps (Klaschka 2010)."""
    if x <= 0:
        return 0.0
    # Largest k0 < x with P_{g_lo}(X <= k0) <= P_{g_lo}(X >= x); always <= x - 2 since alpha < 1.
    sf_glo = _binom_sf(x, n, g_lo)
    lo_k, hi_k = -1, x - 2
    while lo_k < hi_k:
        mid = (lo_k + hi_k + 1) // 2
        if _binom_cdf(mid, n, g_lo) <= sf_glo:
            lo_k = mid
        else:
            hi_k = mid - 1
    k0 = lo_k
    k_jump = k0 + 1

    # Unique jump point p_jump in [g_lo, 1] where P_p(X <= k_jump) == P_p(X >= x).
    # At p_jump, gamma(p_jump, x) = 2 * P_{p_jump}(X >= x) > alpha.
    a_j, b_j = g_lo, 1.0
    j_tol = min(0.1 * tol, 1e-13)
    for _ in range(64):
        if b_j - a_j <= j_tol:
            break
        m = 0.5 * (a_j + b_j)
        if m <= a_j or m >= b_j:
            break
        if _binom_cdf(k_jump, n, m) > _binom_sf(x, n, m):
            a_j = m
        else:
            b_j = m
    p_jump = 0.5 * (a_j + b_j)

    # Left limit at p_jump: f_{k0}(p_jump) = P_{p_jump}(X >= x) + P_{p_jump}(X <= k0).
    # Because f_{k0} is quasiconvex on [g_lo, p_jump] with f_{k0}(g_lo) <= alpha:
    #   - if f_{k0}(p_jump) <= alpha, then L_Blaker == p_jump (use lower bracket a_j for soundness);
    #   - else f_{k0}(p) == alpha has a unique crossing in [g_lo, p_jump].
    if _binom_sf(x, n, p_jump) + _binom_cdf(k0, n, p_jump) <= alpha:
        return max(g_lo, a_j)

    a_l, b_l = g_lo, p_jump
    for _ in range(64):
        if b_l - a_l <= tol:
            break
        m = 0.5 * (a_l + b_l)
        if m <= a_l or m >= b_l:
            break
        if _binom_sf(x, n, m) + _binom_cdf(k0, n, m) > alpha:
            b_l = m
        else:
            a_l = m
    return max(g_lo, a_l)


def _blaker_k2(c0: int, c1: int, alpha: float, tol: float) -> tuple[float, float, float, float]:
    n = c0 + c1
    g = gaffke_ci([c0, c1], [0.0, 1.0], alpha=alpha)
    g_lo, g_hi = g["lower"], g["upper"]
    lo = _blaker_lower_k2(c1, n, alpha, tol, g_lo)
    hi = 1.0 - _blaker_lower_k2(c0, n, alpha, tol, 1.0 - g_hi)
    return max(g_lo, lo), min(g_hi, hi), g_lo, g_hi


# ── Unified Certified Lower Endpoint Solver (k = 3, 4, 5) ────────────────────


def _witnesses_polytope(v: np.ndarray, mu: float, hint: tuple[float, ...] | None) -> list[np.ndarray]:
    k = len(v)
    verts = []
    for i in range(k):
        if abs(v[i] - mu) < 1e-12:
            e = np.zeros(k); e[i] = 1.0; verts.append(e)
    for i in range(k):
        for j in range(i + 1, k):
            if v[i] < mu - 1e-12 and v[j] > mu + 1e-12:
                e = np.zeros(k)
                e[j] = (mu - v[i]) / (v[j] - v[i])
                e[i] = 1.0 - e[j]
                verts.append(e)
    pts = list(verts)
    if len(verts) >= 2:
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                pts.append(0.5 * (verts[i] + verts[j]))
        pts.append(np.mean(verts, axis=0))
    cols = [[float(p[d]) for p in pts] for d in range(1, k - 1)]
    if hint is not None:
        for d in range(k - 2):
            cols[d].insert(0, hint[d])
    return [np.ascontiguousarray(col, dtype=np.float64) for col in cols]


def _solve_lower_certified(
    c: np.ndarray,
    v: np.ndarray,
    alpha: float,
    tol: float,
    certify_islands: bool,
    stats: Stats,
) -> tuple[float, float]:
    k = len(v)
    n = int(c.sum())
    mean = float(c @ v) / float(n)
    g_lo = gaffke_ci(c, v, alpha=alpha)["lower"]
    if c[1:].sum() == 0:
        return 0.0, 0.0

    v_c = np.ascontiguousarray(v, dtype=np.float64)
    s = n + 1
    if k == 3:
        a_buf = np.empty(s, dtype=np.int64); b_buf = np.empty(s, dtype=np.int64)
    elif k == 4:
        a_buf = np.empty((s, s), dtype=np.int64); b_buf = np.empty((s, s), dtype=np.int64)
    else:
        a_buf = np.empty((s, s, s), dtype=np.int64); b_buf = np.empty((s, s, s), dtype=np.int64)

    def trace(mu_lo: float, mu_hi: float, thr: float):
        if k == 3:
            dc = _LIB.trace_staircases_k3_c(n, _dp(v_c), mu_lo, mu_hi, thr, _ip(a_buf), _ip(b_buf))
        elif k == 4:
            dc = _LIB.trace_staircases_k4_c(n, _dp(v_c), mu_lo, mu_hi, thr, _ip(a_buf), _ip(b_buf))
        else:
            dc = _LIB.trace_staircases_k5_c(n, _dp(v_c), mu_lo, mu_hi, thr, _ip(a_buf), _ip(b_buf))
        if dc < 0:
            raise RuntimeError(f"trace_staircases_k{k}_c failed (rc={dc})")
        stats.dirichlet_calls += int(dc)

    def is_accepted(mu: float, hint):
        stats.mu_evals += 1
        p_lo, p_hi = _gaffke_p_lo_hi(c, v_c, mu)
        stats.dirichlet_calls += 2
        t_obs = min(p_lo, p_hi)
        if t_obs <= 0.5 * alpha:
            return False, hint
        trace(mu, mu, t_obs)
        pe, ue = _ci(0), _ci(0)
        if k == 3:
            h0 = -1.0 if hint is None else hint[0]
            op1 = _cd(0.0)
            acc = _LIB.certified_point_k3_c(
                n, float(v[1]), mu, alpha, _ip(a_buf), _ip(b_buf),
                h0, 4000, ctypes.byref(op1), ctypes.byref(pe), ctypes.byref(ue),
            )
            new_hint = (float(op1.value),)
        elif k == 4:
            w1, w2 = _witnesses_polytope(v_c, mu, hint)
            op1, op2 = _cd(0.0), _cd(0.0)
            acc = _LIB.certified_point_k4_c(
                n, float(v[1]), float(v[2]), mu, alpha, _ip(a_buf), _ip(b_buf),
                _dp(w1), _dp(w2), len(w1), 25000,
                ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
            )
            new_hint = (float(op1.value), float(op2.value))
        else:
            w1, w2, w3 = _witnesses_polytope(v_c, mu, hint)
            op1, op2, op3 = _cd(0.0), _cd(0.0), _cd(0.0)
            acc = _LIB.certified_point_k5_c(
                n, float(v[1]), float(v[2]), float(v[3]), mu, alpha, _ip(a_buf), _ip(b_buf),
                _dp(w1), _dp(w2), _dp(w3), len(w1), 60000,
                ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(op3), ctypes.byref(pe), ctypes.byref(ue),
            )
            new_hint = (float(op1.value), float(op2.value), float(op3.value))
        if acc < 0:
            raise RuntimeError(f"certified_point_k{k}_c failed (rc={acc})")
        stats.prob_evals += pe.value
        stats.ub_evals += ue.value
        return bool(acc), new_hint

    def certify_box(a_m: float, b_m: float, hint):
        stats.cert_boxes += 1
        p_lo_b, _ = _gaffke_p_lo_hi(c, v_c, b_m)
        _, p_hi_a = _gaffke_p_lo_hi(c, v_c, a_m)
        stats.dirichlet_calls += 2
        t_max = min(p_lo_b, p_hi_a)
        if t_max <= 0.5 * alpha:
            return True, hint
        trace(a_m, b_m, t_max)
        pe, ue = _ci(0), _ci(0)
        if k == 3:
            h0 = -1.0 if hint is None else hint[0]
            oh = _cd(h0)
            ok = _LIB.certify_mubox_k3_c(
                n, float(v[1]), a_m, b_m, alpha, _ip(a_buf), _ip(b_buf),
                h0, 600, ctypes.byref(oh), ctypes.byref(pe), ctypes.byref(ue),
            )
            new_hint = (float(oh.value),)
        elif k == 4:
            w1, w2 = _witnesses_polytope(v_c, b_m, hint)
            w1a, w2a = _witnesses_polytope(v_c, a_m, None)
            w1 = np.ascontiguousarray(np.concatenate([w1, w1a]), dtype=np.float64)
            w2 = np.ascontiguousarray(np.concatenate([w2, w2a]), dtype=np.float64)
            op1, op2 = _cd(0.0), _cd(0.0)
            ok = _LIB.certify_mubox_k4_c(
                n, float(v[1]), float(v[2]), a_m, b_m, alpha, _ip(a_buf), _ip(b_buf),
                _dp(w1), _dp(w2), len(w1), 8000,
                ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(pe), ctypes.byref(ue),
            )
            new_hint = (float(op1.value), float(op2.value))
        else:
            w1, w2, w3 = _witnesses_polytope(v_c, b_m, hint)
            w1a, w2a, w3a = _witnesses_polytope(v_c, a_m, None)
            w1 = np.ascontiguousarray(np.concatenate([w1, w1a]), dtype=np.float64)
            w2 = np.ascontiguousarray(np.concatenate([w2, w2a]), dtype=np.float64)
            w3 = np.ascontiguousarray(np.concatenate([w3, w3a]), dtype=np.float64)
            op1, op2, op3 = _cd(0.0), _cd(0.0), _cd(0.0)
            ok = _LIB.certify_mubox_k5_c(
                n, float(v[1]), float(v[2]), float(v[3]), a_m, b_m, alpha, _ip(a_buf), _ip(b_buf),
                _dp(w1), _dp(w2), _dp(w3), len(w1), 25000,
                ctypes.byref(op1), ctypes.byref(op2), ctypes.byref(op3), ctypes.byref(pe), ctypes.byref(ue),
            )
            new_hint = (float(op1.value), float(op2.value), float(op3.value))
        if ok < 0:
            raise RuntimeError(f"certify_mubox_k{k}_c failed (rc={ok})")
        stats.prob_evals += pe.value
        stats.ub_evals += ue.value
        return bool(ok), new_hint

    # Step 1: Bisection from tight Gaffke(2.5*alpha) seed
    g2_lo = gaffke_ci(c, v, alpha=min(2.5 * alpha, 0.5))["lower"]
    hi_br = min(mean, max(g_lo, g2_lo))
    acc_hi, hint = is_accepted(hi_br, None)
    if not acc_hi:
        hi_br = mean
        hint = None
    lo_br = g_lo

    while hi_br - lo_br > tol:
        mid = 0.5 * (lo_br + hi_br)
        acc, hint = is_accepted(mid, hint)
        if acc:
            hi_br = mid
        else:
            lo_br = mid

    if not certify_islands or lo_br <= g_lo + tol:
        return max(g_lo, lo_br), g_lo

    # Step 2: Leftmost-first continuous-mu Blaker island certification
    stack: list[tuple[float, float]] = [(g_lo, lo_br)]
    while stack:
        a_m, b_m = stack.pop()
        ok, hint = certify_box(a_m, b_m, hint)
        if ok:
            continue
        if b_m - a_m <= tol:
            if a_m < lo_br - 1.5 * tol:
                stats.islands_found += 1
            return max(g_lo, a_m), g_lo
        mu_mid = 0.5 * (a_m + b_m)
        stack.append((mu_mid, b_m))
        stack.append((a_m, mu_mid))

    return max(g_lo, lo_br), g_lo


def blaker_gaffke_ci(
    counts,
    values,
    alpha: float = 0.05,
    tol: float | None = None,
    certify_islands: bool = True,
) -> dict:
    """Certified exact Blaker–Gaffke confidence interval for k in {1, 2, 3, 4, 5}."""
    t0 = time.perf_counter()
    c_f, v_arr = _validate_and_merge(counts, values, float(alpha), tol, require_int=True)
    c_arr = c_f.astype(np.int64)
    k = len(v_arr)
    n = int(c_arr.sum())

    if k == 1:
        v0 = float(v_arr[0])
        return {
            "lower": v0, "upper": v0, "gaffke_lower": v0, "gaffke_upper": v0,
            "width_reduction_pct": 0.0, "elapsed_ms": 1000.0 * (time.perf_counter() - t0),
            "stats": Stats(),
        }

    vmin, vmax = float(v_arr[0]), float(v_arr[-1])
    span = vmax - vmin
    v = (v_arr - vmin) / span
    if tol is None:
        tol = 1e-4 if k <= 3 else (3e-4 if k == 4 else 5e-4)

    stats = Stats()
    if k == 2:
        lo, hi, g_lo, g_hi = _blaker_k2(int(c_arr[0]), int(c_arr[1]), float(alpha), float(tol))
    elif k in (3, 4, 5):
        if n > MAX_PASCAL_N:
            raise ValueError(
                f"n = {n} exceeds C engine limit MAX_PASCAL_N = {MAX_PASCAL_N} for k = {k}; "
                "use gaffke_ci for large n"
            )
        v_ref = np.ascontiguousarray(1.0 - v[::-1], dtype=np.float64)
        c_ref = np.ascontiguousarray(c_arr[::-1], dtype=np.int64)
        lo, g_lo = _solve_lower_certified(c_arr, v, float(alpha), float(tol), certify_islands, stats)
        hi_ref, g_hi_ref = _solve_lower_certified(c_ref, v_ref, float(alpha), float(tol), certify_islands, stats)
        hi, g_hi = 1.0 - hi_ref, 1.0 - g_hi_ref
    else:
        # shortcut: exact Blaker-Gaffke supports k <= 5, extend to k >= 6 only if a discrete scale needs it
        raise NotImplementedError(
            f"k = {k} distinct buckets not implemented (supported: k <= 5; use gaffke_ci for large k)"
        )

    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    return {
        "lower": vmin + span * lo,
        "upper": vmin + span * hi,
        "gaffke_lower": vmin + span * g_lo,
        "gaffke_upper": vmin + span * g_hi,
        "width_reduction_pct": 100.0 * ((hi - lo) / (g_hi - g_lo) - 1.0) if g_hi > g_lo else 0.0,
        "elapsed_ms": elapsed_ms,
        "stats": stats,
    }
