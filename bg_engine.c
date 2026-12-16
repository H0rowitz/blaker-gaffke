/*
 * bg_engine.c: C99 engine for Gaffke and Blaker-Gaffke confidence intervals.
 *
 * Core components:
 *   1. Incomplete beta, arbitrary-k Bromwich saddlepoint Dirichlet CDF/SF, and standalone gaffke_ci_c.
 *   2. C99 monotone staircase tracers for k = 3, 4, 5 (O(n^{k-2}) Dirichlet tail calls per trace).
 *   3. Pascal-triangle conditional tables, mode-anchored 1D binomial rows, and precomputed peak table for UB_1 (n <= 256).
 *   4. Log-Concave Integral MVT bound (UB_LMI) on precomputed 1-step boundary strips (d1R),
 *      with power tables, polynomial bounds on small arguments, explicit tail-skipping slack,
 *      and gradient-interval monotone face collapse.
 *   5. Singularity-free gradient ascent, POSIX pthread 3D branch-and-bound (k = 5), and
 *      continuous-mu exclusion checks returning explicit tri-state statuses.
 *
 * Compile:
 *   clang -O3 -Wall -Wextra -pthread -fPIC -shared bg_engine.c -lm -o bg_engine.so
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* shortcut: MAX_PASCAL_N = 256 for k in {3,4,5}, raise table size or fall back to gaffke_ci when n > 256 */
#define MAX_PASCAL_N 256
/* shortcut: MAX_THREADS = 8 for k = 5 B&B worker pool, make configurable if targeting >8-core batch runs */
#define MAX_THREADS 8
#define DIRICHLET_STACK_K 32
#define PMF_TRUNC_EPS 1e-18
/* Relative outward guard on upper-bound exclusion checks to absorb IEEE-754 rounding. */
#define UB_EXCL_REL_GUARD 1e-10

static inline double excl_threshold(double alpha) {
    return alpha * (1.0 - UB_EXCL_REL_GUARD);
}

/* Tri-state solver return codes shared across point and mu-box routines.
 * Only BG_STATUS_EXCLUDED authorizes discarding a candidate mean or mean interval. */
#define BG_STATUS_ERROR      (-1)
#define BG_STATUS_WITNESS    0
#define BG_STATUS_EXCLUDED   1
#define BG_STATUS_UNRESOLVED 2

/* Internal box-evaluation outcomes for k = 4, 5 branch-and-bound. */
#define BG_PUSH_PRUNED       0
#define BG_PUSH_QUEUED       1
#define BG_PUSH_WITNESS      2
#define BG_PUSH_UNRESOLVED   3

/* ══════════════════════════════════════════════════════════════════════════════
 *  1. SPECIAL FUNCTIONS: Incomplete Beta, Arbitrary-k Dirichlet CDF/SF & Gaffke CI
 * ══════════════════════════════════════════════════════════════════════════════ */

static double betacf(double a, double b, double x) {
    const int MAXIT = 500;
    const double EPS = 3.0e-15, FPMIN = 1.0e-300;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= MAXIT; m++) {
        int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d; h *= d * c;

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) <= EPS) break;
    }
    return h;
}

static inline double reg_betainc(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double lbt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x);
    double bt = (lbt < -740.0) ? 0.0 : exp(lbt);
    if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(a, b, x) / a;
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double reg_betainc_c(double a, double b, double x) {
    return reg_betainc(a, b, x);
}

static const double GL16_X[16] = {
    -0.98940093499164993260, -0.94457502307323257608,
    -0.86563120238783174388, -0.75540440835500303390,
    -0.61787624440264374845, -0.45801677765722738634,
    -0.28160355077925891323, -0.09501250983763744019,
     0.09501250983763744019,  0.28160355077925891323,
     0.45801677765722738634,  0.61787624440264374845,
     0.75540440835500303390,  0.86563120238783174388,
     0.94457502307323257608,  0.98940093499164993260
};
static const double GL16_W[16] = {
    0.02715245941175409485, 0.06225352393864789286,
    0.09515851168249278481, 0.12462897125553387205,
    0.14959598881657673208, 0.16915651939500253819,
    0.18260341504492358887, 0.18945061045506849629,
    0.18945061045506849629, 0.18260341504492358887,
    0.16915651939500253819, 0.14959598881657673208,
    0.12462897125553387205, 0.09515851168249278481,
    0.06225352393864789286, 0.02715245941175409485
};

void dirichlet_cdf_sf_c(int k, const double *a_in, const double *w_in, double y, double *out_cdf, double *out_sf) {
    if (k <= 0) { *out_cdf = 0.0; *out_sf = 1.0; return; }
    double stk[4 * DIRICHLET_STACK_K];
    double *heap_buf = NULL;
    double *buf = stk;
    if (k > DIRICHLET_STACK_K) {
        heap_buf = (double *)malloc(4 * (size_t)k * sizeof(double));
        if (!heap_buf) { *out_cdf = NAN; *out_sf = NAN; return; }
        buf = heap_buf;
    }
    double *a = buf;
    double *w = buf + k;
    double *lam = buf + 2 * k;
    double *beta = buf + 3 * k;

    int m = 0;
    for (int i = 0; i < k; i++) {
        if (a_in[i] > 0.0) { a[m] = a_in[i]; w[m] = w_in[i]; m++; }
    }
    if (m == 0) { *out_cdf = 0.0; *out_sf = 1.0; free(heap_buf); return; }
    if (m == 1) { *out_cdf = (y >= w[0]); *out_sf = (y <= w[0]); free(heap_buf); return; }
    if (y <= w[0]) { *out_cdf = 0.0; *out_sf = 1.0; free(heap_buf); return; }
    if (y >= w[m - 1]) { *out_cdf = 1.0; *out_sf = 0.0; free(heap_buf); return; }
    if (m == 2) {
        double z = (y - w[0]) / (w[1] - w[0]);
        *out_cdf = reg_betainc(a[1], a[0], z);
        *out_sf  = reg_betainc(a[0], a[1], 1.0 - z);
        free(heap_buf);
        return;
    }

    double w0 = w[0], span = w[m - 1] - w0, ys = (y - w0) / span;
    double mean_s = 0.0, kpp0 = 0.0;
    for (int i = 0; i < m; i++) {
        lam[i] = (w[i] - w0) / span - ys;
        mean_s += a[i] * lam[i];
        kpp0 += a[i] * lam[i] * lam[i];
    }
    int upper = (mean_s <= 0.0);

    double c_lo = 1.0 / lam[0], c_hi = 1.0 / lam[m - 1];
    double c_scale = (kpp0 > 0.0) ? (1.0 / sqrt(kpp0)) : 1.0;
    double lo = upper ? 0.0 : c_lo, hi = upper ? c_hi : 0.0;
    double c = 0.5 * (lo + hi);
    if (fabs(mean_s) < 1e-14 * sqrt(kpp0 + 1.0)) {
        c = upper ? fmin(0.5 * c_hi, 0.5 * c_scale) : fmax(0.5 * c_lo, -0.5 * c_scale);
    } else {
        for (int it = 0; it < 60; it++) {
            double kp = 0.0, kpp = 0.0;
            for (int i = 0; i < m; i++) {
                double r = lam[i] / (1.0 - c * lam[i]);
                kp += a[i] * r; kpp += a[i] * r * r;
            }
            if (fabs(kp) <= 1e-11 * sqrt(kpp)) break;
            if (kp < 0.0) lo = c; else hi = c;
            double cand = c - kp / kpp;
            if (!(cand > lo && cand < hi)) cand = 0.5 * (lo + hi);
            if (fabs(cand - c) <= 1e-14 * (1.0 + fabs(c))) { c = cand; break; }
            c = cand;
        }
        double c_pole = upper ? c_hi : -c_lo;
        double c_min = fmin(0.5 * c_scale, 0.25 * c_pole);
        if (fabs(c) < c_min) c = upper ? c_min : -c_min;
    }

    double k_c = 0.0, kpp_c = 0.0;
    for (int i = 0; i < m; i++) {
        double pi = 1.0 - c * lam[i];
        beta[i] = lam[i] / pi;
        k_c -= a[i] * log(pi);
        kpp_c += a[i] * beta[i] * beta[i];
    }
    double scale = fmin(1.0 / sqrt(kpp_c), fabs(c));
    double h0 = 0.5 * scale, total = 0.0, t_a = 0.0, t_b = h0;
    for (int pan = 0; pan < 120; pan++) {
        double mid = 0.5 * (t_a + t_b), half = 0.5 * (t_b - t_a);
        double psum = 0.0, max_env = 0.0;
        for (int q = 0; q < 16; q++) {
            double t = mid + half * GL16_X[q];
            double log_mod = k_c, phase = 0.0;
            for (int i = 0; i < m; i++) {
                double tb = t * beta[i];
                log_mod -= 0.5 * a[i] * log1p(tb * tb);
                phase += a[i] * atan(tb);
            }
            double denom = c * c + t * t;
            double env = (log_mod < -740.0) ? 0.0 : exp(log_mod) / sqrt(denom);
            if (env > max_env) max_env = env;
            if (env > 0.0) psum += GL16_W[q] * exp(log_mod) * (c * cos(phase) + t * sin(phase)) / denom;
        }
        total += psum * half;
        if (pan >= 4 && max_env * (t_b - t_a) <= 1e-14 * (fabs(total) + 1e-300)) break;
        t_a = t_b;
        double dt = (pan < 3) ? h0 : t_b;
        double omega = 0.0;
        for (int i = 0; i < m; i++) {
            double tb = t_a * beta[i];
            omega += a[i] * beta[i] / (1.0 + tb * tb);
        }
        omega = fabs(omega);
        if (omega > 0.0) {
            double dt_cap = 8.0 / omega;
            if (dt > dt_cap) dt = dt_cap;
        }
        t_b = t_a + dt;
    }
    double tail = (upper ? total : -total) / M_PI;
    if (tail < 0.0) tail = 0.0;
    if (tail > 1.0) tail = 1.0;
    if (upper) { *out_sf = tail; *out_cdf = 1.0 - tail; }
    else { *out_cdf = tail; *out_sf = 1.0 - tail; }
    free(heap_buf);
}

/* Quantile of w^T P where P ~ Dirichlet(a), strictly increasing w[0..m-1], a[i] > 0.
 * upper == 0 solves cdf(y) = q and returns the lower bracket lo (outward for a lower CI limit).
 * upper == 1 solves sf(y) = q and returns the upper bracket hi (outward for an upper CI limit). */
static double dirichlet_ppf_c(int m, const double *a, const double *w, double q, int upper, double tol) {
    if (m <= 1) return w[0];
    if (q <= 0.0) return upper ? w[m - 1] : w[0];
    if (q >= 1.0) return upper ? w[0] : w[m - 1];
    double lo = w[0], hi = w[m - 1], span = hi - lo;
    if (span <= 0.0) return lo;
    double abs_tol = 0.5 * tol * span;
    for (int it = 0; it < 100; it++) {
        double scale = fmax(fabs(lo), fabs(hi));
        if ((hi - lo) <= abs_tol || (hi - lo) <= 1e-15 * scale) break;
        double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        double cdf, sf;
        dirichlet_cdf_sf_c(m, a, w, mid, &cdf, &sf);
        if (!upper) {
            if (cdf < q) lo = mid; else hi = mid;
        } else {
            if (sf > q) lo = mid; else hi = mid;
        }
    }
    return upper ? hi : lo;
}

/* Self-contained Gaffke CI for arbitrary k >= 1 (assumes v sorted ascending, counts >= 0). */
int gaffke_ci_c(int k, const double *counts, const double *v, double alpha, double tol, double *out_lo, double *out_hi) {
    if (k <= 0 || alpha <= 0.0 || alpha >= 1.0 || tol <= 0.0) return -1;
    if (k == 1 || v[k - 1] <= v[0]) { *out_lo = v[0]; *out_hi = v[k - 1]; return 0; }

    double stk[2 * DIRICHLET_STACK_K];
    double *heap_buf = NULL;
    double *buf = stk;
    if (k > DIRICHLET_STACK_K) {
        heap_buf = (double *)malloc(2 * (size_t)k * sizeof(double));
        if (!heap_buf) return -1;
        buf = heap_buf;
    }
    double *a = buf;
    double *w = buf + k;
    double q = 0.5 * alpha;

    int m_lo = 0;
    for (int i = 0; i < k; i++) {
        double ai = counts[i] + ((i == 0) ? 1.0 : 0.0);
        if (ai > 0.0) { a[m_lo] = ai; w[m_lo] = v[i]; m_lo++; }
    }
    *out_lo = dirichlet_ppf_c(m_lo, a, w, q, 0, tol);

    int m_hi = 0;
    for (int i = 0; i < k; i++) {
        double ai = counts[i] + ((i == k - 1) ? 1.0 : 0.0);
        if (ai > 0.0) { a[m_hi] = ai; w[m_hi] = v[i]; m_hi++; }
    }
    *out_hi = dirichlet_ppf_c(m_hi, a, w, q, 1, tol);

    free(heap_buf);
    return 0;
}

static inline double gaffke_p_lo_c(int k, const int *c, const double *v, double mu) {
    if (mu <= 0.0) { for (int i = 1; i < k; i++) if (c[i] > 0) return 0.0; return 1.0; }
    if (mu >= 1.0) return 1.0;
    double a[8]; a[0] = (double)(c[0] + 1);
    for (int i = 1; i < k; i++) a[i] = (double)c[i];
    double cdf, sf; dirichlet_cdf_sf_c(k, a, v, mu, &cdf, &sf);
    return cdf;
}

static inline double gaffke_p_hi_c(int k, const int *c, const double *v, double mu) {
    if (mu >= 1.0) { for (int i = 0; i < k - 1; i++) if (c[i] > 0) return 0.0; return 1.0; }
    if (mu <= 0.0) return 1.0;
    double a[8]; for (int i = 0; i < k - 1; i++) a[i] = (double)c[i];
    a[k - 1] = (double)(c[k - 1] + 1);
    double cdf, sf; dirichlet_cdf_sf_c(k, a, v, mu, &cdf, &sf);
    return sf;
}

/* ══════════════════════════════════════════════════════════════════════════════
 *  2. PASCAL TRIANGLE BINOMIAL TABLES & SHARED HELPERS
 * ══════════════════════════════════════════════════════════════════════════════ */

static double G_PEAK[(MAX_PASCAL_N + 1) * (MAX_PASCAL_N + 1)];
static double G_CLOGC[(MAX_PASCAL_N + 1) * (MAX_PASCAL_N + 1)];
static double G_LFACT[MAX_PASCAL_N + 1];
static pthread_once_t G_INIT_ONCE = PTHREAD_ONCE_INIT;

static void init_peak_table(void) {
    for (int i = 0; i <= MAX_PASCAL_N; i++) G_LFACT[i] = lgamma((double)(i + 1));
    const int S = MAX_PASCAL_N + 1;
    for (int m = 0; m <= MAX_PASCAL_N; m++) {
        G_PEAK[m * S + 0] = 1.0;
        G_CLOGC[m * S + 0] = 0.0;
        if (m > 0) {
            G_PEAK[m * S + m] = 1.0;
            G_CLOGC[m * S + m] = 0.0;
        }
        for (int j = 1; j < m; j++) {
            double p = (double)j / (double)m;
            double cl = (double)j * log(p);
            G_CLOGC[m * S + j] = cl;
            double lp = G_LFACT[m] - G_LFACT[j] - G_LFACT[m - j] + cl + (double)(m - j) * log1p(-p);
            G_PEAK[m * S + j] = exp(lp);
        }
    }
}

static inline void ensure_peak_table(void) {
    pthread_once(&G_INIT_ONCE, init_peak_table);
}

/* Degree-4/3 polynomial bounds for |a| <= 0.5 and 0 <= b <= 0.6 (avoids exp calls in LMI fast path) */
static inline double poly_exp_ub(double a) {
    return 1.0 + a * (1.0 + a * (0.5 + a * ((1.0 / 6.0) + 0.047 * a)));
}
static inline double poly_imax_ub(double a) {
    return 1.0 + a * (0.5 + a * ((1.0 / 6.0) + a * ((1.0 / 24.0) + 0.0092 * a)));
}
static inline double poly_imin_lb(double b) {
    return 1.0 - b * (0.5 - b * ((1.0 / 6.0) - (1.0 / 24.0) * b));
}
static inline double poly_exp_neg_lb(double b) {
    return 1.0 - b * (1.0 - b * (0.5 - (1.0 / 6.0) * b));
}

#define DEFINE_MAX_HEAP(PUSH_FN, POP_FN, T) \
static int PUSH_FN(T *h, int *sz, int cap, T it) { \
    if (*sz >= cap) return 0; \
    int i = (*sz)++; h[i] = it; \
    while (i > 0) { int p = (i - 1) >> 1; if (h[p].ub >= h[i].ub) break; T t = h[p]; h[p] = h[i]; h[i] = t; i = p; } \
    return 1; \
} \
static T POP_FN(T *h, int *sz) { \
    T top = h[0]; h[0] = h[--(*sz)]; int i = 0; \
    for (;;) { \
        int l = (i << 1) + 1, r = l + 1, b = i; \
        if (l < *sz && h[l].ub > h[b].ub) b = l; \
        if (r < *sz && h[r].ub > h[b].ub) b = r; \
        if (b == i) break; \
        T t = h[i]; h[i] = h[b]; h[b] = t; i = b; \
    } \
    return top; \
}

/* Lower bound on int_0^1 (1 - t)^k * exp(-beta * t) dt for k >= 0, beta >= 0.
 * Exact for k = 0 (and k = 1, beta > 0.1); exact Jensen lower bound otherwise (zero cancellation). */
static inline double int_1mt_k_exp_lb(int k, double beta) {
    if (beta < 0.0) beta = 0.0;
    if (k == 0) {
        if (beta < 1e-5) return exp(-0.5 * beta);
        return -expm1(-beta) / beta;
    }
    if (k == 1 && beta > 0.1) {
        return (beta + expm1(-beta)) / (beta * beta);
    }
    return exp(-beta / (double)(k + 2)) / (double)(k + 1);
}

/* Exact closed form (certified upper bound) for int_0^1 exp(min(g0 + alpha_tan * t, g_hi)) dt */
static inline double int_concave_cap_ub(double g0, double p0_val, double alpha_tan, double g_hi, double p_hi) {
    if (g0 < -700.0 || g0 >= g_hi) return p_hi;
    if (fabs(alpha_tan) < 1e-6) {
        double r = p0_val * (1.0 + 0.5 * alpha_tan + 0.2 * alpha_tan * alpha_tan);
        return (r < p_hi) ? r : p_hi;
    }
    if (alpha_tan < 0.0 || g0 + alpha_tan <= g_hi) {
        double r = p0_val * expm1(alpha_tan) / alpha_tan;
        return (r < p_hi) ? r : p_hi;
    }
    double t_star = (g_hi - g0) / alpha_tan;
    if (t_star < 0.0) t_star = 0.0;
    if (t_star > 1.0) t_star = 1.0;
    double r = (p_hi - p0_val) / alpha_tan + (1.0 - t_star) * p_hi;
    return (r < p_hi) ? r : p_hi;
}

/* Fill full Pascal PMF table pmf[m * stride + j] for m = 0..n, j = 0..m (pure FMA, zero exp/log!) */
static void pascal_pmf_table(int n, int stride, double p, double *pmf) {
    double q = 1.0 - p;
    pmf[0] = 1.0;
    for (int m = 1; m <= n; m++) {
        const double *prev = pmf + (m - 1) * stride;
        double *cur = pmf + m * stride;
        cur[0] = q * prev[0];
        for (int j = 1; j < m; j++) cur[j] = q * prev[j] + p * prev[j - 1];
        cur[m] = p * prev[m - 1];
    }
}

/* Fill Pascal SF table sf[m * stride + j] = P(Bin(m, p) >= j) for m = 0..n, j = 0..m */
static void pascal_sf_table(int n, int stride, double p, double *sf) {
    pascal_pmf_table(n, stride, p, sf);
    for (int m = 0; m <= n; m++) {
        double *row = sf + m * stride;
        double acc = 0.0;
        for (int j = m; j >= 0; j--) {
            acc += row[j];
            row[j] = (acc > 1.0) ? 1.0 : acc;
        }
    }
}

/* Fill Pascal CDF table cdf[m * stride + j] = P(Bin(m, p) <= j) for m = 0..n, j = 0..m */
static void pascal_cdf_table(int n, int stride, double p, double *cdf) {
    pascal_pmf_table(n, stride, p, cdf);
    for (int m = 0; m <= n; m++) {
        double *row = cdf + m * stride;
        double acc = 0.0;
        for (int j = 0; j <= m; j++) {
            acc += row[j];
            row[j] = (acc > 1.0) ? 1.0 : acc;
        }
    }
}

/* Fill BOTH SF and CDF tables from a single PMF pass */
static void pascal_sf_cdf_tables(int n, int stride, double p, double *sf, double *cdf) {
    pascal_pmf_table(n, stride, p, sf);
    for (int m = 0; m <= n; m++) {
        double *srow = sf + m * stride;
        double *crow = cdf + m * stride;
        double acc = 0.0;
        for (int j = 0; j <= m; j++) {
            acc += srow[j];
            crow[j] = (acc > 1.0) ? 1.0 : acc;
        }
        acc = 0.0;
        for (int j = m; j >= 0; j--) {
            acc += srow[j];
            srow[j] = (acc > 1.0) ? 1.0 : acc;
        }
    }
}

/* Fill box-max PMF table box[m * stride + j] = max_{p in [p_lo, p_hi]} P(Bin(m, p) = j) for m = 0..n,
 * plus per-row retained index ranges j_lo[m], j_hi[m] where omitted entries satisfy box < PMF_TRUNC_EPS. */
static void pascal_box_pmf_table(
    int n, int stride, double p_lo, double p_hi,
    double *box, double *tmp_hi, int *j_lo_arr, int *j_hi_arr
) {
    ensure_peak_table();
    const int PS = MAX_PASCAL_N + 1;
    pascal_pmf_table(n, stride, p_lo, box);
    if (p_hi > p_lo) {
        pascal_pmf_table(n, stride, p_hi, tmp_hi);
        for (int m = 0; m <= n; m++) {
            double *row = box + m * stride;
            const double *rhi = tmp_hi + m * stride;
            const double *rpk = G_PEAK + m * PS;
            int jl = (int)ceil((double)m * p_lo);
            int jr = (int)floor((double)m * p_hi);
            if (jl < 0) jl = 0;
            if (jr > m) jr = m;
            /* j < m*p_lo: already has PMF_lo; jl..jr: peak; j > jr: PMF_hi */
            for (int j = jl; j <= jr; j++) row[j] = rpk[j];
            for (int j = jr + 1; j <= m; j++) row[j] = rhi[j];
        }
    }
    for (int m = 0; m <= n; m++) {
        const double *row = box + m * stride;
        int jl = 0, jr = m;
        while (jl <= m && row[jl] < PMF_TRUNC_EPS) jl++;
        while (jr >= jl && row[jr] < PMF_TRUNC_EPS) jr--;
        j_lo_arr[m] = jl;
        j_hi_arr[m] = jr;
    }
}

static inline double tbl_sf(const double *sf, int stride, int m, int a) {
    if (a <= 0) return 1.0;
    if (a > m) return 0.0;
    return sf[m * stride + a];
}
static inline double tbl_cdf(const double *cdf, int stride, int m, int b) {
    if (b >= m) return 1.0;
    if (b < 0) return 0.0;
    return cdf[m * stride + b];
}
static inline double tbl_cond(const double *sf, const double *cdf, int stride, int m, int a, int b) {
    if (a > m && b < 0) return 0.0;
    if (a <= 0 || b >= m || b >= a - 1) return 1.0;
    double c = tbl_sf(sf, stride, m, a) + tbl_cdf(cdf, stride, m, b);
    return (c > 1.0) ? 1.0 : c;
}
/* 1D single-row PMF fill (n <= MAX_PASCAL_N, including n == 0) */
static void binom_pmf_1d_box(int n, double p_lo, double p_hi, double *pmf, int *j_lo_out, int *j_hi_out) {
    if (n <= 0) { pmf[0] = 1.0; *j_lo_out = 0; *j_hi_out = 0; return; }
    ensure_peak_table();
    if (n <= MAX_PASCAL_N) {
        const int PS = MAX_PASCAL_N + 1;
        /* Fast O(n) single-row fill using recurrence from mode */
        int jl = (int)floor((double)n * p_lo); if (jl < 0) jl = 0;
        int jr = (int)ceil((double)n * p_hi);  if (jr > n) jr = n;
        for (int j = jl; j <= jr; j++) {
            double p_star = (double)j / (double)n;
            if (p_star < p_lo) {
                double lp = G_LFACT[n] - G_LFACT[j] - G_LFACT[n-j] + (j>0 ? j*log(p_lo) : 0.0) + (j<n ? (n-j)*log1p(-p_lo) : 0.0);
                pmf[j] = (p_lo <= 0.0) ? (j == 0 ? 1.0 : 0.0) : exp(lp);
            } else if (p_star > p_hi) {
                double lp = G_LFACT[n] - G_LFACT[j] - G_LFACT[n-j] + (j>0 ? j*log(p_hi) : 0.0) + (j<n ? (n-j)*log1p(-p_hi) : 0.0);
                pmf[j] = (p_hi >= 1.0) ? (j == n ? 1.0 : 0.0) : exp(lp);
            } else {
                pmf[j] = G_PEAK[n * PS + j];
            }
        }
        int j_lo = jl;
        if (jl > 0 && p_lo > 0.0 && p_lo < 1.0) {
            double lp = G_LFACT[n] - G_LFACT[jl] - G_LFACT[n-jl] + jl*log(p_lo) + (n-jl)*log1p(-p_lo);
            double cur = exp(lp), inv_o = (1.0 - p_lo) / p_lo;
            for (int j = jl - 1; j >= 0; j--) {
                cur *= ((double)(j + 1) / (double)(n - j)) * inv_o;
                pmf[j] = cur; j_lo = j;
                if (cur < PMF_TRUNC_EPS) break;
            }
        }
        int j_hi = jr;
        if (jr < n && p_hi > 0.0 && p_hi < 1.0) {
            double lp = G_LFACT[n] - G_LFACT[jr] - G_LFACT[n-jr] + jr*log(p_hi) + (n-jr)*log1p(-p_hi);
            double cur = exp(lp), o = p_hi / (1.0 - p_hi);
            for (int j = jr + 1; j <= n; j++) {
                cur *= ((double)(n - j + 1) / (double)j) * o;
                pmf[j] = cur; j_hi = j;
                if (cur < PMF_TRUNC_EPS) break;
            }
        }
        *j_lo_out = j_lo; *j_hi_out = j_hi;
        return;
    }
    *j_lo_out = 0; *j_hi_out = n;
}

/* ══════════════════════════════════════════════════════════════════════════════
 *  3. C99 MONOTONE STAIRCASE TRACERS (k = 3, 4, 5)
 * ══════════════════════════════════════════════════════════════════════════════ */

int trace_staircases_k3_c(int n, const double *v, double mu_lo, double mu_hi, double t_thresh, int64_t *a, int64_t *b) {
    if (n < 1) return -1;
    double thr = t_thresh + 1e-13;
    int calls = 0, c[3];

    c[0] = 0; c[1] = n; c[2] = 0; calls++;
    int c1_cur;
    if (gaffke_p_lo_c(3, c, v, mu_lo) > thr) c1_cur = n + 1;
    else {
        int lo = 0, hi = n;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            c[0] = n - mid; c[1] = mid; c[2] = 0; calls++;
            if (gaffke_p_lo_c(3, c, v, mu_lo) <= thr) hi = mid; else lo = mid + 1;
        }
        c1_cur = lo;
    }
    a[0] = c1_cur;
    for (int c2 = 1; c2 <= n; c2++) {
        int rem = n - c2;
        if (c1_cur == 0) { a[c2] = 0; continue; }
        if (c1_cur > rem) {
            c[0] = 0; c[1] = rem; c[2] = c2; calls++;
            if (gaffke_p_lo_c(3, c, v, mu_lo) > thr) { a[c2] = rem + 1; c1_cur = rem + 1; continue; }
            c1_cur = rem;
        }
        while (c1_cur > 0) {
            int ct = c1_cur - 1;
            c[0] = rem - ct; c[1] = ct; c[2] = c2; calls++;
            if (gaffke_p_lo_c(3, c, v, mu_lo) <= thr) c1_cur = ct; else break;
        }
        a[c2] = c1_cur;
    }

    c[0] = n; c[1] = 0; c[2] = 0; calls++;
    int b_cur;
    if (gaffke_p_hi_c(3, c, v, mu_hi) > thr) b_cur = -1;
    else {
        int lo = 0, hi = n;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            c[0] = n - mid; c[1] = mid; c[2] = 0; calls++;
            if (gaffke_p_hi_c(3, c, v, mu_hi) <= thr) lo = mid; else hi = mid - 1;
        }
        b_cur = lo;
    }
    b[0] = b_cur;
    for (int c2 = 1; c2 <= n; c2++) {
        int rem = n - c2;
        if (b_cur < 0) { b[c2] = -1; continue; }
        if (b_cur > rem) b_cur = rem;
        while (b_cur >= 0) {
            c[0] = rem - b_cur; c[1] = b_cur; c[2] = c2; calls++;
            if (gaffke_p_hi_c(3, c, v, mu_hi) <= thr) break;
            b_cur--;
        }
        b[c2] = b_cur;
    }
    return calls;
}

int trace_staircases_k4_c(int n, const double *v, double mu_lo, double mu_hi, double t_thresh, int64_t *a, int64_t *b) {
    if (n < 1) return -1;
    double thr = t_thresh + 1e-13;
    int s = n + 1, calls = 0, c[4];
    for (int i = 0; i < s * s; i++) { a[i] = n + 2; b[i] = -1; }

    for (int c3 = 0; c3 <= n; c3++) {
        int rem3 = n - c3, c1_row;
        if (c3 == 0) {
            c[0] = 0; c[1] = n; c[2] = 0; c[3] = 0; calls++;
            if (gaffke_p_lo_c(4, c, v, mu_lo) > thr) c1_row = n + 1;
            else {
                int lo = 0, hi = n;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    c[0] = n - mid; c[1] = mid; c[2] = 0; c[3] = 0; calls++;
                    if (gaffke_p_lo_c(4, c, v, mu_lo) <= thr) hi = mid; else lo = mid + 1;
                }
                c1_row = lo;
            }
        } else {
            int prev = (int)a[(c3 - 1) * s];
            if (prev == 0) c1_row = 0;
            else {
                c1_row = prev;
                if (c1_row > rem3) {
                    c[0] = 0; c[1] = rem3; c[2] = 0; c[3] = c3; calls++;
                    c1_row = (gaffke_p_lo_c(4, c, v, mu_lo) > thr) ? (rem3 + 1) : rem3;
                }
                if (c1_row <= rem3) {
                    while (c1_row > 0) {
                        c[0] = rem3 - (c1_row - 1); c[1] = c1_row - 1; c[2] = 0; c[3] = c3; calls++;
                        if (gaffke_p_lo_c(4, c, v, mu_lo) <= thr) c1_row--; else break;
                    }
                }
            }
        }
        a[c3 * s] = c1_row;
        int cur = c1_row;
        for (int c2 = 1; c2 <= rem3; c2++) {
            int rem = rem3 - c2;
            if (c3 > 0) { int ab = (int)a[(c3 - 1) * s + c2]; if (ab < cur) cur = ab; }
            if (cur == 0) { for (int j = c2; j <= rem3; j++) a[c3 * s + j] = 0; break; }
            if (cur > rem) {
                c[0] = 0; c[1] = rem; c[2] = c2; c[3] = c3; calls++;
                if (gaffke_p_lo_c(4, c, v, mu_lo) > thr) { a[c3 * s + c2] = rem + 1; cur = rem + 1; continue; }
                cur = rem;
            }
            while (cur > 0) {
                c[0] = rem - (cur - 1); c[1] = cur - 1; c[2] = c2; c[3] = c3; calls++;
                if (gaffke_p_lo_c(4, c, v, mu_lo) <= thr) cur--; else break;
            }
            a[c3 * s + c2] = cur;
        }
    }

    for (int c3 = 0; c3 <= n; c3++) {
        int rem3 = n - c3, b_row;
        if (c3 == 0) {
            c[0] = n; c[1] = 0; c[2] = 0; c[3] = 0; calls++;
            if (gaffke_p_hi_c(4, c, v, mu_hi) > thr) b_row = -1;
            else {
                int lo = 0, hi = n;
                while (lo < hi) {
                    int mid = (lo + hi + 1) >> 1;
                    c[0] = n - mid; c[1] = mid; c[2] = 0; c[3] = 0; calls++;
                    if (gaffke_p_hi_c(4, c, v, mu_hi) <= thr) lo = mid; else hi = mid - 1;
                }
                b_row = lo;
            }
        } else {
            int prev = (int)b[(c3 - 1) * s];
            if (prev < 0) break;
            b_row = (prev < rem3) ? prev : rem3;
            while (b_row >= 0) {
                c[0] = rem3 - b_row; c[1] = b_row; c[2] = 0; c[3] = c3; calls++;
                if (gaffke_p_hi_c(4, c, v, mu_hi) <= thr) break;
                b_row--;
            }
        }
        b[c3 * s] = b_row;
        int cur = b_row;
        for (int c2 = 1; c2 <= rem3; c2++) {
            int rem = rem3 - c2;
            if (c3 > 0) { int ab = (int)b[(c3 - 1) * s + c2]; if (ab < cur) cur = ab; }
            if (cur < 0) break;
            if (cur > rem) cur = rem;
            while (cur >= 0) {
                c[0] = rem - cur; c[1] = cur; c[2] = c2; c[3] = c3; calls++;
                if (gaffke_p_hi_c(4, c, v, mu_hi) <= thr) break;
                cur--;
            }
            b[c3 * s + c2] = cur;
        }
    }
    return calls;
}

typedef struct {
    int n;
    const double *v;
    double mu;
    double thr;
    int64_t *out;
    int calls;
} TraceK5Arg;

static void *trace_k5_a_worker(void *arg) {
    TraceK5Arg *A = (TraceK5Arg *)arg;
    int n = A->n, s = n + 1, s2 = s * s, calls = 0, c[5];
    const double *v = A->v;
    double mu_lo = A->mu, thr = A->thr;
    int64_t *a = A->out;
    for (int i = 0; i < s * s2; i++) a[i] = n + 2;
    for (int c4 = 0; c4 <= n; c4++) {
        int rem4 = n - c4;
        for (int c3 = 0; c3 <= rem4; c3++) {
            int rem3 = rem4 - c3;
            for (int c2 = 0; c2 <= rem3; c2++) {
                int rem = rem3 - c2, idx = c4 * s2 + c3 * s + c2;
                if (c4 == 0 && c3 == 0 && c2 == 0) {
                    c[0] = 0; c[1] = n; c[2] = 0; c[3] = 0; c[4] = 0; calls++;
                    if (gaffke_p_lo_c(5, c, v, mu_lo) > thr) a[0] = n + 1;
                    else {
                        int lo = 0, hi = n;
                        while (lo < hi) {
                            int mid = (lo + hi) >> 1;
                            c[0] = n - mid; c[1] = mid; calls++;
                            if (gaffke_p_lo_c(5, c, v, mu_lo) <= thr) hi = mid; else lo = mid + 1;
                        }
                        a[0] = lo;
                    }
                    continue;
                }
                int ub = rem + 1;
                if (c4 > 0) { int t = (int)a[idx - s2]; if (t < ub) ub = t; }
                if (c3 > 0) { int t = (int)a[idx - s];  if (t < ub) ub = t; }
                if (c2 > 0) { int t = (int)a[idx - 1];  if (t < ub) ub = t; }
                if (ub == 0) { a[idx] = 0; continue; }
                int cur = ub;
                if (cur > rem) {
                    c[0] = 0; c[1] = rem; c[2] = c2; c[3] = c3; c[4] = c4; calls++;
                    if (gaffke_p_lo_c(5, c, v, mu_lo) > thr) { a[idx] = rem + 1; continue; }
                    cur = rem;
                }
                while (cur > 0) {
                    c[0] = rem - (cur - 1); c[1] = cur - 1; c[2] = c2; c[3] = c3; c[4] = c4; calls++;
                    if (gaffke_p_lo_c(5, c, v, mu_lo) <= thr) cur--; else break;
                }
                a[idx] = cur;
            }
        }
    }
    A->calls = calls;
    return NULL;
}

static void *trace_k5_b_worker(void *arg) {
    TraceK5Arg *B = (TraceK5Arg *)arg;
    int n = B->n, s = n + 1, s2 = s * s, calls = 0, c[5];
    const double *v = B->v;
    double mu_hi = B->mu, thr = B->thr;
    int64_t *b = B->out;
    for (int i = 0; i < s * s2; i++) b[i] = -1;
    for (int c4 = 0; c4 <= n; c4++) {
        int rem4 = n - c4;
        if (c4 > 0 && b[(c4 - 1) * s2] < 0) break;
        for (int c3 = 0; c3 <= rem4; c3++) {
            int rem3 = rem4 - c3;
            if (c3 > 0 && b[c4 * s2 + (c3 - 1) * s] < 0) break;
            for (int c2 = 0; c2 <= rem3; c2++) {
                int rem = rem3 - c2, idx = c4 * s2 + c3 * s + c2;
                if (c4 == 0 && c3 == 0 && c2 == 0) {
                    c[0] = n; c[1] = 0; c[2] = 0; c[3] = 0; c[4] = 0; calls++;
                    if (gaffke_p_hi_c(5, c, v, mu_hi) > thr) b[0] = -1;
                    else {
                        int lo = 0, hi = n;
                        while (lo < hi) {
                            int mid = (lo + hi + 1) >> 1;
                            c[0] = n - mid; c[1] = mid; calls++;
                            if (gaffke_p_hi_c(5, c, v, mu_hi) <= thr) lo = mid; else hi = mid - 1;
                        }
                        b[0] = lo;
                    }
                    continue;
                }
                int ub = rem;
                if (c4 > 0) { int t = (int)b[idx - s2]; if (t < ub) ub = t; }
                if (c3 > 0) { int t = (int)b[idx - s];  if (t < ub) ub = t; }
                if (c2 > 0) { int t = (int)b[idx - 1];  if (t < ub) ub = t; }
                if (ub < 0) break;
                int cur = ub;
                while (cur >= 0) {
                    c[0] = rem - cur; c[1] = cur; c[2] = c2; c[3] = c3; c[4] = c4; calls++;
                    if (gaffke_p_hi_c(5, c, v, mu_hi) <= thr) break;
                    cur--;
                }
                b[idx] = cur;
            }
        }
    }
    B->calls = calls;
    return NULL;
}

int trace_staircases_k5_c(int n, const double *v, double mu_lo, double mu_hi, double t_thresh, int64_t *a, int64_t *b) {
    if (n < 1) return -1;
    double thr = t_thresh + 1e-13;
    TraceK5Arg arg_a = { n, v, mu_lo, thr, a, 0 };
    TraceK5Arg arg_b = { n, v, mu_hi, thr, b, 0 };
    if (n >= 16) {
        pthread_t tb;
        if (pthread_create(&tb, NULL, trace_k5_b_worker, &arg_b) == 0) {
            trace_k5_a_worker(&arg_a);
            pthread_join(tb, NULL);
            return arg_a.calls + arg_b.calls;
        }
    }
    trace_k5_a_worker(&arg_a);
    trace_k5_b_worker(&arg_b);
    return arg_a.calls + arg_b.calls;
}

/* ══════════════════════════════════════════════════════════════════════════════
 *  4. k = 3 ENGINE (PASCAL TABLE + EARLY-EXIT UB1 + LOG-CONCAVE INTEGRAL MVT)
 * ══════════════════════════════════════════════════════════════════════════════ */

static inline double p1_max_k3(double v1, double mu) {
    if (mu <= 0.0 || mu >= 1.0) return 0.0;
    return fmax(0.0, fmin(1.0, fmin(mu / v1, (1.0 - mu) / (1.0 - v1))));
}

/* Reusable workspace to avoid malloc inside loops */
typedef struct {
    int n, stride;
    double *sf_q, *cdf_q;
    double *pmf_r3, *pmf_r2, *tmp;
    int *jl3, *jh3, *jl2, *jh2;
} Work;

static int work_init(Work *W, int n) {
    int s = n + 1;
    size_t cells = (size_t)s * (size_t)s;
    W->n = n;
    W->stride = s;
    W->sf_q = malloc(5 * cells * sizeof(double));
    W->jl3 = malloc(4 * (size_t)s * sizeof(int));
    if (!W->sf_q || !W->jl3) {
        free(W->sf_q);
        free(W->jl3);
        return 0;
    }
    W->cdf_q = W->sf_q + cells;
    W->pmf_r3 = W->cdf_q + cells;
    W->pmf_r2 = W->pmf_r3 + cells;
    W->tmp = W->pmf_r2 + cells;
    W->jh3 = W->jl3 + s;
    W->jl2 = W->jh3 + s;
    W->jh2 = W->jl2 + s;
    return 1;
}

static void work_free(Work *W) {
    free(W->sf_q);
    free(W->jl3);
}

static double eval_prob_grad_k3_w(
    Work *W, double v1, double mu, double p1,
    const int64_t *a, const int64_t *b,
    double *out_g1, double *out_gmu
) {
    int n = W->n, nm1 = n - 1, s = W->stride;
    double p2 = fmax(0.0, fmin(1.0, mu - v1 * p1));
    double p0 = fmax(0.0, 1.0 - p1 - p2);
    double denom = 1.0 - p2;
    double q = (p1 <= 0.0) ? 0.0 : ((denom <= 0.0) ? 1.0 : fmin(1.0, p1 / denom));

    double pmf[MAX_PASCAL_N + 1];
    int jl, jh;
    binom_pmf_1d_box(nm1, p2, p2, pmf, &jl, &jh);
    pascal_sf_cdf_tables(nm1, s, q, W->sf_q, W->cdf_q);

    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (int c2 = jl; c2 <= jh; c2++) {
        double w = pmf[c2];
        int rem = nm1 - c2;
        int a0 = (int)a[c2], b0 = (int)b[c2];
        int a2 = (int)a[c2 + 1], b2 = (int)b[c2 + 1];
        g0 += w * tbl_cond(W->sf_q, W->cdf_q, s, rem, a0, b0);
        g1 += w * tbl_cond(W->sf_q, W->cdf_q, s, rem, a0 - 1, b0 - 1);
        g2 += w * tbl_cond(W->sf_q, W->cdf_q, s, rem, a2, b2);
    }
    if (out_g1)  *out_g1  = (double)n * (g1 - v1 * g2 - (1.0 - v1) * g0);
    if (out_gmu) *out_gmu = (double)n * (g2 - g0);
    return p0 * g0 + p1 * g1 + p2 * g2;
}

static double eval_box_ub1_k3_w(
    Work *W, double v1, double mu_lo, double mu_hi, double t_lo, double t_hi,
    const int64_t *a, const int64_t *b
) {
    int n = W->n, s = W->stride;
    double p2_min = fmax(0.0, fmin(1.0, mu_lo - v1 * t_hi));
    double p2_max = fmax(0.0, fmin(1.0, mu_hi - v1 * t_lo));
    if (p2_min > p2_max) { double tmp = p2_min; p2_min = p2_max; p2_max = tmp; }

    double d_min = 1.0 - mu_lo + v1 * t_lo;
    double q_min = (t_lo <= 0.0) ? 0.0 : ((d_min <= 1e-15) ? 0.0 : fmin(1.0, t_lo / d_min));
    double d_max = 1.0 - mu_hi + v1 * t_hi;
    double q_max = (t_hi <= 0.0) ? 0.0 : ((d_max <= t_hi || d_max <= 1e-15) ? 1.0 : fmin(1.0, t_hi / d_max));
    if (q_min > q_max) { double tmp = q_min; q_min = q_max; q_max = tmp; }

    double pmf[MAX_PASCAL_N + 1];
    int jl, jh;
    binom_pmf_1d_box(n, p2_min, p2_max, pmf, &jl, &jh);
    pascal_sf_table(n, s, q_max, W->sf_q);
    pascal_cdf_table(n, s, q_min, W->cdf_q);

    double total = 0.0;
    for (int c2 = jl; c2 <= jh; c2++) {
        total += pmf[c2] * tbl_cond(W->sf_q, W->cdf_q, s, n - c2, (int)a[c2], (int)b[c2]);
    }
    int omitted = (jl <= jh) ? (jl + (n - jh)) : (n + 1);
    total += (double)omitted * PMF_TRUNC_EPS;
    return total;
}

static double eval_prob_only_k3_w(Work *W, double v1, double mu, double p1, const int64_t *a, const int64_t *b) {
    int n = W->n, s = W->stride;
    double p2 = fmax(0.0, fmin(1.0, mu - v1 * p1));
    double denom = 1.0 - p2;
    double q = (p1 <= 0.0) ? 0.0 : ((denom <= 0.0) ? 1.0 : fmin(1.0, p1 / denom));
    double pmf[MAX_PASCAL_N + 1]; int jl, jh;
    binom_pmf_1d_box(n, p2, p2, pmf, &jl, &jh);
    pascal_sf_cdf_tables(n, s, q, W->sf_q, W->cdf_q);
    double total = 0.0;
    for (int c2 = jl; c2 <= jh; c2++) {
        total += pmf[c2] * tbl_cond(W->sf_q, W->cdf_q, s, n - c2, (int)a[c2], (int)b[c2]);
    }
    return total;
}

/* Precomputed 1-step boundary strip for k = 3 (n - 1 samples) */
typedef struct {
    int16_t c0, c1, c2;
    double lcoef, lp_pk, d1, dmu;
} S1K3Pt;

typedef struct {
    S1K3Pt *pts;
    int len;
    int c2_start[MAX_PASCAL_N + 2];
    int built;
} Strip1K3;

static int strip1_k3_build(Strip1K3 *S, int n, double v1, const int64_t *a, const int64_t *b) {
    ensure_peak_table();
    S->pts = NULL; S->len = 0; S->built = 1;
    if (n < 2 || n > MAX_PASCAL_N) return n == 1;
    int nm1 = n - 1, PS = MAX_PASCAL_N + 1;
    int cap = 4 * n + 16;
    S->pts = malloc((size_t)cap * sizeof(*S->pts));
    if (!S->pts) return 0;
    for (int c2 = 0; c2 <= nm1; c2++) {
        S->c2_start[c2] = S->len;
        int rem = nm1 - c2;
        int a0 = (int)a[c2], b0 = (int)b[c2];
        int a1 = a0 - 1, b1 = b0 - 1;
        int a2 = (int)a[c2 + 1], b2 = (int)b[c2 + 1];
        int amin = a0; if (a1 < amin) amin = a1; if (a2 < amin) amin = a2;
        int amax = a0; if (a1 > amax) amax = a1; if (a2 > amax) amax = a2;
        int bmin = b0; if (b1 < bmin) bmin = b1; if (b2 < bmin) bmin = b2;
        int bmax = b0; if (b1 > bmax) bmax = b1; if (b2 > bmax) bmax = b2;
        int r_lo[2], r_hi[2], nr = 0;
        int sl1 = (amin < 0) ? 0 : amin, sh1 = (amax - 1 > rem) ? rem : (amax - 1);
        if (sl1 <= sh1) { r_lo[nr] = sl1; r_hi[nr] = sh1; nr++; }
        int sl2 = (bmin + 1 < 0) ? 0 : (bmin + 1), sh2 = (bmax > rem) ? rem : bmax;
        if (sl2 <= sh2) {
            if (nr == 1 && sl2 <= r_hi[0] + 1 && sh2 >= r_lo[0] - 1) {
                if (sl2 < r_lo[0]) r_lo[0] = sl2;
                if (sh2 > r_hi[0]) r_hi[0] = sh2;
            } else { r_lo[nr] = sl2; r_hi[nr] = sh2; nr++; }
        }
        for (int ri = 0; ri < nr; ri++) {
            for (int c1 = r_lo[ri]; c1 <= r_hi[ri]; c1++) {
                int c0 = rem - c1;
                double I0 = (c1 >= a0 || c1 <= b0) ? 1.0 : 0.0;
                double I1 = (c1 >= a1 || c1 <= b1) ? 1.0 : 0.0;
                double I2 = (c1 >= a2 || c1 <= b2) ? 1.0 : 0.0;
                double d1 = I1 - (1.0 - v1) * I0 - v1 * I2;
                double dmu = I2 - I0;
                if (d1 == 0.0 && dmu == 0.0) continue;
                if (S->len >= cap) {
                    cap *= 2;
                    void *grown = realloc(S->pts, (size_t)cap * sizeof(*S->pts));
                    if (!grown) return 0;
                    S->pts = grown;
                }
                double lcoef = G_LFACT[nm1] - G_LFACT[c0] - G_LFACT[c1] - G_LFACT[c2];
                double lp_pk = lcoef + G_CLOGC[nm1 * PS + c0] + G_CLOGC[nm1 * PS + c1] + G_CLOGC[nm1 * PS + c2];
                S1K3Pt pt = { (int16_t)c0, (int16_t)c1, (int16_t)c2, lcoef, lp_pk, d1, dmu };
                S->pts[S->len++] = pt;
            }
        }
    }
    S->c2_start[nm1 + 1] = S->len;
    return 1;
}

static void strip1_k3_free(Strip1K3 *S) { if (S->pts) free(S->pts); S->pts = NULL; S->len = 0; S->built = 0; }

/* Log-Concave Integral MVT (LMI) upper bound for k = 3 (fixed mu or continuous mu-box) */
static double eval_box_ub_lmi_k3_w(
    Work *W, const Strip1K3 *S, double v1, double mu_lo, double mu_hi,
    double t_lo, double t_hi, double mu_c, double t_c, double fc
) {
    int n = W->n, nm1 = n - 1, PS = MAX_PASCAL_N + 1;
    double dm = (double)nm1;
    int vary_mu = (mu_hi > mu_lo);

    double pc[3];
    pc[1] = t_c;
    pc[2] = fmax(0.0, fmin(1.0, mu_c - v1 * t_c));
    pc[0] = fmax(0.0, 1.0 - pc[1] - pc[2]);

    /* 2 corners (fixed mu) or 4 corners (mu-box) */
    int ncor = vary_mu ? 4 : 2;
    double cp[4][3], cd1[4], cdmu[4];
    double p_min_b[3] = {1.0, 1.0, 1.0}, p_max_b[3] = {0.0, 0.0, 0.0};
    for (int r = 0; r < ncor; r++) {
        double tu = (r & 1) ? t_hi : t_lo;
        double mu = (vary_mu && (r & 2)) ? mu_hi : mu_lo;
        double p2 = mu - v1 * tu, p0 = 1.0 - tu - p2;
        cp[r][0] = p0; cp[r][1] = tu; cp[r][2] = p2;
        cd1[r] = tu - t_c; cdmu[r] = mu - mu_c;
        for (int j = 0; j < 3; j++) {
            double cl = fmax(0.0, fmin(1.0, cp[r][j]));
            if (cp[r][j] < p_min_b[j]) p_min_b[j] = cp[r][j];
            if (cl > p_max_b[j]) p_max_b[j] = cl;
        }
    }
    int is_zero[3];
    double log_pc[3], inv_pc[3], log_pmax[3], log_ratio[4][3];
    for (int j = 0; j < 3; j++) {
        is_zero[j] = (p_min_b[j] <= 1e-14 || pc[j] <= 1e-14);
        log_pc[j] = (pc[j] > 1e-15) ? log(pc[j]) : -1e9;
        inv_pc[j] = (pc[j] > 1e-15) ? (1.0 / pc[j]) : 0.0;
        log_pmax[j] = (p_max_b[j] > 1e-300) ? log(p_max_b[j]) : -1e9;
        for (int r = 0; r < ncor; r++) {
            log_ratio[r][j] = (!is_zero[j]) ? log(cp[r][j] / pc[j]) : 0.0;
        }
    }
    double log_tlo = (t_lo > 1e-300) ? log(t_lo) : -1e9;
    double log_thi = (t_hi > 1e-300) ? log(t_hi) : -1e9;
    double dlo1 = t_lo - t_c, dhi1 = t_hi - t_c;
    double dlomu = mu_lo - mu_c, dhimu = mu_hi - mu_c;

    double pmf2_tmp[MAX_PASCAL_N + 1]; int j2_lo, j2_hi;
    binom_pmf_1d_box(nm1, fmax(0.0, p_min_b[2]), p_max_b[2], pmf2_tmp, &j2_lo, &j2_hi);
    if (j2_lo > 0) j2_lo--;
    if (j2_hi < nm1) j2_hi++;
    int idx_start = S->c2_start[j2_lo], idx_end = S->c2_start[j2_hi + 1];

    double U[4] = {0.0, 0.0, 0.0, 0.0};
    double pmf1_tmp[MAX_PASCAL_N + 1]; int j1_lo, j1_hi;
    binom_pmf_1d_box(nm1, t_lo, t_hi, pmf1_tmp, &j1_lo, &j1_hi);
    if (j1_lo > 0) j1_lo--;
    if (j1_hi < nm1) j1_hi++;
    const double SKIP_LP = -28.0;
    const double SKIP_P  = 7.0e-13;
    int n_skip = S->len - (idx_end - idx_start);

    for (int idx = idx_start; idx < idx_end; idx++) {
        const S1K3Pt *pt = &S->pts[idx];
        int c1 = pt->c1;
        if (c1 < j1_lo || c1 > j1_hi) { n_skip++; continue; }
        int c0 = pt->c0, c2 = pt->c2;
        if ((c1 > 0 && t_hi <= 0.0) || (c2 > 0 && p_max_b[2] <= 0.0) || (c0 > 0 && p_max_b[0] <= 0.0)) continue;
        double lp_bm = pt->lcoef + c0 * log_pmax[0] + c1 * log_pmax[1] + c2 * log_pmax[2];
        if (lp_bm < SKIP_LP) { n_skip++; continue; }

        double g_hi = (pt->lp_pk < lp_bm) ? pt->lp_pk : lp_bm;
        double g0, alpha_tan;
        int has_g0 = !((c0 > 0 && pc[0] <= 1e-15) || (c1 > 0 && pc[1] <= 1e-15) || (c2 > 0 && pc[2] <= 1e-15));
        if (!has_g0) {
            g0 = -1e9; alpha_tan = 1e9;
        } else {
            g0 = pt->lcoef + c0 * log_pc[0] + c1 * log_pc[1] + c2 * log_pc[2];
            double r0 = c0 * inv_pc[0], r2 = c2 * inv_pc[2];
            double s1 = c1 * inv_pc[1] - (1.0 - v1) * r0 - v1 * r2;
            alpha_tan = fmax(s1 * dlo1, s1 * dhi1);
            if (vary_mu) { double sm = r2 - r0; alpha_tan += fmax(sm * dlomu, sm * dhimu); }
            double lp_t0 = g0 + alpha_tan;
            if (lp_t0 < g_hi) g_hi = lp_t0;
            if (g_hi < SKIP_LP) { n_skip++; continue; }
        }

        if (!has_g0 || alpha_tan > 0.35) {
            double u1 = (double)c1 / dm;
            double cl1;
            if (u1 <= t_lo) { u1 = t_lo; cl1 = (c1 > 0) ? (c1 * log_tlo) : 0.0; }
            else if (u1 >= t_hi) { u1 = t_hi; cl1 = (c1 > 0) ? (c1 * log_thi) : 0.0; }
            else { cl1 = G_CLOGC[nm1 * PS + c1]; }
            double mu_s = mu_c;
            if (vary_mu && c0 + c2 > 0) {
                mu_s = fmin(mu_hi, fmax(mu_lo, v1 * u1 + (1.0 - u1) * (double)c2 / (double)(c0 + c2)));
            }
            double p2s = mu_s - v1 * u1, p0s = 1.0 - u1 - p2s;
            int shrunk = 0;
            if ((c2 > 0 && p2s <= 1e-12) || (c0 > 0 && p0s <= 1e-12)) {
                double lam = 1.0;
                if (c2 > 0 && p2s < 1e-6 && pc[2] > p2s) lam = fmin(lam, fmax(0.0, (pc[2] - 1e-6) / (pc[2] - p2s)));
                if (c0 > 0 && p0s < 1e-6 && pc[0] > p0s) lam = fmin(lam, fmax(0.0, (pc[0] - 1e-6) / (pc[0] - p0s)));
                u1 = t_c + lam * (u1 - t_c);
                mu_s = mu_c + lam * (mu_s - mu_c);
                p2s = mu_s - v1 * u1; p0s = 1.0 - u1 - p2s;
                shrunk = 1;
            }
            if (!((c0 > 0 && p0s <= 1e-15) || (c1 > 0 && u1 <= 1e-15) || (c2 > 0 && p2s <= 1e-15))) {
                double lp_s = pt->lcoef + ((c0 > 0) ? (c0 * log(p0s)) : 0.0)
                            + (shrunk ? ((c1 > 0) ? (c1 * log(u1)) : 0.0) : cl1)
                            + ((c2 > 0) ? (c2 * log(p2s)) : 0.0);
                double r0 = (c0 > 0) ? ((double)c0 / p0s) : 0.0;
                double r2 = (c2 > 0) ? ((double)c2 / p2s) : 0.0;
                double t1 = ((c1 > 0) ? ((double)c1 / u1) : 0.0) - (1.0 - v1) * r0 - v1 * r2;
                double lp_tan = lp_s + fmax(t1 * (t_lo - u1), t1 * (t_hi - u1));
                if (vary_mu) { double tm = r2 - r0; lp_tan += fmax(tm * (mu_lo - mu_s), tm * (mu_hi - mu_s)); }
                if (lp_tan < g_hi) g_hi = lp_tan;
            }
            if (g_hi < SKIP_LP) { n_skip++; continue; }
        }

        double p0_val = (has_g0 && g0 > -700.0) ? exp(g0) : 0.0;
        double p_hi = exp(g_hi);
        double I_max = int_concave_cap_ub(g0, p0_val, alpha_tan, g_hi, p_hi);
        double I_min = 0.0;
        if (p0_val > 1e-18) {
            int k_zero = (is_zero[0] ? c0 : 0) + (is_zero[1] ? c1 : 0) + (is_zero[2] ? c2 : 0);
            double min_lr = 0.0;
            for (int r = 0; r < ncor; r++) {
                double lr = c0 * log_ratio[r][0] + c1 * log_ratio[r][1] + c2 * log_ratio[r][2];
                if (lr < min_lr) min_lr = lr;
            }
            I_min = p0_val * int_1mt_k_exp_lb(k_zero, -min_lr);
            if (I_min > I_max) I_min = I_max;
        }
        for (int r = 0; r < ncor; r++) {
            double dot = cd1[r] * pt->d1 + (vary_mu ? (cdmu[r] * pt->dmu) : 0.0);
            U[r] += (dot > 0.0) ? (I_max * dot) : (I_min * dot);
        }
    }
    double best = U[0];
    for (int r = 1; r < ncor; r++) if (U[r] > best) best = U[r];
    double max_step = fmax(-dlo1, dhi1) + (vary_mu ? fmax(-dlomu, dhimu) : 0.0);
    double fc_slack = (double)(n + 1) * PMF_TRUNC_EPS;
    return fc + fc_slack + (double)n * (best + (double)n_skip * SKIP_P * max_step);
}

static double eval_box_ub_fast_k3(
    Work *W, Strip1K3 *S1, double v1, double mu_lo, double mu_hi, double t_lo, double t_hi, double alpha,
    const int64_t *a, const int64_t *b,
    double *out_fm, double *out_tm, int *out_mf, int force_lmi
) {
    *out_mf = 0; *out_fm = -1.0; if (out_tm) *out_tm = 0.0;
    double ub1 = eval_box_ub1_k3_w(W, v1, mu_lo, mu_hi, t_lo, t_hi, a, b);
    if (!force_lmi && ub1 <= excl_threshold(alpha)) return ub1;

    double mu_m = 0.5 * (mu_lo + mu_hi);
    double t_m = 0.5 * (t_lo + t_hi);
    double p1m = p1_max_k3(v1, mu_m);
    if (t_m > p1m) {
        if (t_lo <= p1m) t_m = t_lo + 0.95 * (fmin(t_hi, p1m) - t_lo);
        else return ub1;
    }
    t_m = fmax(0.0, fmin(t_m, p1m));

    double L_eff = 0.5 * (mu_hi - mu_lo) + fmax(t_m - t_lo, t_hi - t_m);
    if (W->n >= 2 && W->n <= MAX_PASCAL_N && (force_lmi || (double)W->n * L_eff < 6.0)) {
        double fm = eval_prob_only_k3_w(W, v1, mu_m, t_m, a, b);
        *out_mf = 1; *out_fm = fm; if (out_tm) *out_tm = t_m;
        if (!force_lmi && fm > alpha) return ub1;
        if (!S1->built && !strip1_k3_build(S1, W->n, v1, a, b)) return NAN;
        double ub_lmi = eval_box_ub_lmi_k3_w(W, S1, v1, mu_lo, mu_hi, t_lo, t_hi, mu_m, t_m, fm);
        return force_lmi ? ub_lmi : ((ub_lmi < ub1) ? ub_lmi : ub1);
    }
    return ub1;
}

/* Public verification wrappers for k = 3 (force_lmi=1 directly tests LMI bound) */
double eval_prob_grad_k3_c(int n, double v1, double mu, double p1, const int64_t *a, const int64_t *b, double *g1, double *gmu) {
    if (n < 1 || n > MAX_PASCAL_N) return NAN;
    Work W;
    if (!work_init(&W, n)) return NAN;
    double r = eval_prob_grad_k3_w(&W, v1, mu, p1, a, b, g1, gmu);
    work_free(&W); return r;
}
double eval_box_ub_lmi_k3_c(int n, double v1, double mu_lo, double mu_hi, double t_lo, double t_hi, const int64_t *a, const int64_t *b, double *fm, int *mf) {
    if (n < 1 || n > MAX_PASCAL_N) return NAN;
    Work W;
    if (!work_init(&W, n)) return NAN;
    Strip1K3 S1 = {NULL, 0, {0}, 0};
    double tm_out = 0.0;
    double r = eval_box_ub_fast_k3(&W, &S1, v1, mu_lo, mu_hi, t_lo, t_hi, 0.0, a, b, fm, &tm_out, mf, 1);
    strip1_k3_free(&S1); work_free(&W); return r;
}

typedef struct { double ub, t0, t1; } Box1D;
DEFINE_MAX_HEAP(hpush1, hpop1, Box1D)

int certified_point_k3_c(
    int n, double v1, double mu, double alpha,
    const int64_t *a, const int64_t *b,
    double hint_p1, int max_nodes,
    double *out_best_p1, int *out_pe, int *out_ue
) {
    if (n < 1 || n > MAX_PASCAL_N || max_nodes < 0) return BG_STATUS_ERROR;
    Work W;
    if (!work_init(&W, n)) return BG_STATUS_ERROR;
    double p1m = p1_max_k3(v1, mu);
    int pe = 0, ue = 0;
    if (p1m <= 0.0) {
        double v = eval_prob_grad_k3_w(&W, v1, mu, 0.0, a, b, NULL, NULL);
        work_free(&W); *out_best_p1 = 0.0; *out_pe = 1; *out_ue = 0;
        if (!isfinite(v)) return BG_STATUS_UNRESOLVED;
        if (v > alpha) return BG_STATUS_WITNESS;
        return (v <= excl_threshold(alpha)) ? BG_STATUS_EXCLUDED : BG_STATUS_UNRESOLVED;
    }

    double probes[8]; int np = 0;
    if (hint_p1 >= 0.0 && hint_p1 <= p1m) probes[np++] = hint_p1;
    probes[np++] = 0.0; probes[np++] = p1m; probes[np++] = 0.5 * p1m;
    probes[np++] = 0.02 * p1m; probes[np++] = 0.1 * p1m; probes[np++] = 0.25 * p1m; probes[np++] = 0.75 * p1m;
    double best_v = -1.0, best_t = 0.0, best_g = 0.0;
    for (int i = 0; i < np; i++) {
        double g = 0.0;
        double val = eval_prob_grad_k3_w(&W, v1, mu, probes[i], a, b, &g, NULL);
        pe++;
        if (val > best_v) { best_v = val; best_t = probes[i]; best_g = g; }
        if (val > alpha) { work_free(&W); *out_best_p1 = probes[i]; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS; }
    }
    double cur_t = best_t, cur_g = best_g, step = 0.1 * p1m / sqrt((double)n);
    for (int it = 0; it < 4 && fabs(cur_g) > 1e-8; it++) {
        double nt = fmax(0.0, fmin(p1m, cur_t + ((cur_g > 0.0) ? step : -step)));
        if (fabs(nt - cur_t) < 1e-10) break;
        double ng = 0.0;
        double nv = eval_prob_grad_k3_w(&W, v1, mu, nt, a, b, &ng, NULL);
        pe++;
        if (nv > alpha) { work_free(&W); *out_best_p1 = nt; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS; }
        if (nv > best_v) { best_v = nv; best_t = nt; cur_t = nt; cur_g = ng; } else step *= 0.4;
    }

    int cap = max_nodes * 2 + 64;
    Box1D *heap = (Box1D *)malloc((size_t)cap * sizeof(Box1D));
    if (!heap) { work_free(&W); return BG_STATUS_ERROR; }
    Strip1K3 S1 = {NULL, 0, {0}, 0};
    double a_excl = excl_threshold(alpha);
    int hsz = 0, n_init = 16;
    int status = BG_STATUS_UNRESOLVED;
    for (int i = 0; i < n_init; i++) {
        double t0 = p1m * i / n_init, t1 = (i + 1 == n_init) ? p1m : (p1m * (i + 1) / n_init), fm, tm_a; int mf;
        double ub = eval_box_ub_fast_k3(&W, &S1, v1, mu, mu, t0, t1, alpha, a, b, &fm, &tm_a, &mf, 0); ue++;
        if (mf && fm > alpha) { best_t = tm_a; status = BG_STATUS_WITNESS; goto cleanup; }
        if (!isfinite(ub)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        if (ub > a_excl) {
            Box1D bx = {ub, t0, t1};
            if (!hpush1(heap, &hsz, cap, bx)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
    }

    int nodes = 0;
    while (hsz > 0) {
        if (nodes >= max_nodes) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        Box1D cur = hpop1(heap, &hsz);
        if (cur.ub <= a_excl) { status = BG_STATUS_EXCLUDED; goto cleanup; }
        if (cur.t1 - cur.t0 < 1e-11) { best_t = 0.5 * (cur.t0 + cur.t1); status = BG_STATUS_UNRESOLVED; goto cleanup; }
        double tm = 0.5 * (cur.t0 + cur.t1), fm1, fm2, ta1, ta2; int mf1, mf2;
        double u1 = eval_box_ub_fast_k3(&W, &S1, v1, mu, mu, cur.t0, tm, alpha, a, b, &fm1, &ta1, &mf1, 0); ue++;
        if (mf1 && fm1 > alpha) { best_t = ta1; status = BG_STATUS_WITNESS; goto cleanup; }
        if (!isfinite(u1)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        if (u1 > a_excl) {
            Box1D bx = {u1, cur.t0, tm};
            if (!hpush1(heap, &hsz, cap, bx)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
        double u2 = eval_box_ub_fast_k3(&W, &S1, v1, mu, mu, tm, cur.t1, alpha, a, b, &fm2, &ta2, &mf2, 0); ue++;
        if (mf2 && fm2 > alpha) { best_t = ta2; status = BG_STATUS_WITNESS; goto cleanup; }
        if (!isfinite(u2)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        if (u2 > a_excl) {
            Box1D bx = {u2, tm, cur.t1};
            if (!hpush1(heap, &hsz, cap, bx)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
        nodes++;
    }
    status = BG_STATUS_EXCLUDED;

cleanup:
    strip1_k3_free(&S1); free(heap); work_free(&W);
    *out_best_p1 = best_t; *out_pe = pe; *out_ue = ue;
    return status;
}

int certify_mubox_k3_c(
    int n, double v1, double mu_lo, double mu_hi, double alpha,
    const int64_t *a, const int64_t *b,
    double hint_p1, int max_nodes,
    double *out_hint_p1, int *out_pe, int *out_ue
) {
    if (n < 1 || n > MAX_PASCAL_N || max_nodes < 0) return BG_STATUS_ERROR;
    Work W;
    if (!work_init(&W, n)) return BG_STATUS_ERROR;
    int pe = 0, ue = 0;
    double mus[2] = {mu_hi, mu_lo};
    for (int m = 0; m < 2; m++) {
        double mt = mus[m], p1m = p1_max_k3(v1, mt);
        double probes[5]; int np = 0;
        if (hint_p1 >= 0.0 && hint_p1 <= p1m) probes[np++] = hint_p1;
        probes[np++] = 0.0; probes[np++] = p1m; probes[np++] = 0.5 * p1m; probes[np++] = 0.03 * p1m;
        for (int i = 0; i < np; i++) {
            double val = eval_prob_only_k3_w(&W, v1, mt, probes[i], a, b); pe++;
            if (val > alpha) { work_free(&W); *out_hint_p1 = probes[i]; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS; }
        }
    }
    double p1u = (mu_lo <= v1 && v1 <= mu_hi) ? 1.0 : fmax(p1_max_k3(v1, mu_lo), p1_max_k3(v1, mu_hi));
    int cap = max_nodes * 2 + 64;
    Box1D *heap = (Box1D *)malloc((size_t)cap * sizeof(Box1D));
    if (!heap) { work_free(&W); return BG_STATUS_ERROR; }
    Strip1K3 S1 = {NULL, 0, {0}, 0};
    double a_excl = excl_threshold(alpha);
    int hsz = 0, n_init = 16;
    int status = BG_STATUS_UNRESOLVED;
    double out_h = hint_p1;
    for (int i = 0; i < n_init; i++) {
        double t0 = p1u * i / n_init, t1 = (i + 1 == n_init) ? p1u : (p1u * (i + 1) / n_init), fm, tm_a; int mf;
        double ub = eval_box_ub_fast_k3(&W, &S1, v1, mu_lo, mu_hi, t0, t1, alpha, a, b, &fm, &tm_a, &mf, 0); ue++;
        if (mf && fm > alpha) { out_h = tm_a; status = BG_STATUS_WITNESS; goto cleanup; }
        if (!isfinite(ub)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        if (ub > a_excl) {
            Box1D bx = {ub, t0, t1};
            if (!hpush1(heap, &hsz, cap, bx)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
    }
    int nodes = 0;
    while (hsz > 0) {
        if (nodes >= max_nodes) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        Box1D cur = hpop1(heap, &hsz);
        if (cur.ub <= a_excl) { status = BG_STATUS_EXCLUDED; goto cleanup; }
        if (cur.t1 - cur.t0 < 1e-9) { out_h = 0.5 * (cur.t0 + cur.t1); status = BG_STATUS_UNRESOLVED; goto cleanup; }
        double tm = 0.5 * (cur.t0 + cur.t1), fm1, fm2, ta1, ta2; int mf1, mf2;
        double u1 = eval_box_ub_fast_k3(&W, &S1, v1, mu_lo, mu_hi, cur.t0, tm, alpha, a, b, &fm1, &ta1, &mf1, 0); ue++;
        if (mf1 && fm1 > alpha) { out_h = ta1; status = BG_STATUS_WITNESS; goto cleanup; }
        if (!isfinite(u1)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        if (u1 > a_excl) {
            Box1D bx = {u1, cur.t0, tm};
            if (!hpush1(heap, &hsz, cap, bx)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
        double u2 = eval_box_ub_fast_k3(&W, &S1, v1, mu_lo, mu_hi, tm, cur.t1, alpha, a, b, &fm2, &ta2, &mf2, 0); ue++;
        if (mf2 && fm2 > alpha) { out_h = ta2; status = BG_STATUS_WITNESS; goto cleanup; }
        if (!isfinite(u2)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        if (u2 > a_excl) {
            Box1D bx = {u2, tm, cur.t1};
            if (!hpush1(heap, &hsz, cap, bx)) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
        nodes++;
    }
    status = BG_STATUS_EXCLUDED;

cleanup:
    strip1_k3_free(&S1); free(heap); work_free(&W);
    *out_hint_p1 = out_h; *out_pe = pe; *out_ue = ue;
    return status;
}

/* ══════════════════════════════════════════════════════════════════════════════
 *  5. k = 4 ENGINE (PASCAL TABLES + LOG-CONCAVE INTEGRAL MVT)
 * ══════════════════════════════════════════════════════════════════════════════ */

static inline int feasible_k4_box(double v1, double v2, double mu_lo, double mu_hi, double x0, double y0) {
    return (mu_hi - v1*x0 - v2*y0 >= -1e-13) && ((1.0 - mu_lo) - (1.0 - v1)*x0 - (1.0 - v2)*y0 >= -1e-13);
}

static inline void k4_box_params(
    double v1, double v2, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1,
    double *p3_min, double *p3_max, double *r_min, double *r_max, double *q_min, double *q_max
) {
    *p3_min = fmax(0.0, fmin(1.0, mu_lo - v1*x1 - v2*y1));
    *p3_max = fmax(0.0, fmin(1.0, mu_hi - v1*x0 - v2*y0));
    if (*p3_min > *p3_max) { double t = *p3_min; *p3_min = *p3_max; *p3_max = t; }
    double dr_min = 1.0 - mu_lo + v1*x1 + v2*y0;
    *r_min = (y0 <= 0.0) ? 0.0 : ((dr_min <= 1e-15) ? 0.0 : fmin(1.0, y0 / dr_min));
    double dr_max = 1.0 - mu_hi + v1*x0 + v2*y1;
    *r_max = (y1 <= 0.0) ? 0.0 : ((dr_max <= y1 || dr_max <= 1e-15) ? 1.0 : fmin(1.0, y1 / dr_max));
    if (*r_min > *r_max) { double t = *r_min; *r_min = *r_max; *r_max = t; }
    double dq_min = 1.0 - mu_lo + v1*x0 - (1.0 - v2)*y0;
    *q_min = (x0 <= 0.0) ? 0.0 : ((dq_min <= 1e-15) ? 0.0 : fmin(1.0, x0 / dq_min));
    double dq_max = 1.0 - mu_hi + v1*x1 - (1.0 - v2)*y1;
    *q_max = (x1 <= 0.0) ? 0.0 : ((dq_max <= x1 || dq_max <= 1e-15) ? 1.0 : fmin(1.0, x1 / dq_max));
    if (*q_min > *q_max) { double t = *q_min; *q_min = *q_max; *q_max = t; }
}

static double eval_prob_grad_k4_w(
    Work *W, double v1, double v2, double mu, double p1, double p2,
    const int64_t *a, const int64_t *b,
    double *out_g1, double *out_g2, double *out_gmu
) {
    int n = W->n, nm1 = n - 1, s = W->stride;
    double p3 = fmax(0.0, fmin(1.0, mu - v1*p1 - v2*p2));
    double p0 = fmax(0.0, 1.0 - p1 - p2 - p3);
    double s012 = 1.0 - p3;
    double r = (p2 <= 0.0) ? 0.0 : ((s012 <= 0.0) ? 1.0 : fmin(1.0, p2 / s012));
    double s01 = s012 - p2;
    double q = (p1 <= 0.0) ? 0.0 : ((s01 <= 0.0) ? 1.0 : fmin(1.0, p1 / s01));

    double pmf3[MAX_PASCAL_N + 1]; int j3_lo, j3_hi;
    binom_pmf_1d_box(nm1, p3, p3, pmf3, &j3_lo, &j3_hi);
    pascal_box_pmf_table(nm1, s, r, r, W->pmf_r2, W->tmp, W->jl2, W->jh2);
    pascal_sf_cdf_tables(nm1, s, q, W->sf_q, W->cdf_q);

    double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
    for (int c3 = j3_lo; c3 <= j3_hi; c3++) {
        double w3 = pmf3[c3];
        int rem3 = nm1 - c3;
        const double *r2 = W->pmf_r2 + rem3 * s;
        int j2_lo = W->jl2[rem3], j2_hi = W->jh2[rem3];
        const int64_t *ar0 = a + c3 * s,       *br0 = b + c3 * s;
        const int64_t *ar3 = a + (c3 + 1) * s, *br3 = b + (c3 + 1) * s;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int c2 = j2_lo; c2 <= j2_hi; c2++) {
            double w2 = r2[c2];
            int rem = rem3 - c2;
            int a0 = (int)ar0[c2],     b0 = (int)br0[c2];
            int a2 = (int)ar0[c2 + 1], b2 = (int)br0[c2 + 1];
            int a3 = (int)ar3[c2],     b3 = (int)br3[c2];
            s0 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, a0, b0);
            s1 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, a0 - 1, b0 - 1);
            s2 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, a2, b2);
            s3 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, a3, b3);
        }
        g0 += w3 * s0; g1 += w3 * s1; g2 += w3 * s2; g3 += w3 * s3;
    }
    if (out_g1)  *out_g1  = (double)n * (g1 - v1*g3 - (1.0 - v1)*g0);
    if (out_g2)  *out_g2  = (double)n * (g2 - v2*g3 - (1.0 - v2)*g0);
    if (out_gmu) *out_gmu = (double)n * (g3 - g0);
    return p0*g0 + p1*g1 + p2*g2 + p3*g3;
}

/* Nested unimodal-binomial box bound UB_1 for k = 4 with explicit tail-truncation slack. */
static double eval_box_ub1_k4_w(
    Work *W, double v1, double v2, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1,
    const int64_t *a, const int64_t *b
) {
    if (!feasible_k4_box(v1, v2, mu_lo, mu_hi, x0, y0)) return 0.0;
    int n = W->n, s = W->stride;
    double p3_min, p3_max, r_min, r_max, q_min, q_max;
    k4_box_params(v1, v2, mu_lo, mu_hi, x0, x1, y0, y1, &p3_min, &p3_max, &r_min, &r_max, &q_min, &q_max);

    double pmf3[MAX_PASCAL_N + 1]; int j3_lo, j3_hi;
    binom_pmf_1d_box(n, p3_min, p3_max, pmf3, &j3_lo, &j3_hi);
    pascal_box_pmf_table(n, s, r_min, r_max, W->pmf_r2, W->tmp, W->jl2, W->jh2);
    pascal_sf_table(n, s, q_max, W->sf_q);
    pascal_cdf_table(n, s, q_min, W->cdf_q);

    double total = 0.0;
    for (int c3 = j3_lo; c3 <= j3_hi; c3++) {
        int rem3 = n - c3;
        const double *r2 = W->pmf_r2 + rem3 * s;
        int j2_lo = W->jl2[rem3], j2_hi = W->jh2[rem3];
        const int64_t *ar = a + c3 * s, *br = b + c3 * s;
        double sub = 0.0;
        for (int c2 = j2_lo; c2 <= j2_hi; c2++) {
            sub += r2[c2] * tbl_cond(W->sf_q, W->cdf_q, s, rem3 - c2, (int)ar[c2], (int)br[c2]);
        }
        int omitted2 = (j2_lo <= j2_hi) ? (j2_lo + (rem3 - j2_hi)) : (rem3 + 1);
        sub += (double)omitted2 * PMF_TRUNC_EPS;
        total += pmf3[c3] * sub;
    }
    int omitted3 = (j3_lo <= j3_hi) ? (j3_lo + (n - j3_hi)) : (n + 1);
    total += (double)omitted3 * (double)(n + 1) * PMF_TRUNC_EPS;
    return total;
}

static double eval_prob_only_k4_w(
    Work *W, double v1, double v2, double mu, double p1, double p2,
    const int64_t *a, const int64_t *b
) {
    int n = W->n, s = W->stride;
    double p3 = fmax(0.0, fmin(1.0, mu - v1*p1 - v2*p2));
    double s012 = 1.0 - p3;
    double r = (p2 <= 0.0) ? 0.0 : ((s012 <= 0.0) ? 1.0 : fmin(1.0, p2 / s012));
    double s01 = s012 - p2;
    double q = (p1 <= 0.0) ? 0.0 : ((s01 <= 0.0) ? 1.0 : fmin(1.0, p1 / s01));

    double pmf3[MAX_PASCAL_N + 1]; int j3_lo, j3_hi;
    binom_pmf_1d_box(n, p3, p3, pmf3, &j3_lo, &j3_hi);
    pascal_box_pmf_table(n, s, r, r, W->pmf_r2, W->tmp, W->jl2, W->jh2);
    pascal_sf_cdf_tables(n, s, q, W->sf_q, W->cdf_q);

    double total = 0.0;
    for (int c3 = j3_lo; c3 <= j3_hi; c3++) {
        int rem3 = n - c3;
        const double *r2 = W->pmf_r2 + rem3 * s;
        int j2_lo = W->jl2[rem3], j2_hi = W->jh2[rem3];
        const int64_t *ar = a + c3 * s, *br = b + c3 * s;
        double sub = 0.0;
        for (int c2 = j2_lo; c2 <= j2_hi; c2++) {
            sub += r2[c2] * tbl_cond(W->sf_q, W->cdf_q, s, rem3 - c2, (int)ar[c2], (int)br[c2]);
        }
        total += pmf3[c3] * sub;
    }
    return total;
}

/* Precomputed 1-step boundary strip for k = 4 (n - 1 samples) */
typedef struct {
    int16_t c0, c1, c2, c3;
    double coef, lcoef, lp_pk, d1, d2, dmu;
} S1K4Pt;

typedef struct {
    S1K4Pt *pts;
    int len;
    int c3_start[MAX_PASCAL_N + 2];
    int built;
} Strip1K4;

static int strip1_k4_build(Strip1K4 *S, int n, double v1, double v2, const int64_t *a, const int64_t *b) {
    ensure_peak_table();
    S->pts = NULL; S->len = 0; S->built = 1;
    if (n < 2 || n > MAX_PASCAL_N) return n == 1;
    int nm1 = n - 1, s = n + 1, PS = MAX_PASCAL_N + 1;
    int cap = n * n + 64;
    S->pts = malloc((size_t)cap * sizeof(*S->pts));
    if (!S->pts) return 0;
    for (int c3 = 0; c3 <= nm1; c3++) {
        S->c3_start[c3] = S->len;
        int rem3 = nm1 - c3;
        const int64_t *ar0 = a + c3 * s,       *br0 = b + c3 * s;
        const int64_t *ar3 = a + (c3 + 1) * s, *br3 = b + (c3 + 1) * s;
        for (int c2 = 0; c2 <= rem3; c2++) {
            int rem = rem3 - c2;
            int a0 = (int)ar0[c2],     b0 = (int)br0[c2];
            int a1 = a0 - 1,           b1 = b0 - 1;
            int a2 = (int)ar0[c2 + 1], b2 = (int)br0[c2 + 1];
            int a3 = (int)ar3[c2],     b3 = (int)br3[c2];
            int amin = a0; if (a1 < amin) amin = a1; if (a2 < amin) amin = a2; if (a3 < amin) amin = a3;
            int amax = a0; if (a1 > amax) amax = a1; if (a2 > amax) amax = a2; if (a3 > amax) amax = a3;
            int bmin = b0; if (b1 < bmin) bmin = b1; if (b2 < bmin) bmin = b2; if (b3 < bmin) bmin = b3;
            int bmax = b0; if (b1 > bmax) bmax = b1; if (b2 > bmax) bmax = b2; if (b3 > bmax) bmax = b3;
            int r_lo[2], r_hi[2], nr = 0;
            int sl1 = (amin < 0) ? 0 : amin, sh1 = (amax - 1 > rem) ? rem : (amax - 1);
            if (sl1 <= sh1) { r_lo[nr] = sl1; r_hi[nr] = sh1; nr++; }
            int sl2 = (bmin + 1 < 0) ? 0 : (bmin + 1), sh2 = (bmax > rem) ? rem : bmax;
            if (sl2 <= sh2) {
                if (nr == 1 && sl2 <= r_hi[0] + 1 && sh2 >= r_lo[0] - 1) {
                    if (sl2 < r_lo[0]) r_lo[0] = sl2;
                    if (sh2 > r_hi[0]) r_hi[0] = sh2;
                } else { r_lo[nr] = sl2; r_hi[nr] = sh2; nr++; }
            }
            for (int ri = 0; ri < nr; ri++) {
                for (int c1 = r_lo[ri]; c1 <= r_hi[ri]; c1++) {
                    int c0 = rem - c1;
                    double I0 = (c1 >= a0 || c1 <= b0) ? 1.0 : 0.0;
                    double I1 = (c1 >= a1 || c1 <= b1) ? 1.0 : 0.0;
                    double I2 = (c1 >= a2 || c1 <= b2) ? 1.0 : 0.0;
                    double I3 = (c1 >= a3 || c1 <= b3) ? 1.0 : 0.0;
                    double d1 = I1 - (1.0 - v1) * I0 - v1 * I3;
                    double d2 = I2 - (1.0 - v2) * I0 - v2 * I3;
                    double dmu = I3 - I0;
                    if (d1 == 0.0 && d2 == 0.0 && dmu == 0.0) continue;
                    if (S->len >= cap) {
                        cap *= 2;
                        void *grown = realloc(S->pts, (size_t)cap * sizeof(*S->pts));
                        if (!grown) return 0;
                        S->pts = grown;
                    }
                    double lcoef = G_LFACT[nm1] - G_LFACT[c0] - G_LFACT[c1] - G_LFACT[c2] - G_LFACT[c3];
                    double coef = (nm1 <= 100) ? exp(lcoef) : 0.0;
                    double lp_pk = lcoef + G_CLOGC[nm1 * PS + c0] + G_CLOGC[nm1 * PS + c1]
                                 + G_CLOGC[nm1 * PS + c2] + G_CLOGC[nm1 * PS + c3];
                    S1K4Pt pt = { (int16_t)c0, (int16_t)c1, (int16_t)c2, (int16_t)c3, coef, lcoef, lp_pk, d1, d2, dmu };
                    S->pts[S->len++] = pt;
                }
            }
        }
    }
    S->c3_start[nm1 + 1] = S->len;
    return 1;
}

static void strip1_k4_free(Strip1K4 *S) { if (S->pts) free(S->pts); S->pts = NULL; S->len = 0; S->built = 0; }

/* Log-Concave Integral MVT (LMI) upper bound + [G_lo, G_hi] for k = 4 */
static double eval_box_ub_lmi_k4_w(
    Work *W, const Strip1K4 *S, double v1, double v2, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1,
    double mu_c, double xc, double yc, double fc, double alpha,
    double *out_glo, double *out_ghi
) {
    int n = W->n, nm1 = n - 1, PS = MAX_PASCAL_N + 1;
    double dm = (double)nm1;
    int vary_mu = (mu_hi > mu_lo);
    int use_pow = (nm1 <= 100);

    double pc[4];
    pc[1] = xc; pc[2] = yc;
    pc[3] = fmax(0.0, fmin(1.0, mu_c - v1 * xc - v2 * yc));
    pc[0] = fmax(0.0, 1.0 - pc[1] - pc[2] - pc[3]);

    double pow_pc[4][101];
    if (use_pow) {
        for (int j = 0; j < 4; j++) {
            pow_pc[j][0] = 1.0;
            double pj = pc[j];
            for (int c = 1; c <= nm1; c++) pow_pc[j][c] = pow_pc[j][c - 1] * pj;
        }
    }

    int ncor = vary_mu ? 8 : 4;
    double cp[8][4], cd1[8], cd2[8], cdmu[8];
    double p_min_b[4] = {1.0, 1.0, 1.0, 1.0}, p_max_b[4] = {0.0, 0.0, 0.0, 0.0};
    for (int r = 0; r < ncor; r++) {
        double xu = (r & 1) ? x1 : x0;
        double yu = (r & 2) ? y1 : y0;
        double mu = (vary_mu && (r & 4)) ? mu_hi : mu_lo;
        double p3 = mu - v1 * xu - v2 * yu;
        double p0 = 1.0 - xu - yu - p3;
        cp[r][0] = p0; cp[r][1] = xu; cp[r][2] = yu; cp[r][3] = p3;
        cd1[r] = xu - xc; cd2[r] = yu - yc; cdmu[r] = mu - mu_c;
        for (int j = 0; j < 4; j++) {
            double cl = fmax(0.0, fmin(1.0, cp[r][j]));
            if (cp[r][j] < p_min_b[j]) p_min_b[j] = cp[r][j];
            if (cl > p_max_b[j]) p_max_b[j] = cl;
        }
    }
    int is_zero[4];
    double log_pc[4], inv_pc[4], log_pmax[4], log_ratio[8][4];
    for (int j = 0; j < 4; j++) {
        is_zero[j] = (p_min_b[j] <= 1e-14 || pc[j] <= 1e-14);
        log_pc[j] = (pc[j] > 1e-15) ? log(pc[j]) : -1e9;
        inv_pc[j] = (pc[j] > 1e-15) ? (1.0 / pc[j]) : 0.0;
        log_pmax[j] = (p_max_b[j] > 1e-300) ? log(p_max_b[j]) : -1e9;
        for (int r = 0; r < ncor; r++) {
            log_ratio[r][j] = (!is_zero[j]) ? log(cp[r][j] / pc[j]) : 0.0;
        }
    }
    double log_x0 = (x0 > 1e-300) ? log(x0) : -1e9, log_x1 = (x1 > 1e-300) ? log(x1) : -1e9;
    double log_y0 = (y0 > 1e-300) ? log(y0) : -1e9, log_y1 = (y1 > 1e-300) ? log(y1) : -1e9;
    double dlo1 = x0 - xc, dhi1 = x1 - xc, dlo2 = y0 - yc, dhi2 = y1 - yc;
    double dlomu = mu_lo - mu_c, dhimu = mu_hi - mu_c;
    double max_step = fmax(-dlo1, dhi1) + fmax(-dlo2, dhi2) + (vary_mu ? fmax(-dlomu, dhimu) : 0.0);

    double skip_p = 7.0e-13;
    double a_excl = excl_threshold(alpha);
    if (a_excl > fc + 1e-5) {
        double target_err = fmin(5e-4, fmax(1e-8, 0.015 * (a_excl - fc)));
        double denom = (double)n * (double)(S->len + 1) * fmax(1e-5, max_step);
        skip_p = fmin(1e-6, fmax(7.0e-13, target_err / denom));
    }
    double skip_lp = log(skip_p);

    double pmf3_tmp[MAX_PASCAL_N + 1]; int j3_lo, j3_hi;
    binom_pmf_1d_box(nm1, fmax(0.0, p_min_b[3]), p_max_b[3], pmf3_tmp, &j3_lo, &j3_hi);
    if (j3_lo > 0) j3_lo--;
    if (j3_hi < nm1) j3_hi++;
    int idx_start = S->c3_start[j3_lo], idx_end = S->c3_start[j3_hi + 1];

    double U[8] = {0,0,0,0,0,0,0,0};
    double glo0 = 0.0, ghi0 = 0.0, glo1 = 0.0, ghi1 = 0.0;
    int want_g = (!vary_mu && out_glo && out_ghi);
    int n_skip = S->len - (idx_end - idx_start);

    for (int idx = idx_start; idx < idx_end; idx++) {
        const S1K4Pt *pt = &S->pts[idx];
        int c0 = pt->c0, c1 = pt->c1, c2 = pt->c2, c3 = pt->c3;
        if ((c1 > 0 && x1 <= 0.0) || (c2 > 0 && y1 <= 0.0) || (c3 > 0 && p_max_b[3] <= 0.0) || (c0 > 0 && p_max_b[0] <= 0.0)) continue;

        double p0_val = 0.0, alpha_tan = 1e9, p_hi, I_max;
        int has_g0 = !((c0 > 0 && pc[0] <= 1e-15) || (c1 > 0 && pc[1] <= 1e-15) || (c2 > 0 && pc[2] <= 1e-15) || (c3 > 0 && pc[3] <= 1e-15));
        int fast_ok = 0;

        if (has_g0) {
            double r0 = c0 * inv_pc[0], r3 = c3 * inv_pc[3];
            double s1 = c1 * inv_pc[1] - (1.0 - v1) * r0 - v1 * r3;
            double s2 = c2 * inv_pc[2] - (1.0 - v2) * r0 - v2 * r3;
            alpha_tan = fmax(s1 * dlo1, s1 * dhi1) + fmax(s2 * dlo2, s2 * dhi2);
            if (vary_mu) { double sm = r3 - r0; alpha_tan += fmax(sm * dlomu, sm * dhimu); }

            if (use_pow && alpha_tan <= 0.5 && alpha_tan >= -0.5) {
                p0_val = pt->coef * pow_pc[0][c0] * pow_pc[1][c1] * pow_pc[2][c2] * pow_pc[3][c3];
                if (p0_val * 1.65 < skip_p) { n_skip++; continue; }
                p_hi = p0_val * poly_exp_ub(alpha_tan);
                I_max = p0_val * poly_imax_ub(alpha_tan);
                if (I_max > p_hi) I_max = p_hi;
                fast_ok = 1;
            }
        }

        if (!fast_ok) {
            double lp_bm = pt->lcoef + c0 * log_pmax[0] + c1 * log_pmax[1] + c2 * log_pmax[2] + c3 * log_pmax[3];
            if (lp_bm < skip_lp) { n_skip++; continue; }
            double g_hi = (pt->lp_pk < lp_bm) ? pt->lp_pk : lp_bm;
            double g0 = -1e9;
            int used_t0 = 0;
            if (has_g0) {
                g0 = pt->lcoef + c0 * log_pc[0] + c1 * log_pc[1] + c2 * log_pc[2] + c3 * log_pc[3];
                double lp_t0 = g0 + alpha_tan;
                if (lp_t0 < g_hi) { g_hi = lp_t0; used_t0 = 1; }
                if (g_hi < skip_lp) { n_skip++; continue; }
            }
            if (!has_g0 || alpha_tan > 0.35) {
                double u1 = (double)c1 / dm, u2 = (double)c2 / dm, cl1, cl2;
                if (u1 <= x0) { u1 = x0; cl1 = (c1 > 0) ? (c1 * log_x0) : 0.0; }
                else if (u1 >= x1) { u1 = x1; cl1 = (c1 > 0) ? (c1 * log_x1) : 0.0; }
                else { cl1 = G_CLOGC[nm1 * PS + c1]; }
                if (u2 <= y0) { u2 = y0; cl2 = (c2 > 0) ? (c2 * log_y0) : 0.0; }
                else if (u2 >= y1) { u2 = y1; cl2 = (c2 > 0) ? (c2 * log_y1) : 0.0; }
                else { cl2 = G_CLOGC[nm1 * PS + c2]; }

                double mu_s = mu_c;
                if (vary_mu && c0 + c3 > 0) {
                    mu_s = fmin(mu_hi, fmax(mu_lo, v1 * u1 + v2 * u2 + (1.0 - u1 - u2) * (double)c3 / (double)(c0 + c3)));
                }
                double p3s = mu_s - v1 * u1 - v2 * u2, p0s = 1.0 - u1 - u2 - p3s;
                int shrunk = 0;
                if ((c3 > 0 && p3s <= 1e-12) || (c0 > 0 && p0s <= 1e-12)) {
                    double lam = 1.0;
                    if (c3 > 0 && p3s < 1e-6 && pc[3] > p3s) lam = fmin(lam, fmax(0.0, (pc[3] - 1e-6) / (pc[3] - p3s)));
                    if (c0 > 0 && p0s < 1e-6 && pc[0] > p0s) lam = fmin(lam, fmax(0.0, (pc[0] - 1e-6) / (pc[0] - p0s)));
                    u1 = xc + lam * (u1 - xc); u2 = yc + lam * (u2 - yc); mu_s = mu_c + lam * (mu_s - mu_c);
                    p3s = mu_s - v1 * u1 - v2 * u2; p0s = 1.0 - u1 - u2 - p3s;
                    shrunk = 1;
                }
                if (!((c0 > 0 && p0s <= 1e-15) || (c1 > 0 && u1 <= 1e-15) || (c2 > 0 && u2 <= 1e-15) || (c3 > 0 && p3s <= 1e-15))) {
                    double lp_s = pt->lcoef + ((c0 > 0) ? (c0 * log(p0s)) : 0.0)
                                + (shrunk ? (((c1 > 0) ? (c1 * log(u1)) : 0.0) + ((c2 > 0) ? (c2 * log(u2)) : 0.0)) : (cl1 + cl2))
                                + ((c3 > 0) ? (c3 * log(p3s)) : 0.0);
                    double r0 = (c0 > 0) ? ((double)c0 / p0s) : 0.0;
                    double r3 = (c3 > 0) ? ((double)c3 / p3s) : 0.0;
                    double t1 = ((c1 > 0) ? ((double)c1 / u1) : 0.0) - (1.0 - v1) * r0 - v1 * r3;
                    double t2 = ((c2 > 0) ? ((double)c2 / u2) : 0.0) - (1.0 - v2) * r0 - v2 * r3;
                    double lp_tan = lp_s + fmax(t1 * (x0 - u1), t1 * (x1 - u1)) + fmax(t2 * (y0 - u2), t2 * (y1 - u2));
                    if (vary_mu) { double tm = r3 - r0; lp_tan += fmax(tm * (mu_lo - mu_s), tm * (mu_hi - mu_s)); }
                    if (lp_tan < g_hi) { g_hi = lp_tan; used_t0 = 0; }
                }
                if (g_hi < skip_lp) { n_skip++; continue; }
            }
            p0_val = has_g0 ? (use_pow ? (pt->coef * pow_pc[0][c0] * pow_pc[1][c1] * pow_pc[2][c2] * pow_pc[3][c3])
                                       : ((g0 > -700.0) ? exp(g0) : 0.0)) : 0.0;
            if (used_t0 && p0_val > 0.0 && fabs(alpha_tan) < 50.0) {
                double em1 = expm1(alpha_tan);
                p_hi = p0_val * (1.0 + em1);
                I_max = (fabs(alpha_tan) < 1e-6) ? (p0_val * (1.0 + 0.5 * alpha_tan + 0.2 * alpha_tan * alpha_tan))
                                                 : (p0_val * (em1 / alpha_tan));
                if (I_max > p_hi) I_max = p_hi;
            } else {
                p_hi = exp(g_hi);
                I_max = int_concave_cap_ub(g0, p0_val, alpha_tan, g_hi, p_hi);
            }
        }

        double I_min = 0.0, p_min_pt = 0.0;
        if (p0_val > 1e-18) {
            int k_zero = (is_zero[0] ? c0 : 0) + (is_zero[1] ? c1 : 0) + (is_zero[2] ? c2 : 0) + (is_zero[3] ? c3 : 0);
            double min_lr = 0.0;
            if (!vary_mu) {
                for (int r = 0; r < 4; r++) {
                    double lr = c0 * log_ratio[r][0] + c1 * log_ratio[r][1] + c2 * log_ratio[r][2] + c3 * log_ratio[r][3];
                    if (lr < min_lr) min_lr = lr;
                }
            } else {
                for (int r = 0; r < 8; r++) {
                    double lr = c0 * log_ratio[r][0] + c1 * log_ratio[r][1] + c2 * log_ratio[r][2] + c3 * log_ratio[r][3];
                    if (lr < min_lr) min_lr = lr;
                }
            }
            double beta = -min_lr;
            if (k_zero == 0) {
                if (beta <= 0.6) {
                    I_min = p0_val * poly_imin_lb(beta);
                    if (want_g) {
                        double lb_e = poly_exp_neg_lb(beta);
                        p_min_pt = (lb_e > 0.0) ? (p0_val * lb_e) : 0.0;
                    }
                } else {
                    double em1 = expm1(-beta);
                    I_min = p0_val * (-em1 / beta);
                    if (want_g) p_min_pt = p0_val * (1.0 + em1);
                }
                if (want_g && p_min_pt > p_hi) p_min_pt = p_hi;
            } else {
                I_min = p0_val * int_1mt_k_exp_lb(k_zero, beta);
            }
            if (I_min > I_max) I_min = I_max;
            if (I_min < 0.0) I_min = 0.0;
        }
        double d1 = pt->d1, d2 = pt->d2, dm_ = pt->dmu;
        if (!vary_mu) {
            for (int r = 0; r < 4; r++) {
                double dot = cd1[r] * d1 + cd2[r] * d2;
                U[r] += (dot > 0.0) ? (I_max * dot) : (I_min * dot);
            }
            if (want_g) {
                if (d1 > 0.0) { ghi0 += p_hi * d1; glo0 += p_min_pt * d1; }
                else if (d1 < 0.0) { ghi0 += p_min_pt * d1; glo0 += p_hi * d1; }
                if (d2 > 0.0) { ghi1 += p_hi * d2; glo1 += p_min_pt * d2; }
                else if (d2 < 0.0) { ghi1 += p_min_pt * d2; glo1 += p_hi * d2; }
            }
        } else {
            for (int r = 0; r < 8; r++) {
                double dot = cd1[r] * d1 + cd2[r] * d2 + cdmu[r] * dm_;
                U[r] += (dot > 0.0) ? (I_max * dot) : (I_min * dot);
            }
        }
    }
    double skip_g = (double)n * (double)n_skip * skip_p;
    if (want_g) {
        out_glo[0] = (double)n * glo0 - skip_g; out_ghi[0] = (double)n * ghi0 + skip_g;
        out_glo[1] = (double)n * glo1 - skip_g; out_ghi[1] = (double)n * ghi1 + skip_g;
    }
    double best = U[0];
    for (int r = 1; r < ncor; r++) if (U[r] > best) best = U[r];
    double fc_slack = 2.0 * (double)(n + 1) * PMF_TRUNC_EPS;
    return fc + fc_slack + (double)n * best + skip_g * max_step;
}

static double eval_box_ub_fast_k4(
    Work *W, Strip1K4 *S1, double v1, double v2, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1, double alpha,
    const int64_t *a, const int64_t *b,
    double *out_f, double *out_ax, double *out_ay,
    double *out_glo, double *out_ghi, int *out_has_g, int *out_has_a, int force_lmi
) {
    *out_has_a = 0; *out_has_g = 0; *out_f = -1.0;
    if (!feasible_k4_box(v1, v2, mu_lo, mu_hi, x0, y0)) return 0.0;

    double ub1 = eval_box_ub1_k4_w(W, v1, v2, mu_lo, mu_hi, x0, x1, y0, y1, a, b);
    if (!force_lmi && ub1 <= excl_threshold(alpha)) return ub1;

    double mu_m = 0.5 * (mu_lo + mu_hi);
    double xm = 0.5 * (x0 + x1), ym = 0.5 * (y0 + y1);
    double p3_b = mu_m - v1*x0 - v2*y0, p0_b = (1.0 - mu_m) - (1.0 - v1)*x0 - (1.0 - v2)*y0;
    if (p3_b < 0.0 || p0_b < 0.0) {
        if (mu_hi - v1*x0 - v2*y0 >= 0.0 && (1.0 - mu_hi) - (1.0-v1)*x0 - (1.0-v2)*y0 >= 0.0) mu_m = mu_hi;
        else if (mu_lo - v1*x0 - v2*y0 >= 0.0 && (1.0 - mu_lo) - (1.0-v1)*x0 - (1.0-v2)*y0 >= 0.0) mu_m = mu_lo;
        else return ub1;
        p3_b = mu_m - v1*x0 - v2*y0; p0_b = (1.0 - mu_m) - (1.0 - v1)*x0 - (1.0 - v2)*y0;
    }
    double dp3 = v1*(xm - x0) + v2*(ym - y0), dp0 = (1.0 - v1)*(xm - x0) + (1.0 - v2)*(ym - y0);
    double lam = 1.0;
    if (dp3 > 0.0 && p3_b < dp3) lam = fmin(lam, fmax(0.0, p3_b / dp3));
    if (dp0 > 0.0 && p0_b < dp0) lam = fmin(lam, fmax(0.0, p0_b / dp0));
    if (lam < 1.0 && p3_b > 1e-12 && p0_b > 1e-12) lam *= 0.95;
    double xc = x0 + lam*(xm - x0), yc = y0 + lam*(ym - y0);

    double L = fmax(xc - x0, x1 - xc) + fmax(yc - y0, y1 - yc) + fmax(mu_m - mu_lo, mu_hi - mu_m);
    if (W->n >= 2 && W->n <= MAX_PASCAL_N && (force_lmi || ((double)W->n * L < 4.5 && ub1 < 0.85))) {
        double fc = eval_prob_only_k4_w(W, v1, v2, mu_m, xc, yc, a, b);
        *out_has_a = 1; *out_ax = xc; *out_ay = yc; *out_f = fc;
        if (!force_lmi && fc > alpha) return ub1;
        if (!S1->built && !strip1_k4_build(S1, W->n, v1, v2, a, b)) return NAN;
        double ub_lmi = eval_box_ub_lmi_k4_w(W, S1, v1, v2, mu_lo, mu_hi, x0, x1, y0, y1,
                                             mu_m, xc, yc, fc, force_lmi ? 0.0 : alpha, out_glo, out_ghi);
        *out_has_g = (mu_lo == mu_hi && out_glo && out_ghi);
        return force_lmi ? ub_lmi : ((ub_lmi < ub1) ? ub_lmi : ub1);
    }
    return ub1;
}

/* Public verification wrappers for k = 4 (force_lmi=1 directly tests LMI bound & full grad intervals) */
double eval_prob_grad_k4_c(int n, double v1, double v2, double mu, double p1, double p2, const int64_t *a, const int64_t *b, double *g1, double *g2, double *gmu) {
    if (n < 1 || n > MAX_PASCAL_N) return NAN;
    Work W;
    if (!work_init(&W, n)) return NAN;
    double r = eval_prob_grad_k4_w(&W, v1, v2, mu, p1, p2, a, b, g1, g2, gmu);
    work_free(&W); return r;
}
double eval_box_ub_lmi_k4_c(
    int n, double v1, double v2, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1,
    const int64_t *a, const int64_t *b,
    double *f, double *ax, double *ay, double *out_glo, double *out_ghi, int *out_has_g, int *ha
) {
    if (n < 1 || n > MAX_PASCAL_N) return NAN;
    Work W;
    if (!work_init(&W, n)) return NAN;
    Strip1K4 S1 = {NULL, 0, {0}, 0};
    double glo[2] = {0.0, 0.0}, ghi[2] = {0.0, 0.0}; int hg = 0;
    double r = eval_box_ub_fast_k4(&W, &S1, v1, v2, mu_lo, mu_hi, x0, x1, y0, y1, 0.0, a, b, f, ax, ay, glo, ghi, &hg, ha, 1);
    if (out_glo) { out_glo[0] = glo[0]; out_glo[1] = glo[1]; }
    if (out_ghi) { out_ghi[0] = ghi[0]; out_ghi[1] = ghi[1]; }
    if (out_has_g) *out_has_g = hg;
    strip1_k4_free(&S1); work_free(&W); return r;
}

typedef struct { double ub, x0, x1, y0, y1; } Box2D;
DEFINE_MAX_HEAP(hpush2, hpop2, Box2D)

static inline int push_k4_box(
    Work *W, Strip1K4 *S1, Box2D *heap, int *hsz, int cap,
    double v1, double v2, double mu_lo, double mu_hi, double alpha,
    double x0, double x1, double y0, double y1,
    const int64_t *a, const int64_t *b,
    double *best_v, double *bp1, double *bp2, int *ue
) {
    if (!feasible_k4_box(v1, v2, mu_lo, mu_hi, x0, y0)) return BG_PUSH_PRUNED;
    double fc, ax, ay, glo[2], ghi[2]; int has_a, has_g;
    double ub = eval_box_ub_fast_k4(W, S1, v1, v2, mu_lo, mu_hi, x0, x1, y0, y1, alpha, a, b,
                                    &fc, &ax, &ay, glo, ghi, &has_g, &has_a, 0);
    (*ue)++;
    if (has_a && fc > *best_v) { *best_v = fc; *bp1 = ax; *bp2 = ay; }
    double a_excl = excl_threshold(alpha);
    if (has_a && fc > alpha) return BG_PUSH_WITNESS;
    if (!isfinite(ub)) return BG_PUSH_UNRESOLVED;
    if (ub <= a_excl) return BG_PUSH_PRUNED;

    if (has_g && mu_lo == mu_hi) {
        int full_feas = (mu_lo - v1*x1 - v2*y1 >= 0.0) && ((1.0 - mu_lo) - (1.0 - v1)*x1 - (1.0 - v2)*y1 >= 0.0);
        int col = 0;
        if (x1 > x0) { if (ghi[0] < -1e-12) { x1 = x0; col = 1; } else if (full_feas && glo[0] > 1e-12) { x0 = x1; col = 1; } }
        if (y1 > y0) { if (ghi[1] < -1e-12) { y1 = y0; col = 1; } else if (full_feas && glo[1] > 1e-12) { y0 = y1; col = 1; } }
        if (col) {
            ub = eval_box_ub_fast_k4(W, S1, v1, v2, mu_lo, mu_hi, x0, x1, y0, y1, alpha, a, b,
                                     &fc, &ax, &ay, glo, ghi, &has_g, &has_a, 0);
            (*ue)++;
            if (has_a && fc > *best_v) { *best_v = fc; *bp1 = ax; *bp2 = ay; }
            if (has_a && fc > alpha) return BG_PUSH_WITNESS;
            if (!isfinite(ub)) return BG_PUSH_UNRESOLVED;
            if (ub <= a_excl) return BG_PUSH_PRUNED;
        }
    }
    Box2D bx = {ub, x0, x1, y0, y1};
    if (!hpush2(heap, hsz, cap, bx)) return BG_PUSH_UNRESOLVED;
    return BG_PUSH_QUEUED;
}

/* Probe feasible seeds + 5 steps of projected gradient ascent at fixed mu; returns 1 if witness > alpha found. */
static int warmstart_k4_w(
    Work *W, double v1, double v2, double mu, double alpha,
    const int64_t *a, const int64_t *b,
    const double *wp1, const double *wp2, int nw,
    double *best_v_out, double *bp1, double *bp2, int *pe
) {
    double best_v = -1.0, lx = 0.0, ly = 0.0, lg1 = 0.0, lg2 = 0.0;
    for (int i = 0; i < nw; i++) {
        double p1 = wp1[i], p2 = wp2[i];
        double p3 = mu - v1*p1 - v2*p2, p0 = 1.0 - p1 - p2 - p3;
        if (p1 < -1e-12 || p2 < -1e-12 || p3 < -1e-12 || p0 < -1e-12) continue;
        if (p1 < 0.0) p1 = 0.0; if (p2 < 0.0) p2 = 0.0;
        double g1, g2;
        double val = eval_prob_grad_k4_w(W, v1, v2, mu, p1, p2, a, b, &g1, &g2, NULL); (*pe)++;
        if (val > best_v) { best_v = val; lx = p1; ly = p2; lg1 = g1; lg2 = g2; }
        if (val > alpha) { *best_v_out = val; *bp1 = p1; *bp2 = p2; return 1; }
    }
    if (best_v < 0.0) return 0;
    double cx = lx, cy = ly, cg1 = lg1, cg2 = lg2, step = 0.08 / sqrt((double)W->n);
    for (int it = 0; it < 5; it++) {
        double gn = hypot(cg1, cg2); if (gn < 1e-8) break;
        double nx = fmax(0.0, cx + step * cg1 / gn), ny = fmax(0.0, cy + step * cg2 / gn);
        double sp3 = v1*nx + v2*ny; if (sp3 > mu && sp3 > 0.0) { double sc = mu / sp3; nx *= sc; ny *= sc; }
        double sp0 = (1.0-v1)*nx + (1.0-v2)*ny; if (sp0 > 1.0 - mu && sp0 > 0.0) { double sc = (1.0 - mu) / sp0; nx *= sc; ny *= sc; }
        double ng1, ng2;
        double nv = eval_prob_grad_k4_w(W, v1, v2, mu, nx, ny, a, b, &ng1, &ng2, NULL); (*pe)++;
        if (nv > alpha) { *best_v_out = nv; *bp1 = nx; *bp2 = ny; return 1; }
        if (nv > best_v) { best_v = nv; lx = nx; ly = ny; cx = nx; cy = ny; cg1 = ng1; cg2 = ng2; } else step *= 0.4;
    }
    if (best_v > *best_v_out) { *best_v_out = best_v; *bp1 = lx; *bp2 = ly; }
    return 0;
}

int certified_point_k4_c(
    int n, double v1, double v2, double mu, double alpha,
    const int64_t *a, const int64_t *b,
    const double *wp1, const double *wp2, int nw, int max_nodes,
    double *out_p1, double *out_p2, int *out_pe, int *out_ue
) {
    if (n < 1 || n > MAX_PASCAL_N || max_nodes < 0) return BG_STATUS_ERROR;
    Work W;
    if (!work_init(&W, n)) return BG_STATUS_ERROR;
    int pe = 0, ue = 0;
    double best_v = -1.0, bp1 = 0.0, bp2 = 0.0;
    if (warmstart_k4_w(&W, v1, v2, mu, alpha, a, b, wp1, wp2, nw, &best_v, &bp1, &bp2, &pe)) {
        work_free(&W); *out_p1 = bp1; *out_p2 = bp2; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS;
    }

    double c1 = fmax(0.0, fmin(1.0, fmin(mu/v1, (1.0-mu)/(1.0-v1))));
    double c2 = fmax(0.0, fmin(1.0, fmin(mu/v2, (1.0-mu)/(1.0-v2))));
    int cap = max_nodes * 2 + 128;
    Box2D *heap = (Box2D *)malloc((size_t)cap * sizeof(Box2D));
    if (!heap) { work_free(&W); return BG_STATUS_ERROR; }
    Strip1K4 S1 = {NULL, 0, {0}, 0};
    double a_excl = excl_threshold(alpha);
    int hsz = 0, g = 6, status = BG_STATUS_UNRESOLVED;
    for (int i = 0; i < g; i++) {
        double x0 = c1*i/g, x1 = (i+1 == g) ? c1 : (c1*(i+1)/g);
        for (int j = 0; j < g; j++) {
            double y0 = c2*j/g, y1 = (j+1 == g) ? c2 : (c2*(j+1)/g);
            int rc = push_k4_box(&W, &S1, heap, &hsz, cap, v1, v2, mu, mu, alpha, x0, x1, y0, y1, a, b, &best_v, &bp1, &bp2, &ue);
            if (rc == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (rc == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
    }
    int nodes = 0;
    while (hsz > 0) {
        if (nodes >= max_nodes) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        Box2D cur = hpop2(heap, &hsz);
        if (cur.ub <= a_excl) { status = BG_STATUS_EXCLUDED; goto cleanup; }
        double dx = cur.x1 - cur.x0, dy = cur.y1 - cur.y0;
        if (dx < 1e-8 && dy < 1e-8) { bp1 = 0.5*(cur.x0+cur.x1); bp2 = 0.5*(cur.y0+cur.y1); status = BG_STATUS_UNRESOLVED; goto cleanup; }
        int r1, r2;
        if (dx >= dy) {
            double xm = 0.5*(cur.x0+cur.x1);
            r1 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu,mu,alpha,cur.x0,xm,cur.y0,cur.y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (r1 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r1 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
            r2 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu,mu,alpha,xm,cur.x1,cur.y0,cur.y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (r2 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r2 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        } else {
            double ym = 0.5*(cur.y0+cur.y1);
            r1 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu,mu,alpha,cur.x0,cur.x1,cur.y0,ym,a,b,&best_v,&bp1,&bp2,&ue);
            if (r1 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r1 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
            r2 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu,mu,alpha,cur.x0,cur.x1,ym,cur.y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (r2 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r2 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
        nodes++;
    }
    status = BG_STATUS_EXCLUDED;

cleanup:
    strip1_k4_free(&S1); free(heap); work_free(&W);
    *out_p1 = bp1; *out_p2 = bp2; *out_pe = pe; *out_ue = ue;
    return status;
}

int certify_mubox_k4_c(
    int n, double v1, double v2, double mu_lo, double mu_hi, double alpha,
    const int64_t *a, const int64_t *b,
    const double *wp1, const double *wp2, int nw, int max_nodes,
    double *out_p1, double *out_p2, int *out_pe, int *out_ue
) {
    if (n < 1 || n > MAX_PASCAL_N || max_nodes < 0) return BG_STATUS_ERROR;
    Work W;
    if (!work_init(&W, n)) return BG_STATUS_ERROR;
    int pe = 0, ue = 0;
    double best_v = -1.0, bp1 = 0.0, bp2 = 0.0;
    double mus[2] = {mu_hi, mu_lo};
    for (int m = 0; m < 2; m++) {
        if (warmstart_k4_w(&W, v1, v2, mus[m], alpha, a, b, wp1, wp2, nw, &best_v, &bp1, &bp2, &pe)) {
            work_free(&W); *out_p1 = bp1; *out_p2 = bp2; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS;
        }
    }
    double c1 = (mu_lo <= v1 && v1 <= mu_hi) ? 1.0 : fmax(fmin(mu_lo/v1,(1-mu_lo)/(1-v1)), fmin(mu_hi/v1,(1-mu_hi)/(1-v1)));
    double c2 = (mu_lo <= v2 && v2 <= mu_hi) ? 1.0 : fmax(fmin(mu_lo/v2,(1-mu_lo)/(1-v2)), fmin(mu_hi/v2,(1-mu_hi)/(1-v2)));
    c1 = fmax(0.0, fmin(1.0, c1)); c2 = fmax(0.0, fmin(1.0, c2));

    int cap = max_nodes * 2 + 128;
    Box2D *heap = (Box2D *)malloc((size_t)cap * sizeof(Box2D));
    if (!heap) { work_free(&W); return BG_STATUS_ERROR; }
    Strip1K4 S1 = {NULL, 0, {0}, 0};
    double a_excl = excl_threshold(alpha);
    int hsz = 0, g = 6, status = BG_STATUS_UNRESOLVED;
    for (int i = 0; i < g; i++) {
        double x0 = c1*i/g, x1 = (i+1 == g) ? c1 : (c1*(i+1)/g);
        for (int j = 0; j < g; j++) {
            double y0 = c2*j/g, y1 = (j+1 == g) ? c2 : (c2*(j+1)/g);
            int rc = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu_lo,mu_hi,alpha,x0,x1,y0,y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (rc == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (rc == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
    }
    int nodes = 0;
    while (hsz > 0) {
        if (nodes >= max_nodes) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        Box2D cur = hpop2(heap, &hsz);
        if (cur.ub <= a_excl) { status = BG_STATUS_EXCLUDED; goto cleanup; }
        double dx = cur.x1 - cur.x0, dy = cur.y1 - cur.y0;
        if (dx < 1e-8 && dy < 1e-8) { bp1 = 0.5*(cur.x0+cur.x1); bp2 = 0.5*(cur.y0+cur.y1); status = BG_STATUS_UNRESOLVED; goto cleanup; }
        int r1, r2;
        if (dx >= dy) {
            double xm = 0.5*(cur.x0+cur.x1);
            r1 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu_lo,mu_hi,alpha,cur.x0,xm,cur.y0,cur.y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (r1 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r1 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
            r2 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu_lo,mu_hi,alpha,xm,cur.x1,cur.y0,cur.y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (r2 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r2 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        } else {
            double ym = 0.5*(cur.y0+cur.y1);
            r1 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu_lo,mu_hi,alpha,cur.x0,cur.x1,cur.y0,ym,a,b,&best_v,&bp1,&bp2,&ue);
            if (r1 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r1 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
            r2 = push_k4_box(&W,&S1,heap,&hsz,cap,v1,v2,mu_lo,mu_hi,alpha,cur.x0,cur.x1,ym,cur.y1,a,b,&best_v,&bp1,&bp2,&ue);
            if (r2 == BG_PUSH_WITNESS) { status = BG_STATUS_WITNESS; goto cleanup; }
            if (r2 == BG_PUSH_UNRESOLVED) { status = BG_STATUS_UNRESOLVED; goto cleanup; }
        }
        nodes++;
    }
    status = BG_STATUS_EXCLUDED;

cleanup:
    strip1_k4_free(&S1); free(heap); work_free(&W);
    *out_p1 = bp1; *out_p2 = bp2; *out_pe = pe; *out_ue = ue;
    return status;
}

/* ══════════════════════════════════════════════════════════════════════════════
 *  6. k = 5 ENGINE (PASCAL TABLES + LOG-CONCAVE INTEGRAL MVT)
 * ══════════════════════════════════════════════════════════════════════════════ */

static inline int feasible_k5_box(double v1, double v2, double v3, double mu_lo, double mu_hi, double x0, double y0, double z0) {
    return (mu_hi - v1*x0 - v2*y0 - v3*z0 >= -1e-13)
        && ((1.0 - mu_lo) - (1.0 - v1)*x0 - (1.0 - v2)*y0 - (1.0 - v3)*z0 >= -1e-13);
}

static inline void k5_box_params(
    double v1, double v2, double v3, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1, double z0, double z1,
    double *p4_min, double *p4_max, double *r3_min, double *r3_max,
    double *r2_min, double *r2_max, double *q_min, double *q_max
) {
    *p4_min = fmax(0.0, fmin(1.0, mu_lo - v1*x1 - v2*y1 - v3*z1));
    *p4_max = fmax(0.0, fmin(1.0, mu_hi - v1*x0 - v2*y0 - v3*z0));
    if (*p4_min > *p4_max) { double t = *p4_min; *p4_min = *p4_max; *p4_max = t; }
    double d3_min = 1.0 - mu_lo + v1*x1 + v2*y1 + v3*z0;
    *r3_min = (z0 <= 0.0) ? 0.0 : ((d3_min <= 1e-15) ? 0.0 : fmin(1.0, z0 / d3_min));
    double d3_max = 1.0 - mu_hi + v1*x0 + v2*y0 + v3*z1;
    *r3_max = (z1 <= 0.0) ? 0.0 : ((d3_max <= z1 || d3_max <= 1e-15) ? 1.0 : fmin(1.0, z1 / d3_max));
    if (*r3_min > *r3_max) { double t = *r3_min; *r3_min = *r3_max; *r3_max = t; }
    double d2_min = 1.0 - mu_lo + v1*x1 + v2*y0 - (1.0 - v3)*z0;
    *r2_min = (y0 <= 0.0) ? 0.0 : ((d2_min <= 1e-15) ? 0.0 : fmin(1.0, y0 / d2_min));
    double d2_max = 1.0 - mu_hi + v1*x0 + v2*y1 - (1.0 - v3)*z1;
    *r2_max = (y1 <= 0.0) ? 0.0 : ((d2_max <= y1 || d2_max <= 1e-15) ? 1.0 : fmin(1.0, y1 / d2_max));
    if (*r2_min > *r2_max) { double t = *r2_min; *r2_min = *r2_max; *r2_max = t; }
    double dq_min = 1.0 - mu_lo + v1*x0 - (1.0 - v2)*y0 - (1.0 - v3)*z0;
    *q_min = (x0 <= 0.0) ? 0.0 : ((dq_min <= 1e-15) ? 0.0 : fmin(1.0, x0 / dq_min));
    double dq_max = 1.0 - mu_hi + v1*x1 - (1.0 - v2)*y1 - (1.0 - v3)*z1;
    *q_max = (x1 <= 0.0) ? 0.0 : ((dq_max <= x1 || dq_max <= 1e-15) ? 1.0 : fmin(1.0, x1 / dq_max));
    if (*q_min > *q_max) { double t = *q_min; *q_min = *q_max; *q_max = t; }
}

static double eval_prob_grad_k5_w(
    Work *W, double v1, double v2, double v3, double mu,
    double p1, double p2, double p3,
    const int64_t *a, const int64_t *b,
    double *out_g1, double *out_g2, double *out_g3, double *out_gmu
) {
    int n = W->n, nm1 = n - 1, s = W->stride, s2 = s * s;
    double p4 = fmax(0.0, fmin(1.0, mu - v1*p1 - v2*p2 - v3*p3));
    double p0 = fmax(0.0, 1.0 - p1 - p2 - p3 - p4);
    double s0123 = 1.0 - p4;
    double r3 = (p3 <= 0.0) ? 0.0 : ((s0123 <= 0.0) ? 1.0 : fmin(1.0, p3 / s0123));
    double s012 = s0123 - p3;
    double r2 = (p2 <= 0.0) ? 0.0 : ((s012 <= 0.0) ? 1.0 : fmin(1.0, p2 / s012));
    double s01 = s012 - p2;
    double q = (p1 <= 0.0) ? 0.0 : ((s01 <= 0.0) ? 1.0 : fmin(1.0, p1 / s01));

    double pmf4[MAX_PASCAL_N + 1]; int j4_lo, j4_hi;
    binom_pmf_1d_box(nm1, p4, p4, pmf4, &j4_lo, &j4_hi);
    pascal_box_pmf_table(nm1, s, r3, r3, W->pmf_r3, W->tmp, W->jl3, W->jh3);
    pascal_box_pmf_table(nm1, s, r2, r2, W->pmf_r2, W->tmp, W->jl2, W->jh2);
    pascal_sf_cdf_tables(nm1, s, q, W->sf_q, W->cdf_q);

    double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0;
    for (int c4 = j4_lo; c4 <= j4_hi; c4++) {
        double w4 = pmf4[c4]; int rem4 = nm1 - c4;
        const double *r3row = W->pmf_r3 + rem4 * s;
        int j3_lo = W->jl3[rem4], j3_hi = W->jh3[rem4];
        double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0;
        for (int c3 = j3_lo; c3 <= j3_hi; c3++) {
            double w3 = r3row[c3]; int rem3 = rem4 - c3;
            const double *r2row = W->pmf_r2 + rem3 * s;
            int j2_lo = W->jl2[rem3], j2_hi = W->jh2[rem3];
            int base = c4 * s2 + c3 * s;
            const int64_t *a0 = a + base,      *b0 = b + base;
            const int64_t *a3 = a + base + s,  *b3 = b + base + s;
            const int64_t *a4 = a + base + s2, *b4 = b + base + s2;
            double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0, u4 = 0.0;
            for (int c2 = j2_lo; c2 <= j2_hi; c2++) {
                double w2 = r2row[c2]; int rem = rem3 - c2;
                int av0 = (int)a0[c2],     bv0 = (int)b0[c2];
                int av2 = (int)a0[c2 + 1], bv2 = (int)b0[c2 + 1];
                int av3 = (int)a3[c2],     bv3 = (int)b3[c2];
                int av4 = (int)a4[c2],     bv4 = (int)b4[c2];
                u0 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, av0, bv0);
                u1 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, av0 - 1, bv0 - 1);
                u2 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, av2, bv2);
                u3 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, av3, bv3);
                u4 += w2 * tbl_cond(W->sf_q, W->cdf_q, s, rem, av4, bv4);
            }
            t0 += w3 * u0; t1 += w3 * u1; t2 += w3 * u2; t3 += w3 * u3; t4 += w3 * u4;
        }
        g0 += w4 * t0; g1 += w4 * t1; g2 += w4 * t2; g3 += w4 * t3; g4 += w4 * t4;
    }
    if (out_g1)  *out_g1  = (double)n * (g1 - v1*g4 - (1.0 - v1)*g0);
    if (out_g2)  *out_g2  = (double)n * (g2 - v2*g4 - (1.0 - v2)*g0);
    if (out_g3)  *out_g3  = (double)n * (g3 - v3*g4 - (1.0 - v3)*g0);
    if (out_gmu) *out_gmu = (double)n * (g4 - g0);
    return p0*g0 + p1*g1 + p2*g2 + p3*g3 + p4*g4;
}

/* Nested unimodal-binomial box bound UB_1 for k = 5 with explicit tail-truncation slack. */
static double eval_box_ub1_k5_w(
    Work *W, double v1, double v2, double v3, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1, double z0, double z1,
    const int64_t *a, const int64_t *b
) {
    if (!feasible_k5_box(v1, v2, v3, mu_lo, mu_hi, x0, y0, z0)) return 0.0;
    int n = W->n, s = W->stride, s2 = s * s;
    double p4_min, p4_max, r3_min, r3_max, r2_min, r2_max, q_min, q_max;
    k5_box_params(v1, v2, v3, mu_lo, mu_hi, x0, x1, y0, y1, z0, z1,
                  &p4_min, &p4_max, &r3_min, &r3_max, &r2_min, &r2_max, &q_min, &q_max);

    double pmf4[MAX_PASCAL_N + 1]; int j4_lo, j4_hi;
    binom_pmf_1d_box(n, p4_min, p4_max, pmf4, &j4_lo, &j4_hi);
    pascal_box_pmf_table(n, s, r3_min, r3_max, W->pmf_r3, W->tmp, W->jl3, W->jh3);
    pascal_box_pmf_table(n, s, r2_min, r2_max, W->pmf_r2, W->tmp, W->jl2, W->jh2);
    pascal_sf_table(n, s, q_max, W->sf_q);
    pascal_cdf_table(n, s, q_min, W->cdf_q);

    double total = 0.0;
    for (int c4 = j4_lo; c4 <= j4_hi; c4++) {
        int rem4 = n - c4;
        const double *r3row = W->pmf_r3 + rem4 * s;
        int j3_lo = W->jl3[rem4], j3_hi = W->jh3[rem4];
        double sub4 = 0.0;
        for (int c3 = j3_lo; c3 <= j3_hi; c3++) {
            int rem3 = rem4 - c3;
            const double *r2row = W->pmf_r2 + rem3 * s;
            int j2_lo = W->jl2[rem3], j2_hi = W->jh2[rem3];
            const int64_t *ar = a + c4 * s2 + c3 * s, *br = b + c4 * s2 + c3 * s;
            double sub3 = 0.0;
            for (int c2 = j2_lo; c2 <= j2_hi; c2++) {
                sub3 += r2row[c2] * tbl_cond(W->sf_q, W->cdf_q, s, rem3 - c2, (int)ar[c2], (int)br[c2]);
            }
            int omitted2 = (j2_lo <= j2_hi) ? (j2_lo + (rem3 - j2_hi)) : (rem3 + 1);
            sub3 += (double)omitted2 * PMF_TRUNC_EPS;
            sub4 += r3row[c3] * sub3;
        }
        int omitted3 = (j3_lo <= j3_hi) ? (j3_lo + (rem4 - j3_hi)) : (rem4 + 1);
        sub4 += (double)omitted3 * (double)(rem4 + 1) * PMF_TRUNC_EPS;
        total += pmf4[c4] * sub4;
    }
    int omitted4 = (j4_lo <= j4_hi) ? (j4_lo + (n - j4_hi)) : (n + 1);
    total += (double)omitted4 * (double)(n + 1) * (double)(n + 1) * PMF_TRUNC_EPS;
    return total;
}

static double eval_prob_only_k5_w(
    Work *W, double v1, double v2, double v3, double mu,
    double p1, double p2, double p3,
    const int64_t *a, const int64_t *b
) {
    int n = W->n, s = W->stride, s2 = s * s;
    double p4 = fmax(0.0, fmin(1.0, mu - v1*p1 - v2*p2 - v3*p3));
    double s0123 = 1.0 - p4;
    double r3 = (p3 <= 0.0) ? 0.0 : ((s0123 <= 0.0) ? 1.0 : fmin(1.0, p3 / s0123));
    double s012 = s0123 - p3;
    double r2 = (p2 <= 0.0) ? 0.0 : ((s012 <= 0.0) ? 1.0 : fmin(1.0, p2 / s012));
    double s01 = s012 - p2;
    double q = (p1 <= 0.0) ? 0.0 : ((s01 <= 0.0) ? 1.0 : fmin(1.0, p1 / s01));

    double pmf4[MAX_PASCAL_N + 1]; int j4_lo, j4_hi;
    binom_pmf_1d_box(n, p4, p4, pmf4, &j4_lo, &j4_hi);
    pascal_box_pmf_table(n, s, r3, r3, W->pmf_r3, W->tmp, W->jl3, W->jh3);
    pascal_box_pmf_table(n, s, r2, r2, W->pmf_r2, W->tmp, W->jl2, W->jh2);
    pascal_sf_cdf_tables(n, s, q, W->sf_q, W->cdf_q);

    double total = 0.0;
    for (int c4 = j4_lo; c4 <= j4_hi; c4++) {
        int rem4 = n - c4;
        const double *r3row = W->pmf_r3 + rem4 * s;
        int j3_lo = W->jl3[rem4], j3_hi = W->jh3[rem4];
        double sub4 = 0.0;
        for (int c3 = j3_lo; c3 <= j3_hi; c3++) {
            int rem3 = rem4 - c3;
            const double *r2row = W->pmf_r2 + rem3 * s;
            int j2_lo = W->jl2[rem3], j2_hi = W->jh2[rem3];
            const int64_t *ar = a + c4 * s2 + c3 * s, *br = b + c4 * s2 + c3 * s;
            double sub3 = 0.0;
            for (int c2 = j2_lo; c2 <= j2_hi; c2++) {
                sub3 += r2row[c2] * tbl_cond(W->sf_q, W->cdf_q, s, rem3 - c2, (int)ar[c2], (int)br[c2]);
            }
            sub4 += r3row[c3] * sub3;
        }
        total += pmf4[c4] * sub4;
    }
    return total;
}

/* Precomputed 1-step boundary strip for k = 5 (n - 1 samples) */
typedef struct {
    int16_t c0, c1, c2, c3, c4;
    double coef, lcoef, lp_pk, d1, d2, d3, dmu;
} S1K5Pt;

typedef struct {
    S1K5Pt *pts;
    int len;
    int c4_start[MAX_PASCAL_N + 2];
    int built;
} Strip1K5;

static int strip1_k5_build(Strip1K5 *S, int n, double v1, double v2, double v3, const int64_t *a, const int64_t *b) {
    ensure_peak_table();
    S->pts = NULL; S->len = 0; S->built = 1;
    if (n < 2 || n > MAX_PASCAL_N) return n == 1;
    int nm1 = n - 1, s = n + 1, s2 = s * s, PS = MAX_PASCAL_N + 1;
    int cap = n * n * 4 + 128;
    S->pts = malloc((size_t)cap * sizeof(*S->pts));
    if (!S->pts) return 0;
    for (int c4 = 0; c4 <= nm1; c4++) {
        S->c4_start[c4] = S->len;
        int rem4 = nm1 - c4;
        for (int c3 = 0; c3 <= rem4; c3++) {
            int rem3 = rem4 - c3;
            int base = c4 * s2 + c3 * s;
            const int64_t *ar0 = a + base,      *br0 = b + base;
            const int64_t *ar3 = a + base + s,  *br3 = b + base + s;
            const int64_t *ar4 = a + base + s2, *br4 = b + base + s2;
            for (int c2 = 0; c2 <= rem3; c2++) {
                int rem = rem3 - c2;
                int a0 = (int)ar0[c2],     b0 = (int)br0[c2];
                int a1 = a0 - 1,           b1 = b0 - 1;
                int a2 = (int)ar0[c2 + 1], b2 = (int)br0[c2 + 1];
                int a3 = (int)ar3[c2],     b3 = (int)br3[c2];
                int a4 = (int)ar4[c2],     b4 = (int)br4[c2];
                int amin = a0; if (a1 < amin) amin = a1; if (a2 < amin) amin = a2; if (a3 < amin) amin = a3; if (a4 < amin) amin = a4;
                int amax = a0; if (a1 > amax) amax = a1; if (a2 > amax) amax = a2; if (a3 > amax) amax = a3; if (a4 > amax) amax = a4;
                int bmin = b0; if (b1 < bmin) bmin = b1; if (b2 < bmin) bmin = b2; if (b3 < bmin) bmin = b3; if (b4 < bmin) bmin = b4;
                int bmax = b0; if (b1 > bmax) bmax = b1; if (b2 > bmax) bmax = b2; if (b3 > bmax) bmax = b3; if (b4 > bmax) bmax = b4;
                int r_lo[2], r_hi[2], nr = 0;
                int sl1 = (amin < 0) ? 0 : amin, sh1 = (amax - 1 > rem) ? rem : (amax - 1);
                if (sl1 <= sh1) { r_lo[nr] = sl1; r_hi[nr] = sh1; nr++; }
                int sl2 = (bmin + 1 < 0) ? 0 : (bmin + 1), sh2 = (bmax > rem) ? rem : bmax;
                if (sl2 <= sh2) {
                    if (nr == 1 && sl2 <= r_hi[0] + 1 && sh2 >= r_lo[0] - 1) {
                        if (sl2 < r_lo[0]) r_lo[0] = sl2;
                        if (sh2 > r_hi[0]) r_hi[0] = sh2;
                    } else { r_lo[nr] = sl2; r_hi[nr] = sh2; nr++; }
                }
                for (int ri = 0; ri < nr; ri++) {
                    for (int c1 = r_lo[ri]; c1 <= r_hi[ri]; c1++) {
                        int c0 = rem - c1;
                        double I0 = (c1 >= a0 || c1 <= b0) ? 1.0 : 0.0;
                        double I1 = (c1 >= a1 || c1 <= b1) ? 1.0 : 0.0;
                        double I2 = (c1 >= a2 || c1 <= b2) ? 1.0 : 0.0;
                        double I3 = (c1 >= a3 || c1 <= b3) ? 1.0 : 0.0;
                        double I4 = (c1 >= a4 || c1 <= b4) ? 1.0 : 0.0;
                        double d1 = I1 - (1.0 - v1) * I0 - v1 * I4;
                        double d2 = I2 - (1.0 - v2) * I0 - v2 * I4;
                        double d3 = I3 - (1.0 - v3) * I0 - v3 * I4;
                        double dmu = I4 - I0;
                        if (d1 == 0.0 && d2 == 0.0 && d3 == 0.0 && dmu == 0.0) continue;
                        if (S->len >= cap) {
                            cap *= 2;
                            void *grown = realloc(S->pts, (size_t)cap * sizeof(*S->pts));
                            if (!grown) return 0;
                            S->pts = grown;
                        }
                        double lcoef = G_LFACT[nm1] - G_LFACT[c0] - G_LFACT[c1] - G_LFACT[c2] - G_LFACT[c3] - G_LFACT[c4];
                        double coef = (nm1 <= 100) ? exp(lcoef) : 0.0;
                        double lp_pk = lcoef + G_CLOGC[nm1 * PS + c0] + G_CLOGC[nm1 * PS + c1]
                                     + G_CLOGC[nm1 * PS + c2] + G_CLOGC[nm1 * PS + c3] + G_CLOGC[nm1 * PS + c4];
                        S1K5Pt pt = { (int16_t)c0, (int16_t)c1, (int16_t)c2, (int16_t)c3, (int16_t)c4,
                                      coef, lcoef, lp_pk, d1, d2, d3, dmu };
                        S->pts[S->len++] = pt;
                    }
                }
            }
        }
    }
    S->c4_start[nm1 + 1] = S->len;
    return 1;
}

static void strip1_k5_free(Strip1K5 *S) { if (S->pts) free(S->pts); S->pts = NULL; S->len = 0; S->built = 0; }

/* Log-Concave Integral MVT (LMI) upper bound + [G_lo, G_hi] for k = 5 */
static double eval_box_ub_lmi_k5_w(
    Work *W, const Strip1K5 *S, double v1, double v2, double v3, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1, double z0, double z1,
    double mu_c, double xc, double yc, double zc, double fc, double alpha,
    double *out_glo, double *out_ghi
) {
    int n = W->n, nm1 = n - 1, PS = MAX_PASCAL_N + 1;
    double dm = (double)nm1;
    int vary_mu = (mu_hi > mu_lo);
    int use_pow = (nm1 <= 100);

    double pc[5];
    pc[1] = xc; pc[2] = yc; pc[3] = zc;
    pc[4] = fmax(0.0, fmin(1.0, mu_c - v1 * xc - v2 * yc - v3 * zc));
    pc[0] = fmax(0.0, 1.0 - pc[1] - pc[2] - pc[3] - pc[4]);

    double pow_pc[5][101];
    if (use_pow) {
        for (int j = 0; j < 5; j++) {
            pow_pc[j][0] = 1.0;
            double pj = pc[j];
            for (int c = 1; c <= nm1; c++) pow_pc[j][c] = pow_pc[j][c - 1] * pj;
        }
    }

    int ncor = vary_mu ? 16 : 8;
    double cp[16][5], cd1[16], cd2[16], cd3[16], cdmu[16];
    double p_min_b[5] = {1.0, 1.0, 1.0, 1.0, 1.0}, p_max_b[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int r = 0; r < ncor; r++) {
        double xu = (r & 1) ? x1 : x0;
        double yu = (r & 2) ? y1 : y0;
        double zu = (r & 4) ? z1 : z0;
        double mu = (vary_mu && (r & 8)) ? mu_hi : mu_lo;
        double p4 = mu - v1 * xu - v2 * yu - v3 * zu;
        double p0 = 1.0 - xu - yu - zu - p4;
        cp[r][0] = p0; cp[r][1] = xu; cp[r][2] = yu; cp[r][3] = zu; cp[r][4] = p4;
        cd1[r] = xu - xc; cd2[r] = yu - yc; cd3[r] = zu - zc; cdmu[r] = mu - mu_c;
        for (int j = 0; j < 5; j++) {
            double cl = fmax(0.0, fmin(1.0, cp[r][j]));
            if (cp[r][j] < p_min_b[j]) p_min_b[j] = cp[r][j];
            if (cl > p_max_b[j]) p_max_b[j] = cl;
        }
    }
    int is_zero[5];
    double log_pc[5], inv_pc[5], log_pmax[5], log_ratio[16][5];
    for (int j = 0; j < 5; j++) {
        is_zero[j] = (p_min_b[j] <= 1e-14 || pc[j] <= 1e-14);
        log_pc[j] = (pc[j] > 1e-15) ? log(pc[j]) : -1e9;
        inv_pc[j] = (pc[j] > 1e-15) ? (1.0 / pc[j]) : 0.0;
        log_pmax[j] = (p_max_b[j] > 1e-300) ? log(p_max_b[j]) : -1e9;
        for (int r = 0; r < ncor; r++) {
            log_ratio[r][j] = (!is_zero[j]) ? log(cp[r][j] / pc[j]) : 0.0;
        }
    }
    double log_x0 = (x0 > 1e-300) ? log(x0) : -1e9, log_x1 = (x1 > 1e-300) ? log(x1) : -1e9;
    double log_y0 = (y0 > 1e-300) ? log(y0) : -1e9, log_y1 = (y1 > 1e-300) ? log(y1) : -1e9;
    double log_z0 = (z0 > 1e-300) ? log(z0) : -1e9, log_z1 = (z1 > 1e-300) ? log(z1) : -1e9;
    double dlo1 = x0 - xc, dhi1 = x1 - xc, dlo2 = y0 - yc, dhi2 = y1 - yc, dlo3 = z0 - zc, dhi3 = z1 - zc;
    double dlomu = mu_lo - mu_c, dhimu = mu_hi - mu_c;
    double max_step = fmax(-dlo1, dhi1) + fmax(-dlo2, dhi2) + fmax(-dlo3, dhi3) + (vary_mu ? fmax(-dlomu, dhimu) : 0.0);

    double skip_p = 7.0e-13;
    double a_excl = excl_threshold(alpha);
    if (a_excl > fc + 1e-5) {
        double target_err = fmin(5e-4, fmax(1e-8, 0.015 * (a_excl - fc)));
        double denom = (double)n * (double)(S->len + 1) * fmax(1e-5, max_step);
        skip_p = fmin(1e-6, fmax(7.0e-13, target_err / denom));
    }
    double skip_lp = log(skip_p);

    double pmf4_tmp[MAX_PASCAL_N + 1]; int j4_lo, j4_hi;
    binom_pmf_1d_box(nm1, fmax(0.0, p_min_b[4]), p_max_b[4], pmf4_tmp, &j4_lo, &j4_hi);
    if (j4_lo > 0) j4_lo--;
    if (j4_hi < nm1) j4_hi++;
    int idx_start = S->c4_start[j4_lo], idx_end = S->c4_start[j4_hi + 1];

    double U[16];
    for (int r = 0; r < ncor; r++) U[r] = 0.0;
    double glo0 = 0.0, ghi0 = 0.0, glo1 = 0.0, ghi1 = 0.0, glo2 = 0.0, ghi2 = 0.0;
    int want_g = (!vary_mu && out_glo && out_ghi);
    int n_skip = S->len - (idx_end - idx_start);

    for (int idx = idx_start; idx < idx_end; idx++) {
        const S1K5Pt *pt = &S->pts[idx];
        int c0 = pt->c0, c1 = pt->c1, c2 = pt->c2, c3 = pt->c3, c4 = pt->c4;
        if ((c1 > 0 && x1 <= 0.0) || (c2 > 0 && y1 <= 0.0) || (c3 > 0 && z1 <= 0.0)
            || (c4 > 0 && p_max_b[4] <= 0.0) || (c0 > 0 && p_max_b[0] <= 0.0)) continue;

        double p0_val = 0.0, alpha_tan = 1e9, p_hi, I_max;
        int has_g0 = !((c0 > 0 && pc[0] <= 1e-15) || (c1 > 0 && pc[1] <= 1e-15) || (c2 > 0 && pc[2] <= 1e-15)
                       || (c3 > 0 && pc[3] <= 1e-15) || (c4 > 0 && pc[4] <= 1e-15));
        int fast_ok = 0;

        if (has_g0) {
            double r0 = c0 * inv_pc[0], r4 = c4 * inv_pc[4];
            double s1 = c1 * inv_pc[1] - (1.0 - v1) * r0 - v1 * r4;
            double s2 = c2 * inv_pc[2] - (1.0 - v2) * r0 - v2 * r4;
            double s3 = c3 * inv_pc[3] - (1.0 - v3) * r0 - v3 * r4;
            alpha_tan = fmax(s1 * dlo1, s1 * dhi1) + fmax(s2 * dlo2, s2 * dhi2) + fmax(s3 * dlo3, s3 * dhi3);
            if (vary_mu) { double sm = r4 - r0; alpha_tan += fmax(sm * dlomu, sm * dhimu); }

            if (use_pow && alpha_tan <= 0.5 && alpha_tan >= -0.5) {
                p0_val = pt->coef * pow_pc[0][c0] * pow_pc[1][c1] * pow_pc[2][c2] * pow_pc[3][c3] * pow_pc[4][c4];
                if (p0_val * 1.65 < skip_p) { n_skip++; continue; }
                p_hi = p0_val * poly_exp_ub(alpha_tan);
                I_max = p0_val * poly_imax_ub(alpha_tan);
                if (I_max > p_hi) I_max = p_hi;
                fast_ok = 1;
            }
        }

        if (!fast_ok) {
            double lp_bm = pt->lcoef + c0 * log_pmax[0] + c1 * log_pmax[1]
                         + c2 * log_pmax[2] + c3 * log_pmax[3] + c4 * log_pmax[4];
            if (lp_bm < skip_lp) { n_skip++; continue; }
            double g_hi = (pt->lp_pk < lp_bm) ? pt->lp_pk : lp_bm;
            double g0 = -1e9;
            int used_t0 = 0;
            if (has_g0) {
                g0 = pt->lcoef + c0 * log_pc[0] + c1 * log_pc[1] + c2 * log_pc[2] + c3 * log_pc[3] + c4 * log_pc[4];
                double lp_t0 = g0 + alpha_tan;
                if (lp_t0 < g_hi) { g_hi = lp_t0; used_t0 = 1; }
                if (g_hi < skip_lp) { n_skip++; continue; }
            }
            if (!has_g0 || alpha_tan > 0.35) {
                double u1 = (double)c1 / dm, u2 = (double)c2 / dm, u3 = (double)c3 / dm, cl1, cl2, cl3;
                if (u1 <= x0) { u1 = x0; cl1 = (c1 > 0) ? (c1 * log_x0) : 0.0; }
                else if (u1 >= x1) { u1 = x1; cl1 = (c1 > 0) ? (c1 * log_x1) : 0.0; }
                else { cl1 = G_CLOGC[nm1 * PS + c1]; }
                if (u2 <= y0) { u2 = y0; cl2 = (c2 > 0) ? (c2 * log_y0) : 0.0; }
                else if (u2 >= y1) { u2 = y1; cl2 = (c2 > 0) ? (c2 * log_y1) : 0.0; }
                else { cl2 = G_CLOGC[nm1 * PS + c2]; }
                if (u3 <= z0) { u3 = z0; cl3 = (c3 > 0) ? (c3 * log_z0) : 0.0; }
                else if (u3 >= z1) { u3 = z1; cl3 = (c3 > 0) ? (c3 * log_z1) : 0.0; }
                else { cl3 = G_CLOGC[nm1 * PS + c3]; }

                double mu_s = mu_c;
                if (vary_mu && c0 + c4 > 0) {
                    mu_s = fmin(mu_hi, fmax(mu_lo, v1*u1 + v2*u2 + v3*u3 + (1.0 - u1 - u2 - u3) * (double)c4 / (double)(c0 + c4)));
                }
                double p4s = mu_s - v1*u1 - v2*u2 - v3*u3, p0s = 1.0 - u1 - u2 - u3 - p4s;
                int shrunk = 0;
                if ((c4 > 0 && p4s <= 1e-12) || (c0 > 0 && p0s <= 1e-12)) {
                    double lam = 1.0;
                    if (c4 > 0 && p4s < 1e-6 && pc[4] > p4s) lam = fmin(lam, fmax(0.0, (pc[4] - 1e-6) / (pc[4] - p4s)));
                    if (c0 > 0 && p0s < 1e-6 && pc[0] > p0s) lam = fmin(lam, fmax(0.0, (pc[0] - 1e-6) / (pc[0] - p0s)));
                    u1 = xc + lam * (u1 - xc); u2 = yc + lam * (u2 - yc); u3 = zc + lam * (u3 - zc);
                    mu_s = mu_c + lam * (mu_s - mu_c);
                    p4s = mu_s - v1*u1 - v2*u2 - v3*u3; p0s = 1.0 - u1 - u2 - u3 - p4s;
                    shrunk = 1;
                }
                if (!((c0 > 0 && p0s <= 1e-15) || (c1 > 0 && u1 <= 1e-15) || (c2 > 0 && u2 <= 1e-15)
                      || (c3 > 0 && u3 <= 1e-15) || (c4 > 0 && p4s <= 1e-15))) {
                    double lp_s = pt->lcoef + ((c0 > 0) ? (c0 * log(p0s)) : 0.0)
                                + (shrunk ? (((c1 > 0) ? (c1 * log(u1)) : 0.0) + ((c2 > 0) ? (c2 * log(u2)) : 0.0) + ((c3 > 0) ? (c3 * log(u3)) : 0.0))
                                          : (cl1 + cl2 + cl3))
                                + ((c4 > 0) ? (c4 * log(p4s)) : 0.0);
                    double r0 = (c0 > 0) ? ((double)c0 / p0s) : 0.0;
                    double r4 = (c4 > 0) ? ((double)c4 / p4s) : 0.0;
                    double t1 = ((c1 > 0) ? ((double)c1 / u1) : 0.0) - (1.0 - v1) * r0 - v1 * r4;
                    double t2 = ((c2 > 0) ? ((double)c2 / u2) : 0.0) - (1.0 - v2) * r0 - v2 * r4;
                    double t3 = ((c3 > 0) ? ((double)c3 / u3) : 0.0) - (1.0 - v3) * r0 - v3 * r4;
                    double lp_tan = lp_s + fmax(t1 * (x0 - u1), t1 * (x1 - u1))
                                  + fmax(t2 * (y0 - u2), t2 * (y1 - u2))
                                  + fmax(t3 * (z0 - u3), t3 * (z1 - u3));
                    if (vary_mu) { double tm = r4 - r0; lp_tan += fmax(tm * (mu_lo - mu_s), tm * (mu_hi - mu_s)); }
                    if (lp_tan < g_hi) { g_hi = lp_tan; used_t0 = 0; }
                }
                if (g_hi < skip_lp) { n_skip++; continue; }
            }
            p0_val = has_g0 ? (use_pow ? (pt->coef * pow_pc[0][c0] * pow_pc[1][c1] * pow_pc[2][c2] * pow_pc[3][c3] * pow_pc[4][c4])
                                       : ((g0 > -700.0) ? exp(g0) : 0.0)) : 0.0;
            if (used_t0 && p0_val > 0.0 && fabs(alpha_tan) < 50.0) {
                double em1 = expm1(alpha_tan);
                p_hi = p0_val * (1.0 + em1);
                I_max = (fabs(alpha_tan) < 1e-6) ? (p0_val * (1.0 + 0.5 * alpha_tan + 0.2 * alpha_tan * alpha_tan))
                                                 : (p0_val * (em1 / alpha_tan));
                if (I_max > p_hi) I_max = p_hi;
            } else {
                p_hi = exp(g_hi);
                I_max = int_concave_cap_ub(g0, p0_val, alpha_tan, g_hi, p_hi);
            }
        }

        double I_min = 0.0, p_min_pt = 0.0;
        if (p0_val > 1e-18) {
            int k_zero = (is_zero[0] ? c0 : 0) + (is_zero[1] ? c1 : 0) + (is_zero[2] ? c2 : 0)
                       + (is_zero[3] ? c3 : 0) + (is_zero[4] ? c4 : 0);
            double min_lr = 0.0;
            if (!vary_mu) {
                for (int r = 0; r < 8; r++) {
                    double lr = c0 * log_ratio[r][0] + c1 * log_ratio[r][1] + c2 * log_ratio[r][2]
                              + c3 * log_ratio[r][3] + c4 * log_ratio[r][4];
                    if (lr < min_lr) min_lr = lr;
                }
            } else {
                for (int r = 0; r < 16; r++) {
                    double lr = c0 * log_ratio[r][0] + c1 * log_ratio[r][1] + c2 * log_ratio[r][2]
                              + c3 * log_ratio[r][3] + c4 * log_ratio[r][4];
                    if (lr < min_lr) min_lr = lr;
                }
            }
            double beta = -min_lr;
            if (k_zero == 0) {
                if (beta <= 0.6) {
                    I_min = p0_val * poly_imin_lb(beta);
                    if (want_g) {
                        double lb_e = poly_exp_neg_lb(beta);
                        p_min_pt = (lb_e > 0.0) ? (p0_val * lb_e) : 0.0;
                    }
                } else {
                    double em1 = expm1(-beta);
                    I_min = p0_val * (-em1 / beta);
                    if (want_g) p_min_pt = p0_val * (1.0 + em1);
                }
                if (want_g && p_min_pt > p_hi) p_min_pt = p_hi;
            } else {
                I_min = p0_val * int_1mt_k_exp_lb(k_zero, beta);
            }
            if (I_min > I_max) I_min = I_max;
            if (I_min < 0.0) I_min = 0.0;
        }
        double d1 = pt->d1, d2 = pt->d2, d3 = pt->d3, dm_ = pt->dmu;
        if (!vary_mu) {
            for (int r = 0; r < 8; r++) {
                double dot = cd1[r] * d1 + cd2[r] * d2 + cd3[r] * d3;
                U[r] += (dot > 0.0) ? (I_max * dot) : (I_min * dot);
            }
            if (want_g) {
                if (d1 > 0.0) { ghi0 += p_hi * d1; glo0 += p_min_pt * d1; }
                else if (d1 < 0.0) { ghi0 += p_min_pt * d1; glo0 += p_hi * d1; }
                if (d2 > 0.0) { ghi1 += p_hi * d2; glo1 += p_min_pt * d2; }
                else if (d2 < 0.0) { ghi1 += p_min_pt * d2; glo1 += p_hi * d2; }
                if (d3 > 0.0) { ghi2 += p_hi * d3; glo2 += p_min_pt * d3; }
                else if (d3 < 0.0) { ghi2 += p_min_pt * d3; glo2 += p_hi * d3; }
            }
        } else {
            for (int r = 0; r < 16; r++) {
                double dot = cd1[r] * d1 + cd2[r] * d2 + cd3[r] * d3 + cdmu[r] * dm_;
                U[r] += (dot > 0.0) ? (I_max * dot) : (I_min * dot);
            }
        }
    }
    double skip_g = (double)n * (double)n_skip * skip_p;
    if (want_g) {
        out_glo[0] = (double)n * glo0 - skip_g; out_ghi[0] = (double)n * ghi0 + skip_g;
        out_glo[1] = (double)n * glo1 - skip_g; out_ghi[1] = (double)n * ghi1 + skip_g;
        out_glo[2] = (double)n * glo2 - skip_g; out_ghi[2] = (double)n * ghi2 + skip_g;
    }
    double best = U[0];
    for (int r = 1; r < ncor; r++) if (U[r] > best) best = U[r];
    double fc_slack = 3.0 * (double)(n + 1) * PMF_TRUNC_EPS;
    return fc + fc_slack + (double)n * best + skip_g * max_step;
}

static double eval_box_ub_fast_k5(
    Work *W, Strip1K5 *S1, double v1, double v2, double v3, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1, double z0, double z1, double alpha,
    const int64_t *a, const int64_t *b,
    double *out_f, double *out_ax, double *out_ay, double *out_az,
    double *out_glo, double *out_ghi, int *out_has_g, int *out_has_a, int force_lmi
) {
    *out_has_a = 0; *out_has_g = 0; *out_f = -1.0;
    if (!feasible_k5_box(v1, v2, v3, mu_lo, mu_hi, x0, y0, z0)) return 0.0;

    double ub1 = eval_box_ub1_k5_w(W, v1, v2, v3, mu_lo, mu_hi, x0, x1, y0, y1, z0, z1, a, b);
    if (!force_lmi && ub1 <= excl_threshold(alpha)) return ub1;

    double mu_m = 0.5*(mu_lo + mu_hi), xm = 0.5*(x0 + x1), ym = 0.5*(y0 + y1), zm = 0.5*(z0 + z1);
    double p4_b = mu_m - v1*x0 - v2*y0 - v3*z0;
    double p0_b = (1.0 - mu_m) - (1.0-v1)*x0 - (1.0-v2)*y0 - (1.0-v3)*z0;
    if (p4_b < 0.0 || p0_b < 0.0) {
        if (mu_hi - v1*x0 - v2*y0 - v3*z0 >= 0.0 && (1.0-mu_hi)-(1.0-v1)*x0-(1.0-v2)*y0-(1.0-v3)*z0 >= 0.0) mu_m = mu_hi;
        else if (mu_lo - v1*x0 - v2*y0 - v3*z0 >= 0.0 && (1.0-mu_lo)-(1.0-v1)*x0-(1.0-v2)*y0-(1.0-v3)*z0 >= 0.0) mu_m = mu_lo;
        else return ub1;
        p4_b = mu_m - v1*x0 - v2*y0 - v3*z0;
        p0_b = (1.0 - mu_m) - (1.0-v1)*x0 - (1.0-v2)*y0 - (1.0-v3)*z0;
    }
    double dp4 = v1*(xm-x0) + v2*(ym-y0) + v3*(zm-z0);
    double dp0 = (1.0-v1)*(xm-x0) + (1.0-v2)*(ym-y0) + (1.0-v3)*(zm-z0);
    double lam = 1.0;
    if (dp4 > 0.0 && p4_b < dp4) lam = fmin(lam, fmax(0.0, p4_b / dp4));
    if (dp0 > 0.0 && p0_b < dp0) lam = fmin(lam, fmax(0.0, p0_b / dp0));
    if (lam < 1.0 && p4_b > 1e-12 && p0_b > 1e-12) lam *= 0.95;
    double xc = x0 + lam*(xm-x0), yc = y0 + lam*(ym-y0), zc = z0 + lam*(zm-z0);

    double L = fmax(xc-x0, x1-xc) + fmax(yc-y0, y1-yc) + fmax(zc-z0, z1-zc) + fmax(mu_m-mu_lo, mu_hi-mu_m);
    if (W->n >= 2 && W->n <= MAX_PASCAL_N && (force_lmi || ((double)W->n * L < 3.2 && ub1 < 0.80))) {
        double fc = eval_prob_only_k5_w(W, v1, v2, v3, mu_m, xc, yc, zc, a, b);
        *out_has_a = 1; *out_ax = xc; *out_ay = yc; *out_az = zc; *out_f = fc;
        if (!force_lmi && fc > alpha) return ub1;
        if (!S1->built && !strip1_k5_build(S1, W->n, v1, v2, v3, a, b)) return NAN;
        double ub_lmi = eval_box_ub_lmi_k5_w(W, S1, v1, v2, v3, mu_lo, mu_hi, x0, x1, y0, y1, z0, z1,
                                             mu_m, xc, yc, zc, fc, force_lmi ? 0.0 : alpha, out_glo, out_ghi);
        *out_has_g = (mu_lo == mu_hi && out_glo && out_ghi);
        return force_lmi ? ub_lmi : ((ub_lmi < ub1) ? ub_lmi : ub1);
    }
    return ub1;
}

/* Public verification wrappers for k = 5 (force_lmi=1 directly tests LMI bound & full grad intervals) */
double eval_prob_grad_k5_c(int n, double v1, double v2, double v3, double mu, double p1, double p2, double p3, const int64_t *a, const int64_t *b, double *g1, double *g2, double *g3, double *gmu) {
    if (n < 1 || n > MAX_PASCAL_N) return NAN;
    Work W;
    if (!work_init(&W, n)) return NAN;
    double r = eval_prob_grad_k5_w(&W, v1, v2, v3, mu, p1, p2, p3, a, b, g1, g2, g3, gmu);
    work_free(&W); return r;
}
double eval_box_ub_lmi_k5_c(
    int n, double v1, double v2, double v3, double mu_lo, double mu_hi,
    double x0, double x1, double y0, double y1, double z0, double z1,
    const int64_t *a, const int64_t *b,
    double *f, double *ax, double *ay, double *az, double *out_glo, double *out_ghi, int *out_has_g, int *ha
) {
    if (n < 1 || n > MAX_PASCAL_N) return NAN;
    Work W;
    if (!work_init(&W, n)) return NAN;
    Strip1K5 S1 = {NULL, 0, {0}, 0};
    double glo[3] = {0,0,0}, ghi[3] = {0,0,0}; int hg = 0;
    double r = eval_box_ub_fast_k5(&W, &S1, v1, v2, v3, mu_lo, mu_hi, x0, x1, y0, y1, z0, z1, 0.0, a, b,
                                   f, ax, ay, az, glo, ghi, &hg, ha, 1);
    if (out_glo) { out_glo[0] = glo[0]; out_glo[1] = glo[1]; out_glo[2] = glo[2]; }
    if (out_ghi) { out_ghi[0] = ghi[0]; out_ghi[1] = ghi[1]; out_ghi[2] = ghi[2]; }
    if (out_has_g) *out_has_g = hg;
    strip1_k5_free(&S1); work_free(&W); return r;
}

typedef struct { double ub, x0, x1, y0, y1, z0, z1; } Box3D;
DEFINE_MAX_HEAP(hpush3, hpop3, Box3D)

static inline int push_k5_box(
    Work *W, Strip1K5 *S1, Box3D *heap, int *hsz, int cap,
    double v1, double v2, double v3, double mu_lo, double mu_hi, double alpha,
    double x0, double x1, double y0, double y1, double z0, double z1,
    const int64_t *a, const int64_t *b,
    double *best_v, double *bp1, double *bp2, double *bp3, int *ue
) {
    if (!feasible_k5_box(v1, v2, v3, mu_lo, mu_hi, x0, y0, z0)) return BG_PUSH_PRUNED;
    double fc, ax, ay, az, glo[3], ghi[3]; int has_a, has_g;
    double ub = eval_box_ub_fast_k5(W, S1, v1, v2, v3, mu_lo, mu_hi, x0, x1, y0, y1, z0, z1, alpha, a, b,
                                    &fc, &ax, &ay, &az, glo, ghi, &has_g, &has_a, 0);
    (*ue)++;
    if (has_a && fc > *best_v) { *best_v = fc; *bp1 = ax; *bp2 = ay; *bp3 = az; }
    double a_excl = excl_threshold(alpha);
    if (has_a && fc > alpha) return BG_PUSH_WITNESS;
    if (!isfinite(ub)) return BG_PUSH_UNRESOLVED;
    if (ub <= a_excl) return BG_PUSH_PRUNED;

    if (has_g && mu_lo == mu_hi) {
        int full_feas = (mu_lo - v1*x1 - v2*y1 - v3*z1 >= 0.0)
                     && ((1.0-mu_lo)-(1.0-v1)*x1-(1.0-v2)*y1-(1.0-v3)*z1 >= 0.0);
        int col = 0;
        if (x1 > x0) { if (ghi[0] < -1e-12) { x1 = x0; col = 1; } else if (full_feas && glo[0] > 1e-12) { x0 = x1; col = 1; } }
        if (y1 > y0) { if (ghi[1] < -1e-12) { y1 = y0; col = 1; } else if (full_feas && glo[1] > 1e-12) { y0 = y1; col = 1; } }
        if (z1 > z0) { if (ghi[2] < -1e-12) { z1 = z0; col = 1; } else if (full_feas && glo[2] > 1e-12) { z0 = z1; col = 1; } }
        if (col) {
            ub = eval_box_ub_fast_k5(W, S1, v1, v2, v3, mu_lo, mu_hi, x0, x1, y0, y1, z0, z1, alpha, a, b,
                                     &fc, &ax, &ay, &az, glo, ghi, &has_g, &has_a, 0);
            (*ue)++;
            if (has_a && fc > *best_v) { *best_v = fc; *bp1 = ax; *bp2 = ay; *bp3 = az; }
            if (has_a && fc > alpha) return BG_PUSH_WITNESS;
            if (!isfinite(ub)) return BG_PUSH_UNRESOLVED;
            if (ub <= a_excl) return BG_PUSH_PRUNED;
        }
    }
    Box3D bx = {ub, x0, x1, y0, y1, z0, z1};
    if (!hpush3(heap, hsz, cap, bx)) return BG_PUSH_UNRESOLVED;
    return BG_PUSH_QUEUED;
}

typedef struct {
    int n;
    double v1, v2, v3, mu_lo, mu_hi, alpha;
    const int64_t *a, *b;
    const Strip1K5 *S1;
    const Box3D *cells;
    int n_cells;
    int max_nodes;
    int next_cell;
    int total_nodes;
    int stop;
} BBK5Shared;

typedef struct {
    BBK5Shared *sh;
    int found_witness;
    int hit_unresolved;
    int ue;
    double best_v, bp1, bp2, bp3;
} BBK5Worker;

static void *bb_k5_worker_fn(void *arg) {
    BBK5Worker *wk = (BBK5Worker *)arg;
    BBK5Shared *sh = wk->sh;
    Work W;
    if (!work_init(&W, sh->n)) {
        wk->hit_unresolved = 1;
        __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE);
        return NULL;
    }
    int cap = sh->max_nodes * 2 + 256;
    Box3D *heap = (Box3D *)malloc((size_t)cap * sizeof(Box3D));
    int ue = 0, found_witness = 0, hit_unresolved = 0;
    double best_v = -1.0, bp1 = 0.0, bp2 = 0.0, bp3 = 0.0;
    if (!heap) {
        hit_unresolved = 1;
        __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE);
        work_free(&W);
        wk->found_witness = 0; wk->hit_unresolved = 1; wk->ue = 0;
        wk->best_v = best_v; wk->bp1 = bp1; wk->bp2 = bp2; wk->bp3 = bp3;
        return NULL;
    }
    /* Cast away const only for signature compatibility; S1->built is already 1 so S1 is read-only. */
    Strip1K5 *S1_ro = (Strip1K5 *)sh->S1;

    while (!__atomic_load_n(&sh->stop, __ATOMIC_ACQUIRE)) {
        int ci = __sync_fetch_and_add(&sh->next_cell, 1);
        if (ci >= sh->n_cells) break;
        const Box3D *root = &sh->cells[ci];
        int hsz = 0;
        int rc0 = push_k5_box(&W, S1_ro, heap, &hsz, cap, sh->v1, sh->v2, sh->v3,
                              sh->mu_lo, sh->mu_hi, sh->alpha,
                              root->x0, root->x1, root->y0, root->y1, root->z0, root->z1,
                              sh->a, sh->b, &best_v, &bp1, &bp2, &bp3, &ue);
        if (rc0 == BG_PUSH_WITNESS) {
            found_witness = 1;
            __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE);
            break;
        }
        if (rc0 == BG_PUSH_UNRESOLVED) {
            hit_unresolved = 1;
            __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE);
            break;
        }
        int local_nodes = 0;
        while (hsz > 0) {
            if ((local_nodes & 15) == 0 && __atomic_load_n(&sh->stop, __ATOMIC_ACQUIRE)) break;
            if (__sync_fetch_and_add(&sh->total_nodes, 1) >= sh->max_nodes) {
                hit_unresolved = 1;
                __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE);
                break;
            }
            Box3D cur = hpop3(heap, &hsz);
            if (cur.ub <= excl_threshold(sh->alpha)) break;
            double dx = cur.x1 - cur.x0, dy = cur.y1 - cur.y0, dz = cur.z1 - cur.z0;
            if (dx < 1e-7 && dy < 1e-7 && dz < 1e-7) {
                bp1 = 0.5*(cur.x0+cur.x1); bp2 = 0.5*(cur.y0+cur.y1); bp3 = 0.5*(cur.z0+cur.z1);
                hit_unresolved = 1;
                __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE);
                break;
            }
            int r1, r2;
            if (dx >= dy && dx >= dz) {
                double xm = 0.5*(cur.x0+cur.x1);
                r1 = push_k5_box(&W,S1_ro,heap,&hsz,cap,sh->v1,sh->v2,sh->v3,sh->mu_lo,sh->mu_hi,sh->alpha,cur.x0,xm,cur.y0,cur.y1,cur.z0,cur.z1,sh->a,sh->b,&best_v,&bp1,&bp2,&bp3,&ue);
                if (r1 == BG_PUSH_WITNESS) { found_witness = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                if (r1 == BG_PUSH_UNRESOLVED) { hit_unresolved = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                r2 = push_k5_box(&W,S1_ro,heap,&hsz,cap,sh->v1,sh->v2,sh->v3,sh->mu_lo,sh->mu_hi,sh->alpha,xm,cur.x1,cur.y0,cur.y1,cur.z0,cur.z1,sh->a,sh->b,&best_v,&bp1,&bp2,&bp3,&ue);
                if (r2 == BG_PUSH_WITNESS) { found_witness = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                if (r2 == BG_PUSH_UNRESOLVED) { hit_unresolved = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
            } else if (dy >= dz) {
                double ym = 0.5*(cur.y0+cur.y1);
                r1 = push_k5_box(&W,S1_ro,heap,&hsz,cap,sh->v1,sh->v2,sh->v3,sh->mu_lo,sh->mu_hi,sh->alpha,cur.x0,cur.x1,cur.y0,ym,cur.z0,cur.z1,sh->a,sh->b,&best_v,&bp1,&bp2,&bp3,&ue);
                if (r1 == BG_PUSH_WITNESS) { found_witness = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                if (r1 == BG_PUSH_UNRESOLVED) { hit_unresolved = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                r2 = push_k5_box(&W,S1_ro,heap,&hsz,cap,sh->v1,sh->v2,sh->v3,sh->mu_lo,sh->mu_hi,sh->alpha,cur.x0,cur.x1,ym,cur.y1,cur.z0,cur.z1,sh->a,sh->b,&best_v,&bp1,&bp2,&bp3,&ue);
                if (r2 == BG_PUSH_WITNESS) { found_witness = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                if (r2 == BG_PUSH_UNRESOLVED) { hit_unresolved = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
            } else {
                double zm = 0.5*(cur.z0+cur.z1);
                r1 = push_k5_box(&W,S1_ro,heap,&hsz,cap,sh->v1,sh->v2,sh->v3,sh->mu_lo,sh->mu_hi,sh->alpha,cur.x0,cur.x1,cur.y0,cur.y1,cur.z0,zm,sh->a,sh->b,&best_v,&bp1,&bp2,&bp3,&ue);
                if (r1 == BG_PUSH_WITNESS) { found_witness = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                if (r1 == BG_PUSH_UNRESOLVED) { hit_unresolved = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                r2 = push_k5_box(&W,S1_ro,heap,&hsz,cap,sh->v1,sh->v2,sh->v3,sh->mu_lo,sh->mu_hi,sh->alpha,cur.x0,cur.x1,cur.y0,cur.y1,zm,cur.z1,sh->a,sh->b,&best_v,&bp1,&bp2,&bp3,&ue);
                if (r2 == BG_PUSH_WITNESS) { found_witness = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
                if (r2 == BG_PUSH_UNRESOLVED) { hit_unresolved = 1; __atomic_store_n(&sh->stop, 1, __ATOMIC_RELEASE); break; }
            }
            local_nodes++;
        }
        if (found_witness || hit_unresolved) break;
    }

    free(heap); work_free(&W);
    wk->found_witness = found_witness;
    wk->hit_unresolved = hit_unresolved;
    wk->ue = ue;
    wk->best_v = best_v; wk->bp1 = bp1; wk->bp2 = bp2; wk->bp3 = bp3;
    return NULL;
}

/* Returns BG_STATUS_EXCLUDED (1) iff every feasible root cell was bounded <= alpha,
 * BG_STATUS_WITNESS (0) if a feasible point with f > alpha was found,
 * or BG_STATUS_UNRESOLVED (2) if stopped by node budget, small box, or heap capacity. */
static int run_bb_k5_parallel(
    int n, double v1, double v2, double v3, double mu_lo, double mu_hi, double alpha,
    const int64_t *a, const int64_t *b, int max_nodes,
    double *bp1, double *bp2, double *bp3, int *out_ue
) {
    ensure_peak_table();
    double c1 = (mu_lo <= v1 && v1 <= mu_hi) ? 1.0 : fmax(fmin(mu_lo/v1,(1-mu_lo)/(1-v1)), fmin(mu_hi/v1,(1-mu_hi)/(1-v1)));
    double c2 = (mu_lo <= v2 && v2 <= mu_hi) ? 1.0 : fmax(fmin(mu_lo/v2,(1-mu_lo)/(1-v2)), fmin(mu_hi/v2,(1-mu_hi)/(1-v2)));
    double c3 = (mu_lo <= v3 && v3 <= mu_hi) ? 1.0 : fmax(fmin(mu_lo/v3,(1-mu_lo)/(1-v3)), fmin(mu_hi/v3,(1-mu_hi)/(1-v3)));
    c1 = fmax(0.0, fmin(1.0, c1)); c2 = fmax(0.0, fmin(1.0, c2)); c3 = fmax(0.0, fmin(1.0, c3));

    Box3D cells[64];
    int n_cells = 0, g = 4;
    for (int i = 0; i < g; i++) {
        double x0 = c1*i/g, x1 = (i+1 == g) ? c1 : (c1*(i+1)/g);
        for (int j = 0; j < g; j++) {
            double y0 = c2*j/g, y1 = (j+1 == g) ? c2 : (c2*(j+1)/g);
            for (int l = 0; l < g; l++) {
                double z0 = c3*l/g, z1 = (l+1 == g) ? c3 : (c3*(l+1)/g);
                if (feasible_k5_box(v1, v2, v3, mu_lo, mu_hi, x0, y0, z0)) {
                    Box3D bx = {0.0, x0, x1, y0, y1, z0, z1};
                    cells[n_cells++] = bx;
                }
            }
        }
    }
    if (n_cells == 0) { *out_ue = 0; return BG_STATUS_EXCLUDED; }

    Strip1K5 S1 = {NULL, 0, {0}, 0};
    if (!strip1_k5_build(&S1, n, v1, v2, v3, a, b)) {
        strip1_k5_free(&S1);
        *out_ue = 0;
        return BG_STATUS_ERROR;
    }

    int n_thr = 1;
    if (n >= 10 && n_cells > 1) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > MAX_THREADS) ncpu = MAX_THREADS;
        if (ncpu > n_cells) ncpu = n_cells;
        if (ncpu >= 2) n_thr = (int)ncpu;
    }

    BBK5Shared sh = { n, v1, v2, v3, mu_lo, mu_hi, alpha, a, b, &S1, cells, n_cells, max_nodes, 0, 0, 0 };
    BBK5Worker wks[MAX_THREADS];
    pthread_t tids[MAX_THREADS];
    int spawned[MAX_THREADS];
    for (int t = 0; t < n_thr; t++) {
        wks[t].sh = &sh; wks[t].found_witness = 0; wks[t].hit_unresolved = 0; wks[t].ue = 0;
        wks[t].best_v = -1.0; wks[t].bp1 = *bp1; wks[t].bp2 = *bp2; wks[t].bp3 = *bp3;
        spawned[t] = 0;
    }
    for (int t = 1; t < n_thr; t++) {
        spawned[t] = (pthread_create(&tids[t], NULL, bb_k5_worker_fn, &wks[t]) == 0);
    }
    bb_k5_worker_fn(&wks[0]);
    for (int t = 1; t < n_thr; t++) {
        if (spawned[t]) pthread_join(tids[t], NULL);
    }

    int any_witness = 0, any_unresolved = 0, tot_ue = 0;
    double best_v = -1.0;
    for (int t = 0; t < n_thr; t++) {
        tot_ue += wks[t].ue;
        if (wks[t].found_witness) {
            any_witness = 1;
            *bp1 = wks[t].bp1; *bp2 = wks[t].bp2; *bp3 = wks[t].bp3;
        } else if (wks[t].hit_unresolved) {
            any_unresolved = 1;
            if (!any_witness) { *bp1 = wks[t].bp1; *bp2 = wks[t].bp2; *bp3 = wks[t].bp3; }
        } else if (!any_witness && !any_unresolved && wks[t].best_v > best_v) {
            best_v = wks[t].best_v; *bp1 = wks[t].bp1; *bp2 = wks[t].bp2; *bp3 = wks[t].bp3;
        }
    }
    strip1_k5_free(&S1);
    *out_ue = tot_ue;
    if (any_witness) return BG_STATUS_WITNESS;
    if (any_unresolved || __atomic_load_n(&sh.stop, __ATOMIC_ACQUIRE) != 0) return BG_STATUS_UNRESOLVED;
    return BG_STATUS_EXCLUDED;
}

/* Probe feasible seeds + 6 steps of projected gradient ascent at fixed mu; returns 1 if witness > alpha found. */
static int warmstart_k5_w(
    Work *W, double v1, double v2, double v3, double mu, double alpha,
    const int64_t *a, const int64_t *b,
    const double *wp1, const double *wp2, const double *wp3, int nw,
    double *best_v_out, double *bp1, double *bp2, double *bp3, int *pe
) {
    double best_v = -1.0, lx = 0.0, ly = 0.0, lz = 0.0, lg1 = 0.0, lg2 = 0.0, lg3 = 0.0;
    for (int i = 0; i < nw; i++) {
        double p1 = wp1[i], p2 = wp2[i], p3 = wp3[i];
        double p4 = mu - v1*p1 - v2*p2 - v3*p3, p0 = 1.0 - p1 - p2 - p3 - p4;
        if (p1 < -1e-12 || p2 < -1e-12 || p3 < -1e-12 || p4 < -1e-12 || p0 < -1e-12) continue;
        if (p1 < 0.0) p1 = 0.0; if (p2 < 0.0) p2 = 0.0; if (p3 < 0.0) p3 = 0.0;
        double g1, g2, g3;
        double val = eval_prob_grad_k5_w(W, v1, v2, v3, mu, p1, p2, p3, a, b, &g1, &g2, &g3, NULL); (*pe)++;
        if (val > best_v) { best_v = val; lx = p1; ly = p2; lz = p3; lg1 = g1; lg2 = g2; lg3 = g3; }
        if (val > alpha) { *best_v_out = val; *bp1 = p1; *bp2 = p2; *bp3 = p3; return 1; }
    }
    if (best_v < 0.0) return 0;
    double cx = lx, cy = ly, cz = lz, cg1 = lg1, cg2 = lg2, cg3 = lg3, step = 0.08 / sqrt((double)W->n);
    for (int it = 0; it < 6; it++) {
        double gn = sqrt(cg1*cg1 + cg2*cg2 + cg3*cg3); if (gn < 1e-8) break;
        double nx = fmax(0.0, cx + step*cg1/gn), ny = fmax(0.0, cy + step*cg2/gn), nz = fmax(0.0, cz + step*cg3/gn);
        double sp4 = v1*nx + v2*ny + v3*nz; if (sp4 > mu && sp4 > 0.0) { double sc = mu/sp4; nx*=sc; ny*=sc; nz*=sc; }
        double sp0 = (1.0-v1)*nx + (1.0-v2)*ny + (1.0-v3)*nz; if (sp0 > 1.0-mu && sp0 > 0.0) { double sc = (1.0-mu)/sp0; nx*=sc; ny*=sc; nz*=sc; }
        double ng1, ng2, ng3;
        double nv = eval_prob_grad_k5_w(W, v1, v2, v3, mu, nx, ny, nz, a, b, &ng1, &ng2, &ng3, NULL); (*pe)++;
        if (nv > alpha) { *best_v_out = nv; *bp1 = nx; *bp2 = ny; *bp3 = nz; return 1; }
        if (nv > best_v) { best_v = nv; lx = nx; ly = ny; lz = nz; cx = nx; cy = ny; cz = nz; cg1 = ng1; cg2 = ng2; cg3 = ng3; }
        else step *= 0.4;
    }
    if (best_v > *best_v_out) { *best_v_out = best_v; *bp1 = lx; *bp2 = ly; *bp3 = lz; }
    return 0;
}

int certified_point_k5_c(
    int n, double v1, double v2, double v3, double mu, double alpha,
    const int64_t *a, const int64_t *b,
    const double *wp1, const double *wp2, const double *wp3, int nw, int max_nodes,
    double *out_p1, double *out_p2, double *out_p3, int *out_pe, int *out_ue
) {
    if (n < 1 || n > MAX_PASCAL_N || max_nodes < 0) return BG_STATUS_ERROR;
    Work W;
    if (!work_init(&W, n)) return BG_STATUS_ERROR;
    int pe = 0, ue = 0;
    double best_v = -1.0, bp1 = 0.0, bp2 = 0.0, bp3 = 0.0;
    if (warmstart_k5_w(&W, v1, v2, v3, mu, alpha, a, b, wp1, wp2, wp3, nw, &best_v, &bp1, &bp2, &bp3, &pe)) {
        work_free(&W); *out_p1 = bp1; *out_p2 = bp2; *out_p3 = bp3; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS;
    }
    work_free(&W);

    int status = run_bb_k5_parallel(n, v1, v2, v3, mu, mu, alpha, a, b, max_nodes, &bp1, &bp2, &bp3, &ue);
    *out_p1 = bp1; *out_p2 = bp2; *out_p3 = bp3; *out_pe = pe; *out_ue = ue;
    return status;
}

int certify_mubox_k5_c(
    int n, double v1, double v2, double v3, double mu_lo, double mu_hi, double alpha,
    const int64_t *a, const int64_t *b,
    const double *wp1, const double *wp2, const double *wp3, int nw, int max_nodes,
    double *out_p1, double *out_p2, double *out_p3, int *out_pe, int *out_ue
) {
    if (n < 1 || n > MAX_PASCAL_N || max_nodes < 0) return BG_STATUS_ERROR;
    Work W;
    if (!work_init(&W, n)) return BG_STATUS_ERROR;
    int pe = 0, ue = 0;
    double best_v = -1.0, bp1 = 0.0, bp2 = 0.0, bp3 = 0.0;
    double mus[2] = {mu_hi, mu_lo};
    for (int m = 0; m < 2; m++) {
        if (warmstart_k5_w(&W, v1, v2, v3, mus[m], alpha, a, b, wp1, wp2, wp3, nw, &best_v, &bp1, &bp2, &bp3, &pe)) {
            work_free(&W); *out_p1 = bp1; *out_p2 = bp2; *out_p3 = bp3; *out_pe = pe; *out_ue = ue; return BG_STATUS_WITNESS;
        }
    }
    work_free(&W);

    int status = run_bb_k5_parallel(n, v1, v2, v3, mu_lo, mu_hi, alpha, a, b, max_nodes, &bp1, &bp2, &bp3, &ue);
    *out_p1 = bp1; *out_p2 = bp2; *out_p3 = bp3; *out_pe = pe; *out_ue = ue;
    return status;
}
