# Blaker Calibration of Gaffke Confidence Intervals for Discrete Bounded Means

> Plain-Unicode summary of the manuscript ([paper/main.tex](paper/main.tex), [paper/main.pdf](paper/main.pdf)). Accompanying implementation: [bg_engine.c](bg_engine.c), [blaker_gaffke.py](blaker_gaffke.py).

## 1. Setup and Definition

Let X = (C₀, C₁, …, Cₖ₋₁) ~ Multinomial(n, p) be observed counts across k distinct known numerical values v₀ < v₁ < … < vₖ₋₁, with true mean μ = ∑ⱼ vⱼ pⱼ and outcome space Ω_{n,k} = { x ∈ ℤ_{≥ 0}^k : ∑ⱼ xⱼ = n }. By affine invariance, rescale the support to [0, 1] so that v₀ = 0 and vₖ₋₁ = 1; interval endpoints map back via v_min + (v_max − v_min) μ.

For an outcome x ∈ Ω_{n,k} and candidate mean μ ∈ (0, 1), Gaffke's two one-sided p-values are:

- p_lo(x; μ) = P(vᵀ P₋ ≤ μ), where P₋ ~ Dirichlet(x + e₀)
- p_hi(x; μ) = P(vᵀ P₊ ≥ μ), where P₊ ~ Dirichlet(x + eₖ₋₁)

Zero Dirichlet parameters carry zero mass and drop out of the distribution. At the boundaries:
- At μ = 0: p_hi(x; 0) = 1, p_lo(n e₀; 0) = 1, and p_lo(x; 0) = 0 for all x ≠ n e₀.
- At μ = 1: p_lo(x; 1) = 1, p_hi(n eₖ₋₁; 1) = 1, and p_hi(x; 1) = 0 for all x ≠ n eₖ₋₁.

By Vlassis and Thomas (2026, arXiv:2607.08415v2), for every distribution p on [0, 1] with mean μ and every u ∈ [0, 1]:
  P_p(p_lo(X; μ) ≤ u) ≤ u   and   P_p(p_hi(X; μ) ≤ u) ≤ u.

The equal-tail Gaffke confidence interval at level 1 − α in closed quantile form is:
  I_G(x) = [L_G(x), U_G(x)] = [Q_{α/2}(vᵀ P₋), Q_{1−α/2}(vᵀ P₊)],
taking L_G(n e₀) = 0 and U_G(n eₖ₋₁) = 1 in the degenerate endpoint cases. Every μ ∈ [0, 1] \ I_G(x) satisfies min(p_lo(x; μ), p_hi(x; μ)) ≤ α / 2, whereas the strict inequality set { μ : min(p_lo(x; μ), p_hi(x; μ)) > α / 2 } omits the interior quantile endpoints of I_G(x).

**Definition (Blaker–Gaffke confidence interval).**
Define the two-sided extremity statistic t(x; μ) = min(p_lo(x; μ), p_hi(x; μ)) and the nested rejection set at threshold t ∈ [0, 1]:
  R(μ, t) = R_L(μ, t) ∪ R_R(μ, t),
  R_L(μ, t) = { y ∈ Ω_{n,k} : p_lo(y; μ) ≤ t },   R_R(μ, t) = { y ∈ Ω_{n,k} : p_hi(y; μ) ≤ t }.

Over the mean-constrained simplex slice S(μ) = { p ∈ Δₖ : vᵀ p = μ }, define the acceptability function:
  γ(x; μ) = sup_{p ∈ S(μ)} P_p(X ∈ R(μ, t(x; μ))).

The acceptance set is A(x) = { μ ∈ [0, 1] : γ(x; μ) > α }, and the **Blaker–Gaffke confidence interval** is its closed convex hull:
  I_BG(x) = cl(conv(A(x))) = [inf A(x), sup A(x)],
with the convention cl(conv(∅)) = ∅ whenever A(x) = ∅. Taking the closed convex hull ensures agreement with [inf A(x), sup A(x)]: for example, at k = 2, v = (0, 1), n = 1, x = (0, 1), and α = 0.05, A(x) = (0.05, 1] is already convex, while its closed convex hull is [0.05, 1].

## 2. Core Statistical Results (Exact Real Arithmetic)

### Theorem 1 (Exact Reduction to Blaker's Binomial Interval at k = 2)
When k = 2 and v = (0, 1), let x = (n − m, m) with m ∈ {0, …, n}. Then S(μ) = { (1 − μ, μ) } is a singleton, p_lo(x; μ) = P_{Bin(n, μ)}(C₁ ≥ m), and p_hi(x; μ) = P_{Bin(n, μ)}(C₁ ≤ m). Hence γ(x; μ) equals Blaker's (2000) binomial acceptability function identically for every μ ∈ [0, 1], and I_BG(x) coincides with the closure of Blaker's exact binomial confidence interval.

### Theorem 2 (Exact Finite-Sample Coverage and Pointwise Containment)
For every k ≥ 2, every support v₀ < … < vₖ₋₁, every n ≥ 1, and every α ∈ (0, 1):

1. **Exact coverage:** For every p ∈ Δₖ with μ = vᵀ p,
     P_p(μ ∈ I_BG(X)) ≥ 1 − α.
   *Proof.* Let E = { x ∈ Ω_{n,k} : γ(x; μ) ≤ α }. If E = ∅ then P_p(μ ∉ A(X)) = 0 ≤ α. Otherwise, because Ω_{n,k} is finite, pick x* ∈ argmax_{x ∈ E} t(x; μ) and set t* = t(x*; μ). Every x ∈ E has t(x; μ) ≤ t*, so E ⊆ R(μ, t*). Since p ∈ S(μ) and x* ∈ E,
     P_p(μ ∉ I_BG(X)) ≤ P_p(μ ∉ A(X)) = P_p(X ∈ E) ≤ P_p(X ∈ R(μ, t*)) ≤ γ(x*; μ) ≤ α.

2. **Pointwise containment inside Gaffke:** For every outcome x ∈ Ω_{n,k},
     I_BG(x) ⊆ I_G(x).
   *Proof.* If A(x) = ∅ then I_BG(x) = ∅ ⊆ I_G(x). Otherwise, any μ ∈ [0, 1] \ I_G(x) has t(x; μ) ≤ α / 2. For every p ∈ S(μ), the union bound and Vlassis–Thomas (2026) give
     P_p(X ∈ R(μ, t(x; μ))) ≤ P_p(p_lo(X; μ) ≤ α / 2) + P_p(p_hi(X; μ) ≤ α / 2) ≤ α / 2 + α / 2 = α.
   Taking the supremum over S(μ) yields γ(x; μ) ≤ α, so A(x) ⊆ I_G(x). Because I_G(x) is closed and convex, its closed convex hull satisfies I_BG(x) = cl(conv(A(x))) ⊆ I_G(x).

### Proposition 1 (Strict Improvement and Equality Cases)
Universal strict shortening on every outcome is false; weak containment holds everywhere and strict shortening occurs on some outcomes:

1. **Equality case:** On any normalized support with v₀ = 0, vₖ₋₁ = 1, let n = 2, x = 2 eₖ₋₁, and α = 1/2. Then I_G(x) = [1/2, 1]. For every μ ∈ (1/2, 1], t(x; μ) = μ², both 2 e₀ and 2 eₖ₋₁ lie in R(μ, μ²), and the feasible law (1 − μ) e₀ + μ eₖ₋₁ gives γ(x; μ) ≥ (1 − μ)² + μ² > 1/2. Hence (1/2, 1] ⊆ A(x) ⊆ [1/2, 1], so I_BG(x) = I_G(x) = [1/2, 1].
2. **Strict shortening case:** For n = 1, x = eₖ₋₁, and α = 0.05, I_G(x) = [0.025, 1]. For μ ∈ (0, 1/2), R(μ, μ) = { eₖ₋₁ } and γ(x; μ) = sup_{p ∈ S(μ)} pₖ₋₁ = μ, while γ(x; μ) ≥ 1/2 on [1/2, 1]. Hence I_BG(x) = [0.05, 1] ⊊ [0.025, 1] = I_G(x).

### Why Naive Shortcuts Fail for k ≥ 3
- **Interior adversaries beat two-bucket vertices:** For k = 3, v = (0, 1/2, 1), n = 10, α = 0.05, x = (6, 2, 2), and μ = 0.1484, exact rational summation over R(0.1484, t(x; 0.1484)) gives 0.04827674 and 0.04503754 at the two vertices (0.8516, 0, 0.1484) and (0.7032, 0.2968, 0), whereas the interior law (0.7866, 0.1300, 0.0834) ∈ S(0.1484) gives 0.09216037 > 0.05. Evaluating a two-bucket-only procedure on a 401-point mean grid across the 3,321-point simplex lattice drops minimum coverage to 0.9233 (with 12.2% of lattice points below 0.95).
- **Disconnected islands and sweep-free undercoverage:** For k = 3, v = (0, 1/2, 1), n = 10, α = 0.05, and x = (5, 1, 4), independent exact rational Bernstein bounds verify γ < 0.04999 at 0.19668, γ > 0.05000 at 0.19669, 0.198 and 0.1992, sup_{μ ∈ [0.1993, 0.2123]} γ(x; μ) ≤ 0.049998 < 0.05, and γ > 0.05008 at 0.2124, proving a disconnected island of estimated width roughly 0.0026 that shifts the lower endpoint by 0.0157 relative to pointwise bisection. At n = 30, p = (0.82601, 0.067, 0.10699) (μ = 0.14049), exact rational summation across all 496 outcomes at default tolerance (10⁻⁴) yields coverage 0.9494065573 < 0.95 with the continuous-μ sweep disabled, versus 0.9586583822 with the sweep enabled.

## 3. Global Optimization Algorithm

By symmetry, reflecting v ↦ 1 − rev(v) and x ↦ rev(x) converts the upper endpoint into a lower-endpoint problem.

### Binomial k = 2 Solver (Klaschka 2010)
For m ≥ 1, let L_G = I⁻¹_{α/2}(m, n − m + 1) and k₀ = max{ j < m : P_{L_G}(C₁ ≤ j) ≤ α / 2 } (with k₀ = −1 if none). Because P_{L_G}(C₁ ≤ m − 1) = 1 − α / 2 > α / 2, we have k_jump = k₀ + 1 ≤ m − 1 < m. Let p_jump ∈ (L_G, 1) be the unique root of P_μ(C₁ ≤ k_jump) = P_μ(C₁ ≥ m). At μ = L_G, P_{L_G}(C₁ ≤ k₀) ≤ α / 2 (equality can occur). On (L_G, p_jump), γ(x; μ) = f_{k₀}(μ) := P_μ(C₁ ≥ m) + P_μ(C₁ ≤ k₀) is quasiconvex with f_{k₀}(L_G) ≤ α, while γ(x; p_jump) = 2 P_{p_jump}(C₁ ≥ m) > α (so A(x) ≠ ∅). Hence { μ ∈ (L_G, p_jump] : f_{k₀}(μ) ≤ α } is either empty (giving L_BG = L_G, as in Proposition 1(1)) or an interval (L_G, μ*]. If f_{k₀}(p_jump) ≤ α then L_BG = p_jump; otherwise bisection on [L_G, p_jump] finds μ* = inf{ μ ∈ (L_G, p_jump] : f_{k₀}(μ) > α } ∈ [L_G, p_jump) in O(log n + log(1/tol)) incomplete Beta calls.

### Lemma 1 (Stochastic Monotonicity and Staircase Representation)
If x' = x − eᵢ + eⱼ moves one unit from bucket i to j > i, a Gamma-ratio coupling increases vᵀ P₋ and vᵀ P₊ samplewise, so p_lo(x'; μ) ≤ p_lo(x; μ) and p_hi(x'; μ) ≥ p_hi(x; μ) for every μ ∈ [0, 1]. Conditioning on upper counts c_{2:} = (cₖ₋₁, …, c₂) with remaining count r = n − ∑_{m=2}^{k−1} cₘ, there exist coordinatewise non-increasing thresholds a(c_{2:}) ∈ {0, …, r + 1} and b(c_{2:}) ∈ {−1, …, r} such that x ∈ R_L(μ, t) ⇔ c₁ ≥ a(c_{2:}) and x ∈ R_R(μ, t) ⇔ c₁ ≤ b(c_{2:}). Warm-starting traces both staircases in O(n^{k−2}) Dirichlet tail evaluations per (μ, t) trace (this counts tail evaluations per trace and does not bound global branch-and-bound runtime).

### Lemma 2 (Clipped Outer-Enclosure Box Bound UB₁)
Parameterize S(μ) by u = (p₁, …, pₖ₋₂) ≥ 0, with pₖ₋₁ = μ − ∑_{j=1}^{k−2} vⱼ pⱼ and p₀ = (1 − μ) − ∑_{j=1}^{k−2} (1 − vⱼ) pⱼ. Factor Mult(n, p) sequentially into Cₖ₋₁ ~ Bin(n, pₖ₋₁), Cⱼ | (Cₖ₋₁, …, Cⱼ₊₁) ~ Bin(rⱼ₊₁, ρⱼ) with ρⱼ = pⱼ / Dⱼ and Dⱼ = ∑_{i=0}^j pᵢ, and C₁ | C_{2:} ~ Bin(r₂, q) with q = ρ₁. Whenever Dⱼ = 0 at a feasible law, rⱼ₊₁ = 0 almost surely and P(Bin(0, ρⱼ) = 0) = 1.

On any axis-aligned box B = [μ_lo, μ_hi] × ∏_{j=1}^{k−2} [ℓⱼ, hⱼ] with B ∩ S ≠ ∅, writing Dⱼ = Aⱼ(p_{−j}, μ) + vⱼ pⱼ and bounding Aⱼ on B by [A_j^{min}, A_j^{max}], the clipped outer formulas
- ρ_j^{min} = 0 if ℓⱼ = 0, else min(1, ℓⱼ / (A_j^{max} + vⱼ ℓⱼ))
- ρ_j^{max} = 0 if hⱼ = 0, 1 if hⱼ > 0 and A_j^{min} + vⱼ hⱼ ≤ hⱼ, else hⱼ / (A_j^{min} + vⱼ hⱼ)
- p_{k−1}^{min} = max(0, μ_lo − ∑ vⱼ hⱼ), p_{k−1}^{max} = min(1, μ_hi − ∑ vⱼ ℓⱼ)
enclose every feasible (u, μ) ∈ B ∩ S even when some box corners are infeasible. Because r ↦ P(Bin(m, r) = j) is unimodal with peak at j / m, maximizing each conditional PMF over its clipped parameter interval and replacing ψ(r₂, q; a, b) by min(1, P_{Bin(r₂, q_max)}(Y ≥ a) + P_{Bin(r₂, q_min)}(Y ≤ b)) yields a valid upper bound UB₁(B) ≥ sup_{B ∩ S} f(u, μ).

In the C implementation (n ≤ 256), conditional binomial tables use Pascal recurrences and a precomputed peak table, while the outer Cₖ₋₁ row uses a mode-anchored recurrence initialized with log/exp evaluations at the mode boundaries. Whenever PMF terms below ε_trunc = 10⁻¹⁸ are skipped in the nested loops, an explicit upper bound on every omitted term is added back so truncation never invalidates the bound in exact arithmetic.

### Lemma 3 (Log-Concave Integral Mean-Value Bound UB_LMI on ∂₁R)
When n = 1, f(p) is affine and UB₁ is used directly. For n ≥ 2, conditioning on n − 1 trials yields singularity-free derivatives ∂f/∂pⱼ = n P_p(X^{(n−1)} + eⱼ ∈ R). Along the segment p(t) = (1 − t) p_c + t p(u, μ) from any feasible anchor (u_c, μ_c) ∈ B ∩ S with δ = (u − u_c, μ − μ_c),
  f(u, μ) − f(u_c, μ_c) = n ∑_{y ∈ ∂₁R} ( ∫₀¹ P_{p(t)}(y) dt ) (δ · d(y)),
where ∂₁R = { y ∈ Ω_{n−1,k} : d(y) ≠ 0 } is the one-step boundary strip.

For each y = (c₀, …, cₖ₋₁) ∈ ∂₁R, g_y(t) = ln P_{p(t)}(y) is concave on [0, 1]:
1. **Upper integral I_max(y):** Let g_hi(y) be the minimum of the empirical peak ln P_{y/(n−1)}(y), the box-max log-probability, and a concave tangent at a strictly positive point p* ∈ B. If p_{c,j} = 0 for some cⱼ > 0, use the fallback I_max(y) = exp(g_hi(y)). Otherwise, integrate exp(min(g_y(0) + α_tan(y) t, g_hi(y))) in closed form over [0, 1].
2. **Lower integral I_min(y):** If p_{c,j} = 0 for some cⱼ > 0, use the fallback I_min(y) = 0. Otherwise split coordinates into Z = { j : min_r pⱼ(v^{(r)}) ≤ 0 or p_{c,j} = 0 } and Zᶜ, set k₀ = ∑_{j ∈ Z} cⱼ and β(y) = −min_r ∑_{j ∈ Zᶜ} cⱼ ln(pⱼ(v^{(r)}) / p_{c,j}) ≥ 0, and bound
     ∫₀¹ P_{p(t)}(y) dt ≥ P_{p_c}(y) ∫₀¹ (1 − t)^{k₀} e^{−β(y) t} dt,
   evaluated in closed form for k₀ = 0 (β ≥ 10⁻⁵) and k₀ = 1 (β > 0.1) and bounded below via Jensen's inequality P_{p_c}(y) exp(−β(y) / (k₀ + 2)) / (k₀ + 1) otherwise.
3. **Corner-coupled bound and gradient intervals:** Writing δ as a convex combination of vertex displacements δ^{(r)} yields
     UB_LMI(B) = f(u_c, μ_c) + n max_r ∑_{y ∈ ∂₁R} [ I_max(y) if δ^{(r)}·d(y) > 0 else I_min(y) ] (δ^{(r)}·d(y)),
   with every skipped tail point (p_hi(y) < p_skip, fixed at 7e-13 for k = 3 and adaptive in [7e-13, 1e-6] for k = 4, 5) explicitly charged + n n_skip p_skip Δ_max and anchor PMF truncation charged + (k − 2)(n + 1) ε_trunc. For fixed-μ boxes, using p_min(y) = P_{p_c}(y) e^{−β(y)} 1(k₀ = 0) (or 0 in the zero-anchor fallback) and p_hi(y) = exp(g_hi(y)) yields coordinate gradient enclosures [G_{lo,a}, G_{hi,a}] for monotone face collapse.

*Local scaling caveat:* On compact interior subsets bounded strictly away from all simplex faces (pⱼ ≥ ε > 0 for all j, so Z = ∅), for fixed n and box diameter h → 0, the excess above the first-order term scales as O((n² / ε) h²). Near a boundary face where j ∈ Z and cⱼ > 0, the relative integral gap can stay at least 1/2 (for example c₁ = 1 on u₁ ∈ [0, h] with anchor h / 2), although P_{p_c}(y) = O(h^{k₀}) vanishes as h → 0.

### Theorem 3 (Superset Exclusion Over a Continuous Mean Interval)
For any [μ_a, μ_b] ⊆ [0, 1], let t_max = min(p_lo(x; μ_b), p_hi(x; μ_a)) and R_sup([μ_a, μ_b]) = R_L(μ_a, t_max) ∪ R_R(μ_b, t_max). By monotonicity of p_lo and p_hi in μ, R(μ, t(x; μ)) ⊆ R_sup([μ_a, μ_b]) for every real μ ∈ [μ_a, μ_b]. Hence if sup_{μ ∈ [μ_a, μ_b], p ∈ S(μ)} P_p(X ∈ R_sup([μ_a, μ_b])) ≤ α, then γ(x; μ) ≤ α throughout [μ_a, μ_b].

### Tri-State Verdicts, Bracket Verification, and Exact vs. Numerical Boundary
- **Tri-state verdicts:** Both point and μ-box solvers return explicit status codes: `BG_STATUS_EXCLUDED (1)` (every feasible box proved UB ≤ α), `BG_STATUS_WITNESS (0)` (feasible law found with evaluated probability > α), `BG_STATUS_UNRESOLVED (2)` (minimum box width, node budget, heap capacity, or non-finite bound reached before resolution), or `BG_STATUS_ERROR (-1)`. Only `BG_STATUS_EXCLUDED` may discard a mean or mean interval. A witness for a range concerns the enlarged event R_sup. It cannot by itself establish acceptance at any particular mean.
- **Bracketed bisection and leftmost-first sweep:** Before bisecting, an unexcluded upper bracket is verified across candidate points including the equal-tail crossing μ_eq where p_lo(x; μ_eq) = p_hi(x; μ_eq) (handling high-α asymmetric cases where the sample mean is rejected). Whenever L_bisect > L_G, the leftmost-first continuous-μ sweep processes [L_G, L_bisect] without skipping narrow gaps of width ≤ tol.
- **Outer-bound caveat:** In exact real arithmetic, sound exclusions ensure L_G ≤ L_out ≤ inf A(x) whenever A(x) ≠ ∅ (and in all cases A(x) ⊆ [L_out, U_out] ⊆ I_G(x), preserving coverage ≥ 1 − α), while `BG_STATUS_UNRESOLVED` returns can only widen the interval conservatively toward I_G(x). Stopping at an unexcluded sliver of width ≤ tol does not bound the inner error inf A(x) − L_out. An independent rational audit of k = 3, n = 10, v = (0, 1/2, 1), α = 0.05 shows that 2 of the 8 sweep adjustments correspond to the verified island pair (5, 1, 4)/(4, 1, 5), whereas the remaining 6 are conservative extensions over rejected regions (exact rational upper bounds ≤ 0.048905, 0.031371, and 0.033041).
- **Exact mathematics vs. IEEE-754 implementation:** Theorems 1–3 and Lemmas 1–3 hold in exact real arithmetic. The C99 and Python library runs in IEEE-754 double precision without interval-arithmetic verification of internal quadrature or floating-point sums, applying a 10⁻¹⁰ relative outward guard (UB ≤ (1 − 10⁻¹⁰) α) on `BG_STATUS_EXCLUDED` pruning checks. To avoid inward endpoint rounding on extreme scales (such as adjacent floating-point values 1 and 1 + 2⁻⁵², or α = 10⁻¹⁴), quantile bisection returns outward brackets, upper endpoints are solved by symmetric reflection, and final affine rescaling to [v_min, v_max] uses exact rational arithmetic rounded outward to the nearest enclosing IEEE-754 double.

## 4. Comparison with Ming et al. (2026), Asymptotics, and Practical Scope

- **Comparison with Ming et al. (2026, arXiv:2607.18661v2) Proposition 4.5:** Ming et al. construct an explicit strict refinement I_M ⊆ I_G at the 95% equal-tailed level valid over all distributions on [0, 1]. On Abraham's (2026) discrete supports tested here (and all α = 0.05 supports in Table 3), I_M leaves every endpoint unchanged (0.000 width reduction): if x_{(1)} = 0 then the correction d_n(x) = 0; otherwise x_{(1)} > 0 implies vᵀ P₋ ≥ x_{(1)} (1 − P_{−,0}) with 1 − P_{−,0} ~ Beta(n, 1), so L_{1/40}(x) ≥ x_{(1)} · 0.025^{1/n} ≥ 0.1 · 0.025^{1/3} ≈ 0.02924 > 1/56 ≈ 0.01786 ≥ d_n(x) on these normalized supports (minimum positive ≥ 0.1, n ≥ 3), and reflecting x ↦ 1 − x gives the identical result for U_M(x). Constructed laws with mass well below 0.1 show strict gains: on Ming et al.'s three-point laws P_n (embedded on the five-point support {0, a_n/57, 1/57, 56/57, 1} so all methods share range [0, 1]), I_M strictly shortens the single outcome (1, n − 2, 1) and reduces expected width by 16.13 × 10⁻⁶ (−0.0020%) at n = 3, 2.51 × 10⁻⁶ (−0.0004%) at n = 5, and 0.41 × 10⁻⁶ (−0.0001%) at n = 10, whereas I_BG reduces expected width by 8.05%, 8.54%, and 4.45%.
- **Asymptotic qualification:** Under i.i.d. sampling with strictly positive variance σ² > 0, Ming et al. (2026, Theorem 5.1 and Corollary 5.2) proved that equal tails minimize the limiting Gaussian width among fixed positive tail allocations. Containment forces absolute savings to vanish. These results leave the relative gain of discrete calibration open. Outside the positive-variance regime, absolute savings still vanish as O(1/n) while relative savings need not: for Bernoulli(1) (σ² = 0) at α = 0.05, n(1 − L_G) → log 40 ≈ 3.6889 while every λ ∈ [3.6, log 40] is eventually excluded by Blaker, giving liminf relative saving ≥ 1 − 3.6 / log 40 ≈ 2.41% (exact Poisson jump limit λ* ≈ 3.5501, saving 3.76%; numerically 3.72% at n = 5,000).
- **Practical guidance:** Use Blaker–Gaffke for known discrete supports with k ∈ {2, 3, 4, 5} and small to moderate sample sizes (tested regimes: up to n = 200 for k ≤ 3, n = 40 for k = 4, and n = 30 for k = 5). Use plain Gaffke for continuous bounded data, k ≥ 6 distinct values, or large interior samples when the lower cost of Gaffke's O(k N) saddlepoint routine matters.
