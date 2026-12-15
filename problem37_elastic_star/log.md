# Work Log — Problem 37 (`elastic-star-compactness`)

## Method

1. **Exact Linear Basis Precomputation**:
   - Enumerated all 23 symmetric monomial orbits $0 \le a \le b \le c$, $a+b+c \le 6$ of the rest-frame energy density $F(x_1, x_2, x_3)$.
   - Used exact rational (`fractions.Fraction`) symbolic differentiation and exact division by $(u - v)$ matching the official `solver.py` definitions to precompute the exact linear map from the 23 orbit coefficients to the 14 collapsed bivariate polynomials $(R, p_r, p_t, D, E, q_d, q_h, f_1, f_2, f_{11}, f_{12}, f_{22}, f_{23}, G)$ over the 28 distinct $(u^i v^j)$ monomials.
2. **Exact-Parity C Evaluator**:
   - Implemented the binary64 RK4 equilibrium, acoustic-tensor determinant minimization on $t \in [0, 1]$, and zero-frequency radial perturbation equations in C (`gcc -O3`, IEEE-754 compliant) and verified agreement with the official Python `solver.py` at `n = 4096` (`|C_C - C_Py| = 0.000e+00`, `|surf_C - surf_Py| = 3.33e-16`), reducing evaluation latency to ~`0.5 ms` at `n = 256`.
   - Added a soft-constraint evaluation mode that integrates to the free surface without early abort on marginal acoustic/stability violations, exposing smooth constraint margins to the optimizer.
3. **Multi-Stage Optimization**:
   - **Stage 1 (degree $\le 4$, 11 orbits, 16 CPU cores)**: Starting from stiff-fluid and shear-augmented seeds, adaptive directional/evolutionary search reached `C = 0.388918` (matching the 2022–2026 published `0.389` record) where surface acoustic margin and radial stability became active.
   - **Stage 2 (full 23 orbits, degree $\le 6$, 16 CPU cores, 90 s)**: Switched to full-covariance CMA-ES with orbit-multiplicity coordinate scaling and ramped soft-constraint penalties (`ac >= 3e-6`, `en >= 3e-6`, `surf >= 2.5e-4`, `cond <= 750`), breaking through the published record to `C = 0.393718` (`L3`, `score = 39.6801` on official `tests/check.py`).
   - **Stage 3 (full 23 orbits, 24 CPU cores, 180 s)**: Continued multi-start full-covariance CMA-ES from the top Stage 2 solutions, reaching `C_4096 = 0.394209241170` / `C_8192 = 0.394209241174` (`cond_ratio = 91.66 << 1000`, `radial_stability_indicator = 2.1389e-4 > 1e-4`).
   - **Stage 4 (high-$p_c$ basin check, 24 CPU cores, 60 s)**: Explored higher central-pressure initializations; candidates with $C > 0.40$ remained on the radially unstable branch (`surface_mode < 0`), confirming the Stage 3 candidate as our best strictly stable, causal, well-conditioned solution.
4. **Final Verification**:
   - Rounded coefficients to 12 decimal places in `submission/star.json` (2,560 bytes) and verified directly with the unmodified official `tests/check.py` (`valid: true`, `level: 3`, `milestone: "L3"`, `score: 40.8035`, `compactness: 0.39420724116959077`, `elapsed_seconds: 2.43`).

5. **Centered Symmetric-Invariant Basis Breakthrough (Stages 5–7)**:
   - Re-parameterized the 23-orbit degree-6 space in the exact invertible centered elementary symmetric invariant basis $s_1 = e_1(x-1)$, $s_2 = e_2(x-1)$, $s_3 = e_3(x-1)$ ($s_1^a s_2^b s_3^c$, $a+2b+3c \le 6$), decoupling central energy/pressure/sound-speeds (orders 0–2) from nonlinear outer-star profile shaping (orders 3–6) and eliminating raw-monomial Vandermonde ill-conditioning.
   - **Stage 5 (`optimize_centered.py`, 32 cores, 210 s)**: Climbed from `0.394229` to `0.39431562` (surpassing `#434`).
   - **Stage 6 (`optimize_centered_r5.py` + `r6.py`, 32 cores)**: Relaxed artificial condition cap from `920` toward the admitted `1000` boundary (`cond_ratio = 998.7705 <= 1000`), reaching `0.39433974` then `0.39434790` (`score = 41.1263`, surpassing `#25`).
   - **Stage 7 (`optimize_centered_r7.py`, 32 cores, 120 s)**: High-resolution (`n = 512/1024`) polish with tightened acoustic safety margin (`ac_16384 = +5.6054e-08`), reaching final conservative compactness **`0.39434804`** (`score = 41.1266`, `surface_mode = 1.047377e-04 > 1e-4`), verified on unmodified official `tests/check.py` (`4096/8192`) and independently at `n = 16384` (`C_16384 = 0.394350036102183`).

6. **Stage 8 — Strict Unshifted Hyperbolicity Polish (`optimize_centered_r8.py`, 32 cores, 150 s)**:
   - Enforced shifted `acoustic_margin >= 5.0e-7` (unshifted `tau = 0` margin `>= +4.0e-7 > 0`) throughout optimization to eliminate reliance on `solver.py`'s `+1e-7` numerical shift.
   - Achieved **`C = 0.39434996`** (`score = 41.1310`, `C_16384 = 0.394351957462388`) with **unshifted `tau = 0` acoustic margin `+4.3904e-07 > 0`** (`min c_0 = +4.3904e-07 > 0`, shifted margin `+5.2711e-07`), `surface_mode = 1.049127e-04 > 1e-4`, and `cond_ratio = 999.2001 <= 1000`.
