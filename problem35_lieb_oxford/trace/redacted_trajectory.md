# Redacted Research Trajectory — Problem 35 (`lieb-oxford-finite-n`)

All personal paths, tokens, and host details have been removed. Timestamps are UTC.

1. **`2026-12-15T01:28:10Z` — Task & prior-art check**: Read official `lieb-oxford-finite-n/environment/task/task.md` and inspected Issue #768 (`N=2: 1.25655550`, `N=3: 1.28632904`, `N=4: 1.31294885`, `N=10: 1.37387642`, `N=60: 1.42263610`).
2. **`2026-12-15T01:30:15Z` — Hypothesis 1 (rejected)**: Evaluated closed-form `speed=N` equal-radius Thomson polyhedron couplings for `N in {2,3,4,10,60}` via `scipy.optimize.minimize(L-BFGS-B)`. Obtained `1.15194, 1.14991, 1.16917, 1.17851, 1.18785` — strictly worse than shell-separated couplings.
3. **`2026-12-15T01:31:20Z` — Hypothesis 2 (N=2 variational quantile L-BFGS)**: Implemented exact analytic closed-form `D(rho)`, `I(rho)`, and antipodal `E_ee` in PyTorch FP64. Initial `M=500` uniform grid with `R_0 > 0` reached `1.2563547975` (> published `1.256328`).
4. **`2026-12-15T01:31:55Z` — Refinement 1 (endpoint-clustered grid)**: Replaced uniform `T` with cosine-clustered symmetric grid (`M=1200`, `Q=10^9`, `R_0 > 0`) -> jumped to `1.2565148302`.
5. **`2026-12-15T01:32:31Z` — Breakthrough (`R_0 = 0` exact core)**: Removed artificial empty core by setting `R_0 = 0` with exact first-segment contribution `D_0 = sigma_0 * dt_0` at `M=2000` -> **`1.2565567966`** (strictly beating Issue #768's `1.2565555`).
6. **`2026-12-15T01:34:56Z` — Production `N=2` (`M=3000`) & small-N prototype**: Ran `solve_lo_small.py`; `N=2` reached **`1.2565569712`** (`83.6s`). Verified with unmodified `python3 -I check.py`: `certified ratio >= 1.256556971235193` (enclosure width `3.91e-15`).
7. **`2026-12-15T01:36:18Z` – `01:43:01Z` — Full 5-cell GPU run (`solve_lo_all5.py`, 1x RTX 4090)**: Executed joint variational `R(t)` + batched Riemannian angular optimization + GPU Hungarian reassignment for `N=3` (`1.2845624`), `N=4` (`1.3115400`), `N=10` (`1.3718114`), `N=60` (`1.4133562`). Combined with verified `M=3000` `N2.json`.
8. **`2026-12-15T01:51:12Z` — Final official certification**: Ran unmodified `python3 -I check.py` on all 5 files (`21.5s` wall time): `{"valid": true, "level": "A", "milestone": "L3", "score": 33.8197}`.
