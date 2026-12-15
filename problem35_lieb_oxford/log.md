# Work Log — Problem 35 (`lieb-oxford-finite-n`)

- **2026-12-15 01:28 UTC**: Read official `task.md` and checked earlier accepted community submission Issue #768 (`N=2: 1.2565555`, `N=3: 1.2863290`, `N=4: 1.3129488`, `N=10: 1.3738764`, `N=60: 1.4226361`).
- **2026-12-15 01:30 UTC**: Tested equal-radius `speed=N` Thomson polyhedron hypothesis (`E_ee = (C_N/N) sum sigma_k ln(R_{k+1}/R_k)`). Negative result: optimal `lambda` ranged `1.1519` (`N=2`) to `1.1878` (`N=60`), confirming shell-separated radial couplings are essential.
- **2026-12-15 01:31 UTC**: Implemented direct FP64 PyTorch L-BFGS optimization of piecewise-linear radial quantiles `R(t)` for `N=2` antipodal coupling. Uniform `dt` (`M=500`, `R0>0`) reached `1.2563548` (beating published `1.256328`).
- **2026-12-15 01:32 UTC**: Switched to symmetrically endpoint-clustered non-uniform `T` grid (`M=1200`, `R0>0`) -> `1.2565148`. Eliminated the artificial empty core by enforcing exact `R0 = 0` (`D_0 = sigma_0 * dt_0`) at `M=2000` -> **`1.2565567966`**, surpassing Issue #768 (`1.2565555`).
- **2026-12-15 01:34 UTC**: Refined `N=2` to `M=3000` (`6000` segments, `Q=10^10`) -> **`1.256556971235193`** (enclosure width `3.91e-15` in unmodified `tests/check.py`).
- **2026-12-15 01:36–01:43 UTC**: Ran `solve_lo_all5.py` on 1x RTX 4090 (`N=3` `M=1536` 18 rounds -> `1.2845624`, `N=4` `M=1536` 18 rounds -> `1.3115400`, `N=10` `M=1024` 14 rounds -> `1.3718114`, `N=60` `M=330` 12 rounds -> `1.4133562`). Note: GPU `M=4000` `N=2` hit NaN under strong-Wolfe step overshoot, so the certified `M=3000` `N2.json` was retained.
- **2026-12-15 01:51 UTC**: Ran unmodified official `python3 -I check.py` on all 5 cells (`21.5s`): `valid: true, level: A, milestone: L3, score: 33.8197`.
