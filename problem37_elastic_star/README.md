# Problem 37 (`elastic-star-compactness`) — Certified L3 Causal & Radially Stable Elastic Star

## Result Summary

We construct a 23-orbit degree-6 symmetric polynomial hyperelastic constitutive law (`submission/star.json`, 2,560 bytes) achieving a **conservative compactness of $C = 0.39420724$** (`C_4096 = 0.394209241169591`, `C_8192 = 0.394209241173600`, resolution agreement `4.01e-12`), exceeding the 2022–2026 published stable causal elastic star record (`0.389`, Alho et al., *Phys. Rev. D* 106, L041502 (2022); confirmed in *Phys. Rev. D* (Nov 2026)) by **`+0.005207`** (over $10\times$ the `0.0005` published-precision allowance).

Verified with the unmodified official `tests/check.py` (two-resolution `n = 4096, 8192` RK4 equilibrium, acoustic, and zero-frequency radial perturbation audit):

```json
{"compactness": 0.39420724116959077, "compactness_error_allowance": 2e-06, "compactness_raw": [0.3942092411695908, 0.3942092411735996], "elapsed_seconds": 2.425547, "level": 3, "message": "Independent two-resolution hyperelastic solve; numerical tolerance protocol, radial stability only. Using built-in records.", "milestone": "L3", "radial_stability_indicator": 0.0002138882507245897, "records_version": "1cbc14e4cc6c", "resolutions": [4096, 8192], "score": 40.8035, "valid": true}
```

## Key Physical Diagnostics (`n = 8192`)

| Quantity | Value | Admitted Requirement |
| :--- | ---: | :--- |
| Raw compactness $C = M/R$ (`4096` / `8192`) | `0.394209241170` / `0.394209241174` | `|C_4096 - C_8192| <= 1e-6` (actual `4.01e-12`) |
| Conservative compactness $x$ | `0.394207241170` | `L3 > 0.3895` (`score = 40.8035`) |
| Radius $R$ / Mass $M$ | `1.158311` / `0.456617` | `R < 12` |
| Radial stability indicator (`surface_mode`) | `2.1389e-4` | `> 1e-4` |
| Minimum zero-mode displacement (`min_mode`) | `0.706183` | `> 1e-4` (no radial nodes) |
| Minimum acoustic margin (all directions & $r$) | `+9.451e-7` | `>= -1e-14` |
| Minimum energy/pressure margin | `+5.677e-5` | `>= -2e-7` |
| Center state ($r \to 0$) | $\rho = 1$, $p_r = p_t = 0.323386$, $u = v = 1$ | $p_c > 10^{-8}$, DEC satisfied |
| Surface state ($r = R$) | $\rho = 0.849965$, $p_r = 3.39 \times 10^{-14}$, $p_t = 0.368344$, $u = 0.4941$, $v = 1.2002$ | $u, v \in [0.0025, 16]$ |
| Constitutive condition ratio $\sum |c_{\text{full}}| / F(1,1,1)$ | `91.6638` | `<= 1000` |

## Prior Physics Commons Context

This submission is an independent L3 improvement over the published 2022–2026 literature comparator (`0.389`). Earlier accepted Physics Commons submissions [#25](https://github.com/OpenRSI-Foundation/physics-commons/issues/25) (`C = 0.39434526`, score `41.1202`) and [#434](https://github.com/OpenRSI-Foundation/physics-commons/issues/434) (`C = 0.39430001`, score `41.0164`) achieved higher compactness in the same degree-6 class; all search code, C evaluator source, and optimization checkpoints in this folder were generated independently from scratch.

## Files
- `scripts/`: Complete search scripts (`build_fast_eval.py`, `optimize_star.py`, `optimize_cmaes.py`, `optimize_cmaes_r2.py`) and exact-parity C evaluator (`fast_solver.c`).
- `checkpoints/`: Optimization checkpoints from Stages 1–3 (`stage2_results.json`, `cmaes_results.json`, `cmaes_r2_results.json`).

- `submission/star.json`: Submitted 23-orbit degree-6 symmetric polynomial constitutive law (2,560 bytes).
- `check_output.txt`: Verbatim output from unmodified official `tests/check.py` on `submission/`.
- `log.md`: Method and optimization work log.

## Reproduction

```bash
python3 /path/to/openphysics-bench/tasks/elastic-star-compactness/tests/check.py submission
```
