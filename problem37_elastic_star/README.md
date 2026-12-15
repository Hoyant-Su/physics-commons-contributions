# Problem 37 (`elastic-star-compactness`) — New Record L3 Causal & Radially Stable Elastic Star (`C = 0.39434804`)

## Result Summary

We construct a 23-orbit degree-6 symmetric polynomial hyperelastic constitutive law (`submission/star.json`, 2615 bytes) achieving a **conservative compactness of $C = 0.39434804$** (`C_4096 = 0.394350036103950`, `C_8192 = 0.394350036102542`, `C_16384 = 0.394350036102183`), setting a **new best record for Problem 37** above both the 2022–2026 published literature comparator (`0.389`) and prior accepted Physics Commons submissions `#25` (`C = 0.39434526`, score `41.1202`) and `#434` (`C = 0.39430001`, score `41.0164`).

Verified with the unmodified official `tests/check.py` (two-resolution `n = 4096, 8192` RK4 equilibrium, acoustic, and zero-frequency radial perturbation audit):

```json
{"compactness": 0.3943480361025421, "compactness_error_allowance": 2e-06, "compactness_raw": [0.3943500361039502, 0.3943500361025421], "elapsed_seconds": 2.432775, "level": 3, "message": "Independent two-resolution hyperelastic solve; numerical tolerance protocol, radial stability only. Using built-in records.", "milestone": "L3", "radial_stability_indicator": 0.00010473770306933324, "records_version": "1cbc14e4cc6c", "resolutions": [4096, 8192], "score": 41.1266, "valid": true}
```

## Key Physical Diagnostics (`n = 16384` & Official Checker)

| Quantity | Value | Admitted Requirement |
| :--- | ---: | :--- |
| Conservative compactness $x$ | `0.39434804` | Exceeds `#25` (`0.39434526`) & `0.389` (`L3`, `score = 41.1266`) |
| Raw compactness (`4096` / `8192` / `16384`) | `0.394350036104` / `0.394350036103` / `0.394350036102` | `|C_4096 - C_8192| <= 1e-6` |
| Radius $R$ / Mass $M$ (`16384`) | `1.15466998` / `0.45534415` | `R < 12` |
| Radial stability indicator (`surface_mode`) | `1.047377e-04` (`16384`: `1.047378e-04`) | `> 1e-4` |
| Minimum zero-mode displacement (`min_mode`) | `0.736343` | `> 1e-4` |
| Minimum acoustic margin (`16384`) | `+5.6054e-08` | `>= -1e-14` |
| Minimum energy/pressure margin (`16384`) | `+3.8933e-05` | `>= -2e-7` |
| Constitutive condition ratio | `998.7705` | `<= 1000` |

## Files

- `submission/star.json`: Submitted 23-orbit degree-6 symmetric polynomial constitutive law.
- `check_output.txt`: Verbatim output from unmodified official `tests/check.py` on `submission/`.
- `scripts/`: Complete search scripts (`build_fast_eval.py`, `optimize_star.py`, `optimize_cmaes.py`, `optimize_cmaes_r2.py`, `optimize_cmaes_r3.py`, `optimize_centered.py`, `optimize_centered_r5.py`–`r7.py`) and exact-parity C evaluator (`fast_solver.c`).
- `checkpoints/`: Full stage-by-stage optimization checkpoints (`stage2_results.json`, `cmaes_results.json`, `cmaes_r2_results.json`–`cmaes_r7_results.json`).
- `log.md`: Complete method and optimization work log.
