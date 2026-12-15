# Problem 37 (`elastic-star-compactness`) — Strictly Hyperbolic L3 Causal & Radially Stable Elastic Star (`C = 0.39434996`)

## Result Summary

We construct a 23-orbit degree-6 symmetric polynomial hyperelastic constitutive law (`submission/star.json`, 2615 bytes) achieving a **conservative compactness of $C = 0.39434996$** (`C_4096 = 0.394351957464263`, `C_8192 = 0.394351957462730`, `C_16384 = 0.394351957462388`, `score = 41.1310`, `L3`), improving upon the 2022–2026 published literature comparator (`0.389`) and prior accepted Physics Commons submissions `#25` (`C = 0.39434526`, score `41.1202`) and `#434` (`C = 0.39430001`, score `41.0164`).

Crucially, the solution is **strictly hyperbolic and causal without any numerical shift**: across the entire `n = 16384` interior and surface, the unshifted (`tau = 0`) acoustic margin is **`+4.3904e-07 > 0`** (with minimum tangential-transverse squared speed `min c_0 = +4.3904e-07 > 0`, shifted `solver.py` margin `+5.2711e-07`).

Verified with the unmodified official `tests/check.py` (two-resolution `n = 4096, 8192` RK4 equilibrium, acoustic, and zero-frequency radial perturbation audit):

```json
{"compactness": 0.3943499574627301, "compactness_error_allowance": 2e-06, "compactness_raw": [0.3943519574642626, 0.3943519574627301], "elapsed_seconds": 2.318268, "level": 3, "message": "Independent two-resolution hyperelastic solve; numerical tolerance protocol, radial stability only. Using built-in records.", "milestone": "L3", "radial_stability_indicator": 0.00010491269601054263, "records_version": "1cbc14e4cc6c", "resolutions": [4096, 8192], "score": 41.131, "valid": true}
```

## Key Physical Diagnostics (`n = 16384` & Official Checker)

| Quantity | Value | Admitted Requirement |
| :--- | ---: | :--- |
| Conservative compactness $x$ | `0.39434996` | Exceeds `0.389` comparator & accepted `#25` (`0.39434526`) / `#434` (`0.39430001`) |
| Raw compactness (`4096` / `8192` / `16384`) | `0.394351957464` / `0.394351957463` / `0.394351957462` | `|C_4096 - C_8192| <= 1e-6` |
| Radius $R$ / Mass $M$ (`16384`) | `1.15369379` / `0.45496141` | `R < 12` |
| Radial stability indicator (`surface_mode`) | `1.049127e-04` (`16384`: `1.049128e-04`) | `> 1e-4` |
| Minimum zero-mode displacement (`min_mode`) | `0.738956` | `> 1e-4` |
| Minimum **unshifted (`tau = 0`)** acoustic margin (`16384`) | `+4.3904e-07` (`min c_0 = +4.3904e-07`) | `> 0` (strict hyperbolicity & causality) |
| Minimum shifted (`tau = 1e-7`) acoustic margin (`16384`) | `+5.2711e-07` | `>= -1e-14` |
| Minimum energy/pressure margin (`16384`) | `+3.9325e-05` | `>= -2e-7` |
| Constitutive condition ratio | `999.2001` | `<= 1000` |

## Files

- `submission/star.json`: Submitted 23-orbit degree-6 symmetric polynomial constitutive law.
- `check_output.txt`: Verbatim output from unmodified official `tests/check.py` on `submission/`.
- `scripts/`: Complete search scripts (`build_fast_eval.py`, `optimize_star.py`, `optimize_cmaes.py`–`r3.py`, `optimize_centered.py`–`r8.py`) and exact-parity C evaluator (`fast_solver.c`).
- `checkpoints/`: Full stage-by-stage optimization checkpoints (`stage2_results.json`, `cmaes_results.json`, `cmaes_r2_results.json`–`cmaes_r8_results.json`).
- `log.md`: Complete method and optimization work log.
