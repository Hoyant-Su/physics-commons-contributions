# Problem 35 (`lieb-oxford-finite-n`): Direct Variational Radial-Quantile Optimization + GPU Hungarian Coupling

Constructs explicit measure-preserving $N$-electron couplings for all five benchmark cells ($N \in \{2, 3, 4, 10, 60\}$) passing the unmodified official checker (`tests/check.py`) at **Level A / L3** (`score: 33.8197`), strictly beating all five published beat lines and setting a new community record on **$N = 2$** (`1.256556971235193` vs. published `1.256328` and Issue [#768](https://github.com/OpenRSI-Foundation/physics-commons/issues/768)'s `1.25655549983324`, gain `+1.4714e-6`, enclosure width `3.91e-15`).

## Certified Results (`tests/check.py`)

| $N$ | Published Beat Line $\beta$ | Earlier Accepted [#768](https://github.com/OpenRSI-Foundation/physics-commons/issues/768) | **This Submission (Certified Lower Bound)** | Enclosure Width |
|---:|---:|---:|---:|---:|
| **2** | 1.256328 | 1.25655550 | **1.256556971235193** (**new best**) | `3.91e-15` |
| **3** | 1.2825 | 1.28632904 | **1.2845624225865488** (L3) | `2.19e-13` |
| **4** | 1.3105 | 1.31294885 | **1.311539955907068** (L3) | `2.87e-13` |
| **10** | 1.3710 | 1.37387642 | **1.371811446505914** (L3) | `4.13e-13` |
| **60** | 1.41195 | 1.42263610 | **1.4133561995645498** (L3) | `6.43e-12` |

## Method

1. **Exact $R_0 = 0$ non-uniform variational quantile optimization ($N = 2$):** Uses a symmetrically endpoint-clustered integer quantile grid ($M = 3{,}000$ pieces, $6{,}000$ density segments, $Q = 10^{10}$) with $R_0 = 0$ (eliminating artificial core depletion while keeping the closed-form $D(\rho)$ term $\sigma_0 \Delta t_0$ exact) and optimizes $\log \Delta R_k$ directly via FP64 L-BFGS with strong Wolfe line search on the exact antipodal functional $(D(\rho) - E_{ee})/\int \rho^{4/3}$.
2. **Joint alternating variational $R(t)$ + GPU Hungarian reassignment + batched Riemannian angles ($N \in \{3, 4, 10, 60\}$):** Alternates direct FP64 L-BFGS updates of the full piecewise-linear radial quantile grid $R(t)$ (using 2-point Gauss-Legendre $E_{ee}$), batched Riemannian angular minimization on $(S^2)^N$, and measure-preserving Hungarian reassignment of radial quantile cells per shell.

## Reproduction

```bash
python3 solve_lo_small.py
python3 solve_lo_all5.py submission_v2
cp submission/N2.json submission_v2/N2.json
cd /path/to/openphysics-bench/tasks/lieb-oxford-finite-n/tests
python3 -I check.py /path/to/problem35_lieb_oxford/submission
```
