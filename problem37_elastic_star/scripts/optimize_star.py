import ctypes
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BASE = Path(__file__).resolve().parent
WORK = BASE / "work"
BASIS_DATA = json.loads((WORK / "basis.json").read_text())
ORBITS = [tuple(o) for o in BASIS_DATA["orbits"]]
MULTS = np.array(BASIS_DATA["mults"], dtype=np.float64)


class EvalResult(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_int),
        ("fail_code", ctypes.c_int),
        ("C", ctypes.c_double),
        ("radius", ctypes.c_double),
        ("mass", ctypes.c_double),
        ("surface_mode", ctypes.c_double),
        ("min_mode", ctypes.c_double),
        ("acoustic_margin", ctypes.c_double),
        ("energy_margin", ctypes.c_double),
        ("maxstep", ctypes.c_double),
        ("last_r", ctypes.c_double),
        ("last_pr", ctypes.c_double),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(WORK / "libfast_solver.so"))
        lib.init_basis.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.evaluate_star.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(EvalResult),
        ]
        nkeys = len(BASIS_DATA["keys"])
        ki = (ctypes.c_int * nkeys)(*[k[0] for k in BASIS_DATA["keys"]])
        kj = (ctypes.c_int * nkeys)(*[k[1] for k in BASIS_DATA["keys"]])
        mults = (ctypes.c_double * 23)(*BASIS_DATA["mults"])
        flat = []
        for o in range(23):
            for m in range(nkeys):
                flat.extend(BASIS_DATA["basis"][o][m])
        bf = (ctypes.c_double * len(flat))(*flat)
        lib.init_basis(ki, kj, nkeys, mults, bf)
        _LIB = lib
    return _LIB


def eval_c(c_vec, n=256, audit=1):
    lib = get_lib()
    arr = (ctypes.c_double * 23)(*c_vec)
    res = EvalResult()
    lib.evaluate_star(arr, n, audit, ctypes.byref(res))
    return res


def objective_from_res(res, surf_margin=3e-4, mode_margin=3e-4, ac_margin=2e-7, en_margin=2e-7):
    """Returns scalar to MAXIMIZE. Valid stars with margins > 0 return C directly."""
    if res.valid:
        pen = 0.0
        if res.surface_mode < surf_margin:
            pen += 2.0 * (surf_margin - res.surface_mode)
        if res.min_mode < mode_margin:
            pen += 2.0 * (mode_margin - res.min_mode)
        if res.acoustic_margin < ac_margin:
            pen += 5.0 * (ac_margin - res.acoustic_margin)
        if res.energy_margin < en_margin:
            pen += 5.0 * (en_margin - res.energy_margin)
        return res.C - pen
    # Invalid: smooth-ish guide back to feasibility
    if res.fail_code <= 6:
        return -2.0 + 0.01 * res.fail_code
    # Failed during integration: reward getting further with larger C
    return -1.0 + 0.2 * min(res.C, 0.5) + 0.05 * min(res.last_r, 5.0) - (0.2 if res.fail_code in (9, 10, 11) else 0.0)


def normalize_c(c_vec):
    """Normalize so central energy rc = sum(mults * c) = 1.0."""
    rc = float(np.dot(MULTS, c_vec))
    if rc <= 1e-12:
        return None
    c_norm = c_vec / rc
    if float(np.dot(MULTS, np.abs(c_norm))) > 950.0:
        return None
    return c_norm


def run_worker(args):
    worker_id, seed, active_idx, init_c, budget_sec, n_grid = args
    rng = np.random.default_rng(seed)
    t_start = time.monotonic()

    best_c = np.array(init_c, dtype=np.float64)
    best_res = eval_c(best_c, n=n_grid, audit=1)
    best_obj = objective_from_res(best_res)

    k = len(active_idx)
    x = best_c[active_idx].copy()

    def eval_x(xv, n=n_grid):
        c = best_c.copy()
        c[active_idx] = xv
        cn = normalize_c(c)
        if cn is None:
            return -5.0, None
        r = eval_c(cn, n=n, audit=1)
        return objective_from_res(r), r

    # Adaptive evolutionary + directional pattern search + Nelder-Mead polish
    sigma = 0.08
    stagnant = 0
    evals = 0

    while time.monotonic() - t_start < budget_sec:
        # 1. Randomized multi-scale line / mutation probes (1+lambda ES)
        improved = False
        for _ in range(24):
            if rng.random() < 0.35:
                # Sparse perturbation (1-3 coordinates)
                delta = np.zeros(k)
                n_coords = int(rng.integers(1, min(4, k) + 1))
                idxs = rng.choice(k, size=n_coords, replace=False)
                delta[idxs] = rng.normal(0.0, sigma * (1.0 + 2.0 * rng.random()), size=n_coords)
            else:
                # Dense Gaussian perturbation
                delta = rng.normal(0.0, sigma, size=k)

            for sign in (1.0, -1.0):
                cand = x + sign * delta
                obj, r = eval_x(cand)
                evals += 1
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_res = r
                    c_new = best_c.copy()
                    c_new[active_idx] = cand
                    best_c = normalize_c(c_new)
                    x = best_c[active_idx].copy()
                    improved = True
                    # Line search along successful direction!
                    step_mult = 1.6
                    for _ls in range(8):
                        cand2 = x + sign * delta * step_mult
                        obj2, r2 = eval_x(cand2)
                        evals += 1
                        if obj2 > best_obj + 1e-9:
                            best_obj = obj2
                            best_res = r2
                            c_new = best_c.copy()
                            c_new[active_idx] = cand2
                            best_c = normalize_c(c_new)
                            x = best_c[active_idx].copy()
                            step_mult *= 1.6
                        else:
                            break
                    break

        if improved:
            stagnant = 0
            sigma = min(sigma * 1.15, 0.5)
        else:
            stagnant += 1
            sigma *= 0.88
            if sigma < 1e-5:
                # Powell / Nelder-Mead local polish when sigma gets tiny
                def neg_f(xv):
                    o, _ = eval_x(xv)
                    return -o

                res_nm = minimize(
                    neg_f,
                    x,
                    method="Nelder-Mead",
                    options={"maxiter": 400, "xatol": 1e-6, "fatol": 1e-7},
                )
                obj_nm, r_nm = eval_x(res_nm.x)
                if obj_nm > best_obj + 1e-9:
                    best_obj = obj_nm
                    best_res = r_nm
                    c_new = best_c.copy()
                    c_new[active_idx] = res_nm.x
                    best_c = normalize_c(c_new)
                    x = best_c[active_idx].copy()
                # Reset sigma for next restart jump
                sigma = 0.05 * (0.5 ** (stagnant % 4))

    # Re-evaluate best at n=512 and n=1024
    r512 = eval_c(best_c, n=512, audit=1)
    r1024 = eval_c(best_c, n=1024, audit=1)
    return {
        "worker_id": worker_id,
        "valid_256": bool(best_res.valid),
        "C_256": best_res.C,
        "valid_512": bool(r512.valid),
        "C_512": r512.C,
        "valid_1024": bool(r1024.valid),
        "C_1024": r1024.C,
        "surf_1024": r1024.surface_mode,
        "minz_1024": r1024.min_mode,
        "ac_1024": r1024.acoustic_margin,
        "en_1024": r1024.energy_margin,
        "radius_1024": r1024.radius,
        "evals": evals,
        "c": best_c.tolist(),
    }


def make_seeds():
    seeds = []
    # Seed 0: stiff fluid (0,0,0) + (1,1,1)
    c0 = np.zeros(23)
    c0[ORBITS.index((0, 0, 0))] = 0.2
    c0[ORBITS.index((1, 1, 1))] = 0.8
    seeds.append(normalize_c(c0))

    # Seed 1: stiff fluid + linear shear (0,0,1)
    c1 = np.zeros(23)
    c1[ORBITS.index((0, 0, 0))] = 0.15
    c1[ORBITS.index((0, 0, 1))] = 0.05
    c1[ORBITS.index((1, 1, 1))] = 0.7
    seeds.append(normalize_c(c1))

    # Seed 2: stiff fluid + quadratic shear (0,1,1) and (0,0,2)
    c2 = np.zeros(23)
    c2[ORBITS.index((0, 0, 0))] = 0.2
    c2[ORBITS.index((0, 1, 1))] = 0.05
    c2[ORBITS.index((0, 0, 2))] = 0.05
    c2[ORBITS.index((1, 1, 1))] = 0.5
    seeds.append(normalize_c(c2))

    # Seed 3: higher-pressure stiff fluid
    c3 = np.zeros(23)
    c3[ORBITS.index((0, 0, 0))] = 0.05
    c3[ORBITS.index((1, 1, 1))] = 0.95
    seeds.append(normalize_c(c3))

    return seeds


def main():
    n_workers = 16
    print(f"Starting Stage 1 (degree<=4, 11 orbits) with {n_workers} workers for 35s...")
    deg4_idx = [i for i, o in enumerate(ORBITS) if sum(o) <= 4]
    deg6_idx = list(range(23))
    base_seeds = make_seeds()

    tasks1 = []
    for w in range(n_workers):
        s = base_seeds[w % len(base_seeds)].copy()
        tasks1.append((w, 1000 + w, deg4_idx, s, 35.0, 256))

    with mp.Pool(n_workers) as pool:
        res1 = pool.map(run_worker, tasks1)

    res1.sort(key=lambda d: (d["valid_1024"], d["C_1024"]), reverse=True)
    print("\n=== STAGE 1 TOP 5 (degree<=4) ===")
    for d in res1[:5]:
        print(
            f"  w={d['worker_id']:2d} | valid1024={d['valid_1024']} C1024={d['C_1024']:.6f} "
            f"surf={d['surf_1024']:.4e} ac={d['ac_1024']:.3e} en={d['en_1024']:.3e} R={d['radius_1024']:.4f} evals={d['evals']}"
        )

    # Stage 2: Lift top Stage 1 solutions into full 23-orbit degree-6 space!
    print(f"\nStarting Stage 2 (full 23 orbits, degree<=6) with {n_workers} workers for 60s...")
    top_seeds = [np.array(d["c"], dtype=np.float64) for d in res1[:6]]
    tasks2 = []
    for w in range(n_workers):
        s = top_seeds[w % len(top_seeds)].copy()
        tasks2.append((w, 2000 + w, deg6_idx, s, 60.0, 256))

    with mp.Pool(n_workers) as pool:
        res2 = pool.map(run_worker, tasks2)

    res2.sort(key=lambda d: (d["valid_1024"], d["C_1024"]), reverse=True)
    print("\n=== STAGE 2 TOP 5 (full 23 orbits, degree<=6) ===")
    for d in res2[:5]:
        print(
            f"  w={d['worker_id']:2d} | valid1024={d['valid_1024']} C1024={d['C_1024']:.6f} "
            f"surf={d['surf_1024']:.4e} ac={d['ac_1024']:.3e} en={d['en_1024']:.3e} R={d['radius_1024']:.4f} evals={d['evals']}"
        )

    (WORK / "stage2_results.json").write_text(json.dumps(res2[:8], indent=2))
    print("Saved top candidates to work/stage2_results.json")


if __name__ == "__main__":
    main()
