import ctypes
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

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
        lib.evaluate_star_soft.argtypes = [
            ctypes.POINTER(ctypes.c_double),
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


def eval_soft(c_vec, n=256):
    lib = get_lib()
    arr = (ctypes.c_double * 23)(*c_vec)
    res = EvalResult()
    lib.evaluate_star_soft(arr, n, ctypes.byref(res))
    return res


def eval_strict(c_vec, n=1024):
    lib = get_lib()
    arr = (ctypes.c_double * 23)(*c_vec)
    res = EvalResult()
    lib.evaluate_star(arr, n, 1, ctypes.byref(res))
    return res


def unpack(x):
    c = np.empty(23, dtype=np.float64)
    c[1:] = x
    c[0] = 1.0 - float(np.dot(MULTS[1:], x))
    return c


def cmaes_worker(args):
    wid, seed, init_c, budget_sec, init_sigma, pen_scale = args
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()

    c0 = np.array(init_c, dtype=np.float64)
    c0 = c0 / float(np.dot(MULTS, c0))
    mean = c0[1:].copy()
    dim = 22

    # Scale each coordinate inversely by its orbit multiplicity so all 22 coords have balanced impact on rc!
    coord_scale = 1.0 / MULTS[1:]

    # Standard CMA-ES hyperparameters
    lam = 20
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mueff = 1.0 / np.sum(weights ** 2)

    cc = (4.0 + mueff / dim) / (dim + 4.0 + 2.0 * mueff / dim)
    cs = (mueff + 2.0) / (dim + mueff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((dim + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chiN = np.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    pc = np.zeros(dim)
    ps = np.zeros(dim)
    Cmat = np.eye(dim)
    B = np.eye(dim)
    D = np.ones(dim)
    sigma = init_sigma

    best_valid = {"C": -1.0, "c": c0.copy()}
    r0 = eval_strict(c0, n=512)
    if r0.valid:
        best_valid["C"] = r0.C

    # Dynamic penalty schedule: gently tighten over time
    gen = 0
    evals = 0
    best_soft_C = best_valid["C"]

    while time.monotonic() - t0 < budget_sec:
        elapsed_frac = (time.monotonic() - t0) / budget_sec
        # Ramp penalty smoothly from gentle to strict
        ramp = 1.0 + 15.0 * (elapsed_frac ** 2)
        w_ac = pen_scale * 20.0 * ramp
        w_en = pen_scale * 20.0 * ramp
        w_surf = pen_scale * 5.0 * ramp
        n_grid = 256 if elapsed_frac < 0.75 else 512
        ac_tgt = 1.5e-6 if elapsed_frac < 0.75 else 3.0e-6
        en_tgt = 1.5e-6 if elapsed_frac < 0.75 else 3.0e-6
        surf_tgt = 2.5e-4

        if gen % 10 == 0:
            Cmat = 0.5 * (Cmat + Cmat.T)
            eigvals, B = np.linalg.eigh(Cmat)
            eigvals = np.maximum(eigvals, 1e-18)
            D = np.sqrt(eigvals)

        zs = rng.standard_normal((lam, dim))
        ys = zs @ (B * D).T
        xs = mean[None, :] + sigma * (ys * coord_scale[None, :])

        fits = np.empty(lam)
        for i in range(lam):
            c = unpack(xs[i])
            cond = float(np.dot(MULTS, np.abs(c)))
            if cond > 950.0:
                fits[i] = 10.0 + 0.01 * (cond - 950.0)
                continue
            r = eval_soft(c, n=n_grid)
            evals += 1
            if r.fail_code != 0:
                fits[i] = 5.0 - 0.1 * min(r.C, 0.5)
                continue
            if r.valid and r.C > best_valid["C"] + 1e-7:
                rs = eval_strict(c, n=512)
                if rs.valid and rs.C > best_valid["C"]:
                    best_valid["C"] = rs.C
                    best_valid["c"] = c.copy()
            pen = 0.0
            if r.acoustic_margin < ac_tgt:
                pen += w_ac * (ac_tgt - r.acoustic_margin)
            if r.energy_margin < en_tgt:
                pen += w_en * (en_tgt - r.energy_margin)
            if r.surface_mode < surf_tgt:
                pen += w_surf * (surf_tgt - r.surface_mode)
            if r.min_mode < surf_tgt:
                pen += w_surf * (surf_tgt - r.min_mode)
            if cond > 750.0:
                pen += 1e-4 * (cond - 750.0)
            fits[i] = -r.C + pen
            if r.C > best_soft_C and pen < 0.01:
                best_soft_C = r.C

        order = np.argsort(fits)
        best_ys = ys[order[:mu]]
        best_zs = zs[order[:mu]]

        y_w = weights @ best_ys
        z_w = weights @ best_zs
        mean = mean + sigma * (y_w * coord_scale)

        ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * (B @ z_w)
        ps_norm = float(np.linalg.norm(ps))
        hsig = 1.0 if ps_norm / np.sqrt(1.0 - (1.0 - cs) ** (2 * (gen + 1))) < (1.4 + 2.0 / (dim + 1.0)) * chiN else 0.0
        pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mueff) * y_w

        rank1 = np.outer(pc, pc)
        rankmu = (best_ys.T * weights) @ best_ys
        Cmat = (1.0 - c1 - cmu) * Cmat + c1 * (rank1 + (1.0 - hsig) * cc * (2.0 - cc) * Cmat) + cmu * rankmu
        sigma = sigma * np.exp((cs / damps) * (ps_norm / chiN - 1.0))
        sigma = float(np.clip(sigma, 1e-7, 2.0))
        gen += 1

    r1024 = eval_strict(best_valid["c"], n=1024)
    return {
        "wid": wid,
        "valid1024": bool(r1024.valid),
        "C1024": r1024.C,
        "surf1024": r1024.surface_mode,
        "minz1024": r1024.min_mode,
        "ac1024": r1024.acoustic_margin,
        "en1024": r1024.energy_margin,
        "R1024": r1024.radius,
        "evals": evals,
        "gens": gen,
        "c": best_valid["c"].tolist(),
    }


def main():
    s2 = json.loads((WORK / "stage2_results.json").read_text())
    seeds = [s2[0]["c"], s2[3]["c"], s2[4]["c"]]
    # Add diverse seeds: stiff fluid + elastic variants
    c_stiff = np.zeros(23)
    c_stiff[ORBITS.index((0, 0, 0))] = 0.12
    c_stiff[ORBITS.index((1, 1, 1))] = 0.88
    seeds.append(c_stiff.tolist())

    tasks = []
    for w in range(16):
        s = seeds[w % len(seeds)]
        init_sigma = [0.008, 0.02, 0.05, 0.12][w % 4]
        pen_scale = [0.5, 1.0, 2.0, 5.0][(w // 4) % 4]
        tasks.append((w, 9000 + w, s, 90.0, init_sigma, pen_scale))

    t0 = time.monotonic()
    with mp.Pool(16) as pool:
        results = pool.map(cmaes_worker, tasks)
    dt = time.monotonic() - t0
    results.sort(key=lambda d: (d["valid1024"], d["C1024"]), reverse=True)
    print(f"\nCMA-ES 16-core finished in {dt:.1f}s. TOP 10:")
    for d in results[:10]:
        print(
            f"  w={d['wid']:2d} | valid1024={d['valid1024']} C1024={d['C1024']:.6f} "
            f"surf={d['surf1024']:.4e} minz={d['minz1024']:.4e} ac={d['ac1024']:.3e} en={d['en1024']:.3e} R={d['R1024']:.4f} evals={d['evals']}"
        )
    (WORK / "cmaes_results.json").write_text(json.dumps(results[:10], indent=2))


if __name__ == "__main__":
    main()
