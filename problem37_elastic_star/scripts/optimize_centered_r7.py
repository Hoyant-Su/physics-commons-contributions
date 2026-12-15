import json
import multiprocessing as mp
import time

import numpy as np

import optimize_centered as cen
import optimize_cmaes as base

WORK = cen.WORK
MULTS = cen.MULTS
M_MAT = cen.M_MAT
M_INV = cen.M_INV
THETA_SCALES = cen.THETA_SCALES


def r7_worker(args):
    wid, seed, init_c, budget_sec, init_sigma, pen_scale, lam = args
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()

    c0 = np.array(init_c, dtype=np.float64)
    c0 = c0 / float(np.dot(MULTS, c0))
    theta0 = M_INV @ c0
    mean = theta0[1:].copy()
    dim = 22
    coord_scale = THETA_SCALES[1:]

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
    r0 = base.eval_strict(c0, n=1024)
    if r0.valid:
        best_valid["C"] = r0.C

    gen = 0
    evals = 0

    while time.monotonic() - t0 < budget_sec:
        frac = (time.monotonic() - t0) / budget_sec
        ramp = 1.0 + 20.0 * (frac ** 2)
        w_ac = pen_scale * 50.0 * ramp
        w_en = pen_scale * 50.0 * ramp
        w_surf = pen_scale * 20.0 * ramp
        n_grid = 512
        ac_tgt = 1.5e-7
        en_tgt = 2.0e-7
        surf_tgt = 1.04e-4

        if gen % 8 == 0:
            Cmat = 0.5 * (Cmat + Cmat.T)
            eigvals, B = np.linalg.eigh(Cmat)
            eigvals = np.maximum(eigvals, 1e-18)
            D = np.sqrt(eigvals)

        zs = rng.standard_normal((lam, dim))
        ys = zs @ (B * D).T
        thetas = mean[None, :] + sigma * (ys * coord_scale[None, :])

        fits = np.empty(lam)
        for i in range(lam):
            th = np.empty(23, dtype=np.float64)
            th[0] = 1.0
            th[1:] = thetas[i]
            c = M_MAT @ th
            cond = float(np.dot(MULTS, np.abs(c)))
            if cond > 999.6 or np.max(np.abs(c)) > 9900.0:
                fits[i] = 10.0 + 0.01 * max(0.0, cond - 999.6)
                continue
            r = base.eval_soft(c, n=n_grid)
            evals += 1
            if r.fail_code != 0:
                fits[i] = 5.0 - 0.1 * min(r.C, 0.5)
                continue
            if r.valid and r.surface_mode > 1.03e-4 and r.acoustic_margin > 1.0e-7 and cond <= 999.4 and r.C > best_valid["C"] + 1e-9:
                rs = base.eval_strict(c, n=1024)
                if rs.valid and rs.surface_mode > 1.03e-4 and rs.acoustic_margin > 8.0e-8 and rs.C > best_valid["C"]:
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
            if cond > 999.2:
                pen += 5e-4 * (cond - 999.2)
            fits[i] = -r.C + pen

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
        sigma = float(np.clip(sigma, 1e-10, 0.5))
        gen += 1

    r2048 = base.eval_strict(best_valid["c"], n=2048)
    return {
        "wid": wid,
        "valid2048": bool(r2048.valid),
        "C2048": r2048.C,
        "surf2048": r2048.surface_mode,
        "minz2048": r2048.min_mode,
        "ac2048": r2048.acoustic_margin,
        "en2048": r2048.energy_margin,
        "R2048": r2048.radius,
        "cond": float(np.dot(MULTS, np.abs(best_valid["c"]))),
        "evals": evals,
        "c": best_valid["c"].tolist(),
    }


def main():
    r6 = json.loads((WORK / "cmaes_r6_results.json").read_text())
    # Seed from verified valid R6 winners: idx 1 (w=13, 0.39434790), idx 2 (w=9), idx 3 (w=17, ac=6.14e-7)
    seeds = [r6[1]["c"], r6[2]["c"], r6[3]["c"]]

    n_workers = 32
    tasks = []
    for w in range(n_workers):
        s = seeds[w % len(seeds)]
        init_sigma = [0.00005, 0.00015, 0.0004, 0.001][w % 4]
        pen_scale = [0.5, 1.0, 2.0, 4.0][(w // 4) % 4]
        lam = 28 if w % 2 == 0 else 40
        tasks.append((w, 77000 + w, s, 120.0, init_sigma, pen_scale, lam))

    t0 = time.monotonic()
    with mp.Pool(n_workers) as pool:
        results = pool.map(r7_worker, tasks)
    dt = time.monotonic() - t0
    results.sort(key=lambda d: (d["valid2048"], d["C2048"]), reverse=True)
    print(f"\nCentered-Invariant CMA-ES R7 32-core finished in {dt:.1f}s. TOP 10:")
    for d in results[:10]:
        print(
            f"  w={d['wid']:2d} | valid2048={d['valid2048']} C2048={d['C2048']:.8f} "
            f"surf={d['surf2048']:.4e} minz={d['minz2048']:.4e} ac={d['ac2048']:.3e} en={d['en2048']:.3e} cond={d['cond']:.2f} R={d['R2048']:.4f}"
        )
    (WORK / "cmaes_r7_results.json").write_text(json.dumps(results[:10], indent=2))


if __name__ == "__main__":
    main()
