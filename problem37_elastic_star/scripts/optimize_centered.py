import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import optimize_cmaes as base

WORK = base.WORK
ORBITS = base.ORBITS
MULTS = base.MULTS


def build_centered_basis_matrix():
    """Exact 23x23 linear map M: c_orbit = M @ theta, where theta are coefficients of
    s1^a * s2^b * s3^c (a + 2b + 3c <= 6) with s1=e1(x-1), s2=e2(x-1), s3=e3(x-1)."""
    # Represent polynomials in (x1, x2, x3) as dict {(p1,p2,p3): coeff}
    def poly_add(A, B, scale=1.0):
        out = dict(A)
        for k, v in B.items():
            out[k] = out.get(k, 0.0) + scale * v
            if abs(out[k]) < 1e-15:
                del out[k]
        return out

    def poly_mul(A, B):
        out = {}
        for (a1, a2, a3), va in A.items():
            for (b1, b2, b3), vb in B.items():
                k = (a1 + b1, a2 + b2, a3 + b3)
                out[k] = out.get(k, 0.0) + va * vb
        return {k: v for k, v in out.items() if abs(v) > 1e-15}

    def poly_pow(A, p):
        out = {(0, 0, 0): 1.0}
        for _ in range(p):
            out = poly_mul(out, A)
        return out

    d1 = {(1, 0, 0): 1.0, (0, 0, 0): -1.0}
    d2 = {(0, 1, 0): 1.0, (0, 0, 0): -1.0}
    d3 = {(0, 0, 1): 1.0, (0, 0, 0): -1.0}

    s1 = poly_add(poly_add(d1, d2), d3)
    s2 = poly_add(poly_add(poly_mul(d1, d2), poly_mul(d1, d3)), poly_mul(d2, d3))
    s3 = poly_mul(poly_mul(d1, d2), d3)

    # All 23 (a,b,c) with a + 2b + 3c <= 6
    inv_exps = []
    for deg in range(7):
        for c in range(deg // 3 + 1):
            for b in range((deg - 3 * c) // 2 + 1):
                a = deg - 2 * b - 3 * c
                inv_exps.append((a, b, c))
    assert len(inv_exps) == 23

    # Build M[orbit_idx, inv_idx]
    M = np.zeros((23, 23), dtype=np.float64)
    orb_idx = {o: i for i, o in enumerate(ORBITS)}
    for j, (a, b, c) in enumerate(inv_exps):
        p = poly_mul(poly_mul(poly_pow(s1, a), poly_pow(s2, b)), poly_pow(s3, c))
        for mon, val in p.items():
            o = tuple(sorted(mon))
            if mon == o:
                M[orb_idx[o], j] = val

    # Verify invertibility: M[0,0] = 1, and for any theta with theta[0]=1, rc(M@theta) = 1!
    rc_vec = MULTS @ M
    assert abs(rc_vec[0] - 1.0) < 1e-12 and np.max(np.abs(rc_vec[1:])) < 1e-12
    M_inv = np.linalg.inv(M)
    # Typical scale of each s1^a s2^b s3^c along the star (|s1|~0.4, |s2|~0.15, |s3|~0.05)
    # So coordinate step scale in theta is inversely proportional to typical magnitude!
    scales = np.array([1.0 / ((0.35 ** a) * (0.12 ** b) * (0.04 ** c)) for (a, b, c) in inv_exps], dtype=np.float64)
    return M, M_inv, inv_exps, scales


M_MAT, M_INV, INV_EXPS, THETA_SCALES = build_centered_basis_matrix()


def centered_cmaes_worker(args):
    wid, seed, init_c, budget_sec, init_sigma, pen_scale, lam, cond_cap = args
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()

    c0 = np.array(init_c, dtype=np.float64)
    c0 = c0 / float(np.dot(MULTS, c0))
    theta0 = M_INV @ c0
    # theta[0] is fixed to 1.0 (central energy normalization!); optimize theta[1..22]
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
    r0 = base.eval_strict(c0, n=512)
    if r0.valid:
        best_valid["C"] = r0.C

    gen = 0
    evals = 0

    while time.monotonic() - t0 < budget_sec:
        frac = (time.monotonic() - t0) / budget_sec
        ramp = 1.0 + 30.0 * (frac ** 2)
        w_ac = pen_scale * 30.0 * ramp
        w_en = pen_scale * 30.0 * ramp
        w_surf = pen_scale * 10.0 * ramp
        n_grid = 256 if frac < 0.72 else 512
        ac_tgt = 1.2e-7 if frac < 0.72 else 2.5e-7
        en_tgt = 5.0e-7 if frac < 0.72 else 1.0e-6
        surf_tgt = 1.10e-4 if frac < 0.72 else 1.15e-4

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
            if cond > 985.0 or np.max(np.abs(c)) > 9500.0:
                fits[i] = 10.0 + 0.01 * max(0.0, cond - 985.0)
                continue
            r = base.eval_soft(c, n=n_grid)
            evals += 1
            if r.fail_code != 0:
                fits[i] = 5.0 - 0.1 * min(r.C, 0.5)
                continue
            if r.valid and r.surface_mode > 1.06e-4 and r.acoustic_margin > 5e-8 and r.C > best_valid["C"] + 1e-8:
                rs = base.eval_strict(c, n=512)
                if rs.valid and rs.surface_mode > 1.06e-4 and rs.C > best_valid["C"]:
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
            if cond > cond_cap:
                pen += 2e-4 * (cond - cond_cap)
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
        sigma = float(np.clip(sigma, 1e-9, 2.0))
        gen += 1

    r1024 = base.eval_strict(best_valid["c"], n=1024)
    return {
        "wid": wid,
        "valid1024": bool(r1024.valid),
        "C1024": r1024.C,
        "surf1024": r1024.surface_mode,
        "minz1024": r1024.min_mode,
        "ac1024": r1024.acoustic_margin,
        "en1024": r1024.energy_margin,
        "R1024": r1024.radius,
        "cond": float(np.dot(MULTS, np.abs(best_valid["c"]))),
        "evals": evals,
        "c": best_valid["c"].tolist(),
    }


def main():
    r3 = json.loads((WORK / "cmaes_r3_results.json").read_text())
    seeds = [d["c"] for d in r3[:8]]

    n_workers = 32
    tasks = []
    for w in range(n_workers):
        s = seeds[w % len(seeds)]
        init_sigma = [0.001, 0.004, 0.012, 0.035][w % 4]
        pen_scale = [0.5, 1.0, 2.0, 4.0][(w // 4) % 4]
        lam = 28 if w % 2 == 0 else 44
        cond_cap = 920.0 if w < 24 else 970.0
        tasks.append((w, 44000 + w, s, 210.0, init_sigma, pen_scale, lam, cond_cap))

    t0 = time.monotonic()
    with mp.Pool(n_workers) as pool:
        results = pool.map(centered_cmaes_worker, tasks)
    dt = time.monotonic() - t0
    results.sort(key=lambda d: (d["valid1024"], d["C1024"]), reverse=True)
    print(f"\nCentered-Invariant CMA-ES R4 32-core finished in {dt:.1f}s. TOP 10:")
    for d in results[:10]:
        print(
            f"  w={d['wid']:2d} | valid1024={d['valid1024']} C1024={d['C1024']:.8f} "
            f"surf={d['surf1024']:.4e} minz={d['minz1024']:.4e} ac={d['ac1024']:.3e} en={d['en1024']:.3e} cond={d['cond']:.1f} R={d['R1024']:.4f}"
        )
    (WORK / "cmaes_r4_results.json").write_text(json.dumps(results[:10], indent=2))


if __name__ == "__main__":
    main()
