import json
import multiprocessing as mp
import time

import numpy as np

import optimize_centered as cen

WORK = cen.WORK
MULTS = cen.MULTS


def main():
    r4 = json.loads((WORK / "cmaes_r4_results.json").read_text())
    seeds = [d["c"] for d in r4[:4]]

    n_workers = 32
    tasks = []
    for w in range(n_workers):
        s = seeds[0] if w < 20 else seeds[w % len(seeds)]
        init_sigma = [0.0004, 0.0015, 0.005, 0.015][w % 4]
        pen_scale = [0.5, 1.0, 2.0, 4.0][(w // 4) % 4]
        lam = 28 if w % 2 == 0 else 44
        cond_cap = 992.0 if w < 24 else 997.0
        tasks.append((w, 55000 + w, s, 210.0, init_sigma, pen_scale, lam, cond_cap))

    t0 = time.monotonic()
    with mp.Pool(n_workers) as pool:
        results = pool.map(cen.centered_cmaes_worker, tasks)
    dt = time.monotonic() - t0
    results.sort(key=lambda d: (d["valid1024"], d["C1024"]), reverse=True)
    print(f"\nCentered-Invariant CMA-ES R5 32-core finished in {dt:.1f}s. TOP 10:")
    for d in results[:10]:
        print(
            f"  w={d['wid']:2d} | valid1024={d['valid1024']} C1024={d['C1024']:.8f} "
            f"surf={d['surf1024']:.4e} minz={d['minz1024']:.4e} ac={d['ac1024']:.3e} en={d['en1024']:.3e} cond={d['cond']:.1f} R={d['R1024']:.4f}"
        )
    (WORK / "cmaes_r5_results.json").write_text(json.dumps(results[:10], indent=2))


if __name__ == "__main__":
    main()
