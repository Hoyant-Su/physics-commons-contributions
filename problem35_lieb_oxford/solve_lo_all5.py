#!/usr/bin/env python3
"""
Full 5-cell (N = 2, 3, 4, 10, 60) GPU-accelerated joint variational R(t) +
measure-preserving Hungarian-reassignment + Riemannian optimal-angle solver
for OpenPhysics-Bench Problem 35 (lieb-oxford-finite-n).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


C_I = 3.0 * ((4.0 * math.pi) ** (-1.0 / 3.0))
GL_NODES = (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0))


def build_symmetric_u_grid(M: int, Q: int = 10_000_000_000, cluster: float = 0.7) -> np.ndarray:
    s = np.linspace(0.0, 1.0, M + 1)
    u = 0.5 - 0.5 * np.cos(math.pi * s)
    if cluster > 0:
        u = (1.0 - cluster) * u + cluster * (0.5 - 0.5 * np.cos(math.pi * u))
    U = np.round(u * Q).astype(np.int64)
    U[0] = 0
    for i in range(1, M + 1):
        if U[i] <= U[i - 1]:
            U[i] = U[i - 1] + 1
    U[-1] = Q
    return U


def solve_n2(out_dir: Path, device: torch.device, M: int = 4000) -> dict:
    t0 = time.time()
    Q = 10_000_000_000
    U_int = build_symmetric_u_grid(M, Q=Q, cluster=0.75)
    T_int = np.concatenate([U_int, 2 * Q - U_int[-2::-1]])
    t = torch.tensor(T_int / Q, dtype=torch.float64, device=device)
    dt = torch.diff(t)
    du = dt[:M]

    r_init = (t / 2.0) ** 0.5 * (1.0 + 4.0 * (t / 2.0) ** 2)
    log_dR = torch.log(torch.diff(r_init).clamp(min=1e-9)).clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [log_dR], lr=1.0, max_iter=1500, history_size=80,
        line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16
    )

    def eval_lam():
        dR = torch.exp(log_dR)
        R = torch.cat([torch.zeros(1, dtype=torch.float64, device=device), torch.cumsum(dR, dim=0)])
        sigma = dt / dR
        D = sigma[0] * dt[0] + torch.sum(sigma[1:] * ((t[1:-1] - sigma[1:] * R[1:-1]) * torch.log(R[2:] / R[1:-1]) + dt[1:]))
        I = C_I * torch.sum((sigma ** (4.0 / 3.0)) * (R[1:] ** (1.0 / 3.0) - R[:-1] ** (1.0 / 3.0)))
        R_rev = torch.flip(R, dims=[0])
        S0 = R[:M] + R_rev[:M]
        S1 = R[1:M+1] + R_rev[1:M+1]
        diff_S = S1 - S0
        inv_mean = torch.where(torch.abs(diff_S) > 1e-10 * S0, torch.log(S1 / S0) / diff_S, 2.0 / (S0 + S1))
        E_ee = torch.sum(du * inv_mean)
        return (D - E_ee) / I, R

    def closure():
        opt.zero_grad()
        lam, _ = eval_lam()
        loss = -lam
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)

    lam_t, R_t = eval_lam()
    lam = float(lam_t.item())
    R_np = R_t.detach().cpu().numpy()
    R_np = R_np * (50.0 / float(R_np[-1]))
    R_np[0] = 0.0

    payload = {
        "N": 2,
        "Q": int(Q),
        "T": [int(x) for x in T_int],
        "R": [0.0] + [float(f"{x:.15g}") for x in R_np[1:]],
        "U": [int(x) for x in U_int],
        "start": [[int(U_int[k]), int(2 * Q - U_int[k])] for k in range(M)],
        "speed": [[1, -1] for _ in range(M)],
        "dirs": [[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] for _ in range(M)],
        "note": f"Non-uniform R0=0 variational L-BFGS (M={M})",
    }
    (out_dir / "N2.json").write_text(json.dumps(payload), encoding="utf-8")
    print(f"[N=2] lambda={lam:.10f} (M={M}, {time.time()-t0:.1f}s)", flush=True)
    return {"N": 2, "lambda": lam, "M": M}


def fibonacci_dirs(N: int) -> np.ndarray:
    i = np.arange(N, dtype=np.float64)
    ga = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - 2.0 * (i + 0.5) / N
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    th = ga * i
    d = np.stack([r * np.cos(th), r * np.sin(th), z], axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d


def optimize_angles_batched_gpu(
    r_mid: np.ndarray,
    dirs_init: np.ndarray,
    device: torch.device,
    steps: int = 250,
    lr: float = 0.08,
) -> np.ndarray:
    """
    Batched Riemannian Adam + cosine decay for M independent N-electron angular configurations on GPU.
    r_mid: (M, N), dirs_init: (M, N, 3).
    """
    M, N = r_mid.shape
    r_t = torch.tensor(r_mid, dtype=torch.float64, device=device)  # (M, N)
    d = torch.tensor(dirs_init, dtype=torch.float64, device=device)
    d = d / torch.linalg.norm(d, dim=-1, keepdim=True)
    d.requires_grad_(True)

    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)  # (1, N, N)
    opt = torch.optim.Adam([d], lr=lr)

    for step in range(steps):
        opt.zero_grad()
        dn = d / torch.linalg.norm(d, dim=-1, keepdim=True)
        pos = r_t.unsqueeze(-1) * dn  # (M, N, 3)
        diff = pos[:, :, None, :] - pos[:, None, :, :]  # (M, N, N, 3)
        dist2 = (diff * diff).sum(dim=-1)
        dist2 = dist2.masked_fill(eye, 1.0)
        inv_r = torch.rsqrt(dist2.clamp(min=1e-22)).masked_fill(eye, 0.0)
        loss = 0.5 * inv_r.sum()
        loss.backward()
        # Project gradient to tangent space
        with torch.no_grad():
            g = d.grad
            d.grad = g - (g * dn).sum(dim=-1, keepdim=True) * dn
        opt.step()
        with torch.no_grad():
            d.data = d.data / torch.linalg.norm(d.data, dim=-1, keepdim=True)
        if step == steps // 2:
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.2
        elif step == (3 * steps) // 4:
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.04

    return d.detach().cpu().numpy()


def solve_general_n_gpu(
    N: int,
    out_dir: Path,
    device: torch.device,
    M: int,
    rounds: int = 16,
    lbfgs_per_round: int = 500,
    angle_steps: int = 240,
) -> dict:
    """
    Joint variational R(t) + measure-preserving Hungarian reassignment + batched GPU angular
    optimization for N in {3, 4, 10, 60}.
    """
    t0 = time.time()
    Q = M
    T_int = np.arange(0, N * M + 1, dtype=np.int64)
    U_int = np.arange(0, M + 1, dtype=np.int64)
    t = torch.tensor(T_int / Q, dtype=torch.float64, device=device)
    dt = torch.full((N * M,), 1.0 / M, dtype=torch.float64, device=device)
    du = 1.0 / M

    # Initial SGS coupling
    perm = np.zeros((N, M), dtype=np.int64)
    sgn = np.ones((N, M), dtype=np.int64)
    for i in range(N):
        if i % 2 == 0:
            perm[i] = np.arange(M)
            sgn[i] = 1
        else:
            perm[i] = np.arange(M - 1, -1, -1)
            sgn[i] = -1

    # Initial smooth R(t)
    r_init = (t / N) ** 0.55 * (1.0 + 4.5 * (t / N) ** 2) * (N ** 0.35)
    log_dR = torch.log(torch.diff(r_init).clamp(min=1e-8)).clone().detach().requires_grad_(True)

    # Initial directions
    base_d = fibonacci_dirs(N)
    if N == 3:
        base_d = np.array([[1.0, 0.0, 0.0], [-0.5, math.sqrt(3)/2, 0.0], [-0.5, -math.sqrt(3)/2, 0.0]])
    elif N == 4:
        base_d = np.array([
            [1.0, 0.0, 0.0],
            [-1/3, math.sqrt(8/9), 0.0],
            [-1/3, -math.sqrt(2/9), math.sqrt(2/3)],
            [-1/3, -math.sqrt(2/9), -math.sqrt(2/3)],
        ])
    dirs = np.broadcast_to(base_d[None, :, :], (M, N, 3)).copy()
    eye_n = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)

    def get_cell_endpoints(R_arr: np.ndarray):
        r0 = np.zeros((M, N), dtype=np.float64)
        r1 = np.zeros((M, N), dtype=np.float64)
        for i in range(N):
            b = i * M + perm[i]
            ra = R_arr[b]
            rb = R_arr[b + 1]
            r0[:, i] = np.where(sgn[i] == 1, ra, rb)
            r1[:, i] = np.where(sgn[i] == 1, rb, ra)
        return r0, r1

    # Warm-up angles once
    R_np = np.concatenate([[0.0], np.cumsum(np.exp(log_dR.detach().cpu().numpy()))])
    r0_np, r1_np = get_cell_endpoints(R_np)
    dirs = optimize_angles_batched_gpu(0.5 * (r0_np + r1_np), dirs, device, steps=angle_steps)

    best_lam = -1.0
    best_state = None

    for rnd in range(rounds):
        perm_t = torch.tensor(perm, dtype=torch.long, device=device)  # (N, M)
        sgn_pos = torch.tensor(sgn == 1, dtype=torch.bool, device=device)  # (N, M)
        dirs_t = torch.tensor(dirs, dtype=torch.float64, device=device)  # (M, N, 3)
        # Precompute (M, N, N) cosine matrix
        cos_mat = torch.einsum("mik,mjk->mij", dirs_t, dirs_t)

        # Build index tensors for vectorized gather: (M, N)
        shell_offsets = (torch.arange(N, device=device)[:, None] * M + perm_t).T  # (M, N)
        sgn_pos_T = sgn_pos.T  # (M, N)

        opt = torch.optim.LBFGS(
            [log_dR], lr=1.0, max_iter=lbfgs_per_round, history_size=50,
            line_search_fn="strong_wolfe", tolerance_grad=1e-13, tolerance_change=1e-15
        )

        def eval_lam():
            dR = torch.exp(log_dR)
            R = torch.cat([torch.zeros(1, dtype=torch.float64, device=device), torch.cumsum(dR, dim=0)])
            sigma = dt / dR
            D = sigma[0] * dt[0] + torch.sum(sigma[1:] * ((t[1:-1] - sigma[1:] * R[1:-1]) * torch.log(R[2:] / R[1:-1]) + dt[1:]))
            I = C_I * torch.sum((sigma ** (4.0 / 3.0)) * (R[1:] ** (1.0 / 3.0) - R[:-1] ** (1.0 / 3.0)))

            ra = R[shell_offsets]      # (M, N)
            rb = R[shell_offsets + 1]  # (M, N)
            rs = torch.where(sgn_pos_T, ra, rb)
            re = torch.where(sgn_pos_T, rb, ra)
            r_gl0 = rs + GL_NODES[0] * (re - rs)  # (M, N)
            r_gl1 = rs + GL_NODES[1] * (re - rs)  # (M, N)

            # Pairwise distances at GL0 and GL1
            d2_0 = (r_gl0[:, :, None] ** 2 + r_gl0[:, None, :] ** 2 - 2.0 * r_gl0[:, :, None] * r_gl0[:, None, :] * cos_mat).masked_fill(eye_n, 1.0)
            d2_1 = (r_gl1[:, :, None] ** 2 + r_gl1[:, None, :] ** 2 - 2.0 * r_gl1[:, :, None] * r_gl1[:, None, :] * cos_mat).masked_fill(eye_n, 1.0)
            inv0 = torch.rsqrt(d2_0.clamp(min=1e-24)).masked_fill(eye_n, 0.0)
            inv1 = torch.rsqrt(d2_1.clamp(min=1e-24)).masked_fill(eye_n, 0.0)
            E_ee = (0.25 * du) * (inv0.sum() + inv1.sum())
            return (D - E_ee) / I, R

        def closure():
            opt.zero_grad()
            lam, _ = eval_lam()
            loss = -lam
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            lam_t, R_t = eval_lam()
            lam_val = float(lam_t.item())
            R_np = R_t.cpu().numpy()

        if lam_val > best_lam:
            best_lam = lam_val
            best_state = (R_np.copy(), perm.copy(), sgn.copy(), dirs.copy())

        print(f"[N={N:2d} rnd {rnd+1:2d}/{rounds}] lambda={lam_val:.10f} (best={best_lam:.10f}, {time.time()-t0:.1f}s)", flush=True)

        if rnd == rounds - 1:
            break

        # Step B: Optimize angles on GPU
        r0_np, r1_np = get_cell_endpoints(R_np)
        rmid = 0.5 * (r0_np + r1_np)
        dirs = optimize_angles_batched_gpu(rmid, dirs, device, steps=angle_steps, lr=0.04)

        # Step C: Measure-preserving Hungarian reassignment per shell (vectorized on GPU!)
        # For N=60, sweep 15 random shells per round; for N<=10 sweep all shells 1..N-1
        rng_sh = np.random.default_rng(20261215 + N * 100 + rnd)
        shells_to_opt = list(range(1, N)) if N <= 10 else rng_sh.choice(np.arange(1, N), size=20, replace=False).tolist()
        rmid_t = torch.tensor(rmid, dtype=torch.float64, device=device)  # (M, N)
        dirs_t = torch.tensor(dirs, dtype=torch.float64, device=device)
        cos_mat = torch.einsum("mik,mjk->mij", dirs_t, dirs_t)  # (M, N, N)

        for target_i in shells_to_opt:
            cell_r = torch.tensor(
                0.5 * (R_np[target_i * M : (target_i + 1) * M] + R_np[target_i * M + 1 : (target_i + 1) * M + 1]),
                dtype=torch.float64, device=device
            )  # (M,)
            # Cost matrix (M pieces x M cells)
            other_mask = [j for j in range(N) if j != target_i]
            rj = rmid_t[:, other_mask]          # (M, N-1)
            cj = cos_mat[:, target_i, other_mask]  # (M, N-1)
            # Chunk over cells to keep VRAM tiny
            cost = torch.zeros((M, M), dtype=torch.float64, device=device)
            # (M, 1, N-1) vs (1, M, 1) -> chunk c in blocks of 128
            for c0 in range(0, M, 128):
                c1 = min(M, c0 + 128)
                rc = cell_r[c0:c1][None, :, None]  # (1, B, 1)
                d2 = rc * rc + rj[:, None, :] ** 2 - 2.0 * rc * rj[:, None, :] * cj[:, None, :]
                cost[:, c0:c1] = torch.rsqrt(d2.clamp(min=1e-24)).sum(dim=-1)
            _, col_ind = linear_sum_assignment(cost.cpu().numpy())
            perm[target_i] = col_ind
            # Update rmid_t for target_i
            rmid_t[:, target_i] = cell_r[col_ind]

        # Re-polish angles after Hungarian reassignment
        r0_np, r1_np = get_cell_endpoints(R_np)
        dirs = optimize_angles_batched_gpu(0.5 * (r0_np + r1_np), dirs, device, steps=angle_steps // 2, lr=0.03)

    # Save best state
    R_best, perm_best, sgn_best, dirs_best = best_state
    R_best = R_best * (50.0 / float(R_best[-1]))
    R_best[0] = 0.0

    starts = []
    speeds = []
    for k in range(M):
        st_row = []
        sp_row = []
        for i in range(N):
            c = int(perm_best[i, k])
            s = int(sgn_best[i, k])
            st_row.append(int(i * M + c) if s == 1 else int(i * M + c + 1))
            sp_row.append(s)
        starts.append(st_row)
        speeds.append(sp_row)

    payload = {
        "N": N,
        "Q": int(Q),
        "T": [int(x) for x in T_int],
        "R": [0.0] + [float(f"{x:.15g}") for x in R_best[1:]],
        "U": [int(x) for x in U_int],
        "start": starts,
        "speed": speeds,
        "dirs": [[[float(f"{v:.15g}") for v in dirs_best[k, i]] for i in range(N)] for k in range(M)],
        "note": f"Joint variational R(t) + GPU Hungarian reassignment + batched angles (M={M})",
    }
    (out_dir / f"N{N}.json").write_text(json.dumps(payload), encoding="utf-8")
    print(f"=== SAVED N={N}: best lambda={best_lam:.10f} ({time.time()-t0:.1f}s) ===", flush=True)
    return {"N": N, "lambda": best_lam, "M": M}


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./submission_v2")
    out.mkdir(parents=True, exist_ok=True)

    res = {}
    res["2"] = solve_n2(out, device, M=4000)
    res["3"] = solve_general_n_gpu(3, out, device, M=1536, rounds=18, lbfgs_per_round=450, angle_steps=200)
    res["4"] = solve_general_n_gpu(4, out, device, M=1536, rounds=18, lbfgs_per_round=450, angle_steps=220)
    res["10"] = solve_general_n_gpu(10, out, device, M=1024, rounds=14, lbfgs_per_round=350, angle_steps=250)
    res["60"] = solve_general_n_gpu(60, out, device, M=330, rounds=12, lbfgs_per_round=250, angle_steps=260)
    (out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
