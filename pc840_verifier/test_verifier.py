#!/usr/bin/env python3
"""Unit tests (positive + negative controls) for the PC-840 3-MOQLS(d) verifier."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import classify_nonclassical, verify_moqls


def classical_mols_prime(p: int) -> np.ndarray:
    """Construct 3 classical MOLS of prime order p >= 5 via L^(a)_{ij} = (i + a*j) mod p."""
    assert p >= 5
    eye = np.eye(p, dtype=np.complex128)
    arr = np.zeros((3, p, p, p), dtype=np.complex128)
    for a_idx, slope in enumerate((1, 2, 3)):
        for i in range(p):
            for j in range(p):
                arr[a_idx, i, j, :] = eye[(i + slope * j) % p]
    return arr


def classical_mols_gf4() -> np.ndarray:
    """Construct 3 classical MOLS of order 4 using GF(4) arithmetic (x^2 + x + 1 = 0)."""
    add = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    eye = np.eye(4, dtype=np.complex128)
    arr = np.zeros((3, 4, 4, 4), dtype=np.complex128)
    for a_idx, slope in enumerate((1, 2, 3)):
        for i in range(4):
            for j in range(4):
                arr[a_idx, i, j, :] = eye[add[i][mul[slope][j]]]
    return arr


def complex_fourier_3mols(p: int) -> np.ndarray:
    """Apply distinct complex unitaries (DFT F_p + random phases) to each square of 3-MOLS(p)."""
    arr = classical_mols_prime(p)
    omega = np.exp(2j * np.pi / p)
    dft = np.array([[omega ** (r * c) for c in range(p)] for r in range(p)], dtype=np.complex128) / np.sqrt(p)
    diag_phase = np.diag(np.exp(1j * np.linspace(0.1, 2.3, p)))
    unitaries = [dft, diag_phase @ dft.conj().T, np.eye(p, dtype=np.complex128)]
    out = np.zeros_like(arr)
    for a in range(3):
        U = unitaries[a]
        for i in range(p):
            for j in range(p):
                # Also attach a cell-dependent global phase (should preserve orthogonality)
                phase = np.exp(1j * (0.37 * a + 0.19 * i + 0.53 * j))
                out[a, i, j] = phase * (U @ arr[a, i, j])
    return out


def run_tests() -> None:
    # 1. Positive control: classical 3-MOLS(5)
    v = verify_moqls(classical_mols_prime(5), expected_order=5)
    assert v["valid"] and v["is_classical"], f"Expected valid classical 3-MOLS(5): {v}"

    # 2. Positive control: classical 3-MOLS(4)
    v = verify_moqls(classical_mols_gf4(), expected_order=4)
    assert v["valid"] and v["is_classical"], f"Expected valid classical 3-MOLS(4): {v}"

    # 3. Positive control: complex-valued Fourier-transformed 3-MOLS(7) with cell phases
    c7 = complex_fourier_3mols(7)
    v = verify_moqls(c7, expected_order=7)
    assert v["valid"] and v["is_classical"], f"Expected valid complex 3-MOLS(7): {v}"
    assert v["max_pair_err"] < 1e-13, f"Expected tiny pair error: {v}"

    # 4. Non-classicality detector check: Hadamard-rotated 2x2 subsquare in Q^(1)
    nc = classical_mols_gf4()
    s2 = 1.0 / np.sqrt(2.0)
    plus = np.array([s2, s2, 0.0, 0.0], dtype=np.complex128)
    minus = np.array([s2, -s2, 0.0, 0.0], dtype=np.complex128)
    nc[0, 0, 0], nc[0, 0, 1], nc[0, 1, 0], nc[0, 1, 1] = plus, minus, minus, plus
    is_cl, comm = classify_nonclassical(nc)
    assert (not is_cl) and abs(comm - s2) < 1e-12, f"Expected non-classical with comm=1/sqrt(2): {is_cl}, {comm}"
    # And verify_moqls must REJECT this single-square deformation because pairs (1,2),(1,3) fail!
    v_nc_bad = verify_moqls(nc, expected_order=4)
    assert (not v_nc_bad["valid"]) and v_nc_bad["max_row_err"] < 1e-12 and v_nc_bad["max_col_err"] < 1e-12
    assert v_nc_bad["pair_errors"]["(1,2)"] > 0.7 and v_nc_bad["pair_errors"]["(1,3)"] > 0.7

    # 5. Negative control: wrong order (5 submitted to default order-10 PC-840)
    v = verify_moqls(classical_mols_prime(5), expected_order=10)
    assert not v["valid"] and v["milestone"] == "wrong_order", f"Expected wrong_order: {v}"

    # 6. Negative control: non-unit vector
    bad = classical_mols_prime(5)
    bad[0, 0, 0] *= 1.001
    v = verify_moqls(bad, expected_order=5)
    assert not v["valid"], f"Expected invalid non-unit: {v}"

    # 7. Negative control: broken row orthogonality
    bad = classical_mols_prime(5)
    bad[1, 2, 3] = bad[1, 2, 0].copy()
    v = verify_moqls(bad, expected_order=5)
    assert not v["valid"], f"Expected invalid row: {v}"

    # 8. Negative control: broken pair (2,3) orthogonality
    bad = classical_mols_prime(5)
    bad[2] = bad[1].copy()
    v = verify_moqls(bad, expected_order=5)
    assert not v["valid"] and v["pair_errors"]["(2,3)"] > 0.9, f"Expected pair (2,3) failure: {v}"

    # 9. Negative control: tiny perturbation above tolerance 1e-9
    bad = classical_mols_prime(5)
    eps = 1e-6
    bad[0, 0, 0] = np.array([np.sqrt(1 - eps**2), eps, 0, 0, 0], dtype=np.complex128)
    v = verify_moqls(bad, expected_order=5, tol=1e-9)
    assert not v["valid"], f"Expected tolerance failure: {v}"

    # 10. CLI end-to-end test with complex JSON and NPZ
    check_py = Path(__file__).resolve().parent / "check.py"
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "submission.json"
        payload = {
            "order": 7,
            "squares": [
                [[[[float(c.real), float(c.imag)] for c in c7[a, i, j]] for j in range(7)] for i in range(7)]
                for a in range(3)
            ],
        }
        jp.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-I", str(check_py), str(jp), "--order", "7"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI JSON failed: {proc.stdout} {proc.stderr}"
        verdict = json.loads(proc.stdout.strip().splitlines()[-1])
        assert verdict["valid"] and verdict["order"] == 7

        npzp = Path(td) / "squares.npz"
        np.savez(npzp, squares=c7, order=7)
        proc2 = subprocess.run(
            [sys.executable, "-I", str(check_py), str(npzp), "--order", "7"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc2.returncode == 0, f"CLI NPZ failed: {proc2.stdout} {proc2.stderr}"

        # Default --order 10 rejects order-7 file with exit code 1
        proc3 = subprocess.run(
            [sys.executable, "-I", str(check_py), str(npzp)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc3.returncode == 1, f"Expected exit 1 for order-7 vs default order-10: {proc3.stdout}"

    print("ALL 10 PC-840 VERIFIER TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
