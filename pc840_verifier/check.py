#!/usr/bin/env python3
r"""
Certified verifier for Physics Commons PC-840:
"Do three mutually orthogonal quantum Latin squares of order ten exist?"

Reference problem:
  https://openrsi.foundation/openrsi-physics/#commons/p/PC-840

Mathematical specification:
  For a = 1, 2, 3, let Q^(a) be a d x d array (d = 10 for PC-840) whose cell (i, j)
  contains a unit vector q^(a)_{ij} in C^d.
    1. Unit norm: ||q^(a)_{ij}||_2 = 1 for all a, i, j.
    2. Quantum Latin square (rows): for each a and each row i, {q^(a)_{i,0}, ..., q^(a)_{i,d-1}}
       is an orthonormal basis of C^d.
    3. Quantum Latin square (columns): for each a and each column j, {q^(a)_{0,j}, ..., q^(a)_{d-1,j}}
       is an orthonormal basis of C^d.
    4. Pairwise mutual orthogonality (product vectors): for each pair (a, b) with 1 <= a < b <= 3,
       the d^2 product vectors {q^(a)_{ij} \otimes q^(b)_{ij} : 0 <= i, j < d}
       form an orthonormal basis of C^d \otimes C^d = C^(d^2).
       Because each array stores vectors in C^d separately, arbitrary entangled vectors
       in C^(d^2) are disallowed by construction.

Input format (JSON or NPZ):
  - JSON file containing:
      {
        "order": 10,                      // optional; defaults to --order (10)
        "squares": [Q1, Q2, Q3]           // 3 arrays of shape (d, d, d), each entry either:
                                          //   - number (real),
                                          //   - [re, im] pair of floats/ints/strings (rationals), or
                                          //   - {"re": ..., "im": ...}
      }
    Alternatively, a directory containing `submission.json` or `squares.npz`.
  - NPZ file containing complex array `squares` of shape (3, d, d, d).

Exit code:
  0 if valid, 1 if invalid.
  The final stdout line is a single JSON object (Physics Commons verdict contract).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Tuple

import numpy as np


def _parse_scalar(x: Any) -> Tuple[complex, bool]:
    """Parse a scalar entry into complex128; return (value, is_exact_rational)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if not math.isfinite(float(x)):
            raise ValueError(f"Non-finite scalar entry: {x!r}")
        return complex(float(x), 0.0), isinstance(x, int)
    if isinstance(x, str):
        val = float(Fraction(x))
        return complex(val, 0.0), True
    if isinstance(x, (list, tuple)) and len(x) == 2:
        re_v, re_ex = _parse_scalar(x[0])
        im_v, im_ex = _parse_scalar(x[1])
        return complex(re_v.real, im_v.real), (re_ex and im_ex)
    if isinstance(x, dict) and "re" in x and "im" in x:
        re_v, re_ex = _parse_scalar(x["re"])
        im_v, im_ex = _parse_scalar(x["im"])
        return complex(re_v.real, im_v.real), (re_ex and im_ex)
    raise ValueError(f"Unsupported complex entry format: {x!r}")


def load_squares(path: Path) -> Tuple[np.ndarray, int | None]:
    """Load complex array of shape (3, d, d, d) from JSON, NPZ, or directory."""
    if path.is_dir():
        for name in ("submission.json", "squares.json", "moqls.json", "squares.npz"):
            cand = path / name
            if cand.is_file():
                path = cand
                break
        else:
            raise FileNotFoundError(
                f"No submission.json / squares.json / moqls.json / squares.npz in {path}"
            )

    if path.suffix.lower() == ".npz":
        data = np.load(path)
        if "squares" not in data:
            raise ValueError("NPZ file must contain array key 'squares'")
        arr = np.asarray(data["squares"], dtype=np.complex128)
        declared_order = int(data["order"]) if "order" in data else None
        return arr, declared_order

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict) or "squares" not in obj:
        raise ValueError("JSON submission must be an object with key 'squares'")
    declared_order = obj.get("order")
    raw = obj["squares"]
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"'squares' must be a list of length 3, got {type(raw).__name__}")
    d = len(raw[0])
    arr = np.zeros((3, d, d, d), dtype=np.complex128)
    for a in range(3):
        if not isinstance(raw[a], list) or len(raw[a]) != d:
            raise ValueError(f"Square {a} must have {d} rows")
        for i in range(d):
            if not isinstance(raw[a][i], list) or len(raw[a][i]) != d:
                raise ValueError(f"Square {a} row {i} must have {d} columns")
            for j in range(d):
                vec = raw[a][i][j]
                if not isinstance(vec, list) or len(vec) != d:
                    raise ValueError(f"Cell ({a},{i},{j}) must be a vector of length {d}")
                for k in range(d):
                    val, _ = _parse_scalar(vec[k])
                    arr[a, i, j, k] = val
    return arr, declared_order


def classify_nonclassical(arr: np.ndarray, tol: float = 1e-7) -> Tuple[bool, float]:
    """
    Determine whether the 3-MOQLS is genuinely non-classical.
    A quantum Latin square Q^(a) is classical (up to global unitary change of basis)
    iff all cell projectors P^(a)_{ij} = |q^(a)_{ij}><q^(a)_{ij}| pairwise commute.
    Returns (is_classical, max_commutator_frobenius_norm).
    """
    d = arr.shape[1]
    max_comm = 0.0
    for a in range(3):
        # Flatten d^2 vectors of shape (d^2, d)
        vecs = arr[a].reshape(d * d, d)
        # Inner products M[u, v] = <v_u | v_v>.
        # For rank-1 unit projectors P_u, P_v:
        #   ||[P_u, P_v]||_F^2 = 2 |<u|v>|^2 (1 - |<u|v>|^2).
        ov = np.abs(vecs @ vecs.conj().T) ** 2
        comm_sq = np.maximum(0.0, 2.0 * ov * (1.0 - ov))
        cmax = float(np.sqrt(np.max(comm_sq)))
        if cmax > max_comm:
            max_comm = cmax
    return (max_comm <= tol), max_comm


def verify_moqls(
    arr: np.ndarray,
    expected_order: int = 10,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Run all unit-norm, row/column QLS, and pairwise product-basis checks."""
    if arr.ndim != 4 or arr.shape[0] != 3:
        return {
            "valid": False,
            "milestone": "invalid_shape",
            "score": 0.0,
            "message": f"Expected shape (3, {expected_order}, {expected_order}, {expected_order}), got {tuple(arr.shape)}",
        }
    _, d1, d2, d3 = arr.shape
    if not (d1 == d2 == d3 == expected_order):
        return {
            "valid": False,
            "milestone": "wrong_order",
            "score": 0.0,
            "message": f"Expected order {expected_order}, got shape {tuple(arr.shape)}",
        }
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        return {
            "valid": False,
            "milestone": "non_finite",
            "score": 0.0,
            "message": "Submission contains NaN or Inf entries",
        }

    d = expected_order
    # 1. Unit norms
    norms = np.linalg.norm(arr, axis=-1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))

    # 2. Row and column orthonormality for each square a = 0, 1, 2
    eye_d = np.eye(d, dtype=np.complex128)
    max_row_err = 0.0
    max_col_err = 0.0
    min_sv_qls = float("inf")
    worst_qls_loc = ""

    for a in range(3):
        for i in range(d):
            M = arr[a, i, :, :]  # (d, d), rows are cell vectors
            G = M @ M.conj().T
            err = float(np.max(np.abs(G - eye_d)))
            if err > max_row_err:
                max_row_err = err
                worst_qls_loc = f"square {a+1} row {i}"
            sv = float(np.linalg.svd(M, compute_uv=False)[-1])
            min_sv_qls = min(min_sv_qls, sv)
        for j in range(d):
            M = arr[a, :, j, :]  # (d, d)
            G = M @ M.conj().T
            err = float(np.max(np.abs(G - eye_d)))
            if err > max_col_err:
                max_col_err = err
                if err >= max_row_err:
                    worst_qls_loc = f"square {a+1} col {j}"
            sv = float(np.linalg.svd(M, compute_uv=False)[-1])
            min_sv_qls = min(min_sv_qls, sv)

    max_qls_err = max(max_row_err, max_col_err)

    # 3. Pairwise mutual orthogonality of product vectors q^(a)_{ij} \otimes q^(b)_{ij}
    eye_d2 = np.eye(d * d, dtype=np.complex128)
    pair_errors: dict[str, float] = {}
    min_sv_pair = float("inf")
    for a, b in ((0, 1), (0, 2), (1, 2)):
        # Product matrix P of shape (d^2, d^2): row (i*d + j) is kron(q^(a)_{ij}, q^(b)_{ij})
        qa = arr[a].reshape(d * d, d)
        qb = arr[b].reshape(d * d, d)
        P = (qa[:, :, None] * qb[:, None, :]).reshape(d * d, d * d)
        G = P @ P.conj().T
        err = float(np.max(np.abs(G - eye_d2)))
        pair_errors[f"({a+1},{b+1})"] = err
        sv = float(np.linalg.svd(P, compute_uv=False)[-1])
        min_sv_pair = min(min_sv_pair, sv)

    max_pair_err = max(pair_errors.values())
    overall_max_err = max(max_norm_err, max_qls_err, max_pair_err)
    valid = (max_norm_err <= tol) and (max_qls_err <= tol) and (max_pair_err <= tol)

    is_classical, max_comm = classify_nonclassical(arr, tol=max(1e-7, 100.0 * tol))

    if valid:
        milestone = "L3_full_3_MOQLS_10" if d == 10 else f"valid_3_MOQLS_{d}"
        msg = (
            f"VALID 3-MOQLS({d}) ({'classical' if is_classical else 'non-classical'}): "
            f"max_norm_err={max_norm_err:.3e}, max_qls_err={max_qls_err:.3e}, "
            f"max_pair_err={max_pair_err:.3e}, min_sv={min(min_sv_qls, min_sv_pair):.6f}"
        )
    else:
        reasons = []
        if max_norm_err > tol:
            reasons.append(f"norm error {max_norm_err:.3e} > {tol:.1e}")
        if max_qls_err > tol:
            reasons.append(f"QLS Gram error {max_qls_err:.3e} > {tol:.1e} (worst: {worst_qls_loc})")
        if max_pair_err > tol:
            bad = [f"{k}:{v:.3e}" for k, v in pair_errors.items() if v > tol]
            reasons.append(f"pair product-basis Gram error > {tol:.1e} ({', '.join(bad)})")
        milestone = "failed"
        msg = "INVALID: " + "; ".join(reasons)

    return {
        "valid": valid,
        "order": d,
        "tolerance": tol,
        "is_classical": is_classical,
        "max_commutator_norm": round(max_comm, 12),
        "max_norm_err": max_norm_err,
        "max_row_err": max_row_err,
        "max_col_err": max_col_err,
        "max_pair_err": max_pair_err,
        "pair_errors": pair_errors,
        "min_singular_value": min(min_sv_qls, min_sv_pair),
        "milestone": milestone,
        "score": 100.0 if valid else 0.0,
        "message": msg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Certified verifier for Physics Commons PC-840 (3-MOQLS(d))")
    parser.add_argument("submission", type=Path, help="Path to JSON/NPZ submission file or directory")
    parser.add_argument("--order", type=int, default=10, help="Expected Latin square order d (default: 10 for PC-840)")
    parser.add_argument("--tol", type=float, default=1e-9, help="Maximum allowed Gram/norm error (default: 1e-9)")
    args = parser.parse_args()

    try:
        arr, declared_order = load_squares(args.submission)
        if declared_order is not None and declared_order != args.order:
            verdict = {
                "valid": False,
                "order": declared_order,
                "milestone": "wrong_order",
                "score": 0.0,
                "message": f"Declared order {declared_order} does not match expected order {args.order}",
            }
        else:
            verdict = verify_moqls(arr, expected_order=args.order, tol=args.tol)
    except Exception as exc:
        verdict = {
            "valid": False,
            "milestone": "parse_error",
            "score": 0.0,
            "message": f"{type(exc).__name__}: {exc}",
        }

    print(json.dumps(verdict, sort_keys=True))
    return 0 if verdict.get("valid") else 1


if __name__ == "__main__":
    sys.exit(main())
