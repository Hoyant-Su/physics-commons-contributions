r"""
Exact verifier for Physics Commons PC-840:
"Do three mutually orthogonal quantum Latin squares of order ten exist?"

Reference problem:
  https://openrsi.foundation/openrsi-physics/#commons/p/PC-840
  https://github.com/OpenRSI-Foundation/physics-commons/issues/82

Mathematical specification (exact arithmetic over Q(i)):
  For a = 1, 2, 3, let Q^(a) be a d x d array (d = 10 for PC-840) whose cell (i, j)
  contains a vector q^(a)_{ij} in Q(i)^d.
    1. Exact unit norm: <q^(a)_{ij} | q^(a)_{ij}> = 1 for all a, i, j.
    2. Exact quantum Latin square (rows): for each a and each row i,
       <q^(a)_{i,j} | q^(a)_{i,j'}> = delta_{j,j'}.
    3. Exact quantum Latin square (columns): for each a and each column j,
       <q^(a)_{i,j} | q^(a)_{i',j}> = delta_{i,i'}.
    4. Exact pairwise mutual orthogonality of product vectors: for each pair
       (a, b) in {(1,2), (1,3), (2,3)} and all (i, j), (i', j'):
         <q^(a)_{ij} | q^(a)_{i'j'}> * <q^(b)_{ij} | q^(b)_{i'j'}> = delta_{(i,j),(i',j')}.
       Because each array stores vectors in C^d separately, arbitrary entangled
       two-qudit entries in C^(d^2) are disallowed by construction.

Input format (JSON only — uncertified floating-point/NPZ inputs are rejected):
  JSON object with required key "squares" and optional keys "order" and "note":
    - "order" (optional): strict JSON integer >= 2 (not bool, float, or string).
    - "note" (optional): free-form metadata ignored by the mathematical checks.
    - "squares": list of 3 arrays of shape (d, d, d) with d >= 2, where each complex entry is:
        * an exact real scalar: strict int (not bool) or exact rational/decimal string ("3/5", "-0.25"), OR
        * a 2-element list [re, im] of exact real scalars, OR
        * a dict {"re": re, "im": im} with NO extra keys, where re and im are exact real scalars.

Exit code:
  0 iff exact verification succeeds (valid: true); 1 otherwise.
  The final stdout line is a single JSON object (Physics Commons verdict contract).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Tuple

_EXACT_NUM_RE = re.compile(
    r"^[+-]?(?:(?:\d+(?:/[1-9]\d*)?)|(?:\d+\.\d+))$"
)


class QComplex:
    """Exact Gaussian rational a + b*i with a, b in fractions.Fraction."""

    __slots__ = ("re", "im")

    def __init__(self, re_val: Fraction, im_val: Fraction = Fraction(0)) -> None:
        self.re = re_val
        self.im = im_val

    def __add__(self, other: "QComplex") -> "QComplex":
        return QComplex(self.re + other.re, self.im + other.im)

    def __sub__(self, other: "QComplex") -> "QComplex":
        return QComplex(self.re - other.re, self.im - other.im)

    def __mul__(self, other: "QComplex") -> "QComplex":
        return QComplex(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def conj(self) -> "QComplex":
        return QComplex(self.re, -self.im)

    def norm_sq(self) -> Fraction:
        return self.re * self.re + self.im * self.im

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def is_one(self) -> bool:
        return self.re == 1 and self.im == 0


_QZERO = QComplex(Fraction(0), Fraction(0))
_QONE = QComplex(Fraction(1), Fraction(0))


def _inner(u: list[QComplex], v: list[QComplex]) -> QComplex:
    """Exact Hermitian inner product <u | v> = sum_k conj(u_k) * v_k."""
    re_sum = Fraction(0)
    im_sum = Fraction(0)
    for uk, vk in zip(u, v):
        re_sum += uk.re * vk.re + uk.im * vk.im
        im_sum += uk.re * vk.im - uk.im * vk.re
    return QComplex(re_sum, im_sum)


def _norm_sq_vec(u: list[QComplex]) -> Fraction:
    s = Fraction(0)
    for uk in u:
        s += uk.re * uk.re + uk.im * uk.im
    return s


def _parse_real_exact(x: Any) -> Fraction:
    """Parse a strict real exact scalar (int excluding bool, or exact rational/decimal string)."""
    if isinstance(x, bool):
        raise ValueError(f"Boolean is not a valid real scalar: {x!r}")
    if isinstance(x, int):
        return Fraction(x, 1)
    if isinstance(x, float):
        raise ValueError(
            f"Uncertified floating-point scalar {x!r} is rejected; "
            "provide exact integers or rational/decimal strings (e.g. '3/5')."
        )
    if isinstance(x, str):
        s = x.strip()
        if not _EXACT_NUM_RE.match(s):
            raise ValueError(f"Malformed exact rational/decimal string: {x!r}")
        return Fraction(s)
    raise ValueError(f"Expected real exact scalar (int or rational string), got {type(x).__name__}: {x!r}")


def _parse_scalar(x: Any) -> QComplex:
    """Parse a complex entry into exact QComplex; reject nested lists/dicts, extra keys, and floats."""
    if isinstance(x, (int, str)) and not isinstance(x, bool):
        return QComplex(_parse_real_exact(x), Fraction(0))
    if isinstance(x, bool) or isinstance(x, float):
        _parse_real_exact(x)  # raises descriptive ValueError
    if isinstance(x, list):
        if len(x) != 2:
            raise ValueError(f"Complex list entry must have length 2 [re, im], got length {len(x)}")
        return QComplex(_parse_real_exact(x[0]), _parse_real_exact(x[1]))
    if isinstance(x, dict):
        if set(x.keys()) != {"re", "im"}:
            raise ValueError(f"Complex dict entry must have exact keys {{'re', 'im'}}, got {sorted(x.keys())}")
        return QComplex(_parse_real_exact(x["re"]), _parse_real_exact(x["im"]))
    raise ValueError(f"Unsupported complex entry type {type(x).__name__}: {x!r}")


def _parse_strict_order(val: Any) -> int:
    """Require declared order to be a strict Python int >= 2 (reject bool, float, str, <= 1)."""
    if isinstance(val, bool) or not isinstance(val, int) or val < 2:
        raise ValueError(f"'order' must be a strict integer >= 2, got {type(val).__name__}: {val!r}")
    return val


def load_squares(path: Path) -> Tuple[list[list[list[list[QComplex]]]], int | None]:
    """Load exact Q(i) array of shape (3, d, d, d) from JSON file or directory."""
    if path.is_dir():
        for name in ("submission.json", "squares.json", "moqls.json"):
            cand = path / name
            if cand.is_file():
                path = cand
                break
        else:
            raise FileNotFoundError(
                f"No exact JSON file (submission.json / squares.json / moqls.json) in {path}"
            )

    if path.suffix.lower() == ".npz":
        raise ValueError(
            "Uncertified binary floating-point .npz files are rejected; "
            "submit exact rational JSON over Q(i)."
        )

    def _reject_constants(c: str) -> Any:
        raise ValueError(f"Non-standard JSON constant not allowed: {c}")

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f, parse_constant=_reject_constants)

    if not isinstance(obj, dict):
        raise ValueError("JSON submission must be an object")
    extra_keys = set(obj.keys()) - {"order", "squares", "note"}
    if extra_keys:
        raise ValueError(f"Unexpected top-level JSON keys: {sorted(extra_keys)}")
    if "squares" not in obj:
        raise ValueError("JSON submission must contain key 'squares'")

    declared_order = _parse_strict_order(obj["order"]) if "order" in obj else None
    raw = obj["squares"]
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"'squares' must be a list of length 3, got {type(raw).__name__}")
    if not isinstance(raw[0], list) or len(raw[0]) == 0:
        raise ValueError("Square 0 must be a non-empty list of rows")
    d = len(raw[0])

    squares: list[list[list[list[QComplex]]]] = []
    for a in range(3):
        if not isinstance(raw[a], list) or len(raw[a]) != d:
            raise ValueError(f"Square {a} must have {d} rows")
        sq_a: list[list[list[QComplex]]] = []
        for i in range(d):
            if not isinstance(raw[a][i], list) or len(raw[a][i]) != d:
                raise ValueError(f"Square {a} row {i} must have {d} columns")
            row_i: list[list[QComplex]] = []
            for j in range(d):
                vec_raw = raw[a][i][j]
                if not isinstance(vec_raw, list) or len(vec_raw) != d:
                    raise ValueError(f"Cell ({a},{i},{j}) must be a vector of length {d}")
                row_i.append([_parse_scalar(c) for c in vec_raw])
            sq_a.append(row_i)
        squares.append(sq_a)
    return squares, declared_order


def _classify_nonclassical_exact(squares: list[list[list[list[QComplex]]]]) -> Tuple[bool, Fraction]:
    """
    Exact non-classicality classification over Q(i) with ZERO hardcoded float floor.
    Guarded against unnormalized vectors if called directly: normalizes each pair's
    overlap ratio by ||u||^2 * ||v||^2.

    For rank-1 projectors P_u = |u><u|/||u||^2 and P_v = |v><v|/||v||^2:
      ||[P_u, P_v]||_F^2 = 2 * r * (1 - r),  where r = |<u|v>|^2 / (||u||^2 ||v||^2) in [0, 1].
    All projectors within each square pairwise commute iff r in {0, 1} for every pair (u, v).
    Returns (is_classical, max_commutator_frobenius_norm_sq_exact).
    """
    max_comm_sq = Fraction(0)
    for a in range(3):
        vecs = [vec for row in squares[a] for vec in row]
        norms_sq = [_norm_sq_vec(v) for v in vecs]
        for idx, ns in enumerate(norms_sq):
            if ns == 0:
                raise ValueError(f"Zero vector encountered in classify_nonclassical (square {a}, cell {idx})")
        n_vecs = len(vecs)
        for u_idx in range(n_vecs):
            u = vecs[u_idx]
            nu = norms_sq[u_idx]
            for v_idx in range(u_idx + 1, n_vecs):
                ov_sq = _inner(u, vecs[v_idx]).norm_sq()
                if ov_sq == 0:
                    continue
                denom = nu * norms_sq[v_idx]
                if ov_sq == denom:
                    continue
                r = ov_sq / denom
                comm_sq = Fraction(2) * r * (Fraction(1) - r)
                if comm_sq > max_comm_sq:
                    max_comm_sq = comm_sq
    return (max_comm_sq == 0), max_comm_sq


def classify_nonclassical(squares: list[list[list[list[QComplex]]]]) -> Tuple[bool, float]:
    """Return (is_classical, max_commutator_frobenius_norm_float) using exact Q(i) classification."""
    is_classical, max_comm_sq = _classify_nonclassical_exact(squares)
    return is_classical, math.sqrt(float(max_comm_sq))


def verify_moqls(
    squares: list[list[list[list[QComplex]]]],
    expected_order: int = 10,
) -> dict[str, Any]:
    """Exact verification of unit norms, row/column QLS, and pairwise product-basis Gram equations."""
    if isinstance(expected_order, bool) or not isinstance(expected_order, int) or expected_order < 2:
        return {
            "valid": False,
            "order": expected_order,
            "milestone": "invalid_order",
            "score": 0.0,
            "message": f"Expected order must be an integer >= 2, got {expected_order!r}",
        }
    if len(squares) != 3:
        return {"valid": False, "milestone": "invalid_shape", "score": 0.0, "message": "Expected 3 squares"}
    d = len(squares[0])
    if d != expected_order:
        return {
            "valid": False,
            "order": d,
            "milestone": "wrong_order",
            "score": 0.0,
            "message": f"Expected order {expected_order}, got {d}",
        }

    # 1. Exact unit norms
    max_norm_err = Fraction(0)
    norm_fail = None
    for a in range(3):
        for i in range(d):
            for j in range(d):
                ns = _norm_sq_vec(squares[a][i][j])
                err = abs(ns - 1)
                if err > max_norm_err:
                    max_norm_err = err
                    if norm_fail is None and err != 0:
                        norm_fail = f"square {a+1} cell ({i},{j}) ||q||^2={ns}"

    # 2. Exact row and column orthogonality
    max_row_err_sq = Fraction(0)
    max_col_err_sq = Fraction(0)
    row_fail = None
    col_fail = None
    for a in range(3):
        for i in range(d):
            for j1 in range(d):
                for j2 in range(j1 + 1, d):
                    ip_sq = _inner(squares[a][i][j1], squares[a][i][j2]).norm_sq()
                    if ip_sq > max_row_err_sq:
                        max_row_err_sq = ip_sq
                        if row_fail is None:
                            row_fail = f"square {a+1} row {i} cols ({j1},{j2})"
        for j in range(d):
            for i1 in range(d):
                for i2 in range(i1 + 1, d):
                    ip_sq = _inner(squares[a][i1][j], squares[a][i2][j]).norm_sq()
                    if ip_sq > max_col_err_sq:
                        max_col_err_sq = ip_sq
                        if col_fail is None:
                            col_fail = f"square {a+1} col {j} rows ({i1},{i2})"

    # 3. Exact pairwise mutual orthogonality of product vectors q^(a)_{ij} \otimes q^(b)_{ij}
    # <q^(a)_u \otimes q^(b)_u | q^(a)_v \otimes q^(b)_v> = <q^(a)_u | q^(a)_v> * <q^(b)_u | q^(b)_v>
    pair_max_err_sq: dict[str, Fraction] = {}
    pair_fail = None
    flat = [[vec for row in squares[a] for vec in row] for a in range(3)]
    n_cells = d * d
    for a, b in ((0, 1), (0, 2), (1, 2)):
        key = f"({a+1},{b+1})"
        m_err = Fraction(0)
        fa, fb = flat[a], flat[b]
        for u in range(n_cells):
            for v in range(u + 1, n_cells):
                ipa = _inner(fa[u], fa[v])
                if ipa.is_zero():
                    continue
                ipb = _inner(fb[u], fb[v])
                if ipb.is_zero():
                    continue
                prod_sq = ipa.norm_sq() * ipb.norm_sq()
                if prod_sq > m_err:
                    m_err = prod_sq
                    if pair_fail is None:
                        pair_fail = f"pair {key} cells ({u},{v})"
        pair_max_err_sq[key] = m_err

    exact_valid = (
        max_norm_err == 0
        and max_row_err_sq == 0
        and max_col_err_sq == 0
        and all(v == 0 for v in pair_max_err_sq.values())
    )

    if exact_valid:
        is_classical, max_comm_sq = _classify_nonclassical_exact(squares)
        max_comm = math.sqrt(float(max_comm_sq))
        max_comm_sq_str = str(max_comm_sq)
        milestone = "L3_full_3_MOQLS_10" if d == 10 else f"exact_3_MOQLS_{d}"
        comm_note = (
            f"max_commutator_norm={max_comm:.3e}"
            if (is_classical or max_comm > 0.0)
            else "max_commutator_norm_float_underflowed (see exact max_commutator_norm_sq)"
        )
        msg = (
            f"EXACT VALID 3-MOQLS({d}) over Q(i) "
            f"({'classical' if is_classical else 'non-classical'}, {comm_note})"
        )
    else:
        is_classical = None
        max_comm = None
        max_comm_sq_str = None
        reasons = []
        if norm_fail:
            reasons.append(f"non-unit norm ({norm_fail})")
        if row_fail:
            reasons.append(f"non-orthogonal row ({row_fail})")
        if col_fail:
            reasons.append(f"non-orthogonal col ({col_fail})")
        if pair_fail:
            reasons.append(f"non-orthogonal product pair ({pair_fail})")
        milestone = "failed"
        msg = "INVALID (exact Q(i) check failed): " + "; ".join(reasons)

    max_pair_err_sq = max(pair_max_err_sq.values())
    return {
        "valid": exact_valid,
        "exact_field": "Q(i)",
        "order": d,
        "is_classical": is_classical,
        "max_commutator_norm": max_comm,
        "max_commutator_norm_sq": max_comm_sq_str,
        "max_norm_sq_err": float(max_norm_err),
        "max_norm_sq_err_exact": str(max_norm_err),
        "max_row_err": math.sqrt(float(max_row_err_sq)),
        "max_row_err_sq_exact": str(max_row_err_sq),
        "max_col_err": math.sqrt(float(max_col_err_sq)),
        "max_col_err_sq_exact": str(max_col_err_sq),
        "max_pair_err": math.sqrt(float(max_pair_err_sq)),
        "max_pair_err_sq_exact": str(max_pair_err_sq),
        "pair_errors": {k: math.sqrt(float(v)) for k, v in pair_max_err_sq.items()},
        "pair_errors_sq_exact": {k: str(v) for k, v in pair_max_err_sq.items()},
        "milestone": milestone,
        "score": 100.0 if exact_valid else 0.0,
        "message": msg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exact Q(i) verifier for Physics Commons PC-840 (3-MOQLS(d))")
    parser.add_argument("submission", type=Path, help="Path to exact JSON submission file or directory")
    parser.add_argument("--order", type=int, default=10, help="Expected Latin square order d >= 2 (default: 10 for PC-840)")
    args = parser.parse_args()

    try:
        if args.order < 2:
            verdict = {
                "valid": False,
                "order": args.order,
                "milestone": "invalid_order",
                "score": 0.0,
                "message": f"Expected order must be an integer >= 2, got {args.order}",
            }
        else:
            squares, declared_order = load_squares(args.submission)
            if declared_order is not None and declared_order != args.order:
                verdict = {
                    "valid": False,
                    "order": declared_order,
                    "milestone": "wrong_order",
                    "score": 0.0,
                    "message": f"Declared order {declared_order} does not match expected order {args.order}",
                }
            else:
                verdict = verify_moqls(squares, expected_order=args.order)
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
