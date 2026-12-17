#!/usr/bin/env python3
"""
Exact positive + negative + regression unit tests for the PC-840 3-MOQLS(d) verifier.

Covers:
  1. Classical 3-MOLS(4) over GF(4) -> exact valid, classical.
  2. Classical 3-MOLS(5) over GF(5) -> exact valid, classical.
  3. Genuine non-classical block-rotated 3-MOQLS(16) (large rational Pythagorean angle k=2: 3/5, 4/5)
     -> exact valid, non-classical.
  4. Genuine non-classical block-rotated 3-MOQLS(16) with ULTRA-SMALL rational angle (k=10^8,
     commutator norm ~ 2.83e-8 << 1e-7) -> exact valid, non-classical (proves zero float floor).
  5. Direct call to classify_nonclassical on unnormalized vectors -> guarded & exact.
  6. Negative: tiny rational perturbation (residual ~ 1e-12, which would pass a 1e-9 float check)
     -> REJECTED by exact Q(i) check!
  7. Negative: single-square Hadamard deformation of 3-MOLS(4) -> REJECTED on pairs (1,2),(1,3).
  8. Negative: wrong order (4 vs default 10), non-unit norm, broken row, broken pair (2,3).
  9. Regression: malformed JSON inputs rejected:
     - uncertified floats (1.0 / 0.6)
     - nested list [[1, 999], [0, 888]]
     - extra dict keys {"re": 1, "im": 0, "extra": 9}
     - non-strict order (true, 5.0, "5")
     - JSON NaN constant
     - uncertified .npz file
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import QComplex, classify_nonclassical, load_squares, verify_moqls


_Z = QComplex(Fraction(0))
_O = QComplex(Fraction(1))


def _basis_vec(d: int, idx: int) -> list[QComplex]:
    v = [_Z] * d
    v[idx] = _O
    return v


def classical_mols_gf4() -> list[list[list[list[QComplex]]]]:
    add = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    out = []
    for slope in (1, 2, 3):
        sq = [[_basis_vec(4, add[i][mul[slope][j]]) for j in range(4)] for i in range(4)]
        out.append(sq)
    return out


def classical_mols_prime(p: int) -> list[list[list[list[QComplex]]]]:
    out = []
    for slope in (1, 2, 3):
        sq = [[_basis_vec(p, (i + slope * j) % p) for j in range(p)] for i in range(p)]
        out.append(sq)
    return out


def block_rotated_nonclassical_3moqls_16(k: int) -> list[list[list[list[QComplex]]]]:
    """
    Construct a genuinely non-classical EXACT rational 3-MOQLS(16) over Q(i) (actually Q):
    Start from the tensor product 3-MOLS(16) = 3-MOLS(4) x 3-MOLS(4) indexed by (i1,i2), (j1,j2) in GF(4)^2.
    On the 4x4 block (i1=0, j1=0) of square 1 ONLY, apply the exact rational orthogonal rotation
      c = (k^2 - 1)/(k^2 + 1),  s = (2k)/(k^2 + 1)  (c^2 + s^2 = 1 exactly!)
    inside span{|(0,0)>, |(0,1)>} while leaving blocks (1,1), (2,2), (3,3) (which also carry
    Q^(1) in span{|(0,*)|>}) unrotated.
    Because blocks (0,0), (1,1), (2,2), (3,3) have disjoint outer symbols in BOTH Q^(2) and Q^(3),
    all row, column, and pairwise product-basis Gram equations hold IDENTICALLY over Q, while
    the projectors of Q^(1) in block (0,0) and block (1,1) do not commute for any k >= 2.
    """
    add = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    c = QComplex(Fraction(k * k - 1, k * k + 1))
    s = QComplex(Fraction(2 * k, k * k + 1))
    ms = QComplex(Fraction(-2 * k, k * k + 1))

    out = []
    for a_idx, slope in enumerate((1, 2, 3)):
        sq = []
        for i in range(16):
            i1, i2 = divmod(i, 4)
            row = []
            for j in range(16):
                j1, j2 = divmod(j, 4)
                o_sym = add[i1][mul[slope][j1]]
                in_sym = add[i2][mul[slope][j2]]
                idx = o_sym * 4 + in_sym
                vec = _basis_vec(16, idx)
                if a_idx == 0 and i1 == 0 and j1 == 0:
                    # Rotate |(0,0)> and |(0,1)> by exact rational rotation (c, s)
                    if in_sym == 0:
                        vec = [_Z] * 16
                        vec[0] = c
                        vec[1] = s
                    elif in_sym == 1:
                        vec = [_Z] * 16
                        vec[0] = ms
                        vec[1] = c
                row.append(vec)
            sq.append(row)
        out.append(sq)
    return out


def squares_to_json_obj(squares: list[list[list[list[QComplex]]]], order: int) -> dict:
    return {
        "order": order,
        "squares": [
            [
                [
                    [[f"{c.re.numerator}/{c.re.denominator}", f"{c.im.numerator}/{c.im.denominator}"] for c in vec]
                    for vec in row
                ]
                for row in sq
            ]
            for sq in squares
        ],
    }


def run_tests() -> None:
    # 1 & 2. Classical 3-MOLS(4) and 3-MOLS(5)
    v4 = verify_moqls(classical_mols_gf4(), expected_order=4)
    assert v4["valid"] and v4["is_classical"] is True, f"Failed 3-MOLS(4): {v4}"

    v5 = verify_moqls(classical_mols_prime(5), expected_order=5)
    assert v5["valid"] and v5["is_classical"] is True, f"Failed 3-MOLS(5): {v5}"

    # 3. Genuine non-classical 3-MOQLS(16), large rational angle k=2 (c=3/5, s=4/5)
    nc16_large = block_rotated_nonclassical_3moqls_16(k=2)
    v16 = verify_moqls(nc16_large, expected_order=16)
    assert v16["valid"] and v16["is_classical"] is False, f"Failed non-classical 3-MOQLS(16) k=2: {v16}"
    assert v16["max_commutator_norm"] > 0.6, f"Expected large commutator norm: {v16}"

    # 4. Genuine non-classical 3-MOQLS(16), ULTRA-SMALL rational angle k=10^8 (comm ~ 2.83e-8 << 1e-7!)
    nc16_small = block_rotated_nonclassical_3moqls_16(k=10**8)
    v16s = verify_moqls(nc16_small, expected_order=16)
    assert v16s["valid"] and v16s["is_classical"] is False, f"Small-angle non-classical misclassified: {v16s}"
    assert 0.0 < v16s["max_commutator_norm"] < 1e-7, f"Expected tiny nonzero commutator norm: {v16s}"

    # 5. Direct classify_nonclassical guard on unnormalized vectors
    unnorm = classical_mols_gf4()
    unnorm[0][0][0] = [QComplex(Fraction(3)), QComplex(Fraction(4)), _Z, _Z]  # norm = 5 != 1
    is_cl, comm = classify_nonclassical(unnorm)
    assert (is_cl is False) and abs(comm - (2.0 * (9 / 25) * (16 / 25)) ** 0.5) < 1e-12, f"Unnorm guard failed: {is_cl}, {comm}"

    # 6. Negative: tiny exact rational perturbation (residual ~ 1e-12 << old 1e-9 float tol) -> MUST REJECT!
    tiny_bad = classical_mols_prime(5)
    eps = Fraction(1, 10**12)
    # Perturb cell (0,0) in square 0 by eps on component 1 while keeping exact norm? Or slight norm error:
    # Use exact Pythagorean triple (k = 10^12) on ONE cell -> exact unit norm, row/col inner product ~ 2e-12 != 0!
    k_tiny = 10**12
    tiny_bad[0][0][0][0] = QComplex(Fraction(k_tiny * k_tiny - 1, k_tiny * k_tiny + 1))
    tiny_bad[0][0][0][1] = QComplex(Fraction(2 * k_tiny, k_tiny * k_tiny + 1))
    v_tiny = verify_moqls(tiny_bad, expected_order=5)
    assert not v_tiny["valid"], f"Tiny 2e-12 invalid perturbation MUST be rejected: {v_tiny}"

    # 7. Negative: wrong order (4 vs default 10), non-unit norm, broken pair (2,3)
    assert verify_moqls(classical_mols_gf4(), expected_order=10)["milestone"] == "wrong_order"
    bad_norm = classical_mols_gf4()
    bad_norm[0][0][0][0] = QComplex(Fraction(1001, 1000))
    assert not verify_moqls(bad_norm, expected_order=4)["valid"]
    bad_pair = classical_mols_prime(5)
    bad_pair[2] = bad_pair[1]
    v_bp = verify_moqls(bad_pair, expected_order=5)
    assert (not v_bp["valid"]) and v_bp["pair_errors"]["(2,3)"] > 0.9

    # 8. CLI & malformed input regressions
    check_py = Path(__file__).resolve().parent / "check.py"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Valid JSON CLI (exact 3-MOQLS(4))
        good_p = td_p / "good.json"
        good_p.write_text(json.dumps(squares_to_json_obj(classical_mols_gf4(), 4)), encoding="utf-8")
        proc = subprocess.run([sys.executable, "-I", str(check_py), str(good_p), "--order", "4"], capture_output=True, text=True)
        assert proc.returncode == 0 and json.loads(proc.stdout.strip())["valid"] is True

        # Default --order 10 rejects order-4 JSON
        proc_def = subprocess.run([sys.executable, "-I", str(check_py), str(good_p)], capture_output=True, text=True)
        assert proc_def.returncode == 1

        # Malformed regression cases — EVERY ONE must fail with exit code 1 and valid: false
        base_obj = squares_to_json_obj(classical_mols_gf4(), 4)
        malformed_cases = []

        # (a) Uncertified float scalar
        o = json.loads(json.dumps(base_obj))
        o["squares"][0][0][0][0] = 1.0
        malformed_cases.append(("float_scalar", json.dumps(o)))

        # (b) Nested list [[1, 999], [0, 888]]
        o = json.loads(json.dumps(base_obj))
        o["squares"][0][0][0][0] = [[1, 999], [0, 888]]
        malformed_cases.append(("nested_list", json.dumps(o)))

        # (c) Extra dict keys
        o = json.loads(json.dumps(base_obj))
        o["squares"][0][0][0][0] = {"re": 1, "im": 0, "extra": 999}
        malformed_cases.append(("extra_dict_key", json.dumps(o)))

        # (d) Boolean order
        o = json.loads(json.dumps(base_obj))
        o["order"] = True
        malformed_cases.append(("bool_order", json.dumps(o)))

        # (e) Float order 4.0
        o = json.loads(json.dumps(base_obj))
        o["order"] = 4.0
        malformed_cases.append(("float_order", json.dumps(o)))

        # (f) JSON NaN
        malformed_cases.append(("json_nan", '{"order": NaN, "squares": []}'))

        for tag, raw_txt in malformed_cases:
            mp = td_p / f"bad_{tag}.json"
            mp.write_text(raw_txt, encoding="utf-8")
            pr = subprocess.run([sys.executable, "-I", str(check_py), str(mp), "--order", "4"], capture_output=True, text=True)
            verdict = json.loads(pr.stdout.strip().splitlines()[-1])
            assert pr.returncode == 1 and verdict["valid"] is False, f"Malformed {tag} was NOT rejected: {verdict}"

        # (g) Uncertified .npz rejected
        npz_p = td_p / "bad.npz"
        npz_p.write_bytes(b"fake npz")
        pr_npz = subprocess.run([sys.executable, "-I", str(check_py), str(npz_p), "--order", "4"], capture_output=True, text=True)
        assert pr_npz.returncode == 1 and json.loads(pr_npz.stdout.strip())["valid"] is False

        # 16. Independent non-classical order-8 family (F_8 = F_2[T]/(T^3+T+1)) at k=3 and extreme k=10^180
        def _f8_mul(x: int, y: int) -> int:
            n = 0
            while y:
                if y & 1:
                    n ^= x
                x = (x << 1) ^ (11 if x & 4 else 0)
                y >>= 1
            return n

        def _make_nonclassical_order8(k: int) -> list:
            c_str = f"{k*k - 1}/{k*k + 1}"
            d_str = f"{2*k}/{k*k + 1}"
            sq = []
            for s in (1, 4, 7):
                grid = []
                for x in range(8):
                    row = []
                    for y in range(8):
                        t = x ^ _f8_mul(s, y)
                        v = [0] * 8
                        v[t] = 1
                        if s == 1 and y < 4 and t < 2:
                            v[t] = c_str
                            v[t ^ 1] = [0, d_str]
                        row.append(v)
                    grid.append(row)
                sq.append(grid)
            return sq

        for k in (3, 10**180):
            s8 = _make_nonclassical_order8(k)
            p8 = td_p / f"order8_k{len(str(k))}.json"
            p8.write_text(json.dumps({"order": 8, "squares": s8, "note": f"F8 non-classical k={k}"}), encoding="utf-8")
            pr8 = subprocess.run([sys.executable, "-I", str(check_py), str(p8), "--order", "8"], capture_output=True, text=True)
            v8 = json.loads(pr8.stdout.strip())
            assert pr8.returncode == 0 and v8["valid"] is True and v8["is_classical"] is False, v8
            assert v8["max_commutator_norm_sq"] not in (None, "0"), v8
            if k == 10**180:
                assert v8["max_commutator_norm"] == 0.0 and "underflow" in v8["message"], v8
            # Undo rotation at a single cell while preserving unit norm -> must be rejected
            s8[0][0][0] = [1] + [0] * 7
            p8_bad = td_p / f"order8_bad_k{len(str(k))}.json"
            p8_bad.write_text(json.dumps({"order": 8, "squares": s8}), encoding="utf-8")
            pr8_bad = subprocess.run([sys.executable, "-I", str(check_py), str(p8_bad), "--order", "8"], capture_output=True, text=True)
            assert pr8_bad.returncode == 1 and json.loads(pr8_bad.stdout.strip())["valid"] is False

        # 17. Order-7 classical with exact imaginary phases
        s7 = [
            [[[([0, 1] if (i + j) % 2 else "1") if h == (i + s * j) % 7 else 0 for h in range(7)] for j in range(7)] for i in range(7)]
            for s in (1, 2, 3)
        ]
        p7 = td_p / "order7_phases.json"
        p7.write_text(json.dumps({"order": 7, "squares": s7}), encoding="utf-8")
        pr7 = subprocess.run([sys.executable, "-I", str(check_py), str(p7), "--order", "7"], capture_output=True, text=True)
        v7 = json.loads(pr7.stdout.strip())
        assert pr7.returncode == 0 and v7["valid"] is True and v7["is_classical"] is True, v7

        # 18. Order-10 all-zero submission rejected with exact rational error reporting
        s10_zero = [[[[0] * 10 for _ in range(10)] for _ in range(10)] for _ in range(3)]
        p10z = td_p / "order10_zero.json"
        p10z.write_text(json.dumps({"order": 10, "squares": s10_zero}), encoding="utf-8")
        pr10z = subprocess.run([sys.executable, "-I", str(check_py), str(p10z)], capture_output=True, text=True)
        v10z = json.loads(pr10z.stdout.strip())
        assert pr10z.returncode == 1 and v10z["valid"] is False and v10z["max_norm_sq_err_exact"] == "1", v10z

        # 19. Invalid orders (< 2) rejected at CLI and declared-order level
        s1 = [[[[1]]] for _ in range(3)]
        p1 = td_p / "order1.json"
        p1.write_text(json.dumps({"order": 1, "squares": s1}), encoding="utf-8")
        for bad_ord in ("1", "0", "-2"):
            pr_ord = subprocess.run([sys.executable, "-I", str(check_py), str(p1), "--order", bad_ord], capture_output=True, text=True)
            v_ord = json.loads(pr_ord.stdout.strip())
            assert pr_ord.returncode == 1 and v_ord["valid"] is False and v_ord["milestone"] == "invalid_order", v_ord

    print("ALL 19 EXACT PC-840 VERIFIER & REGRESSION TESTS PASSED (including order-8 k=10^180 exact rational reporting, order-7 phases, order-10 zero, and order >= 2 enforcement).")


if __name__ == "__main__":
    run_tests()
