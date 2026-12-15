import itertools
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "official_task" / "tests" / "files"))
import solver  # noqa: E402


def all_orbits():
    orbits = []
    for deg in range(7):
        for a in range(deg + 1):
            for b in range(a, deg - a + 1):
                c = deg - a - b
                if c >= b:
                    orbits.append((a, b, c))
    assert len(orbits) == 23
    return orbits


def build_basis():
    orbits = all_orbits()
    # Collect all (i,j) keys across all 23 unit-orbit materials
    poly_maps = []
    all_keys = set()
    mults = []
    for orb in orbits:
        perms = set(itertools.permutations(orb))
        mults.append(len(perms))
        full = {k: Fraction(1) for k in perms}
        R = solver.collapse(full)
        f1 = solver.deriv(full, 0)
        f2 = solver.deriv(full, 1)
        f11 = solver.deriv(f1, 0)
        f12 = solver.deriv(f1, 1)
        f22 = solver.deriv(f2, 1)
        f23 = solver.deriv(f2, 2)
        pr = solver.add(solver.shift(f1, 0, 2), full, -1)
        pt = solver.add(solver.shift(f2, 1, 2), full, -1)
        q = solver.add(pt, pr, -1)

        def eta(a):
            return solver.add(
                solver.add(
                    solver.shift(solver.deriv(a, 0), 0, Fraction(-4, 3)),
                    solver.shift(solver.deriv(a, 1), 1, Fraction(2, 3)),
                ),
                solver.shift(solver.deriv(a, 2), 2, Fraction(2, 3)),
            )

        D = solver.shift(solver.deriv(pr, 0), 0, 2)
        E = eta(pr)
        qd = solver.shift(solver.deriv(q, 0), 0, 2)
        qh = eta(q)
        G = solver.quotient_uv(solver.add(solver.collapse(f1), solver.collapse(f2), -1))
        polys = [
            R,
            solver.collapse(pr),
            solver.collapse(pt),
            solver.collapse(D),
            solver.collapse(E),
            solver.collapse(qd),
            solver.collapse(qh),
            solver.collapse(f1),
            solver.collapse(f2),
            solver.collapse(f11),
            solver.collapse(f12),
            solver.collapse(f22),
            solver.collapse(f23),
            G,
        ]
        for p in polys:
            all_keys.update(p.keys())
        poly_maps.append(polys)

    keys = sorted(all_keys)
    # Build float64 tensor: [23][len(keys)][14]
    basis = []
    for o in range(23):
        mat = []
        for ij in keys:
            mat.append([float(poly_maps[o][q].get(ij, 0)) for q in range(14)])
        basis.append(mat)

    data = {
        "orbits": [list(o) for o in orbits],
        "mults": mults,
        "keys": [list(k) for k in keys],
        "basis": basis,
    }
    (BASE / "work" / "basis.json").write_text(json.dumps(data))
    return data


C_SOURCE = r"""
#include <math.h>
#include <stdlib.h>

#define NORB 23
#define NKEYS 28
#define NQ 14
#define ENERGY_ALLOWANCE 2e-7

typedef struct {
    int valid;
    int fail_code;
    double C;
    double radius;
    double mass;
    double surface_mode;
    double min_mode;
    double acoustic_margin;
    double energy_margin;
    double maxstep;
    double last_r;
    double last_pr;
} EvalResult;

static int G_I[NKEYS];
static int G_J[NKEYS];
static double G_MULTS[NORB];
static double G_BASIS[NORB][NKEYS][NQ];
static int G_NKEYS = 0;

void init_basis(const int *ki, const int *kj, int nkeys, const double *mults, const double *basis_flat) {
    G_NKEYS = nkeys;
    for (int m = 0; m < nkeys; m++) {
        G_I[m] = ki[m];
        G_J[m] = kj[m];
    }
    for (int o = 0; o < NORB; o++) {
        G_MULTS[o] = mults[o];
        for (int m = 0; m < nkeys; m++) {
            for (int q = 0; q < NQ; q++) {
                G_BASIS[o][m][q] = basis_flat[(o * nkeys + m) * NQ + q];
            }
        }
    }
}

static inline double qmin(double a, double b, double c) {
    double m = c < (a + b + c) ? c : (a + b + c);
    if (a > 0.0 && 0.0 < -b && -b < 2.0 * a) {
        double v = c - (b * b) / (4.0 * a);
        if (v < m) m = v;
    }
    return m;
}

static inline double psd_val(double x0, double x1, double y0, double y1, double k) {
    double m = x0;
    if (x0 + x1 < m) m = x0 + x1;
    if (y0 < m) m = y0;
    if (y0 + y1 < m) m = y0 + y1;
    double q = qmin(x1 * y1 + k, x0 * y1 + x1 * y0 - k, x0 * y0);
    if (q < m) m = q;
    return m;
}

static inline double acoustic_margin_fn(const double *val, double u, double v, int *ok) {
    double f1 = val[7], f2 = val[8];
    if (f1 <= 1e-10 || f2 <= 1e-10) {
        *ok = 0;
        return -1.0;
    }
    double f11 = val[9], f12 = val[10], f22 = val[11], f23 = val[12], G = val[13];
    double a0 = 1.0 + v * G / f1;
    double a1 = (2.0 * u * f11 - v * G) / f1;
    double b0 = 1.0 + 2.0 * v * f22 / f2;
    double b1 = (u * G - 2.0 * v * f22) / f2;
    double c0 = 1.0 + v * (f22 - f23) / f2;
    double c1 = (u * G - v * (f22 - f23)) / f2;
    double t12 = 2.0 * f12 + G;
    double k = u * v * t12 * t12 / (f1 * f2);
    double tau = 1e-7;
    double m = psd_val(a0 + tau, a1, b0 + tau, b1, k);
    double m2 = psd_val(1.0 - a0 + tau, -a1, 1.0 - b0 + tau, -b1, k);
    if (m2 < m) m = m2;
    if (c0 + tau < m) m = c0 + tau;
    if (c0 + c1 + tau < m) m = c0 + c1 + tau;
    if (1.0 - c0 + tau < m) m = 1.0 - c0 + tau;
    if (1.0 - c0 - c1 + tau < m) m = 1.0 - c0 - c1 + tau;
    *ok = 1;
    return m;
}

static int eval_state(const double coeff[NKEYS][NQ], double d, double h, int acoustic,
                      double *out, double *u_out, double *v_out) {
    if (!(d > 0.0 && h > 0.0)) return -1;
    double v = pow(h, 2.0 / 3.0);
    double u = (d / v) * (d / v);
    if (!(0.0025 <= u && u <= 16.0 && 0.0025 <= v && v <= 16.0)) return -2;
    double us[7], vs[7];
    us[0] = 1.0; vs[0] = 1.0;
    for (int p = 1; p <= 6; p++) {
        us[p] = us[p - 1] * u;
        vs[p] = vs[p - 1] * v;
    }
    int nq = acoustic ? 14 : 7;
    double ab[14];
    for (int q = 0; q < nq; q++) { out[q] = 0.0; ab[q] = 0.0; }
    for (int m = 0; m < G_NKEYS; m++) {
        double w = us[G_I[m]] * vs[G_J[m]];
        for (int q = 0; q < nq; q++) {
            double term = w * coeff[m][q];
            out[q] += term;
            ab[q] += fabs(term);
        }
    }
    for (int q = 0; q < nq; q++) {
        if (!isfinite(out[q])) return -3;
        double mx = fabs(out[q]) > 1.0 ? fabs(out[q]) : 1.0;
        if (ab[q] > 1e5 * mx) return -4;
    }
    if (ab[0] > 1e6 * fabs(out[0]) || ab[3] > 1e6 * fabs(out[3])) return -5;
    if (acoustic && (ab[7] > 1e6 * fabs(out[7]) || ab[8] > 1e6 * fabs(out[8]))) return -5;
    *u_out = u;
    *v_out = v;
    return 0;
}

static int rhs_fn(const double coeff[NKEYS][NQ], double r, const double *y, double *ans) {
    double s[14], u, v;
    int st = eval_state(coeff, y[0], y[1], 0, s, &u, &v);
    if (st != 0) return st;
    double R = s[0], p = s[1], pt = s[2], D = s[3], E = s[4], qd = s[5], qh = s[6];
    double d = y[0], h = y[1], m = y[2], phi = y[3], z = y[4], x = y[5];
    double g = 1.0 - 2.0 * m / r;
    if (g <= 1e-9 || D <= 1e-9 || (R + p) <= 1e-9 || fabs(phi) > 40.0) return -6;
    double sg = sqrt(g);
    double q = pt - p;
    double H = R + p;
    double dh = -3.0 * (h - d / sg) / r;
    double ph = (m + r * r * r * p) / (r * r * g);
    double dp = 2.0 * q / r - H * ph;
    double dd = (d / D) * (dp - E * dh / h);
    double e3p = exp(3.0 * phi);
    double em3p = 1.0 / e3p;
    double dz = (-(3.0 + 3.0 * E / D) * z + sg * em3p * x / D) / r;
    double tq = (qd - q) / r;
    double pot = 4.0 * tq * tq + D * ((2.0 * q - 6.0 * qh) / (r * r) - 4.0 * dp / r + (6.0 * q / r - dp) * ph - 2.0 * H * p / g);
    double dx = 3.0 * E * x / (r * D) - (e3p / sg) * r * pot * z / D;
    ans[0] = dd; ans[1] = dh; ans[2] = r * r * R; ans[3] = ph; ans[4] = dz; ans[5] = dx;
    for (int k = 0; k < 6; k++) {
        if (!isfinite(ans[k]) || fabs(ans[k]) >= 1e12) return -7;
    }
    return 0;
}

static int rk4_step(const double coeff[NKEYS][NQ], double r, const double *y, double h, double *yn) {
    double k1[6], k2[6], k3[6], k4[6], yt[6];
    int st;
    if ((st = rhs_fn(coeff, r, y, k1)) != 0) return st;
    for (int i = 0; i < 6; i++) yt[i] = y[i] + 0.5 * h * k1[i];
    if ((st = rhs_fn(coeff, r + 0.5 * h, yt, k2)) != 0) return st;
    for (int i = 0; i < 6; i++) yt[i] = y[i] + 0.5 * h * k2[i];
    if ((st = rhs_fn(coeff, r + 0.5 * h, yt, k3)) != 0) return st;
    for (int i = 0; i < 6; i++) yt[i] = y[i] + h * k3[i];
    if ((st = rhs_fn(coeff, r + h, yt, k4)) != 0) return st;
    for (int i = 0; i < 6; i++) yn[i] = y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    return 0;
}

void evaluate_star(const double *c, int n, int audit, EvalResult *res) {
    res->valid = 0; res->fail_code = 0; res->C = 0.0; res->radius = 0.0; res->mass = 0.0;
    res->surface_mode = -1.0; res->min_mode = -1.0; res->acoustic_margin = -1.0;
    res->energy_margin = -1.0; res->maxstep = 0.0; res->last_r = 0.0; res->last_pr = 0.0;

    // Compute central energy rc and cancellation ratio
    double rc = 0.0, abs_sum = 0.0;
    for (int o = 0; o < NORB; o++) {
        rc += G_MULTS[o] * c[o];
        abs_sum += G_MULTS[o] * fabs(c[o]);
    }
    if (!(rc > 1e-12)) { res->fail_code = 1; return; }
    if (abs_sum / rc > 1000.0) { res->fail_code = 2; return; }

    double coeff[NKEYS][NQ];
    double inv_rc = 1.0 / rc;
    for (int m = 0; m < G_NKEYS; m++) {
        for (int q = 0; q < NQ; q++) {
            double s = 0.0;
            for (int o = 0; o < NORB; o++) {
                if (c[o] != 0.0) s += c[o] * G_BASIS[o][m][q];
            }
            coeff[m][q] = s * inv_rc;
        }
    }

    double full[14], u, v;
    if (eval_state(coeff, 1.0, 1.0, 1, full, &u, &v) != 0) { res->fail_code = 3; return; }
    int aok = 0;
    double am = acoustic_margin_fn(full, u, v, &aok);
    res->acoustic_margin = am;
    if (!aok || am < -1e-14) { res->fail_code = 4; return; }
    double R = full[0], p = full[1], pt = full[2], D = full[3], E = full[4];
    if (p <= 1e-8 || D <= 1e-8 || (D + E) <= 1e-8) { res->fail_code = 5; return; }
    double c_em = R - (p > pt ? p : pt);
    res->energy_margin = c_em;
    if (c_em < -ENERGY_ALLOWANCE) { res->fail_code = 6; return; }

    double d2 = -((R + p) * (R / 3.0 + p) + R * E) / (2.0 * D);
    double h2 = (3.0 * d2 + R) / 5.0;
    double phi2 = (R / 3.0 + p) / 2.0;
    double chi0 = 3.0 * (D + E);

    double step_h = 1.0 / (double)n;
    double r = step_h / 4.0;
    double mx2 = fabs(d2);
    if (fabs(h2) > mx2) mx2 = fabs(h2);
    if (fabs(phi2) > mx2) mx2 = fabs(phi2);
    if (mx2 * r * r > 1e-6 && n >= 2048) { res->fail_code = 7; return; }

    double y[6] = {1.0 + d2 * r * r, 1.0 + h2 * r * r, r * r * r / 3.0, phi2 * r * r, 1.0, chi0};
    double margin = am, energy = c_em, minz = 1.0, maxstep = 0.0;
    double step_lim = (n >= 2048) ? 0.02 : 0.5;
    int max_steps = 12 * n;

    for (int step = 0; step < max_steps; step++) {
        double ss[14];
        if (eval_state(coeff, y[0], y[1], audit, ss, &u, &v) != 0) {
            res->fail_code = 8; res->last_r = r; res->C = y[2] / r; return;
        }
        res->last_r = r; res->last_pr = ss[1]; res->C = y[2] / r;
        if (audit) {
            double am_s = acoustic_margin_fn(ss, u, v, &aok);
            if (am_s < margin) margin = am_s;
            res->acoustic_margin = margin;
            double e_s = ss[0] - ss[1];
            if (ss[0] - ss[2] < e_s) e_s = ss[0] - ss[2];
            if (ss[1] < e_s) e_s = ss[1];
            if (ss[2] < e_s) e_s = ss[2];
            if (e_s < energy) energy = e_s;
            res->energy_margin = energy;
            if (!aok || margin < -1e-14) { res->fail_code = 9; return; }
            if (energy < -ENERGY_ALLOWANCE) { res->fail_code = 10; return; }
        }
        if (y[4] < minz) minz = y[4];
        res->min_mode = minz;
        if (minz <= 1e-6) { res->fail_code = 11; return; }

        double yn[6], sn[14];
        if (rk4_step(coeff, r, y, step_h, yn) != 0) { res->fail_code = 12; return; }
        if (eval_state(coeff, yn[0], yn[1], 0, sn, &u, &v) != 0) { res->fail_code = 13; return; }

        if (sn[1] <= 0.0) {
            double lo = 0.0, hi = step_h, ym[6], sm[14];
            for (int it = 0; it < 30; it++) {
                double mid = 0.5 * (lo + hi);
                if (rk4_step(coeff, r, y, mid, ym) != 0 || eval_state(coeff, ym[0], ym[1], 0, sm, &u, &v) != 0) {
                    res->fail_code = 14; return;
                }
                if (sm[1] > 0.0) lo = mid; else hi = mid;
            }
            double mid = 0.5 * (lo + hi);
            if (rk4_step(coeff, r, y, mid, yn) != 0) { res->fail_code = 15; return; }
            r += mid;
            if (r >= 12.0) { res->fail_code = 16; return; }
            for (int i = 0; i < 6; i++) {
                double sc = fabs(y[i] - yn[i]) / (1.0 + fabs(y[i]));
                if (sc > maxstep) maxstep = sc;
            }
            if (maxstep > step_lim) { res->fail_code = 17; return; }
            if (eval_state(coeff, yn[0], yn[1], 1, ss, &u, &v) != 0) { res->fail_code = 18; return; }
            double dummy[6];
            if (rhs_fn(coeff, r, yn, dummy) != 0) { res->fail_code = 19; return; }
            double am_s = acoustic_margin_fn(ss, u, v, &aok);
            if (am_s < margin) margin = am_s;
            double e_s = ss[0] - ss[1];
            if (ss[0] - ss[2] < e_s) e_s = ss[0] - ss[2];
            if (ss[2] < e_s) e_s = ss[2];
            if (e_s < energy) energy = e_s;
            if (yn[4] < minz) minz = yn[4];
            res->acoustic_margin = margin;
            res->energy_margin = energy;
            res->min_mode = minz;
            res->maxstep = maxstep;
            res->radius = r;
            res->mass = yn[2];
            res->C = yn[2] / r;
            double denom = fabs(yn[4]) > 1e-12 ? fabs(yn[4]) : 1e-12;
            double surf = yn[5] / (chi0 * denom);
            res->surface_mode = surf;
            if (!aok || margin < -1e-14) { res->fail_code = 20; return; }
            if (energy < -ENERGY_ALLOWANCE) { res->fail_code = 21; return; }
            if (minz <= 1e-6) { res->fail_code = 22; return; }
            if (surf <= 1e-4 || minz <= 1e-4) { res->fail_code = 23; return; }
            res->valid = 1;
            return;
        }
        for (int i = 0; i < 6; i++) {
            double sc = fabs(y[i] - yn[i]) / (1.0 + fabs(y[i]));
            if (sc > maxstep) maxstep = sc;
        }
        if (maxstep > step_lim) { res->fail_code = 24; return; }
        for (int i = 0; i < 6; i++) y[i] = yn[i];
        r += step_h;
    }
    res->fail_code = 25;
}
"""


def main():
    (BASE / "work").mkdir(parents=True, exist_ok=True)
    data = build_basis()
    c_path = BASE / "work" / "fast_solver.c"
    so_path = BASE / "work" / "libfast_solver.so"
    c_path.write_text(C_SOURCE)
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"])
    print(f"Compiled {so_path} cleanly (nkeys={len(data['keys'])})")

    # Verify against official Python solver.py
    import ctypes
    import time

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

    lib = ctypes.CDLL(str(so_path))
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

    nkeys = len(data["keys"])
    ki = (ctypes.c_int * nkeys)(*[k[0] for k in data["keys"]])
    kj = (ctypes.c_int * nkeys)(*[k[1] for k in data["keys"]])
    mults = (ctypes.c_double * 23)(*data["mults"])
    flat = []
    for o in range(23):
        for m in range(nkeys):
            flat.extend(data["basis"][o][m])
    bf = (ctypes.c_double * len(flat))(*flat)
    lib.init_basis(ki, kj, nkeys, mults, bf)

    # Test stiff fluid: (0,0,0): 0.5, (1,1,1): 2.0
    orbits = [tuple(o) for o in data["orbits"]]
    c_arr = (ctypes.c_double * 23)(*([0.0] * 23))
    c_arr[orbits.index((0, 0, 0))] = 0.5
    c_arr[orbits.index((1, 1, 1))] = 2.0

    res = EvalResult()
    t0 = time.monotonic()
    for _ in range(100):
        lib.evaluate_star(c_arr, 256, 1, ctypes.byref(res))
    t1 = time.monotonic()
    print(f"C n=256 (100 runs): {(t1-t0)*10:.3f} ms/run | valid={res.valid} C={res.C:.12f} surf={res.surface_mode:.8f}")

    res4096 = EvalResult()
    lib.evaluate_star(c_arr, 4096, 1, ctypes.byref(res4096))
    mat = solver.Material([((0, 0, 0), Fraction(1, 2)), ((1, 1, 1), Fraction(2, 1))])
    py4096 = solver.integrate(mat, 4096)
    print(f"C  n=4096: C={res4096.C:.15f} surf={res4096.surface_mode:.12f}")
    print(f"Py n=4096: C={py4096['C']:.15f} surf={py4096['surface_mode']:.12f}")
    print(f"Diff C = {abs(res4096.C - py4096['C']):.3e}, Diff surf = {abs(res4096.surface_mode - py4096['surface_mode']):.3e}")


if __name__ == "__main__":
    main()
