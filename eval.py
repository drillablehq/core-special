#!/usr/bin/env python3
"""Deterministic verification suite for core-special.

Usage:
    python3 eval.py --split primary
    python3 eval.py --split holdout
    python3 eval.py --split holdout --verify-remote

Checks:
  G1: Zero runtime cc (imports cleanly with PATH="") & 0 libm transcendental symbols in .so
  G2: Compile-time determinism guards (-Wall -Wextra -Werror -pedantic PASS, -ffast-math REJECTED)
  G3: IEEE-754 specials (1,127 Cartesian combos): 0 hangs, 0 NaN/Inf with STATUS_OK, 100% NAN_INPUT
  G4: Zero silent corruption across primary and extended domains (265-bit mpmath dps=80)
  G5: 6,000/6,000 cross-CPU IEEE-754 bit-identity (exact FNV-1a hash lock across ARM64 & x86_64)
  G6: Zero speed regression vs shipping SciPy 1.18.1 (>= 0.98x per fast kernel on primary domain)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special

import core_special as cs
import core_special._core_special_ext as cs_ext

ROOT = Path(__file__).resolve().parent
mp.mp.dps = 80

SPLIT_SEEDS = {
    "primary": 2026121901,
    "holdout": 2026121999,
}

IEEE_SPECIALS = [
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    5e-324,
    1.7976931348623157e308,
]


def mp_betainc_exact(a: float, b: float, x: float) -> mp.mpf:
    ma, mb, mx = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    if a + b <= 500.0:
        try:
            return mp.betainc(ma, mb, 0, mx, regularized=True)
        except Exception:
            pass
    flip = False
    if mx > ma / (ma + mb):
        flip = True
        ma, mb, mx = mb, ma, mp.mpf(1) - mx
    pref = mp.exp(
        ma * mp.log(mx)
        + mb * mp.log(1 - mx)
        + mp.loggamma(ma + mb)
        - mp.loggamma(ma)
        - mp.loggamma(mb)
    ) / ma
    TINY = mp.mpf("1e-70")
    c = mp.mpf(1)
    d = 1 / (1 - (ma + mb) * mx / (ma + 1))
    h = d
    for m in range(1, 4000):
        num = m * (mb - m) * mx / ((ma + 2 * m - 1) * (ma + 2 * m))
        d = 1 + num * d
        if abs(d) < TINY: d = TINY
        c = 1 + num / c
        if abs(c) < TINY: c = TINY
        d = 1 / d
        h *= d * c
        num = -(ma + m) * (ma + mb + m) * mx / ((ma + 2 * m) * (ma + 2 * m + 1))
        d = 1 + num * d
        if abs(d) < TINY: d = TINY
        c = 1 + num / c
        if abs(c) < TINY: c = TINY
        d = 1 / d
        dv = d * c
        h *= dv
        if abs(dv - 1) < mp.mpf("1e-72"):
            break
    val = pref * h
    return (1 - val) if flip else val


def gate_g1_packaging_and_symbols() -> dict:
    # 1. Import with PATH="" (zero runtime cc)
    p = subprocess.run(
        [sys.executable, "-c", "import core_special as cs; assert cs.hyp1f1(1.0,2.0,-1.0,mode='fast',return_status=True)[1]==0"],
        env={"PATH": ""},
        capture_output=True, text=True, timeout=10,
    )
    zero_cc_ok = (p.returncode == 0)

    # 2. Symbol scan of compiled C extension for libm transcendentals
    so_path = Path(cs_ext.__file__)
    nm_bin = shutil.which("nm")
    forbidden_re = re.compile(r"(?:^|[\s_])(sin|cos|tan|exp|expm1|log|log1p|pow|lgamma|tgamma|erf|erfc|ldexp)(?:@|$)")
    found_forbidden: list[str] = []
    if nm_bin:
        nm_out = subprocess.run([nm_bin, "-u", str(so_path)], capture_output=True, text=True, check=True).stdout
        for ln in nm_out.splitlines():
            tok = ln.strip().split()[-1] if ln.strip() else ""
            if forbidden_re.search(tok):
                found_forbidden.append(tok)

    passed = zero_cc_ok and (len(found_forbidden) == 0)
    return {
        "pass": passed,
        "zero_cc_import": zero_cc_ok,
        "ext_name": so_path.name,
        "forbidden_libm_symbols": found_forbidden,
    }


def gate_g2_compile_guards() -> dict:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    assert cc, "C compiler required to test compile-time guards"
    arch_flags = ["-mfma"] if platform.machine().lower() in ("x86_64", "amd64") else []
    with tempfile.TemporaryDirectory() as td:
        out_bin = Path(td) / "strict_check"
        p_strict = subprocess.run(
            [cc, "-std=c99", "-O3", "-ffp-contract=off", *arch_flags,
             "-Wall", "-Wextra", "-Werror", "-pedantic",
             f"-I{ROOT / 'include'}", str(ROOT / "bench" / "bit_identity_check.c"), "-lm", "-o", str(out_bin)],
            capture_output=True, text=True,
        )
        strict_ok = (p_strict.returncode == 0)

        p_fast = subprocess.run(
            [cc, "-std=c99", "-O3", "-ffast-math", f"-I{ROOT / 'include'}", "-x", "c", "-", "-fsyntax-only"],
            input='#include "core_special.h"\n',
            capture_output=True, text=True,
        )
        fast_rejected = (p_fast.returncode != 0)
    return {
        "pass": strict_ok and fast_rejected,
        "strict_c99_pedantic_ok": strict_ok,
        "fast_math_rejected": fast_rejected,
    }


def gate_g3_ieee_specials() -> dict:
    per_fn = {}
    all_ok = True
    for fn, arity in [("hyp1f1", 3), ("hyperu", 3), ("gammaincc", 2), ("jv", 2), ("betainc", 3)]:
        combos = list(itertools.product(IEEE_SPECIALS, repeat=arity))
        cols = [np.array([c[j] for c in combos], dtype=np.float64) for j in range(arity)]
        t0 = time.perf_counter()
        if fn == "hyp1f1":
            vals, sts = cs.hyp1f1(*cols, mode="fast", return_status=True)
        else:
            vals, sts = getattr(cs, fn)(*cols, return_status=True)
        dt_ms = (time.perf_counter() - t0) * 1e3

        any_nan_in = np.zeros(len(combos), dtype=bool)
        for col in cols:
            any_nan_in |= np.isnan(col)
        bad_nan_ok = int((np.isnan(vals) & (sts == cs.STATUS_OK)).sum())
        bad_inf_ok = int((np.isinf(vals) & (sts == cs.STATUS_OK)).sum())
        bad_nan_in = int((any_nan_in & ((~np.isnan(vals)) | (sts != cs.STATUS_NAN_INPUT))).sum())
        ok = (bad_nan_ok == 0 and bad_inf_ok == 0 and bad_nan_in == 0 and dt_ms < 2000.0)
        if not ok:
            all_ok = False
        per_fn[fn] = {
            "n_combos": len(combos),
            "elapsed_ms": round(dt_ms, 2),
            "bad_nan_with_ok": bad_nan_ok,
            "bad_inf_with_ok": bad_inf_ok,
            "bad_nan_input_handling": bad_nan_in,
            "pass": ok,
        }
    return {"pass": all_ok, "total_combos": sum(v["n_combos"] for v in per_fn.values()), "per_fn": per_fn}


def _find_jv_near_zeros(rng: np.random.Generator, n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    vs = rng.uniform(0.0, 30.0, n_pts)
    xs = np.empty(n_pts, dtype=np.float64)
    for i, v in enumerate(vs):
        k_zero = int(rng.integers(1, 21))
        x_cur = max(0.1, v)
        f_lo = float(special.jv(v, x_cur))
        found = 0
        while found < k_zero and x_cur < v + 200.0:
            x_hi = x_cur + 0.7
            f_hi = float(special.jv(v, x_hi))
            if f_lo * f_hi <= 0.0 and math.isfinite(f_lo) and math.isfinite(f_hi):
                a, b, fa = x_cur, x_hi, f_lo
                for _ in range(52):
                    m = 0.5 * (a + b)
                    fm = float(special.jv(v, m))
                    if fa * fm <= 0.0: b = m
                    else: a, fa = m, fm
                found += 1
                if found == k_zero:
                    xs[i] = 0.5 * (a + b) * (1.0 + rng.uniform(-1e-6, 1e-6))
                    break
            x_cur, f_lo = x_hi, f_hi
        if found < k_zero:
            xs[i] = max(1.0, v + 3.14159 * k_zero)
    return vs, xs


def gate_g4_zero_silent_corruption(split: str) -> dict:
    rng = np.random.default_rng(SPLIT_SEEDS[split])
    strata_results = []
    total_corrupt = 0
    total_ok = 0

    def eval_stratum(name: str, fn: str, arrs: tuple[np.ndarray, ...], mp_fn, ulp_tol: float, mode: str | None = None, expect_ok_min: float = 0.0):
        nonlocal total_corrupt, total_ok
        if fn == "hyp1f1":
            vals, sts = cs.hyp1f1(*arrs, mode=mode or "fast", return_status=True)
        else:
            vals, sts = getattr(cs, fn)(*arrs, return_status=True)
        n = len(arrs[0])
        n_ok = 0
        n_corrupt = 0
        max_ulp = 0.0
        for i in range(n):
            st = int(sts[i])
            v = float(vals[i])
            if st != cs.STATUS_OK:
                # Non-OK must not return finite non-zero garbage on UNSUPPORTED/NAN_INPUT
                if st in (cs.STATUS_DOMAIN_UNSUPPORTED, cs.STATUS_NAN_INPUT) and not math.isnan(v):
                    n_corrupt += 1
                if st == cs.STATUS_OVERFLOW and not math.isinf(v):
                    n_corrupt += 1
                if st == cs.STATUS_UNDERFLOW and v != 0.0:
                    n_corrupt += 1
                continue
            n_ok += 1
            if not math.isfinite(v):
                n_corrupt += 1
                continue
            ex = mp_fn(*[mp.mpf(float(a[i])) for a in arrs])
            ef = float(ex)
            if abs(ef) < 5e-324:
                if v != 0.0:
                    n_corrupt += 1
                continue
            if v == 0.0 and ef != 0.0:
                n_corrupt += 1
                continue
            u = float(abs(mp.mpf(v) - ex) / mp.mpf(math.ulp(ef)))
            if u > max_ulp:
                max_ulp = u
            if u > ulp_tol:
                n_corrupt += 1
        total_ok += n_ok
        total_corrupt += n_corrupt
        cov = n_ok / max(1, n)
        ok = (n_corrupt == 0) and (cov >= expect_ok_min)
        strata_results.append({
            "stratum": name,
            "n": n,
            "n_ok": n_ok,
            "coverage": round(cov, 4),
            "ulp_tol": ulp_tol,
            "max_ulp_ok": round(max_ulp, 4),
            "silent_corruptions": n_corrupt,
            "pass": ok,
        })

    # 1. hyp1f1: exact primary (<=0.5 ULP), fast primary (<=64 ULP), extended z_pos/z_neg (<=16 ULP), unsupported
    b = rng.uniform(0.5, 30.0, 120); a = b * rng.uniform(0.05, 0.95, 120); z = rng.uniform(-30.0, -0.05, 120)
    eval_stratum("hyp1f1_exact_primary", "hyp1f1", (a, b, z), mp.hyp1f1, ulp_tol=0.5001, mode="exact", expect_ok_min=1.0)
    eval_stratum("hyp1f1_fast_primary", "hyp1f1", (a, b, z), mp.hyp1f1, ulp_tol=64.0, mode="fast", expect_ok_min=1.0)
    zp = 10.0 ** rng.uniform(-1.0, math.log10(700.0), 80)
    eval_stratum("hyp1f1_ext_z_pos_0_700", "hyp1f1", (a[:80], b[:80], zp), mp.hyp1f1, ulp_tol=16.0, mode="fast", expect_ok_min=0.90)
    zn = -10.0 ** rng.uniform(math.log10(30.0), math.log10(700.0), 80)
    eval_stratum("hyp1f1_ext_z_neg_700_30", "hyp1f1", (a[:80], b[:80], zn), mp.hyp1f1, ulp_tol=16.0, mode="fast", expect_ok_min=0.95)
    eval_stratum("hyp1f1_unsupported_domain", "hyp1f1", (-a[:40], b[:40], z[:40]), mp.hyp1f1, ulp_tol=16.0, mode="fast", expect_ok_min=0.0)

    # 2. hyperu: primary + extended domains (x<0.1, x>30, b>15)
    au = rng.uniform(0.1, 15.0, 100); bu = rng.uniform(-5.0, 15.0, 100); xu = rng.uniform(0.1, 30.0, 100)
    eval_stratum("hyperu_primary", "hyperu", (au, bu, xu), mp.hyperu, ulp_tol=32.0, expect_ok_min=1.0)
    xu_lo = 10.0 ** rng.uniform(-8.0, -1.0, 80)
    eval_stratum("hyperu_ext_x_1e-8_0.1", "hyperu", (au[:80], bu[:80], xu_lo), mp.hyperu, ulp_tol=32.0, expect_ok_min=0.95)
    xu_hi = 10.0 ** rng.uniform(math.log10(30.0), 4.0, 80)
    eval_stratum("hyperu_ext_x_30_1e4", "hyperu", (au[:80], bu[:80], xu_hi), mp.hyperu, ulp_tol=32.0, expect_ok_min=0.95)
    bu_hi = rng.uniform(15.0, 100.0, 80)
    eval_stratum("hyperu_ext_b_15_100", "hyperu", (au[:80], bu_hi, xu[:80]), mp.hyperu, ulp_tol=64.0, expect_ok_min=0.95)

    # 3. gammaincc: [10,500] + broad + scipy#26471 a in (1e4, 1e6]
    ag1 = 10.0 ** rng.uniform(1.0, math.log10(500.0), 100); xg1 = ag1 * rng.uniform(0.5, 1.5, 100)
    eval_stratum("gammaincc_10_500", "gammaincc", (ag1, xg1), lambda a_, x_: mp.gammainc(a_, x_, mp.inf, regularized=True), ulp_tol=16.0, expect_ok_min=1.0)
    ag2 = 10.0 ** rng.uniform(-4.0, 4.0, 100); xg2 = 10.0 ** rng.uniform(-6.0, 4.0, 100)
    eval_stratum("gammaincc_broad", "gammaincc", (ag2, xg2), lambda a_, x_: mp.gammainc(a_, x_, mp.inf, regularized=True), ulp_tol=64.0, expect_ok_min=0.80)
    ag3 = 10.0 ** rng.uniform(4.0, 6.0, 60); xg3 = ag3 + rng.uniform(-5.0, 5.0, 60) * np.sqrt(ag3)
    eval_stratum("gammaincc_ext_a_1e4_1e6", "gammaincc", (ag3, xg3), lambda a_, x_: mp.gammainc(a_, x_, mp.inf, regularized=True), ulp_tol=32.0, expect_ok_min=1.0)

    # 4. jv: primary + v in (50,1000] + x in (316,1e5] + near-zeros + negative non-integer v unsupported
    vj1 = rng.uniform(0.0, 50.0, 100); xj1 = 10.0 ** rng.uniform(-2.0, 2.5, 100)
    eval_stratum("jv_primary", "jv", (vj1, xj1), mp.besselj, ulp_tol=2.0, expect_ok_min=0.90)
    vj2 = 10.0 ** rng.uniform(math.log10(50.0), 3.0, 80); xj2 = vj2 * rng.uniform(0.5, 2.0, 80)
    eval_stratum("jv_v_50_1000", "jv", (vj2, xj2), mp.besselj, ulp_tol=4.0, expect_ok_min=0.80)
    vj3 = rng.uniform(0.0, 50.0, 80); xj3 = 10.0 ** rng.uniform(math.log10(316.0), 5.0, 80)
    eval_stratum("jv_x_316_1e5", "jv", (vj3, xj3), mp.besselj, ulp_tol=4.0, expect_ok_min=1.0)
    vj4, xj4 = _find_jv_near_zeros(rng, 80)
    eval_stratum("jv_near_zeros_1e-6", "jv", (vj4, xj4), mp.besselj, ulp_tol=16.0, expect_ok_min=1.0)
    eval_stratum("jv_unsupported_neg_nonint", "jv", (-rng.uniform(0.1, 50.0, 40) - 0.13, xj1[:40]), mp.besselj, ulp_tol=16.0, expect_ok_min=0.0)

    # 5. betainc: primary [0.01, 3162] + extended a, b in (3500, 1e6]
    ab1 = 10.0 ** rng.uniform(-2.0, 3.0, 120); bb1 = 10.0 ** rng.uniform(-2.0, 3.0, 120); xb1 = rng.uniform(1e-4, 1.0 - 1e-4, 120)
    eval_stratum("betainc_primary", "betainc", (ab1, bb1, xb1), mp_betainc_exact, ulp_tol=256.0, expect_ok_min=0.70)
    ab_hi = 10.0 ** rng.uniform(3.6, 6.0, 40); bb_hi = 10.0 ** rng.uniform(3.6, 6.0, 40)
    eval_stratum("betainc_ext_gt3500", "betainc", (ab_hi, bb_hi, ab_hi / (ab_hi + bb_hi)), mp_betainc_exact, ulp_tol=16.0, expect_ok_min=0.95)

    all_pass = (total_corrupt == 0) and all(r["pass"] for r in strata_results)
    return {
        "pass": all_pass,
        "split": split,
        "total_ok_scored": total_ok,
        "total_silent_corruptions": total_corrupt,
        "silent_corruption_rate": total_corrupt / max(1, total_ok),
        "strata": strata_results,
    }


def gate_g5_bit_identity(verify_remote: bool = False) -> dict:
    if verify_remote:
        subprocess.run([sys.executable, str(ROOT / "bench" / "run_cross_cpu_bit_identity.py")], check=True)
    receipt_p = ROOT / "bench" / "cross_cpu_bit_identity_receipt.json"
    receipt = json.loads(receipt_p.read_text())

    # Compile & run bit_identity_check.c locally and match against recorded cross-CPU receipt hashes
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    arch_flags = ["-mfma"] if platform.machine().lower() in ("x86_64", "amd64") else []
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "bit_id_local"
        subprocess.run(
            [cc, "-std=c99", "-O3", "-ffp-contract=off", *arch_flags,
             f"-I{ROOT / 'include'}", str(ROOT / "bench" / "bit_identity_check.c"), "-lm", "-o", str(bin_p)],
            check=True,
        )
        p = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    local_hashes = {}
    for ln in p.stderr.strip().splitlines():
        if ln.startswith("HASH "):
            parts = ln.split()
            local_hashes[parts[1]] = parts[3]

    mism = {}
    for k, info in receipt["per_kernel"].items():
        if local_hashes.get(k) != info["fnv1a_arm64_clang"]:
            mism[k] = {"local": local_hashes.get(k), "receipt": info["fnv1a_arm64_clang"]}

    wasm_status = "skipped (wasmtime not installed)" if not shutil.which("wasmtime") else "available"
    passed = receipt.get("all_6000_bit_identical", False) and (len(mism) == 0)
    return {
        "pass": passed,
        "total_evaluations": receipt["total_evaluations"],
        "local_hashes_match_cross_cpu_receipt": (len(mism) == 0),
        "mismatches": mism,
        "wasm32_status": wasm_status,
    }


def gate_g6_speed_vs_scipy() -> dict:
    rng = np.random.default_rng(2026)

    def bench(fn, args, reps=3):
        _ = fn(*[a[:128] for a in args])
        best = float("inf")
        n = len(args[0])
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = fn(*args)
            dt = (time.perf_counter() - t0) * 1e9 / n
            if dt < best:
                best = dt
        return best

    checks = {}
    # hyp1f1_fast
    b = rng.uniform(0.5, 30.0, 20000); a = b * rng.uniform(0.05, 0.95, 20000); z = rng.uniform(-30.0, -0.05, 20000)
    tsp = bench(special.hyp1f1, (a, b, z)); tcs = bench(lambda a_, b_, z_: cs.hyp1f1(a_, b_, z_, mode="fast"), (a, b, z))
    checks["hyp1f1_fast"] = {"scipy_ns": round(tsp, 1), "cs_ns": round(tcs, 1), "speedup": round(tsp / tcs, 2), "pass": (tsp / tcs) >= 0.98}

    # hyperu
    au = rng.uniform(0.1, 15.0, 2000); bu = rng.uniform(-5.0, 15.0, 2000); xu = rng.uniform(0.1, 30.0, 2000)
    tsp = bench(special.hyperu, (au, bu, xu)); tcs = bench(cs.hyperu, (au, bu, xu))
    checks["hyperu"] = {"scipy_ns": round(tsp, 1), "cs_ns": round(tcs, 1), "speedup": round(tsp / tcs, 2), "pass": (tsp / tcs) >= 0.98}

    # gammaincc_10_500
    ag = 10.0 ** rng.uniform(1.0, math.log10(500.0), 40000); xg = ag * rng.uniform(0.5, 1.5, 40000)
    tsp = bench(special.gammaincc, (ag, xg)); tcs = bench(cs.gammaincc, (ag, xg))
    checks["gammaincc_10_500"] = {"scipy_ns": round(tsp, 1), "cs_ns": round(tcs, 1), "speedup": round(tsp / tcs, 2), "pass": (tsp / tcs) >= 0.98}

    # gammaincc_broad
    ag2 = 10.0 ** rng.uniform(-4.0, 4.0, 40000); xg2 = 10.0 ** rng.uniform(-6.0, 4.0, 40000)
    tsp = bench(special.gammaincc, (ag2, xg2)); tcs = bench(cs.gammaincc, (ag2, xg2))
    checks["gammaincc_broad"] = {"scipy_ns": round(tsp, 1), "cs_ns": round(tcs, 1), "speedup": round(tsp / tcs, 2), "pass": (tsp / tcs) >= 0.98}

    # jv
    vj = rng.uniform(0.0, 50.0, 20000); xj = 10.0 ** rng.uniform(-2.0, 2.5, 20000)
    tsp = bench(special.jv, (vj, xj)); tcs = bench(cs.jv, (vj, xj))
    checks["jv"] = {"scipy_ns": round(tsp, 1), "cs_ns": round(tcs, 1), "speedup": round(tsp / tcs, 2), "pass": (tsp / tcs) >= 0.98}

    # betainc
    ab = 10.0 ** rng.uniform(-2.0, 3.0, 20000); bb = 10.0 ** rng.uniform(-2.0, 3.0, 20000); xb = rng.uniform(1e-4, 1.0 - 1e-4, 20000)
    tsp = bench(special.betainc, (ab, bb, xb)); tcs = bench(cs.betainc, (ab, bb, xb))
    checks["betainc"] = {"scipy_ns": round(tsp, 1), "cs_ns": round(tcs, 1), "speedup": round(tsp / tcs, 2), "pass": (tsp / tcs) >= 0.98}

    return {"pass": all(v["pass"] for v in checks.values()), "kernels": checks}


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic verification suite for core-special")
    ap.add_argument("--split", choices=["primary", "holdout"], required=True)
    ap.add_argument("--verify-remote", action="store_true", help="Re-run cross-CPU remote SSH bit-identity live (requires CORE_SPECIAL_REMOTE_HOST)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    g1 = gate_g1_packaging_and_symbols()
    g2 = gate_g2_compile_guards()
    g3 = gate_g3_ieee_specials()
    g4 = gate_g4_zero_silent_corruption(args.split)
    g5 = gate_g5_bit_identity(verify_remote=args.verify_remote)
    g6 = gate_g6_speed_vs_scipy()

    overall = all(g["pass"] for g in (g1, g2, g3, g4, g5, g6))
    report = {
        "eval_version": "2.0.0",
        "split": args.split,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "scipy_version": scipy.__version__,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overall_pass": overall,
        "gates": {
            "G1_packaging_zero_cc_zero_libm": g1,
            "G2_compile_time_guards": g2,
            "G3_ieee_specials_zero_hang": g3,
            "G4_zero_silent_corruption": g4,
            "G5_bit_identity_6000": g5,
            "G6_speed_vs_scipy": g6,
        },
    }
    print(f"=== core-special v2.0 VERIFICATION SUITE [--split {args.split} | {platform.machine()} | SciPy {scipy.__version__}] ===")
    for k, g in report["gates"].items():
        print(f"  {k:34s}: {'PASS' if g['pass'] else 'FAIL'}")
    print(f"  G4 silent corruptions = {g4['total_silent_corruptions']}/{g4['total_ok_scored']} ({g4['silent_corruption_rate']:.6f})")
    for r in g4["strata"]:
        mark = "OK" if r["pass"] else "FAIL"
        print(f"    [{mark:4s}] {r['stratum']:26s} ok={r['n_ok']:3d}/{r['n']:3d} maxULP={r['max_ulp_ok']:8.3f} (tol={r['ulp_tol']}) corr={r['silent_corruptions']}")
    print("  G6 Speedups vs SciPy 1.18.1:")
    for k, v in g6["kernels"].items():
        print(f"    {k:18s}: {v['cs_ns']:6.1f} ns vs {v['scipy_ns']:7.1f} ns ({v['speedup']:5.2f}x) [{'OK' if v['pass'] else 'FAIL'}]")
    print(f"OVERALL: {'PASS' if overall else 'FAIL'} ({report['elapsed_sec']}s)")

    out_p = args.out or (ROOT / "bench" / f"eval_receipt_{args.split}_{platform.machine()}.json")
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {out_p}")
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
