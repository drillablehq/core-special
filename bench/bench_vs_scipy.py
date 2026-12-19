#!/usr/bin/env python3
"""Deterministic 265-bit mpmath head-to-head benchmark: core-special vs shipping SciPy 1.18.1."""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import core_special as cs

mp.mp.dps = 80  # ~265-bit high-precision reference


def ulp_err(got: float, exact: mp.mpf) -> float:
    if not math.isfinite(got):
        return float("inf")
    ef = float(exact)
    if ef == 0.0:
        return 0.0 if got == 0.0 else float("inf")
    return float(abs(mp.mpf(got) - exact) / mp.mpf(math.ulp(ef)))


def mp_betainc_exact(a: float, b: float, x: float) -> mp.mpf:
    ma, mb, mx = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    try:
        return mp.betainc(ma, mb, 0, mx, regularized=True)
    except Exception:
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
        for m in range(1, 2000):
            num = m * (mb - m) * mx / ((ma + 2 * m - 1) * (ma + 2 * m))
            d = 1 + num * d
            if abs(d) < TINY:
                d = TINY
            c = 1 + num / c
            if abs(c) < TINY:
                c = TINY
            d = 1 / d
            h *= d * c
            num = -(ma + m) * (ma + mb + m) * mx / ((ma + 2 * m) * (ma + 2 * m + 1))
            d = 1 + num * d
            if abs(d) < TINY:
                d = TINY
            c = 1 + num / c
            if abs(c) < TINY:
                c = TINY
            d = 1 / d
            del_v = d * c
            h *= del_v
            if abs(del_v - 1) < mp.mpf("1e-72"):
                break
        val = pref * h
        return (1 - val) if flip else val


def bench_latency(fn, args, reps=3):
    # Warmup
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


def run_all() -> dict:
    rng = np.random.default_rng(2026)
    results = {}

    # 1. hyp1f1 (fast & exact): 0 < a < b <= 30, -30 <= z < 0
    b_h1 = rng.uniform(0.5, 30.0, 400)
    a_h1 = b_h1 * rng.uniform(0.05, 0.95, 400)
    z_h1 = rng.uniform(-30.0, -0.05, 400)
    b_h1l = rng.uniform(0.5, 30.0, 20000)
    a_h1l = b_h1l * rng.uniform(0.05, 0.95, 20000)
    z_h1l = rng.uniform(-30.0, -0.05, 20000)

    t_sp = bench_latency(special.hyp1f1, (a_h1l, b_h1l, z_h1l))
    t_fa = bench_latency(lambda a, b, z: cs.hyp1f1(a, b, z, mode="fast"), (a_h1l, b_h1l, z_h1l))
    t_ex = bench_latency(lambda a, b, z: cs.hyp1f1(a, b, z, mode="exact"), (a_h1l, b_h1l, z_h1l))
    ys = special.hyp1f1(a_h1, b_h1, z_h1)
    yfa = cs.hyp1f1(a_h1, b_h1, z_h1, mode="fast")
    yex = cs.hyp1f1(a_h1, b_h1, z_h1, mode="exact")
    esp, efa, eex = [], [], []
    for ai, bi, zi, s, f, e in zip(a_h1, b_h1, z_h1, ys, yfa, yex):
        ex = mp.hyp1f1(mp.mpf(float(ai)), mp.mpf(float(bi)), mp.mpf(float(zi)))
        if abs(float(ex)) < 1e-300:
            continue
        esp.append(ulp_err(float(s), ex))
        efa.append(ulp_err(float(f), ex))
        eex.append(ulp_err(float(e), ex))
    results["hyp1f1_fast"] = {
        "domain": "0 < a < b <= 30, -30 <= z < 0",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_fa, 1),
        "speedup": round(t_sp / t_fa, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(efa), 3),
        "cs_med_ulp": round(float(np.median(efa)), 3),
        "ulp_gain": round(max(esp) / max(1e-9, max(efa)), 1),
    }
    results["hyp1f1_exact"] = {
        "domain": "0 < a < b <= 30, -30 <= z < 0",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_ex, 1),
        "speedup": round(t_sp / t_ex, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(eex), 4),
        "cs_gt_0p5_ulp": sum(1 for v in eex if v > 0.5),
        "ulp_gain": round(max(esp) / max(1e-9, max(eex)), 1),
    }

    # 2. hyperu: a in [0.1, 15], b in [-5, 15], x in [0.1, 30]
    a_u = rng.uniform(0.1, 15.0, 200)
    b_u = rng.uniform(-5.0, 15.0, 200)
    x_u = rng.uniform(0.1, 30.0, 200)
    a_ul = rng.uniform(0.1, 15.0, 2000)
    b_ul = rng.uniform(-5.0, 15.0, 2000)
    x_ul = rng.uniform(0.1, 30.0, 2000)
    t_sp = bench_latency(special.hyperu, (a_ul, b_ul, x_ul))
    t_cs = bench_latency(cs.hyperu, (a_ul, b_ul, x_ul))
    ys = special.hyperu(a_u, b_u, x_u)
    yc = cs.hyperu(a_u, b_u, x_u)
    esp, ecs = [], []
    for ai, bi, xi, s, c in zip(a_u, b_u, x_u, ys, yc):
        ex = mp.hyperu(mp.mpf(float(ai)), mp.mpf(float(bi)), mp.mpf(float(xi)))
        if not mp.isfinite(ex) or abs(float(ex)) < 1e-300 or abs(float(ex)) > 1e300:
            continue
        esp.append(ulp_err(float(s), ex))
        ecs.append(ulp_err(float(c), ex))
    results["hyperu"] = {
        "domain": "a in [0.1,15], b in [-5,15], x in [0.1,30]",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_cs, 1),
        "speedup": round(t_sp / t_cs, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(ecs), 2),
        "cs_med_ulp": round(float(np.median(ecs)), 3),
        "ulp_gain": round(max(esp) / max(1e-9, max(ecs)), 1),
    }

    # 3. gammaincc: (a) hard [10, 500] near x~a and (b) broad Day-1 [1e-4, 1e4]
    a_g1 = 10.0 ** rng.uniform(1.0, math.log10(500.0), 400)
    x_g1 = a_g1 * rng.uniform(0.5, 1.5, 400)
    a_g1l = 10.0 ** rng.uniform(1.0, math.log10(500.0), 50000)
    x_g1l = a_g1l * rng.uniform(0.5, 1.5, 50000)
    t_sp = bench_latency(special.gammaincc, (a_g1l, x_g1l))
    t_cs = bench_latency(cs.gammaincc, (a_g1l, x_g1l))
    ys = special.gammaincc(a_g1, x_g1)
    yc = cs.gammaincc(a_g1, x_g1)
    esp, ecs = [], []
    for ai, xi, s, c in zip(a_g1, x_g1, ys, yc):
        ex = mp.gammainc(mp.mpf(float(ai)), mp.mpf(float(xi)), mp.inf, regularized=True)
        if float(ex) < 1e-300:
            continue
        esp.append(ulp_err(float(s), ex))
        ecs.append(ulp_err(float(c), ex))
    results["gammaincc_10_500"] = {
        "domain": "a in [10,500], x/a in [0.5,1.5]",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_cs, 1),
        "speedup": round(t_sp / t_cs, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(ecs), 2),
        "cs_med_ulp": round(float(np.median(ecs)), 3),
        "ulp_gain": round(max(esp) / max(1e-9, max(ecs)), 1),
    }

    a_g2 = 10.0 ** rng.uniform(-4.0, 4.0, 400)
    x_g2 = 10.0 ** rng.uniform(-6.0, 4.0, 400)
    a_g2l = 10.0 ** rng.uniform(-4.0, 4.0, 50000)
    x_g2l = 10.0 ** rng.uniform(-6.0, 4.0, 50000)
    t_sp = bench_latency(special.gammaincc, (a_g2l, x_g2l))
    t_cs = bench_latency(cs.gammaincc, (a_g2l, x_g2l))
    ys = special.gammaincc(a_g2, x_g2)
    yc = cs.gammaincc(a_g2, x_g2)
    esp, ecs = [], []
    for ai, xi, s, c in zip(a_g2, x_g2, ys, yc):
        ex = mp.gammainc(mp.mpf(float(ai)), mp.mpf(float(xi)), mp.inf, regularized=True)
        if float(ex) < 1e-300:
            continue
        esp.append(ulp_err(float(s), ex))
        ecs.append(ulp_err(float(c), ex))
    results["gammaincc_broad"] = {
        "domain": "a in [1e-4,1e4], x in [1e-6,1e4]",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_cs, 1),
        "speedup": round(t_sp / t_cs, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(ecs), 2),
        "cs_med_ulp": round(float(np.median(ecs)), 3),
        "ulp_gain": round(max(esp) / max(1e-9, max(ecs)), 1),
    }

    # 4. jv: v in [0, 50], x in [0.01, 316]
    v_j = rng.uniform(0.0, 50.0, 400)
    x_j = 10.0 ** rng.uniform(-2.0, 2.5, 400)
    v_jl = rng.uniform(0.0, 50.0, 20000)
    x_jl = 10.0 ** rng.uniform(-2.0, 2.5, 20000)
    t_sp = bench_latency(special.jv, (v_jl, x_jl))
    t_cs = bench_latency(cs.jv, (v_jl, x_jl))
    ys = special.jv(v_j, x_j)
    yc = cs.jv(v_j, x_j)
    esp, ecs = [], []
    for vi, xi, s, c in zip(v_j, x_j, ys, yc):
        ex = mp.besselj(mp.mpf(float(vi)), mp.mpf(float(xi)))
        if abs(float(ex)) < 1e-300:
            continue
        esp.append(ulp_err(float(s), ex))
        ecs.append(ulp_err(float(c), ex))
    results["jv"] = {
        "domain": "v in [0,50], x in [0.01,316]",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_cs, 1),
        "speedup": round(t_sp / t_cs, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(ecs), 3),
        "cs_med_ulp": round(float(np.median(ecs)), 3),
        "cs_gt_1_ulp": sum(1 for v in ecs if v > 1.0),
        "ulp_gain": round(max(esp) / max(1e-9, max(ecs)), 1),
    }

    # 5. betainc: a,b in [0.01, 3162] + near-peak stress
    a_b1 = 10.0 ** rng.uniform(-2.0, 3.0, 400)
    b_b1 = 10.0 ** rng.uniform(-2.0, 3.0, 400)
    x_b1 = rng.uniform(1e-4, 1.0 - 1e-4, 400)
    a_pk = 10.0 ** rng.uniform(1.0, 3.5, 100)
    b_pk = 10.0 ** rng.uniform(1.0, 3.5, 100)
    x_pk = np.clip((a_pk / (a_pk + b_pk)) * rng.uniform(0.85, 1.15, 100), 1e-6, 1.0 - 1e-6)
    a_b = np.concatenate([a_b1, a_pk])
    b_b = np.concatenate([b_b1, b_pk])
    x_b = np.concatenate([x_b1, x_pk])

    a_bl = 10.0 ** rng.uniform(-2.0, 3.0, 20000)
    b_bl = 10.0 ** rng.uniform(-2.0, 3.0, 20000)
    x_bl = rng.uniform(1e-4, 1.0 - 1e-4, 20000)
    t_sp = bench_latency(special.betainc, (a_bl, b_bl, x_bl))
    t_cs = bench_latency(cs.betainc, (a_bl, b_bl, x_bl))
    ys = special.betainc(a_b, b_b, x_b)
    yc = cs.betainc(a_b, b_b, x_b)
    esp, ecs = [], []
    for ai, bi, xi, s, c in zip(a_b, b_b, x_b, ys, yc):
        ex = mp_betainc_exact(float(ai), float(bi), float(xi))
        if float(ex) < 1e-300:
            continue
        esp.append(ulp_err(float(s), ex))
        ecs.append(ulp_err(float(c), ex))
    results["betainc"] = {
        "domain": "a,b in [0.01,3162] + near-peak",
        "n_ulp": len(esp),
        "scipy_ns": round(t_sp, 1),
        "cs_ns": round(t_cs, 1),
        "speedup": round(t_sp / t_cs, 2),
        "scipy_max_ulp": round(max(esp), 2),
        "cs_max_ulp": round(max(ecs), 2),
        "cs_med_ulp": round(float(np.median(ecs)), 3),
        "ulp_gain": round(max(esp) / max(1e-9, max(ecs)), 1),
    }

    payload = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "mpmath_dps": mp.mp.dps,
        "results": results,
    }
    print(f"=== core-special vs SciPy {scipy.__version__} ({platform.machine()}) [mpmath dps={mp.mp.dps}] ===")
    print(f"{'Kernel':18s} | {'SciPy ns':>8s} | {'CS ns':>8s} | {'Speedup':>7s} | {'SciPy maxULP':>12s} | {'CS maxULP':>10s} | {'ULP gain':>10s}")
    print("-" * 88)
    for k, v in results.items():
        print(
            f"{k:18s} | {v['scipy_ns']:8.1f} | {v['cs_ns']:8.1f} | {v['speedup']:6.2f}x | "
            f"{v['scipy_max_ulp']:12.2f} | {v['cs_max_ulp']:10.3f} | {v['ulp_gain']:9.1f}x"
        )
    out_p = ROOT / "bench" / f"bench_receipt_{platform.machine()}.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_p}")
    return payload


if __name__ == "__main__":
    run_all()
