#!/usr/bin/env python3
"""Reproducible verifier for zero-anchored Bessel kernels (`j0`, `j1`, `y0`, `y1`, v2.1.0).

Independently verifies on the current host:
  1. 265-bit `mpmath` (`dps=80`) IEEE-754 binary64 ULP accuracy across [0, 64]
     (dense grid + tiny values + +/-3 ULP probes around all 81 zeros: 20+20+21+20)
     compared head-to-head against installed SciPy AND system C `libm` (`-lm`).
  2. Large-x Hankel accuracy on (64, 1e6] including large zeros z_30..z_3000.
  3. Compilation and execution of `bench/bessel_bit_identity_check.c` (4,000 checks)
     verifying 100% FNV-1a bit-identity against `bench/bessel_cross_cpu_bit_identity_receipt.json`.
"""
from __future__ import annotations

import json
import math
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sp

import core_special as cs

mp.mp.dps = 80
ROOT = pathlib.Path(__file__).resolve().parents[1]


def ulp_dist(got: float, exact: mp.mpf) -> float:
    if math.isnan(got) or math.isinf(got):
        return 1e30
    if exact == 0:
        return 0.0 if got == 0.0 else abs(got) / math.ldexp(1.0, -1074)
    ae = abs(exact)
    exp = int(mp.floor(mp.log(ae, 2)))
    ulp = mp.ldexp(1, -1074) if exp < -1022 else mp.ldexp(1, exp - 52)
    return float(abs(mp.mpf(got) - exact) / ulp)


def build_points(kind: str) -> tuple[list[float], list[float], int]:
    if kind == "j0":
        zeros = [mp.besseljzero(0, k) for k in range(1, 22)]
    elif kind == "j1":
        zeros = [mp.besseljzero(1, k) for k in range(1, 22)]
    elif kind == "y0":
        zeros = [mp.besselyzero(0, k) for k in range(1, 22)]
    else:
        zeros = [mp.besselyzero(1, k) for k in range(1, 22)]
    zeros = [z for z in zeros if mp.mpf("0.5") < z < mp.mpf("64.0")]

    xs = [10.0 ** e for e in (-300, -100, -30, -15, -10, -8, -5, -3, -2, -1)]
    xs += [0.05 + 0.02 * i for i in range(60)]
    xs += [0.5 + (63.5 * i) / 999.0 for i in range(1000)]
    for z in zeros:
        zf = float(z)
        for exp in (-3, -6, -9, -12, -15):
            d = 10.0 ** exp
            xs.extend([zf - d, zf + d])
        u = struct.unpack("<Q", struct.pack("<d", zf))[0]
        for du in (-3, -2, -1, 0, 1, 2, 3):
            xs.append(struct.unpack("<d", struct.pack("<Q", u + du))[0])
    xs_0_64 = sorted(set(x for x in xs if 0.0 < x <= 64.0))

    large_xs = [64.0001, 100.0, 1000.0, 1e4, 1e5, 1e6]
    for z_idx in (30, 100, 300, 1000, 3000):
        z = (
            mp.besseljzero(0 if kind == "j0" else 1, z_idx)
            if kind.startswith("j")
            else mp.besselyzero(0 if kind == "y0" else 1, z_idx)
        )
        zf = float(z)
        large_xs.extend([zf - 1e-4, zf, zf + 1e-4])
    return xs_0_64, sorted(set(x for x in large_xs if x > 64.0)), len(zeros)


def eval_system_libm(td: pathlib.Path, kind: str, xs: list[float]) -> list[float]:
    bin_p = td / f"libm_{kind}"
    if not bin_p.is_file():
        c_p = td / f"libm_{kind}.c"
        c_p.write_text(
            "#define _XOPEN_SOURCE 700\n"
            "#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
            "int main(int argc, char **argv) {\n"
            "  FILE *f = fopen(argv[1], \"rb\"); uint64_t n = 0;\n"
            "  if (fread(&n, 8, 1, f) != 1) return 2;\n"
            "  double *a = (double*)malloc((size_t)n * 8u), *o = (double*)malloc((size_t)n * 8u);\n"
            "  if (fread(a, 8, (size_t)n, f) != (size_t)n) return 2; fclose(f);\n"
            f"  for (uint64_t i = 0; i < n; ++i) o[i] = {kind}(a[i]);\n"
            "  FILE *fo = fopen(argv[2], \"wb\"); fwrite(o, 8, (size_t)n, fo); fclose(fo);\n"
            "  free(a); free(o); return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(["cc", "-O2", str(c_p), "-lm", "-o", str(bin_p)], check=True)
    in_b = td / f"in_{kind}_{len(xs)}.bin"
    out_b = td / f"out_{kind}_{len(xs)}.bin"
    with open(in_b, "wb") as f:
        f.write(struct.pack("<Q", len(xs)))
        for x in xs:
            f.write(struct.pack("<d", x))
    subprocess.run([str(bin_p), str(in_b), str(out_b)], check=True)
    return list(struct.unpack(f"<{len(xs)}d", out_b.read_bytes()))


def verify_bit_identity(td: pathlib.Path) -> tuple[bool, dict[str, str], dict[str, str]]:
    receipt = json.loads((ROOT / "bench" / "bessel_cross_cpu_bit_identity_receipt.json").read_text(encoding="utf-8"))
    expected = receipt["fnv1a_hashes"]
    arch = platform.machine().lower()
    arch_flags = ["-mfma"] if arch in ("x86_64", "amd64") else []
    bin_p = td / "bessel_id"
    subprocess.run(
        ["cc", "-std=c99", "-O3", "-ffp-contract=off", *arch_flags,
         "-Wall", "-Wextra", "-Werror", "-pedantic",
         f"-I{ROOT / 'include'}", str(ROOT / "bench" / "bessel_bit_identity_check.c"),
         "-lm", "-o", str(bin_p)],
        check=True,
    )
    out = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True).stdout
    got: dict[str, str] = {}
    for ln in out.splitlines():
        if ln.startswith("HASH "):
            parts = ln.split()
            got[parts[1]] = parts[3]
    return (got == expected), got, expected


def main() -> int:
    all_ok = True
    # Run core eval.py FIRST if requested so Bessel summary stays cleanly at stdout tail!
    if "--with-eval" in sys.argv:
        cp = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--split", "primary"], check=False)
        if cp.returncode != 0:
            all_ok = False

    mp_fns = {
        "j0": lambda v: mp.besselj(0, v),
        "j1": lambda v: mp.besselj(1, v),
        "y0": lambda v: mp.bessely(0, v),
        "y1": lambda v: mp.bessely(1, v),
    }
    rows_out = [
        f"=== BESSEL v2.1.0 VERIFY [os={platform.system()} arch={platform.machine()} SciPy={scipy.__version__} ULP=binary64 vs mpmath dps=80] ==="
    ]
    total_zeros = 0
    with tempfile.TemporaryDirectory(prefix="cs_bessel_ver_") as td_s:
        td = pathlib.Path(td_s)
        for kind in ("j0", "j1", "y0", "y1"):
            xs_mid, xs_lg, n_zeros = build_points(kind)
            total_zeros += n_zeros
            cs_fn = getattr(cs, kind)
            sp_fn = getattr(sp, kind)
            vc_m = cs_fn(np.array(xs_mid, dtype=np.float64))
            vs_m = sp_fn(np.array(xs_mid, dtype=np.float64))
            vl_m = eval_system_libm(td, kind, xs_mid)
            cs_max_m = max(ulp_dist(float(c), mp_fns[kind](mp.mpf(x))) for x, c in zip(xs_mid, vc_m))
            sp_max_m = max(ulp_dist(float(s), mp_fns[kind](mp.mpf(x))) for x, s in zip(xs_mid, vs_m))
            lm_max_m = max(ulp_dist(float(g), mp_fns[kind](mp.mpf(x))) for x, g in zip(xs_mid, vl_m))

            vc_l = cs_fn(np.array(xs_lg, dtype=np.float64))
            vs_l = sp_fn(np.array(xs_lg, dtype=np.float64))
            cs_max_l = max(ulp_dist(float(c), mp_fns[kind](mp.mpf(x))) for x, c in zip(xs_lg, vc_l))
            sp_max_l = max(ulp_dist(float(s), mp_fns[kind](mp.mpf(x))) for x, s in zip(xs_lg, vs_l))

            ok_k = (cs_max_m <= 1.0) and (cs_max_l <= 2500.0)
            if not ok_k:
                all_ok = False
            rows_out.append(
                f"  [{'OK' if ok_k else 'FAIL'}] {kind} [0,64] n={len(xs_mid)} z={n_zeros}: "
                f"cs={cs_max_m:.3f} ULP | libm={lm_max_m:.2e} | SciPy={sp_max_m:.2e} | "
                f"(64,1e6] n={len(xs_lg)}: cs={cs_max_l:.1f} vs SciPy={sp_max_l:.2e}"
            )
        id_ok, got_h, _ = verify_bit_identity(td)
        if not id_ok:
            all_ok = False
        h_str = " ".join(f"{k}={v}" for k, v in got_h.items())
        rows_out.append(f"  [{'OK' if id_ok else 'FAIL'}] bit_id(4000): {h_str} match_receipt={id_ok}")
        rows_out.append(f"  TOTAL_ZEROS={total_zeros} | OVERALL={'PASS' if all_ok else 'FAIL'}")

    print("\n".join(rows_out))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
