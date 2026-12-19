#!/usr/bin/env python3
"""Cross-CPU IEEE-754 64-bit bit-identity verifier (local host vs remote SSH host)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INC = ROOT / "include"
SRC = ROOT / "bench" / "bit_identity_check.c"


def parse_output(text: str) -> tuple[dict[str, str], list[list[str]]]:
    hashes: dict[str, str] = {}
    rows: list[list[str]] = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        if line.startswith("HASH "):
            parts = line.split()
            hashes[parts[1]] = parts[3]
        else:
            rows.append(line.split())
    return hashes, rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify cross-CPU IEEE-754 64-bit bit-identity over SSH")
    ap.add_argument(
        "--remote-host",
        default=os.environ.get("CORE_SPECIAL_REMOTE_HOST", ""),
        help="SSH host alias for secondary architecture (or set CORE_SPECIAL_REMOTE_HOST)",
    )
    args = ap.parse_args()
    if not args.remote_host:
        raise SystemExit("Pass --remote-host <ssh-host> or set CORE_SPECIAL_REMOTE_HOST.")
    remote = args.remote_host

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        arm_bin = tdp / "bit_id_local"
        subprocess.run(
            ["cc", "-O3", "-ffp-contract=off", f"-I{INC}", str(SRC), "-lm", "-o", str(arm_bin)],
            check=True,
        )
        p_arm = subprocess.run([str(arm_bin)], check=True, capture_output=True, text=True)
        arm_out = p_arm.stderr + "\n" + p_arm.stdout

    # Sync header + check binary source to remote host and run with both gcc and clang (-mfma -ffp-contract=off)
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", remote, "mkdir -p ~/core-special/include ~/core-special/bench"],
        check=True,
    )
    subprocess.run(
        ["scp", "-q", str(INC / "core_special.h"), f"{remote}:~/core-special/include/"],
        check=True,
    )
    subprocess.run(
        ["scp", "-q", str(SRC), f"{remote}:~/core-special/bench/"],
        check=True,
    )
    p_gcc = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", remote,
            "gcc -O3 -mfma -ffp-contract=off -I~/core-special/include "
            "~/core-special/bench/bit_identity_check.c -lm -o /tmp/bit_id_remote_gcc && /tmp/bit_id_remote_gcc",
        ],
        check=True, capture_output=True, text=True,
    )
    xeon_gcc_out = p_gcc.stderr + "\n" + p_gcc.stdout
    p_clg = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", remote,
            "clang -O3 -mfma -ffp-contract=off -I~/core-special/include "
            "~/core-special/bench/bit_identity_check.c -lm -o /tmp/bit_id_remote_clang && /tmp/bit_id_remote_clang",
        ],
        check=True, capture_output=True, text=True,
    )
    xeon_clang_out = p_clg.stderr + "\n" + p_clg.stdout
    p_cpu = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", remote, "uname -m"],
        check=True, capture_output=True, text=True,
    )
    remote_arch = p_cpu.stdout.strip()

    arm_h, arm_r = parse_output(arm_out)
    gcc_h, gcc_r = parse_output(xeon_gcc_out)
    clg_h, clg_r = parse_output(xeon_clang_out)

    kernels = ["hyp1f1_fast", "hyp1f1_exact", "hyperu_fast", "gammaincc_fast", "jv_fast", "betainc_fast"]
    assert len(arm_r) == len(gcc_r) == len(clg_r) == 1000

    per_kernel = {}
    total_checked = 0
    total_matched_gcc = 0
    total_matched_clang = 0
    for idx, k in enumerate(kernels, start=1):
        m_gcc = sum(1 for a, g in zip(arm_r, gcc_r) if a[idx] == g[idx])
        m_clg = sum(1 for a, c in zip(arm_r, clg_r) if a[idx] == c[idx])
        total_checked += len(arm_r)
        total_matched_gcc += m_gcc
        total_matched_clang += m_clg
        per_kernel[k] = {
            "n_points": len(arm_r),
            "fnv1a_arm64_clang": arm_h[k],
            "fnv1a_xeon_gcc": gcc_h[k],
            "fnv1a_xeon_clang": clg_h[k],
            "bit_identical_arm64_vs_xeon_gcc": f"{m_gcc}/{len(arm_r)}",
            "bit_identical_arm64_vs_xeon_clang": f"{m_clg}/{len(arm_r)}",
            "all_three_identical": (m_gcc == len(arm_r) and m_clg == len(arm_r)),
        }

    receipt = {
        "local_host": platform.platform(),
        "local_compiler": "clang -O3 -ffp-contract=off (arm64)",
        "remote_host": f"remote ({remote_arch})",
        "remote_compilers": [
            "gcc -O3 -mfma -ffp-contract=off (x86_64)",
            "clang -O3 -mfma -ffp-contract=off (x86_64)",
        ],
        "total_evaluations": total_checked,
        "matched_arm64_vs_xeon_gcc": total_matched_gcc,
        "matched_arm64_vs_xeon_clang": total_matched_clang,
        "all_6000_bit_identical": (
            total_matched_gcc == total_checked and total_matched_clang == total_checked
        ),
        "per_kernel": per_kernel,
    }
    out_p = ROOT / "bench" / "cross_cpu_bit_identity_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")

    print("=== Cross-CPU IEEE-754 64-bit Bit-Identity Verification ===")
    for k, v in per_kernel.items():
        status = "PASS" if v["all_three_identical"] else "DIFF"
        print(
            f"  {k:16s} | hash={v['fnv1a_arm64_clang']} | "
            f"ARM64 vs Xeon-gcc: {v['bit_identical_arm64_vs_xeon_gcc']} | "
            f"ARM64 vs Xeon-clang: {v['bit_identical_arm64_vs_xeon_clang']} | {status}"
        )
    print(f"TOTAL: {total_matched_gcc}/{total_checked} (gcc), {total_matched_clang}/{total_checked} (clang)")
    print(f"Saved {out_p}")
    if not receipt["all_6000_bit_identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
