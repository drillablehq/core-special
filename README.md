# core-special

[![Verify core-special](https://github.com/drillablehq/core-special/actions/workflows/ci.yml/badge.svg)](https://github.com/drillablehq/core-special/actions/workflows/ci.yml)

Deterministic special functions, zero-anchored Bessel kernels (`j0`, `j1`, `y0`, `y1`), and strictly monotone Beta and Gamma inverse quantiles from one zero-dependency C99 core. Ships as a single C99 header ([include/core_special.h](include/core_special.h)), a native Python and NumPy extension (`v2.1.0`), and a `#![no_std]` Rust crate ([rust/](rust/), `v0.2.0`).

**Attribution:** Drillable (AI-Assisted Research)

## Overview

Production numerical libraries drift across CPUs, lose precision near Bessel zeros, and return non-monotone or panicking inverse quantiles in distribution tails:

- **Cross-CPU drift:** Shipping SciPy `1.18.1` wheels differ between `arm64` and `x86_64` on `1,523` of `5,000` tested inputs. Drift reaches `571,478 ULP` on `hyperu`, `3,711 ULP` on `jv`, and `2,716 ULP` on `gammaincc`.
- **Bessel cancellation near zeros:** System `libm` and `SciPy 1.18.1` lose all 53 mantissa bits near zeros of `j0`, `j1`, `y0`, and `y1`. Errors reach `3.82e14` to `2.97e17` ULP.
- **Non-monotone and panicking quantiles:** SciPy `1.18.1` steps backward `1,013,621` times across `14.28M` consecutive-float quantile calls. It returns `NaN` on `betaincinv(5, 2, 1e-200)` (`scipy#26531`) and fails on `betaincinv(1000, 1e9, 0.025)` (`boost#1511`). `statrs 0.19.1` produces `13,351` violations plus panics and hangs across `500,000` calls (`statrs#435`, `#485`, `#361`, `#464`).

`core-special` provides five guarantees across C99, Python, and Rust:

1. **Zero `libm` transcendental calls:** The C99 core uses pure IEEE-754 arithmetic, `fma`, and `sqrt`. It imports zero transcendental symbols (`sin`, `cos`, `exp`, `log`, `pow`, `lgamma`, `erfc`, `ldexp`).
2. **Compile-time determinism guards:** [include/core_special.h](include/core_special.h) enforces `#pragma STDC FP_CONTRACT OFF` and rejects `-ffast-math` and x87 80-bit double evaluation at compile time.
3. **Cross-CPU bit-identity:** `arm64` (`clang`) and Linux `x86_64` (`gcc`, `clang`) match identically on all `6,000` forward and `1,200` inverse checks ([bench/cross_cpu_bit_identity_receipt.json](bench/cross_cpu_bit_identity_receipt.json)). All `4,000` Bessel checks also match ([bench/bessel_cross_cpu_bit_identity_receipt.json](bench/bessel_cross_cpu_bit_identity_receipt.json)).
4. **Fail-closed checked status API:** Every kernel exposes `cs_<fn>_s` (C), `return_status=True` (Python), and `*_checked` (Rust). Status codes report `OK`, `DOMAIN_UNSUPPORTED`, `OVERFLOW`, `UNDERFLOW`, or `NAN_INPUT`, with `0` silent corruptions across `primary` (`1,493`) and `holdout` (`1,490`) splits.
5. **Strictly monotone, zero-panic inverse quantiles:** `betaincinv`, `gammaincinv`, and `gammainccinv` finish on a dyadic-aligned float subtree. Across `500,000` sorted calls, they produce `0` violations, `0` panics, and `0` hangs.

## Benchmark Summary

All accuracy measurements use 265-bit `mpmath` (`dps=80`) as an independent reference.

### Zero-Anchored Bessel Kernels (`j0`, `j1`, `y0`, `y1`, `v2.1.0` / Rust `v0.2.0`)

`core-special` stores each zero `z_k` on `[0, 64]` in 106-bit double-double arithmetic and evaluates factored polynomials `(x - z_k) * P_k(x - z_k)`. Run [bench/verify_bessel_01.py](bench/verify_bessel_01.py) to reproduce every accuracy row below across all `81` zeros (`20 + 20 + 21 + 20`) and verify the cross-CPU `FNV-1a` hashes.

| Function (`[0, 64]`, `verify_bessel_01.py`) | `core-special` Max ULP | System `libm` (`arm64`) | `SciPy 1.18.1` Max ULP | `x86_64` `-O3` Latency (receipt) |
| :--- | :---: | :---: | :---: | :---: |
| `j0` (`n=1,370`, 20 zeros) | `0.653` ULP | `3.82e14` ULP | `3.54e15` ULP | `44.5 ns` |
| `j1` (`n=1,370`, 20 zeros) | `0.765` ULP | `8.95e14` ULP | `4.13e15` ULP | `48.3 ns` |
| `y0` (`n=1,387`, 21 zeros) | `0.805` ULP | `3.48e15` ULP | `3.71e16` ULP | `45.2 ns` |
| `y1` (`n=1,370`, 20 zeros) | `0.773` ULP | `4.71e15` ULP | `2.97e17` ULP | `53.0 ns` |

For `x in (64, 1e6]` (`n=21` per function including large zeros `z_30` to `z_3000`), Hankel evaluation stays within `226.6` to `2,046.3` ULP. In the same sweep, `SciPy 1.18.1` reaches `3.55e13` to `8.20e16` ULP. Linux `x86_64` `glibc -lm` reaches `4.46e14` to `5.92e15` ULP on `[0, 64]` ([bench/bessel_cross_cpu_bit_identity_receipt.json](bench/bessel_cross_cpu_bit_identity_receipt.json)).

### Python vs. SciPy `1.18.1` on Apple Silicon `arm64` ([bench/bench_receipt_arm64.json](bench/bench_receipt_arm64.json))

| Function and Domain | SciPy `1.18.1` | `core-special` | Speedup | Max-ULP Gain |
| :--- | :--- | :--- | :---: | :---: |
| `hyp1f1` (`fast`, `0 < a < b <= 30, -30 <= z < 0`) | `452.2 ns`, `141.13` ULP | `154.4 ns`, `20.43` ULP | `2.93x` | `6.9x` |
| `hyp1f1` (`exact`, `0 < a < b <= 30, -30 <= z < 0`) | `452.2 ns`, `141.13` ULP | `1,084.4 ns`, `0.500` ULP | `0.42x` | `282.4x` |
| `hyperu` (`a in [0.1,15], b in [-5,15], x in [0.1,30]`) | `46,281.9 ns`, `4.37B` ULP | `2,709.4 ns`, `8.89` ULP | `17.08x` | `491,596,613x` |
| `gammaincc` (`a in [10,500], x/a in [0.5,1.5]`) | `215.0 ns`, `882.02` ULP | `155.1 ns`, `7.19` ULP | `1.39x` | `122.7x` |
| `gammaincc` (`a in [1e-4,1e4], x in [1e-6,1e4]`) | `324.1 ns`, `5,797.15` ULP | `148.7 ns`, `47.70` ULP | `2.18x` | `121.5x` |
| `jv` (`v in [0,50], x in [0.01,316]`) | `1,209.9 ns`, `4,662.53` ULP | `636.5 ns`, `0.612` ULP | `1.90x` | `7,614.8x` |
| `betainc` (`a, b in [0.01,3162]`) | `313.7 ns`, `1,445.45` ULP | `261.4 ns`, `121.84` ULP | `1.20x` | `11.9x` |

### Python vs. SciPy `1.18.1` on Intel Xeon `x86_64` ([bench/bench_receipt_x86_64.json](bench/bench_receipt_x86_64.json))

| Function and Domain | SciPy `1.18.1` | `core-special` | Speedup | Max-ULP Gain |
| :--- | :--- | :--- | :---: | :---: |
| `hyp1f1` (`fast`, `0 < a < b <= 30, -30 <= z < 0`) | `588.2 ns`, `139.06` ULP | `138.2 ns`, `21.31` ULP | `4.26x` | `6.5x` |
| `hyp1f1` (`exact`, `0 < a < b <= 30, -30 <= z < 0`) | `588.2 ns`, `139.06` ULP | `839.1 ns`, `0.500` ULP | `0.70x` | `278.3x` |
| `hyperu` (`a in [0.1,15], b in [-5,15], x in [0.1,30]`) | `67,100.4 ns`, `4.37B` ULP | `3,897.9 ns`, `8.03` ULP | `17.21x` | `544,516,529x` |
| `gammaincc` (`a in [10,500], x/a in [0.5,1.5]`) | `181.1 ns`, `3,744.21` ULP | `166.3 ns`, `6.15` ULP | `1.09x` | `608.8x` |
| `gammaincc` (`a in [1e-4,1e4], x in [1e-6,1e4]`) | `409.5 ns`, `8,159.01` ULP | `172.7 ns`, `20.93` ULP | `2.37x` | `389.8x` |
| `jv` (`v in [0,50], x in [0.01,316]`) | `1,026.4 ns`, `3,628.94` ULP | `579.3 ns`, `0.625` ULP | `1.77x` | `5,805.1x` |
| `betainc` (`a, b in [0.01,3162]`) | `285.3 ns`, `1,421.05` ULP | `282.1 ns`, `121.84` ULP | `1.01x` | `11.7x` |

### Rust vs. `statrs 0.19.1`

- Extreme Gamma tail quantiles: `2.41x to 2.67x` faster on `arm64` (`1.16x to 1.38x` on `x86_64`).
- `ChiSquared(129757)` sweep (`100,000` calls): `14.73x` faster on `arm64` (`5.15x` on `x86_64`), with `0` monotonicity violations vs `1,091` in `statrs 0.19.1`.
- Moderate `Beta` and `Gamma(1, 1)` sweeps run at `0.23x to 0.41x` the speed of `statrs 0.19.1` due to the dyadic monotonicity check.

**Scope note:** `core` refers to the zero-dependency `#![no_std]` C99 core. `hyp1f1(mode="exact")` rounds to `<= 0.5 ULP`. The remaining functions prioritize cross-CPU bit-identity, strict monotonicity, and zero silent corruption over universal `0.5 ULP` rounding.

## API and Usage

### Python

```python
import core_special as cs

# Zero-anchored Bessel kernels (0.653-0.805 ULP across all 81 zeros on [0, 64])
j1_near_zero = cs.j1(3.8317059702075125)
val, st = cs.y0(-1.0, return_status=True)
assert st == cs.STATUS_DOMAIN_UNSUPPORTED

# Strictly monotone inverse quantiles (fixes scipy#26531 and boost#1511)
x = cs.betaincinv(1000.0, 1e9, 0.025)
g = cs.gammaincinv(100.0, 1e-12)
y_exact = cs.hyp1f1(2.5, 6.0, -15.0, mode="exact")
```

### Rust

```rust
use core_special::distributions::{Beta, ChiSquared};
use core_special::{betaincinv_checked, hyp1f1_exact, j0, j1, y0, y1, Status};

let q = Beta::new(200.0, 2.0).unwrap().inverse_cdf(0.999999);
let hi = ChiSquared::new(129_757.0).unwrap().inverse_cdf(0.975);
let r = betaincinv_checked(5.0, 2.0, 1e-200);
assert_eq!(r.status, Status::Ok);
let _ = (hyp1f1_exact(2.5, 6.0, -15.0), j0(2.4048255576957728), j1(3.8317059702075125), y0(0.8935769662791675), y1(2.1971413260310170));
```

### C99

Include [include/core_special.h](include/core_special.h) and compile with `-std=c99 -O3 -ffp-contract=off` (add `-mfma` on `x86_64`, or `/fp:strict` on `MSVC`).

## Build and Verify

```bash
# Python build and verification
python3 -m build
python3 -m pip install dist/core_special-2.1.0-*.whl
python3 -m unittest discover -s tests -v
python3 eval.py --split primary
python3 eval.py --split holdout
python3 bench/verify_bessel_01.py

# Rust #![no_std] check, zero-panic lints, and 500k totality suite
cd rust
cargo check --no-default-features
cargo test --release
cargo package --locked
```

## License

MIT. Copyright (c) 2026 Drillable.

Part of [Drillable](https://drillable.com) · [Proofs](https://github.com/drillablehq/proofs) · [Systems](https://github.com/drillablehq/systems)
