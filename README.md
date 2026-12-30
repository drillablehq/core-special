# `core-special`

[![Verify core-special](https://github.com/drillablehq/core-special/actions/workflows/ci.yml/badge.svg)](https://github.com/drillablehq/core-special/actions/workflows/ci.yml)

`core-special` is a deterministic numerical library for special functions and inverse quantiles.
It ships in three forms from one C99 core:
- A single C99 header ([include/core_special.h](include/core_special.h)) with zero external dependencies.
- A native Python/NumPy extension (`v2.1.0`) with no runtime compiler or `ctypes`.
- A `#![no_std]` Rust crate ([rust/](rust/), `v0.2.0`) with zero runtime dependencies.

**About the name:** `core` refers to the zero-dependency, `#![no_std]` deterministic C99 core.
`hyp1f1(mode="exact")` rounds to `<= 0.5 ULP`.
The remaining functions prioritize cross-CPU bit-identity, strict monotonicity, and zero silent corruption over universal `0.5 ULP` rounding.

Part of [Drillable](https://drillable.com) · [Proofs](https://github.com/drillablehq/proofs) · [Systems](https://github.com/drillablehq/systems)

---

## 1. The Problem

Production math libraries drift across CPUs and fail silently in distribution tails.
- **Cross-CPU drift:** Shipping SciPy `1.18.1` wheels return different 64-bit floats on `arm64` and `x86_64` for `1,523` of `5,000` tested inputs. Drift reaches `571,478 ULP` on `hyperu`, `3,711 ULP` on `jv`, `2,716 ULP` on `gammaincc`, `625 ULP` on `betainc`, and `37 ULP` on `hyp1f1`.
- **Non-monotone quantiles:** Across `14,280,000` consecutive-float quantile calls on Beta and Gamma distributions, SciPy `1.18.1` steps backward `1,013,621` times on `arm64` and `1,016,877` times on `x86_64`.
- **Silent tail corruption:** SciPy `1.18.1` returns `NaN` on `betaincinv(5, 2, 1e-200)` (`scipy#26531`) and returns backward error `39.0` on `betaincinv(1000, 1e9, 0.025)` (`boost#1511`).
- **Rust crate panics and hangs:** Across `500,000` sorted quantile calls covering `statrs#435`, `#485`, `#361`, and `#464`, `statrs 0.19.1` produces `13,351` monotonicity violations. It also panics and hangs on `Beta(200, 2)`. `puruspe 0.4.4` panics `73,863` times and produces `10,773` monotonicity violations.

---

## 2. What `core-special` Guarantees

1. **Zero `libm` transcendental calls:** The C99 core uses pure IEEE-754 arithmetic, `fma`, and `sqrt`. It imports zero `libm` transcendental functions (`sin`, `cos`, `exp`, `log`, `pow`, `lgamma`, `erfc`, `ldexp`).
2. **Compile-time determinism guards:** [include/core_special.h](include/core_special.h) enables `#pragma STDC FP_CONTRACT OFF`. The compiler rejects `-ffast-math` (`__FAST_MATH__`) and x87 80-bit double rounding (`__FLT_EVAL_METHOD__ == 2`).
3. **Cross-CPU bit-identity:** Apple Silicon `arm64` (`clang`) and Xeon `x86_64` (`gcc`, `clang`) return identical 64-bit IEEE-754 outputs on all `6,000 / 6,000` forward checks ([bench/cross_cpu_bit_identity_receipt.json](bench/cross_cpu_bit_identity_receipt.json)). All `1,200 / 1,200` inverse-quantile checks also match bit for bit.
4. **Zero silent corruption:** Every function exposes a checked status entry point (`cs_<fn>_s` in C, `return_status=True` in Python, `*_checked` in Rust). Status codes are `STATUS_OK (0)`, `STATUS_DOMAIN_UNSUPPORTED (1)`, `STATUS_OVERFLOW (2)`, `STATUS_UNDERFLOW (3)`, and `STATUS_NAN_INPUT (4)`. Across `1,127` IEEE-754 special-value combinations and both `primary` (`1,493` points) and `holdout` (`1,490` points) splits in [eval.py](eval.py), silent corruption is `0`.
5. **Strictly monotone, panic-free inverse quantiles:** `betaincinv`, `gammaincinv`, and `gammainccinv` finish on a dyadic-aligned subtree of the 64-bit float ordering. That step prevents backward steps even when forward kernels have `1 to 4 ULP` rounding jitter.
   - `964 / 964` (`100.0%`) binary64-representable tail-quantile grid points pass at backward error `<= 1e-13` (vs `statrs 0.19.1` `85.6%` at `1e-6`, and `puruspe 0.4.4` `68.9%` at `1e-6` with `248` panics).
   - `0 / 2,001` consecutive-float monotonicity violations on `Beta(5, 5)` near `p = 0.5` (vs SciPy `1.18.1` `218` violations).
   - `0` panics, `0` hangs `> 1 ms`, `0` NaNs, and `0` monotonicity violations across `500,000` sorted calls on `Beta(200, 2)`, `Gamma(1, 1)`, `ChiSquared(1)`, `ChiSquared(129757)`, and `InverseGamma(151, 4.5)`.
   - Fixes `scipy#26531` (`betaincinv(5, 2, 1e-200)` backward error `2.48e-16`; `betaincinv(2, 1e6, 1e-300)` backward error `2.19e-16`) and `boost#1511` (`betaincinv(1000, 1e9, 0.025)` backward error `1.44e-15`).

---

## 3. Measured Results vs. SciPy `1.18.1` and `statrs 0.19.1`

All accuracy checks use 265-bit `mpmath` (`dps=80`) as an independent high-precision reference.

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

### Python vs. SciPy `1.18.1` on Intel Xeon W-2295 `x86_64` ([bench/bench_receipt_x86_64.json](bench/bench_receipt_x86_64.json))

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
- Moderate `Beta` / `Gamma(1, 1)` sweeps are `0.23x to 0.41x` the speed of `statrs 0.19.1` because `core-special` runs the dyadic monotonicity check.

### Extended Domains Verified (Zero Silent Corruption in [eval.py](eval.py))

- `hyp1f1`: `z in (0, 700]` (`<= 0.50 ULP`) and `z in [-700, -30)` (`<= 0.50 ULP`).
- `hyperu`: `x in [1e-8, 0.1)` (`<= 7.1 ULP`), `x in (30, 1e4]` (`<= 14.7 ULP`), and `b in (15, 100]` (`<= 31.0 ULP`).
- `gammaincc` and `gammainc`: `a in (1e4, 1e6]` near-peak (`scipy#26471`, `<= 29.8 ULP`); `gammainc` lower tail down to `1e-308` (`a <= 1e12`).
- `betainc`: `a, b in (3500, 1e12]` (`<= 2.98 ULP` on `[3500, 1e6]`).
- `jv`: `v in (50, 1000]` (`<= 0.625 ULP`), `x in (316, 1e5]` (`<= 0.623 ULP`), and near the first 20 zeros (`<= 1.52 ULP`).

### Zero-Anchored Bessel Kernels (`j0`, `j1`, `y0`, `y1`, `v2.1.0` / Rust `v0.2.0`)

Standard C `libm` and `SciPy 1.18.1` lose all 53 mantissa bits near Bessel zeros due to polynomial cancellation (`3.82e14` to `2.97e17` ULP).
`core-special` stores each zero `z_k` on `[0, 64]` in 106-bit double-double arithmetic and evaluates factored polynomials `(x - z_k) * P_k(x - z_k)` with zero `libm` transcendentals.
All four kernels return bit-identical 64-bit IEEE-754 outputs across `arm64` (`clang`) and `x86_64` (`gcc`, `clang`) on all `4,000 / 4,000` checks ([bench/bessel_cross_cpu_bit_identity_receipt.json](bench/bessel_cross_cpu_bit_identity_receipt.json)).
Run [bench/verify_bessel_01.py](bench/verify_bessel_01.py) to reproduce the table below against 265-bit `mpmath` (`dps=80`) across all `81` zeros (`20 + 20 + 21 + 20`) and verify the cross-CPU `FNV-1a` hashes.

| Function (`[0, 64]`, `verify_bessel_01.py`) | `core-special` Max ULP | System `libm` (`arm64`) | `SciPy 1.18.1` Max ULP | `x86_64` `-O3` Latency (receipt) |
| :--- | :---: | :---: | :---: | :---: |
| `j0` (`n=1,370`, 20 zeros) | `0.653` ULP | `3.82e14` ULP | `3.54e15` ULP | `44.5 ns` |
| `j1` (`n=1,370`, 20 zeros) | `0.765` ULP | `8.95e14` ULP | `4.13e15` ULP | `48.3 ns` |
| `y0` (`n=1,387`, 21 zeros) | `0.805` ULP | `3.48e15` ULP | `3.71e16` ULP | `45.2 ns` |
| `y1` (`n=1,370`, 20 zeros) | `0.773` ULP | `4.71e15` ULP | `2.97e17` ULP | `53.0 ns` |

For `x in (64, 1e6]` (`n=21` per function including large zeros `z_30` to `z_3000`), Hankel evaluation stays within `226.6` to `2,046.3` ULP. In the same sweep, `SciPy 1.18.1` reaches `3.55e13` to `8.20e16` ULP. Linux `x86_64` `glibc -lm` reaches `4.46e14` to `5.92e15` ULP on `[0, 64]` ([bench/bessel_cross_cpu_bit_identity_receipt.json](bench/bessel_cross_cpu_bit_identity_receipt.json)).

---

## 4. Build, Install, and Verify

### Python

```bash
uv build
uv pip install dist/core_special-2.1.0-*.whl

python3 -m unittest discover -s tests -v
python3 eval.py --split primary
python3 eval.py --split holdout
python3 bench/bench_vs_scipy.py
```

### Rust

```bash
cd rust
cargo check --no-default-features
cargo test --release
cargo run --release --example bench_vs_statrs
```

### C99

Include [include/core_special.h](include/core_special.h) in your project.
Compile with `-std=c99 -O3 -ffp-contract=off` (add `-mfma` on `x86_64`, or use `/fp:strict` on `MSVC`).

---

## 5. Usage

### Python

```python
import core_special as cs

# Strictly monotone inverse quantiles (fixes scipy#26531 and boost#1511)
x = cs.betaincinv(1000.0, 1e9, 0.025)
g = cs.gammaincinv(100.0, 1e-12)
q_inv = cs.gammainccinv(100.0, 1e-12)

# Checked status API (zero silent corruption)
y_exact = cs.hyp1f1(2.5, 6.0, -15.0, mode="exact")
j1_near_zero = cs.j1(3.8317059702075125)
val, st = cs.y0(-1.0, return_status=True)
assert st == cs.STATUS_DOMAIN_UNSUPPORTED
```

### Rust

```rust
use core_special::distributions::{Beta, ChiSquared};
use core_special::{betaincinv_checked, hyp1f1_exact, Status};

let q = Beta::new(200.0, 2.0).unwrap().inverse_cdf(0.999999);
let hi = ChiSquared::new(129_757.0).unwrap().inverse_cdf(0.975);
let r = betaincinv_checked(5.0, 2.0, 1e-200);
assert_eq!(r.status, Status::Ok);
let m = hyp1f1_exact(2.5, 6.0, -15.0);
```

## License

MIT. Copyright (c) 2026 Drillable.
