# `core-special`

`core-special` is a `#![no_std]` Rust crate for special functions and strictly monotone Beta, Gamma, Chi-Squared, and Inverse-Gamma quantiles.
It wraps a single-header C99 core with zero `libm` transcendental calls and zero runtime dependencies.

**About the name:** `core` refers to the zero-dependency, `#![no_std]` deterministic C99 core.
`hyp1f1_exact` rounds to `<= 0.5 ULP`.
The remaining functions prioritize cross-CPU bit-identity, strict monotonicity, and zero silent corruption over universal `0.5 ULP` rounding.

## Guarantees

- **Zero panics and zero monotonicity violations:** Across `500,000` sorted calls covering `statrs#435`, `#485`, `#361`, and `#464`, `core-special` produces `0` panics and `0` violations. Every call finishes under `1 ms`. On the same sweep, `statrs 0.19.1` produces `13,351` violations plus panics and hangs. `puruspe 0.4.4` panics `73,863` times with `10,773` violations.
- **Cross-CPU bit-identity:** The C99 core compiles with `#pragma STDC FP_CONTRACT OFF` (`MSVC` `/fp:strict`) and zero `libm` transcendentals. Apple Silicon `arm64` and Intel Xeon `x86_64` return identical 64-bit IEEE-754 outputs.
- **Fail-closed status API:** Every function provides a `*_checked` variant that returns `EvalResult { value, status: Status }` (`Ok`, `DomainUnsupported`, `Overflow`, `Underflow`, `NanInput`).
- **Special-function coverage:** `hyp1f1`, `hyp1f1_exact`, `hyperu`, `gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv`, `jv`, `j0`, `j1`, `y0`, `y1`, `betainc`, `betaincinv`, plus `core_special::distributions::{Beta, Gamma, ChiSquared, InverseGamma}`.
- **Zero-anchored Bessel accuracy:** `j0`, `j1`, `y0`, and `y1` stay within `0.653` to `0.805` ULP across all 81 zeros on `[0, 64]`. In the same range, system `libm` and `SciPy 1.18.1` reach `3.82e14` to `2.97e17` ULP. All `4,000 / 4,000` checks match bit for bit across `arm64` and `x86_64`.
- **`#![no_std]` support:** Disable default features (`default-features = false`) for embedded or `no_std` builds.

## Usage

```rust
use core_special::distributions::{Beta, ChiSquared};
use core_special::{betaincinv_checked, hyp1f1_exact, hyperu, j0, j1, jv, y0, y1, Status};

let b = Beta::new(200.0, 2.0).unwrap();
let q = b.inverse_cdf(0.999999);

let chi = ChiSquared::new(129_757.0).unwrap();
let hi = chi.inverse_cdf(0.975);

let r = betaincinv_checked(5.0, 2.0, 1e-200);
assert_eq!(r.status, Status::Ok);

let m = hyp1f1_exact(2.5, 6.0, -15.0);
let u = hyperu(1.235, -0.742, 18.314);
let j = jv(12.5, 40.0);
let j1_z = j1(3.8317059702075125);
let y0_z = y0(0.8935769662791675);
let _ = (j0(2.4048255576957728), y1(2.1971413260310170));
```

## Verification

```bash
cargo check --no-default-features
cargo test --release
cargo run --release --example bench_vs_statrs
```

Part of [Drillable](https://drillable.com) · Source: [github.com/drillablehq/core-special](https://github.com/drillablehq/core-special)
