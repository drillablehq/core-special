# `core-special`

`core-special` is a `#![no_std]` Rust crate for special functions and strictly monotone Beta, Gamma, Chi-Squared, and Inverse-Gamma quantiles.
It wraps a single-header C99 core with zero `libm` transcendental calls and zero runtime dependencies.

**About the name:** `core` refers to the zero-dependency, `#![no_std]` deterministic C99 core.
`hyp1f1_exact` rounds to `<= 0.5 ULP`.
The remaining functions prioritize cross-CPU bit-identity, strict monotonicity, and zero silent corruption over universal `0.5 ULP` rounding.

## Guarantees

- **Zero panics, zero hangs, zero monotonicity violations:** Across `500,000` sorted calls on `Beta(200, 2)`, `Gamma(1, 1)`, `ChiSquared(1)`, `ChiSquared(129757)`, and `InverseGamma(151, 4.5)` (`statrs#435`, `#485`, `#361`, `#464`), `core-special` produces `0` panics, `0` hangs `> 1 ms`, `0` NaNs, and `0` monotonicity violations. On the same sweep, `statrs 0.19.1` produces `13,351` monotonicity violations plus panics and hangs, and `puruspe 0.4.4` panics `73,863` times with `10,773` monotonicity violations.
- **Cross-CPU bit-identity:** The C99 core compiles with `#pragma STDC FP_CONTRACT OFF` (MSVC `/fp:strict`) and zero `libm` transcendentals. Apple Silicon `arm64` and Intel Xeon `x86_64` return identical 64-bit IEEE-754 outputs.
- **Fail-closed status API:** Every function provides a `*_checked` variant that returns `EvalResult { value, status: Status }` (`Ok`, `DomainUnsupported`, `Overflow`, `Underflow`, `NanInput`).
- **Special-function coverage:** `hyp1f1`, `hyp1f1_exact`, `hyperu`, `gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv`, `jv`, `betainc`, `betaincinv`, plus `core_special::distributions::{Beta, Gamma, ChiSquared, InverseGamma}`.
- **`#![no_std]` support:** Disable default features (`default-features = false`) for embedded or `no_std` builds.

## Usage

```rust
use core_special::distributions::{Beta, ChiSquared};
use core_special::{betaincinv_checked, hyp1f1_exact, hyperu, jv, Status};

let b = Beta::new(200.0, 2.0).unwrap();
let q = b.inverse_cdf(0.999999);

let chi = ChiSquared::new(129_757.0).unwrap();
let hi = chi.inverse_cdf(0.975);

let r = betaincinv_checked(5.0, 2.0, 1e-200);
assert_eq!(r.status, Status::Ok);

let m = hyp1f1_exact(2.5, 6.0, -15.0);
let u = hyperu(1.235, -0.742, 18.314);
let j = jv(12.5, 40.0);
```

## Verification

```bash
cargo check --no-default-features
cargo test --release
cargo run --release --example bench_vs_statrs
```

Part of [Drillable](https://drillable.com) · Source: [github.com/drillablehq/core-special](https://github.com/drillablehq/core-special)
