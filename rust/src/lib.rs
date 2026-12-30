//! `core-special`: Zero-panic, zero-hang, strictly monotone, cross-CPU bit-identical
//! special functions and Beta/Gamma/ChiSquared/InverseGamma quantiles.
//!
//! Backed by a zero-dependency, zero-`libm`-transcendental C99 core compiled with
//! `#pragma STDC FP_CONTRACT OFF` and verified against 265-bit `mpmath` across
//! Apple Silicon ARM64 and Intel Xeon `x86_64`.

#![cfg_attr(not(feature = "std"), no_std)]

use core::fmt;

/// Machine-readable status code returned by checked kernels (zero silent corruption).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    Ok = 0,
    DomainUnsupported = 1,
    Overflow = 2,
    Underflow = 3,
    NanInput = 4,
}

impl Status {
    #[inline]
    pub fn from_u8(code: u8) -> Self {
        match code {
            0 => Status::Ok,
            1 => Status::DomainUnsupported,
            2 => Status::Overflow,
            3 => Status::Underflow,
            _ => Status::NanInput,
        }
    }
}

/// Output value paired with its fail-closed status code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalResult {
    pub value: f64,
    pub status: Status,
}

/// Invalid distribution parameter error (never panics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainError {
    NonPositiveParameter,
    NonFiniteParameter,
    OutOfSupportedRange,
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DomainError::NonPositiveParameter => write!(f, "distribution parameter must be strictly positive"),
            DomainError::NonFiniteParameter => write!(f, "distribution parameter must be finite"),
            DomainError::OutOfSupportedRange => write!(f, "distribution parameter outside supported range [1e-100, 1e12]"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DomainError {}

extern "C" {
    fn cs_rs_hyp1f1_fast_s(a: f64, b: f64, z: f64, st: *mut u8) -> f64;
    fn cs_rs_hyp1f1_exact_s(a: f64, b: f64, z: f64, st: *mut u8) -> f64;
    fn cs_rs_hyperu_s(a: f64, b: f64, x: f64, st: *mut u8) -> f64;
    fn cs_rs_gammainc_s(a: f64, x: f64, st: *mut u8) -> f64;
    fn cs_rs_gammaincc_s(a: f64, x: f64, st: *mut u8) -> f64;
    fn cs_rs_gammaincinv_s(a: f64, p: f64, st: *mut u8) -> f64;
    fn cs_rs_gammainccinv_s(a: f64, q: f64, st: *mut u8) -> f64;
    fn cs_rs_jv_s(v: f64, x: f64, st: *mut u8) -> f64;
    fn cs_rs_betainc_s(a: f64, b: f64, x: f64, st: *mut u8) -> f64;
    fn cs_rs_betaincinv_s(a: f64, b: f64, p: f64, st: *mut u8) -> f64;
    fn cs_rs_j0_s(x: f64, st: *mut u8) -> f64;
    fn cs_rs_j1_s(x: f64, st: *mut u8) -> f64;
    fn cs_rs_y0_s(x: f64, st: *mut u8) -> f64;
    fn cs_rs_y1_s(x: f64, st: *mut u8) -> f64;
}

/// Confluent hypergeometric function `M(a, b, z)` (fast mode).
#[inline]
pub fn hyp1f1_checked(a: f64, b: f64, z: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_hyp1f1_fast_s(a, b, z, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Confluent hypergeometric function `M(a, b, z)` (fast mode).
#[inline]
pub fn hyp1f1(a: f64, b: f64, z: f64) -> f64 {
    hyp1f1_checked(a, b, z).value
}

/// Confluent hypergeometric function `M(a, b, z)` (correctly rounded <= 0.5 ULP exact mode).
#[inline]
pub fn hyp1f1_exact_checked(a: f64, b: f64, z: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_hyp1f1_exact_s(a, b, z, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Confluent hypergeometric function `M(a, b, z)` (exact mode).
#[inline]
pub fn hyp1f1_exact(a: f64, b: f64, z: f64) -> f64 {
    hyp1f1_exact_checked(a, b, z).value
}

/// Tricomi confluent hypergeometric function `U(a, b, x)`.
#[inline]
pub fn hyperu_checked(a: f64, b: f64, x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_hyperu_s(a, b, x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Tricomi confluent hypergeometric function `U(a, b, x)`.
#[inline]
pub fn hyperu(a: f64, b: f64, x: f64) -> f64 {
    hyperu_checked(a, b, x).value
}

/// Lower regularized incomplete gamma `P(a, x)`.
#[inline]
pub fn gammainc_checked(a: f64, x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_gammainc_s(a, x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Lower regularized incomplete gamma `P(a, x)`.
#[inline]
pub fn gammainc(a: f64, x: f64) -> f64 {
    gammainc_checked(a, x).value
}

/// Upper regularized incomplete gamma `Q(a, x)`.
#[inline]
pub fn gammaincc_checked(a: f64, x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_gammaincc_s(a, x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Upper regularized incomplete gamma `Q(a, x)`.
#[inline]
pub fn gammaincc(a: f64, x: f64) -> f64 {
    gammaincc_checked(a, x).value
}

/// Strictly monotone inverse lower regularized incomplete gamma `P^{-1}(a, p)`.
#[inline]
pub fn gammaincinv_checked(a: f64, p: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_gammaincinv_s(a, p, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Strictly monotone inverse lower regularized incomplete gamma `P^{-1}(a, p)`.
#[inline]
pub fn gammaincinv(a: f64, p: f64) -> f64 {
    gammaincinv_checked(a, p).value
}

/// Strictly monotone inverse upper regularized incomplete gamma `Q^{-1}(a, q)`.
#[inline]
pub fn gammainccinv_checked(a: f64, q: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_gammainccinv_s(a, q, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Strictly monotone inverse upper regularized incomplete gamma `Q^{-1}(a, q)`.
#[inline]
pub fn gammainccinv(a: f64, q: f64) -> f64 {
    gammainccinv_checked(a, q).value
}

/// Bessel function of the first kind `J_v(x)`.
#[inline]
pub fn jv_checked(v: f64, x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_jv_s(v, x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Bessel function of the first kind `J_v(x)`.
#[inline]
pub fn jv(v: f64, x: f64) -> f64 {
    jv_checked(v, x).value
}

/// Regularized incomplete beta `I_x(a, b)` for `a, b in [1e-100, 1e12]`.
#[inline]
pub fn betainc_checked(a: f64, b: f64, x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_betainc_s(a, b, x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Regularized incomplete beta `I_x(a, b)`.
#[inline]
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    betainc_checked(a, b, x).value
}

/// Strictly monotone inverse regularized incomplete beta `I^{-1}_p(a, b)`.
#[inline]
pub fn betaincinv_checked(a: f64, b: f64, p: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_betaincinv_s(a, b, p, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Strictly monotone inverse regularized incomplete beta `I^{-1}_p(a, b)`.
#[inline]
pub fn betaincinv(a: f64, b: f64, p: f64) -> f64 {
    betaincinv_checked(a, b, p).value
}

/// Zero-anchored Bessel function of the first kind `J_0(x)` (`<= 0.7 ULP` across all zeros on `[0, 64]`).
#[inline]
pub fn j0_checked(x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_j0_s(x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Zero-anchored Bessel function of the first kind `J_0(x)`.
#[inline]
pub fn j0(x: f64) -> f64 {
    j0_checked(x).value
}

/// Zero-anchored Bessel function of the first kind `J_1(x)` (`<= 0.8 ULP` across all zeros on `[0, 64]`).
#[inline]
pub fn j1_checked(x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_j1_s(x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Zero-anchored Bessel function of the first kind `J_1(x)`.
#[inline]
pub fn j1(x: f64) -> f64 {
    j1_checked(x).value
}

/// Zero-anchored Bessel function of the second kind `Y_0(x)` (`<= 0.9 ULP` across all zeros on `[0, 64]`).
#[inline]
pub fn y0_checked(x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_y0_s(x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Zero-anchored Bessel function of the second kind `Y_0(x)`.
#[inline]
pub fn y0(x: f64) -> f64 {
    y0_checked(x).value
}

/// Zero-anchored Bessel function of the second kind `Y_1(x)` (`<= 0.8 ULP` across all zeros on `[0, 64]`).
#[inline]
pub fn y1_checked(x: f64) -> EvalResult {
    let mut st = 0u8;
    let value = unsafe { cs_rs_y1_s(x, &mut st) };
    EvalResult { value, status: Status::from_u8(st) }
}

/// Zero-anchored Bessel function of the second kind `Y_1(x)`.
#[inline]
pub fn y1(x: f64) -> f64 {
    y1_checked(x).value
}

/// Drop-in, zero-panic, zero-hang, strictly monotone distributions matching `statrs` ergonomics
/// (`Beta`, `Gamma`, `ChiSquared`, `InverseGamma`) while resolving `statrs#435/#485/#361/#464`.
pub mod distributions {
    use super::{
        betainc, betaincinv, gammainc, gammaincc, gammainccinv, gammaincinv, DomainError,
    };

    #[inline]
    fn check_pos_param(v: f64) -> Result<f64, DomainError> {
        if !v.is_finite() {
            return Err(DomainError::NonFiniteParameter);
        }
        if v <= 0.0 {
            return Err(DomainError::NonPositiveParameter);
        }
        if v < 1e-100 || v > 1e12 {
            return Err(DomainError::OutOfSupportedRange);
        }
        Ok(v)
    }

    /// Beta(`shape_a`, `shape_b`) distribution — zero-panic, zero-hang, strictly monotone.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Beta {
        shape_a: f64,
        shape_b: f64,
    }

    impl Beta {
        #[inline]
        pub fn new(shape_a: f64, shape_b: f64) -> Result<Self, DomainError> {
            Ok(Self {
                shape_a: check_pos_param(shape_a)?,
                shape_b: check_pos_param(shape_b)?,
            })
        }

        #[inline]
        pub fn shape_a(&self) -> f64 { self.shape_a }

        #[inline]
        pub fn shape_b(&self) -> f64 { self.shape_b }

        #[inline]
        pub fn cdf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 0.0; }
            if x >= 1.0 { return 1.0; }
            betainc(self.shape_a, self.shape_b, x)
        }

        #[inline]
        pub fn sf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 1.0; }
            if x >= 1.0 { return 0.0; }
            betainc(self.shape_b, self.shape_a, 1.0 - x)
        }

        /// Strictly monotone inverse CDF on `[0, 1]`. Returns `NaN` for `p` outside `[0, 1]` (never panics).
        #[inline]
        pub fn inverse_cdf(&self, p: f64) -> f64 {
            betaincinv(self.shape_a, self.shape_b, p)
        }

        /// Strictly monotone inverse survival function `x` such that `P(X >= x) = q`.
        #[inline]
        pub fn inverse_sf(&self, q: f64) -> f64 {
            if !(0.0..=1.0).contains(&q) { return f64::NAN; }
            if q == 0.0 { return 1.0; }
            if q == 1.0 { return 0.0; }
            1.0 - betaincinv(self.shape_b, self.shape_a, q)
        }
    }

    /// Gamma(`shape`, `rate`) distribution (matching `statrs::distribution::Gamma::new(shape, rate)`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Gamma {
        shape: f64,
        rate: f64,
    }

    impl Gamma {
        #[inline]
        pub fn new(shape: f64, rate: f64) -> Result<Self, DomainError> {
            let shape = check_pos_param(shape)?;
            if !rate.is_finite() { return Err(DomainError::NonFiniteParameter); }
            if rate <= 0.0 { return Err(DomainError::NonPositiveParameter); }
            Ok(Self { shape, rate })
        }

        #[inline]
        pub fn shape(&self) -> f64 { self.shape }

        #[inline]
        pub fn rate(&self) -> f64 { self.rate }

        #[inline]
        pub fn cdf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 0.0; }
            if x.is_infinite() { return 1.0; }
            gammainc(self.shape, self.rate * x)
        }

        #[inline]
        pub fn sf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 1.0; }
            if x.is_infinite() { return 0.0; }
            gammaincc(self.shape, self.rate * x)
        }

        #[inline]
        pub fn inverse_cdf(&self, p: f64) -> f64 {
            gammaincinv(self.shape, p) / self.rate
        }

        #[inline]
        pub fn inverse_sf(&self, q: f64) -> f64 {
            gammainccinv(self.shape, q) / self.rate
        }
    }

    /// Chi-Squared(`freedom`) distribution (`Gamma(freedom/2, 1/2)`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ChiSquared {
        freedom: f64,
    }

    impl ChiSquared {
        #[inline]
        pub fn new(freedom: f64) -> Result<Self, DomainError> {
            let _ = check_pos_param(0.5 * freedom)?;
            Ok(Self { freedom })
        }

        #[inline]
        pub fn freedom(&self) -> f64 { self.freedom }

        #[inline]
        pub fn cdf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 0.0; }
            if x.is_infinite() { return 1.0; }
            gammainc(0.5 * self.freedom, 0.5 * x)
        }

        #[inline]
        pub fn sf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 1.0; }
            if x.is_infinite() { return 0.0; }
            gammaincc(0.5 * self.freedom, 0.5 * x)
        }

        #[inline]
        pub fn inverse_cdf(&self, p: f64) -> f64 {
            2.0 * gammaincinv(0.5 * self.freedom, p)
        }

        #[inline]
        pub fn inverse_sf(&self, q: f64) -> f64 {
            2.0 * gammainccinv(0.5 * self.freedom, q)
        }
    }

    /// Inverse-Gamma(`shape`, `rate`) distribution (matching `statrs::distribution::InverseGamma::new(shape, rate)`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct InverseGamma {
        shape: f64,
        rate: f64,
    }

    impl InverseGamma {
        #[inline]
        pub fn new(shape: f64, rate: f64) -> Result<Self, DomainError> {
            let shape = check_pos_param(shape)?;
            if !rate.is_finite() { return Err(DomainError::NonFiniteParameter); }
            if rate <= 0.0 { return Err(DomainError::NonPositiveParameter); }
            Ok(Self { shape, rate })
        }

        #[inline]
        pub fn shape(&self) -> f64 { self.shape }

        #[inline]
        pub fn rate(&self) -> f64 { self.rate }

        #[inline]
        pub fn cdf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 0.0; }
            if x.is_infinite() { return 1.0; }
            gammaincc(self.shape, self.rate / x)
        }

        #[inline]
        pub fn sf(&self, x: f64) -> f64 {
            if x.is_nan() { return f64::NAN; }
            if x <= 0.0 { return 1.0; }
            if x.is_infinite() { return 0.0; }
            gammainc(self.shape, self.rate / x)
        }

        #[inline]
        pub fn inverse_cdf(&self, p: f64) -> f64 {
            if !(0.0..=1.0).contains(&p) { return f64::NAN; }
            if p == 0.0 { return 0.0; }
            if p == 1.0 { return f64::INFINITY; }
            // P(X <= x) = Q(shape, rate / x) = p => rate / x = Q^{-1}(shape, p)
            self.rate / gammainccinv(self.shape, p)
        }

        #[inline]
        pub fn inverse_sf(&self, q: f64) -> f64 {
            if !(0.0..=1.0).contains(&q) { return f64::NAN; }
            if q == 0.0 { return f64::INFINITY; }
            if q == 1.0 { return 0.0; }
            self.rate / gammaincinv(self.shape, q)
        }
    }
}
