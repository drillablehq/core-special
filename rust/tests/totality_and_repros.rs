use std::time::{Duration, Instant};

use core_special::distributions::{Beta, ChiSquared, Gamma, InverseGamma};
use core_special::{
    betainc, betaincinv, betaincinv_checked, gammainc, gammaincc, gammainccinv, gammaincinv,
    hyp1f1, hyp1f1_exact, hyperu, j0, j0_checked, j1, j1_checked, jv, y0, y0_checked, y1,
    y1_checked, Status,
};

fn nextafter_up(x: f64) -> f64 {
    if !x.is_finite() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let b = x.to_bits();
    if x > 0.0 { f64::from_bits(b + 1) } else { f64::from_bits(b - 1) }
}

fn nextafter_down(x: f64) -> f64 {
    if !x.is_finite() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits((1u64 << 63) | 1);
    }
    let b = x.to_bits();
    if x > 0.0 { f64::from_bits(b - 1) } else { f64::from_bits(b + 1) }
}

fn build_100k_sorted_p() -> Vec<f64> {
    let mut ps = Vec::with_capacity(100_000);
    let lo = 1e-12_f64;
    let hi = 1.0 - 1e-12_f64;
    for i in 0..50_000 {
        ps.push(lo + (i as f64 / 49_999.0) * (hi - lo));
    }
    let mut x = 0.5_f64;
    for _ in 0..12_500 { x = nextafter_down(x); }
    for _ in 0..25_000 { ps.push(x); x = nextafter_up(x); }
    let mut y = 1.0_f64 - 1e-6_f64;
    for _ in 0..12_500 { y = nextafter_down(y); }
    for _ in 0..25_000 { ps.push(y); y = nextafter_up(y); }
    ps.sort_by(|a, b| a.total_cmp(b));
    ps
}

fn assert_total_monotone<F: Fn(f64) -> f64>(label: &str, ps: &[f64], f: F) {
    let mut prev: Option<f64> = None;
    let mut mono_viol = 0usize;
    let mut hangs_gt50ms = 0usize;
    let sweep_t0 = Instant::now();
    for &p in ps {
        let t0 = Instant::now();
        let x = f(p);
        if t0.elapsed() > Duration::from_millis(50) {
            hangs_gt50ms += 1;
        }
        assert!(x.is_finite(), "{label}: non-finite output {x} at p={p:e}");
        if let Some(pv) = prev {
            if x < pv {
                mono_viol += 1;
            }
        }
        prev = Some(x);
    }
    assert_eq!(mono_viol, 0, "{label}: expected 0 monotonicity violations, got {mono_viol}");
    assert_eq!(hangs_gt50ms, 0, "{label}: expected 0 calls > 50ms, got {hangs_gt50ms}");
    assert!(
        sweep_t0.elapsed() < Duration::from_secs(5),
        "{label}: 100k sweep exceeded 5s ({:?})",
        sweep_t0.elapsed()
    );
}

#[test]
fn totality_500k_statrs_repros_zero_panics_hangs_mono_viol() {
    let ps = build_100k_sorted_p();

    let g11 = Gamma::new(1.0, 1.0).unwrap();
    assert_total_monotone("statrs#485 Gamma(1,1)", &ps, |p| g11.inverse_cdf(p));

    let c1 = ChiSquared::new(1.0).unwrap();
    assert_total_monotone("statrs#361 ChiSq(1)", &ps, |p| c1.inverse_cdf(p));

    let b200 = Beta::new(200.0, 2.0).unwrap();
    assert_total_monotone("statrs#435 Beta(200,2)", &ps, |p| b200.inverse_cdf(p));

    let c129k = ChiSquared::new(129_757.0).unwrap();
    assert_total_monotone("statrs#485 ChiSq(129757)", &ps, |p| c129k.inverse_cdf(p));

    let ig151 = InverseGamma::new(151.0, 4.5).unwrap();
    assert_total_monotone("statrs#464 InvGamma(151,4.5)", &ps, |p| ig151.inverse_cdf(p));
}

#[test]
fn scipy_26531_and_boost_1511_repros() {
    // scipy#26531: stats.beta.ppf wrong by orders of magnitude / special.betaincinv NaN
    let x1 = betaincinv(0.5, 2.0, 1e-9);
    assert!((x1 - 4.444444444444444e-19).abs() / 4.444444444444444e-19 < 1e-14);

    let x2 = betaincinv(0.5, 3.0, 1e-16);
    assert!((x2 - 2.844444444444444e-33).abs() / 2.844444444444444e-33 < 1e-14);

    let x3 = betaincinv(2.0, 10.0, 1e-120);
    assert!((x3 - 1.3483997249264845e-61).abs() / 1.3483997249264845e-61 < 1e-13);

    let x4 = betaincinv(2.0, 1e6, 1e-300);
    assert!((x4 - 1.4142128552668441e-156).abs() / 1.4142128552668441e-156 < 1e-13);

    let x5 = betaincinv(5.0, 2.0, 1e-200);
    assert!((x5 - 6.988271187715792e-41).abs() / 6.988271187715792e-41 < 1e-13);

    // boost#1511: min(a, b) == 1000 exactly (SciPy 1.18.1 BE=39.0!)
    let x6 = betaincinv(1000.0, 1e9, 0.025);
    assert!((x6 - 9.389721085563963e-7).abs() / 9.389721085563963e-7 < 1e-13);
}

#[test]
fn special_functions_and_checked_status_zero_panic() {
    // Missing from statrs: hyp1f1, hyperu, gammainccinv, jv
    assert!((hyp1f1_exact(2.5, 6.0, -15.0) - hyp1f1(2.5, 6.0, -15.0)).abs() < 1e-12);
    assert!(hyperu(1.235, -0.742, 18.314).is_finite());
    assert!(jv(12.5, 40.0).is_finite());
    assert!((gammainc(100.0, gammaincinv(100.0, 1e-12)) - 1e-12).abs() / 1e-12 < 1e-12);
    assert!((gammaincc(100.0, gammainccinv(100.0, 1e-12)) - 1e-12).abs() / 1e-12 < 1e-12);
    assert!((betainc(1000.0, 1e9, 9.389721085563963e-7) - 0.025).abs() < 1e-12);
    // Extreme-asymmetry betainc (TOMS 708 bgrat)
    let ba1 = betainc(3.0719, 9.1637e11, 3.372406527773123e-12);
    assert!((ba1 - 5.799875144387829e-1).abs() / 5.799875144387829e-1 < 1e-13);
    let ba2 = betainc(5018337.767149, 1.778e-6, 1.0 - 1e-12);
    assert!((ba2 - 2.066943614698767e-5).abs() / 2.066943614698767e-5 < 1e-12);

    // Checked status API (zero silent corruption; never panics on IEEE specials)
    let r_nan = betaincinv_checked(2.0, 3.0, f64::NAN);
    assert_eq!(r_nan.status, Status::NanInput);
    assert!(r_nan.value.is_nan());

    let r_dom = betaincinv_checked(2.0, 3.0, 1.5);
    assert_eq!(r_dom.status, Status::DomainUnsupported);
    assert!(r_dom.value.is_nan());

    assert!(Beta::new(-1.0, 2.0).is_err());
    assert!(Gamma::new(0.0, 1.0).is_err());
    assert!(ChiSquared::new(f64::NAN).is_err());
    assert!(InverseGamma::new(1.0, -5.0).is_err());
}

#[test]
fn zero_anchored_bessel_j0_j1_y0_y1_near_zeros_and_wronskian() {
    // Parity, special values, and fail-closed status codes
    assert_eq!(j0(0.0), 1.0);
    assert_eq!(j0(-3.5), j0(3.5));
    assert_eq!(j1(-3.5), -j1(3.5));
    assert_eq!(j0_checked(f64::NAN).status, Status::NanInput);
    assert_eq!(j1_checked(f64::NAN).status, Status::NanInput);

    let ry0_zero = y0_checked(0.0);
    assert_eq!(ry0_zero.status, Status::Overflow);
    assert_eq!(ry0_zero.value, f64::NEG_INFINITY);
    let ry1_neg = y1_checked(-1.0);
    assert_eq!(ry1_neg.status, Status::DomainUnsupported);
    assert!(ry1_neg.value.is_nan());

    // Exact IEEE-754 floats closest to first zeros (where glibc/SciPy lose 14-17 orders of magnitude)
    let j0_z1 = j0(2.4048255576957728);
    assert!((j0_z1 - (-6.10876525973673e-17)).abs() < 2e-31);
    let j1_z1 = j1(3.8317059702075125);
    assert!((j1_z1 - (-6.149807356994906e-17)).abs() < 2e-31);
    let y0_z1 = y0(0.8935769662791675);
    assert!((y0_z1 - (-2.3389279284062102e-17)).abs() < 2e-31);
    let y1_z1 = y1(2.1971413260310170);
    assert!((y1_z1 - 2.513306678922122e-17).abs() < 2e-31);

    // Wronskian identity: J_1(x)*Y_0(x) - J_0(x)*Y_1(x) = 2 / (pi * x)
    for &x in &[1e-6_f64, 0.25, 0.8935769662791675, 2.4048255576957728, 15.0, 63.5, 250.0] {
        let w = j1(x) * y0(x) - j0(x) * y1(x);
        let expected = 2.0 / (core::f64::consts::PI * x);
        assert!((w - expected).abs() / expected < 5e-15, "Wronskian failed at x={x}");
    }
}
