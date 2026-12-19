//! Head-to-head Rust benchmark & cross-ISA bit-identity hash emitter:
//! `core-special` vs `statrs 0.19.1` on a 400-row tail-quantile grid + 500k totality sweep.

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

use core_special::distributions::{Beta as CsBeta, ChiSquared as CsChiSq, Gamma as CsGamma, InverseGamma as CsInvGamma};
use statrs::distribution::{Beta as StBeta, ChiSquared as StChiSq, ContinuousCDF, Gamma as StGamma, InverseGamma as StInvGamma};

fn default_tail_grid() -> Vec<(f64, f64, f64)> {
    // Deterministic 400-row VaR / actuarial tail-quantile grid (splitmix64).
    let mut s = 0x5eed_c0de_2026_1219u64;
    let mut next_u01 = || -> f64 {
        s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    };
    let mut rows = Vec::with_capacity(400);
    for i in 0..400 {
        let log_a = -1.0 + 7.0 * next_u01(); // [0.1, 1e6]
        let log_b = -1.0 + 7.0 * next_u01(); // [0.1, 1e6]
        let p = match i % 4 {
            0 => 10.0_f64.powf(-12.0 + 8.0 * next_u01()), // [1e-12, 1e-4]
            1 => 10.0_f64.powf(-4.0 + 3.0 * next_u01()),  // [1e-4, 0.1]
            2 => 0.1 + 0.8 * next_u01(),                  // [0.1, 0.9]
            _ => 1.0 - 10.0_f64.powf(-12.0 + 11.0 * next_u01()),
        };
        rows.push((10.0_f64.powf(log_a), 10.0_f64.powf(log_b), p));
    }
    rows
}

fn parse_hex_f64(s: &str) -> f64 {
    let s = s.trim();
    let neg = s.starts_with('-');
    let body = s.trim_start_matches('-').trim_start_matches('+');
    if !body.starts_with("0x") && !body.starts_with("0X") {
        return s.parse::<f64>().unwrap();
    }
    let rest = &body[2..];
    let p_pos = rest.find(['p', 'P']).unwrap();
    let mant_str = &rest[..p_pos];
    let exp: i32 = rest[p_pos + 1..].parse().unwrap();
    let (int_part, frac_part) = match mant_str.find('.') {
        Some(dot) => (&mant_str[..dot], &mant_str[dot + 1..]),
        None => (mant_str, ""),
    };
    let mut val = u64::from_str_radix(int_part, 16).unwrap() as f64;
    let mut scale = 1.0_f64 / 16.0;
    for ch in frac_part.chars() {
        val += (ch.to_digit(16).unwrap() as f64) * scale;
        scale /= 16.0;
    }
    let res = val * (2.0_f64).powi(exp);
    if neg { -res } else { res }
}

fn nextafter_up(x: f64) -> f64 {
    if !x.is_finite() || x == f64::INFINITY { return x; }
    if x == 0.0 { return f64::from_bits(1); }
    let b = x.to_bits();
    if x > 0.0 { f64::from_bits(b + 1) } else { f64::from_bits(b - 1) }
}

fn nextafter_down(x: f64) -> f64 {
    if !x.is_finite() || x == f64::NEG_INFINITY { return x; }
    if x == 0.0 { return f64::from_bits((1u64 << 63) | 1); }
    let b = x.to_bits();
    if x > 0.0 { f64::from_bits(b - 1) } else { f64::from_bits(b + 1) }
}

fn fnv1a_step(h: u64, x: f64) -> u64 {
    (h ^ x.to_bits()).wrapping_mul(0x100000001b3)
}

fn median_ns(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let rows = if let Some(grid_path) = env::args().nth(1) {
        let file = File::open(&grid_path).expect("open tail-quantile grid CSV");
        let mut r = Vec::new();
        for (li, line) in BufReader::new(file).lines().enumerate() {
            let line = line.unwrap();
            if li == 0 || line.trim().is_empty() { continue; }
            let p: Vec<&str> = line.split(',').collect();
            r.push((parse_hex_f64(p[4]), parse_hex_f64(p[5]), parse_hex_f64(p[6])));
        }
        r
    } else {
        default_tail_grid()
    };

    // 1. Cross-ISA deterministic FNV-1a hashes across all 1,200 grid rows
    let mut h_cs_b = 0xcbf29ce484222325u64;
    let mut h_cs_gp = 0xcbf29ce484222325u64;
    let mut h_cs_gq = 0xcbf29ce484222325u64;
    let mut h_st_b = 0xcbf29ce484222325u64;
    let mut h_st_gp = 0xcbf29ce484222325u64;
    for &(a, b, p) in &rows {
        h_cs_b = fnv1a_step(h_cs_b, core_special::betaincinv(a, b, p));
        h_cs_gp = fnv1a_step(h_cs_gp, core_special::gammaincinv(a, p));
        h_cs_gq = fnv1a_step(h_cs_gq, core_special::gammainccinv(a, p));
        h_st_b = fnv1a_step(h_st_b, StBeta::new(a, b).unwrap().inverse_cdf(p));
        h_st_gp = fnv1a_step(h_st_gp, StGamma::new(a, 1.0).unwrap().inverse_cdf(p));
    }

    // 2. Scalar latency on extreme tail-quantile grid
    let reps = 11;
    let mut sink = 0.0_f64;
    let (mut t_cs_gp, mut t_st_gp, mut t_cs_gq, mut t_st_gq, mut t_cs_b, mut t_st_b) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for _ in 0..reps {
        let t0 = Instant::now();
        for &(a, _, p) in &rows { sink += core_special::gammaincinv(a, p); }
        t_cs_gp.push(t0.elapsed().as_nanos() as f64 / rows.len() as f64);

        let t0 = Instant::now();
        for &(a, _, p) in &rows { sink += StGamma::new(a, 1.0).unwrap().inverse_cdf(p); }
        t_st_gp.push(t0.elapsed().as_nanos() as f64 / rows.len() as f64);

        let t0 = Instant::now();
        for &(a, _, p) in &rows { sink += core_special::gammainccinv(a, p); }
        t_cs_gq.push(t0.elapsed().as_nanos() as f64 / rows.len() as f64);

        let t0 = Instant::now();
        for &(a, _, p) in &rows { sink += StGamma::new(a, 1.0).unwrap().inverse_cdf(1.0 - p); }
        t_st_gq.push(t0.elapsed().as_nanos() as f64 / rows.len() as f64);

        let t0 = Instant::now();
        for &(a, b, p) in &rows { sink += core_special::betaincinv(a, b, p); }
        t_cs_b.push(t0.elapsed().as_nanos() as f64 / rows.len() as f64);

        let t0 = Instant::now();
        for &(a, b, p) in &rows { sink += StBeta::new(a, b).unwrap().inverse_cdf(p); }
        t_st_b.push(t0.elapsed().as_nanos() as f64 / rows.len() as f64);
    }

    // 3. 500k sweep speed + mono_viol head-to-head on all 5 statrs repro distributions
    let mut ps = Vec::with_capacity(100_000);
    for i in 0..50_000 { ps.push(1e-12 + (i as f64 / 49_999.0) * (1.0 - 2e-12)); }
    let mut x = 0.5_f64; for _ in 0..12_500 { x = nextafter_down(x); }
    for _ in 0..25_000 { ps.push(x); x = nextafter_up(x); }
    let mut y = 1.0_f64 - 1e-6_f64; for _ in 0..12_500 { y = nextafter_down(y); }
    for _ in 0..25_000 { ps.push(y); y = nextafter_up(y); }
    ps.sort_by(|a, b| a.total_cmp(b));

    let mut run_sweep = |label: &str, f_cs: &dyn Fn(f64) -> f64, f_st: &dyn Fn(f64) -> f64| {
        let t0 = Instant::now();
        let mut prev = -1.0_f64; let mut mv_cs = 0usize;
        for &p in &ps { let v = f_cs(p); if prev >= 0.0 && v < prev { mv_cs += 1; } prev = v; sink += v; }
        let ns_cs = t0.elapsed().as_nanos() as f64 / ps.len() as f64;

        let t0 = Instant::now();
        let mut prev = -1.0_f64; let mut mv_st = 0usize;
        for &p in &ps { let v = f_st(p); if prev >= 0.0 && v < prev { mv_st += 1; } prev = v; sink += v; }
        let ns_st = t0.elapsed().as_nanos() as f64 / ps.len() as f64;

        println!("SWEEP {:20} | cs: {:6.1} ns (mono_viol={}) | statrs: {:7.1} ns (mono_viol={}) | speedup={:.2}x",
            label, ns_cs, mv_cs, ns_st, mv_st, ns_st / ns_cs);
    };

    println!("HASH cs_beta={:016x} cs_gppf={:016x} cs_gisf={:016x} st_beta={:016x} st_gppf={:016x}",
        h_cs_b, h_cs_gp, h_cs_gq, h_st_b, h_st_gp);
    println!("GRID_NS cs_gppf={:.1} statrs_gppf={:.1} ({:.2}x) | cs_gisf={:.1} statrs_gisf={:.1} ({:.2}x) | cs_beta={:.1} statrs_beta={:.1} ({:.2}x)",
        median_ns(t_cs_gp.clone()), median_ns(t_st_gp.clone()), median_ns(t_st_gp) / median_ns(t_cs_gp),
        median_ns(t_cs_gq.clone()), median_ns(t_st_gq.clone()), median_ns(t_st_gq) / median_ns(t_cs_gq),
        median_ns(t_cs_b.clone()), median_ns(t_st_b.clone()), median_ns(t_st_b) / median_ns(t_cs_b));

    let cg1 = CsGamma::new(1.0, 1.0).unwrap(); let sg1 = StGamma::new(1.0, 1.0).unwrap();
    run_sweep("Gamma(1,1)", &|p| cg1.inverse_cdf(p), &|p| sg1.inverse_cdf(p));

    let cc1 = CsChiSq::new(1.0).unwrap(); let sc1 = StChiSq::new(1.0).unwrap();
    run_sweep("ChiSq(1)", &|p| cc1.inverse_cdf(p), &|p| sc1.inverse_cdf(p));

    let cb2 = CsBeta::new(200.0, 2.0).unwrap(); let sb2 = StBeta::new(200.0, 2.0).unwrap();
    run_sweep("Beta(200,2)", &|p| cb2.inverse_cdf(p), &|p| sb2.inverse_cdf(p));

    let cc129 = CsChiSq::new(129_757.0).unwrap(); let sc129 = StChiSq::new(129_757.0).unwrap();
    run_sweep("ChiSq(129757)", &|p| cc129.inverse_cdf(p), &|p| sc129.inverse_cdf(p));

    let cig = CsInvGamma::new(151.0, 4.5).unwrap(); let sig = StInvGamma::new(151.0, 4.5).unwrap();
    run_sweep("InvGamma(151,4.5)", &|p| cig.inverse_cdf(p), &|p| sig.inverse_cdf(p));

    eprintln!("sink={:.3e}", sink);
}
