"""Unit tests for `core-special` (`hyp1f1`, `hyperu`, `gammaincc`, `jv`, `betainc`) against exact identities."""

import math
import unittest
import numpy as np

import core_special as cs


class TestCoreSpecial(unittest.TestCase):
    def test_hyp1f1_exact_identities(self):
        # M(1, 2, z) = (exp(z) - 1) / z
        for z in (-0.1, -1.0, -5.0, -15.0, -29.5):
            ref = math.expm1(z) / z
            got_ex = cs.hyp1f1(1.0, 2.0, z, mode="exact")
            got_fa = cs.hyp1f1(1.0, 2.0, z, mode="fast")
            self.assertAlmostEqual(got_ex, ref, delta=abs(ref) * 1e-15)
            self.assertAlmostEqual(got_fa, ref, delta=abs(ref) * 1e-13)

    def test_hyp1f1_vectorized(self):
        a = np.array([1.0, 2.5, 5.0])
        b = np.array([2.0, 6.0, 8.0])
        z = np.array([-1.0, -10.0, -25.0])
        ex = cs.hyp1f1(a, b, z, mode="exact")
        fa = cs.hyp1f1(a, b, z, mode="fast")
        self.assertEqual(ex.shape, (3,))
        self.assertTrue(np.allclose(ex, fa, rtol=1e-13))

    def test_hyperu_exact_identities(self):
        # U(a, a+1, x) = x^(-a)
        for a, x in [(1.0, 2.0), (2.5, 0.5), (5.0, 10.0), (10.0, 18.0)]:
            ref = x ** (-a)
            got = cs.hyperu(a, a + 1.0, x)
            self.assertAlmostEqual(got, ref, delta=abs(ref) * 1e-12)
        u1 = cs.hyperu(1.0, 1.0, 1.0)
        u2 = cs.hyperu(1.0, 1.0, 5.0)
        self.assertGreater(u1, u2)
        self.assertAlmostEqual(u1, 0.5963473623231941, places=12)

    def test_gammaincc_exact_identities(self):
        # Q(1, x) = exp(-x)
        for x in (0.0, 0.1, 1.0, 5.0, 25.0):
            ref = math.exp(-x)
            got = cs.gammaincc(1.0, x)
            self.assertAlmostEqual(got, ref, delta=max(1e-15, abs(ref) * 1e-14))
        # Q(0.5, x) = erfc(sqrt(x))
        for x in (0.01, 0.5, 2.0, 10.0):
            ref = math.erfc(math.sqrt(x))
            got = cs.gammaincc(0.5, x)
            self.assertAlmostEqual(got, ref, delta=max(1e-15, abs(ref) * 1e-14))
        # Q(n, x) = exp(-x) * sum_{k=0}^{n-1} x^k / k! for integer n=3
        for x in (0.5, 3.0, 15.0):
            ref = math.exp(-x) * (1.0 + x + 0.5 * x * x)
            got = cs.gammaincc(3.0, x)
            self.assertAlmostEqual(got, ref, delta=max(1e-15, abs(ref) * 1e-14))
        # Vectorized check
        q = cs.gammaincc(np.array([10.0, 50.0, 200.0]), np.array([10.0, 50.0, 200.0]))
        self.assertEqual(q.shape, (3,))
        self.assertTrue(np.all((q > 0.4) & (q < 0.5)))

    def test_jv_exact_identities(self):
        # J_{1/2}(x) = sqrt(2/(pi*x)) * sin(x)
        for x in (0.1, 1.0, 10.0, 50.0, 250.0):
            ref = math.sqrt(2.0 / (math.pi * x)) * math.sin(x)
            got = cs.jv(0.5, x)
            self.assertAlmostEqual(got, ref, delta=max(1e-15, abs(ref) * 1e-14))
        # J_{3/2}(x) = sqrt(2/(pi*x)) * (sin(x)/x - cos(x))
        for x in (0.5, 5.0, 40.0, 150.0):
            ref = math.sqrt(2.0 / (math.pi * x)) * (math.sin(x) / x - math.cos(x))
            got = cs.jv(1.5, x)
            self.assertAlmostEqual(got, ref, delta=max(1e-15, abs(ref) * 1e-14))
        # Negative integer symmetry J_{-n}(x) = (-1)^n J_n(x) and J_n(-x) = (-1)^n J_n(x)
        self.assertAlmostEqual(cs.jv(-3.0, 7.5), -cs.jv(3.0, 7.5), places=15)
        self.assertAlmostEqual(cs.jv(3.0, -7.5), -cs.jv(3.0, 7.5), places=15)
        self.assertAlmostEqual(cs.jv(4.0, -7.5), cs.jv(4.0, 7.5), places=15)
        self.assertEqual(cs.jv(0.0, 0.0), 1.0)
        self.assertEqual(cs.jv(2.5, 0.0), 0.0)

    def test_betainc_exact_identities(self):
        # I_x(a, 1) = x^a, I_x(1, b) = 1 - (1 - x)^b
        for a, x in [(0.5, 0.25), (3.0, 0.7), (25.0, 0.9)]:
            self.assertAlmostEqual(cs.betainc(a, 1.0, x), x ** a, delta=1e-14)
        for b, x in [(0.5, 0.25), (3.0, 0.3), (25.0, 0.1)]:
            self.assertAlmostEqual(cs.betainc(1.0, b, x), 1.0 - (1.0 - x) ** b, delta=1e-14)
        # Symmetry: I_x(a, b) + I_{1-x}(b, a) = 1
        for a, b, x in [(0.5, 2.5, 0.3), (20.0, 50.0, 0.28), (200.0, 200.0, 0.48)]:
            self.assertAlmostEqual(cs.betainc(a, b, x) + cs.betainc(b, a, 1.0 - x), 1.0, delta=1e-14)
        # Midpoint symmetry: I_{0.5}(a, a) = 0.5
        for a in (0.1, 1.0, 10.0, 200.0):
            self.assertAlmostEqual(cs.betainc(a, a, 0.5), 0.5, delta=1e-14)

    def test_checked_status_and_extended_domains(self):
        # Extended hyp1f1 domains: M(1, 2, z) = (exp(z) - 1) / z for z > 0 and z < -30
        for z in (1.0, 50.0, 200.0):
            v, st = cs.hyp1f1(1.0, 2.0, z, mode="fast", return_status=True)
            self.assertEqual(st, cs.STATUS_OK)
            ref = math.expm1(z) / z
            self.assertAlmostEqual(v, ref, delta=abs(ref) * 1e-14)
        for z in (-50.0, -200.0, -600.0):
            v, st = cs.hyp1f1(1.0, 2.0, z, mode="fast", return_status=True)
            self.assertEqual(st, cs.STATUS_OK)
            ref = -1.0 / z
            self.assertAlmostEqual(v, ref, delta=abs(ref) * 1e-14)
        # NaN input -> STATUS_NAN_INPUT
        v, st = cs.hyp1f1(float("nan"), 2.0, -1.0, return_status=True)
        self.assertTrue(math.isnan(v))
        self.assertEqual(st, cs.STATUS_NAN_INPUT)
        # Unsupported domain -> STATUS_DOMAIN_UNSUPPORTED
        v, st = cs.jv(1.7976931348623157e308, 1.7976931348623157e308, return_status=True)
        self.assertTrue(math.isnan(v))
        self.assertEqual(st, cs.STATUS_DOMAIN_UNSUPPORTED)
        v, st = cs.betainc(5e-324, 5e-324, 5e-324, return_status=True)
        self.assertTrue(math.isnan(v))
        self.assertEqual(st, cs.STATUS_DOMAIN_UNSUPPORTED)
        # Vectorized return_status
        vals, sts = cs.gammaincc(np.array([1.0, -1.0, float("nan")]), np.array([1.0, 1.0, 1.0]), return_status=True)
        self.assertEqual(sts.tolist(), [cs.STATUS_OK, cs.STATUS_DOMAIN_UNSUPPORTED, cs.STATUS_NAN_INPUT])
        self.assertAlmostEqual(vals[0], math.exp(-1.0), delta=1e-14)

    def test_v2_gammainc_and_monotone_inverses(self):
        # Direct lower-tail gammainc P(1, x) = 1 - exp(-x) = -expm1(-x)
        for x in (1e-12, 1e-6, 0.5, 5.0, 25.0):
            ref = -math.expm1(-x)
            got = cs.gammainc(1.0, x)
            self.assertAlmostEqual(got, ref, delta=max(1e-15, abs(ref) * 1e-13))

        # Live scipy#26531 & boost#1511 repros (where SciPy 1.18.1 returns NaN or wrong values!)
        self.assertAlmostEqual(cs.betaincinv(0.5, 2.0, 1e-9), 4.444444444444444e-19, delta=1e-32)
        self.assertAlmostEqual(cs.betaincinv(0.5, 3.0, 1e-16), 2.844444444444444e-33, delta=1e-46)
        self.assertAlmostEqual(cs.betaincinv(5.0, 2.0, 1e-200), 6.988271187715792e-41, delta=1e-53)
        self.assertAlmostEqual(cs.betaincinv(2.0, 1e6, 1e-300), 1.4142128552668441e-156, delta=1e-168)
        self.assertAlmostEqual(cs.betaincinv(1000.0, 1e9, 0.025), 9.389721085563963e-7, delta=1e-19)

        # Consecutive-float monotonicity around Beta(5, 5) p=0.5 (SciPy 1.18.1 has 218/2001 violations!)
        u0 = np.float64(0.5).view(np.int64)
        ps = (u0 + np.arange(-1000, 1001, dtype=np.int64)).view(np.float64)
        xs = cs.betaincinv(5.0, 5.0, ps)
        self.assertEqual(int(np.sum(np.diff(xs) < 0)), 0)

        # Round-trip & checked status on inverses
        for p in (1e-12, 1e-6, 0.25, 0.5, 0.999999):
            x = cs.gammaincinv(10.0, p)
            self.assertAlmostEqual(cs.gammainc(10.0, x), p, delta=p * 1e-12)
            xq = cs.gammainccinv(10.0, p)
            self.assertAlmostEqual(cs.gammaincc(10.0, xq), p, delta=p * 1e-12)
        v, st = cs.betaincinv(2.0, 3.0, 1.5, return_status=True)
        self.assertTrue(math.isnan(v))
        self.assertEqual(st, cs.STATUS_DOMAIN_UNSUPPORTED)

        # Extreme-asymmetry betainc (TOMS 708 bgrat, a <= 100 and b > 3500 or vice versa)
        b_asym1 = cs.betainc(3.0719, 9.1637e11, 3.372406527773123e-12)
        self.assertAlmostEqual(b_asym1, 5.799875144387829e-01, delta=1e-13)
        b_asym2 = cs.betainc(5018337.767149, 1.778e-6, 1.0 - 1e-12)
        self.assertAlmostEqual(b_asym2, 2.066943614698767e-05, delta=1e-17)
        b_asym3 = cs.betainc(138021893.806728, 7.155e-5, 1.0 - 1e-12)
        self.assertAlmostEqual(b_asym3, 5.944825407339475e-04, delta=1e-16)

    def test_v21_zero_anchored_bessel_j0_j1_y0_y1(self):
        # Exact parity & special IEEE-754 values + checked status codes
        self.assertEqual(cs.j0(0.0), 1.0)
        self.assertEqual(cs.j0(-0.0), 1.0)
        self.assertEqual(cs.j0(3.5), cs.j0(-3.5))
        self.assertEqual(cs.j1(0.0), 0.0)
        self.assertEqual(math.copysign(1.0, cs.j1(-0.0)), -1.0)
        self.assertEqual(cs.j1(-3.5), -cs.j1(3.5))
        self.assertEqual(cs.j0(float("inf")), 0.0)
        self.assertEqual(cs.j1(float("inf")), 0.0)
        self.assertEqual(cs.y0(float("inf")), 0.0)
        self.assertEqual(cs.y1(float("inf")), 0.0)

        v, st = cs.y0(0.0, return_status=True)
        self.assertEqual(v, float("-inf"))
        self.assertEqual(st, cs.STATUS_OVERFLOW)
        v, st = cs.y1(0.0, return_status=True)
        self.assertEqual(v, float("-inf"))
        self.assertEqual(st, cs.STATUS_OVERFLOW)
        v, st = cs.y0(-1.0, return_status=True)
        self.assertTrue(math.isnan(v))
        self.assertEqual(st, cs.STATUS_DOMAIN_UNSUPPORTED)
        v, st = cs.y1(-1.0, return_status=True)
        self.assertTrue(math.isnan(v))
        self.assertEqual(st, cs.STATUS_DOMAIN_UNSUPPORTED)
        for fn in (cs.j0, cs.j1, cs.y0, cs.y1):
            vn, stn = fn(float("nan"), return_status=True)
            self.assertTrue(math.isnan(vn))
            self.assertEqual(stn, cs.STATUS_NAN_INPUT)

        # Near-zero accuracy check (where glibc & SciPy lose 14-17 orders of magnitude!)
        # Independent 265-bit mpmath ground truth at exact IEEE-754 floats closest to first zeros:
        near_zero_refs = [
            (cs.j0, 2.4048255576957728, -6.10876525973673e-17),
            (cs.j1, 3.8317059702075125, -6.149807356994906e-17),
            (cs.y0, 0.8935769662791675, -2.3389279284062102e-17),
            (cs.y1, 2.1971413260310170, 2.513306678922122e-17),
        ]
        for fn, x, exact in near_zero_refs:
            got = fn(x)
            self.assertAlmostEqual(got, exact, delta=abs(exact) * 2e-15)

        # Wronskian identity: J_1(x)*Y_0(x) - J_0(x)*Y_1(x) = 2 / (pi * x)
        xs = np.array([1e-6, 0.25, 0.8935769662791675, 2.4048255576957728, 15.0, 63.5, 250.0])
        wronsk = cs.j1(xs) * cs.y0(xs) - cs.j0(xs) * cs.y1(xs)
        expected = 2.0 / (math.pi * xs)
        rel_err = np.max(np.abs(wronsk - expected) / expected)
        self.assertLess(rel_err, 5e-15)

        # Vectorized return_status
        vals, sts = cs.y0(np.array([1.0, 0.0, -2.0, float("nan")]), return_status=True)
        self.assertEqual(
            sts.tolist(),
            [cs.STATUS_OK, cs.STATUS_OVERFLOW, cs.STATUS_DOMAIN_UNSUPPORTED, cs.STATUS_NAN_INPUT],
        )
        self.assertAlmostEqual(vals[0], 0.08825696421567696, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
