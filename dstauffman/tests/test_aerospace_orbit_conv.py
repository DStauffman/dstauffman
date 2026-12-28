r"""
Test file for the `orbit_conv` module of the "dstauffman.aerospace" library.

Notes
-----
#.  Written by David C. Stauffer in July 2021.

"""

# %% Imports
import unittest
from unittest.mock import patch

from slog import LogLevel

from dstauffman import HAVE_NUMPY, HAVE_SCIPY
import dstauffman.aerospace as space

if HAVE_NUMPY:
    import numpy as np


# %% aerospace.orbit_conv._any
class Test_aerospace_orbit_conv__any(unittest.TestCase):
    r"""
    Tests the aerospace.orbit_conv._any function with the following cases:
        Bool
        Int
        Float
        ndarray
        list of bools
    """

    def test_bool(self) -> None:
        self.assertTrue(space.orbit_conv._any(True))
        self.assertFalse(space.orbit_conv._any(False))

    def test_int(self) -> None:
        self.assertTrue(space.orbit_conv._any(2))
        self.assertFalse(space.orbit_conv._any(0))

    def test_float(self) -> None:
        self.assertTrue(space.orbit_conv._any(1.5))
        self.assertFalse(space.orbit_conv._any(0.0))

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_ndarray(self) -> None:
        self.assertTrue(space.orbit_conv._any(np.array([True, False, True], dtype=bool)))
        self.assertFalse(space.orbit_conv._any(np.array([False, False, False], dtype=bool)))

    def test_nubs(self) -> None:
        self.assertTrue(space.orbit_conv._any([True, False, True]))
        self.assertFalse(space.orbit_conv._any([False, False, False]))


# %% aerospace.anomaly_eccentric_2_mean
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_eccentric_2_mean(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_eccentric_2_mean function with the following cases:
        Nominal
        Vectorized (x3)
    """

    def setUp(self) -> None:
        self.E1 = 0.0
        self.E2 = np.pi / 4
        self.e1 = 0.0
        self.e2 = 0.5
        self.exp1 = 0.0
        self.exp2 = 0.4318447728041745  # TODO: come up with independently

    def test_nominal(self) -> None:
        M = space.anomaly_eccentric_2_mean(self.E2, self.e2)
        self.assertAlmostEqual(M, self.exp2, 14)  # type: ignore[misc]

    def test_vector1(self) -> None:
        E = np.array([self.E1, self.E2])
        e = self.e2
        M = space.anomaly_eccentric_2_mean(E, e)
        assert isinstance(M, np.ndarray)
        self.assertEqual(M.shape, (2,))
        self.assertAlmostEqual(M[1], self.exp2, 14)

    def test_vector2(self) -> None:
        E = self.E2
        e = np.array([self.e1, self.e2])
        M = space.anomaly_eccentric_2_mean(E, e)
        assert isinstance(M, np.ndarray)
        self.assertEqual(M.shape, (2,))
        self.assertAlmostEqual(M[1], self.exp2, 14)

    def test_vector3(self) -> None:
        E = np.array([self.E1, self.E2])
        e = np.array([self.e1, self.e2])
        M = space.anomaly_eccentric_2_mean(E, e)
        assert isinstance(M, np.ndarray)
        self.assertEqual(M.shape, (2,))
        self.assertEqual(M[0], self.exp1)
        self.assertAlmostEqual(M[1], self.exp2, 14)

    def test_hyperbolic(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_eccentric_2_mean(self.E2, 1.1)

    def test_range_loop(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            M = space.anomaly_eccentric_2_mean(self.E2 + 2 * np.pi, self.e2)
        mock_logger.log.assert_called_with(LogLevel.L6, "The eccentric anomaly was outside the range of 0 to 2*pi")
        self.assertAlmostEqual(M, self.exp2, 14)  # type: ignore[misc]


# %% aerospace.anomaly_eccentric_2_true
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_eccentric_2_true(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_eccentric_2_true function with the following cases:
        Nominal
        Vectorized (x3)
    """

    def setUp(self) -> None:
        self.E1 = 0.0
        self.E2 = np.pi / 4
        self.e1 = 0.0
        self.e2 = 0.5
        self.exp1 = 0.0
        self.exp2 = 1.2446686345053115  # TODO: come up with independently

    def test_nominal(self) -> None:
        nu = space.anomaly_eccentric_2_true(self.E2, self.e2)
        self.assertAlmostEqual(nu, self.exp2, 14)  # type: ignore[misc]

    def test_vector1(self) -> None:
        E = np.array([self.E1, self.E2])
        e = self.e2
        nu = space.anomaly_eccentric_2_true(E, e)
        assert isinstance(nu, np.ndarray)
        self.assertEqual(nu.shape, (2,))
        self.assertAlmostEqual(nu[1], self.exp2, 14)

    def test_vector2(self) -> None:
        E = self.E2
        e = np.array([self.e1, self.e2])
        nu = space.anomaly_eccentric_2_true(E, e)
        assert isinstance(nu, np.ndarray)
        self.assertEqual(nu.shape, (2,))
        self.assertAlmostEqual(nu[1], self.exp2, 14)

    def test_vector3(self) -> None:
        E = np.array([self.E1, self.E2])
        e = np.array([self.e1, self.e2])
        nu = space.anomaly_eccentric_2_true(E, e)
        assert isinstance(nu, np.ndarray)
        self.assertEqual(nu.shape, (2,))
        self.assertEqual(nu[0], self.exp1)
        self.assertAlmostEqual(nu[1], self.exp2, 14)

    def test_hyperbolic(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_eccentric_2_true(self.E2, 1.1)

    def test_range_loop(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            nu = space.anomaly_eccentric_2_true(self.E2 + 2 * np.pi, self.e2)
        mock_logger.log.assert_called_with(LogLevel.L6, "The eccentric anomaly was outside the range of 0 to 2*pi")
        self.assertAlmostEqual(nu, self.exp2, 14)  # type: ignore[misc]


# %% aerospace.anomaly_hyperbolic_2_mean
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_hyperbolic_2_mean(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_hyperbolic_2_mean function with the following cases:
        Nominal
        Vectorized
        Invalid eccentricity
    """

    def setUp(self) -> None:
        self.F = np.array([-0.75, 0.0, 0.75])
        self.e = 1.5

    def test_nominal(self) -> None:
        F = self.F[-1]
        M = space.anomaly_hyperbolic_2_mean(F, self.e)
        self.assertAlmostEqual(M, self.e * np.sinh(F) - F, 14)

    def test_vectorized(self) -> None:
        M = space.anomaly_hyperbolic_2_mean(self.F, self.e)
        assert isinstance(M, np.ndarray)
        np.testing.assert_allclose(M, self.e * np.sinh(self.F) - self.F, rtol=0.0, atol=1e-14)

    def test_invalid_eccentricity(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_hyperbolic_2_mean(self.F, 0.9)


# %% aerospace.anomaly_hyperbolic_2_true
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_hyperbolic_2_true(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_hyperbolic_2_true function with the following cases:
        Nominal round-trip
        Vectorized round-trip
        Invalid eccentricity
    """

    def setUp(self) -> None:
        self.F = np.array([-0.75, 0.0, 0.75])
        self.e = 1.5

    def test_nominal_round_trip(self) -> None:
        F = self.F[-1]
        nu = space.anomaly_hyperbolic_2_true(F, self.e)
        F_out = space.anomaly_true_2_hyperbolic(nu, self.e)
        self.assertAlmostEqual(F_out, F, 14)

    def test_vectorized_round_trip(self) -> None:
        nu = space.anomaly_hyperbolic_2_true(self.F, self.e)
        assert isinstance(nu, np.ndarray)
        F_out = space.anomaly_true_2_hyperbolic(nu, self.e)
        assert isinstance(F_out, np.ndarray)
        np.testing.assert_allclose(F_out, self.F, rtol=0.0, atol=1e-14)

    def test_invalid_eccentricity(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_hyperbolic_2_true(self.F, 0.9)


# %% aerospace.anomaly_mean_2_eccentric
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_mean_2_eccentric(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_mean_2_eccentric function with the following cases:
        Nominal
        Vectorized (x3)
    """

    def setUp(self) -> None:
        self.M1 = 0.0
        self.M2 = np.pi / 4
        self.e1 = 0.0
        self.e2 = 0.5
        self.exp1 = 0.0
        self.exp2 = 1.2617030552531017  # TODO: come up with independently

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_nominal(self) -> None:
        E = space.anomaly_mean_2_eccentric(self.M2, self.e2)
        self.assertEqual(E, self.exp2)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_vector1(self) -> None:
        M = np.array([self.M1, self.M2])
        e = self.e2
        E = space.anomaly_mean_2_eccentric(M, e)
        assert isinstance(E, np.ndarray)
        self.assertEqual(E.shape, (2,))
        self.assertEqual(E[1], self.exp2)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_vector2(self) -> None:
        M = self.M2
        e = np.array([self.e1, self.e2])
        E = space.anomaly_mean_2_eccentric(M, e)
        assert isinstance(E, np.ndarray)
        self.assertEqual(E.shape, (2,))
        self.assertEqual(E[1], self.exp2)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_vector3(self) -> None:
        M = np.array([self.M1, self.M2])
        e = np.array([self.e1, self.e2])
        E = space.anomaly_mean_2_eccentric(M, e)
        assert isinstance(E, np.ndarray)
        self.assertEqual(E.shape, (2,))
        self.assertEqual(E[0], self.exp1)
        self.assertEqual(E[1], self.exp2)

    def test_missing_scipy(self) -> None:
        with self.assertRaises(RuntimeError), patch("dstauffman.aerospace.orbit_conv.HAVE_SCIPY", False):
            space.anomaly_mean_2_eccentric(self.M2, self.e2)


# %% aerospace.anomaly_mean_2_hyperbolic
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_mean_2_hyperbolic(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_mean_2_hyperbolic function with the following cases:
        Nominal
        Round trip (before periapsis, and with large values)
        Nearly parabolic
        Vectorized
        Periapsis
        Invalid eccentricity
    """

    def test_nominal(self) -> None:
        F = space.anomaly_mean_2_hyperbolic(1.5 * np.sinh(0.75) - 0.75, 1.5)
        self.assertEqual(np.ndim(F), 0)
        self.assertAlmostEqual(F, 0.75, 14)

    def test_round_trip(self) -> None:
        F = np.hstack([-np.logspace(2, -3, 100), 0.0, np.logspace(-3, 2, 100)])
        for e in (1.01, 1.5, 3.0, 50.0):
            with self.subTest(e=e):
                M = e * np.sinh(F) - F
                np.testing.assert_allclose(space.anomaly_mean_2_hyperbolic(M, e), F, rtol=1e-10, atol=1e-13)

    def test_nearly_parabolic(self) -> None:
        # F is poorly defined by M here, so check that the equation is satisfied instead
        M = np.array([-1e3, -1.0, -1e-6, 0.0, 1e-6, 1.0, 1e3])
        for e in (1.0, 1.0 + 1e-9):
            with self.subTest(e=e):
                F = space.anomaly_mean_2_hyperbolic(M, e)
                np.testing.assert_allclose(e * np.sinh(F) - F, M, rtol=1e-12, atol=1e-15)

    def test_vectorized(self) -> None:
        exp = np.array([-0.75, 4.0])
        e = np.array([1.5, 2.5])
        M = e * np.sinh(exp) - exp
        np.testing.assert_allclose(space.anomaly_mean_2_hyperbolic(M, e), exp, rtol=1e-13)
        F = space.anomaly_mean_2_hyperbolic(M[0], e)
        self.assertEqual(F.shape, (2,))
        self.assertAlmostEqual(F[0], exp[0], 13)
        F = space.anomaly_mean_2_hyperbolic(M, e[1])
        self.assertEqual(F.shape, (2,))
        self.assertAlmostEqual(F[1], exp[1], 13)

    def test_periapsis(self) -> None:
        self.assertEqual(space.anomaly_mean_2_hyperbolic(0.0, 1.5), 0.0)

    def test_invalid_eccentricity(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_mean_2_hyperbolic(0.5, 0.9)


# %% aerospace.anomaly_mean_2_true
class Test_aerospace_anomaly_mean_2_true(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_mean_2_true function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.anomaly_true_2_eccentric
class Test_aerospace_anomaly_true_2_eccentric(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_true_2_eccentric function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.anomaly_true_2_hyperbolic
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_true_2_hyperbolic(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_true_2_hyperbolic function with the following cases:
        Nominal
        Vectorized
        Out of range
        Invalid eccentricity
    """

    def setUp(self) -> None:
        self.e = 1.5
        self.nu = np.array([-1.5, -0.25, 0.0, 0.25, 1.5])
        # independent equation: tan(nu/2) = sqrt((e+1)/(e-1)) * tanh(F/2)
        self.exp = 2.0 * np.arctanh(np.sqrt((self.e - 1.0) / (self.e + 1.0)) * np.tan(self.nu / 2.0))

    def test_nominal(self) -> None:
        F = space.anomaly_true_2_hyperbolic(self.nu[-1], self.e)
        self.assertAlmostEqual(F, self.exp[-1], 13)

    def test_vectorized(self) -> None:
        F = space.anomaly_true_2_hyperbolic(np.mod(self.nu, 2.0 * np.pi), self.e)
        np.testing.assert_allclose(F, self.exp, rtol=0.0, atol=1e-13)

    def test_out_of_range(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            F = space.anomaly_true_2_hyperbolic(self.nu, self.e)
        mock_logger.log.assert_called_once_with(LogLevel.L6, "The true anomaly was outside the range of 0 to 2*pi")
        np.testing.assert_allclose(F, self.exp, rtol=0.0, atol=1e-13)

    def test_invalid_eccentricity(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_true_2_hyperbolic(self.nu, 0.9)


# %% aerospace.anomaly_true_2_mean
class Test_aerospace_anomaly_true_2_mean(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_true_2_mean function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.mean_motion_2_semimajor
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_mean_motion_2_semimajor(unittest.TestCase):
    r"""
    Tests the aerospace.mean_motion_2_semimajor function with the following cases:
        Nominal
        Vectorized (x3)
    """

    def setUp(self) -> None:
        self.n1 = 1.0
        self.n2 = 7.2922e-5
        self.mu1 = 1.0
        self.mu2 = 3.986e14
        self.exp1 = 1.0
        self.exp2 = 4.216382970079457e7  # TODO: come up with independently

    def test_nominal(self) -> None:
        a = space.mean_motion_2_semimajor(self.n2, self.mu2)
        self.assertEqual(a, self.exp2)

    def test_vector1(self) -> None:
        n = np.array([self.n1, self.n2])
        mu = self.mu2
        a = space.mean_motion_2_semimajor(n, mu)
        assert isinstance(a, np.ndarray)
        self.assertEqual(a.shape, (2,))
        self.assertEqual(a[1], self.exp2)

    def test_vector2(self) -> None:
        n = self.n2
        mu = np.array([self.mu1, self.mu2])
        a = space.mean_motion_2_semimajor(n, mu)
        assert isinstance(a, np.ndarray)
        self.assertEqual(a.shape, (2,))
        self.assertEqual(a[1], self.exp2)

    def test_vector3(self) -> None:
        n = np.array([self.n1, self.n2])
        mu = np.array([self.mu1, self.mu2])
        a = space.mean_motion_2_semimajor(n, mu)
        assert isinstance(a, np.ndarray)
        self.assertEqual(a.shape, (2,))
        self.assertEqual(a[0], self.exp1)
        self.assertEqual(a[1], self.exp2)


# %% aerospace.period_2_semimajor
class Test_aerospace_period_2_semimajor(unittest.TestCase):
    r"""
    Tests the aerospace.period_2_semimajor function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.semimajor_2_mean_motion
class Test_aerospace_semimajor_2_mean_motion(unittest.TestCase):
    r"""
    Tests the aerospace.semimajor_2_mean_motion function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.semimajor_2_period
class Test_aerospace_semimajor_2_period(unittest.TestCase):
    r"""
    Tests the aerospace.semimajor_2_period function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.sidereal_2_long
class Test_aerospace_sidereal_2_long(unittest.TestCase):
    r"""
    Tests the aerospace.sidereal_2_long function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.raan_2_mltan
class Test_aerospace_raan_2_mltan(unittest.TestCase):
    r"""
    Tests the aerospace.raan_2_mltan function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.jd_2_sidereal
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_jd_2_sidereal(unittest.TestCase):
    r"""
    Tests the aerospace.jd_2_sidereal function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        time_jd = 2460126.5  # UT1
        lst = space.jd_2_sidereal(time_jd)
        exp_lst = space.hms_2_r(np.array([18, 35, 10.4399]))  # from 2023 Astronomical Almanac, page B16
        self.assertAlmostEqual(lst, exp_lst)  # type: ignore[misc]

    def test_vector(self) -> None:
        time_jd = np.array([2460218.5, 2460264.5])  # UT1
        lst = space.jd_2_sidereal(time_jd)
        exp_lst = space.hms_2_r(np.array([[0, 3], [37, 39], [53.5338, 15.0808]]))
        np.testing.assert_array_almost_equal(lst, exp_lst)


# %% aerospace.quat_eci_2_ecf_approx
class Test_aerospace_quat_eci_2_ecf_approx(unittest.TestCase):
    r"""
    Tests the aerospace.quat_eci_2_ecf_approx function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% aerospace.quat_eci_2_ecf
class Test_aerospace_quat_eci_2_ecf(unittest.TestCase):
    r"""
    Tests the aerospace.quat_eci_2_ecf function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
