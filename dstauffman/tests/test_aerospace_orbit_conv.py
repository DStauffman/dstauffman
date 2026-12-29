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

    def test_after_apoapsis(self) -> None:
        # orbits are symmetric
        nu = space.anomaly_eccentric_2_true(2 * np.pi - self.E2, self.e2)
        self.assertAlmostEqual(nu, 2 * np.pi - self.exp2, 14)  # type: ignore[misc]
        out = space.anomaly_eccentric_2_true(np.array([self.E2, 2 * np.pi - self.E2]), self.e2)
        np.testing.assert_allclose(out, [self.exp2, 2 * np.pi - self.exp2], rtol=0.0, atol=1e-14)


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

    def test_before_periapsis(self) -> None:
        nu = space.anomaly_hyperbolic_2_true(self.F[0], self.e)
        # independent equation: cos(nu) = (e - cosh(F)) / (e*cosh(F) - 1)
        exp = 2 * np.pi - np.arccos((self.e - np.cosh(0.75)) / (self.e * np.cosh(0.75) - 1.0))
        self.assertAlmostEqual(nu, exp, 14)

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

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_solution(self) -> None:
        # check that Kepler's equation is satisfied, including for very eccentric orbits
        M = np.linspace(0.01, 6.27, 50)
        for e in (0.0, 0.1, 0.9, 0.999):
            with self.subTest(e=e):
                E = space.anomaly_mean_2_eccentric(M, e)
                np.testing.assert_allclose(E - e * np.sin(E), M, rtol=0.0, atol=1e-10)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_out_of_range(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            E = space.anomaly_mean_2_eccentric(self.M2 + 2 * np.pi, self.e2)
        mock_logger.log.assert_called_once_with(LogLevel.L6, "The mean anomaly was outside the range of 0 to 2*pi")
        self.assertAlmostEqual(E, self.exp2, 12)  # type: ignore[misc]

    def test_invalid_eccentricity(self) -> None:
        with self.assertRaises(ValueError):
            space.anomaly_mean_2_eccentric(self.M2, 1.0)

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
@unittest.skipIf(not HAVE_NUMPY or not HAVE_SCIPY, "Skipping due to missing numpy/scipy dependency.")
class Test_aerospace_anomaly_mean_2_true(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_mean_2_true function with the following cases:
        Nominal
        Apsides
        Vectorized (x3)
        Out of range
        Invalid eccentricity
    """

    def setUp(self) -> None:
        self.e = 0.6
        E = np.array([0.0, 0.4, 2.5, 4.0, 6.0])
        # Kepler's equation, and the half angle formula: tan(nu/2) = sqrt((1+e)/(1-e)) * tan(E/2)
        self.M = E - self.e * np.sin(E)
        self.nu = np.mod(2.0 * np.arctan(np.sqrt((1.0 + self.e) / (1.0 - self.e)) * np.tan(E / 2.0)), 2.0 * np.pi)

    def test_nominal(self) -> None:
        for M, exp in zip(self.M, self.nu):
            with self.subTest(M=M):
                self.assertAlmostEqual(space.anomaly_mean_2_true(M, self.e), exp, 12)

    def test_apsides(self) -> None:
        self.assertAlmostEqual(space.anomaly_mean_2_true(0.0, 0.3), 0.0, 12)  # type: ignore[misc]
        self.assertAlmostEqual(space.anomaly_mean_2_true(np.pi, 0.3), np.pi, 12)  # type: ignore[misc]

    def test_vectorized(self) -> None:
        nu = space.anomaly_mean_2_true(self.M, self.e)
        np.testing.assert_allclose(nu, self.nu, rtol=0.0, atol=1e-12)
        # for a circular orbit, all of the anomalies are the same
        nu = space.anomaly_mean_2_true(self.M[3], np.array([0.0, self.e]))
        np.testing.assert_allclose(nu, [self.M[3], self.nu[3]], rtol=0.0, atol=1e-12)
        nu = space.anomaly_mean_2_true(self.M[2:4], np.array([0.0, self.e]))
        np.testing.assert_allclose(nu, [self.M[2], self.nu[3]], rtol=0.0, atol=1e-12)

    def test_out_of_range(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            nu = space.anomaly_mean_2_true(self.M - 2.0 * np.pi, self.e)
        mock_logger.log.assert_called_once_with(LogLevel.L6, "The mean anomaly was outside the range of 0 to 2*pi")
        np.testing.assert_allclose(nu, self.nu, rtol=0.0, atol=1e-12)

    def test_invalid_eccentricity(self) -> None:
        for e in (1.0, 1.5):
            with self.subTest(e=e), self.assertRaises(ValueError):
                space.anomaly_mean_2_true(0.5, e)


# %% aerospace.anomaly_true_2_eccentric
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_true_2_eccentric(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_true_2_eccentric function with the following cases:
        Nominal
        Apsides
        Vectorized (x3)
        Out of range
        Invalid eccentricity
    """

    def setUp(self) -> None:
        self.e = 0.6
        self.nu = np.array([0.0, 0.4, 2.5, 4.0, 6.0])
        # half angle formula: tan(E/2) = sqrt((1-e)/(1+e)) * tan(nu/2)
        self.exp = np.mod(2.0 * np.arctan(np.sqrt((1.0 - self.e) / (1.0 + self.e)) * np.tan(self.nu / 2.0)), 2.0 * np.pi)

    def test_nominal(self) -> None:
        for nu, exp in zip(self.nu, self.exp):
            with self.subTest(nu=nu):
                self.assertAlmostEqual(space.anomaly_true_2_eccentric(nu, self.e), exp, 13)

    def test_apsides(self) -> None:
        self.assertEqual(space.anomaly_true_2_eccentric(0.0, 0.3), 0.0)
        self.assertAlmostEqual(space.anomaly_true_2_eccentric(np.pi, 0.3), np.pi, 14)  # type: ignore[misc]

    def test_vectorized(self) -> None:
        out = space.anomaly_true_2_eccentric(self.nu, self.e)
        np.testing.assert_allclose(out, self.exp, rtol=0.0, atol=1e-13)
        # for a circular orbit, all of the anomalies are the same
        out = space.anomaly_true_2_eccentric(self.nu[3], np.array([0.0, self.e]))
        np.testing.assert_allclose(out, [self.nu[3], self.exp[3]], rtol=0.0, atol=1e-13)
        out = space.anomaly_true_2_eccentric(self.nu[2:4], np.array([0.0, self.e]))
        np.testing.assert_allclose(out, [self.nu[2], self.exp[3]], rtol=0.0, atol=1e-13)

    def test_out_of_range(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            out = space.anomaly_true_2_eccentric(self.nu - 2.0 * np.pi, self.e)
        mock_logger.log.assert_called_once_with(LogLevel.L6, "The true anomaly was outside the range of 0 to 2*pi")
        np.testing.assert_allclose(out, self.exp, rtol=0.0, atol=1e-13)

    def test_invalid_eccentricity(self) -> None:
        for e in (1.0, 1.5):
            with self.subTest(e=e), self.assertRaises(ValueError):
                space.anomaly_true_2_eccentric(0.5, e)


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
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_anomaly_true_2_mean(unittest.TestCase):
    r"""
    Tests the aerospace.anomaly_true_2_mean function with the following cases:
        Nominal
        Apsides
        Vectorized (x3)
        Out of range
        Invalid eccentricity
    """

    def setUp(self) -> None:
        self.e = 0.6
        self.nu = np.array([0.0, 0.4, 2.5, 4.0, 6.0])
        # half angle formula: tan(E/2) = sqrt((1-e)/(1+e)) * tan(nu/2)
        E = np.mod(2.0 * np.arctan(np.sqrt((1.0 - self.e) / (1.0 + self.e)) * np.tan(self.nu / 2.0)), 2.0 * np.pi)
        self.exp = E - self.e * np.sin(E)

    def test_nominal(self) -> None:
        for nu, exp in zip(self.nu, self.exp):
            with self.subTest(nu=nu):
                self.assertAlmostEqual(space.anomaly_true_2_mean(nu, self.e), exp, 13)

    def test_apsides(self) -> None:
        self.assertEqual(space.anomaly_true_2_mean(0.0, 0.3), 0.0)
        self.assertAlmostEqual(space.anomaly_true_2_mean(np.pi, 0.3), np.pi, 14)  # type: ignore[misc]

    def test_vectorized(self) -> None:
        out = space.anomaly_true_2_mean(self.nu, self.e)
        np.testing.assert_allclose(out, self.exp, rtol=0.0, atol=1e-13)
        # for a circular orbit, all of the anomalies are the same
        out = space.anomaly_true_2_mean(self.nu[3], np.array([0.0, self.e]))
        np.testing.assert_allclose(out, [self.nu[3], self.exp[3]], rtol=0.0, atol=1e-13)
        out = space.anomaly_true_2_mean(self.nu[2:4], np.array([0.0, self.e]))
        np.testing.assert_allclose(out, [self.nu[2], self.exp[3]], rtol=0.0, atol=1e-13)

    def test_out_of_range(self) -> None:
        with patch("dstauffman.aerospace.orbit_conv.logger") as mock_logger:
            out = space.anomaly_true_2_mean(self.nu - 2.0 * np.pi, self.e)
        mock_logger.log.assert_called_once_with(LogLevel.L6, "The true anomaly was outside the range of 0 to 2*pi")
        np.testing.assert_allclose(out, self.exp, rtol=0.0, atol=1e-13)

    def test_invalid_eccentricity(self) -> None:
        for e in (1.0, 1.5):
            with self.subTest(e=e), self.assertRaises(ValueError):
                space.anomaly_true_2_mean(0.5, e)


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

    def test_not_positive(self) -> None:
        for n in (0.0, -1.0):
            with self.subTest(n=n), self.assertRaises(ValueError):
                space.mean_motion_2_semimajor(n, 1.0)


# %% aerospace.period_2_semimajor
class Test_aerospace_period_2_semimajor(unittest.TestCase):
    r"""
    Tests the aerospace.period_2_semimajor function with the following cases:
        Nominal
        Geostationary
        Vectorized (x3)
        Not positive
    """

    def test_nominal(self) -> None:
        # by hand, using a = 4 and mu = 1, thus n = 1/8 and the period is 16*pi
        self.assertAlmostEqual(space.period_2_semimajor(16.0 * space.PI, 1.0), 4.0, 13)  # type: ignore[misc]

    def test_geostationary(self) -> None:
        # published values are a period of 86164.0905 seconds and a semi-major axis of 42164.17 km
        out = space.period_2_semimajor(86164.0905, 3.986004418e14)
        self.assertAlmostEqual(out, 42164.17e3, delta=10.0)

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_vectorized(self) -> None:
        inp = np.array([16.0 * space.PI, 2.0 * space.PI])
        mu = np.array([1.0, 4.0])
        np.testing.assert_allclose(space.period_2_semimajor(inp, 1.0), [4.0, 1.0], rtol=1e-14)
        np.testing.assert_allclose(space.period_2_semimajor(16.0 * space.PI, mu), [4.0, 4.0 * 4.0 ** (1 / 3)], rtol=1e-14)
        np.testing.assert_allclose(space.period_2_semimajor(inp, mu), [4.0, 4.0 ** (1 / 3)], rtol=1e-14)

    def test_not_positive(self) -> None:
        for value in (0.0, -1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                space.period_2_semimajor(value, 1.0)


# %% aerospace.semimajor_2_mean_motion
class Test_aerospace_semimajor_2_mean_motion(unittest.TestCase):
    r"""
    Tests the aerospace.semimajor_2_mean_motion function with the following cases:
        Nominal
        Geostationary
        Vectorized (x3)
        Not positive
    """

    def test_nominal(self) -> None:
        # by hand, using a = 4 and mu = 1, thus n = 1/8 and the period is 16*pi
        self.assertAlmostEqual(space.semimajor_2_mean_motion(4.0, 1.0), 0.125, 13)  # type: ignore[misc]

    def test_geostationary(self) -> None:
        # published values are a period of 86164.0905 seconds and a semi-major axis of 42164.17 km
        out = space.semimajor_2_mean_motion(42164.17e3, 3.986004418e14)
        self.assertAlmostEqual(out, 2.0 * space.PI / 86164.0905, delta=1e-10)

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_vectorized(self) -> None:
        inp = np.array([4.0, 1.0])
        mu = np.array([1.0, 4.0])
        np.testing.assert_allclose(space.semimajor_2_mean_motion(inp, 1.0), [0.125, 1.0], rtol=1e-14)
        np.testing.assert_allclose(space.semimajor_2_mean_motion(4.0, mu), [0.125, 0.25], rtol=1e-14)
        np.testing.assert_allclose(space.semimajor_2_mean_motion(inp, mu), [0.125, 2.0], rtol=1e-14)

    def test_not_positive(self) -> None:
        for value in (0.0, -1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                space.semimajor_2_mean_motion(value, 1.0)


# %% aerospace.semimajor_2_period
class Test_aerospace_semimajor_2_period(unittest.TestCase):
    r"""
    Tests the aerospace.semimajor_2_period function with the following cases:
        Nominal
        Geostationary
        Vectorized (x3)
        Not positive
    """

    def test_nominal(self) -> None:
        # by hand, using a = 4 and mu = 1, thus n = 1/8 and the period is 16*pi
        self.assertAlmostEqual(space.semimajor_2_period(4.0, 1.0), 16.0 * space.PI, 13)  # type: ignore[misc]

    def test_geostationary(self) -> None:
        # published values are a period of 86164.0905 seconds and a semi-major axis of 42164.17 km
        out = space.semimajor_2_period(42164.17e3, 3.986004418e14)
        self.assertAlmostEqual(out, 86164.0905, delta=0.05)

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_vectorized(self) -> None:
        inp = np.array([4.0, 1.0])
        mu = np.array([1.0, 4.0])
        np.testing.assert_allclose(space.semimajor_2_period(inp, 1.0), [16.0 * space.PI, 2.0 * space.PI], rtol=1e-14)
        np.testing.assert_allclose(space.semimajor_2_period(4.0, mu), [16.0 * space.PI, 8.0 * space.PI], rtol=1e-14)
        np.testing.assert_allclose(space.semimajor_2_period(inp, mu), [16.0 * space.PI, space.PI], rtol=1e-14)

    def test_not_positive(self) -> None:
        for value in (0.0, -1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                space.semimajor_2_period(value, 1.0)


# %% aerospace.sidereal_2_long
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_sidereal_2_long(unittest.TestCase):
    r"""
    Tests the aerospace.sidereal_2_long function with the following cases:
        Nominal
        Range
        Vectorized (x3)
    """

    def setUp(self) -> None:
        # Greenwich mean sidereal times from the 2023 Astronomical Almanac, page B16
        self.time_jd = np.array([2460126.5, 2460218.5, 2460264.5])
        gmst = space.hms_2_r(np.array([[18, 0, 3], [35, 37, 39], [10.4399, 53.5338, 15.0808]]))
        assert isinstance(gmst, np.ndarray)
        self.gmst = gmst

    def test_nominal(self) -> None:
        for time_jd, gmst in zip(self.time_jd, self.gmst):
            for lon in (-3.0, -0.5, 0.0, 1.0, 3.0):
                with self.subTest(time_jd=time_jd, lon=lon):
                    out = space.sidereal_2_long(np.mod(gmst + lon, 2.0 * np.pi), time_jd)
                    # this function uses a constant rate, thus it slowly drifts from the almanac
                    self.assertAlmostEqual(out, lon, delta=1e-5)

    def test_range(self) -> None:
        lon = space.sidereal_2_long(np.linspace(0.0, 2.0 * np.pi, 50), self.time_jd[0])
        self.assertTrue(np.all((lon > -np.pi) & (lon <= np.pi)))
        self.assertLess(np.min(lon), -3.0)
        self.assertGreater(np.max(lon), 3.0)

    def test_vectorized(self) -> None:
        lon = np.array([-2.0, 0.5, 2.0])
        np.testing.assert_allclose(space.sidereal_2_long(self.gmst + lon, self.time_jd), lon, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(space.sidereal_2_long(self.gmst[0] + lon, self.time_jd[0]), lon, rtol=0.0, atol=1e-5)
        out = space.sidereal_2_long(self.gmst[1], self.time_jd)
        self.assertEqual(out.shape, (3,))
        self.assertAlmostEqual(out[1], 0.0, delta=1e-5)


# %% aerospace.raan_2_mltan
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_raan_2_mltan(unittest.TestCase):
    r"""
    Tests the aerospace.raan_2_mltan function with the following cases:
        Equinox
        Solstice
        Descending
        Vectorized (x3)
    """

    def setUp(self) -> None:
        # the sun has a right ascension of 0 hours at the March equinox, and 6 hours at the June solstice
        self.equinox = 2451623.816  # 2000-03-20T07:35:00
        self.solstice = 2455368.978  # 2010-06-21T11:28:00
        self.tol = 1e-3

    def test_equinox(self) -> None:
        # the same direction as the sun is noon, and the opposite one is midnight
        self.assertAlmostEqual(space.raan_2_mltan(0.0, self.equinox), np.pi, delta=self.tol)
        # a node to the east of the sun comes later in the day, so this is 18 hours
        self.assertAlmostEqual(space.raan_2_mltan(np.pi / 2, self.equinox), 3 * np.pi / 2, delta=self.tol)
        self.assertAlmostEqual(space.raan_2_mltan(-np.pi / 2, self.equinox), np.pi / 2, delta=self.tol)

    def test_solstice(self) -> None:
        self.assertAlmostEqual(space.raan_2_mltan(np.pi / 2, self.solstice), np.pi, delta=self.tol)

    def test_descending(self) -> None:
        # the descending node is always 12 hours away from the ascending one
        mltdn = space.raan_2_mltan(np.pi / 2, self.equinox, return_descending=True)
        self.assertAlmostEqual(mltdn, np.pi / 2, delta=self.tol)

    def test_vectorized(self) -> None:
        raan = np.array([0.0, np.pi / 2])
        time_jd = np.array([self.equinox, self.solstice])
        np.testing.assert_allclose(space.raan_2_mltan(raan, time_jd), np.pi, atol=self.tol)
        np.testing.assert_allclose(space.raan_2_mltan(raan, self.equinox), [np.pi, 3 * np.pi / 2], atol=self.tol)
        np.testing.assert_allclose(space.raan_2_mltan(np.pi / 2, time_jd), [3 * np.pi / 2, np.pi], atol=self.tol)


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
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_quat_eci_2_ecf_approx(unittest.TestCase):
    r"""
    Tests the aerospace.quat_eci_2_ecf_approx function with the following cases:
        Nominal
        Compared to the full transformation
        Vectorized
    """

    def test_nominal(self) -> None:
        # Greenwich mean sidereal time from the 2023 Astronomical Almanac, page B16
        gmst = space.hms_2_r(np.array([18, 35, 10.4399]))
        quat = space.quat_eci_2_ecf_approx(2460126.5)
        exp = np.array([[np.cos(gmst), np.sin(gmst), 0.0], [-np.sin(gmst), np.cos(gmst), 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(space.quat_to_dcm(quat), exp, rtol=0.0, atol=1e-8)

    def test_compared_to_full(self) -> None:
        # ignoring precession is off by about 50 arcseconds per year, but should be close near J2000
        time_jd = space.JULIAN["jd_2000_01_01"]
        angle, _ = space.quat_angle_diff(space.quat_eci_2_ecf(time_jd), space.quat_eci_2_ecf_approx(time_jd))
        self.assertLess(angle, 1e-4)

    def test_vectorized(self) -> None:
        time_jd = np.array([2451545.0, 2460126.5])
        quat = space.quat_eci_2_ecf_approx(time_jd)
        self.assertEqual(quat.shape, (4, 2))
        for i in range(2):
            np.testing.assert_allclose(quat[:, i], space.quat_eci_2_ecf_approx(time_jd[i]), rtol=0.0, atol=1e-14)


# %% aerospace.quat_eci_2_ecf
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_quat_eci_2_ecf(unittest.TestCase):
    r"""
    Tests the aerospace.quat_eci_2_ecf function with the following cases:
        Nominal
        Pole
        Without nutation
        Vectorized
    """

    def setUp(self) -> None:
        self.tol = 5e-6  # [rad] the nutation model is only good to about one arcsecond

    def test_nominal(self) -> None:
        # from the test of iauC2t06a in the IAU SOFA library, which also has a tiny amount (< 2e-6) of polar motion
        # fmt: off
        exp = np.array([
            [-0.1810332128305897, 0.9834769806938592, 0.6555550962998437e-4],
            [-0.9834768134136215, -0.1810332203649131, 0.5749800844905594e-3],
            [0.5773474024748546e-3, 0.3961816829632691e-4, 0.9999998325501748],
        ])
        # fmt: on
        dcm = space.quat_to_dcm(space.quat_eci_2_ecf(2453736.5))
        np.testing.assert_allclose(dcm, exp, rtol=0.0, atol=self.tol)

    def test_pole(self) -> None:
        # last row of the bias-precession-nutation matrix, from the test of iauPnm06a in the IAU SOFA library
        exp = np.array([-0.3639337469629465e-3, -0.4163377605910664e-4, 0.9999999329094260])
        dcm = space.quat_to_dcm(space.quat_eci_2_ecf(2450124.4999))
        np.testing.assert_allclose(dcm[2, :], exp, rtol=0.0, atol=self.tol)

    def test_ignore_nutation(self) -> None:
        # nutation is up to about 17 arcseconds in longitude, and thus 20 in total
        for time_jd in (2450124.4999, 2453736.5):
            with self.subTest(time_jd=time_jd):
                quat1 = space.quat_eci_2_ecf(time_jd)
                quat2 = space.quat_eci_2_ecf(time_jd, ignore_nutation=True)
                angle, _ = space.quat_angle_diff(quat1, quat2)
                self.assertGreater(angle, 1e-6)
                self.assertLess(angle, 1e-4)

    def test_vectorized(self) -> None:
        time_jd = np.array([2450124.4999, 2453736.5])
        quat = space.quat_eci_2_ecf(time_jd)
        self.assertEqual(quat.shape, (4, 2))
        for i in range(2):
            np.testing.assert_allclose(quat[:, i], space.quat_eci_2_ecf(time_jd[i]), rtol=0.0, atol=1e-14)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
