r"""
Test file for the `orbit_support` module of the "dstauffman.aerospace" library.

Notes
-----
#.  Written by David C. Stauffer in August 2021.

"""

# %% Imports
import datetime as dt
import unittest

from dstauffman import convert_datetime_to_np, HAVE_NUMPY, issorted
import dstauffman.aerospace as space

if HAVE_NUMPY:
    import numpy as np
    from numpy import pi
else:
    from math import pi


# %% aerospace.orbit_support._cosd
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbit_support__cosd(unittest.TestCase):
    r"""
    Tests the aerospace.orbit_support._cosd function with the following cases:
        Nominal
        Vector
    """

    def test_nominal(self) -> None:
        self.assertAlmostEqual(space.orbit_support._cosd(60.0), 0.5, 14)  # type: ignore[misc]

    def test_vector(self) -> None:
        np.testing.assert_allclose(
            space.orbit_support._cosd(np.array([0.0, 90.0, 180.0, 270.0])), [1.0, 0.0, -1.0, 0.0], atol=1e-14
        )


# %% aerospace.orbit_support._sind
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbit_support__sind(unittest.TestCase):
    r"""
    Tests the aerospace.orbit_support._sind function with the following cases:
        Nominal
        Vector
    """

    def test_nominal(self) -> None:
        self.assertAlmostEqual(space.orbit_support._sind(30.0), 0.5, 14)  # type: ignore[misc]

    def test_vector(self) -> None:
        np.testing.assert_allclose(
            space.orbit_support._sind(np.array([0.0, 90.0, 180.0, 270.0])), [0.0, 1.0, 0.0, -1.0], atol=1e-14
        )


# %% aerospace.d_2_r
class Test_aerospace_d_2_r(unittest.TestCase):
    r"""
    Tests the aerospace.d_2_r function with the following cases:
        Single vector
        Multi-vector
    """

    def test_nominal(self) -> None:
        self.assertEqual(space.d_2_r(180.0), pi)

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_vector(self) -> None:
        np.testing.assert_array_almost_equal(
            space.d_2_r(np.array([0.0, 45.0, 90.0, 180.0])), np.array([0.0, pi / 4, pi / 2, pi]), 14
        )


# %% aerospace.r_2_d
class Test_aerospace_r_2_d(unittest.TestCase):
    r"""
    Tests the aerospace.r_2_d function with the following cases:
        Single vector
        Multi-vector
    """

    def test_nominal(self) -> None:
        self.assertEqual(space.r_2_d(pi), 180.0)

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_vector(self) -> None:
        np.testing.assert_array_almost_equal(
            space.r_2_d(np.array([0.0, pi / 4, pi / 2, pi])), np.array([0.0, 45.0, 90.0, 180.0]), 14
        )


# %% aerospace.norm
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_norm(unittest.TestCase):
    r"""
    Tests the aerospace.norm function with the following cases:
        Single vector
        Multi-vector
    """

    def test_nominal(self) -> None:
        mag = space.norm(np.array([3.0, 4.0]))
        self.assertEqual(mag, 5.0)

    def test_vectors(self) -> None:
        mag = space.norm(np.array([[3.0, 0.0], [4.0, 10.0]]))
        np.testing.assert_array_equal(mag, np.array([5.0, 10.0]))


# %% aerospace.dot
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_dot(unittest.TestCase):
    r"""
    Tests the aerospace.dot function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        x = space.dot(np.array([1, 3, 5]), np.array([2, 4, 6]))
        self.assertEqual(x, 1 * 2 + 3 * 4 + 5 * 6)


# %% aerospace.cross
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_cross(unittest.TestCase):
    r"""
    Tests the aerospace.cross function with the following cases:
        TBD
    """

    def test_nominal(self) -> None:
        x = space.cross(np.array([1, 0, 0]), np.array([0, 1, 0]))
        np.testing.assert_array_equal(x, np.array([0, 0, 1]))

    def test_vectors(self) -> None:
        v1 = np.array([[1, 0, 0], [1, 2, 3], [1, 1, 0]]).T
        v2 = np.array([[0, 1, 0], [1, 2, 3], [1, -1, 0]]).T
        exp = np.array([[0, 0, 1], [0, 0, 0], [0, 0, -2]]).T
        x = space.cross(v1, v2)
        np.testing.assert_array_equal(x, exp)


# %% aerospace.orbit_support._check_sizes
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbit_support__check_sizes(unittest.TestCase):
    r"""
    Tests the aerospace.orbit_support._check_sizes function with the following cases:
        Good sizes
        Bad vector
        Bad location
        Mismatched lengths
    """

    def test_good_sizes(self) -> None:
        for num_vec, num_loc in ((1, 1), (1, 3), (3, 1), (3, 3)):
            with self.subTest(num_vec=num_vec, num_loc=num_loc):
                space.orbit_support._check_sizes(np.zeros((3, num_vec)), np.zeros((3, num_loc)), func="func", name="vec")

    def test_bad_vector(self) -> None:
        with self.assertRaisesRegex(ValueError, "func expects an array of 3 dimensional vectors for vec"):
            space.orbit_support._check_sizes(np.zeros((2, 3)), np.zeros((3, 3)), func="func", name="vec")

    def test_bad_location(self) -> None:
        with self.assertRaisesRegex(ValueError, "func expects an array of 3 dimensional vectors for geo_loc"):
            space.orbit_support._check_sizes(np.zeros((3, 3)), np.zeros((2, 3)), func="func", name="vec")

    def test_mismatched(self) -> None:
        with self.assertRaisesRegex(ValueError, "vec and geo_loc must be arrays of the same length"):
            space.orbit_support._check_sizes(np.zeros((3, 2)), np.zeros((3, 3)), func="func", name="vec")


# %% aerospace.orbit_support._rotate_ijk_2_sez and _rotate_sez_2_ijk
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbit_support__rotate(unittest.TestCase):
    r"""
    Tests the aerospace.orbit_support._rotate_ijk_2_sez and _rotate_sez_2_ijk functions with the following cases:
        Spin axis
        Inverses that preserve length
    """

    def setUp(self) -> None:
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.time_jd = np.array([2451546.5])

    def test_spin_axis(self) -> None:
        # the Earth's spin axis is due north, and elevated by the latitude
        lat = self.geo_loc[0, :]
        exp = np.vstack((-np.cos(lat), np.zeros(3), np.sin(lat)))
        axis = np.array([[0.0], [0.0], [1.0]])
        np.testing.assert_allclose(space.orbit_support._rotate_ijk_2_sez(axis, self.geo_loc, self.time_jd), exp, atol=1e-14)

    def test_inverse(self) -> None:
        vec = np.array([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 9.0]])
        ijk = space.orbit_support._rotate_sez_2_ijk(vec, self.geo_loc, self.time_jd)
        np.testing.assert_allclose(space.norm(ijk), space.norm(vec), rtol=1e-14)
        np.testing.assert_allclose(space.orbit_support._rotate_ijk_2_sez(ijk, self.geo_loc, self.time_jd), vec, atol=1e-13)


# %% aerospace.jd_to_numpy
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_jd_to_numpy(unittest.TestCase):
    r"""
    Tests the aerospace.jd_to_numpy function with the following cases:
        Nominal
        Vectorized
    """

    def test_nominal(self) -> None:
        date = space.jd_to_numpy(2451545.0)
        self.assertEqual(date, np.datetime64("2000-01-01T12:00:00"))

    def test_vectorized(self) -> None:
        jd = np.array([2451544.5, 2451545.0])
        date = space.jd_to_numpy(jd)
        exp = np.array([np.datetime64("2000-01-01T00:00:00"), np.datetime64("2000-01-01T12:00:00")])
        np.testing.assert_array_equal(date, exp)


# %% aerospace.numpy_to_jd
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_numpy_to_jd(unittest.TestCase):
    r"""
    Tests the aerospace.numpy_to_jd function with the following cases:
        Nominal
        Vectorized
    """

    def test_nominal(self) -> None:
        jd = space.numpy_to_jd(np.datetime64("2000-01-01T12:00:00"))
        self.assertEqual(jd, 2451545.0)

    def test_vectorized(self) -> None:
        x = np.array([np.datetime64("2000-01-01T00:00:00"), np.datetime64("2000-01-01T12:00:00")])
        jd = space.numpy_to_jd(x)
        np.testing.assert_array_equal(jd, np.array([2451544.5, 2451545.0]))


# %% aerospace.jd_2_century
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_jd_2_century(unittest.TestCase):
    r"""
    Tests the aerospace.jd_2_century function with the following cases:
        Epoch
        One century
        Vectorized
    """

    def test_epoch(self) -> None:
        days, century = space.jd_2_century(2451545.0)
        self.assertEqual(days, 0.0)
        self.assertEqual(century, 0.0)

    def test_century(self) -> None:
        # 2100-01-01T12:00:00
        days, century = space.jd_2_century(2488070.0)
        self.assertEqual(days, 36525.0)
        self.assertAlmostEqual(century, 1.0, 14)

    def test_vectorized(self) -> None:
        days, century = space.jd_2_century(np.array([2415020.0, 2451545.0, 2488070.0]))
        np.testing.assert_array_equal(days, [-36525.0, 0.0, 36525.0])
        np.testing.assert_allclose(century, [-1.0, 0.0, 1.0], rtol=1e-14)


# %% aerospace.mjd_to_numpy
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_mjd_to_numpy(unittest.TestCase):
    r"""
    Tests the aerospace.mjd_to_numpy function with the following cases:
        Nominal
        Vectorized
    """

    def test_nominal(self) -> None:
        date = space.mjd_to_numpy(51544.5)
        self.assertEqual(date, np.datetime64("2000-01-01T12:00:00"))

    def test_vectorized(self) -> None:
        jd = np.array([51544.5, 51545.0])
        date = space.mjd_to_numpy(jd)
        exp = np.array([np.datetime64("2000-01-01T12:00:00"), np.datetime64("2000-01-02T00:00:00")])
        np.testing.assert_array_equal(date, exp)


# %% aerospace.numpy_to_mjd
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_numpy_to_mjd(unittest.TestCase):
    r"""
    Tests the aerospace.numpy_to_mjd function with the following cases:
        Nominal
        Vectorized
    """

    def test_nominal(self) -> None:
        jd = space.numpy_to_mjd(np.datetime64("2000-01-02T00:00:00"))
        self.assertEqual(jd, 51545.0)

    def test_vectorized(self) -> None:
        x = np.array([np.datetime64("2000-01-01T00:00:00"), np.datetime64("2000-01-01T12:00:00")])
        jd = space.numpy_to_mjd(x)
        np.testing.assert_array_equal(jd, np.array([51544.0, 51544.5]))


# %% aerospace.d_2_dms
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_d_2_dms(unittest.TestCase):
    r"""
    Tests the aerospace.d_2_dms function with the following cases:
        Nominal
        Vectorized
    """

    def test_nominal(self) -> None:
        dms = space.d_2_dms(38.4541666666666666)
        np.testing.assert_array_almost_equal(dms, np.array([38.0, 27.0, 15.0]), 11)

    def test_vector(self) -> None:
        dms = space.d_2_dms(np.array([0.0, 38.4541666666666666]))
        np.testing.assert_array_almost_equal(dms, np.array([[0.0, 0.0, 0], [38.0, 27.0, 15.0]]).T, 11)

    def test_negative(self) -> None:
        dms = space.d_2_dms(-38.4541666666666666)
        np.testing.assert_array_almost_equal(dms, np.array([-38.0, 27.0, 15.0]), 11)

    def test_small_negative(self) -> None:
        dms = space.d_2_dms(0.25)
        np.testing.assert_array_almost_equal(dms, np.array([-0.0, 15.0, 0.0]), 11)

    def test_bad_size(self) -> None:
        with self.assertRaises(ValueError):
            space.d_2_dms(np.zeros((3, 10)))


# %% aerospace.dms_2_d
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_dms_2_d(unittest.TestCase):
    r"""
    Tests the aerospace.dms_2_d function with the following cases:
        Nominal
        Vectorized
    """

    def test_nominal(self) -> None:
        d = space.dms_2_d(np.array([38.0, 27.0, 15.0]))
        self.assertAlmostEqual(d, 38.4541666666666666, 11)  # type: ignore[misc]

    def test_vector(self) -> None:
        d = space.dms_2_d(np.array([[0.0, 0.0, 0], [38.0, 27.0, 15.0]]).T)
        np.testing.assert_array_almost_equal(d, np.array([0.0, 38.4541666666666666]), 11)

    def test_negative(self) -> None:
        d = space.dms_2_d(np.array([-38.0, 27.0, 15.0]))
        self.assertAlmostEqual(d, -38.4541666666666666, 11)  # type: ignore[misc]

    def test_small_negative(self) -> None:
        d = space.dms_2_d(np.array([0.0, 15.0, 0.0]))
        self.assertAlmostEqual(d, 0.25, 11)  # type: ignore[misc]
        d = space.dms_2_d(np.array([-0.0, 15.0, 0.0]))
        self.assertAlmostEqual(d, -0.25, 11)  # type: ignore[misc]

    def test_bad_size(self) -> None:
        with self.assertRaises(ValueError):
            space.dms_2_d(np.zeros(10))


# %% aerospace.hms_2_r
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_hms_2_r(unittest.TestCase):
    r"""
    Tests the aerospace.hms_2_r function with the following cases:
        Nominal
        Vectorized
    """

    def setUp(self) -> None:
        self.hms = np.array([12.0, 5.0, 15.0])
        self.exp = 2 * pi * (12 / 24 + 5 / 24 / 60 + 15 / 24 / 60 / 60)

    def test_nominal(self) -> None:
        x = space.hms_2_r(self.hms)
        self.assertAlmostEqual(x, self.exp, 14)  # type: ignore[misc]

    def test_vector(self) -> None:
        x = space.hms_2_r(np.array([[0.0, 0.0, 0], self.hms, [8.0, 0.0, 0.0], [23, 59, 60]]).T)
        np.testing.assert_array_almost_equal(x, np.array([0.0, self.exp, 2 * pi / 3, 2 * pi]), 11)

    def test_negative(self) -> None:
        x = space.hms_2_r(np.array([-self.hms[0], self.hms[1], self.hms[2]]))
        self.assertAlmostEqual(x, -self.exp, 14)  # type: ignore[misc]

    def test_small_negative(self) -> None:
        d = space.dms_2_d(np.array([0.0, 15.0, 0.0]))
        self.assertAlmostEqual(d, 0.25, 11)  # type: ignore[misc]
        d = space.dms_2_d(np.array([-0.0, 15.0, 0.0]))
        self.assertAlmostEqual(d, -0.25, 11)  # type: ignore[misc]

    def test_bad_size(self) -> None:
        with self.assertRaises(ValueError):
            space.hms_2_r(np.array([1.0, 2.0]))


# %% aerospace.r_2_hms
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_r_2_hms(unittest.TestCase):
    r"""
    Tests the aerospace.r_2_hms function with the following cases:
        Nominal
        Vectorized
    """

    def setUp(self) -> None:
        self.r = 2 * pi * (12 / 24 + 5 / 24 / 60 + 15 / 24 / 60 / 60)
        self.exp = np.array([12.0, 5.0, 15.0])

    def test_nominal(self) -> None:
        hms = space.r_2_hms(self.r)
        np.testing.assert_array_almost_equal(hms, self.exp, 11)

    def test_vector(self) -> None:
        r = np.array([0.0, self.r, 2 * pi / 3, 2 * pi])
        hms = space.r_2_hms(r)
        exp = np.array([[0.0, 0.0, 0], self.exp, [8.0, 0.0, 0.0], [24, 0, 0]]).T
        np.testing.assert_array_almost_equal(hms, exp, 11)

    def test_negative(self) -> None:
        hms = space.r_2_hms(-self.r)
        exp = np.array([-self.exp[0], self.exp[1], self.exp[2]])
        np.testing.assert_array_almost_equal(hms, exp, 11)

    def test_small_negative(self) -> None:
        hms = space.r_2_hms(pi / 24)
        np.testing.assert_array_almost_equal(hms, np.array([0.0, 30.0, 0.0]), 11)
        self.assertFalse(np.signbit(hms[0]))
        hms = space.r_2_hms(-pi / 24)
        np.testing.assert_array_almost_equal(hms, np.array([-0.0, 30.0, 0.0]), 11)
        self.assertTrue(np.signbit(hms[0]))

    def test_bad_size(self) -> None:
        with self.assertRaises(ValueError):
            space.r_2_hms(np.zeros((2, 2)))


# %% aerospace.aer_2_rdr
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_aer_2_rdr(unittest.TestCase):
    r"""
    Tests the aerospace.aer_2_rdr function with the following cases:
        Overhead
        Round trip
    """

    def setUp(self) -> None:
        self.aer = np.array([[0.5, 2.0, 4.0], [0.2, 0.7, 1.1], [1.0e5, 2.0e6, 3.0e7]])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.time_jd = np.array([2451546.5])

    def test_overhead(self) -> None:
        # straight up from the equator has the site's sidereal longitude and no declination
        geo_loc = np.array([[0.0], [1.0], [0.0]])
        rdr = space.aer_2_rdr(np.array([[0.0], [pi / 2], [1000.0]]), geo_loc, self.time_jd)
        exp = np.array([space.long_2_sidereal(geo_loc[1, :], self.time_jd), [0.0], [space.EARTH["a"] + 1000.0]])
        np.testing.assert_allclose(rdr, exp, atol=1e-9)

    def test_round_trip(self) -> None:
        rdr = space.aer_2_rdr(self.aer, self.geo_loc, self.time_jd)
        aer = space.rdr_2_aer(rdr, self.geo_loc, self.time_jd)
        np.testing.assert_allclose(aer, self.aer, rtol=1e-12)


# %% aerospace.aer_2_sez
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_aer_2_sez(unittest.TestCase):
    r"""
    Tests the aerospace.aer_2_sez function with the following cases:
        Compass directions
        Elevated
    """

    def test_directions(self) -> None:
        # north, east, south, west and straight up
        aer = np.array([[0.0, pi / 2, pi, 3 * pi / 2, 0.0], [0.0, 0.0, 0.0, 0.0, pi / 2], [2.0, 2.0, 2.0, 2.0, 2.0]])
        exp = np.array([[-2.0, 0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 0.0, -2.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0]])
        np.testing.assert_allclose(space.aer_2_sez(aer), exp, atol=1e-14)

    def test_elevated(self) -> None:
        # 3-4-5 triangle to the north
        sez = space.aer_2_sez(np.array([[0.0], [np.arctan2(4.0, 3.0)], [5.0]]))
        np.testing.assert_allclose(sez, np.array([[-3.0], [0.0], [4.0]]), atol=1e-14)


# %% aerospace.geo_loc_2_ijk
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_geo_loc_2_ijk(unittest.TestCase):
    r"""
    Tests the aerospace.geo_loc_2_ijk function with the following cases:
        Equator
        Poles
        Compared to geod2ecf
    """

    def setUp(self) -> None:
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.time_jd = np.array([2451546.5])

    def test_equator(self) -> None:
        geo_loc = np.array([[0.0], [1.0], [500.0]])
        theta = space.long_2_sidereal(geo_loc[1, :], self.time_jd)
        exp = (space.EARTH["a"] + 500.0) * np.vstack((np.cos(theta), np.sin(theta), np.zeros(1)))
        np.testing.assert_allclose(space.geo_loc_2_ijk(geo_loc, self.time_jd), exp, atol=1e-8)

    def test_poles(self) -> None:
        geo_loc = np.array([[pi / 2, -pi / 2], [0.0, 1.0], [500.0, 500.0]])
        radius = space.EARTH["b"] + 500.0
        exp = np.array([[0.0, 0.0], [0.0, 0.0], [radius, -radius]])
        np.testing.assert_allclose(space.geo_loc_2_ijk(geo_loc, self.time_jd), exp, atol=1e-8)

    def test_geod2ecf(self) -> None:
        # same as the Earth fixed position once rotated by the sidereal angle, except for differences in Earth radius constants
        x, y, z = space.geod2ecf(self.geo_loc[0, :], self.geo_loc[1, :], self.geo_loc[2, :], units="m", output="split")
        gst = space.long_2_sidereal(np.zeros(1), self.time_jd)
        exp = np.vstack((np.cos(gst) * x - np.sin(gst) * y, np.sin(gst) * x + np.cos(gst) * y, z))
        np.testing.assert_allclose(space.geo_loc_2_ijk(self.geo_loc, self.time_jd), exp, atol=0.05)


# %% aerospace.ijk_2_rdr
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_ijk_2_rdr(unittest.TestCase):
    r"""
    Tests the aerospace.ijk_2_rdr function with the following cases:
        Axes
        Off axis
    """

    def test_axes(self) -> None:
        ijk = np.array([[2.0, 0.0, -2.0, 0.0, 0.0], [0.0, 2.0, 0.0, -2.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0]])
        exp = np.array([[0.0, pi / 2, pi, 3 * pi / 2, 0.0], [0.0, 0.0, 0.0, 0.0, pi / 2], [2.0, 2.0, 2.0, 2.0, 2.0]])
        np.testing.assert_allclose(space.ijk_2_rdr(ijk), exp, atol=1e-14)

    def test_off_axis(self) -> None:
        # negative values, where right ascension should still be from 0 to 2*pi
        rdr = space.ijk_2_rdr(np.array([[1.0], [-1.0], [-np.sqrt(2.0)]]))
        np.testing.assert_allclose(rdr, np.array([[7 * pi / 4], [-pi / 4], [2.0]]), rtol=1e-14)


# %% aerospace.ijk_2_sez
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_ijk_2_sez(unittest.TestCase):
    r"""
    Tests the aerospace.ijk_2_sez function with the following cases:
        Directly overhead
        Displaced towards the north pole
        Bad sizes
    """

    def setUp(self) -> None:
        self.time_jd = np.array([2451546.5])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.sez = np.array([[1.0e5, -2.0e6, 0.0], [3.0e5, 4.0e5, -5.0e6], [6.0e5, 7.0e6, 8.0e5]])

    def test_overhead(self) -> None:
        # a point at the same latitude and longitude, but 1000 meters higher, is straight up
        higher = self.geo_loc + np.array([[0.0], [0.0], [1000.0]])
        ijk = space.geo_loc_2_ijk(higher, self.time_jd)
        sez = space.ijk_2_sez(ijk, self.geo_loc, self.time_jd)
        exp = np.repeat(np.array([[0.0], [0.0], [1000.0]]), 3, axis=1)
        np.testing.assert_allclose(sez, exp, atol=1e-6)

    def test_north(self) -> None:
        # from the equator, moving along the Earth's spin axis is due north (negative south)
        geo_loc = np.array([[0.0], [1.0], [0.0]])
        ijk = space.geo_loc_2_ijk(geo_loc, self.time_jd) + np.array([[0.0], [0.0], [500.0]])
        sez = space.ijk_2_sez(ijk, geo_loc, self.time_jd)
        np.testing.assert_allclose(sez, np.array([[-500.0], [0.0], [0.0]]), atol=1e-6)

    def test_bad_sizes(self) -> None:
        with self.assertRaises(ValueError):
            space.ijk_2_sez(self.sez[:2, :], self.geo_loc, self.time_jd)
        with self.assertRaises(ValueError):
            space.ijk_2_sez(self.sez, self.geo_loc[:2, :], self.time_jd)
        with self.assertRaises(ValueError):
            space.ijk_2_sez(self.sez[:, :2], self.geo_loc, self.time_jd)


# %% aerospace.long_2_sidereal
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_long_2_sidereal(unittest.TestCase):
    r"""
    Tests the aerospace.long_2_sidereal function with the following cases:
        Longitude offset
        Rotation rate
        Vectorized
        Published value
        Compared to jd_2_sidereal
        Round trip
    """

    def test_longitude(self) -> None:
        # longitude is a direct offset, and the results wrap to be between 0 and 2*pi
        time_jd = np.array([2451546.5])
        lon = np.array([-3.0, 0.0, 1.0, 3.0])
        theta = space.long_2_sidereal(lon, time_jd)
        self.assertTrue(np.all((theta >= 0.0) & (theta < 2 * pi)))
        np.testing.assert_allclose(np.mod(theta - theta[1], 2 * pi), np.mod(lon, 2 * pi), atol=1e-14)

    def test_rate(self) -> None:
        # one solar day is one full rotation plus about 0.9856 degrees
        theta = space.long_2_sidereal(np.zeros(1), np.array([2451546.5, 2451547.5]))
        self.assertAlmostEqual(np.mod(theta[1] - theta[0], 2 * pi), space.d_2_r(0.98564737), 8)

    def test_vectorized(self) -> None:
        lon = np.array([0.5, 1.0])
        time_jd = np.array([2451546.5, 2455000.25])
        theta = space.long_2_sidereal(lon, time_jd)
        for i in range(2):
            np.testing.assert_allclose(theta[i], space.long_2_sidereal(lon[i : i + 1], time_jd[i : i + 1])[0], rtol=1e-14)

    def test_published(self) -> None:
        # Greenwich sidereal time for 1987-04-10T00:00:00 from Meeus, Astronomical Algorithms, Example 12.a
        theta = space.long_2_sidereal(np.zeros(1), np.array([2446895.5]))
        np.testing.assert_allclose(theta, space.d_2_r(197.693195), atol=1e-5)

    def test_jd_2_sidereal(self) -> None:
        # compare to the more detailed model from 1980 to 2040
        time_jd = np.arange(2444239.5, 2466154.5, 100.25)
        diff = space.long_2_sidereal(np.zeros(1), time_jd) - space.jd_2_sidereal(time_jd)
        np.testing.assert_allclose(np.mod(diff + pi, 2 * pi) - pi, 0.0, atol=2e-5)

    def test_round_trip(self) -> None:
        lon = np.array([-3.0, 0.5, 3.0])
        time_jd = np.array([2446895.5, 2451545.0, 2455000.25])
        theta = space.long_2_sidereal(lon, time_jd)
        np.testing.assert_allclose(space.sidereal_2_long(theta, time_jd), lon, atol=1e-12)


# %% aerospace.rdr_2_aer
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rdr_2_aer(unittest.TestCase):
    r"""
    Tests the aerospace.rdr_2_aer function with the following cases:
        Due east
        Round trip
    """

    def setUp(self) -> None:
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.time_jd = np.array([2451546.5])

    def test_east(self) -> None:
        # from the equator, a larger right ascension with no declination is due east
        geo_loc = np.array([[0.0], [1.0], [0.0]])
        radius = 7.0e6
        ra = space.long_2_sidereal(geo_loc[1, :], self.time_jd) + 0.1
        aer = space.rdr_2_aer(np.vstack((ra, np.zeros(1), np.full(1, radius))), geo_loc, self.time_jd)
        east = radius * np.sin(0.1)
        up = radius * np.cos(0.1) - space.EARTH["a"]
        exp = np.array([[pi / 2], [np.arctan2(up, east)], [np.hypot(up, east)]])
        np.testing.assert_allclose(aer, exp, rtol=1e-12)

    def test_round_trip(self) -> None:
        rdr = np.array([[0.1, 3.0, 6.0], [-1.2, 0.3, 1.5], [7.0e6, 8.0e6, 4.0e7]])
        aer = space.rdr_2_aer(rdr, self.geo_loc, self.time_jd)
        np.testing.assert_allclose(space.aer_2_rdr(aer, self.geo_loc, self.time_jd), rdr, rtol=1e-12)


# %% aerospace.rdr_2_ijk
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rdr_2_ijk(unittest.TestCase):
    r"""
    Tests the aerospace.rdr_2_ijk function with the following cases:
        Axes
        Round trip
    """

    def test_axes(self) -> None:
        rdr = np.array([[0.0, pi / 2, pi, 3 * pi / 2, 0.0], [0.0, 0.0, 0.0, 0.0, pi / 2], [2.0, 2.0, 2.0, 2.0, 2.0]])
        exp = np.array([[2.0, 0.0, -2.0, 0.0, 0.0], [0.0, 2.0, 0.0, -2.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0]])
        np.testing.assert_allclose(space.rdr_2_ijk(rdr), exp, atol=1e-14)

    def test_round_trip(self) -> None:
        rdr = np.array([[0.1, 3.0, 6.0], [-1.2, 0.3, 1.5], [1.0, 1.0e3, 1.0e7]])
        np.testing.assert_allclose(space.ijk_2_rdr(space.rdr_2_ijk(rdr)), rdr, rtol=1e-12)


# %% aerospace.sez_2_aer
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_sez_2_aer(unittest.TestCase):
    r"""
    Tests the aerospace.sez_2_aer function with the following cases:
        Compass directions
        Below the horizon
        Round trip
    """

    def test_directions(self) -> None:
        # north, east, south, west
        sez = np.array([[-2.0, 0.0, 2.0, 0.0], [0.0, 2.0, 0.0, -2.0], [0.0, 0.0, 0.0, 0.0]])
        exp = np.array([[0.0, pi / 2, pi, 3 * pi / 2], [0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
        np.testing.assert_allclose(space.sez_2_aer(sez), exp, atol=1e-14)

    def test_below_horizon(self) -> None:
        aer = space.sez_2_aer(np.array([[-1.0], [1.0], [-np.sqrt(2.0)]]))
        np.testing.assert_allclose(aer, np.array([[pi / 4], [-pi / 4], [2.0]]), rtol=1e-14)

    def test_round_trip(self) -> None:
        aer = np.array([[0.5, 2.0, 4.0], [0.2, 0.7, -1.1], [1.0e5, 2.0e6, 3.0e6]])
        np.testing.assert_allclose(space.sez_2_aer(space.aer_2_sez(aer)), aer, rtol=1e-12)


# %% aerospace.sez_2_ijk
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_sez_2_ijk(unittest.TestCase):
    r"""
    Tests the aerospace.sez_2_ijk function with the following cases:
        Round trip for all the combinations of number of vectors and number of sites
        Bad sizes
    """

    def setUp(self) -> None:
        self.time_jd = np.array([2451546.5])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.sez = np.array([[1.0e5, -2.0e6, 0.0], [3.0e5, 4.0e5, -5.0e6], [6.0e5, 7.0e6, 8.0e5]])

    def test_round_trip(self) -> None:
        for num_vec, num_loc in ((1, 1), (1, 3), (3, 1), (3, 3)):
            with self.subTest(num_vec=num_vec, num_loc=num_loc):
                sez = self.sez[:, :num_vec]
                geo_loc = self.geo_loc[:, :num_loc]
                ijk = space.sez_2_ijk(sez, geo_loc, self.time_jd)
                self.assertEqual(ijk.shape, (3, max(num_vec, num_loc)))
                sez2 = space.ijk_2_sez(ijk, geo_loc, self.time_jd)
                np.testing.assert_allclose(sez2, np.broadcast_to(sez, ijk.shape), atol=1e-6)

    def test_sizes_consistent(self) -> None:
        # each column of a combined call should match doing that column by itself
        ijk = space.sez_2_ijk(self.sez, self.geo_loc, self.time_jd)
        for i in range(3):
            exp = space.sez_2_ijk(self.sez[:, i : i + 1], self.geo_loc[:, i : i + 1], self.time_jd)
            np.testing.assert_allclose(ijk[:, i : i + 1], exp, atol=1e-6)

    def test_bad_sizes(self) -> None:
        with self.assertRaises(ValueError):
            space.sez_2_ijk(self.sez[:2, :], self.geo_loc, self.time_jd)
        with self.assertRaises(ValueError):
            space.sez_2_ijk(self.sez, self.geo_loc[:2, :], self.time_jd)
        with self.assertRaises(ValueError):
            space.sez_2_ijk(self.sez[:, :2], self.geo_loc, self.time_jd)


# %% aerospace.rv_aer_2_ijk
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_aer_2_ijk(unittest.TestCase):
    r"""
    Tests the aerospace.rv_aer_2_ijk function with the following cases:
        Finite difference
    """

    def setUp(self) -> None:
        self.r_aer = np.array([[0.5, 2.0, 4.0], [0.2, 0.7, -1.1], [1.0e5, 2.0e6, 3.0e6]])
        self.v_aer = np.array([[1.0e-3, -2.0e-4, 0.0], [-5.0e-4, 0.0, 3.0e-4], [100.0, -7000.0, 0.0]])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.time_jd = np.array([2451546.5])

    def test_finite_difference(self) -> None:
        r_ijk, v_ijk = space.rv_aer_2_ijk(self.r_aer, self.v_aer, self.geo_loc, self.time_jd)
        np.testing.assert_allclose(r_ijk, space.sez_2_ijk(space.aer_2_sez(self.r_aer), self.geo_loc, self.time_jd), atol=1e-6)
        # velocity relative to the ground from differencing, plus the rotation of the Earth
        dt_sec = 0.1
        after = space.sez_2_ijk(space.aer_2_sez(self.r_aer + dt_sec * self.v_aer), self.geo_loc, self.time_jd)
        before = space.sez_2_ijk(space.aer_2_sez(self.r_aer - dt_sec * self.v_aer), self.geo_loc, self.time_jd)
        omega = space.EARTH["omega"]
        exp = (after - before) / (2.0 * dt_sec) + np.vstack((-omega * r_ijk[1, :], omega * r_ijk[0, :], np.zeros(3)))
        np.testing.assert_allclose(v_ijk, exp, atol=1e-3)


# %% aerospace.rv_aer_2_sez
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_aer_2_sez(unittest.TestCase):
    r"""
    Tests the aerospace.rv_aer_2_sez function with the following cases:
        Individual rates
        Finite difference
    """

    def setUp(self) -> None:
        self.r_aer = np.array([[0.5, 2.0, 4.0], [0.2, 0.7, -1.1], [1.0e5, 2.0e6, 3.0e6]])
        self.v_aer = np.array([[1.0e-3, -2.0e-4, 0.0], [-5.0e-4, 0.0, 3.0e-4], [100.0, -7000.0, 0.0]])

    def test_individual_rates(self) -> None:
        # looking north on the horizon: azimuth rate moves east, elevation rate moves up, and range rate moves north
        r_aer = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
        v_aer = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 3.0]])
        r_sez, v_sez = space.rv_aer_2_sez(r_aer, v_aer)
        np.testing.assert_allclose(r_sez, np.repeat([[-10.0], [0.0], [0.0]], 3, axis=1), atol=1e-14)
        np.testing.assert_allclose(v_sez, np.array([[0.0, 0.0, -3.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]), atol=1e-14)

    def test_finite_difference(self) -> None:
        _, v_sez = space.rv_aer_2_sez(self.r_aer, self.v_aer)
        dt_sec = 0.1
        after = space.aer_2_sez(self.r_aer + dt_sec * self.v_aer)
        before = space.aer_2_sez(self.r_aer - dt_sec * self.v_aer)
        np.testing.assert_allclose(v_sez, (after - before) / (2.0 * dt_sec), atol=1e-3)


# %% aerospace.rv_ijk_2_aer
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_ijk_2_aer(unittest.TestCase):
    r"""
    Tests the aerospace.rv_ijk_2_aer function with the following cases:
        Round trip
    """

    def setUp(self) -> None:
        self.r_aer = np.array([[0.5, 2.0, 4.0], [0.2, 0.7, -1.1], [1.0e5, 2.0e6, 3.0e6]])
        self.v_aer = np.array([[1.0e-3, -2.0e-4, 0.0], [-5.0e-4, 0.0, 3.0e-4], [100.0, -7000.0, 0.0]])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.time_jd = np.array([2451546.5])

    def test_round_trip(self) -> None:
        r_ijk, v_ijk = space.rv_aer_2_ijk(self.r_aer, self.v_aer, self.geo_loc, self.time_jd)
        r_aer, v_aer = space.rv_ijk_2_aer(r_ijk, v_ijk, self.geo_loc, self.time_jd)
        np.testing.assert_allclose(r_aer, self.r_aer, rtol=1e-10)
        np.testing.assert_allclose(v_aer[:2, :], self.v_aer[:2, :], atol=1e-12)
        np.testing.assert_allclose(v_aer[2, :], self.v_aer[2, :], atol=1e-7)


# %% aerospace.rv_ijk_2_sez
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_ijk_2_sez(unittest.TestCase):
    r"""
    Tests the aerospace.rv_ijk_2_sez function with the following cases:
        Position
        Fixed to the Earth
        Round trip
    """

    def setUp(self) -> None:
        self.time_jd = np.array([2451546.5])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.sez = np.array([[1.0e5, -2.0e6, 0.0], [3.0e5, 4.0e5, -5.0e6], [6.0e5, 7.0e6, 8.0e5]])

    def test_position(self) -> None:
        r_ijk = space.sez_2_ijk(self.sez, self.geo_loc, self.time_jd)
        r_sez, _ = space.rv_ijk_2_sez(r_ijk, np.zeros((3, 3)), self.geo_loc, self.time_jd)
        np.testing.assert_allclose(r_sez, self.sez, atol=1e-6)

    def test_fixed_to_earth(self) -> None:
        # something rotating with the Earth has no velocity relative to the site
        r_ijk = space.sez_2_ijk(self.sez, self.geo_loc, self.time_jd)
        omega = space.EARTH["omega"]
        v_ijk = np.vstack((-omega * r_ijk[1, :], omega * r_ijk[0, :], np.zeros(3)))
        _, v_sez = space.rv_ijk_2_sez(r_ijk, v_ijk, self.geo_loc, self.time_jd)
        np.testing.assert_allclose(v_sez, np.zeros((3, 3)), atol=1e-9)

    def test_round_trip(self) -> None:
        v_sez = np.array([[100.0, 0.0, -50.0], [200.0, -300.0, 0.0], [300.0, 10.0, 75.0]])
        for num_vec, num_loc in ((1, 1), (1, 3), (3, 1), (3, 3)):
            with self.subTest(num_vec=num_vec, num_loc=num_loc):
                geo_loc = self.geo_loc[:, :num_loc]
                exp_r = self.sez[:, :num_vec]
                exp_v = v_sez[:, :num_vec]
                r_ijk, v_ijk = space.rv_sez_2_ijk(exp_r, exp_v, geo_loc, self.time_jd)
                r_sez, v_sez2 = space.rv_ijk_2_sez(r_ijk, v_ijk, geo_loc, self.time_jd)
                np.testing.assert_allclose(r_sez, np.broadcast_to(exp_r, r_ijk.shape), atol=1e-6)
                np.testing.assert_allclose(v_sez2, np.broadcast_to(exp_v, v_ijk.shape), atol=1e-8)


# %% aerospace.rv_sez_2_aer
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_sez_2_aer(unittest.TestCase):
    r"""
    Tests the aerospace.rv_sez_2_aer function with the following cases:
        Straight out in range
        Finite difference
        Round trip
    """

    def setUp(self) -> None:
        self.r_aer = np.array([[0.5, 2.0, 4.0], [0.2, 0.7, -1.1], [1.0e5, 2.0e6, 3.0e6]])
        self.v_aer = np.array([[1.0e-3, -2.0e-4, 0.0], [-5.0e-4, 0.0, 3.0e-4], [100.0, -7000.0, 0.0]])

    def test_range_only(self) -> None:
        # moving directly away from the site only changes the range
        r_sez = np.array([[-3.0], [0.0], [4.0]])
        _, v_aer = space.rv_sez_2_aer(r_sez, 2.0 * r_sez)
        np.testing.assert_allclose(v_aer, np.array([[0.0], [0.0], [10.0]]), atol=1e-14)

    def test_finite_difference(self) -> None:
        r_sez = space.aer_2_sez(self.r_aer)
        v_sez = np.array([[100.0, 0.0, -50.0], [200.0, -300.0, 0.0], [300.0, 10.0, 75.0]])
        _, v_aer = space.rv_sez_2_aer(r_sez, v_sez)
        dt_sec = 0.1
        exp = (space.sez_2_aer(r_sez + dt_sec * v_sez) - space.sez_2_aer(r_sez - dt_sec * v_sez)) / (2.0 * dt_sec)
        np.testing.assert_allclose(v_aer[:2, :], exp[:2, :], atol=1e-10)
        np.testing.assert_allclose(v_aer[2, :], exp[2, :], atol=1e-5)

    def test_round_trip(self) -> None:
        r_sez, v_sez = space.rv_aer_2_sez(self.r_aer, self.v_aer)
        r_aer, v_aer = space.rv_sez_2_aer(r_sez, v_sez)
        np.testing.assert_allclose(r_aer, self.r_aer, rtol=1e-12)
        np.testing.assert_allclose(v_aer[:2, :], self.v_aer[:2, :], atol=1e-14)
        np.testing.assert_allclose(v_aer[2, :], self.v_aer[2, :], atol=1e-8)


# %% aerospace.rv_sez_2_ijk
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_sez_2_ijk(unittest.TestCase):
    r"""
    Tests the aerospace.rv_sez_2_ijk function with the following cases:
        Stationary with respect to the site
        Velocity compared to a finite difference of position
    """

    def setUp(self) -> None:
        self.time_jd = np.array([2451546.5])
        self.geo_loc = np.array([[0.6, -0.3, 1.2], [-2.0, 0.5, 3.0], [100.0, 0.0, 2500.0]])
        self.sez = np.array([[1.0e5, -2.0e6, 0.0], [3.0e5, 4.0e5, -5.0e6], [6.0e5, 7.0e6, 8.0e5]])
        self.v_sez = np.array([[100.0, 0.0, -50.0], [200.0, -300.0, 0.0], [300.0, 10.0, 75.0]])

    def test_stationary(self) -> None:
        # only has the velocity from the rotation of the Earth
        r_ijk, v_ijk = space.rv_sez_2_ijk(self.sez, np.zeros((3, 3)), self.geo_loc, self.time_jd)
        np.testing.assert_allclose(r_ijk, space.sez_2_ijk(self.sez, self.geo_loc, self.time_jd), atol=1e-6)
        omega = space.EARTH["omega"]
        exp = np.vstack((-omega * r_ijk[1, :], omega * r_ijk[0, :], np.zeros(3)))
        np.testing.assert_allclose(v_ijk, exp, atol=1e-9)

    def test_finite_difference(self) -> None:
        dt_sec = 60.0
        dt_day = dt_sec / 86400.0
        for num_vec, num_loc in ((1, 1), (1, 3), (3, 1), (3, 3)):
            with self.subTest(num_vec=num_vec, num_loc=num_loc):
                r_sez = self.sez[:, :num_vec]
                v_sez = self.v_sez[:, :num_vec]
                geo_loc = self.geo_loc[:, :num_loc]
                _, v_ijk = space.rv_sez_2_ijk(r_sez, v_sez, geo_loc, self.time_jd)
                before = space.sez_2_ijk(r_sez - dt_sec * v_sez, geo_loc, self.time_jd - dt_day)
                after = space.sez_2_ijk(r_sez + dt_sec * v_sez, geo_loc, self.time_jd + dt_day)
                np.testing.assert_allclose(v_ijk, (after - before) / (2.0 * dt_sec), atol=0.02)


# %% aerospace.get_sun_radec_approx
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_get_sun_radec_approx(unittest.TestCase):
    r"""
    Tests the aerospace.get_sun_radec_approx function with the following cases:
        Published value
        Compared to the full version
        Right ascension range
    """

    def setUp(self) -> None:
        self.limit = space.d_2_r(1.0 / 60.0)  # documented accuracy of one arcminute

    def test_published(self) -> None:
        # 1992-10-13T00:00:00 from Meeus, Astronomical Algorithms, Example 25.a
        ra, dec = space.get_sun_radec_approx(2448908.5)
        self.assertAlmostEqual(ra, space.d_2_r(198.38083), delta=self.limit)
        self.assertAlmostEqual(dec, space.d_2_r(-7.78507), delta=self.limit)

    def test_full_version(self) -> None:
        # every 10 days from 1950 to 2050
        time_jd = np.arange(2433282.5, 2469807.5, 10.0)
        ra, dec = space.get_sun_radec_approx(time_jd)
        exp_ra, exp_dec = space.get_sun_radec(time_jd)
        ra_error = np.mod(ra - exp_ra + pi, 2 * pi) - pi
        np.testing.assert_allclose(ra_error, 0.0, atol=self.limit)
        np.testing.assert_allclose(dec, exp_dec, atol=self.limit)

    def test_range(self) -> None:
        # should wrap at the March equinox
        ra, _ = space.get_sun_radec_approx(np.arange(2451544.5, 2451910.5, 0.25))
        self.assertTrue(np.all((ra >= 0.0) & (ra < 2 * pi)))


# %% aerospace.get_sun_radec
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_get_sun_radec(unittest.TestCase):
    r"""
    Tests the aerospace.get_sun_radec function with the following cases:
        Nominal
        Return early
        Published value
    """

    def setUp(self) -> None:
        date = dt.datetime(2010, 6, 20, 15, 30, 45)
        np_date = convert_datetime_to_np(date)
        self.time_jd = space.numpy_to_jd(np_date)

    def test_nominal(self) -> None:
        ra, dec = space.get_sun_radec(self.time_jd)
        self.assertAlmostEqual(ra, 1.5557002786752125, 14)  # type: ignore[misc]  # TODO: get independent source for this
        self.assertAlmostEqual(dec, 0.4090272497793529, 14)  # type: ignore[misc]  # TODO: get independent source for this

    def test_return_early(self) -> None:
        Ls, ob = space.get_sun_radec(self.time_jd, return_early=True)
        self.assertAlmostEqual(Ls, 1.5569456630415757, 14)  # type: ignore[misc]  # TODO: get independent source for this
        self.assertAlmostEqual(ob, 0.40906883260993276, 14)  # type: ignore[misc]  # TODO: get independent source for this

    def test_published(self) -> None:
        # 1992-10-13T00:00:00 from Meeus, Astronomical Algorithms, Example 25.a (which includes 0.001 deg of aberration)
        ra, dec = space.get_sun_radec(2448908.5)
        self.assertAlmostEqual(ra, space.d_2_r(198.38083), delta=space.d_2_r(0.002))
        self.assertAlmostEqual(dec, space.d_2_r(-7.78507), delta=space.d_2_r(0.002))
        Ls, ob = space.get_sun_radec(2448908.5, return_early=True)
        self.assertAlmostEqual(Ls, space.d_2_r(199.90988), delta=space.d_2_r(0.0001))
        self.assertAlmostEqual(ob, space.d_2_r(23.44023), delta=space.d_2_r(0.0001))


# %% aerospace.get_sun_distance
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_get_sun_distance(unittest.TestCase):
    r"""
    Tests the aerospace.get_sun_distance function with the following cases:
        Close & Far
        Vectorized
    """

    def setUp(self) -> None:
        date_jan = dt.datetime(2023, 1, 5)
        date_jul = dt.datetime(2023, 7, 7)
        np_date_jan = convert_datetime_to_np(date_jan)
        np_date_jul = convert_datetime_to_np(date_jul)
        self.time_jd_jan = space.numpy_to_jd(np_date_jan)
        self.time_jd_jul = space.numpy_to_jd(np_date_jul)
        self.dist_jan = 0.983_2959  # from Astronomical Almanac 2023, page C6
        self.dist_jul = 1.016_6805  # from Astronomical Almanac 2023, page C14
        self.limit = 4  # sig fig limit limits of current algorithm (0.0003 AU)

    def test_nominal(self) -> None:
        sun_dist_jan = space.get_sun_distance(self.time_jd_jan)
        self.assertAlmostEqual(sun_dist_jan, self.dist_jan, self.limit)  # type: ignore[misc]
        sun_dist_jul = space.get_sun_distance(self.time_jd_jul)
        self.assertAlmostEqual(sun_dist_jul, self.dist_jul, self.limit)  # type: ignore[misc]

    def test_vectorized(self) -> None:
        sun_dist = space.get_sun_distance(np.array([self.time_jd_jan, self.time_jd_jul]))
        exp = np.array([self.dist_jan, self.dist_jul])
        np.testing.assert_array_almost_equal(sun_dist, exp, self.limit)


# %% aerospace.get_moon_radec_approx
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_get_moon_radec_approx(unittest.TestCase):
    r"""
    Tests the aerospace.get_moon_radec_approx function with the following cases:
        Published value
        Solar eclipse
        Vectorized
    """

    def test_published(self) -> None:
        # 1992-04-12T00:00:00 from Meeus, Astronomical Algorithms, Example 47.a, to the documented accuracy
        ra, dec = space.get_moon_radec_approx(2448724.5)
        self.assertAlmostEqual(ra, space.d_2_r(134.688470), delta=space.d_2_r(0.3))
        self.assertAlmostEqual(dec, space.d_2_r(13.768368), delta=space.d_2_r(0.2))

    def test_solar_eclipse(self) -> None:
        # the Moon was within a degree of the Sun during the eclipse of 2017-08-21T18:26:00
        time_jd = space.numpy_to_jd(np.datetime64("2017-08-21T18:26:00"))
        ra, dec = space.get_moon_radec_approx(time_jd)
        exp_ra, exp_dec = space.get_sun_radec(time_jd)
        self.assertAlmostEqual(ra, exp_ra, delta=space.d_2_r(1.0))
        self.assertAlmostEqual(dec, exp_dec, delta=space.d_2_r(1.0))

    def test_vectorized(self) -> None:
        time_jd = np.array([2448724.5, 2451545.0, 2460000.25])
        ra, dec = space.get_moon_radec_approx(time_jd)
        self.assertTrue(np.all((ra >= 0.0) & (ra < 2 * pi)))
        for i in range(3):
            exp_ra, exp_dec = space.get_moon_radec_approx(time_jd[i])
            self.assertAlmostEqual(ra[i], exp_ra, 12)
            self.assertAlmostEqual(dec[i], exp_dec, 12)


# %% aerospace.get_moon_distance
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_get_moon_distance(unittest.TestCase):
    r"""
    Tests the aerospace.get_moon_distance function with the following cases:
        Published value
        Perigee and apogee limits
    """

    def test_published(self) -> None:
        # 1992-04-12T00:00:00 from Meeus, Astronomical Algorithms, Example 47.a, to the documented accuracy
        dist = space.get_moon_distance(2448724.5)
        self.assertAlmostEqual(dist, 368409.7e3 / space.EARTH["a"], delta=0.2)

    def test_limits(self) -> None:
        # the distance ranges from about 356400 to 406700 km
        dist = space.get_moon_distance(np.arange(2451545.0, 2455197.5, 0.5)) * space.EARTH["a"] / 1000.0
        self.assertAlmostEqual(np.min(dist), 356400.0, delta=1500.0)
        self.assertAlmostEqual(np.max(dist), 406700.0, delta=1500.0)


# %% aerospace.beta_from_oe
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_beta_from_oe(unittest.TestCase):
    r"""
    Tests the aerospace.beta_from_oe function with the following cases:
        Equatorial
        Sun in plane
        Sun near normal to plane
        Sun normal to plane
        Vectorized
    """

    def setUp(self) -> None:
        self.time_jd = 2455368.5
        self.ra, self.dec = space.get_sun_radec(self.time_jd)

    def test_equatorial(self) -> None:
        # with no inclination, beta is the declination of the Sun
        beta = space.beta_from_oe(0.5, 0.0, self.time_jd)
        self.assertAlmostEqual(beta, self.dec, 14)

    def test_in_plane(self) -> None:
        # polar orbit with the node pointed at the Sun
        beta = space.beta_from_oe(self.ra, np.float64(pi / 2), np.float64(self.time_jd))
        self.assertAlmostEqual(beta, 0.0, 14)  # type: ignore[misc]

    def test_near_normal(self) -> None:
        # orbit normal pointed 0.1 radians away from the Sun
        beta = space.beta_from_oe(self.ra + pi / 2, pi / 2 - self.dec + 0.1, np.float64(self.time_jd))
        self.assertAlmostEqual(beta, pi / 2 - 0.1, 12)  # type: ignore[misc]

    def test_normal(self) -> None:
        # orbit normal pointed at the Sun
        # round-off can give a sine slightly larger than one, which should not be a NaN
        beta = space.beta_from_oe(self.ra + pi / 2, pi / 2 - self.dec, np.float64(self.time_jd))
        self.assertAlmostEqual(beta, pi / 2, 7)  # type: ignore[misc]

    def test_vectorized(self) -> None:
        # compare to the dot product of the orbit normal and the Sun vector
        raan = np.array([0.0, 1.0, 4.0])
        inc = np.array([0.2, 1.4, 2.5])
        time_jd = np.array([2451545.0, 2455368.5, 2460000.25])
        normal = np.vstack((np.sin(raan) * np.sin(inc), -np.cos(raan) * np.sin(inc), np.cos(inc)))
        ra, dec = space.get_sun_radec(time_jd)
        sun = space.rdr_2_ijk(np.vstack((ra, dec, np.ones(3))))
        beta = space.beta_from_oe(raan, inc, time_jd)
        np.testing.assert_allclose(beta, np.arcsin(space.dot(normal, sun)), atol=1e-14)


# %% aerospace.eclipse_fraction
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_eclipse_fraction(unittest.TestCase):
    r"""
    Tests the aerospace.eclipse_fraction function with the following cases:
        Nominal
        Bad Values
        Zero beta
        No eclipse
        Mixed scalar and vector (x2)
    """

    def setUp(self) -> None:
        self.altitude = 16000.0
        self.beta = np.pi / 6
        self.exp = 0.4739855149323683  # TODO: get independently

    def test_nominal(self) -> None:
        fe = space.eclipse_fraction(self.altitude, self.beta)
        self.assertAlmostEqual(fe, self.exp, 14)  # type: ignore[misc]

    def test_bad_values(self) -> None:
        altitude = np.array([self.altitude, np.nan, -1000000.0])
        beta = np.array([self.beta, np.nan, self.beta])
        exp = np.array([self.exp, np.nan, np.nan])
        fe = space.eclipse_fraction(altitude, beta)
        np.testing.assert_array_almost_equal(fe, exp, 14)

    def test_zero_beta(self) -> None:
        # passes through the center of a shadow that is as wide as the Earth
        altitude = np.array([4.0e5, 3.5786e7])
        exp = np.arcsin(space.EARTH["a"] / (space.EARTH["a"] + altitude)) / pi
        np.testing.assert_allclose(space.eclipse_fraction(altitude, np.zeros(2)), exp, rtol=1e-12)

    def test_no_eclipse(self) -> None:
        fe = space.eclipse_fraction(np.array([4.0e5, 4.0e5]), np.array([pi / 2, -pi / 2]))
        np.testing.assert_array_equal(fe, np.zeros(2))

    def test_vector_altitude(self) -> None:
        fe = space.eclipse_fraction(np.array([self.altitude, self.altitude]), self.beta)
        np.testing.assert_allclose(fe, [self.exp, self.exp], rtol=1e-12)

    def test_vector_beta(self) -> None:
        fe = space.eclipse_fraction(self.altitude, np.array([self.beta, -self.beta]))
        np.testing.assert_allclose(fe, [self.exp, self.exp], rtol=1e-12)


# %% aerospace.earth_radius_by_latitude
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_earth_radius_by_latitude(unittest.TestCase):
    r"""
    Tests the aerospace.earth_radius_by_latitude function with the following cases:
        Equator
        Pole
        In-between
    """

    def test_equator(self) -> None:
        earth_rad = space.earth_radius_by_latitude(0.0)
        self.assertEqual(earth_rad, space.EARTH["a"])

    def test_poles(self) -> None:
        earth_rad = space.earth_radius_by_latitude(pi / 2)
        self.assertEqual(earth_rad, space.EARTH["b"])

    def test_between(self) -> None:
        latitude = np.arange(0.05, 1.55, 0.05)
        earth_rad = space.earth_radius_by_latitude(latitude)
        self.assertTrue(np.all(earth_rad < space.EARTH["a"]))
        self.assertTrue(np.all(earth_rad > space.EARTH["b"]))
        self.assertTrue(issorted(earth_rad, descend=True))


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
