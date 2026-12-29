r"""
Test file for the `vectors` module of the "dstauffman.aerospace" library.

Notes
-----
#.  Written by David C. Stauffer in March 2020.

"""

# %% Imports
from __future__ import annotations

from typing import TYPE_CHECKING
import unittest

from dstauffman import HAVE_NUMPY, HAVE_SCIPY, intersect, issorted, NP_DATETIME_UNITS, NP_ONE_SECOND
import dstauffman.aerospace as space

if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _I = NDArray[np.int_]
    _N = NDArray[np.floating]


# %% aerospace.rot
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rot(unittest.TestCase):
    r"""
    Tests the aerospace.rot function with the following cases:
        Reference 1, single axis
        Reference 2, single axis
        Bad axis
    """

    def setUp(self) -> None:
        self.angle = np.pi / 6  # 30 deg
        self.angle2 = 3 * np.pi / 4  # 135 deg
        r2o2 = np.sqrt(2) / 2
        r3o2 = np.sqrt(3) / 2

        # reference 1
        self.r1x = np.array([[1.0, 0.0, 0.0], [0.0, r3o2, 0.5], [0.0, -0.5, r3o2]])
        self.r1y = np.array([[r3o2, 0.0, -0.5], [0.0, 1.0, 0.0], [0.5, 0.0, r3o2]])
        self.r1z = np.array([[r3o2, 0.5, 0.0], [-0.5, r3o2, 0.0], [0.0, 0.0, 1.0]])

        # reference 2
        self.r2x = np.array([[1.0, 0.0, 0.0], [0.0, -r2o2, r2o2], [0.0, -r2o2, -r2o2]])
        self.r2y = np.array([[-r2o2, 0.0, -r2o2], [0.0, 1.0, 0], [r2o2, 0.0, -r2o2]])
        self.r2z = np.array([[-r2o2, r2o2, 0.0], [-r2o2, -r2o2, 0.0], [0.0, 0.0, 1.0]])

        self.tolerance = 1e-12

    def test_ref1(self) -> None:
        out1 = space.rot(1, self.angle)
        out2 = space.rot(2, self.angle)
        out3 = space.rot(3, self.angle)
        np.testing.assert_allclose(out1, self.r1x, atol=self.tolerance)
        np.testing.assert_allclose(out2, self.r1y, atol=self.tolerance)
        np.testing.assert_allclose(out3, self.r1z, atol=self.tolerance)

    def test_ref2(self) -> None:
        out1 = space.rot(1, self.angle2)
        out2 = space.rot(2, self.angle2)
        out3 = space.rot(3, self.angle2)
        np.testing.assert_allclose(out1, self.r2x, atol=self.tolerance)
        np.testing.assert_allclose(out2, self.r2y, atol=self.tolerance)
        np.testing.assert_allclose(out3, self.r2z, atol=self.tolerance)

    def test_bad_axis(self) -> None:
        with self.assertRaises(ValueError) as context:
            space.rot(4, self.angle)
        self.assertEqual(str(context.exception), "Unexpected value for axis.")
        with self.assertRaises(ValueError):
            space.rot(np.pi / 2, 2)


# %% aerospace.drot
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_drot(unittest.TestCase):
    r"""
    Tests the aerospace.drot function with the following cases:
        Nominal
        Compared to numerical derivative
        Bad axis
    """

    def test_nominal(self) -> None:
        r3o2 = np.sqrt(3) / 2
        angle = np.pi / 6  # 30 deg
        exp1 = np.array([[0.0, 0.0, 0.0], [0.0, -0.5, r3o2], [0.0, -r3o2, -0.5]])
        exp2 = np.array([[-0.5, 0.0, -r3o2], [0.0, 0.0, 0.0], [r3o2, 0.0, -0.5]])
        exp3 = np.array([[-0.5, r3o2, 0.0], [-r3o2, -0.5, 0.0], [0.0, 0.0, 0.0]])
        for axis, exp in ((1, exp1), (2, exp2), (3, exp3)):
            with self.subTest(axis=axis):
                np.testing.assert_allclose(space.drot(axis, angle), exp, rtol=0.0, atol=1e-14)

    def test_numerical(self) -> None:
        delta = 1e-6
        for axis in (1, 2, 3):
            for angle in (-2.0, 0.0, 0.4, 3.0):
                with self.subTest(axis=axis, angle=angle):
                    exp = (space.rot(axis, angle + delta) - space.rot(axis, angle - delta)) / (2.0 * delta)
                    np.testing.assert_allclose(space.drot(axis, angle), exp, rtol=0.0, atol=1e-9)

    def test_bad_axis(self) -> None:
        with self.assertRaises(ValueError) as context:
            space.drot(4, 0.5)
        self.assertEqual(str(context.exception), "Unexpected value for axis.")


# %% aerospace.vec_cross
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_vec_cross(unittest.TestCase):
    r"""
    Tests the aerospace.vec_cross function with the following cases:
        Nominal
        Floats
    """

    def setUp(self) -> None:
        self.a = np.array([1, 2, 3])
        self.b = np.array([-2, -3, -4])
        self.c = np.cross(self.a, self.b)

    def test_nominal(self) -> None:
        mat = space.vec_cross(self.a)
        c = mat @ self.b
        np.testing.assert_array_equal(c, self.c)

    def test_floats(self) -> None:
        mat = space.vec_cross(self.a.astype(float))
        c = mat @ self.b.astype(float)
        np.testing.assert_array_equal(c, self.c)


# %% aerospace.vec_angle
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_vec_angle(unittest.TestCase):
    r"""
    Tests the aerospace.vec_angle function with the following cases:
        Small angle
        Small angle without cross
        90 angle with and without cross product
        Nominal
        Vectorized (x3)
    """

    def setUp(self) -> None:
        self.vec1 = np.array([1.0, 0.0, 0.0])
        self.vec2 = space.rot(2, 1e-5) @ self.vec1
        self.vec3 = np.array([np.sqrt(2) / 2, np.sqrt(2) / 2, 0.0])
        self.exp1 = 1e-5  # between vec1 and vec2
        self.exp2 = np.pi / 4  # between vec1 and vec3

    def test_small(self) -> None:
        angle = space.vec_angle(self.vec1, self.vec2)
        self.assertAlmostEqual(angle, self.exp1, 14)  # type: ignore[misc]

    def test_round_off(self) -> None:
        # a dot product that is barely over one should be zero degrees instead of NaN
        vec1 = np.array([1.0 + np.finfo(float).eps, 0.0, 0.0])
        self.assertEqual(space.vec_angle(vec1, self.vec1, use_cross=False, normalized=True), 0.0)
        angle = space.vec_angle(np.column_stack((vec1, vec1)), self.vec1[:, np.newaxis], use_cross=False, normalized=True)
        np.testing.assert_array_equal(angle, np.zeros(2))

    def test_bad_small(self) -> None:
        angle = space.vec_angle(self.vec1, self.vec2, use_cross=False)
        self.assertTrue(np.abs(angle - self.exp1) > 1e-14)

    def test_90_deg(self) -> None:
        theta = np.pi / 2
        vec1 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
        ref = np.array([0.0, 0.0, 1.0])
        u = np.cross(vec1, ref)
        w = np.cross(vec1, u)
        phi = np.pi / 4
        vec2 = np.cos(theta) * vec1 + np.sin(theta) * (np.cos(phi) * u + np.sin(phi) * w)
        vec2[:] /= np.linalg.norm(vec2)
        angle = space.vec_angle(vec1, vec2, use_cross=True)
        self.assertAlmostEqual(angle, theta, 14)  # type: ignore[misc]
        angle = space.vec_angle(vec1, vec2, use_cross=False)
        self.assertAlmostEqual(angle, theta, 14)  # type: ignore[misc]

    def test_nominal(self) -> None:
        angle = space.vec_angle(self.vec1, self.vec3)
        self.assertAlmostEqual(angle, self.exp2, 14)  # type: ignore[misc]
        angle = space.vec_angle(self.vec1, self.vec3, use_cross=False)
        self.assertAlmostEqual(angle, self.exp2, 14)  # type: ignore[misc]

    def test_vectorized(self) -> None:
        matrix1 = np.vstack((self.vec1, self.vec2, self.vec3, self.vec1)).T
        matrix2 = np.vstack((self.vec2, self.vec1, self.vec1, self.vec1)).T
        exp1 = np.array([0.0, self.exp1, self.exp2, 0.0])
        exp2 = np.array([self.exp1, self.exp1, self.exp2, 0.0])
        angle = space.vec_angle(matrix1, self.vec1)
        np.testing.assert_almost_equal(angle, exp1, 14)
        angle = space.vec_angle(self.vec1, matrix1)
        np.testing.assert_almost_equal(angle, exp1, 14)
        angle = space.vec_angle(matrix1, matrix2)
        np.testing.assert_almost_equal(angle, exp2, 14)
        angle = space.vec_angle(matrix1, matrix2, use_cross=False)
        np.testing.assert_almost_equal(angle, exp2, 12)

    def test_list(self) -> None:
        list1 = [self.vec1, self.vec2, self.vec3, self.vec1]
        list2 = [self.vec2, self.vec1, self.vec1, self.vec1]
        exp1 = np.array([0.0, self.exp1, self.exp2, 0.0])
        exp2 = np.array([self.exp1, self.exp1, self.exp2, 0.0])
        angle = space.vec_angle(list1, self.vec1)
        np.testing.assert_almost_equal(angle, exp1, 14)
        angle = space.vec_angle(self.vec1, list1)
        np.testing.assert_almost_equal(angle, exp1, 14)
        angle = space.vec_angle(list1, list2)
        np.testing.assert_almost_equal(angle, exp2, 14)
        angle = space.vec_angle(list1, list2, use_cross=False)
        np.testing.assert_almost_equal(angle, exp2, 12)

    def test_tuple(self) -> None:
        tuple1 = (self.vec1, self.vec2, self.vec3, self.vec1)
        tuple2 = (self.vec2, self.vec1, self.vec1, self.vec1)
        exp1 = np.array((0.0, self.exp1, self.exp2, 0.0))
        exp2 = np.array((self.exp1, self.exp1, self.exp2, 0.0))
        angle = space.vec_angle(tuple1, self.vec1)
        np.testing.assert_almost_equal(angle, exp1, 14)
        angle = space.vec_angle(self.vec1, tuple1)
        np.testing.assert_almost_equal(angle, exp1, 14)
        angle = space.vec_angle(tuple1, tuple2)
        np.testing.assert_almost_equal(angle, exp2, 14)
        angle = space.vec_angle(tuple1, tuple2, use_cross=False)
        np.testing.assert_almost_equal(angle, exp2, 12)

    def test_bad_sizes(self) -> None:
        prng = np.random.default_rng()
        with self.assertRaises(ValueError):
            space.vec_angle(prng.random((3, 4)), prng.random((2, 4)))
        with self.assertRaises(ValueError):
            space.vec_angle(prng.random((3, 3)), prng.random((3, 5)))

    def test_not_normalized(self) -> None:
        angle = space.vec_angle(np.array([0, 2.0, 0]), np.array([0.0, -5.0, 5.0]), normalized=False, use_cross=True)
        self.assertAlmostEqual(angle, 3 * np.pi / 4, 14)  # type: ignore[misc]
        angle = space.vec_angle(np.array([0, 2.0, 0]), np.array([0.0, -5.0, 5.0]), normalized=False, use_cross=False)
        self.assertAlmostEqual(angle, 3 * np.pi / 4, 14)  # type: ignore[misc]

    def test_4d_vector(self) -> None:
        angle = space.vec_angle(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0]), use_cross=False)
        self.assertAlmostEqual(angle, np.pi / 2)  # type: ignore[misc]
        with self.assertRaises(ValueError):
            space.vec_angle(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0]), use_cross=True)

    def test_2d_vector(self) -> None:
        vec1 = np.array([1.0, 0.0])
        vec2a = np.array([-0.5, np.sqrt(3) / 2])
        vec2b = np.array([-0.5, -np.sqrt(3) / 2])
        exp = 2 * np.pi / 3  # between 2D vectors
        angle = space.vec_angle(vec1, vec2a, use_cross=False)
        self.assertAlmostEqual(angle, exp, 14)  # type: ignore[misc]
        angle = space.vec_angle(vec1, vec2b, use_cross=False)
        self.assertAlmostEqual(angle, exp, 14)  # type: ignore[misc]
        angle = space.vec_angle(vec1, vec2a, use_cross=True)
        self.assertAlmostEqual(angle, exp, 14)  # type: ignore[misc]
        angle = space.vec_angle(vec1, vec2b, use_cross=True)
        self.assertAlmostEqual(angle, exp, 14)  # type: ignore[misc]


# %% aerospace.cart2sph
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_cart2sph(unittest.TestCase):
    r"""
    Tests the aerospace.cart2sph function with the following cases:
        Single inputs
        Vector inputs
        Full loop
    """

    def setUp(self) -> None:
        self.xyz1 = (1.0, 0.0, 0.0)
        self.aer1 = (0.0, 0.0, 1.0)
        self.xyz2 = (0.0, -1.0, 0.0)
        self.aer2 = (-np.pi / 2, 0, 1)

    def test_single(self) -> None:
        az, el, rad = space.cart2sph(*self.xyz1)
        self.assertAlmostEqual(az, self.aer1[0], 14)
        self.assertAlmostEqual(el, self.aer1[1], 14)
        self.assertAlmostEqual(rad, self.aer1[2], 14)
        az, el, rad = space.cart2sph(*self.xyz2)
        self.assertAlmostEqual(az, self.aer2[0], 14)
        self.assertAlmostEqual(el, self.aer2[1], 14)
        self.assertAlmostEqual(rad, self.aer2[2], 14)

    def test_vectors(self) -> None:
        x = np.array([self.xyz1[0], self.xyz2[0]])
        y = np.array([self.xyz1[1], self.xyz2[1]])
        z = np.array([self.xyz1[2], self.xyz2[2]])
        exp_az = np.array([self.aer1[0], self.aer2[0]])
        exp_el = np.array([self.aer1[1], self.aer2[1]])
        exp_rad = np.array([self.aer1[2], self.aer2[2]])
        az, el, rad = space.cart2sph(x, y, z)
        np.testing.assert_array_almost_equal(az, exp_az, 14)
        np.testing.assert_array_almost_equal(el, exp_el, 14)
        np.testing.assert_array_almost_equal(rad, exp_rad, 14)

    def test_loop(self) -> None:
        num = 10
        prng = np.random.default_rng()
        x = 3 * prng.random(num)
        y = -4 * prng.random(num)
        z = 10 * prng.random(num)
        az, el, rad = space.cart2sph(x, y, z)
        x2, y2, z2 = space.sph2cart(az, el, rad)
        np.testing.assert_array_almost_equal(x, x2, 14)
        np.testing.assert_array_almost_equal(y, y2, 14)
        np.testing.assert_array_almost_equal(z, z2, 14)


# %% aerospace.sph2cart
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_sph2cart(unittest.TestCase):
    r"""
    Tests the aerospace.sph2cart function with the following cases:
        Single inputs
        Vector inputs
        Full loop
    """

    def setUp(self) -> None:
        self.xyz1 = (1.0, 0.0, 0.0)
        self.aer1 = (0.0, 0.0, 1.0)
        self.xyz2 = (0.0, -1.0, 0.0)
        self.aer2 = (-np.pi / 2, 0, 1)

    def test_single(self) -> None:
        x, y, z = space.sph2cart(*self.aer1)
        self.assertAlmostEqual(x, self.xyz1[0], 14)
        self.assertAlmostEqual(y, self.xyz1[1], 14)
        self.assertAlmostEqual(z, self.xyz1[2], 14)
        x, y, z = space.sph2cart(*self.aer2)
        self.assertAlmostEqual(x, self.xyz2[0], 14)
        self.assertAlmostEqual(y, self.xyz2[1], 14)
        self.assertAlmostEqual(z, self.xyz2[2], 14)

    def test_vectors(self) -> None:
        az = np.array([self.aer1[0], self.aer2[0]])
        el = np.array([self.aer1[1], self.aer2[1]])
        rad = np.array([self.aer1[2], self.aer2[2]])
        exp_x = np.array([self.xyz1[0], self.xyz2[0]])
        exp_y = np.array([self.xyz1[1], self.xyz2[1]])
        exp_z = np.array([self.xyz1[2], self.xyz2[2]])
        x, y, z = space.sph2cart(az, el, rad)
        np.testing.assert_array_almost_equal(x, exp_x, 14)
        np.testing.assert_array_almost_equal(y, exp_y, 14)
        np.testing.assert_array_almost_equal(z, exp_z, 14)

    def test_loop(self) -> None:
        num = 10
        prng = np.random.default_rng()
        az = 2 * np.pi * prng.random(num) - np.pi
        el = np.pi / 2 * prng.random(num)
        rad = 10 * prng.random(num)
        x, y, z = space.sph2cart(az, el, rad)
        az2, el2, rad2 = space.cart2sph(x, y, z)
        np.testing.assert_array_almost_equal(az, az2, 14)
        np.testing.assert_array_almost_equal(el, el2, 14)
        np.testing.assert_array_almost_equal(rad, rad2, 14)


# %% aerospace.rv2dcm
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv2dcm(unittest.TestCase):
    r"""
    Tests the aerospace.rv2dcm function with the following cases:
        Each axis
        Non-unity vector
    """

    def test_simple_rots(self) -> None:
        for axis in range(1, 4):
            for angle in [0.0, 1.0, -1.0, np.pi / 6, np.pi / 4, np.pi, 2 * np.pi, -3 * np.pi / 2]:
                vec = np.zeros(3)
                vec[axis - 1] = angle
                dcm = space.rv2dcm(vec)
                exp = space.rot(axis, angle)
                np.testing.assert_array_almost_equal(dcm, exp, decimal=14)

    def test_complex(self) -> None:
        vec = np.array([np.sqrt(2) / 2, 0, np.sqrt(2) / 2])
        dcm = space.rv2dcm(vec)
        mag = np.sqrt(np.sum(vec**2))
        quat = space.quat_norm(np.hstack((vec / mag * np.sin(mag / 2), np.cos(mag / 2))))
        exp = space.quat_to_dcm(quat)
        np.testing.assert_array_almost_equal(dcm, exp, decimal=14)


# %% aerospace.linear_interp
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_linear_interp(unittest.TestCase):
    r"""
    Tests the aerospace.linear_interp function with the following cases:
        Single axis
        Unsorted
        Extrapolate
        Vector axis
        Date single axis
        Date vector axis
        Vector lowpass (x4)
    """

    def setUp(self) -> None:
        self.x1 = np.arange(1.0, 5.1, 0.1)  # 40 pts
        self.x2 = np.arange(5.2, 9.2, 0.2)  # 20 pts
        self.x3 = np.arange(9.5, 14.5, 0.5)  # 10 pts
        self.m1 = 2.0
        self.m2 = -1.0
        self.m3 = 5.0
        self.b0 = -8.0
        self.y1 = self.m1 * (self.x1 - self.x1[0]) + self.b0 + self.m1
        self.y2 = self.m2 * (self.x2 - self.x2[0]) + self.y1[-1] + 0.2 * self.m2
        self.y3 = self.m3 * (self.x3 - self.x3[0]) + self.y2[-1] + 0.5 * self.m3
        self.x = np.hstack((self.x1, self.x2, self.x3))
        self.y = np.hstack([self.y1, self.y2, self.y3])
        self.xp = np.array([1.0, 5.0, 9.0, 14.0])
        self.yp: _N
        self.ix: _I
        self.yp, self.ix, _ = intersect(self.x, self.xp, return_indices=True, tolerance=1e-10)  # type: ignore[call-overload]
        self.yp = self.y[self.ix]

    def test_nominal(self) -> None:
        y = space.interp_vector(self.x, self.xp, self.yp)
        np.testing.assert_array_almost_equal(y, self.y, 12)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_unsorted(self) -> None:
        prng = np.random.default_rng()
        ix = np.arange(self.xp.size)
        while issorted(ix):
            prng.shuffle(ix)
        y = space.interp_vector(self.x, self.xp[ix], self.yp[ix], assume_sorted=False)
        np.testing.assert_array_almost_equal(y, self.y, 12)

    def test_extrapolate_numpy(self) -> None:
        xp = self.xp.copy()
        yp = self.yp.copy()
        xp[0] = self.x[5]
        yp[0] = self.y[5]
        xp[-1] = self.x[-5]
        yp[-1] = self.y[-5]
        exp = self.y.copy()
        exp[0:5] = 0.5
        exp[-4:] = 1000.0
        with self.assertRaises(ValueError) as context:
            space.interp_vector(self.x, xp, yp, left=0.5, right=1000.0)
        self.assertEqual(str(context.exception), "Desired points outside given xp array and extrapolation is False")
        y = space.interp_vector(self.x, xp, yp, left=0.5, right=1000.0, extrapolate=True)
        np.testing.assert_array_almost_equal(y, exp, 12)

    def test_vector(self) -> None:
        yp = np.vstack([self.yp, self.yp])
        y = space.interp_vector(self.x, self.xp, yp)
        exp = np.vstack([self.y, self.y])
        np.testing.assert_array_almost_equal(y, exp, 12)

    def test_date_single(self) -> None:
        x = np.datetime64("2024-12-25T00:00:00", NP_DATETIME_UNITS) + self.x * NP_ONE_SECOND
        xp = np.datetime64("2024-12-25T00:00:00", NP_DATETIME_UNITS) + self.xp * NP_ONE_SECOND
        y = space.interp_vector(x, xp, self.yp)
        np.testing.assert_array_almost_equal(y, self.y, 12)

    def test_date_vector(self) -> None:
        x = np.datetime64("2024-12-25T00:00:00", NP_DATETIME_UNITS) + self.x * NP_ONE_SECOND
        xp = np.datetime64("2024-12-25T00:00:00", NP_DATETIME_UNITS) + self.xp * NP_ONE_SECOND
        yp = np.vstack([self.yp, self.yp])
        y = space.interp_vector(x, xp, yp)
        exp = np.vstack([self.y, self.y])
        np.testing.assert_array_almost_equal(y, exp, 12)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_lowpass(self) -> None:
        x = np.arange(0, 10.1, 0.1)
        xp = np.array([0.0, 5.0, 10.0])
        yp = np.array([[0.0, 5.0, 0.0], [1.0, 5.0, 1.0]])
        y = space.interp_vector(x, xp, yp, btype="lowpass", filt_order=4)
        self.assertTrue(np.all(y < 5.0))

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            space.interp_vector(self.x, self.xp, self.yp, filt_order=2)
        with self.assertRaises(TypeError):
            space.interp_vector(self.x, self.xp, self.yp, btype="lowpass", left=np.nan)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
