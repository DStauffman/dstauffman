r"""
Test file for the `utils_log` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in March 2015.  Split to separate file in June 2020.

"""

# %% Imports
from __future__ import annotations

from typing import TYPE_CHECKING
import unittest
from unittest.mock import Mock, patch

from slog import LogLevel

import dstauffman as dcs

if dcs.HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _N = NDArray[np.floating]


# %% fix_rollover
@unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
@patch("dstauffman.utils_log.logger")
class Test_fix_rollover(unittest.TestCase):
    r"""
    Tests the fix_rollover function with the following cases:
        Nominal
        Matrix dim 1
        Matrix dim 2
        Log level 1
        Optional inputs
    """

    def setUp(self) -> None:
        # fmt: off
        self.data  = np.array([1, 2, 3, 4, 5, 6, 0, 1,  3,  6,  0,  6,  5, 2])
        self.data2 = np.array([], dtype=int)
        self.exp   = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 13, 12, 9])
        self.roll  = 7
        self.axis: int | None = None
        # fmt: on

    def test_nominal(self, mock_logger: Mock) -> None:
        unrolled = dcs.fix_rollover(self.data, self.roll)
        np.testing.assert_array_equal(unrolled, self.exp)
        mock_logger.log.assert_any_call(LogLevel.L6, "corrected %s top to bottom rollover(s)", 2)
        mock_logger.log.assert_called_with(LogLevel.L6, "corrected %s bottom to top rollover(s)", 1)
        self.assertEqual(mock_logger.log.call_count, 2)

    def test_matrix_dim1(self, mock_logger: Mock) -> None:
        self.axis = 0
        data = np.vstack((self.data, self.data))
        exp = np.vstack((self.data, self.data))
        unrolled = dcs.fix_rollover(data, self.roll, axis=self.axis)
        np.testing.assert_array_equal(unrolled, exp)
        mock_logger.log.assert_not_called()

    def test_matrix_dim2(self, mock_logger: Mock) -> None:
        self.axis = 1
        self.data2 = np.vstack((self.data, self.data))
        exp = np.vstack((self.exp, self.exp))
        unrolled = dcs.fix_rollover(self.data2, self.roll, axis=self.axis)
        np.testing.assert_array_equal(unrolled, exp)
        mock_logger.log.assert_any_call(LogLevel.L6, "corrected %s top to bottom rollover(s)", 2)
        mock_logger.log.assert_called_with(LogLevel.L6, "corrected %s bottom to top rollover(s)", 1)
        self.assertEqual(mock_logger.log.call_count, 4)

    def test_non_integer_roll(self, mock_logger: Mock) -> None:
        exp = np.arange(0.0, 10.1, 0.1)
        roll = 3.35
        data: _N = roll * ((exp / roll) % 1.0)
        unrolled = dcs.fix_rollover(data, roll)
        np.testing.assert_array_almost_equal(unrolled, exp, decimal=12)
        mock_logger.log.assert_called_once_with(LogLevel.L6, "corrected %s top to bottom rollover(s)", 2)

    def test_signed_rollover(self, mock_logger: Mock) -> None:
        exp = np.arange(21)
        data = np.array([0, 1, 2, 3, -4, -3, -2, -1, 0, 1, 2, 3, -4, -3, -2, -1, 0, 1, 2, 3, -4])
        roll = 8
        unrolled = dcs.fix_rollover(data, roll)
        np.testing.assert_array_equal(unrolled, exp)
        mock_logger.log.assert_called_with(LogLevel.L6, "corrected %s top to bottom rollover(s)", 3)

    def test_empty(self, mock_logger: Mock) -> None:
        data = dcs.fix_rollover(np.array([]), self.roll)
        self.assertEqual(data.ndim, 1)
        self.assertEqual(data.size, 0)

    def test_bad_ndims(self, mock_logger: Mock) -> None:
        with self.assertRaises(ValueError) as context:
            dcs.fix_rollover(np.zeros((2, 5)), self.roll)
        self.assertEqual(str(context.exception), 'Input argument "data" must be a vector.')

    def test_bad_axis(self, mock_logger: Mock) -> None:
        with self.assertRaises(AssertionError):
            dcs.fix_rollover(np.zeros((2, 3, 4)), self.roll, axis=2)
        with self.assertRaises(ValueError) as context:
            dcs.fix_rollover(np.zeros((2, 5)), self.roll, axis=2)
        self.assertEqual(str(context.exception), 'Unexpected axis: "2".')

    def test_with_nans(self, mock_logger: Mock) -> None:
        data = self.data.astype(float, copy=True)
        exp = self.exp.astype(float, copy=True)
        data[2] = np.nan
        exp[2] = np.nan
        unrolled = dcs.fix_rollover(data, self.roll)
        np.testing.assert_array_equal(unrolled, exp)
        mock_logger.log.assert_any_call(LogLevel.L6, "corrected %s top to bottom rollover(s)", 2)
        mock_logger.log.assert_called_with(LogLevel.L6, "corrected %s bottom to top rollover(s)", 1)
        self.assertEqual(mock_logger.log.call_count, 2)

    def test_high_rate_double_roll(self, mock_logger: Mock) -> None:
        time = np.arange(40.0)
        sign = 0.999 - np.mod(time / 10, 2)
        vel = np.where(sign > 0, np.mod(time, 10.0), np.mod(9.0 - time, 10.0) + 1.0)
        pos = np.cumsum(vel)
        roll = 8.25
        rolled_pos = pos - roll * np.floor(pos / roll)
        unrolled_pos = dcs.fix_rollover(rolled_pos, roll, check_accel=True, sigma=2.5)  # type: ignore[call-overload]
        np.testing.assert_array_equal(unrolled_pos, pos)
        mock_logger.log.assert_any_call(LogLevel.L6, "corrected %s top to bottom rollover(s)", 5)
        mock_logger.log.assert_any_call(LogLevel.L6, "corrected %s bottom to top rollover(s)", 3)
        mock_logger.log.assert_any_call(LogLevel.L6, "corrected %s rollovers due to acceleration checks", 4)
        self.assertGreater(mock_logger.log.call_count, 3)

    def test_outlier_options(self, mock_logger: Mock) -> None:
        # the rate increases to more than half the roll, so it can only be found from the acceleration
        exp = np.cumsum(np.hstack((np.full(50, 1.0), np.full(50, 6.0))))
        data = exp % 10
        self.assertGreater(np.max(np.abs(dcs.fix_rollover(data, 10) - exp)), 100)
        for kwargs in ({}, {"sigma": 4.0}, {"num_iters": 1}, {"hardmax": 5.0}):
            with self.subTest(kwargs=kwargs):
                unrolled = dcs.fix_rollover(data, 10, check_accel=True, **kwargs)
                np.testing.assert_allclose(unrolled, exp, atol=1e-12)

    def test_bad_outlier_options(self, mock_logger: Mock) -> None:
        for name in ("inplace", "return_stats"):
            for check_accel in (True, False):
                with self.subTest(name=name, check_accel=check_accel):
                    with self.assertRaises(TypeError) as context:
                        dcs.fix_rollover(self.data, self.roll, check_accel=check_accel, **{name: True})
                    self.assertEqual(str(context.exception), f"Unexpected keyword argument(s): {name}.")


# %% remove_outliers
@unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
@patch("dstauffman.utils_log.logger")
class Test_remove_outliers(unittest.TestCase):
    r"""
    Tests the remove_outliers function with the following cases:
        Nominal
        2D
        Inplace
        Stats
    """

    def setUp(self) -> None:
        self.prng = np.random.default_rng()
        self.x = 0.6 * self.prng.random(1000)
        self.x[5] = 1e5
        self.x[15] = 1e24
        self.x[100] = np.nan
        self.x[200] = np.nan

    def test_nominal(self, mock_logger: Mock) -> None:
        y = dcs.remove_outliers(self.x)
        self.assertEqual(self.x[0], y[0])
        self.assertEqual(self.x[5], 1e5)
        self.assertTrue(np.isnan(y[5]))
        self.assertTrue(np.isnan(y[15]))
        mock_logger.log.assert_any_call(LogLevel.L6, "Number of NaNs = %s", 2)
        mock_logger.log.assert_any_call(LogLevel.L6, "Number of outliers = %s", 2)

    def test_sigma(self, mock_logger: Mock) -> None:
        x = self.prng.random(10000)
        x[50] = 4.0
        y = dcs.remove_outliers(x, sigma=3.0)
        self.assertTrue(np.isnan(y[50]))
        y = dcs.remove_outliers(x, sigma=10.0)
        self.assertFalse(np.any(np.isnan(y)))

    def test_2d_axis(self, mock_logger: Mock) -> None:
        x = 1e-3 * self.prng.random((3, 5000))
        x[0, 10] = 1e5
        x[1, 20] = 1e3
        x[0, 30] = 1.4e-3
        for axis in [0, 1, None]:
            y = dcs.remove_outliers(x, axis=axis, sigma=3.0)  # type: ignore[call-overload]
            self.assertEqual(y.shape, (3, 5000))
            if axis in {1, None}:
                self.assertTrue(np.isnan(y[0, 10]))
                self.assertTrue(np.isnan(y[1, 20]))
            else:
                self.assertFalse(np.isnan(y[0, 10]))
                self.assertFalse(np.isnan(y[1, 20]))
            self.assertFalse(np.isnan(y[0, 30]))

    def test_inplace(self, mock_logger: Mock) -> None:
        y = dcs.remove_outliers(self.x, inplace=True)  # type: ignore[call-overload]
        self.assertIs(y, self.x)

    def test_stats(self, mock_logger: Mock) -> None:
        y, num_replaced, rms_initial, rms_removed = dcs.remove_outliers(self.x, return_stats=True)  # type: ignore[call-overload]
        self.assertEqual(self.x[0], y[0])
        self.assertEqual(self.x[5], 1e5)
        self.assertTrue(np.isnan(y[5]))
        self.assertTrue(np.isnan(y[15]))
        self.assertEqual(num_replaced, 2)
        self.assertGreater(rms_initial, rms_removed)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
