r"""
Test file for the `smoother` module of the "dstauffman.estimation" library.

Notes
-----
#.  Written by David C. Stauffer in July 2020.

"""

# %% Imports
import copy
import unittest
from unittest.mock import patch

from dstauffman import HAVE_NUMPY
from dstauffman.aerospace import KfRecord
import dstauffman.estimation as estm

if HAVE_NUMPY:
    import numpy as np


# %% estimation.smoother._update_information
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_estimation_smoother__update_information(unittest.TestCase):
    r"""
    Tests the estimation.smoother._update_information function with the following cases:
        Nominal
    """

    def setUp(self) -> None:
        num_states = 6
        num_axes = 2
        self.H = np.ones((num_axes, num_states), order="F")
        self.Pz = np.eye(num_axes, num_axes, order="F")
        self.K = np.ones((num_states, num_axes), order="F")
        self.z = np.ones(num_axes)
        self.lambda_bar = np.ones(num_states)
        self.LAMBDA_bar = np.ones((num_states, num_states))

    def test_nominal(self) -> None:
        lambda_hat, LAMBDA_hat = estm.smoother._update_information(
            self.H, self.Pz, self.z, self.K, self.lambda_bar, self.LAMBDA_bar
        )
        # lambda: 1 - 2 axes * (z=1 + K.T @ lambda_bar=6)
        np.testing.assert_allclose(lambda_hat, np.full(6, -13.0), rtol=1e-13)
        # LAMBDA: (1 - 6 * 2)**2 from (I-KH).T @ LAMBDA_bar @ (I-KH), plus 2 from H.T @ H
        np.testing.assert_allclose(LAMBDA_hat, np.full((6, 6), 123.0), rtol=1e-13)


# %% estimation.bf_smoother
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_estimation_bf_smoother(unittest.TestCase):
    r"""
    Tests the estimation.bf_smoother function with the following cases:
        Nominal (compared to a batch least squares solution)
        Smoothed in two pieces
        Single point
        No measurements
        Array ordering
    """

    def setUp(self) -> None:
        # run a Kalman filter with two states (position and velocity) and measurements of the position
        num_points = 8
        num_states = 2
        self.kf_record = KfRecord(num_points=num_points, num_active=num_states, num_states=num_states, num_axes=1)
        assert self.kf_record.time is not None
        assert self.kf_record.P is not None
        assert self.kf_record.stm is not None
        assert self.kf_record.H is not None
        assert self.kf_record.Pz is not None
        assert self.kf_record.K is not None
        assert self.kf_record.z is not None
        meas = np.array([0.3, 1.1, -0.4, 2.0, 2.7, 1.9, 4.2, 5.0])
        P = np.diag([4.0, 4.0])
        Q = np.diag([0.01, 0.02])
        H = np.array([[1.0, 0.0]])
        R = np.array([[0.25]])
        x = np.zeros(num_states)
        self.x_filt = np.zeros((num_states, num_points))
        for i in range(num_points):
            # vary the time step, so that using the wrong state transition matrix gives the wrong answer
            stm = np.array([[1.0, 0.5 + 0.2 * i], [0.0, 1.0]])
            if i > 0:
                x = stm @ x
                P = stm @ P @ stm.T + Q
            Pz = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(Pz)
            z = meas[i] - H @ x
            x = x + K @ z
            P = (np.eye(num_states) - K @ H) @ P
            self.x_filt[:, i] = x
            self.kf_record.time[i] = float(i)
            self.kf_record.stm[:, :, i] = stm
            self.kf_record.P[:, :, i] = P
            self.kf_record.H[:, :, i] = H
            self.kf_record.Pz[:, :, i] = Pz
            self.kf_record.K[:, :, i] = K
            self.kf_record.z[:, i] = z
        # solve for all the states at once using weighted least squares on the initial state, dynamics, and measurements
        A = np.zeros((num_points * (num_states + 1), num_points * num_states))
        b = np.zeros(A.shape[0])
        A[:2, :2] = np.eye(num_states) / 2.0
        weight = np.diag(1.0 / np.sqrt(np.diag(Q)))
        for i in range(1, num_points):
            A[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = weight
            A[2 * i : 2 * i + 2, 2 * i - 2 : 2 * i] = -weight @ self.kf_record.stm[:, :, i]
        for i in range(num_points):
            A[2 * num_points + i, 2 * i] = 2.0
            b[2 * num_points + i] = 2.0 * meas[i]
        self.exp = np.linalg.lstsq(A, b, rcond=None)[0].reshape(num_points, num_states).T

    def test_nominal(self) -> None:
        # all the points, including the first one, should match the batch solution
        x_delta, _, _ = estm.bf_smoother(self.kf_record)
        self.assertGreater(np.min(np.max(np.abs(self.x_filt - self.exp)[:, :-1], axis=0)), 1e-3)
        np.testing.assert_allclose(self.x_filt + x_delta, self.exp, rtol=0.0, atol=1e-12)

    def test_pieces(self) -> None:
        early = copy.deepcopy(self.kf_record)
        early.keep_subset(np.arange(0, 4))
        later = copy.deepcopy(self.kf_record)
        later.keep_subset(np.arange(3, 8))
        x_delta, lambda_bar, LAMBDA_bar = estm.bf_smoother(self.kf_record)
        x_later, lambda_later, LAMBDA_later = estm.bf_smoother(later)
        x_early, lambda_early, LAMBDA_early = estm.bf_smoother(early, lambda_later, LAMBDA_later)
        np.testing.assert_allclose(x_later, x_delta[:, 3:], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(x_early, x_delta[:, :4], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(lambda_early, lambda_bar, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(LAMBDA_early, LAMBDA_bar, rtol=0.0, atol=1e-12)

    def test_single_point(self) -> None:
        self.kf_record.keep_subset(np.array([2]))
        assert self.kf_record.P is not None
        x_delta, lambda_bar, _ = estm.bf_smoother(self.kf_record, np.array([1.0, 2.0]))
        np.testing.assert_allclose(x_delta[:, 0], -self.kf_record.P[:, :, 0] @ np.array([1.0, 2.0]), rtol=1e-14)
        np.testing.assert_array_equal(lambda_bar, np.array([1.0, 2.0]))

    def test_no_measurements(self) -> None:
        self.kf_record.H = np.zeros((0, 2, 8))
        assert self.kf_record.P is not None
        x_delta, lambda_bar, LAMBDA_bar = estm.bf_smoother(self.kf_record, np.array([1.0, 2.0]))
        for i in range(8):
            np.testing.assert_allclose(x_delta[:, i], -self.kf_record.P[:, :, i] @ np.array([1.0, 2.0]), rtol=1e-14)
        np.testing.assert_array_equal(lambda_bar, np.array([1.0, 2.0]))
        np.testing.assert_array_equal(LAMBDA_bar, np.zeros((2, 2)))

    def test_array_ordering(self) -> None:
        # numba is slower, and warns about it when compiling, if the arrays are not contiguous
        exp, _, _ = estm.bf_smoother(self.kf_record)
        for field in ("P", "stm", "H", "Pz", "K", "z"):
            setattr(self.kf_record, field, np.ascontiguousarray(getattr(self.kf_record, field)))
        assert self.kf_record.K is not None
        self.assertFalse(self.kf_record.K[:, :, 0].flags.forc)
        func = estm.smoother._update_information
        with patch("dstauffman.estimation.smoother._update_information", side_effect=func) as mock_func:
            x_delta, _, _ = estm.bf_smoother(self.kf_record)
        self.assertEqual(mock_func.call_count, 8)
        for call in mock_func.call_args_list:
            for arg in call.args:
                self.assertTrue(arg.flags.forc)
        np.testing.assert_allclose(x_delta, exp, rtol=0.0, atol=1e-12)
        # the original data should not be modified
        self.assertFalse(self.kf_record.K[:, :, 0].flags.forc)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
