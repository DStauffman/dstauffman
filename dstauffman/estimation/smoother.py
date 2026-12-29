r"""
Functions related to doing a backwards information smoother over a Kalman filter analysis.

Notes
-----
#.  Written by David C. Stauffer in July 2020.

"""

# ruff: noqa: N803, N806

# %% Imports
from __future__ import annotations

import doctest
from typing import TYPE_CHECKING
import unittest

from nubs import ncjit

from dstauffman import HAVE_NUMPY, mat_divide

if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from dstauffman.aerospace import KfRecord

    _N = NDArray[np.floating]
    _M = NDArray[np.floating]  # 2D


# %% _update_information
@ncjit
def _update_information(  # pylint: disable=too-many-positional-arguments  # noqa: PLR0917
    H: _M, Pz: _M, z: _N, K: _M, lambda_bar: _N, LAMBDA_bar: _M
) -> tuple[_N, _M]:
    r"""
    Update information vector and matrix using innovation.

    References
    ----------
    #.  Bierman, Gerald J., "Kalman Filter Related Smoothers", Appendix X.A of "Factorization
        Methods for Discrete Sequential Estimation", Academic Press, 1977.
        (Equations A.15 and A.16)

    Parameters
    ----------
    H : (n_meas, n_state) ndarray
        Measurement distribution matrix
    Pz : (n_meas, n_meas) ndarray
        Innovation covariance matrix
    z : (n_meas, ) ndarray
        innovation vector
    K : (n_state, n_meas) ndarray
        Kalman gain matrix
    lambda_bar : (n_state,) ndarray
        information vector before measurement update
    LAMBDA_bar : (n_state, n_state) ndarray
        information matrix before measurement update

    Returns
    -------
    lambda_hat : (n_state,) ndarray
        updated information vector
    LAMBDA_hat : (n_state, n_state) ndarray
        updated information matrix

    Examples
    --------
    >>> from dstauffman.estimation.smoother import _update_information
    >>> import numpy as np
    >>> num_states = 6
    >>> num_axes = 2
    >>> H = np.ones((num_axes, num_states), order="F")
    >>> Pz = np.eye(num_axes, num_axes, order="F")
    >>> K = np.ones((num_states, num_axes), order="F")
    >>> z = np.ones(num_axes)
    >>> lambda_bar = np.ones(num_states)
    >>> LAMBDA_bar = np.ones((num_states, num_states))
    >>> (lambda_hat, LAMBDA_hat) = _update_information(H, Pz, z, K, lambda_bar, LAMBDA_bar)

    """
    # fmt: off
    delta_lambda = -H.T @ (mat_divide(Pz, z) + K.T @ lambda_bar)
    I            = np.hstack((np.eye(K.shape[0]), np.zeros((K.shape[0], H.shape[1] - K.shape[0]))))  # noqa: E741
    I_minus_KH   = I - K @ H
    lambda_hat   = lambda_bar + delta_lambda
    LAMBDA_hat   = I_minus_KH.T @ LAMBDA_bar @ I_minus_KH + H.T @ mat_divide(Pz, H)
    # fmt: on
    return (lambda_hat, LAMBDA_hat)


# %% bf_smoother
def bf_smoother(kf_record: KfRecord, lambda_bar: _N | None = None, LAMBDA_bar: _M | None = None) -> tuple[_M, _M, _N]:
    r"""
    Modified Bryson Frasier smoother.

    Parameters
    ----------
    kf_record : class dstauffman.aerospace.KfRecord
        Record of all the interval Kalman Filter calculations
    lambda_bar : (n_state, ) ndarray, optional
        final boundary condition on information vector, default is zeros
    LAMBDA_bar : (n_state, n_state) ndarray, optional
        final boundary condition on information matrix, default is zeros

    Returns
    -------
    x_delta        : (N, M) ndarray
        Change to state computed by smoothing. Add this to the filtered state to get the smoothed state.
    lambda_bar     : (N, ) ndarray
        initial information vector
    LAMBDA_bar : (N, N) ndarray
        initial information matrix

    Notes
    -----
    #.  Implements a modified Bryson-Frasier (BF) backward smoother
    #.  Inputs define state dynamics and measurement matrices and innovation vector from the
        forward pass of a Kalman filter. Output is the smoothed state.
    #.  BF smoother requires input of the Kalman gain K used on the forward pass as well as the
        forward pass state and innovation covariances.
    #.  The state covariance P is the one after the measurement update, and x_delta is to be added to the state from
        after the measurement update.
    #.  The state transition matrix at each point is the one that propagates the state from the previous point.
    #.  To smooth a long record in pieces, have them share a common point, and use the information vector and matrix
        returned from the later piece as the final boundary conditions for the earlier one.

    References
    ----------
    #.  Bierman, Gerald J., "Kalman Filter Related Smoothers", Appendix X.A of "Factorization
        Methods for Discrete Sequential Estimation", Academic Press, 1977.

    Examples
    --------
    Run a Kalman filter that estimates a constant from a few noisy measurements
    >>> from dstauffman.aerospace import KfRecord
    >>> from dstauffman.estimation import bf_smoother, calculate_kalman_gain, update_covariance
    >>> import numpy as np
    >>> meas = np.array([[5.1, 4.8, 5.3, 4.9]])
    >>> x = np.zeros(1)
    >>> P = np.array([[100.0]])
    >>> H = np.array([[1.0]])
    >>> R = np.array([[1.0]])
    >>> state = np.empty((1, 4))
    >>> kf_record = KfRecord(num_points=4, num_active=1, num_states=1, num_axes=1)
    >>> for i in range(4):
    ...     z = meas[:, i] - H @ x
    ...     K, Pz = calculate_kalman_gain(P, H, R, return_innov_cov=True)
    ...     x = x + K @ z
    ...     P = update_covariance(P, K, H, inplace=False)
    ...     state[:, i] = x
    ...     kf_record.time[i] = float(i)
    ...     kf_record.stm[:, :, i] = np.eye(1)
    ...     kf_record.P[:, :, i] = P
    ...     kf_record.H[:, :, i] = H
    ...     kf_record.Pz[:, :, i] = Pz
    ...     kf_record.K[:, :, i] = K
    ...     kf_record.z[:, i] = z
    >>> with np.printoptions(precision=4):
    ...     print(state)
    [[5.0495 4.9254 5.0498 5.0125]]

    Smooth the results, where every point now has the benefit of all the measurements
    >>> (x_delta, lambda_bar, LAMBDA_bar) = bf_smoother(kf_record)
    >>> with np.printoptions(precision=4):
    ...     print(state + x_delta)
    [[5.0125 5.0125 5.0125 5.0125]]

    """
    # % Assertions for typing
    assert kf_record.H is not None
    assert kf_record.K is not None
    assert kf_record.P is not None
    assert kf_record.Pz is not None
    assert kf_record.stm is not None
    assert kf_record.time is not None
    assert kf_record.z is not None

    # % Initialization, set defaults
    # fmt: off
    n_state  = kf_record.H.shape[1]
    n_active = kf_record.K.shape[0]
    n_time   = kf_record.time.size
    # fmt: on

    # Storage for smoothed state updates
    x_delta = np.zeros((n_time, n_active)).T
    if LAMBDA_bar is None:
        # If starting at the end of a datafile, set
        # Terminal boundary condition for
        # backward information matrix. Otherwise, use input value
        LAMBDA_bar = np.zeros((n_state, n_state))
    if lambda_bar is None:
        # If starting at the end of a datafile, set
        # Terminal boundary condition for
        # backward information vector. Otherwise, use input value
        lambda_bar = np.zeros(n_state)
    if kf_record.H.size == 0:
        # if all H matricies are empty, no stars were seen
        # compute all x_delta with same lambda_bar, then return
        for i in range(n_time):
            x_delta[:, i] = -kf_record.P[:, :, i] @ lambda_bar
        return (x_delta, lambda_bar, LAMBDA_bar)

    # Use Fortran ordering, so that the data for each point is contiguous, which is faster in numba.  This doesn't copy
    # arrays that are already in this order, but the order can be lost, such as when loading from disk.
    # fmt: off
    H_all  = np.asfortranarray(kf_record.H)
    Pz_all = np.asfortranarray(kf_record.Pz)
    K_all  = np.asfortranarray(kf_record.K)
    z_all  = np.asfortranarray(kf_record.z)
    # fmt: on

    # % Final point
    # Compute smoothed state delta x_delta from  backward propagated information vector
    x_delta[:, -1] = -kf_record.P[:, :, -1] @ lambda_bar
    # Update information vector using innovation
    # fmt: off
    H  = H_all[:, :, -1]
    Pz = Pz_all[:, :, -1]
    K  = K_all[:, :, -1]
    z  = z_all[:, -1]
    # fmt: on
    # Update information
    lambda_hat, LAMBDA_hat = _update_information(H, Pz, z, K, lambda_bar, LAMBDA_bar)

    # % Backwards time loop
    for i in range(n_time - 2, -1, -1):
        stm = kf_record.stm[:, :, i + 1]  # TODO: why is this i+1? # TODO: allow unpacking function here?
        # Create local copies of current filter data matrices
        # fmt: off
        P  = kf_record.P[:, :, i]
        H  = H_all[:, :, i]
        Pz = Pz_all[:, :, i]
        K  = K_all[:, :, i]
        z  = z_all[:, i]
        # fmt: on
        # Propagate information vector and matrix backwards
        lambda_bar = stm.T @ lambda_hat
        LAMBDA_bar = stm.T @ LAMBDA_hat @ stm
        # %Compute smoothed state update from forward filtered state and backward
        # propagated information vector
        x_delta[:, i] = -P @ lambda_bar
        # Update information
        lambda_hat, LAMBDA_hat = _update_information(H, Pz, z, K, lambda_bar, LAMBDA_bar)

    return (x_delta, lambda_bar, LAMBDA_bar)


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_estimation_smoother", exit=False)
    doctest.testmod(verbose=False)
