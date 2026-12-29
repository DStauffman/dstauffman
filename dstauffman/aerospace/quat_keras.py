r"""
Contains generic quaternion utilities optimized for use by keras (tensorflow, torch and/or jax).

Notes
-----
#.  Written by David C. Stauffer in November 2024.

"""

# %% Imports
from __future__ import annotations

import doctest
import importlib.util
from typing import TYPE_CHECKING
import unittest

from dstauffman import HAVE_KERAS

if HAVE_KERAS:
    import keras

    if keras.backend.backend() == "jax":
        # Enforces actual double precision calculations
        import jax.numpy as ops  # type: ignore[import-not-found]
    else:
        from keras import ops
elif importlib.util.find_spec("jax") is not None:
    import jax.numpy as ops  # pylint: disable=ungrouped-imports

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    _Q = NDArray[np.floating]  # shape (..., 4)
    _V = NDArray[np.floating]  # shape (..., 3)


# %% Functions - enforce_pos_scalar_keras
def enforce_pos_scalar_keras(quat: _Q) -> _Q:
    r"""
    Forces the scalar component to always be positive.

    Parameters
    ----------
    quat : (4, ) or (N, 4) array
        Quaternion, or quaternions

    Returns
    -------
    (4, ) or (N, 4) array
        Equivalent quaternion with a scalar component that isn't negative

    Examples
    --------
    >>> from dstauffman.aerospace import enforce_pos_scalar_keras
    >>> import numpy as np
    >>> quat = np.array([0.1, 0.1, -0.7, -0.7])
    >>> print(np.round(np.asarray(enforce_pos_scalar_keras(quat)), 4))  # doctest: +SKIP
    [-0.1 -0.1  0.7  0.7]

    """
    ix = quat[..., 3] < 0
    if ops.ndim(ix) == 0:
        return -quat if ix else quat
    return ops.where(ix[:, None], -quat, quat)  # type: ignore[no-any-return]


# %% Functions - qrot_keras
def qrot_keras(axis: int, angle: float) -> _Q:
    r"""
    Construct a quaternion expressing a rotation about a single axis.

    Parameters
    ----------
    axis : int
        Axis to rotate about, from {1, 2, 3}
    angle : float
        Angle of rotation [rad]

    Returns
    -------
    (4, ) array
        Quaternion for the given rotation

    Examples
    --------
    >>> from dstauffman.aerospace import qrot_keras
    >>> import numpy as np
    >>> print(np.round(np.asarray(qrot_keras(3, np.pi / 2)), 4))  # doctest: +SKIP
    [0.     0.     0.7071 0.7071]

    """
    c = ops.cos(angle / 2)
    s = ops.sign(c) * ops.sin(angle / 2)
    # TODO: vectorize this (is it possible with tensorflow assign at once?)
    if axis == 1:
        quat = ops.array([s, 0.0, 0.0, ops.abs(c)], dtype="float64")
    elif axis == 2:
        quat = ops.array([0.0, s, 0.0, ops.abs(c)], dtype="float64")
    elif axis == 3:
        quat = ops.array([0.0, 0.0, s, ops.abs(c)], dtype="float64")
    return quat  # type: ignore[no-any-return]


# %% Functions - quat_inv_keras
def quat_inv_keras(quats: _Q) -> _Q:
    r"""
    Return the inverse of normalized quaternions.

    Parameters
    ----------
    quats : (4, ) or (N, 4) array
        Quaternion, or quaternions

    Returns
    -------
    (4, ) or (N, 4) array
        Inverse quaternion, or quaternions

    Examples
    --------
    >>> from dstauffman.aerospace import quat_inv_keras
    >>> import numpy as np
    >>> quats = np.array([0.5, -0.5, 0.5, 0.5])
    >>> print(np.round(np.asarray(quat_inv_keras(quats)), 4))  # doctest: +SKIP
    [-0.5  0.5 -0.5  0.5]

    """
    return ops.stack([-quats[..., 0], -quats[..., 1], -quats[..., 2], quats[..., 3]], axis=ops.ndim(quats) - 1)  # type: ignore[no-any-return]


# %% Functions - quat_norm_keras
def quat_norm_keras(quats: _Q) -> _Q:
    r"""
    Normalize quaternion.

    Parameters
    ----------
    quats : (4, ) or (N, 4) array
        Quaternion, or quaternions

    Returns
    -------
    (4, ) or (N, 4) array
        Quaternion, or quaternions, with a magnitude of one

    Examples
    --------
    >>> from dstauffman.aerospace import quat_norm_keras
    >>> import numpy as np
    >>> quats = np.array([0.0, 3.0, 0.0, 4.0])
    >>> print(np.round(np.asarray(quat_norm_keras(quats)), 4))  # doctest: +SKIP
    [0.  0.6 0.  0.8]

    """
    return quats / ops.sqrt(ops.sum(quats**2, axis=-1, keepdims=True))  # type: ignore[no-any-return]


# %% Functions - quat_mult_keras
def quat_mult_keras(a: _Q, b: _Q) -> _Q:
    r"""
    Multiply quaternions together.

    Parameters
    ----------
    a : (4, ) or (N, 4) array
        First quaternion, or quaternions
    b : (4, ) or (N, 4) array
        Second quaternion, or quaternions

    Returns
    -------
    (4, ) or (N, 4) array
        Product of the quaternions, normalized and with a positive scalar component

    Examples
    --------
    >>> from dstauffman.aerospace import quat_mult_keras
    >>> import numpy as np
    >>> quat1 = np.array([0.5, -0.5, 0.5, 0.5])
    >>> quat2 = np.array([0.6, 0.0, 0.0, 0.8])
    >>> print(np.round(np.asarray(quat_mult_keras(quat1, quat2)), 4))  # doctest: +SKIP
    [ 0.7 -0.7  0.1  0.1]

    """
    # fmt: off
    c = ops.transpose(ops.array([
         b[..., 0] * a[..., 3] + b[..., 1] * a[..., 2] - b[..., 2] * a[..., 1] + b[..., 3] * a[..., 0],
        -b[..., 0] * a[..., 2] + b[..., 1] * a[..., 3] + b[..., 2] * a[..., 0] + b[..., 3] * a[..., 1],
         b[..., 0] * a[..., 1] - b[..., 1] * a[..., 0] + b[..., 2] * a[..., 3] + b[..., 3] * a[..., 2],
        -b[..., 0] * a[..., 0] - b[..., 1] * a[..., 1] - b[..., 2] * a[..., 2] + b[..., 3] * a[..., 3],
    ], dtype=a.dtype))
    # fmt: on
    return quat_norm_keras(enforce_pos_scalar_keras(c))


# %% Functions - quat_prop_keras
def quat_prop_keras(quat: _Q, dx: _V) -> _Q:  # TODO: put into dstauffman.aerospace
    r"""
    Updates a quaternion from a given delta state.

    Parameters
    ----------
    quat : (4, ) or (N, 4) array
        Quaternion, or quaternions
    dx : (3, ) or (N, 3) array
        Delta state, as a rotation vector [rad]

    Returns
    -------
    (4, ) or (N, 4) array
        Updated quaternion, or quaternions

    Examples
    --------
    >>> from dstauffman.aerospace import quat_prop_keras
    >>> import numpy as np
    >>> quat = np.array([0.0, 0.0, 0.0, 1.0])
    >>> dx = np.array([0.02, 0.0, -0.04])
    >>> print(np.round(np.asarray(quat_prop_keras(quat, dx)), 4))  # doctest: +SKIP
    [ 0.01    0.     -0.02    0.9998]

    """
    # calculate magnitude of propagation
    dq_mag = ops.sqrt(ops.sum(dx**2, axis=-1, keepdims=True))
    non_zero = dq_mag > 1e-14
    den = ops.where(non_zero, dq_mag, ops.ones_like(dq_mag))
    fact = ops.sin(dq_mag / 2) / den
    vec = ops.where(non_zero, fact * dx, ops.zeros_like(dq_mag))
    scalar = ops.where(non_zero, ops.cos(dq_mag / 2), ops.ones_like(dq_mag))
    delta_quat = ops.hstack([vec, scalar])
    quat_new = quat_norm_keras(quat_mult_keras(delta_quat, quat))
    return quat_new


# %% Functions - quat_times_vector_keras
def quat_times_vector_keras(quat: _Q, v: _V) -> _Q:
    r"""
    Multiply quaternion(s) against vector(s).

    Parameters
    ----------
    quat : (4, ) or (N, 4) array
        Quaternion, or quaternions
    v : (3, ) or (N, 3) array
        Vector, or vectors

    Returns
    -------
    (3, ) or (N, 3) array
        Vector, or vectors, expressed in the new frame

    Examples
    --------
    >>> from dstauffman.aerospace import quat_times_vector_keras
    >>> import numpy as np
    >>> quat = np.array([0.6, 0.0, 0.0, 0.8])
    >>> v = np.array([0.0, 1.0, 0.0])
    >>> print(np.round(np.asarray(quat_times_vector_keras(quat, v)), 4))  # doctest: +SKIP
    [ 0.    0.28 -0.96]

    """
    # fmt: off
    qv = ops.array([
         quat[..., 1] * v[..., 2] - quat[..., 2] * v[..., 1],
        -quat[..., 0] * v[..., 2] + quat[..., 2] * v[..., 0],
         quat[..., 0] * v[..., 1] - quat[..., 1] * v[..., 0],
    ], dtype=quat.dtype)
    skew_qv = ops.array([
         quat[..., 1] * ( quat[..., 0] * v[..., 1] - quat[..., 1] * v[..., 0]) - quat[..., 2] * (-quat[..., 0] * v[..., 2] + quat[..., 2] * v[..., 0]),
        -quat[..., 0] * ( quat[..., 0] * v[..., 1] - quat[..., 1] * v[..., 0]) + quat[..., 2] * ( quat[..., 1] * v[..., 2] - quat[..., 2] * v[..., 1]),
         quat[..., 0] * (-quat[..., 0] * v[..., 2] + quat[..., 2] * v[..., 0]) - quat[..., 1] * ( quat[..., 1] * v[..., 2] - quat[..., 2] * v[..., 1]),
    ], dtype=quat.dtype)
    # fmt: on
    return v + ops.transpose(2 * (-quat[..., 3] * qv + skew_qv))  # type: ignore[no-any-return]


# %% Functions - quat_angle_diff_keras
def quat_angle_diff_keras(quat1: _Q, quat2: _Q) -> _Q:
    r"""
    Calculate the angular difference between two quaternions.

    Parameters
    ----------
    quat1 : (4, ) or (N, 4) array
        First quaternion, or quaternions
    quat2 : (4, ) or (N, 4) array
        Second quaternion, or quaternions

    Returns
    -------
    (3, ) or (N, 3) array
        Angular difference about each axis [rad]

    Examples
    --------
    >>> from dstauffman.aerospace import qrot_keras, quat_angle_diff_keras
    >>> import numpy as np
    >>> quat1 = qrot_keras(1, 0.5)  # doctest: +SKIP
    >>> quat2 = qrot_keras(1, 0.6)  # doctest: +SKIP
    >>> print(np.round(np.asarray(quat_angle_diff_keras(quat1, quat2)), 4))  # doctest: +SKIP
    [0.1 0.  0. ]

    """
    dq = quat_mult_keras(quat2, quat_inv_keras(quat1))
    dv = dq[..., :3]
    mag2 = ops.sum(dv**2, axis=-1, keepdims=True)
    mag = ops.sqrt(mag2)
    theta_over_2 = ops.arcsin(mag)
    theta = 2 * theta_over_2
    fact = ops.where(mag == 0, ops.ones_like(mag), mag)
    nv = dv / fact
    return nv * theta  # type: ignore[no-any-return]


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_aerospace_quat_keras", exit=False)
    doctest.testmod(verbose=False)
