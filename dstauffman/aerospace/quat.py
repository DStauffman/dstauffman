r"""
Contains generic quaternion utilities that can be independently defined and used by other modules.

Notes
-----
#.  Written by David C. Stauffer in April 2015.

"""  # pylint: disable=too-many-lines

# mypy: disable-error-code="operator"

# %% Imports
from __future__ import annotations

import doctest
import logging
from typing import Final, Literal, NotRequired, TYPE_CHECKING, TypedDict, Unpack
import unittest

from slog import LogLevel

from dstauffman import HAVE_NUMPY, INT_TOKEN, is_datetime, magnitude, NP_ONE_SECOND, postpend
from dstauffman.aerospace.quat_opt import quat_to_dcm

if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike, NDArray

    _D = NDArray[np.datetime64]
    _N = NDArray[np.floating]
    _Q = NDArray[np.floating]  # shape (4,)
    _Qs = NDArray[np.floating]  # shape (4, N)  # TODO: don't make use of this yet
    _Vs = NDArray[np.floating]  # shape (3, N)

    class _QuatAssertionKwargs(TypedDict):
        precision: NotRequired[float]
        skip_assertions: NotRequired[bool]
        allow_nans: NotRequired[bool]


# %% Loggers
logger = logging.getLogger(__name__)

# %% Constants
# Number of elements that should be in a quaternion
QUAT_SIZE: Final = 4

# %% Master flags
# Flag controls whether any quaternion solutions are run
_USE_ASSERTIONS = True


# %% Classes - QuatAssertionError
class QuatAssertionError(AssertionError):
    r"""
    Custom Quaternion Assertion Error class.

    Raised by `quat_assertions` when a quaternion isn't valid.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_assertions, QuatAssertionError
    >>> import numpy as np
    >>> try:
    ...     quat_assertions(np.array([1.0, 0.0, 0.0]))
    ... except QuatAssertionError as err:
    ...     print(err)
    Quaternion has invalid size: "3"

    """


# %% Functions - _get_order
def _get_order(*args: _N) -> Literal["C", "F"]:
    r"""
    Gets the array ordering to use for the output, based on the ordering of the inputs.

    Parameters
    ----------
    *args : ndarray
        Input arrays, where anything that isn't 2D is ignored

    Returns
    -------
    str
        "F" if all the 2D arrays use Fortran ordering, otherwise "C"

    Examples
    --------
    >>> from dstauffman.aerospace.quat import _get_order
    >>> import numpy as np
    >>> print(_get_order(np.zeros((4, 5), order="F"), np.zeros(4)))
    F

    >>> print(_get_order(np.zeros((4, 5), order="F"), np.zeros((4, 5))))
    C

    """
    is_fortran = [arg.flags.fnc for arg in args if arg.ndim == 2]
    return "F" if is_fortran and all(is_fortran) else "C"


# %% Functions - suppress_quat_checks
def suppress_quat_checks() -> None:
    r"""
    Function that allows you to globally suppress the assertions that check for valid quaternions.

    Notes
    -----
    #.  Modified from a class to a function based version by David C. Stauffer in November 2020.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_assertions, suppress_quat_checks, unsuppress_quat_checks
    >>> import numpy as np
    >>> bad_quat = np.array([1.0, 1.0, 1.0, 1.0])
    >>> suppress_quat_checks()
    >>> quat_assertions(bad_quat)  # would have raised an error

    Turn the checks back on
    >>> unsuppress_quat_checks()

    """
    global _USE_ASSERTIONS  # pylint: disable=global-statement  # noqa: PLW0603
    _USE_ASSERTIONS = False


# %% Functions - unsuppress_quat_checks
def unsuppress_quat_checks() -> None:
    r"""
    Function that allows you to globally un-suppress the quaternion assertions so they will be checked again.

    Notes
    -----
    #.  Modified from a class to a function based version by David C. Stauffer in November 2020.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_assertions, QuatAssertionError, suppress_quat_checks, unsuppress_quat_checks
    >>> import numpy as np
    >>> bad_quat = np.array([1.0, 1.0, 1.0, 1.0])
    >>> suppress_quat_checks()
    >>> unsuppress_quat_checks()
    >>> try:
    ...     quat_assertions(bad_quat)
    ... except QuatAssertionError as err:
    ...     print(err)
    Quaternion has invalid normalization error "3.0".

    """
    global _USE_ASSERTIONS  # pylint: disable=global-statement  # noqa: PLW0603
    _USE_ASSERTIONS = True


# %% Functions - quat_assertions
def quat_assertions(quat: _Q, *, precision: float = 1e-12, skip_assertions: bool = False, allow_nans: bool = False) -> None:
    r"""
    Check assertions about valid quaternions.

    Parameters
    ----------
    quat : ndarray, (4,) or (4, N)
        Quaternion
    precision : float
        Limit for how close to normalized the quaternion needs to be
    skip_assertions : bool
        Flag to override all the checks
    allow_nans : bool, optional, default is False
        Whether to allow quaternions of all NaNs

    Raises
    ------
    QuatAssertionError
        If the quaternion has the wrong size, isn't real, isn't normalized, has a negative scalar component, or has NaNs
        that aren't allowed

    Examples
    --------
    >>> from dstauffman.aerospace import quat_assertions
    >>> import numpy as np
    >>> quat = np.array([0.5, 0.5, -0.5, 0.5])
    >>> quat_assertions(quat)

    """
    if not _USE_ASSERTIONS or skip_assertions:
        return
    # get sizes
    qsize = quat.size
    qndim = quat.ndim
    # check sizes and dimensions
    if qndim == 1:
        if qsize not in {0, QUAT_SIZE}:
            raise QuatAssertionError(f'Quaternion has invalid size: "{qsize}"')
    elif qndim == 2:
        if quat.shape[0] != QUAT_SIZE:
            raise QuatAssertionError("Quaternion has invalid size for first " + f'dimension: "{quat.shape[0]}"')
    else:
        raise QuatAssertionError(f'Quaternion has too many dimensions: "{qndim}".')
    # if a null quaternion, then checks are done
    if qsize == 0:
        return
    # check that values are all real
    if not np.all(np.isreal(quat)):
        raise QuatAssertionError("Quaternion is not real")
    # check ranges
    if qndim == 1:
        if np.any(nans := np.isnan(quat)):
            if allow_nans:
                if not np.all(nans):
                    raise QuatAssertionError("Quaternions with NaNs must have NaNs for every component.")
            else:
                raise QuatAssertionError("NaNs are not allowed in quaternion.")
        else:
            if not -1 <= quat[0] <= 1:
                raise QuatAssertionError(f'Quaternion has bad range in x value: "{quat[0]}"')
            if not -1 <= quat[1] <= 1:
                raise QuatAssertionError(f'Quaternion has bad range in y value: "{quat[1]}"')
            if not -1 <= quat[2] <= 1:
                raise QuatAssertionError(f'Quaternion has bad range in z value: "{quat[2]}"')
            if not  0 <= quat[3] <= 1:  # fmt: skip
                raise QuatAssertionError(f'Quaternion has bad range in s value: "{quat[3]}"')
    else:
        if np.any(nans := np.isnan(quat)):
            if allow_nans:
                if not set(np.count_nonzero(nans, axis=0)).issubset({0, 4}):
                    raise QuatAssertionError("Quaternions with NaNs must have NaNs for every component.")
            else:
                raise QuatAssertionError("NaNs are not allowed in quaternion.")
        ix = ~np.isnan(quat[0, :])
        if not (np.all(quat[0, ix] >= -1) and np.all(quat[0, ix] <= 1)):
            raise QuatAssertionError(
                f'Quaternion has bad range in x value, min: "{np.min(quat[0, ix])}", max:"{np.max(quat[0, ix])}"'
            )
        if not (np.all(quat[1, ix] >= -1) and np.all(quat[1, ix] <= 1)):
            raise QuatAssertionError(
                f'Quaternion has bad range in y value, min: "{np.min(quat[1, ix])}", max:"{np.max(quat[1, ix])}"'
            )
        if not (np.all(quat[2, ix] >= -1) and np.all(quat[2, ix] <= 1)):
            raise QuatAssertionError(
                f'Quaternion has bad range in z value, min: "{np.min(quat[2, ix])}", max:"{np.max(quat[2, ix])}"'
            )
        if not (np.all(quat[3, ix] >= 0) and np.all(quat[3, ix] <= 1)):
            raise QuatAssertionError(
                f'Quaternion has bad range in s value, min: "{np.min(quat[3, ix])}", max:"{np.max(quat[3, ix])}"'
            )

    # check normalization
    q_norm_err = np.abs(1 - np.sum(quat**2, axis=0))
    norm_check = q_norm_err <= precision
    if allow_nans:
        norm_check |= np.isnan(q_norm_err)
    if not np.all(norm_check):
        raise QuatAssertionError(f'Quaternion has invalid normalization error "{np.max(q_norm_err)}".')


# %% Functions - enforce_pos_scalar
def enforce_pos_scalar(quat: _Q, inplace: bool = False) -> _Q:
    r"""
    Enforces the standard of a positive scalar component.

    Parameters
    ----------
    quat : ndarray, (4,) or (4, N)
        Quaternion
    inplace : bool, optional, default is False
        Whether to modify the input in-place

    Returns
    -------
    qout: ndarray, (4, ) or (4, N)
        Output quaternion with strictly non-negative scalar components

    Notes
    -----
    #.  Separated into a stand-alone function by David C. Stauffer in April 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import enforce_pos_scalar
    >>> import numpy as np
    >>> quat = np.array([0.5, -0.5, 0.5, -0.5])
    >>> qout = enforce_pos_scalar(quat)
    >>> print(qout)  # doctest: +NORMALIZE_WHITESPACE
    [-0.5 0.5 -0.5 0.5]

    """
    # Scalar element (fourth element) of quaternion must not be negative.
    # So change sign on entire quaternion if qout[3] is less than zero.
    qout = quat if inplace else quat.copy(order="K")
    if qout.ndim == 1:
        if ~np.isnan(qout[3]) and qout[3] < 0:
            qout[:] = -qout
        return qout
    negs = np.zeros(qout.shape[1], dtype=bool)
    negs = np.less(qout[3, :], 0, out=negs, where=~np.isnan(qout[3, :]))
    qout[:, negs] = -qout[:, negs]
    return qout


# %% Functions - qrot
def qrot(axis: ArrayLike, angle: ArrayLike, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Construct a quaternion expressing a rotation about a single axis.

    Parameters
    ----------
    axis : int
        Axis about which rotation is being made, from {1, 2, 3}
            (1) for x-axis
            (2) for y-axis
            (3) for z-axis
    angle : array_like
        angle of rotation in radians
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    quat : ndarray, (4,) or (4, N)
        quaternion representing the given rotations

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    References
    ----------
    .. [1]  Wertz, James R. (editor), Equations 12.11 in Parameterization of the Attitude,
            Section 12.1, Spacecraft Attitude Determination and Control,
            Kluwer Academic Publishers, 1978.

    Examples
    --------
    >>> from dstauffman.aerospace import qrot
    >>> import numpy as np
    >>> quat = qrot(3, np.pi/2)
    >>> with np.printoptions(precision=8):
    ...     print(quat)  # doctest: +NORMALIZE_WHITESPACE
    [0. 0. 0.70710678  0.70710678]

    """
    # assertions
    try:
        axis_set = set(axis)  # type: ignore[arg-type]
    except TypeError:
        axis_set = {axis}  # type: ignore[arg-type]
    assert len(axis_set - {1, 2, 3}) == 0, f"axis_set = {axis_set}"
    # calculations
    quat: _Q | _Qs
    if np.isscalar(angle) and np.isscalar(axis):
        # optimized scalar case
        quat = np.array([0, 0, 0, np.cos(angle / 2)])  # ty: ignore[unsupported-operator]
        quat[axis - 1] = np.sin(angle / 2)  # type: ignore[index]  # ty: ignore[unsupported-operator]
    elif np.isscalar(axis):
        # single axis, multiple angle case
        quat = np.vstack((np.zeros((3, np.size(angle))), np.expand_dims(np.cos(angle / 2), axis=0)))  # fmt: skip  # ty: ignore[unsupported-operator]
        quat[axis - 1, :] = np.sin(angle / 2)  # type: ignore[index]  # ty: ignore[unsupported-operator]
    elif np.isscalar(angle):
        # single angle, multiple axis case
        quat = np.tile(np.array([[0], [0], [0], [np.cos(angle / 2)]]), (1, np.size(axis)))  # ty: ignore[unsupported-operator]
        quat[axis - 1, np.arange(np.size(axis))] = np.sin(angle / 2)  # ty: ignore[unsupported-operator]
    else:
        # multiple axis, multiple angle case
        assert np.size(axis) == np.size(angle)
        quat = np.vstack((np.zeros((3, np.size(angle))), np.expand_dims(np.cos(angle / 2), axis=0)))  # fmt: skip  # ty: ignore[unsupported-operator]
        quat[axis - 1, np.arange(np.size(axis))] = np.sin(angle / 2)  # ty: ignore[unsupported-operator]
    enforce_pos_scalar(quat, inplace=True)
    quat_assertions(quat, **kwargs)
    return quat


# %% Functions - quat_from_axis_angle
def quat_from_axis_angle(axis: ArrayLike, angle: ArrayLike, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Construct a quaternion expressing the given rotations about the given axes.

    Parameters
    ----------
    axis : (3, ) or (3, N) numpy.ndarray of float
        Unit vector(s)
    angle : float or (N, ) numpy.ndarray of float
        angle of rotation(s) in radians
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    quat : ndarray, (4, ) or (4, N)
        quaternion representing the given rotation

    Notes
    -----
    #.  Written by David C. Stauffer in April 2021.

    References
    ----------
    #.  A quaternion is given by [x*s, y*s, z*s, c] where c = cos(theta/2) and s = sin(theta/2)
        See: https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation

    Examples
    --------
    >>> from dstauffman.aerospace import quat_from_axis_angle
    >>> import numpy as np
    >>> axis = np.sqrt([9/50, 16/50, 0.5])
    >>> angle = 5/180*np.pi
    >>> quat = quat_from_axis_angle(axis, angle)
    >>> with np.printoptions(precision=8):
    ...     print(quat)  # doctest: +NORMALIZE_WHITESPACE
    [0.01850614 0.02467485 0.03084356 0.99904822]

    """
    # ailas the cosine and sine terms
    c = np.cos(angle / 2)  # ty: ignore[unsupported-operator]
    s = np.sin(angle / 2)  # ty: ignore[unsupported-operator]
    # scale the unit vector by the sine and concatenate the cosine term
    if axis.ndim == 1 and c.size == 1:  # type: ignore[union-attr]
        quat = np.hstack([axis * s, c])
    elif axis.ndim == 1:  # type: ignore[union-attr]
        quat = np.vstack([np.outer(axis, s), c])  # type: ignore[arg-type]
    elif c.size == 1:
        quat = np.vstack([axis * s, np.full(axis.shape[1], c)])  # type: ignore[union-attr]
    else:
        assert axis.shape[1] == c.size  # type: ignore[union-attr]
        quat = np.vstack([axis * s, c])
    # TODO: try to eliminate the four different cases:
    # e = np.outer(axis, s) if axis.ndim == 1 else axis * s
    # check for null quaternion and if found, then normalize it
    if quat.ndim == 1:
        if quat[0] == 0 and quat[1] == 0 and quat[2] == 0:
            quat[3] = 1
    else:
        ix_zeros = np.all(quat[:3, :] == 0, axis=0)
        quat[3, ix_zeros] = 1
    # enforce positive scalar component convention and reduce dimensionality if necessary
    enforce_pos_scalar(quat, inplace=True)
    quat_assertions(quat, **kwargs)
    return quat


# %% Functions - quat_from_rotation_vector
def quat_from_rotation_vector(rv: ArrayLike, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Construct quaternion(s) expressing the given rotation vector(s).

    Parameters
    ----------
    rv: (3, ) or (3, N) numpy.ndarray of float
        vector(s) where the magnitude gives the amount of rotation
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    quat : ndarray, (4, ) or (4, N)
        quaternion representing the given rotation

    Notes
    -----
    #.  Written by David C. Stauffer in June 2024.

    References
    ----------
    #.  A quaternion is given by [x*s, y*s, z*s, c] where c = cos(theta/2) and s = sin(theta/2)
        See: https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation

    Examples
    --------
    >>> from dstauffman.aerospace import quat_from_rotation_vector
    >>> import numpy as np
    >>> rv = 5/180*np.pi * np.sqrt([9/50, 16/50, 0.5])
    >>> quat = quat_from_rotation_vector(rv)
    >>> with np.printoptions(precision=8):
    ...     print(quat)  # doctest: +NORMALIZE_WHITESPACE
    [0.01850614 0.02467485 0.03084356 0.99904822]

    """
    angle = magnitude(rv, axis=0)  # type: ignore[arg-type]
    axis = rv / np.where(angle != 0.0, angle, 1.0)
    return quat_from_axis_angle(axis, angle, **kwargs)


# %% Functions - quat_angle_diff
def quat_angle_diff(quat1: _Q, quat2: _Q, **kwargs: Unpack[_QuatAssertionKwargs]) -> tuple[_N, _Q]:
    r"""
    Calculate the angular difference between two quaternions.

    This function takes two quaternions and calculates a delta quaternion between them.
    It then uses the delta quaternion to generate both a total angular difference, and an
    angular difference expressed in X, Y, Z components based on the axis of rotation,
    expressed in the original frame of the quat1 input quaternion.  This function uses full
    trigonometric functions instead of any small angle approximations.

    Parameters
    ----------
    quat1 : ndarray (4,) or (4, N)
        quaternion one
    quat2 : ndarray (4,) or (4, N)
        quaternion two
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    theta : ndarray (1, N)
        angular difference [rad]
    comp  : ndarray (3, N)
        angle components in x, y, z frame [rad]

    References
    ----------
    This function is based on this representation of a unit quaternion:
    quat = [[nx * sin(theta/2)]
            [ny * sin(theta/2)]
            [nz * sin(theta/2)]
            [   cos(theta/2)  ]]
    Where: <nx, ny, nz> are the three components of a unit vector of rotation axis and
           theta is the angle of rotation

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    Examples
    --------
    >>> from dstauffman.aerospace import qrot, quat_mult, quat_angle_diff
    >>> import numpy as np
    >>> quat1 = np.array([0.5, 0.5, 0.5, 0.5])
    >>> dq1 = qrot(1, 0.001)
    >>> dq2 = qrot(2, 0.05)
    >>> quat2 = np.column_stack((quat_mult(dq1, quat1), quat_mult(dq2, quat1)))
    >>> (theta, comp) = quat_angle_diff(quat1, quat2)
    >>> with np.printoptions(precision=8):
    ...     print(theta)  # doctest: +NORMALIZE_WHITESPACE
    [0.001  0.05 ]
    >>> with np.printoptions(precision=8):
    ...     print(comp)  # doctest: +NORMALIZE_WHITESPACE
    [[0.001  0.   ]
     [0.     0.05 ]
     [0.     0.   ]]

    """
    # check assertions
    quat_assertions(quat1, **kwargs)
    quat_assertions(quat2, **kwargs)

    # check for null quaternions
    if quat1.size == 0 or quat2.size == 0:
        return (np.array([]), np.empty((3, 0)))

    # calculate delta quaternion
    dq = quat_mult(quat2, quat_inv(quat1, **kwargs), **kwargs)

    # pull vector components out of delta quaternion
    dv = dq[0:3, ...]

    # sum vector components to get sin(theta/2)^2
    mag2 = np.sum(dv**2, axis=0)

    # take square root to get sin(theta/2)
    mag = np.sqrt(mag2)

    # take inverse sine to get theta/2
    theta_over_2 = np.arcsin(mag)

    # multiply by 2 to get theta
    theta = 2 * theta_over_2

    # set any magnitude that is identically 0 to be 1 instead
    # to avoid a divide by zero warning.
    if np.isscalar(mag):
        if mag == 0:  # type: ignore[unreachable]
            mag = 1
    else:
        mag[mag == 0] = 1

    # normalize vector components
    nv = dv / mag

    # find angle expressed in x, y, z components based on normalized vector
    comp = nv * theta

    return (theta, comp)


# %% Functions - quat_from_euler
def quat_from_euler(angles: ArrayLike, seq: ArrayLike | None = None, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Convert set(s) of euler angles to quaternion(s).

    Assumes angles are of (3 1 2) euler order and converts accordingly unless the
    optional "seq" argument defines a different euler order. This function will
    also take more than three angle sequences if desired.

    Parameters
    ----------
    angles : ndarray, (A, N)
        Euler angles [rad]
    seq : ndarray, (A, 1), optional
        Euler angle sequence, where:
            1 = X axis, or roll
            2 = Y axis, or pitch
            3 = Z axis, or yaw
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    quat : ndarray (4,) or (4, N)
        quaternion representing the euler rotation(s)

    Raises
    ------
    ValueError
        If the angles have more than two dimensions

    Notes
    -----
    #.  Adapted from GARSE by David C. Stauffer in April 2015.
    #.  This function will take one angle sequence, but an arbitrary number of angles.
    #.  Enumerated values are some selective permutation of (1, 2, 3) without successive
            repetition such as (3, 1, 2) or (3, 1, 3) but not (3, 1, 1) wherein 1, 1 is a successive
            repetition.  By default, it expects (3, 1, 2).
    #.  Additional keyword arguments are passed on to quat_assertions function.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_from_euler
    >>> import numpy as np
    >>> a   = np.array([0.01, 0.02, 0.03])
    >>> b   = np.array([0.04, 0.05, 0.06])
    >>> angles = np.column_stack((a, b))
    >>> seq = np.array([3, 2, 1])
    >>> quat = quat_from_euler(angles, seq)
    >>> with np.printoptions(precision=8):
    ...     print(quat)  # doctest: +NORMALIZE_WHITESPACE
    [[0.01504849  0.03047982]
     [0.00992359  0.02438147]
     [0.00514916  0.02073308]
     [0.99982426  0.99902285]]

    """
    # check for optional inputs
    if seq is None:
        seq = np.array([3, 1, 2])
    # check for different combinations of angles (scalar, 1D, 2D)
    try:
        ndim = angles.ndim  # type: ignore[union-attr]
    except AttributeError:
        if np.isscalar(angles):
            # assume this is an integer and turn into ndarray with one element
            angles = np.array([angles])
            ndim = 1
        else:
            raise  # pragma: no cover
    # need this check for scalar float64 objects (but not float objects, don't know why)
    if ndim == 0:
        angles = np.array([angles])
        ndim = 1
    if ndim == 1:
        # angles is a 1D, note and make 2D
        is_vector = True
        angles = np.expand_dims(angles, axis=1)
    elif ndim == 2:
        # note that was 2D
        is_vector = False
    else:
        raise ValueError(f'Unexpected number of dimensions in angle: "{ndim}"')
    # get the number of quaternions to end up making
    assert isinstance(angles, np.ndarray)
    num = angles.shape[1]
    # initialize output
    quat = np.zeros((QUAT_SIZE, num), order=_get_order(angles))
    # check that seq is iterable
    try:
        len(seq)  # type: ignore[arg-type]
    except TypeError:
        seq = np.array([seq])
    # loop through quaternions
    for i in range(num):
        q_temp = np.array([0.0, 0.0, 0.0, 1.0])
        # apply each rotation
        for j, this_seq in enumerate(seq):  # type: ignore[arg-type]
            q_single = qrot(this_seq, angles[j, i], **kwargs)
            q_temp = quat_mult(q_temp, q_single, **kwargs)
        # save output
        quat[:, i] = q_temp
    # optionally flatten result
    if is_vector and num == 1:
        quat = quat.flatten()
    return quat


# %% Functions - quat_interp
def quat_interp(time: _N, quat: _Q, ti: _N, inclusive: bool = True, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Interpolate quaternions from a monotonic time series of quaternions.

    Parameters
    ----------
    time : ndarray, (A, )
        monotonically increasing time series [sec]
    quat : ndarray, (4, A)
        quaternion series
    ti : ndarray (B, )
        desired time of interpolation, also monotonically increasing [sec]
    inclusive : bool {True, False}, optional
        Whether ti must be only inclusive to the `time` vector.
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    qout : ndarray (4, B)
        interpolated quaternion at ti

    Raises
    ------
    ValueError
        If inclusive is True and any desired time is outside the range of the time vector

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_interp, qrot
    >>> import numpy as np
    >>> time  = np.array([1, 3, 5])
    >>> quat = np.column_stack((qrot(1, 0), qrot(1, np.pi/2), qrot(1, np.pi)))
    >>> ti = np.array([1, 2, 4.5, 5])
    >>> qout = quat_interp(time, quat, ti)
    >>> print(np.array_str(qout, precision=8, suppress_small=True))  # doctest: +NORMALIZE_WHITESPACE
    [[0. 0.38268343 0.98078528 1. ]
     [0. 0.         0.         0. ]
     [0. 0.         0.         0. ]
     [1. 0.92387953 0.19509032 0. ]]

    """
    # Initializations
    # number of data points to find
    try:
        num = len(ti)
    except TypeError:
        if np.isscalar(ti):
            ti = np.array([ti])  # type: ignore[unreachable]
            num = len(ti)
        else:  # pragma: no cover
            raise

    # initialize output
    qout = np.full((QUAT_SIZE, num), np.nan, order=_get_order(quat))

    # Simple cases
    if num == 0:
        # optimization for when ti is empty
        return qout
    if num == 1 and ti in time:
        # optimization for simple use case(s), where ti is a scalar and contained in time
        ix = np.where(ti == time)[0]
        if not ix:  # pragma: no branch
            qout = quat[:, ix]
            return qout

    # Check time bounds
    # check for desired times that are outside the time vector
    ix_exclusive = np.ones(ti.shape, dtype=bool) if len(time) == 0 else (ti < time[0]) | (ti > time[-1])
    if np.any(ix_exclusive):
        if inclusive:
            raise ValueError("Desired time not found within input time vector.")
        logger.log(LogLevel.L8, "Desired time not found within input time vector.")

    # Given times
    # find desired points that are contained in input time vector
    ix_known = np.isin(ti, time, assume_unique=True)
    ix_input = np.isin(time, ti, assume_unique=True)

    # set quaternions directly to known values
    qout[:, ix_known] = quat[:, ix_input]

    # find other points to be calculated
    ix_calc = ~ix_known & ~ix_exclusive

    # Calculations
    # find index within time to surround ti, accounting for the end of the vector
    index = np.full(num, INT_TOKEN, dtype=int)
    c = 0
    last_pt = len(time) - 1
    for i in range(num):
        if ix_calc[i]:
            while ti[i] > time[c]:
                c += 1
                if c == last_pt:
                    break
            index[i] = c

    # remove points that are NaN, either they weren't in the time vector, or they were next to a
    # drop out and cannot be interpolated.
    index = index[index != INT_TOKEN]
    # pull out bounding times and quaternions
    t1 = time[index - 1]
    t2 = time[index]
    q1 = quat[:, index - 1]
    q2 = quat[:, index]
    # calculate delta quaternion
    dq12 = quat_norm(quat_mult(q2, quat_inv(q1, **kwargs), **kwargs), **kwargs)
    # find delta quaternion axis of rotation and normalize
    vec = dq12[0:3, :]
    norm_vec = np.sqrt(np.sum(vec**2, axis=0))
    vec = np.divide(vec, norm_vec, out=vec, where=norm_vec != 0)
    # find delta quaternion rotation angle
    ang = 2 * np.arcsin(norm_vec)
    # scale rotation angle based on time
    scaled_ang = ang * (ti[ix_calc] - t1) / (t2 - t1)
    # set to no rotation for any null axis
    scaled_ang[norm_vec == 0] = 0
    # find scaled delta quaternion
    dq = quat_from_axis_angle(vec, scaled_ang, **kwargs)
    # calculate desired quaternion
    qout_temp = quat_norm(quat_mult(dq, q1, **kwargs))
    # store into output structure
    qout[:, ix_calc] = qout_temp

    # Enforce sign convention on scalar quaternion element.
    enforce_pos_scalar(qout, inplace=True)

    # Drop result for single time point to single dimension
    if num == 1:
        qout = qout[:, 0]

    return qout


# %% Functions - quat_inv
def quat_inv(q1: _Q, inplace: bool = False, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Return the inverse of normalized quaternions.

    Parameters
    ----------
    q1 : ndarray, (4,) or (4, N)
        input quaternion
    inplace : bool, optional, default is False
        Whether to modify the input in-place
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    q2 : ndarray, (4,) or (4, N)
        inverse quaternion

    See Also
    --------
    quat_norm, quat_mult, quat_prop, quat_times_vector, quat_to_dcm, quat_to_euler,
    quat_from_euler

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    Examples
    --------
    >>> from dstauffman.aerospace import qrot, quat_inv
    >>> from numpy import pi
    >>> q1 = qrot(1, pi/2)
    >>> q2 = quat_inv(q1)
    >>> with np.printoptions(precision=8):
    ...     print(q2)  # doctest: +NORMALIZE_WHITESPACE
    [-0.70710678 -0. -0. 0.70710678]

    """
    q2 = q1 if inplace else q1.copy(order="K")
    # check for empty case
    if q1.size == 0:
        return q2
    # size check
    quat_assertions(q1, **kwargs)
    # invert the quaternions
    if q1.ndim == 1:
        # optimized single quaternion case
        q2 *= np.array([-1, -1, -1, 1])
    else:
        # general case
        q2[:] = np.vstack((-q2[0, :], -q2[1, :], -q2[2, :], q2[3, :]))
    quat_assertions(q2, **kwargs)
    return q2


# %% Functions - quat_mult
def quat_mult(a: _Q, b: _Q, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Multiply quaternions together.

    Parameters
    ----------
    a : ndarray, (4,) or (4, N)
        input quaternion one
    b : ndarray, (4,) or (4, N)
        input quaternion two
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    c : ndarray, (4,) or (4, N)
        result of quaternion multiplication

    See Also
    --------
    quat_inv, quat_norm, quat_prop, quat_times_vector, quat_to_dcm, quat_to_euler,
    quat_from_euler

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.
    #.  Each of (a, b) may be either a single quaternion (4,) or an array of quaternions (4, N).
        If `a` and `b` are both single quaternions, then return b*a. If either (but not both) is
        an array of quaternions, then return the product of the single quaternion times each element
        of the array. If both are rows of quaternions, multiply corresponding columns.
        `c` will have size (4,) in the first case, and (4, N) in the other cases.
    #.  The quaternions `a` and `b` describe successive reference frame changes, i.e., a is
        expressed in the coordinate system resulting from b, not in the original coordinate system.
        In Don Reid's tutorial, this is called the R- version.

    Examples
    --------
    >>> from dstauffman.aerospace import qrot, quat_mult
    >>> from numpy import pi
    >>> a = qrot(1, pi/2)
    >>> b = qrot(2, pi)
    >>> c = quat_mult(a, b)
    >>> print(np.array_str(c, precision=8, suppress_small=True))  # doctest: +NORMALIZE_WHITESPACE
    [ 0. 0.70710678 -0.70710678 0. ]

    """
    # check for vectorized inputs
    is_single_a = a.ndim == 1 and a.size == QUAT_SIZE
    is_single_b = b.ndim == 1 and b.size == QUAT_SIZE
    # check for null case
    if a.size * b.size == 0:
        if min(a.shape[0], b.shape[0]) == 0:
            c: _Q = np.array([])
        elif a.size == 0:
            c = np.zeros(a.shape)
        else:
            c = np.zeros(b.shape)
        quat_assertions(c, **kwargs)
        return c
    # single quaternion inputs case
    if is_single_a and is_single_b:
        # fmt: off
        c = np.array([
            [ a[3],  a[2], -a[1],  a[0]],
            [-a[2],  a[3],  a[0],  a[1]],
            [ a[1], -a[0],  a[3],  a[2]],
            [-a[0], -a[1], -a[2],  a[3]],
        ]) @ b
        # fmt: on
        # enforce positive scalar component
        if c[3] < 0:
            c = np.negative(c, out=c)
    # vectorized inputs
    else:
        # alias the rows
        a1 = a[0, ...]
        a2 = a[1, ...]
        a3 = a[2, ...]
        a4 = a[3, ...]
        b1 = b[0, ...]
        b2 = b[1, ...]
        b3 = b[2, ...]
        b4 = b[3, ...]
        # compute the combine multiplication result
        # fmt: off
        c = np.array([
            +b1 * a4 + b2 * a3 - b3 * a2 + b4 * a1,
            -b1 * a3 + b2 * a4 + b3 * a1 + b4 * a2,
            +b1 * a2 - b2 * a1 + b3 * a4 + b4 * a3,
            -b1 * a1 - b2 * a2 - b3 * a3 + b4 * a4,
        ], order=_get_order(a, b))
        # fmt: on
        # enforce positive scalar component
        c[:, c[3, :] < 0] = -c[:, c[3, :] < 0]
    quat_norm(c, inplace=True, **kwargs)
    quat_assertions(c, **kwargs)
    return c


# %% Functions - quat_norm
def quat_norm(x: _Q, /, inplace: bool = False, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Normalize each column of the input matrix.

    Parameters
    ----------
    x : ndarray
        input quaternion
    inplace : bool, optional, default is False
        Whether to modify the input in-place
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    y : ndarray
        normalized quaternion

    See Also
    --------
    quat_mult, quat_inv, quat_prop, quat_times_vector, quat_to_dcm, quat_to_euler, quat_from_euler

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_norm
    >>> import numpy as np
    >>> x = np.array([0.1, 0, 0, 1])
    >>> y = quat_norm(x)
    >>> with np.printoptions(precision=8):
    ...     print(y)  # doctest: +NORMALIZE_WHITESPACE
    [0.09950372 0. 0. 0.99503719]

    """
    y = x if inplace else x.copy(order="K")
    # divide input by its column vector norm
    y /= np.sqrt(np.sum(x * x, axis=0))
    quat_assertions(y, **kwargs)
    return y


# %% Functions - quat_prop
def quat_prop(quat: _Q, delta_ang: _N, *, renorm: bool = True, **kwargs: Unpack[_QuatAssertionKwargs]) -> _Q:
    r"""
    Approximate propagation of a quaternion using a small delta angle.

    Parameters
    ----------
    quat : ndarray, (4, 1)
        normalized input quaternion
    delta_ang : ndarray, (3, 1)
        delta angles in x, y, z order [rad]
    renorm : bool {True, False}, optional
        Whether to renormalize the propagated quaternion
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    quat_new : ndarray, (4, 1)
        propagated quaternion, optionally re-normalized

    See Also
    --------
    quat_mult, quat_inv, quat_norm, quat_times_vector, quat_to_dcm, quat_to_euler, quat_from_euler

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_prop
    >>> import numpy as np
    >>> quat      = np.array([0., 0., 0., 1.])
    >>> delta_ang = np.array([0.01, 0.02, 0.03])
    >>> quat_new  = quat_prop(quat, delta_ang)
    >>> with np.printoptions(precision=8):
    ...     print(quat_new)  # doctest: +NORMALIZE_WHITESPACE
    [0.00499913  0.00999825  0.01499738  0.99982505]

    """
    # TODO: expand to allow a time history of delta_ang
    # compute angle rate matrix (note: transposed to make 'F' order), use it to compute a delta
    # quaternion, and then propagate by adding the delta
    # fmt: off
    quat_new: _Q | _Qs = quat + 0.5 * np.array([
        [      0      , -delta_ang[2],   delta_ang[1], -delta_ang[0]],
        [ delta_ang[2],       0      ,  -delta_ang[0], -delta_ang[1]],
        [-delta_ang[1],  delta_ang[0],       0       , -delta_ang[2]],
        [ delta_ang[0],  delta_ang[1],   delta_ang[2],       0      ],
    ]).T @ quat
    # fmt: on
    # TODO: write nonlinear form
    # ensure positive scalar component
    if quat_new[3] < 0:
        quat_new[:] = -quat_new
    # renormalize and return
    if renorm:
        quat_norm(quat_new, inplace=True, **kwargs)
    quat_assertions(quat_new, **kwargs)
    return quat_new


# %% Functions - quat_times_vector
def quat_times_vector(quat: _Q, v: _N) -> _Q:
    r"""
    Multiply quaternion(s) against vector(s).

    Parameters
    ----------
    quat : ndarray, (4,) or (4, N)
        quaternion(s)
    v : ndarray, (3,) or (3, N)
        input vector(s)

    Returns
    -------
    vec : ndarray, (3,) or (3, N)
        product vector(s)

    See Also
    --------
    quat_mult, quat_inv, quat_norm, quat_prop, quat_to_dcm, quat_to_euler, quat_from_euler

    Notes
    -----
    #.  Adapted from GARSE by David C. Stauffer in April 2015.
    #.  This function will broadcast a single vector or quaternion to the other dimension

    References
    ----------
    Steps to algorithm:
        1.  qv = quat(1:3) x v
        2.  vec = v + 2*[ -( quat(4) * qv ) + (quat(1:3) x qv) ]

    Examples
    --------
    >>> from dstauffman.aerospace import quat_times_vector
    >>> import numpy as np
    >>> quat = np.array([[0, 1, 0, 0], [1, 0, 0, 0]]).T
    >>> v = np.array([[1, 0, 0], [2, 0, 0]]).T
    >>> vec = quat_times_vector(quat, v)
    >>> print(vec)  # doctest: +NORMALIZE_WHITESPACE
    [[-1  2]
     [ 0  0]
     [ 0  0]]

    """
    # Multiple quaternions, multiple vectors
    qv = np.cross(quat[:3, ...], v, axis=0)
    vec = np.transpose(v.T + 2 * (-quat[3, ...] * qv + np.cross(quat[:3, ...], qv, axis=0)).T)
    return np.asarray(vec, order=_get_order(quat, v))


# %% Functions - quat_to_euler
def quat_to_euler(
    quat: _Q, seq: tuple[int, int, int] | list[int] | _N | None = None, **kwargs: Unpack[_QuatAssertionKwargs]
) -> _N:
    r"""
    Convert quaternion to Euler angles for one of 6 input angle sequences.

    Parameters
    ----------
    quat : ndarray, (4,) or (4, N)
        quaternion
    seq : ndarray, {(3, 1, 2), (1, 2, 3), (2, 3, 1), (1, 3, 2), (2, 1, 3), (3, 2, 1)}
        euler angle sequence, where:
            1 = X axis, or roll
            2 = Y axis, or pitch
            3 = Z axis, or yaw
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    euler : ndarray, (3, N)
        Euler angles [rad]

    Raises
    ------
    ValueError
        If the rotation sequence is not one of the allowed options

    See Also
    --------
    quat_mult, quat_inv, quat_norm, quat_prop, quat_times_vector, quat_from_euler

    Notes
    -----
    #.  Additional keyword arguments are passed on to quat_assertions function.
    #.  Adapted from GARSE by David C. Stauffer in April 2015.

    References
    ----------
    #.  Appendix E of Wertz, page 764
    #.  Appendix I of Kane, Likins, and Levinson, page 423

    Examples
    --------
    >>> from dstauffman.aerospace import quat_to_euler
    >>> import numpy as np
    >>> quat = np.array([[0, 1, 0, 0], [0, 0, 1, 0]]).T
    >>> seq = [3, 1, 2]
    >>> euler = quat_to_euler(quat, seq)
    >>> with np.printoptions(precision=8):
    ...     print(euler)  # doctest: +NORMALIZE_WHITESPACE
    [[-0.         -3.14159265]
     [ 0.          0.        ]
     [ 3.14159265 -0.        ]]

    """
    # check for optional inputs
    if seq is None:
        seq = (3, 1, 2)
    # assert quaternion checks
    quat_assertions(quat, **kwargs)
    assert len(seq) == 3, f'Sequence must have len of 3, not "{len(seq)}"'
    if quat.ndim == 1:
        # quat is a 1D
        is_vector = True
        quat = np.expand_dims(quat, axis=1)
    else:
        # note that was 2D
        is_vector = False

    # initialize output
    num = quat.shape[1]
    euler = np.zeros((3, num), order=_get_order(quat))

    # Loop through quaternions
    for i in range(num):
        # calculate DCM from quaternion
        dcm = quat_to_dcm(quat[:, i])
        # build sequence str
        seq_str = str(int(seq[0])) + str(int(seq[1])) + str(int(seq[2]))
        # calculate terms based on sequence order
        # fmt: off
        if seq_str == "123":
            # Identical to KLL pg 423
            c2_c3                     =  dcm[0, 0]
            s1_s2_c3_plus_s3_c1       =  dcm[1, 0]
            minus_c1_s2_c3_plus_s3_s1 =  dcm[2, 0]
            minus_c2_s3               =  dcm[0, 1]
            minus_s1_s2_s3_plus_c3_c1 =  dcm[1, 1]
            c1_s2_s3_plus_c3_s1       =  dcm[2, 1]
            s2                        =  dcm[0, 2]
            s1_c2                     =  dcm[1, 2]
            c1_c2                     =  dcm[2, 2]
            group = 1
        elif seq_str == "231":
            c1_c2                     =  dcm[0, 0]
            minus_c1_s2_c3_plus_s3_s1 =  dcm[0, 1]
            c1_s2_s3_plus_c3_s1       =  dcm[0, 2]
            s2                        =  dcm[1, 0]
            c2_c3                     =  dcm[1, 1]
            minus_c2_s3               =  dcm[1, 2]
            s1_c2                     =  dcm[2, 0]
            s1_s2_c3_plus_s3_c1       =  dcm[2, 1]
            minus_s1_s2_s3_plus_c3_c1 =  dcm[2, 2]
            group = 1
        elif seq_str == "312":
            s1_s2_c3_plus_s3_c1       =  dcm[0, 2]
            minus_c1_s2_c3_plus_s3_s1 =  dcm[1, 2]
            minus_c2_s3               =  dcm[2, 0]
            minus_s1_s2_s3_plus_c3_c1 =  dcm[0, 0]
            c1_s2_s3_plus_c3_s1       =  dcm[1, 0]
            s2                        =  dcm[2, 1]
            s1_c2                     =  dcm[0, 1]
            c1_c2                     =  dcm[1, 1]
            c2_c3                     =  dcm[2, 2]
            group = 1
        elif seq_str == "132":
            c2_c3                     =  dcm[0, 0]
            minus_c1_s2_c3_plus_s3_s1 =  dcm[1, 0]
            s1_s2_c3_plus_s3_c1       = -dcm[2, 0]
            s2                        = -dcm[0, 1]
            c1_c2                     =  dcm[1, 1]
            s1_c2                     =  dcm[2, 1]
            minus_c2_s3               = -dcm[0, 2]
            c1_s2_s3_plus_c3_s1       = -dcm[1, 2]
            minus_s1_s2_s3_plus_c3_c1 =  dcm[2, 2]
            group = 2
        elif seq_str == "213":
            s1_s2_c3_plus_s3_c1       = -dcm[0, 1]
            minus_c1_s2_c3_plus_s3_s1 =  dcm[2, 1]
            minus_c2_s3               = -dcm[1, 0]
            minus_s1_s2_s3_plus_c3_c1 =  dcm[0, 0]
            c1_s2_s3_plus_c3_s1       = -dcm[2, 0]
            s2                        = -dcm[1, 2]
            s1_c2                     =  dcm[0, 2]
            c1_c2                     =  dcm[2, 2]
            c2_c3                     =  dcm[1, 1]
            group = 2
        elif seq_str == "321":
            s1_s2_c3_plus_s3_c1       = -dcm[1, 2]
            minus_c1_s2_c3_plus_s3_s1 =  dcm[0, 2]
            minus_c2_s3               = -dcm[2, 1]
            minus_s1_s2_s3_plus_c3_c1 =  dcm[1, 1]
            c1_s2_s3_plus_c3_s1       = -dcm[0, 1]
            s2                        = -dcm[2, 0]
            s1_c2                     =  dcm[1, 0]
            c1_c2                     =  dcm[0, 0]
            c2_c3                     =  dcm[2, 2]
            group = 2
        else:
            raise ValueError(f'Invalid axis rotation sequence: "{seq_str}"')
        # fmt: on

        # Compute angles
        if s1_c2 == 0 and c1_c2 == 0:
            theta1 = 0
        elif group == 1:
            theta1 = np.arctan2(-s1_c2, c1_c2)
        else:
            theta1 = np.arctan2( s1_c2, c1_c2)  # fmt: skip
        # compute sin and cos
        s1 = np.sin(theta1)
        c1 = np.cos(theta1)
        # build remaining thetas
        # fmt: off
        s3     =       s1_s2_c3_plus_s3_c1 * c1 +  minus_c1_s2_c3_plus_s3_s1 * s1
        c3     = minus_s1_s2_s3_plus_c3_c1 * c1 +        c1_s2_s3_plus_c3_s1 * s1
        theta3 = np.arctan2(s3, c3)
        c2     = c2_c3 * c3 - minus_c2_s3 * s3
        theta2 = np.arctan2(s2, c2)
        # fmt: on

        # Store output
        euler[:, i] = np.array([theta1, theta2, theta3])

    # optionally flatten result and then return answer
    if is_vector:
        euler = euler.flatten()  # type: ignore[assignment]
    return euler


# %% convert_att_quat_to_body_rate
def convert_att_quat_to_body_rate(
    time: _N | _D, quat: _Qs, *, append: bool = True, **kwargs: Unpack[_QuatAssertionKwargs]
) -> _Vs:
    r"""
    Convert a time history of attitude quaternions into the equivalent body rates that would produce them.

    Parameters
    ----------
    time : (N,)
        Time vector
    quat : (4, N)
        Attitude quaternion history
    append : bool, optional, default is True
        Whether to append the final rate to keep the length unchanged
    **kwargs : dict
        Additional keyword arguments to pass to quat_assertions

    Returns
    -------
    rates : (3, N)
        Body rate history

    Raises
    ------
    QuatAssertionError
        If there are fewer than two quaternions

    Examples
    --------
    >>> from dstauffman.aerospace import convert_att_quat_to_body_rate, qrot
    >>> import numpy as np
    >>> time = np.array([0.0, 0.1, 0.2, 0.3])
    >>> quat = qrot(3, 0.02 * time)  # rotating about the Z axis at 0.02 rad/s
    >>> rates = convert_att_quat_to_body_rate(time, quat)
    >>> print(np.round(rates, 6))
    [[0.   0.   0.   0.  ]
     [0.   0.   0.   0.  ]
     [0.02 0.02 0.02 0.02]]

    """
    if quat.ndim < 2 or quat.shape[1] < 2:
        # Note: could return NaNs instead?
        raise QuatAssertionError("Must have a time history of quaternions to calculate rate.")
    _, delta_error = quat_angle_diff(quat[:, :-1], quat[:, 1:], **kwargs)
    delta_time = np.diff(time) / NP_ONE_SECOND if is_datetime(time) else np.diff(time)
    rates = delta_error / delta_time
    if append:
        return postpend(rates, rates[..., -1:])
    return rates  # type: ignore[no-any-return]


# %% quat_standards
def quat_standards(
    quat_class: Callable[[float, float, float, float], _Q], quat_mult_func: Callable[[_Q, _Q], _Q]
) -> tuple[bool, bool]:
    r"""
    Uses a defined test case to determine the relevant quaternion conventions.

    Parameters
    ----------
    quat_class : Callable
        Quaternion class, expected to be passed four input arguments
    quat_mult_func : Callable
        Quaternion multiplication function, expected to be passed two quaternion instances
        and return a quaternion that can be zero indexed for its elements.

    Returns
    -------
    scalar_first : bool
        Whether the convention is scalar first or not
    is_hamilton : bool
        Whether the multiplication follows Hamiltonian conventions or not

    Notes
    -----
    #.  Written by David C. Stauffer in April 2023.

    References
    ----------
    #.  Test as described by James J. Sorenson in his Hamilton vs Shuster Quaternion Math post.

    Examples
    --------
    >>> from dstauffman.aerospace import quat_standards, quat_mult
    >>> import numpy as np
    >>> quat_class = lambda x, y, z, s: np.array([x, y, z, s])
    >>> quat_mult_func = quat_mult
    >>> scalar_first, is_hamilton = quat_standards(quat_class, quat_mult_func)
    Scalar last
    Multiplication is Shuster

    >>> print(scalar_first)
    False

    >>> print(is_hamilton)
    False

    """
    q1 = quat_class(0.0, 1.0, 0.0, 0.0)
    q2 = quat_class(0.0, 0.0, 1.0, 0.0)
    q = quat_mult_func(q1, q2)
    if abs(q[0]) < 1e-15:
        scalar_first = True
        assert abs(q[3]) >= 1.0 - 1e-15, f"Last component of: {q[3]} not close to +/- 1.0 in {q}"
        is_hamilton = q[3] > 0.0
    else:
        scalar_first = False
        assert abs(q[0]) >= 1.0 - 1e-15, f"First component of: {q[0]} not close to +/- 1.0 in {q}"
        is_hamilton = q[0] > 0.0
    print("Scalar " + ("first" if scalar_first else "last"))
    print("Multiplication is " + ("Hamilton" if is_hamilton else "Shuster"))
    return (scalar_first, is_hamilton)


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_aerospace_quat", exit=False)
    doctest.testmod(verbose=False)
