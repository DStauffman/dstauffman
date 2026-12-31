r"""
Functions related to converting orbital elements from one form to another.

Notes
-----
#.  Written by David C. Stauffer in July 2021.

"""

# ruff: noqa: N803, N806

# %% Imports
from __future__ import annotations

import doctest
import logging
from typing import Any, overload, TYPE_CHECKING
import unittest

from slog import LogLevel

from dstauffman import ARCSEC2RAD, HAVE_NUMPY, HAVE_SCIPY
from dstauffman.aerospace.orbit_const import EARTH, JULIAN, PI, TAU
from dstauffman.aerospace.orbit_support import d_2_r, get_sun_radec, jd_2_century
from dstauffman.aerospace.quat import qrot, quat_mult

if HAVE_NUMPY:
    import numpy as np
    from numpy import sqrt
else:
    from math import sqrt  # type: ignore[assignment]

    from nubs import np_any
if HAVE_SCIPY:
    from scipy.optimize import root
if TYPE_CHECKING:
    from numpy.typing import NDArray

    _I = NDArray[np.int_]
    _N = NDArray[np.floating]
    _Q = NDArray[np.floating]  # (4,)
    _F = float | np.floating
    _FN = float | np.floating | _N

# %% Globals
logger = logging.getLogger(__name__)


# %% Functions - _any
def _any(x: Any) -> bool:
    r"""
    Determines if any of the given values are true, for scalars or arrays, and with or without numpy.

    Parameters
    ----------
    x : bool, int, float or array_like
        Value or values to check

    Returns
    -------
    bool
        Whether the scalar is true (nonzero), or whether any of the values in the array are

    Examples
    --------
    >>> from dstauffman.aerospace.orbit_conv import _any
    >>> print(_any(0.0))
    False

    >>> print(_any([False, True, False]))
    True

    """
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if HAVE_NUMPY:
        return np.any(x)  # type: ignore[return-value]
    return np_any(x)  # type: ignore[no-any-return]


# %% Functions - anomaly_eccentric_2_mean
@overload
def anomaly_eccentric_2_mean(E: float, e: float) -> float: ...
@overload
def anomaly_eccentric_2_mean(E: _F, e: _F) -> _F: ...
@overload
def anomaly_eccentric_2_mean(E: _F, e: _N) -> _N: ...
@overload
def anomaly_eccentric_2_mean(E: _N, e: _F) -> _N: ...
@overload
def anomaly_eccentric_2_mean(E: _N, e: _N) -> _N: ...
def anomaly_eccentric_2_mean(E: _FN, e: _FN) -> _FN:
    r"""
    Finds the mean anomaly from the eccentric anomaly.

    Parameters
    ----------
    E : float or (N, ) ndarray
        Eccentric anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    M : float or (N, ) ndarray
        Mean anomaly [rad] (M will always be between 0 & 2*pi)

    Raises
    ------
    ValueError
        If any eccentricity is greater than or equal to one

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_eccentric_2_mean
    >>> from math import pi
    >>> E = pi / 4
    >>> e = 0.5
    >>> M = anomaly_eccentric_2_mean(E, e)
    >>> print(f"{M:.8f}")
    0.43184477

    """
    # check if orbit is circular or elliptical
    if np.any(e >= 1):
        raise ValueError("The mean anomaly is not defined when e >= 1")
    # check if E is outside the range of 0 to 2*pi
    if np.any((E > TAU) | (E < 0)):
        logger.log(LogLevel.L6, "The eccentric anomaly was outside the range of 0 to 2*pi")
        E = np.mod(E, TAU)
    # calculate the mean anomaly
    M = E - e * np.sin(E)
    return M


# %% Functions - anomaly_eccentric_2_true
@overload
def anomaly_eccentric_2_true(E: float, e: float) -> float: ...
@overload
def anomaly_eccentric_2_true(E: _F, e: _F) -> _F: ...
@overload
def anomaly_eccentric_2_true(E: _F, e: _N) -> _N: ...
@overload
def anomaly_eccentric_2_true(E: _N, e: _F) -> _N: ...
@overload
def anomaly_eccentric_2_true(E: _N, e: _N) -> _N: ...
def anomaly_eccentric_2_true(E: _FN, e: _FN) -> _FN:
    r"""
    Finds the true anomaly from the eccentric anomaly.

    Parameters
    ----------
    E : float or (N, ) ndarray
        Eccentric anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    nu : float or (N, ) ndarray
        True anomaly [rad] (nu will always be between 0 & 2*pi)

    Raises
    ------
    ValueError
        If any eccentricity is greater than or equal to one

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in July 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_eccentric_2_true
    >>> from math import pi
    >>> E = pi / 4
    >>> e = 0.5
    >>> nu = anomaly_eccentric_2_true(E, e)
    >>> print(f"{nu:.8f}")
    1.24466863

    """
    # check if orbit is circular or elliptical
    if np.any(e >= 1):
        raise ValueError("The true anomaly is not defined when e >= 1")
    # check if E is outside the range of 0 to 2*pi
    if np.any((E > TAU) | (E < 0)):
        logger.log(LogLevel.L6, "The eccentric anomaly was outside the range of 0 to 2*pi")
        E = np.mod(E, TAU)
    # calculate nu
    nu = np.arccos((np.cos(E) - e) / (1.0 - e * np.cos(E)))
    # check half of unit circle for 0 to pi or pi to 2*pi range
    ix = E > PI
    # correct nu if it falls in lower half of unit circle (TODO: functionalize?)
    if np.any(ix):
        if np.size(ix) == 1:
            nu = TAU - nu
        else:
            assert isinstance(nu, np.ndarray)
            nu[ix] = TAU - nu[ix]
    return nu


# %% Functions - anomaly_hyperbolic_2_mean
@overload
def anomaly_hyperbolic_2_mean(F: float, e: float) -> float: ...
@overload
def anomaly_hyperbolic_2_mean(F: _F, e: _F) -> _F: ...
@overload
def anomaly_hyperbolic_2_mean(F: _F, e: _N) -> _N: ...
@overload
def anomaly_hyperbolic_2_mean(F: _N, e: _F) -> _N: ...
@overload
def anomaly_hyperbolic_2_mean(F: _N, e: _N) -> _N: ...
def anomaly_hyperbolic_2_mean(F: _FN, e: _FN) -> _FN:
    r"""
    Finds the mean anomaly from the hyperbolic anomaly.

    Parameters
    ----------
    F : float or (N, ) ndarray
        Hyperbolic anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    M : float or (N, ) ndarray
        Mean anomaly [rad] (not periodic, so it can be any positive or negative value)

    Raises
    ------
    ValueError
        If any eccentricity is less than one

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_hyperbolic_2_mean
    >>> from math import pi
    >>> F = pi/4
    >>> e = 1.5
    >>> M = anomaly_hyperbolic_2_mean(F, e)
    >>> print(f"{M:.8f}")
    0.51760828

    """
    # check if orbit is hyperbolic
    if np.any(e < 1):
        raise ValueError("The hyperbolic anomaly is not defined when e < 1")
    # calculate the mean anomaly
    M = e * np.sinh(F) - F
    return M


# %% Functions - anomaly_hyperbolic_2_true
@overload
def anomaly_hyperbolic_2_true(F: float, e: float) -> float: ...
@overload
def anomaly_hyperbolic_2_true(F: _F, e: _F) -> _F: ...
@overload
def anomaly_hyperbolic_2_true(F: _F, e: _N) -> _N: ...
@overload
def anomaly_hyperbolic_2_true(F: _N, e: _F) -> _N: ...
@overload
def anomaly_hyperbolic_2_true(F: _N, e: _N) -> _N: ...
def anomaly_hyperbolic_2_true(F: _FN, e: _FN) -> _FN:
    r"""
    Finds the true anomaly from the hyperbolic anomaly.

    Parameters
    ----------
    F : float or (N, ) ndarray
        Hyperbolic anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    nu : float or (N, ) ndarray
        True anomaly [rad] (nu will always be between 0 & 2*pi)

    Raises
    ------
    ValueError
        If any eccentricity is less than one

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_hyperbolic_2_true
    >>> from math import pi
    >>> F = pi/4
    >>> e = 1.5
    >>> nu = anomaly_hyperbolic_2_true(F, e)
    >>> print(f"{nu:.8f}")
    1.39213073

    """
    # check if orbit is hyperbolic
    if np.any(e < 1):
        raise ValueError("The hyperbolic anomaly is not defined when e < 1")
    # calculate nu
    nu = 2 * np.arctan(np.sqrt((e + 1) / (e - 1)) * np.tanh(F / 2))  # TODO: use np.arctan2?
    # check half of unit circle for 0 to pi or pi to 2*pi range
    ix = F < 0
    # correct nu if it falls in lower half of unit circle
    if np.any(ix):
        if np.size(ix) == 1:
            nu += TAU
        else:
            assert isinstance(nu, np.ndarray)
            nu[ix] += TAU
    return nu


# %% Functions - anomaly_mean_2_eccentric
@overload
def anomaly_mean_2_eccentric(M: float, e: float) -> float: ...
@overload
def anomaly_mean_2_eccentric(M: _F, e: _F) -> _F: ...
@overload
def anomaly_mean_2_eccentric(M: _F, e: _N) -> _N: ...
@overload
def anomaly_mean_2_eccentric(M: _N, e: _F) -> _N: ...
@overload
def anomaly_mean_2_eccentric(M: _N, e: _N) -> _N: ...
def anomaly_mean_2_eccentric(M: _FN, e: _FN) -> _FN:
    r"""
    Finds the eccentric anomaly from the mean anomaly.

    Parameters
    ----------
    M : float or (N, ) ndarray
        Mean anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    E : float or (N, ) ndarray
        Eccentric anomaly [rad] (E will always be between 0 & 2*pi)

    Raises
    ------
    ValueError
        If any eccentricity is greater than or equal to one
    RuntimeError
        If scipy is not installed

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007
    #.  Translated into Python by David C. Stauffer in July 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_mean_2_eccentric
    >>> M = 1.5
    >>> e = 0.5
    >>> E = anomaly_mean_2_eccentric(M, e)
    >>> print(f"{E:.8f}")
    1.96218929

    """

    def _anomalies(E: _FN, M: _FN, e: _FN) -> _FN:
        r"""(Non-linear) Relationship between anomalies to be used in root finder."""
        return M - E + e * np.sin(E)

    # check if orbit is circular or elliptical
    if np.any(e >= 1):
        raise ValueError("The mean anomaly is not defined when e >= 1")
    if not HAVE_SCIPY:
        raise RuntimeError("You must have scipy available to run this.")
    # check if M is outside the range of 0 to 2*pi
    if np.any((M > TAU) | (M < 0)):
        logger.log(LogLevel.L6, "The mean anomaly was outside the range of 0 to 2*pi")
        M = np.mod(M, TAU)
    # get vector lengths
    l1 = np.size(M)
    l2 = np.size(e)
    if l1 == 1 and l2 == 1:
        E = root(lambda E: _anomalies(E, M, e), PI).x[0]  # type: ignore[misc]
    else:
        E = np.array(
            [root(lambda E: _anomalies(E, MM, ee), PI).x[0] for MM, ee in np.broadcast(M, e)]  # type: ignore[misc]  # pylint: disable=cell-var-from-loop  # noqa: B023
        )  # fmt: skip
    # mod with 2*pi in case a different solution was found
    E = np.mod(E, TAU)
    return E  # type: ignore[no-any-return]


# %% Functions - anomaly_mean_2_hyperbolic
@overload
def anomaly_mean_2_hyperbolic(M: float, e: float) -> float: ...
@overload
def anomaly_mean_2_hyperbolic(M: _F, e: _F) -> _F: ...
@overload
def anomaly_mean_2_hyperbolic(M: _F, e: _N) -> _N: ...
@overload
def anomaly_mean_2_hyperbolic(M: _N, e: _F) -> _N: ...
@overload
def anomaly_mean_2_hyperbolic(M: _N, e: _N) -> _N: ...
def anomaly_mean_2_hyperbolic(M: _FN, e: _FN) -> _FN:
    r"""
    Finds the hyperbolic anomaly from the mean anomaly.

    Parameters
    ----------
    M : float or (N, ) ndarray
        Mean anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    F : float or (N, ) ndarray
        Hyperbolic anomaly [rad]

    Raises
    ------
    ValueError
        If any eccentricity is less than one

    Notes
    -----
    #.  Updated by David C. Stauffer in December 2026 to allow any mean anomaly.  Hyperbolic orbits are not periodic, so
        both anomalies are negative before periapsis, unbounded after it, and must never be wrapped to 0 to 2*pi.
    #.  Solves M = e*sinh(F) - F using Newton's method.  For positive values, the function is convex, so starting
        from an upper bound always converges.  Negative values use the symmetry of the function.

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_mean_2_hyperbolic
    >>> M = 0.51760828
    >>> e = 1.5
    >>> F = anomaly_mean_2_hyperbolic(M, e)
    >>> print(f"{F:.8f}")
    0.78539816

    """
    # check if orbit is hyperbolic
    if np.any(e < 1):
        raise ValueError("The hyperbolic anomaly is not defined when e < 1")
    M_abs = np.abs(M)
    # upper bound on F, based on e*sinh(F) - F >= e*F**3/6, and then on F = arcsinh((M + F) / e)
    F = np.cbrt(6.0 * M_abs / e)
    F = np.minimum(F, np.arcsinh((M_abs + F) / e))
    for _ in range(50):
        slope = e * np.cosh(F) - 1.0
        # Note: the slope is only zero when e = 1 and F = 0, which is already the solution
        delta = (e * np.sinh(F) - F - M_abs) / np.where(slope > 0.0, slope, 1.0)
        F = F - delta
        if np.all(np.abs(delta) <= 1e-15 * np.maximum(F, 1.0)):
            break
    return np.copysign(F, M)  # type: ignore[no-any-return]


# %% Functions - anomaly_mean_2_true
@overload
def anomaly_mean_2_true(M: float, e: float) -> float: ...
@overload
def anomaly_mean_2_true(M: _F, e: _F) -> _F: ...
@overload
def anomaly_mean_2_true(M: _F, e: _N) -> _N: ...
@overload
def anomaly_mean_2_true(M: _N, e: _F) -> _N: ...
@overload
def anomaly_mean_2_true(M: _N, e: _N) -> _N: ...
def anomaly_mean_2_true(M: _FN, e: _FN) -> _FN:
    r"""
    Finds the true anomaly from the mean anomaly.

    Parameters
    ----------
    M : float or (N, ) ndarray
        Mean anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    nu : float or (N, ) ndarray
        True anomaly [rad]

    Notes
    -----
    #.  Goes through the eccentric anomaly, so it only works for elliptical orbits (e < 1).

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_mean_2_true
    >>> M = 1.0
    >>> e = 0.1
    >>> nu = anomaly_mean_2_true(M, e)
    >>> print(f"{nu:.8f}")
    1.17946926

    """
    E = anomaly_mean_2_eccentric(M, e)
    nu = anomaly_eccentric_2_true(E, e)
    return nu


# %% Functions - anomaly_true_2_eccentric
@overload
def anomaly_true_2_eccentric(nu: float, e: float) -> float: ...
@overload
def anomaly_true_2_eccentric(nu: _F, e: _F) -> _F: ...
@overload
def anomaly_true_2_eccentric(nu: _F, e: _N) -> _N: ...
@overload
def anomaly_true_2_eccentric(nu: _N, e: _F) -> _N: ...
@overload
def anomaly_true_2_eccentric(nu: _N, e: _N) -> _N: ...
def anomaly_true_2_eccentric(nu: _FN, e: _FN) -> _FN:
    r"""
    Finds the eccentric anomaly from the true anomaly.

    Parameters
    ----------
    nu : float or (N, ) ndarray
        True anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    E : float or (N, ) ndarray
        Eccentric anomaly [rad], from 0 to 2*pi

    Raises
    ------
    ValueError
        If any eccentricity is greater than or equal to one

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_true_2_eccentric
    >>> nu = 1.5
    >>> e = 0.5
    >>> E = anomaly_true_2_eccentric(nu, e)
    >>> print(f"{E:.8f}")
    0.98694591

    """
    # check if orbit is circular or elliptical
    if np.any(e >= 1.0):
        raise ValueError("The eccentric anomaly is not defined when e >= 1")
    # check if nu is outside the range of 0 to 2*pi
    if np.any((nu > TAU) | (nu < 0.0)):
        logger.log(LogLevel.L6, "The true anomaly was outside the range of 0 to 2*pi")
        nu = np.mod(nu, TAU)
    # calculate E
    E = np.arccos((e + np.cos(nu)) / (1.0 + e * np.cos(nu)))
    # check half of unit circle for 0 to pi or pi to 2*pi range
    ix = nu > PI
    # correct nu if it falls in lower half of unit circle
    if np.any(ix):
        if np.size(ix) == 1:
            E = TAU - E
        else:
            assert isinstance(E, np.ndarray)
            E[ix] = TAU - E[ix]
    return E


# %% Functions - anomaly_true_2_hyperbolic
@overload
def anomaly_true_2_hyperbolic(nu: float, e: float) -> float: ...
@overload
def anomaly_true_2_hyperbolic(nu: _F, e: _F) -> _F: ...
@overload
def anomaly_true_2_hyperbolic(nu: _F, e: _N) -> _N: ...
@overload
def anomaly_true_2_hyperbolic(nu: _N, e: _F) -> _N: ...
@overload
def anomaly_true_2_hyperbolic(nu: _N, e: _N) -> _N: ...
def anomaly_true_2_hyperbolic(nu: _FN, e: _FN) -> _FN:
    r"""
    Finds the hyperbolic anomaly from the true anomaly.

    Parameters
    ----------
    nu : float or (N, ) ndarray
        True anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    F : float or (N, ) ndarray
        Hyperbolic anomaly [rad], which is negative when the true anomaly is between pi and 2*pi

    Raises
    ------
    ValueError
        If any eccentricity is less than one

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_true_2_hyperbolic
    >>> nu = 1.5
    >>> e = 1.5
    >>> F = anomaly_true_2_hyperbolic(nu, e)
    >>> print(f"{F:.8f}")
    0.88719655

    """
    # check if orbit is hyperbolic
    if np.any(e < 1.0):
        raise ValueError("The hyperbolic anomaly is not defined when e < 1")
    # check if nu is outside the range of 0 to 2*pi
    if np.any((nu > TAU) | (nu < 0.0)):
        logger.log(LogLevel.L6, "The true anomaly was outside the range of 0 to 2*pi")
        nu = np.mod(nu, TAU)
    # calculate F
    F = np.arccosh((e + np.cos(nu)) / (1.0 + e * np.cos(nu)))
    # check half of unit circle for 0 to pi or pi to 2*pi range
    ix = nu > PI
    # correct nu if it falls in lower half plane
    if np.any(ix):
        F = -F if np.size(ix) == 1 else np.negative(F, where=ix, out=F)
    return F


# %% Functions - anomaly_true_2_mean
@overload
def anomaly_true_2_mean(nu: float, e: float) -> float: ...
@overload
def anomaly_true_2_mean(nu: _F, e: _F) -> _F: ...
@overload
def anomaly_true_2_mean(nu: _F, e: _N) -> _N: ...
@overload
def anomaly_true_2_mean(nu: _N, e: _F) -> _N: ...
@overload
def anomaly_true_2_mean(nu: _N, e: _N) -> _N: ...
def anomaly_true_2_mean(nu: _FN, e: _FN) -> _FN:
    r"""
    Finds the mean anomaly from the true anomaly.

    Parameters
    ----------
    nu : float or (N, ) ndarray
        True anomaly [rad]
    e : float or (N, ) ndarray
        Eccentricity

    Returns
    -------
    M : float or (N, ) ndarray
        Mean anomaly [rad]

    Raises
    ------
    ValueError
        If any eccentricity is greater than or equal to one

    Examples
    --------
    >>> from dstauffman.aerospace import anomaly_true_2_mean
    >>> nu = 1.5
    >>> e = 0.5
    >>> M = anomaly_true_2_mean(nu, e)
    >>> print(f"{M:.8f}")
    0.56977275

    """
    E = anomaly_true_2_eccentric(nu, e)
    M = anomaly_eccentric_2_mean(E, e)
    return M


# %% Functions - mean_motion_2_semimajor
@overload
def mean_motion_2_semimajor(n: float, mu: float) -> float: ...
@overload
def mean_motion_2_semimajor(n: _F, mu: _F) -> _F: ...
@overload
def mean_motion_2_semimajor(n: _F, mu: _N) -> _N: ...
@overload
def mean_motion_2_semimajor(n: _N, mu: _F) -> _N: ...
@overload
def mean_motion_2_semimajor(n: _N, mu: _N) -> _N: ...
def mean_motion_2_semimajor(n: _FN, mu: _FN) -> _FN:
    r"""
    Calculates the semi-major axis from the mean motion.

    Parameters
    ----------
    n : float or (N, ) ndarray
        Mean motion of orbit
    mu : float or (N, ) ndarray
        Gravitational parameter

    Returns
    -------
    a  : float or (N, ) ndarray
        Semi-major axis

    Raises
    ------
    ValueError
        If any mean motion is not positive

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in July 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import mean_motion_2_semimajor
    >>> import numpy as np
    >>> n = np.array([1, 7.2922e-5])
    >>> mu = np.array([1, 3.986e14])
    >>> a = mean_motion_2_semimajor(n, mu)
    >>> with np.printoptions(precision=8):
    ...     print(a)  # doctest: +NORMALIZE_WHITESPACE
    [1.00000000e+00 4.21638297e+07]

    """
    if _any(n <= 0):
        raise ValueError("The orbit is not defined when n <= 0")
    a = (mu / n**2) ** (1 / 3)
    return a


# %% Functions - period_2_semimajor
@overload
def period_2_semimajor(p: float, mu: float) -> float: ...
@overload
def period_2_semimajor(p: _F, mu: _F) -> _F: ...
@overload
def period_2_semimajor(p: _F, mu: _N) -> _N: ...
@overload
def period_2_semimajor(p: _N, mu: _F) -> _N: ...
@overload
def period_2_semimajor(p: _N, mu: _N) -> _N: ...
def period_2_semimajor(p: _FN, mu: _FN) -> _FN:
    r"""
    Calculates the semi-major axis from the period.

    Parameters
    ----------
    p : float or (N, ) ndarray
        period of orbit
    mu : float or (N, ) ndarray
        gravitational parameter

    Returns
    -------
    a : float or (N, ) ndarray
        Semi-major axis

    Raises
    ------
    ValueError
        If any period is not positive

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import period_2_semimajor
    >>> import numpy as np
    >>> p = np.array([2*np.pi, 86164])
    >>> mu = np.array([1, 3.986e14])
    >>> a = period_2_semimajor(p, mu)
    >>> with np.printoptions(precision=8):
    ...     print(a)  # doctest: +NORMALIZE_WHITESPACE
    [1.00000000e+00 4.21641245e+07]

    """
    if _any(p <= 0):
        raise ValueError("The orbit is not defined when P <= 0")
    a = (mu * p**2 / (TAU**2)) ** (1 / 3)
    return a


# %% Functions - semimajor_2_mean_motion
@overload
def semimajor_2_mean_motion(a: float, mu: float) -> float: ...
@overload
def semimajor_2_mean_motion(a: _F, mu: _F) -> _F: ...
@overload
def semimajor_2_mean_motion(a: _F, mu: _N) -> _N: ...
@overload
def semimajor_2_mean_motion(a: _N, mu: _F) -> _N: ...
@overload
def semimajor_2_mean_motion(a: _N, mu: _N) -> _N: ...
def semimajor_2_mean_motion(a: _FN, mu: _FN) -> _FN:
    r"""
    Calculates the mean motion from the semi-major axis.

    Parameters
    ----------
    a : float or (N, ) ndarray
        Semi-major axis
    mu : float or (N, ) ndarray
        gravitational parameter

    Returns
    -------
    nu : float or (N, ) ndarray
        Mean motion of orbit [rad/s]

    Raises
    ------
    ValueError
        If any semi-major axis is not positive

    Notes
    -----
    #.  If the semi-major axis is not positive, then the mean motion of the orbit is undefined.
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import semimajor_2_mean_motion
    >>> import numpy as np
    >>> a = np.array([1, 42164e3])
    >>> mu = np.array([1, 3.986e14])
    >>> nu = semimajor_2_mean_motion(a, mu)
    >>> with np.printoptions(precision=8):
    ...     print(nu)  # doctest: +NORMALIZE_WHITESPACE
    [1.00000000e+00 7.29215582e-05]

    """
    if _any(a <= 0):
        raise ValueError("The period is not defined when a <= 0")
    n = sqrt(mu / a**3)
    return n


# %% Functions - semimajor_2_period
@overload
def semimajor_2_period(a: float, mu: float) -> float: ...
@overload
def semimajor_2_period(a: _F, mu: _F) -> _F: ...
@overload
def semimajor_2_period(a: _F, mu: _N) -> _N: ...
@overload
def semimajor_2_period(a: _N, mu: _F) -> _N: ...
@overload
def semimajor_2_period(a: _N, mu: _N) -> _N: ...
def semimajor_2_period(a: _FN, mu: _FN) -> _FN:
    r"""
    Calculates the period from the semi-major axis.

    Parameters
    ----------
    a : float or (N, ) ndarray
        Semi-major axis
    mu : float or (N, ) ndarray
        gravitational parameter

    Returns
    -------
    p : float or (N, ) ndarray
        period of orbit

    Raises
    ------
    ValueError
        If any semi-major axis is not positive

    Notes
    -----
    #.  If the semi-major axis is not positive, then the mean motion of the orbit is undefined.
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import semimajor_2_period
    >>> import numpy as np
    >>> a = np.array([1, 42164e3])
    >>> mu = np.array([1, 3.986e14])
    >>> p = semimajor_2_period(a, mu)
    >>> with np.printoptions(precision=8):
    ...     print(p)  # doctest: +NORMALIZE_WHITESPACE
    [6.28318531e+00 8.61636183e+04]

    """
    if _any(a <= 0):
        raise ValueError("The period is not defined when a <= 0")
    p = TAU * sqrt(a**3 / mu)
    return p


# %% Functions - sidereal_2_long
@overload
def sidereal_2_long(theta: float, t: float) -> float: ...
@overload
def sidereal_2_long(theta: _F, t: _F) -> _F: ...
@overload
def sidereal_2_long(theta: _F, t: _N) -> _N: ...
@overload
def sidereal_2_long(theta: _N, t: _F) -> _N: ...
@overload
def sidereal_2_long(theta: _N, t: _N) -> _N: ...
def sidereal_2_long(theta: _FN, t: _FN) -> _FN:
    r"""
    Converts a sidereal longitude to a geographic longitude.

    Parameters
    ----------
    theta : float or (N, ) ndarray
        Sidereal longitude [rad]
    t : float or (N, ) ndarray
        Julian date

    Returns
    -------
    lon : float or (N, ) ndarray
        Geographic longitude [rad]

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import sidereal_2_long
    >>> theta = 4.839
    >>> jd = 2454587
    >>> lon = sidereal_2_long(theta, jd)
    >>> print(f"{lon:.8f}")
    -2.12136939

    """
    # epoch
    to = JULIAN["tg0_2000_time"]
    # theta at epoch
    theta_go = JULIAN["tg0_2000"]
    # find theta
    earth_rate = EARTH["omega"] * JULIAN["day"]
    lon = np.mod(theta - theta_go - earth_rate * (t - to), TAU)
    # change from (0:2*pi) range to (-pi:pi)
    ix = lon > PI
    if np.any(ix):
        if np.size(ix) == 1:
            lon -= TAU
        else:
            assert isinstance(lon, np.ndarray)
            lon[ix] -= TAU
    return lon


# %% Functions - raan_2_mltan
@overload
def raan_2_mltan(raan: float, time_jd: float, return_descending: bool = ...) -> float: ...
@overload
def raan_2_mltan(raan: _F, time_jd: _F, return_descending: bool = ...) -> _F: ...
@overload
def raan_2_mltan(raan: _F, time_jd: _N, return_descending: bool = ...) -> _N: ...
@overload
def raan_2_mltan(raan: _N, time_jd: _F, return_descending: bool = ...) -> _N: ...
@overload
def raan_2_mltan(raan: _N, time_jd: _N, return_descending: bool = ...) -> _N: ...
def raan_2_mltan(raan: _FN, time_jd: _FN, return_descending: bool = False) -> _FN:
    r"""
    Converts RAAN to Mean Local Time of the Ascending Node.

    Parameters
    ----------
    raan : float or (N, ) ndarray
        Right ascension of the ascending node [rad]
    time_jd : float or (N, ) ndarray
        Julian date
    return_descending : bool, optional, default is False
        Whether to return the mean local time of the descending node instead

    Returns
    -------
    mltan : float or (N, ) ndarray
        Mean local time of the ascending (or descending) node, as an angle [rad]

    Examples
    --------
    >>> from dstauffman.aerospace import numpy_to_jd, raan_2_mltan, r_2_hms
    >>> from dstauffman import convert_datetime_to_np, DEG2RAD
    >>> import datetime as dt
    >>> raan = DEG2RAD * 178.739073
    >>> date = dt.datetime(2010, 6, 20, 15, 30, 45)
    >>> time_jd = numpy_to_jd(convert_datetime_to_np(date))
    >>> mltan = raan_2_mltan(raan, time_jd)
    >>> mltan_hms = r_2_hms(mltan)
    >>> print(f"{mltan_hms[0]:2.0f}:{mltan_hms[1]:2.0f}:{mltan_hms[2]:.4f}")
    17:58:24.9631

    """
    # right ascension of the sun
    ra_sun, _ = get_sun_radec(time_jd)
    # mean local time of the ascending node (hours)
    offset = 0.0 if return_descending else PI
    mltan = np.mod(raan - ra_sun + offset, TAU)
    return mltan


# %% Functions - jd_2_sidereal
@overload
def jd_2_sidereal(time_jd: float) -> float: ...
@overload
def jd_2_sidereal(time_jd: np.floating) -> np.floating: ...
@overload
def jd_2_sidereal(time_jd: _N) -> _N: ...
def jd_2_sidereal(time_jd: _FN) -> _FN:
    r"""
    Converts a julian day to the Greenwich mean sidereal time, as an angle in radians from 0 to 2*pi.

    Parameters
    ----------
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    lst : float or (N, ) ndarray
        Greenwich mean sidereal time [rad]

    Examples
    --------
    >>> from dstauffman.aerospace import jd_2_sidereal, numpy_to_jd
    >>> import numpy as np
    >>> date = np.datetime64("1992-08-20T12:14:00")
    >>> time_jd = numpy_to_jd(date)
    >>> lst = jd_2_sidereal(time_jd)
    >>> print(f"{lst:.8f}")
    2.66300238

    """
    # days since J2000 and time in julian centuries
    Du, T = jd_2_century(time_jd)
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T
    # Earth rotation angle and Greenwich Mean Sidereal Time (Astronomical Almanac, page B8)
    theta = TAU * (0.7790_5727_32640 + 1.0027_3781_1911_35448 * Du)
    gmstp_asec = 0.014_506 + 4612.156_534 * T + 1.391_5817 * T2 - 0.000_000_44 * T3 - 0.000_029_956 * T4 - 3.68e-8 * T5
    gmst_rad = theta + ARCSEC2RAD * gmstp_asec
    # wrap to be from 0 to 2*pi
    lst = np.mod(gmst_rad, TAU)
    return lst


# %% Functions - quat_eci_2_ecf_approx
def quat_eci_2_ecf_approx(time_jd: _FN) -> _Q:
    r"""
    Calculate the ECI to ECF transformation assuming the Z axis is perfectly aligned.

    Parameters
    ----------
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    (4, ) or (4, N) ndarray
        Quaternion that rotates from the ECI frame to the ECF frame

    Examples
    --------
    >>> from dstauffman.aerospace import quat_eci_2_ecf_approx, numpy_to_jd
    >>> import numpy as np
    >>> date = np.datetime64("1992-08-20T12:14:00")
    >>> time_jd = numpy_to_jd(date)
    >>> quat = quat_eci_2_ecf_approx(time_jd)
    >>> with np.printoptions(precision=8):
    ...     print(quat)
    [0.         0.         0.97150528 0.2370179 ]

    """
    # calculate the Greenwich mean sidereal time for the given epoch
    lst = jd_2_sidereal(time_jd)
    # return the Z-axis rotation for the local time
    return qrot(3, lst)


# %% Functions - quat_eci_2_ecf
def quat_eci_2_ecf(time_jd: _FN, ignore_nutation: bool = False) -> _Q:
    r"""
    Calculate the ECI to ECF transformation.

    Parameters
    ----------
    time_jd : float or (N, ) ndarray
        Julian date
    ignore_nutation : bool, optional, default is False
        Whether to leave out the nutation, which is small and only modeled to about one arcsecond

    Returns
    -------
    (4, ) or (4, N) ndarray
        Quaternion that rotates from the ECI frame to the ECF frame

    Examples
    --------
    >>> from dstauffman.aerospace import JULIAN, quat_eci_2_ecf
    >>> import numpy as np
    >>> time_jd = JULIAN["jd_2000_01_01"] + 23.5 * 365.25
    >>> I2F = quat_eci_2_ecf(time_jd)
    >>> with np.printoptions(precision=8):
    ...     print(I2F)
    [-1.01100889e-03  5.13262618e-04 -8.85634324e-01  4.64381910e-01]

    """
    # days since J2000 and time in julian centuries
    Du, T = jd_2_century(time_jd)
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T
    # combined frame bias and precession
    gamma_bar_asec = -0.052_928 + 10.556_378 * T + 0.493_2044 * T2 - 0.000_312_38 * T3 - 2.788e-6 * T4 + 2.60e-8 * T5
    theta_bar_asec = 84381.412_819 - 46.811_016 * T + 0.051_1268 * T2 + 0.000_532_89 * T3 - 0.440e-6 * T4 - 1.76e-8 * T5
    psi_bar_asec = -0.041_775 + 5038.481_484 * T + 1.558_4175 * T2 - 0.000_185_22 * T3 - 26.452e-6 * T4 - 1.48e-8 * T5
    # add nutation
    if ignore_nutation:
        delta_psi_2000A: _FN = 0.0
        delta_epsilon_2000A: _FN = 0.0
    else:
        # Accurate to only about 1 arcsecond
        # fmt: off
        delta_psi_2000A     = d_2_r(-0.0048 * np.sin(d_2_r(125.0 - 0.052_95 * Du)) - 0.0004 * np.sin(d_2_r(200.9 + 1.971_29 * Du)))
        delta_epsilon_2000A = d_2_r(+0.0026 * np.cos(d_2_r(125.0 - 0.052_95 * Du)) + 0.0002 * np.cos(d_2_r(200.9 + 1.971_29 * Du)))
        # fmt: on
    delta_psi = delta_psi_2000A + (0.4697e-6 - 2.7774e-6 * T) * delta_psi_2000A
    psi = ARCSEC2RAD * psi_bar_asec + delta_psi
    epsilon_a_deg = 23.439_279_4444 - 0.013_010_213_61 * T - 5.0861e-8 * T2 + 5.565e-7 * T3 - 1.6e-10 * T4 - 1.2056e-11 * T5
    epsilon_a = d_2_r(epsilon_a_deg)
    delta_epsilon = delta_epsilon_2000A - 2.7774e-6 * T * delta_epsilon_2000A
    true_obliquity_ecliptic = epsilon_a + delta_epsilon

    # combined frame bias, nutation and precession corrections
    R1 = qrot(1, -true_obliquity_ecliptic)
    R2 = qrot(3, -psi)
    R3 = qrot(1, ARCSEC2RAD * theta_bar_asec)
    R4 = qrot(3, ARCSEC2RAD * gamma_bar_asec)
    M = quat_mult(R1, quat_mult(R2, quat_mult(R3, R4)))

    # Earth rotation corrections
    Delta = d_2_r(125.004_555_01) + ARCSEC2RAD * (-6_962_890.5431 * T + 7.4722 * T2 + 0.007_702 * T3 - 0.000_059_39 * T4)
    # Note: everything is in radians, so the almanac's factor of 1/15 (arcseconds to seconds of time) doesn't apply
    Ee = delta_psi * np.cos(epsilon_a) + 0.002_64 * ARCSEC2RAD * np.sin(Delta) + 0.000_06 * ARCSEC2RAD * np.sin(2.0 * Delta)
    gmst = jd_2_sidereal(time_jd)
    gast = gmst + Ee
    Q = quat_mult(qrot(3, gast), M)

    return Q


# %% Unit Test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_aerospace_orbit_conv", exit=False)
    doctest.testmod(verbose=False)
