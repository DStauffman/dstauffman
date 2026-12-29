r"""
Functions that support orbital elements in different frames.

Notes
-----
#.  Written by David C. Stauffer in August 2021.

"""  # pylint: disable=too-many-lines

# ruff: noqa: N806

# %% Imports
from __future__ import annotations

import doctest
from typing import overload, TYPE_CHECKING
import unittest

from dstauffman import ARCSEC2RAD, DEG2RAD, HAVE_NUMPY, magnitude, NP_DATETIME_UNITS, NP_ONE_DAY, ONE_HOUR, ONE_MINUTE, RAD2DEG
from dstauffman.aerospace.orbit_const import EARTH, JULIAN, PI, TAU

if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _D = NDArray[np.datetime64]
    _N = NDArray[np.floating]
    _FN = float | np.floating | _N


# %% Functions - _cosd
@overload
def _cosd(deg: float | np.floating) -> np.floating: ...
@overload
def _cosd(deg: _N) -> _N: ...
def _cosd(deg: _FN) -> _FN:
    """Cosine of an angle that is given in degrees."""
    return np.cos(DEG2RAD * deg)


# %% Functions - _sind
@overload
def _sind(deg: float | np.floating) -> np.floating: ...
@overload
def _sind(deg: _N) -> _N: ...
def _sind(deg: _FN) -> _FN:
    """Sine of an angle that is given in degrees."""
    return np.sin(DEG2RAD * deg)


# %% Functions - d_2_r
@overload
def d_2_r(deg: float) -> float: ...
@overload
def d_2_r(deg: np.floating) -> np.floating: ...
@overload
def d_2_r(deg: _N) -> _N: ...
def d_2_r(deg: _FN) -> _FN:
    r"""
    Converts degrees to radians.

    Parameters
    ----------
    deg : float or (N, ) ndarray
        Angle [deg]

    Returns
    -------
    float or (N, ) ndarray
        Angle [rad]

    Examples
    --------
    >>> from dstauffman.aerospace import d_2_r
    >>> print(f"{d_2_r(180.0):.8f}")
    3.14159265

    """
    return DEG2RAD * deg


# %% Functions r_2_d
@overload
def r_2_d(rad: float) -> float: ...
@overload
def r_2_d(rad: np.floating) -> np.floating: ...
@overload
def r_2_d(rad: _N) -> _N: ...
def r_2_d(rad: _FN) -> _FN:
    r"""
    Converts radians to degrees.

    Parameters
    ----------
    rad : float or (N, ) ndarray
        Angle [rad]

    Returns
    -------
    float or (N, ) ndarray
        Angle [deg]

    Examples
    --------
    >>> from dstauffman.aerospace import PI, r_2_d
    >>> print(f"{r_2_d(PI / 2):.8f}")
    90.00000000

    """
    return RAD2DEG * rad


# %% Functions - norm
def norm(x: _N) -> _N:
    r"""
    Alias to the magnitude function, calculating the vector magnitude.

    Parameters
    ----------
    x : (M, ) or (M, N) ndarray
        Vector, or N vectors that each have M components

    Returns
    -------
    float or (N, ) ndarray
        Magnitude of each vector

    Examples
    --------
    >>> from dstauffman.aerospace import norm
    >>> import numpy as np
    >>> x = np.array([[3.0, 1.0], [4.0, 0.0], [0.0, 0.0]])
    >>> print(norm(x))
    [5. 1.]

    """
    return np.asanyarray(magnitude(x))


# %% Functions - dot
def dot(x: _N, y: _N) -> _N:
    r"""
    Dot product between two vectors.

    Parameters
    ----------
    x : (M, ) or (M, N) ndarray
        First vector, or N vectors that each have M components
    y : (M, ) or (M, N) ndarray
        Second vector, or vectors

    Returns
    -------
    float or (N, ) ndarray
        Dot product of each pair of vectors

    Examples
    --------
    >>> from dstauffman.aerospace import dot
    >>> import numpy as np
    >>> x = np.array([[1.0, 1.0], [2.0, 0.0], [3.0, 0.0]])
    >>> y = np.array([[4.0, 0.0], [5.0, 1.0], [6.0, 0.0]])
    >>> print(dot(x, y))
    [32.  0.]

    """
    return np.sum(x * y, axis=0)


# %% Functions - cross
def cross(x: _N, y: _N) -> _N:
    r"""
    Cross product between two vectors.

    Parameters
    ----------
    x : (3, ) or (3, N) ndarray
        First vector, or vectors
    y : (3, ) or (3, N) ndarray
        Second vector, or vectors

    Returns
    -------
    (3, ) or (3, N) ndarray
        Cross product of each pair of vectors

    Examples
    --------
    >>> from dstauffman.aerospace import cross
    >>> import numpy as np
    >>> x = np.array([1.0, 0.0, 0.0])
    >>> y = np.array([0.0, 1.0, 0.0])
    >>> print(cross(x, y))
    [0. 0. 1.]

    """
    return np.cross(x.T, y.T).T


# %% Functions - _check_sizes
def _check_sizes(vec: _N, geo_loc: _N, *, func: str, name: str) -> None:
    r"""Checks that the vectors and geographic locations are 3xN arrays with compatible lengths."""
    m, n = vec.shape
    if m != 3:
        raise ValueError(f"{func} expects an array of 3 dimensional vectors for {name}")
    m, length = geo_loc.shape
    if m != 3:
        raise ValueError(f"{func} expects an array of 3 dimensional vectors for geo_loc")
    if n not in (1, length) and length != 1:
        raise ValueError(f"{name} and geo_loc must be arrays of the same length")


# %% Functions - _rotate_ijk_2_sez
def _rotate_ijk_2_sez(vec: _N, geo_loc: _N, time_jd: _N) -> _N:
    r"""Rotates a vector from the IJK to the SEZ frame, without translating to the observer's position."""
    i, j, k = vec
    L = geo_loc[0, ...]
    theta = long_2_sidereal(geo_loc[1, ...], time_jd)
    # fmt: off
    s =  np.sin(L) * np.cos(theta) * i + np.sin(L) * np.sin(theta) * j - np.cos(L) * k
    e = -np.sin(theta)             * i + np.cos(theta)             * j
    z =  np.cos(L) * np.cos(theta) * i + np.cos(L) * np.sin(theta) * j + np.sin(L) * k
    # fmt: on
    return np.vstack((s, e, z))


# %% Functions - _rotate_sez_2_ijk
def _rotate_sez_2_ijk(vec: _N, geo_loc: _N, time_jd: _N) -> _N:
    r"""Rotates a vector from the SEZ to the IJK frame, without translating to the center of the Earth."""
    s, e, z = vec
    L = geo_loc[0, ...]
    theta = long_2_sidereal(geo_loc[1, ...], time_jd)
    # fmt: off
    i =  np.sin(L) * np.cos(theta) * s - np.sin(theta) * e + np.cos(L) * np.cos(theta) * z
    j =  np.sin(L) * np.sin(theta) * s + np.cos(theta) * e + np.cos(L) * np.sin(theta) * z
    k = -np.cos(L)                 * s                     + np.sin(L)                 * z
    # fmt: on
    return np.vstack((i, j, k))


# %% Functions - jd_to_numpy
@overload
def jd_to_numpy(time_jd: float) -> np.datetime64: ...
@overload
def jd_to_numpy(time_jd: np.floating) -> _D: ...
@overload
def jd_to_numpy(time_jd: _N) -> _D: ...
def jd_to_numpy(time_jd: _FN) -> np.datetime64 | _D:
    r"""
    Converts a julian date to a numpy datetime64.

    Parameters
    ----------
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    numpy.datetime64 or (N, ) ndarray of datetime64
        Date

    Examples
    --------
    >>> from dstauffman.aerospace import jd_to_numpy
    >>> time_jd = 2451546.5
    >>> date = jd_to_numpy(time_jd)
    >>> print(date)
    2000-01-03T00:00:00.000000000

    """
    delta_days = time_jd - JULIAN["jd_2000_01_01"]
    out = np.datetime64("2000-01-01T12:00:00", NP_DATETIME_UNITS) + NP_ONE_DAY * delta_days
    return out


# %% Functions - numpy_to_jd
@overload
def numpy_to_jd(date: np.datetime64) -> np.floating: ...
@overload
def numpy_to_jd(date: _D) -> _N: ...
def numpy_to_jd(date: np.datetime64 | _D) -> np.floating | _N:
    r"""
    Converts a numpy datetime64 into a julian date.

    Parameters
    ----------
    date : numpy.datetime64 or (N, ) ndarray of datetime64
        Date

    Returns
    -------
    float or (N, ) ndarray
        Julian date

    Examples
    --------
    >>> from dstauffman.aerospace import numpy_to_jd
    >>> import numpy as np
    >>> date = np.datetime64("2000-01-02T12:00:00")
    >>> time_jd = numpy_to_jd(date)
    >>> print(time_jd)
    2451546.0

    """
    delta_days = (date - np.datetime64("2000-01-01T12:00:00", NP_DATETIME_UNITS)) / NP_ONE_DAY
    out = delta_days + JULIAN["jd_2000_01_01"]
    return out


# %% Functions - jd_2_century
@overload
def jd_2_century(time_jd: float) -> tuple[float, float]: ...
@overload
def jd_2_century(time_jd: np.floating) -> tuple[np.floating, np.floating]: ...
@overload
def jd_2_century(time_jd: _N) -> tuple[_N, _N]: ...
def jd_2_century(time_jd: _FN) -> tuple[_FN, _FN]:
    r"""
    Converts a julian day to the fractional julian centuries since J2000.

    Parameters
    ----------
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    Du : float or (N, ) ndarray
        Days since J2000
    T : float or (N, ) ndarray
        Julian centuries since J2000

    Examples
    --------
    >>> from dstauffman.aerospace import jd_2_century, JULIAN
    >>> d0 = JULIAN["jd_2000_01_01"]
    >>> time_jd = 10000 + d0
    >>> (Du, T) = jd_2_century(time_jd)
    >>> print(Du)
    10000.0

    >>> print(T)
    0.2737850787132101

    """
    # delta time in days since J2000
    Du = time_jd - JULIAN["jd_2000_01_01"]
    # Time in Julian centuries
    T = Du * JULIAN["day"] / JULIAN["century"]
    return (Du, T)


# %% Functions - mjd_to_numpy
@overload
def mjd_to_numpy(time_mjd: float) -> np.datetime64: ...
@overload
def mjd_to_numpy(time_mjd: np.floating) -> np.datetime64: ...
@overload
def mjd_to_numpy(time_mjd: _N) -> _D: ...
def mjd_to_numpy(time_mjd: _FN) -> np.datetime64 | _D:
    r"""
    Converts a modified julian date to a numpy datetime64.

    Parameters
    ----------
    time_mjd : float or (N, ) ndarray
        Modified julian date

    Returns
    -------
    numpy.datetime64 or (N, ) ndarray of datetime64
        Date

    Examples
    --------
    >>> from dstauffman.aerospace import mjd_to_numpy
    >>> time_mjd = 51546.0
    >>> date = mjd_to_numpy(time_mjd)
    >>> print(date)
    2000-01-03T00:00:00.000000000

    """
    delta_days = time_mjd - (JULIAN["jd_2000_01_01"] - JULIAN["mjd_origin"])
    out = np.datetime64("2000-01-01T12:00:00", NP_DATETIME_UNITS) + NP_ONE_DAY * delta_days
    return out


# %% Functions - numpy_to_mjd
@overload
def numpy_to_mjd(date: np.datetime64) -> np.floating: ...
@overload
def numpy_to_mjd(date: _D) -> _N: ...
def numpy_to_mjd(date: np.datetime64 | _D) -> np.floating | _N:
    r"""
    Converts a numpy datetime64 into a modified julian date.

    Parameters
    ----------
    date : numpy.datetime64 or (N, ) ndarray of datetime64
        Date

    Returns
    -------
    float or (N, ) ndarray
        Modified julian date

    Examples
    --------
    >>> from dstauffman.aerospace import numpy_to_mjd
    >>> import numpy as np
    >>> date = np.datetime64("2000-01-02T12:00:00")
    >>> time_mjd = numpy_to_mjd(date)
    >>> print(time_mjd)
    51545.5

    """
    delta_days = (date - np.datetime64("2000-01-01T12:00:00", NP_DATETIME_UNITS)) / NP_ONE_DAY
    out = delta_days + (JULIAN["jd_2000_01_01"] - JULIAN["mjd_origin"])
    return out


# %% Functions - d_2_dms
@overload
def d_2_dms(x: float, /) -> _N: ...
@overload
def d_2_dms(x: np.floating, /) -> _N: ...
@overload
def d_2_dms(x: _N, /) -> _N: ...
def d_2_dms(x: _FN, /) -> _N:
    r"""
    Converts an angle from degrees to degrees, minutes and seconds.

    Parameters
    ----------
    x : float or (N, ) ndarray
        Angle [deg]

    Returns
    -------
    (3, ) or (3, N) ndarray
        Whole degrees, whole minutes and seconds

    Raises
    ------
    ValueError
        If the input has more than one dimension

    Notes
    -----
    #.  Only the degrees are signed, with a value of -0.0 for angles between -1 and 0.

    Examples
    --------
    >>> from dstauffman.aerospace import d_2_dms
    >>> import numpy as np
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(d_2_dms(38.4931))
    [38.   29.   35.16]

    """
    if np.ndim(x) > 1:
        raise ValueError("dms_2_d expects a vector as input.")
    # calculate size of array
    n = np.size(x)
    # initialize output
    out = np.empty(3) if n == 1 else np.empty((3, n))
    # find whole degrees
    out[0, ...] = np.trunc(x)
    # find whole minutes
    out[1, ...] = np.floor(np.mod(np.abs(x), 1) * ONE_MINUTE)
    # find fractional seconds
    out[2, ...] = (np.mod(np.abs(x), 1) - out[1, ...] / ONE_MINUTE) * ONE_HOUR
    return out


# %% Functions - dms_2_d
def dms_2_d(x: _N, /) -> np.floating | _N:
    r"""
    Converts an angle from degrees, minutes and seconds to degrees.

    Parameters
    ----------
    x : (3, ) or (3, N) ndarray
        Degrees, minutes and seconds, where only the degrees are signed

    Returns
    -------
    float or (N, ) ndarray
        Angle [deg]

    Raises
    ------
    ValueError
        If the first dimension doesn't have a length of 3

    Examples
    --------
    >>> from dstauffman.aerospace import dms_2_d
    >>> import numpy as np
    >>> x = np.array([-38.0, 30.0, 36.0])
    >>> print(f"{dms_2_d(x):.4f}")
    -38.5100

    """
    x = np.asanyarray(x)
    if x.shape[0] != 3:
        raise ValueError("d_2_dms expects a 3xN array as input.")
    # sign term, but still 1.0 when x is zero
    s = np.where(np.signbit(x[0, ...]), -1.0, 1.0)
    # find fractional degrees by adding parts together
    out = x[0, ...] + s * x[1, ...] / ONE_MINUTE + s * x[2, ...] / ONE_HOUR
    return out


# %% Functions - hms_2_r
def hms_2_r(x: _N, /) -> np.floating | _N:
    r"""
    Converts a time from hours, minutes and seconds to radians.

    Parameters
    ----------
    x : (3, ) or (3, N) ndarray
        Hours, minutes and seconds, where only the hours are signed

    Returns
    -------
    float or (N, ) ndarray
        Angle [rad]

    Raises
    ------
    ValueError
        If the first dimension doesn't have a length of 3

    Examples
    --------
    >>> from dstauffman.aerospace import hms_2_r
    >>> import numpy as np
    >>> x = np.array([6.0, 0.0, 0.0])
    >>> print(f"{hms_2_r(x):.8f}")
    1.57079633

    """
    x = np.asanyarray(x)
    if x.shape[0] != 3:
        raise ValueError("hms_2_r expects a 3xN array as input.")
    # sign term, but still 1.0 when x is zero
    s = np.where(np.signbit(x[0, ...]), -1.0, 1.0)
    # find fractional degrees by adding parts together
    hours = x[0, ...] + s * x[1, ...] / ONE_MINUTE + s * x[2, ...] / ONE_HOUR
    out = hours / 24 * TAU
    return out


# %% Functions - r_2_hms
@overload
def r_2_hms(x: float, /) -> _N: ...
@overload
def r_2_hms(x: np.floating, /) -> _N: ...
@overload
def r_2_hms(x: _N, /) -> _N: ...
def r_2_hms(x: _FN, /) -> _N:
    r"""
    Converts an angle from radians to hours, minutes and seconds.

    Parameters
    ----------
    x : float or (N, ) ndarray
        Angle [rad]

    Returns
    -------
    (3, ) or (3, N) ndarray
        Whole hours, whole minutes and seconds

    Raises
    ------
    ValueError
        If the input has more than one dimension

    Notes
    -----
    #.  Only the hours are signed, with a value of -0.0 for angles that are negative, but less than one hour.

    Examples
    --------
    >>> from dstauffman.aerospace import PI, r_2_hms
    >>> import numpy as np
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_2_hms(PI / 5))
    [ 2. 24.  0.]

    """
    if np.ndim(x) > 1:
        raise ValueError("r_2_hms expects a vector as input.")
    # calculate size of array
    n = np.size(x)
    # initialize output
    out = np.empty(3) if n == 1 else np.empty((3, n))
    # convert from angle to fractional hours
    hours = 24 * (np.abs(x) / TAU)
    # find whole hours
    out[0, ...] = np.where(np.signbit(x), -1.0, 1.0) * np.floor(hours)
    # find whole minutes
    out[1, ...] = np.floor(np.mod(hours, 1) * ONE_MINUTE)
    # find fractional seconds
    out[2, ...] = (np.mod(hours, 1) - out[1, ...] / ONE_MINUTE) * ONE_HOUR
    return out


# %% Functions - aer_2_rdr
def aer_2_rdr(aer: _N, geo_loc: _N, time_jd: _N) -> _N:
    r"""
    Converts Az/El/range to RA/Dec/range.

    Parameters
    ----------
    aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    rdr : (3, N) ndarray
        Right ascension [rad], declination [rad] and range [m]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import aer_2_rdr
    >>> import numpy as np
    >>> aer = np.array([[0.5], [0.8], [1.0e6]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> rdr = aer_2_rdr(aer, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(rdr.ravel())
    [      5.2265       0.782  7120507.2564]

    """
    sez = aer_2_sez(aer)
    ijk = sez_2_ijk(sez, geo_loc, time_jd)
    rdr = ijk_2_rdr(ijk)
    return rdr


# %% Functions - aer_2_sez
def aer_2_sez(aer: _N) -> _N:
    r"""
    Converts Az/El/range to SEZ cartesian.

    Parameters
    ----------
    aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]

    Returns
    -------
    sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]

    Examples
    --------
    >>> from dstauffman.aerospace import aer_2_sez
    >>> import numpy as np
    >>> aer = np.array([[0.5], [0.8], [1.0e6]])
    >>> sez = aer_2_sez(aer)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(sez.ravel())
    [-611417.6589  334018.9894  717356.0909]

    """
    # pull out az, el and range
    az = aer[0, ...]
    el = aer[1, ...]
    rho = aer[2, ...]
    # transform vector
    sez = np.vstack((-rho * np.cos(el) * np.cos(az), rho * np.cos(el) * np.sin(az), rho * np.sin(el)))
    return sez


# %% Functions - geo_loc_2_ijk
def geo_loc_2_ijk(geo_loc: _N, time_jd: _N) -> _N:
    r"""
    Converts a geographic location to IJK coordinates.

    Parameters
    ----------
    geo_loc : (3, ) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    R : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]

    Notes
    -----
    #.  Written by David C. Stauffer in April 2007 for AA279.
    #.  This uses the WGS84 ellipsoid.

    Examples
    --------
    >>> from dstauffman.aerospace import geo_loc_2_ijk
    >>> import numpy as np
    >>> R = geo_loc_2_ijk(np.array([0.65, -2.13, 4.]), 2454587)
    >>> with np.printoptions(precision=5):
    ...     print(R)  # doctest: +NORMALIZE_WHITESPACE
    [[  598394.87495]
     [-5048430.3489 ]
     [ 3838833.11215]]

    """
    # pull out data from geo_loc
    L = geo_loc[0, ...]
    lambda_ = geo_loc[1, ...]
    H = geo_loc[2, ...]
    # find x & z
    x = (EARTH["a"] / np.sqrt(1.0 - EARTH["e"] ** 2 * np.sin(L) ** 2) + H) * np.cos(L)
    z = (EARTH["a"] * (1.0 - EARTH["e"] ** 2) / np.sqrt(1.0 - EARTH["e"] ** 2 * np.sin(L) ** 2) + H) * np.sin(L)
    # find theta
    theta = long_2_sidereal(lambda_, time_jd)
    # create vector in IJK frame
    R = np.vstack((x * np.cos(theta), x * np.sin(theta), z))
    return R


# %% Functions - ijk_2_rdr
def ijk_2_rdr(ijk: _N) -> _N:
    r"""
    Converts IJK cartesian to Ra/Dec/range.

    Parameters
    ----------
    ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]

    Returns
    -------
    rdr : (3, N) ndarray
        Right ascension [rad] (from 0 to 2*pi), declination [rad] and range [m]

    Examples
    --------
    >>> from dstauffman.aerospace import ijk_2_rdr
    >>> import numpy as np
    >>> ijk = np.array([[2.5e6], [-4.5e6], [5.0e6]])
    >>> rdr = ijk_2_rdr(ijk)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(rdr.ravel())
    [      5.2195       0.7708 7176350.0472]

    """
    # pull out i, j, k row vectors
    i = ijk[0, ...]
    j = ijk[1, ...]
    k = ijk[2, ...]
    # calculate magnitude of vectors
    rang = np.sqrt(i**2 + j**2 + k**2)  # TODO: use magnitude
    # find azimuth
    ra = np.arctan2(j, i)
    # change from [-pi pi] to [0 2*pi]
    ra = np.mod(ra, TAU)
    # find elevation
    de = np.arctan2(k, np.sqrt(i**2 + j**2))
    # output array of values
    rdr = np.vstack((ra, de, rang))
    return rdr


# %% Functions - ijk_2_sez
def ijk_2_sez(ijk: _N, geo_loc: _N, time_jd: _N) -> _N:
    r"""
    Converts IJK coordinates to SEZ coordinates.

    Parameters
    ----------
    ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import ijk_2_sez
    >>> import numpy as np
    >>> ijk = np.array([[2.5e6], [-4.5e6], [5.0e6]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> sez = ijk_2_sez(ijk, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(sez.ravel())
    [-534758.4089  304151.7946  780705.5913]

    """
    # check the sizes, where a single vector or a single location is applied to all of the other
    _check_sizes(ijk, geo_loc, func="ijk_2_sez", name="ijk")
    # subtract the observer's position and then rotate to the SEZ frame
    return _rotate_ijk_2_sez(ijk - geo_loc_2_ijk(geo_loc, time_jd), geo_loc, time_jd)


# %% Functions - long_2_sidereal
def long_2_sidereal(lon: _N, time_jd: _N) -> _N:
    r"""
    Converts a geographic longitude to sidereal longitude.

    Parameters
    ----------
    lon : float or (N, ) ndarray
        Geographic longitude [rad]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    theta : float or (N, ) ndarray
        Sidereal longitude [rad]

    Notes
    -----
    #.  Written by David C. Stauffer for AA279 on 12 May 2007.
    #.  Translated into Python by David C. Stauffer in October 2021.

    Examples
    --------
    >>> from dstauffman.aerospace import long_2_sidereal
    >>> from math import pi
    >>> lon = -2.13
    >>> time_jd = 2454587
    >>> theta = long_2_sidereal(lon, time_jd)
    >>> print(f"{theta:.8f}")
    4.83036939

    """
    # epoch
    to = JULIAN["tg0_2000_time"]
    # theta at epoch
    theta_go = JULIAN["tg0_2000"]
    # earth rate per day
    earth_rate = EARTH["omega"] * JULIAN["day"]
    # find theta
    theta = np.mod(theta_go + earth_rate * (time_jd - to) + lon, TAU)
    return theta


# %% Functions - rdr_2_aer
def rdr_2_aer(rdr: _N, geo_loc: _N, time_jd: _N) -> _N:
    r"""
    Converts RA/Dec/range to Az/El/range.

    Parameters
    ----------
    rdr : (3, N) ndarray
        Right ascension [rad], declination [rad] and range [m]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import rdr_2_aer
    >>> import numpy as np
    >>> rdr = np.array([[5.2], [0.8], [7.2e6]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> aer = rdr_2_aer(rdr, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(aer.ravel())
    [      0.2616       0.7993 1102341.1796]

    """
    # transform rdr to ijk frame
    ijk = rdr_2_ijk(rdr)
    # transform ijk frame to sez frame
    sez = ijk_2_sez(ijk, geo_loc, time_jd)
    # transford sez frame to aer frame
    aer = sez_2_aer(sez)
    return aer


# %% Functions - rdr_2_ijk
def rdr_2_ijk(rdr: _N) -> _N:
    r"""
    Converts Ra/Dec/range to IJK cartesian.

    Parameters
    ----------
    rdr : (3, N) ndarray
        Right ascension [rad], declination [rad] and range [m]

    Returns
    -------
    ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]

    Examples
    --------
    >>> from dstauffman.aerospace import rdr_2_ijk
    >>> import numpy as np
    >>> rdr = np.array([[5.2], [0.8], [7.2e6]])
    >>> ijk = rdr_2_ijk(rdr)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(ijk.ravel())
    [ 2350214.7    -4431663.2595  5164963.8545]

    """
    # pull out components
    ra = rdr[0, ...]
    de = rdr[1, ...]
    rang = rdr[2, ...]
    # calculate vector in IJK frame
    ijk = np.vstack((rang * np.cos(de) * np.cos(ra), rang * np.cos(de) * np.sin(ra), rang * np.sin(de)))
    return ijk


# %% Functions - sez_2_aer
def sez_2_aer(sez: _N) -> _N:
    r"""
    Converts SEZ cartesian to Az/El/range.

    Parameters
    ----------
    sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]

    Returns
    -------
    aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]

    Examples
    --------
    >>> from dstauffman.aerospace import sez_2_aer
    >>> import numpy as np
    >>> sez = np.array([[-6.0e5], [3.0e5], [7.0e5]])
    >>> aer = sez_2_aer(sez)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(aer.ravel())
    [     0.4636      0.8067 969535.9715]

    """
    # pull out x, y, z row vectors
    x = sez[0, ...]
    y = sez[1, ...]
    z = sez[2, ...]
    # calculate magnitude of vectors
    rho = np.sqrt(x**2 + y**2 + z**2)  # TODO: use magnitude
    # find azimuth
    az = np.arctan2(y, -x)
    # change range from (-pi, pi) to (0, 2*pi)
    az = np.mod(az, TAU)
    # find elevation (note Elevation is in range (-pi/2:pi/2)
    el = np.arctan(z / np.sqrt(x**2 + y**2))
    # output array of values
    aer = np.vstack((az, el, rho))
    return aer


# %% Functions - sez_2_ijk
def sez_2_ijk(sez: _N, geo_loc: _N, time_jd: _N) -> _N:
    r"""
    Converts SEZ coordinates to IJK coordinates.

    Parameters
    ----------
    sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import sez_2_ijk
    >>> import numpy as np
    >>> sez = np.array([[-6.0e5], [3.0e5], [7.0e5]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> ijk = sez_2_ijk(sez, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(ijk.ravel())
    [ 2451316.0225 -4408279.8437  4997907.5519]

    """
    # check the sizes, where a single vector or a single location is applied to all of the other
    _check_sizes(sez, geo_loc, func="sez_2_ijk", name="sez")
    # rotate to the IJK frame and then add the observer's position
    return _rotate_sez_2_ijk(sez, geo_loc, time_jd) + geo_loc_2_ijk(geo_loc, time_jd)


# %% Functions - rv_aer_2_ijk
def rv_aer_2_ijk(r_aer: _N, v_aer: _N, geo_loc: _N, time_jd: _N) -> tuple[_N, _N]:
    r"""
    Converts position and velocity from Az/El/range to IJK cartesian.

    Parameters
    ----------
    r_aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]
    v_aer : (3, N) ndarray
        Azimuth rate [rad/s], elevation rate [rad/s] and range rate [m/s]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    r_ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]
    v_ijk : (3, N) ndarray
        Velocity in the Earth centered inertial (IJK) frame [m/s]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import rv_aer_2_ijk
    >>> import numpy as np
    >>> r_aer = np.array([[0.5], [0.8], [1.0e6]])
    >>> v_aer = np.array([[1.0e-3], [2.0e-3], [-5.0e3]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> r_ijk, v_ijk = rv_aer_2_ijk(r_aer, v_aer, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_ijk.ravel())
    [ 2484542.0285 -4398879.7776  5017821.3598]

    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(v_ijk.ravel())
    [ -682.4514 -1763.4023 -4969.664 ]

    """
    # transform to SEZ frame
    r_sez, v_sez = rv_aer_2_sez(r_aer, v_aer)
    # transform to IJK frame
    r_ijk, v_ijk = rv_sez_2_ijk(r_sez, v_sez, geo_loc, time_jd)
    return (r_ijk, v_ijk)


# %% Functions - rv_aer_2_sez
def rv_aer_2_sez(r_aer: _N, v_aer: _N) -> tuple[_N, _N]:
    r"""
    Converts position and velocity from Az/El/range to SEZ cartesian.

    Parameters
    ----------
    r_aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]
    v_aer : (3, N) ndarray
        Azimuth rate [rad/s], elevation rate [rad/s] and range rate [m/s]

    Returns
    -------
    r_sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]
    v_sez : (3, N) ndarray
        Velocity relative to the observer in the South, East, Zenith frame [m/s]

    Examples
    --------
    >>> from dstauffman.aerospace import rv_aer_2_sez
    >>> import numpy as np
    >>> r_aer = np.array([[0.5], [0.8], [1.0e6]])
    >>> v_aer = np.array([[1.0e-3], [2.0e-3], [-5.0e3]])
    >>> r_sez, v_sez = rv_aer_2_sez(r_aer, v_aer)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_sez.ravel())
    [-611417.6589  334018.9894  717356.0909]

    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(v_sez.ravel())
    [ 4650.1857 -1746.5149 -2193.367 ]

    """
    # tranform position vector
    r_sez = aer_2_sez(r_aer)

    # pull out az, el and range and their derivatives
    # fmt: off
    az  = r_aer[0, ...]
    el  = r_aer[1, ...]
    rho = r_aer[2, ...]
    az_dot  = v_aer[0, ...]
    el_dot  = v_aer[1, ...]
    rho_dot = v_aer[2, ...]

    # calculate velocity transform
    v_sez = np.array([
        -rho_dot * np.cos(el) * np.cos(az) + rho * np.sin(el) * el_dot * np.cos(az) + rho * np.cos(el) * np.sin(az) * az_dot,
        +rho_dot * np.cos(el) * np.sin(az) - rho * np.sin(el) * el_dot * np.sin(az) + rho * np.cos(el) * np.cos(az) * az_dot,
        +rho_dot * np.sin(el) + rho * np.cos(el) * el_dot,
    ])
    # fmt: on
    return (r_sez, v_sez)


# %% Functions - rv_ijk_2_aer
def rv_ijk_2_aer(r_ijk: _N, v_ijk: _N, geo_loc: _N, time_jd: _N) -> tuple[_N, _N]:
    r"""
    Converts position and velocity IJK cartesian to Az/El/range.

    Parameters
    ----------
    r_ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]
    v_ijk : (3, N) ndarray
        Velocity in the Earth centered inertial (IJK) frame [m/s]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    r_aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]
    v_aer : (3, N) ndarray
        Azimuth rate [rad/s], elevation rate [rad/s] and range rate [m/s]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import rv_ijk_2_aer
    >>> import numpy as np
    >>> r_ijk = np.array([[2.5e6], [-4.5e6], [5.0e6]])
    >>> v_ijk = np.array([[-6.0e3], [-1.0e3], [4.0e3]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> r_aer, v_aer = rv_ijk_2_aer(r_ijk, v_ijk, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_aer.ravel())
    [     0.5171      0.9034 993969.8638]

    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(v_aer.ravel())
    [  -0.0121    0.0004 1342.1159]

    """
    # transform from IJK frame to SEZ frame
    r_sez, v_sez = rv_ijk_2_sez(r_ijk, v_ijk, geo_loc, time_jd)
    # transform from SEZ frame to AER frame
    r_aer, v_aer = rv_sez_2_aer(r_sez, v_sez)
    return (r_aer, v_aer)


# %% Functions - rv_ijk_2_sez
def rv_ijk_2_sez(r_ijk: _N, v_ijk: _N, geo_loc: _N, time_jd: _N) -> tuple[_N, _N]:
    r"""
    Converts position and velocity from IJK to SEZ cartesian.

    Parameters
    ----------
    r_ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]
    v_ijk : (3, N) ndarray
        Velocity in the Earth centered inertial (IJK) frame [m/s]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    r_sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]
    v_sez : (3, N) ndarray
        Velocity relative to the observer in the South, East, Zenith frame [m/s]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import rv_ijk_2_sez
    >>> import numpy as np
    >>> r_ijk = np.array([[2.5e6], [-4.5e6], [5.0e6]])
    >>> v_ijk = np.array([[-6.0e3], [-1.0e3], [4.0e3]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> r_sez, v_sez = rv_ijk_2_sez(r_ijk, v_ijk, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_sez.ravel())
    [-534758.4089  304151.7946  780705.5913]

    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(v_sez.ravel())
    [-4138.6742 -6215.8173  1295.4741]

    """
    # transform position from IJK to SEZ frame
    r_sez = ijk_2_sez(r_ijk, geo_loc, time_jd)
    # calculate omega vector (Earth spins about k axis)
    omega_vector = np.array([[0.0], [0.0], [EARTH["omega"]]])
    # remove the velocity due to the rotation of the Earth, and then express in the SEZ frame
    v_sez = _rotate_ijk_2_sez(v_ijk - cross(omega_vector, r_ijk), geo_loc, time_jd)
    return (r_sez, v_sez)


# %% Functions - rv_sez_2_aer
def rv_sez_2_aer(r_sez: _N, v_sez: _N) -> tuple[_N, _N]:
    r"""
    Converts position and velocity SEZ cartesian to Az/El/range.

    Parameters
    ----------
    r_sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]
    v_sez : (3, N) ndarray
        Velocity relative to the observer in the South, East, Zenith frame [m/s]

    Returns
    -------
    r_aer : (3, N) ndarray
        Azimuth [rad] (clockwise from North), elevation [rad] and range [m]
    v_aer : (3, N) ndarray
        Azimuth rate [rad/s], elevation rate [rad/s] and range rate [m/s]

    Notes
    -----
    #.  The azimuth and elevation rates are undefined when the position is directly overhead.

    Examples
    --------
    >>> from dstauffman.aerospace import rv_sez_2_aer
    >>> import numpy as np
    >>> r_sez = np.array([[-6.0e5], [3.0e5], [7.0e5]])
    >>> v_sez = np.array([[5.0e3], [2.0e3], [-1.0e3]])
    >>> r_aer, v_aer = rv_sez_2_aer(r_sez, v_sez)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_aer.ravel())
    [     0.4636      0.8067 969535.9715]

    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(v_aer.ravel())
    [    0.006      0.002  -3197.4059]

    """
    # transform position from SEZ to AER frame
    r_aer = sez_2_aer(r_sez)
    # pull out components and their derivatives
    x, y, z = r_sez
    x_dot, y_dot, z_dot = v_sez
    rho = r_aer[2, ...]
    # calculate horizontal distance
    horiz = np.sqrt(x**2 + y**2)
    # differentiate the position equations
    rho_dot = (x * x_dot + y * y_dot + z * z_dot) / rho
    az_dot = (y * x_dot - x * y_dot) / horiz**2
    el_dot = (z_dot - rho_dot * z / rho) / horiz
    v_aer = np.vstack((az_dot, el_dot, rho_dot))
    return (r_aer, v_aer)


# %% Functions - rv_sez_2_ijk
def rv_sez_2_ijk(r_sez: _N, v_sez: _N, geo_loc: _N, time_jd: _N) -> tuple[_N, _N]:
    r"""
    Converts position and velocity SEZ to IJK cartesian.

    Parameters
    ----------
    r_sez : (3, N) ndarray
        Position in the South, East, Zenith frame of the observer [m]
    v_sez : (3, N) ndarray
        Velocity relative to the observer in the South, East, Zenith frame [m/s]
    geo_loc : (3, 1) or (3, N) ndarray
        Geographic location of the observer, as latitude [rad], longitude [rad] and altitude [m]
    time_jd : float or (N, ) ndarray
        Julian date

    Returns
    -------
    r_ijk : (3, N) ndarray
        Position in the Earth centered inertial (IJK) frame [m]
    v_ijk : (3, N) ndarray
        Velocity in the Earth centered inertial (IJK) frame [m/s]

    Raises
    ------
    ValueError
        If the inputs aren't 3xN arrays, or their lengths are not compatible

    Examples
    --------
    >>> from dstauffman.aerospace import rv_sez_2_ijk
    >>> import numpy as np
    >>> r_sez = np.array([[-6.0e5], [3.0e5], [7.0e5]])
    >>> v_sez = np.array([[5.0e3], [2.0e3], [-1.0e3]])
    >>> geo_loc = np.array([[0.7], [-1.8], [1500.0]])
    >>> time_jd = 2454587.0
    >>> r_ijk, v_ijk = rv_sez_2_ijk(r_sez, v_sez, geo_loc, time_jd)
    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(r_ijk.ravel())
    [ 2451316.0225 -4408279.8437  4997907.5519]

    >>> with np.printoptions(precision=4, suppress=True):
    ...     print(v_ijk.ravel())
    [ 3188.0178 -1168.828  -4468.4286]

    """
    # transform position from SEZ to IJK frame
    r_ijk = sez_2_ijk(r_sez, geo_loc, time_jd)
    # express SEZ velocity in IJK frame
    v_sez_in_ijk = _rotate_sez_2_ijk(v_sez, geo_loc, time_jd)
    # calculate omega vector (Earth spins about k axis)
    omega_vector = np.array([[0.0], [0.0], [EARTH["omega"]]])
    # calculate velocity in IJK frame
    v_ijk = v_sez_in_ijk + cross(omega_vector, r_ijk)
    return (r_ijk, v_ijk)


# %% Functions - get_sun_radec_approx
@overload
def get_sun_radec_approx(time_jd: float) -> tuple[np.floating, np.floating]: ...
@overload
def get_sun_radec_approx(time_jd: np.floating) -> tuple[np.floating, np.floating]: ...
@overload
def get_sun_radec_approx(time_jd: _N) -> tuple[_N, _N]: ...
def get_sun_radec_approx(time_jd: _FN) -> tuple[np.floating, np.floating] | tuple[_N, _N]:
    r"""
    Approximates the right ascension and declination angles to the Sun for the given julian time.

    Guaranteed to be accurate to one arcminute (~0.000291 radians, ~0.0166667 degrees) of error between 1950-2050.

    Parameters
    ----------
    time_jd : numpy.ndarray
        Julian date

    Returns
    -------
    ra : numpy.ndarray
        Right ascension [rad]
    dec : numpy.ndarray
        Declination [rad]

    Notes
    -----
    #.  Algorithm from Astronomical Almanac 2023, page C5.
    #.  Written by David C. Stauffer in Apr 2023.

    Examples
    --------
    >>> from dstauffman.aerospace import get_sun_radec_approx, numpy_to_jd
    >>> from dstauffman import convert_datetime_to_np
    >>> import datetime as dt
    >>> date = dt.datetime(2010, 6, 20, 15, 30, 45)
    >>> np_date = convert_datetime_to_np(date)
    >>> time_jd = numpy_to_jd(np_date)
    >>> (ra, dec) = get_sun_radec_approx(time_jd)
    >>> print(f"{ra:.3f}")
    1.556

    >>> print(f"{dec:.3f}")
    0.409

    """
    # delta time in days since J2000
    n = time_jd - JULIAN["jd_2000_01_01"]
    # Mean longitude of the Sun, corrected for aberration
    L = np.mod(4.89495 + 0.017202792 * n, TAU)  # np.mod(DEG2RAD * (280.460 + 0.9856474 * n), TAU)
    # Mean anomaly of the Sun
    g = np.mod(6.2400408 + 0.01720197 * n, TAU)  # np.mod(DEG2RAD * (357.528 + 0.9856003 * n), TAU)
    # Ecliptic longitude
    lamd = L + 0.033423 * np.sin(g) + 0.00034907 * np.sin(2 * g)  #  L + DEG2RAD * (1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    # obliquity of ecliptic
    epsilon = 0.409088 - 7e-9 * n  # DEG2RAD * (23.439 - 0.000_000_4 * n)

    # right ascension
    t = np.tan(0.5 * epsilon) ** 2
    ra = np.mod(lamd - t * np.sin(2.0 * lamd) + 0.5 * t**2 * np.sin(4.0 * lamd), TAU)
    # declination
    dec = np.arcsin(np.sin(epsilon) * np.sin(lamd))

    return (ra, dec)


# %% Functions - get_sun_radec
@overload
def get_sun_radec(time_jd: float) -> tuple[np.floating, np.floating]: ...
@overload
def get_sun_radec(time_jd: np.floating) -> tuple[np.floating, np.floating]: ...
@overload
def get_sun_radec(time_jd: _N) -> tuple[_N, _N]: ...
@overload
def get_sun_radec(time_jd: float, return_early: bool) -> tuple[np.floating, np.floating]: ...
@overload
def get_sun_radec(time_jd: np.floating, return_early: bool) -> tuple[np.floating, np.floating]: ...
@overload
def get_sun_radec(time_jd: _N, return_early: bool) -> tuple[_N, _N]: ...
def get_sun_radec(time_jd: _FN, return_early: bool = False) -> tuple[np.floating, np.floating] | tuple[_N, _N]:
    r"""
    Gets the right ascension and declination angles to the Sun for the given julian time.

    Parameters
    ----------
    time_jd : numpy.ndarray
        Julian date
    return_early : bool, optional, default is False
        Whether to return early with solar longitude and obliquity instead of ra and dec

    Returns
    -------
    ra : numpy.ndarray
        Right ascension [rad]
    dec : numpy.ndarray
        Declination [rad]
    ~ or ~
    sun_true_longitude : numpy.ndarray
        Solar longitude [rad]
    obliquity_of_ecliptic : numpy.ndarray
        Obliquity of the ecliptic plane [rad]

    Notes
    -----
    #.  obliquity of ecliptic from Astronomical Almanac 2010.
    #.  Updated by David C. Stauffer in May 2022 to optional return early with sun ecliptic parameters.

    Examples
    --------
    >>> from dstauffman.aerospace import get_sun_radec, numpy_to_jd
    >>> from dstauffman import convert_datetime_to_np
    >>> import datetime as dt
    >>> date = dt.datetime(2010, 6, 21, 3, 30, 45)
    >>> np_date = convert_datetime_to_np(date)
    >>> time_jd = numpy_to_jd(np_date)
    >>> (ra, dec) = get_sun_radec(time_jd)
    >>> print(f"{ra:.3f}")
    1.565

    >>> print(f"{dec:.3f}")
    0.409

    """
    # time in julian centuries
    _, T = jd_2_century(time_jd)
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T
    # (eq 25.2) Geometric mean longitude of the Sun, referred to the mean equinox of the date
    Lo = np.mod(DEG2RAD * (280.46645 + 36000.76983 * T + 0.0003032 * T2), TAU)
    # (eq 25.3) Mean anomaly of the Sun
    M = np.mod(DEG2RAD * (357.52910 + 35999.05030 * T - 0.0001559 * T2 - 0.00000048 * T3), TAU)
    # Center of Sun
    C = DEG2RAD * (
        (1.914600 - 0.004817 * T - 0.000014 * T2) * np.sin(M)
        + (0.019993 - 0.000101 * T) * np.sin(2 * M)
        + 0.000290 * np.sin(3 * M)
    )
    # true longitude
    sun_true_longitude = np.mod(Lo + C, TAU)
    # (eq 22.2) (arc-sec)
    obliquity_of_ecliptic = ARCSEC2RAD * (
        23 * ONE_HOUR
        + 26 * ONE_MINUTE
        + 21.406
        - 46.836769 * T
        - 0.0001831 * T2
        + 0.00200340 * T3
        - 0.576e-6 * T4
        - 4.34e-8 * T5
    )
    if return_early:
        return (sun_true_longitude, obliquity_of_ecliptic)  # type: ignore[return-value]
    # right ascension
    ra = np.mod(np.arctan2(np.cos(obliquity_of_ecliptic) * np.sin(sun_true_longitude), np.cos(sun_true_longitude)), TAU)
    # declination
    dec = np.arcsin(np.sin(obliquity_of_ecliptic) * np.sin(sun_true_longitude))
    return (ra, dec)


# %% Functions - get_sun_distance
@overload
def get_sun_distance(time_jd: float) -> np.floating: ...
@overload
def get_sun_distance(time_jd: np.floating) -> np.floating: ...
@overload
def get_sun_distance(time_jd: _N) -> _N: ...
def get_sun_distance(time_jd: _FN) -> np.floating | _N:
    r"""
    Calculate the distance to the Sun from the Earth.

    Guaranteed to be accurate to 0.0003 AU of error between 1950-2050.

    Parameters
    ----------
    time_jd : numpy.ndarray
        Julian date

    Returns
    -------
    numpy.ndarray
        Distance to the sun in AU

    Notes
    -----
    #.  Algorithm from Astronomical Almanac 2023, page C5.
    #.  Written by David C. Stauffer in August 2023.

    Examples
    --------
    >>> from dstauffman.aerospace import get_sun_distance, numpy_to_jd
    >>> from dstauffman import convert_datetime_to_np
    >>> import datetime as dt
    >>> date = dt.datetime(2010, 6, 21, 3, 30, 45)
    >>> np_date = convert_datetime_to_np(date)
    >>> time_jd = numpy_to_jd(np_date)
    >>> sun_dist_au = get_sun_distance(time_jd)
    >>> print(f"{sun_dist_au:.5f}")
    1.01624

    """
    # delta time in days since J2000
    n = time_jd - JULIAN["jd_2000_01_01"]
    # Mean anomaly of the Sun
    g = np.mod(6.2400408 + 0.01720197 * n, TAU)
    return 1.000_14 - 0.016_71 * np.cos(g) - 0.000_14 * np.cos(2 * g)


# %% Functions - get_moon_radec_approx
@overload
def get_moon_radec_approx(time_jd: float) -> tuple[np.floating, np.floating]: ...
@overload
def get_moon_radec_approx(time_jd: np.floating) -> tuple[np.floating, np.floating]: ...
@overload
def get_moon_radec_approx(time_jd: _N) -> tuple[_N, _N]: ...
def get_moon_radec_approx(time_jd: _FN) -> tuple[np.floating, np.floating] | tuple[_N, _N]:
    r"""
    Approximates the right ascension and declination angles to the Moon for the given julian time.

    Between 1900-2100, errors will rarely exceed 0.2 Earth radii in distance, 0.3 degrees in right
    ascension, and 0.2 degrees in declination.

    Parameters
    ----------
    time_jd : numpy.ndarray
        Julian date

    Returns
    -------
    ra : numpy.ndarray
        Right ascension [rad]
    dec : numpy.ndarray
        Declination [rad]

    Notes
    -----
    #.  Algorithm from Astronomical Almanac 2023, page D22.
    #.  Written by David C. Stauffer in Jun 2025.

    Examples
    --------
    >>> from dstauffman.aerospace import get_moon_radec_approx, numpy_to_jd
    >>> from dstauffman import convert_datetime_to_np
    >>> import datetime as dt
    >>> date = dt.datetime(2025,  7,  8, 22, 34, 16)
    >>> np_date = convert_datetime_to_np(date)
    >>> time_jd = numpy_to_jd(np_date)
    >>> (ra, dec) = get_moon_radec_approx(time_jd)
    >>> print(f"{ra:.3f}")
    4.607

    >>> print(f"{dec:.3f}")
    -0.495

    """
    # time in julian centuries
    _, T = jd_2_century(time_jd)

    L = (
        218.32
        + 481_267.881 * T
        + 6.29 * _sind(135.0 + 477_198.87 * T)
        - 1.27 * _sind(259.3 - 413_335.36 * T)
        + 0.66 * _sind(235.7 + 890_534.22 * T)
        + 0.21 * _sind(269.9 + 954_397.74 * T)
        - 0.19 * _sind(357.5 + 35_999.05 * T)
        - 0.11 * _sind(186.5 + 966_404.03 * T)
    )
    B = (
        5.13 * _sind(93.3 + 483_202.02 * T)
        + 0.28 * _sind(228.2 + 960_400.89 * T)
        - 0.28 * _sind(318.3 + 6_003.15 * T)
        - 0.17 * _sind(217.6 - 407_332.21 * T)
    )

    el = _cosd(B) * _cosd(L)
    em = 0.9175 * _cosd(B) * _sind(L) - 0.3978 * _sind(B)
    en = 0.3978 * _cosd(B) * _sind(L) + 0.9175 * _sind(B)

    ra = np.mod(np.arctan2(em, el), TAU)
    dec = np.arcsin(en)
    return (ra, dec)


# %% Functions - get_moon_distance
@overload
def get_moon_distance(time_jd: float) -> np.floating: ...
@overload
def get_moon_distance(time_jd: np.floating) -> np.floating: ...
@overload
def get_moon_distance(time_jd: _N) -> _N: ...
def get_moon_distance(time_jd: _FN) -> np.floating | _N:
    r"""
    Calculate the distance to the Moon from the Earth.

    Likely accurate to 0.2 EU of error between 1900-2100.

    Parameters
    ----------
    time_jd : numpy.ndarray
        Julian date

    Returns
    -------
    numpy.ndarray
        Distance to the Moon in EU (Earth radii)

    Notes
    -----
    #.  Algorithm from Astronomical Almanac 2023, page D22.
    #.  Written by David C. Stauffer in June 2025.

    Examples
    --------
    >>> from dstauffman.aerospace import get_moon_distance, numpy_to_jd
    >>> from dstauffman import convert_datetime_to_np
    >>> import datetime as dt
    >>> date = dt.datetime(2025,  7,  1,  0, 34, 25)
    >>> np_date = convert_datetime_to_np(date)
    >>> time_jd = numpy_to_jd(np_date)
    >>> moon_dist_eu = get_moon_distance(time_jd)
    >>> print(f"{moon_dist_eu:.5f}")
    61.88075

    """
    # time in julian centuries
    _, T = jd_2_century(time_jd)

    P = (
        0.9508
        + 0.0518 * _cosd(135.0 + 477_198.87 * T)
        + 0.0095 * _cosd(259.3 - 413_335.36 * T)
        + 0.0078 * _cosd(235.7 + 890_534.22 * T)
        + 0.0028 * _cosd(269.9 + 954_397.74 * T)
    )

    # semidiameter = 0.2724 * P

    return 1.0 / _sind(P)  # type: ignore[no-any-return]


# %% Functions - beta_from_oe
@overload
def beta_from_oe(raan: float, inclination: float, time_jd: float) -> np.floating: ...
@overload
def beta_from_oe(raan: np.floating, inclination: np.floating, time_jd: np.floating) -> np.floating: ...
@overload
def beta_from_oe(raan: _N, inclination: _N, time_jd: _N) -> _N: ...
def beta_from_oe(raan: _FN, inclination: _FN, time_jd: _FN) -> np.floating | _N:
    r"""
    Calculates the beta angle between the sun and the orbit plane.

    Parameters
    ----------
    raan : numpy.ndarray
        Right ascension of the ascending node
    inclination : numpy.ndarray
        Inclination of the orbit plane
    time_jd : numpy.ndarray
        Julian date

    Returns
    -------
    np.ndarray
        Beta angle

    Notes
    -----
    #.  Written by David C. Stauffer in May 2022.

    Examples
    --------
    >>> from dstauffman.aerospace import beta_from_oe
    >>> raan = 0.5
    >>> inclination = 1.4
    >>> time_jd = 2455368.5
    >>> beta = beta_from_oe(raan, inclination, time_jd)
    >>> print(f"{beta:0.4f}")
    -0.8068

    """
    Ls, ob = get_sun_radec(time_jd, return_early=True)
    sin_beta = (
        np.cos(Ls) * np.sin(raan) * np.sin(inclination)
        - np.sin(Ls) * np.cos(ob) * np.cos(raan) * np.sin(inclination)
        + np.sin(Ls) * np.sin(ob) * np.cos(inclination)
    )
    # protect against round-off when the Sun is normal to the orbit plane
    return np.arcsin(np.clip(sin_beta, -1.0, 1.0))  # type: ignore[no-any-return]


# %% Functions - eclipse_fraction
@overload
def eclipse_fraction(altitude: float, beta: float) -> np.floating: ...
@overload
def eclipse_fraction(altitude: float, beta: _N) -> _N: ...
@overload
def eclipse_fraction(altitude: _N, beta: float) -> _N: ...
@overload
def eclipse_fraction(altitude: _N, beta: _N) -> _N: ...
def eclipse_fraction(altitude: _FN, beta: _FN) -> np.floating | _N:
    r"""
    Gets the fraction of the orbit period for which the satellite is in umbra.

    Parameters
    ----------
    altitude : numpy.ndarray
        Spacecraft altitude [m]
    beta : numpy.ndarray
        Sun beta angle [rad]

    Returns
    -------
    eclipse : numpy.ndarray
        Fraction of orbit period spent in Earth eclipse

    Notes
    -----
    #.  Written by David C. Stauffer in May 2022

    Examples
    --------
    >>> from dstauffman.aerospace import eclipse_fraction, PI
    >>> altitude = 500000.0
    >>> beta = PI / 6
    >>> eclipse = eclipse_fraction(altitude, beta)
    >>> print(f"{eclipse:.4f}")
    0.3577

    """
    # force inputs to be ndarrays of the same shape so they can be indexed
    altitude, beta = np.broadcast_arrays(altitude, beta)
    # alias the Earth radius
    Re = EARTH["a"]
    # find the limit of when you have any eclipse
    ix_good = altitude >= 0
    beta_star = np.full(ix_good.shape, np.nan)
    beta_star = np.divide(Re, Re + altitude, out=beta_star, where=ix_good)
    beta_star = np.arcsin(beta_star, out=beta_star, where=ix_good)
    # initialize the output and get an index into when you have some level of eclipse
    eclipse = np.where(ix_good, 0, np.nan)
    ix = np.abs(beta) < beta_star
    # do the actual eclipse fraction calculation
    h = altitude[ix]
    eclipse[ix] = 1 / PI * np.arccos(np.sqrt(h**2 + 2 * Re * h) / ((Re + h) * np.cos(beta[ix])))
    return eclipse


# %% earth_radius_by_latitude
@overload
def earth_radius_by_latitude(latitude: float) -> np.floating: ...
@overload
def earth_radius_by_latitude(latitude: np.floating) -> np.floating: ...
@overload
def earth_radius_by_latitude(latitude: _N) -> _N: ...
def earth_radius_by_latitude(latitude: _FN) -> np.floating | _N:
    r"""
    Calculates the Earth radius at the given latitude for an ellipsoidal Earth.

    Parameters
    ----------
    latitude: (N,) numpy.ndarray of float
        Latitude [rad]

    Returns
    -------
    (N,) numpy.ndarray of float
        Earth radius [m]

    Notes
    -----
    #.  Written by David C. Stauffer in May 2023.

    Examples
    --------
    >>> from dstauffman.aerospace import earth_radius_by_latitude
    >>> import numpy as np
    >>> radius = earth_radius_by_latitude(np.array([0.0, np.pi/2]))
    >>> with np.printoptions(precision=8):
    ...     print(radius)
    [6378137.  6356752.3]

    """
    a = EARTH["a"]
    b = EARTH["b"]
    cos_lat = np.cos(latitude)
    sin_lat = np.sin(latitude)
    return np.sqrt(((a**2 * cos_lat) ** 2 + (b**2 * sin_lat) ** 2) / ((a * cos_lat) ** 2 + (b * sin_lat) ** 2))


# %% Unit Test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_aerospace_orbit_support", exit=False)
    doctest.testmod(verbose=False)
