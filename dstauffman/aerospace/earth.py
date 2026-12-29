r"""
Contains utilities related to Earth transformations.

Notes
-----
#.  Written by David C. Stauffer in June 2021.

"""

# %% Imports
from __future__ import annotations

import doctest
from typing import Literal, overload, TYPE_CHECKING
import unittest

from dstauffman import HAVE_NUMPY, M2FT
from dstauffman.aerospace.quat import quat_times_vector

if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    _N = NDArray[np.floating]
    _Q = NDArray[np.floating]
    _V = NDArray[np.floating]

# %% Constants
# Earth's semi-major axis (ft)
_a = 6378137.0
# Inverse flattening
_finv = 298.257223563
# Earth's semi-minor axis (ft)
_b = _a * (1.0 - 1.0 / _finv)


# %% Functions - geod2ecf
@overload
def geod2ecf(
    lat: ArrayLike, lon: None = ..., alt: None = ..., *, units: str = ..., output: str = ...
) -> _N | tuple[_N, _N, _N]: ...
@overload
def geod2ecf(lat: ArrayLike, lon: ArrayLike, alt: ArrayLike, *, units: str = ..., output: Literal["combined"] = ...) -> _N: ...
@overload
def geod2ecf(
    lat: ArrayLike, lon: ArrayLike, alt: ArrayLike, *, units: str = ..., output: Literal["split"]
) -> tuple[_N, _N, _N]: ...
def geod2ecf(
    lat: ArrayLike,
    lon: ArrayLike | None = None,
    alt: ArrayLike | None = None,
    *,
    units: str = "m",
    output: str = "combined",
) -> _N | tuple[_N, _N, _N]:
    r"""
    Converts geodetic latitude, longitude, and altitude to earth centered, earth fixed (ECF) coordinates.

    Assuming the X axis of the ECF frame is lined up with the prime meridian, the Z axis is through
    the north pole, and the Y axis completes a right handed coordinate system.

    Parameters
    ----------
    lat : (N, ) ndarray
        Geodetic latitude [rad]
    lon : (N, ) ndarray
        Geodetic longitude [rad]
    alt : (N, ) ndarray
        Geodetic altitude [m]
    units : str
        Units, default of "m" for meters, "ft" for feet is also valid
    output : str
        Whether output is "combined" for a (3, N) or "split" for (x, y, z) outputs

    Returns
    -------
    x : (3, N) ndarray or (N, ) if `output` == "split"
        Position XYZ (or X) vector [m]
    y : (N, ) ndarray, optional
        Position XYZ vector [m]
    z : (N, ) ndarray, optional
        Position XYZ vector [m]

    Raises
    ------
    ValueError
        If the value for units or output is not one of the allowed options

    Notes
    -----
    #.  Written by David C. Stauffer in July 2021.  Includes options for "m" or "ft", and 3xN
        matrices or three 1xN vectors for both inputs and outputs.

    Examples
    --------
    >>> from dstauffman.aerospace import geod2ecf
    >>> import numpy as np
    >>> lla = np.array([np.pi/2, 0, 0])
    >>> xyz = geod2ecf(lla)
    >>> print(np.round(xyz))  # doctest: +NORMALIZE_WHITESPACE
    [ 0. 0. 6356752.]

    """
    # determine units (TODO: do I really want to support both?)
    if units == "m":
        a = _a
        b = _b
    elif units == "ft":
        a = _a * M2FT
        b = _b * M2FT
    else:
        raise ValueError(f'Unexpected value for units: "{units}"')
    # pull longitude and altitude out of lat if it is the only one given (assumed to be lla)
    if lon is None and alt is None:
        assert isinstance(lat, np.ndarray)
        lon = lat[1, ...]
        alt = lat[2, ...]
        lat = lat[0, ...]
    assert lon is not None
    assert alt is not None
    # intermediate calculations
    Ne = a**2 / np.sqrt(a**2 * np.cos(lat) ** 2 + b**2 * np.sin(lat) ** 2)  # noqa: N806
    # determine output shape
    shape = (3,) if np.size(lat) == 1 else (3, np.size(lat))
    xyz = np.full(shape, np.nan)
    # create output
    xyz[0, ...] = (Ne + alt) * np.cos(lat) * np.cos(lon)
    xyz[1, ...] = (Ne + alt) * np.cos(lat) * np.sin(lon)
    xyz[2, ...] = ((b / a) ** 2 * Ne + alt) * np.sin(lat)
    if output == "combined":
        return xyz
    if output == "split":
        return (xyz[0, ...], xyz[1, ...], xyz[2, ...])
    raise ValueError(f'Unexpected value for output: "{output}"')


# %% Functions - ecf2geod
@overload
def ecf2geod(
    x: ArrayLike, y: None = ..., z: None = ..., *, units: str = ..., output: str = ..., algorithm: str = ...
) -> _N | tuple[_N, _N, _N]: ...
@overload
def ecf2geod(
    x: ArrayLike, y: ArrayLike, z: ArrayLike, *, units: str = ..., output: Literal["combined"] = ..., algorithm: str = ...
) -> _N: ...
@overload
def ecf2geod(
    x: ArrayLike, y: ArrayLike, z: ArrayLike, *, units: str = ..., output: Literal["split"], algorithm: str = ...
) -> tuple[_N, _N, _N]: ...
def ecf2geod(
    x: ArrayLike,
    y: ArrayLike | None = None,
    z: ArrayLike | None = None,
    *,
    units: str = "m",
    output: str = "combined",
    algorithm: str = "olson",
) -> _N | tuple[_N, _N, _N]:
    r"""
    Converts a vector of earth centered, earth fixed coordinates to geodetic latitude, longitude, and altitude.

    The "gersten" algorithm is based off of:
    1.  Chobotov, Vladimir, ed., "Orbital Mechanics", pp. 87-88, AIAA, 1991
    2.  Gersten, Robert, "Geodetic Sub-Latitude and Altitude of a Space
        Vehicle", Journal of the Astronautical Sciences, pp. 28-29

    Assumes:
    1.  World Geodetic System 1984 (WGS84) values.
    2.  Magnitude of r_ecf is nonzero (no divide-by-zero protection).
    3.  Solution is accurate to within limits imposed by elliptical Earth model.
    4.  Altitudes are not significantly negative (intended for spacecraft).

    The "sofair" algorithm is based off of this original paper:
    Sofair, I., "Improved Method for Calculating Exact Geodetic Latitude and Altitude",
    Journal of Guidance, Control, and Dynamics, Vol. 20, No. 4, 1997, pp. 824-826.
    and Sofair's revised version:
    Sofair, I., "Improved Method for Calculating Exact Geodetic Latitude and Altitude Revisited",
    Journal of Guidance, Control, and Dynamics, Vol. 23, No. 2, 2000, pp. 369.

    Assumes:
    X axis of the ECEF frame is lined up with the prime meridian,
    the Z axis is through the north pole, and the Y axis completes a right handed
    coordinate system. It also assumes q > 0 in the algorithm which corresponds
    to the magnitude of x being greater than ~43 km. The latitude is calculated with an arctangent
    instead of an arcsine, as the arcsine loses precision near the poles.

    The "olson" algorithm is based off of this original paper:
    Olson, D. K., Converting Earth-Centered, Earth-Fixed Coordinates to
    Geodetic Coordinates, IEEE Transactions on Aerospace and Electronic
    Systems, 32 (1996) 473-476.

    The "olson" algorithm is technically a polynomial approximation, but runs in similar time and
    with far more numerical precision (about 5-6 orders of magnitude better)

    Parameters
    ----------
    x : (3, N) ndarray or (N, ) if `output` == "split"
        Position XYZ (or X) vector [m]
    y : (N, ) ndarray, optional
        Position XYZ vector [m]
    z : (N, ) ndarray, optional
        Position XYZ vector [m]
    units : str, optional, default is "m"
        Units, default of "m" for meters, "ft" for feet is also valid
    output : str, optional, default is "combined"
        Whether output is "combined" for a (3, N) or "split" for (x, y, z) outputs
    algorithm : str, optional, default is "olson"
        Algorithm to use, from {"gersten", "sofair", "olson"}

    Returns
    -------
    lat : (N, ) ndarray
        Geodetic latitude [rad]
    lon : (N, ) ndarray
        Geodetic longitude [rad]
    alt : (N, ) ndarray
        Geodetic altitude [m]

    Raises
    ------
    ValueError
        If the value for units, output or algorithm is not one of the allowed options

    Notes
    -----
    #.  Written by David C. Stauffer in June 2021 based on the "gersten" version in ssc_toolbox
        and the "sofair" version in Redy.
    #.  Expanded by David C. Stauffer in July 2021 to allow for "m" or "ft", and 3xN matrices or
        three 1xN vectors for both inputs and outputs.
    #.  Expanded by David C. Stauffer in January 2025 to include far more accurate "Olson" algorithm.

    Examples
    --------
    >>> from dstauffman.aerospace import ecf2geod
    >>> import numpy as np
    >>> xyz = np.array([6378137. + 10000, 0., 0.])
    >>> lla = ecf2geod(xyz)
    >>> print(lla)  # doctest: +NORMALIZE_WHITESPACE
    [ 0. 0. 10000.]

    """
    # determine units (TODO: do I really want to support both?)
    if units == "m":
        a = _a
        b = _b
    elif units == "ft":
        a = _a * M2FT
        b = _b * M2FT
    else:
        raise ValueError(f'Unexpected value for units: "{units}"')
    # pull Y and Z out of X if it is the only one given (assumed to be xyz)
    if y is None and z is None:
        assert isinstance(x, np.ndarray)
        y = x[1, ...]
        z = x[2, ...]
        x = x[0, ...]
    assert y is not None
    assert z is not None
    if algorithm == "sofair":
        # Sofair's algorithm
        # fmt: off
        e2   = 1 - (b / a) ** 2
        eps2 = (a / b) ** 2 - 1
        r0   = np.sqrt(np.square(x) + np.square(y))
        p    = np.abs(z) / eps2
        s    = r0**2 / e2 / eps2
        q    = p**2 - b**2 + s
        # Note: allow NaNs to pass through to the output, consistent with the other algorithms
        assert not np.any(q <= 0), "Q must be greater than zero, you need to avoid places very close to the center of the Earth."
        u    = p / np.sqrt(q)  # q > 0 required
        v    = b**2 * u**2 / q
        P    = 27 * v * s / q  # noqa: N806
        Q    = (np.sqrt(P + 1) + np.sqrt(P)) ** (2 / 3)  # noqa: N806
        t    = (1 + Q + 1 / Q) / 6
        c    = np.sqrt(u**2 - 1 + 2 * t)
        w    = (c - u) / 2
        zz   = np.sign(z) * np.sqrt(q) * (w + np.sqrt(np.sqrt(t**2 + v) - u * w - t / 2 - 1 / 4))
        Ne   = a * np.sqrt(1 + eps2 * zz**2 / b**2)  # noqa: N806
        lat  = np.arctan2(z + eps2 * zz, r0)  # Note: equivalent to arcsin((eps2 + 1) * zz / Ne), but accurate at the poles
        lon  = np.arctan2(y, x)
        alt  = r0 * np.cos(lat) + z * np.sin(lat) - a**2 / Ne
        # fmt: on
    elif algorithm == "gersten":
        flattening = 1.0 / _finv
        fsq = flattening**2
        r = np.sqrt(np.square(x) + np.square(y) + np.square(z))
        sin_delta = z / r  # sin(delta) = z/r
        delta = np.arcsin(sin_delta)  # delta is declination
        sin_sq_delta = sin_delta**2  # sin(delta)^2
        a_over_r = a / r
        # sin(2*delta)^2 = 4*sin(delta)^2*cos(delta)^2
        #                = 4*sin(delta)^2*(1-sin(delta)^2)
        sin_sq_2delta = 4.0 * sin_sq_delta * (1.0 - sin_sq_delta)
        ang = a_over_r * (flattening * np.sin(2 * delta) + fsq * np.sin(4.0 * delta) * (a_over_r - 0.25))
        # Main calculations
        lat = delta + np.arcsin(ang, out=np.full(ang.shape, np.nan), where=np.abs(ang) <= 1.0)
        lon = np.arctan2(y, x)
        alt = r - a * (1 - flattening * sin_sq_delta - fsq / 2.0 * sin_sq_2delta * (a_over_r - 0.25))
    elif algorithm == "olson":
        # WGS-84 ellipsoid parameters
        flattening = 1.0 / _finv

        # Derived parameters
        e2 = flattening * (2.0 - flattening)
        a1 = a * e2
        a2 = a1 * a1
        a3 = a1 * e2 / 2
        a4 = 2.5 * a2
        a5 = a1 + a3
        a6 = 1.0 - e2

        w = np.sqrt(np.square(x) + np.square(y))
        zp = np.abs(z)
        w2 = w * w
        r2 = np.square(z) + w2
        r = np.sqrt(r2)
        s2 = np.square(z) / r2
        c2 = w2 / r2
        u = a2 / r
        v = a3 - a4 / r

        c = np.full(r.shape, np.nan)
        s = np.full(r.shape, np.nan)
        ss = np.full(r.shape, np.nan)
        lat = np.full(r.shape, np.nan)
        ix = c2 > 0.3
        ix2 = ~ix
        if np.any(ix):
            s[ix] = (zp[ix] / r[ix]) * (1 + c2[ix] * (a1 + u[ix] + s2[ix] * v[ix]) / r[ix])
            ixs = ix & (s <= 1.0)  # prevents arcsin and sqrt from being invalid
            np.arcsin(s, out=lat, where=ixs)
            np.multiply(s, s, out=ss, where=ixs)
            np.sqrt(1.0 - ss, out=c, where=ixs)
        if np.any(ix2):
            c[ix2] = (w[ix2] / r[ix2]) * (1 - s2[ix2] * (a5 - u[ix2] - c2[ix2] * v[ix2]) / r[ix2])
            ixc = ix2 & (c <= 1.0)  # prevents arccos and sqrt from being invalid
            np.arccos(c, out=lat, where=ixc)
            ss[ixc] = 1 - c[ixc] * c[ixc]
            np.sqrt(ss, out=s, where=ixc)
        g = 1.0 - e2 * ss
        rg = a / np.sqrt(g)
        rf = a6 * rg
        u = w - rg * c
        v = zp - rf * s
        f = c * u + s * v
        m = c * v - s * u
        p = m / (rf / g + f)
        lat += p
        lat[np.asanyarray(z) < 0.0] *= -1
        lon = np.arctan2(y, x)
        alt = f + m * p / 2
    else:
        raise ValueError(f'Unknown algorithm: "{algorithm}"')

    if output == "combined":
        return np.array([lat, lon, alt]) if lat.size == 1 else np.vstack([lat, lon, alt])
    if output == "split":
        return (lat, lon, alt)
    raise ValueError(f'Unexpected value for output: "{output}"')


# %% Functions - find_earth_intersect
def find_earth_intersect(
    position: _V,
    pointing: _V,
    *,
    units: str = "m",
    use_backside: bool = False,
) -> _N | tuple[_N, _N, _N]:
    r"""
    Find where a given body unit vector may intersect the Earth.

    Parameters
    ----------
    position : (3, ) or (3, N) ndarray
        Position to look from, in earth centered, earth fixed coordinates
    pointing : (3, ) or (3, N) ndarray
        Unit vector for the direction to look, in the same frame as the position
    units : str, optional, from {"m", "ft"}
        Units for the position and the output, default is meters
    use_backside : bool, optional, default is False
        Whether to return the point where the line exits the far side of the Earth instead of where it enters

    Returns
    -------
    (3, ) or (3, N) ndarray
        Location on the surface of the Earth, or NaNs if it isn't in the direction being looked at

    Raises
    ------
    ValueError
        If the value for units is not one of the allowed options

    Notes
    -----
    #.  The Earth is the WGS84 ellipsoid.  It is symmetric about the Z axis, so inertial coordinates also work if their
        Z axis is aligned with the one for the Earth.
    #.  Updated by David C. Stauffer in December 2026 to return NaNs for any intersections that are behind the position,
        such as when pointing away from the Earth.
    #.  When inside the Earth, the point where the line enters is always behind the position, so only use_backside=True
        will find an intersection.
    #.  Updated by David C. Stauffer in December 2026 to return NaNs when the pointing vector is all zeros.

    See Also
    --------
    find_earth_intersect_wrapper : Version that handles the frame rotations and returns latitude, longitude and altitude.

    Examples
    --------
    >>> from dstauffman.aerospace import find_earth_intersect
    >>> import numpy as np
    >>> position = np.array([1.0e7, 0.0, 0.0])
    >>> pointing = np.array([-1.0, 0.0, 0.0])
    >>> earth_ecf = find_earth_intersect(position, pointing)
    >>> print(f"{earth_ecf[0]:.1f}")
    6378137.0

    >>> earth_ecf = find_earth_intersect(position, pointing, use_backside=True)
    >>> print(f"{earth_ecf[0]:.1f}")
    -6378137.0

    Look in a direction that misses the Earth
    >>> pointing = np.array([0.0, 1.0, 0.0])
    >>> print(find_earth_intersect(position, pointing))
    [nan nan nan]

    Look directly away from the Earth
    >>> pointing = np.array([1.0, 0.0, 0.0])
    >>> print(find_earth_intersect(position, pointing))
    [nan nan nan]

    """
    # Note equations derived using sympy and Earth Ellipsoid:
    # import sympy
    # px, py, pz, ux, uy, uz, a, b, d = sympy.symbols("px py pz ux uy uz a b d")
    # solutions = sympy.solve((px + d*ux)**2/a**2 + (py + d*uy)**2/a**2 + (pz + d*uz)**2/b**2 - 1, d)

    # determine units (TODO: do I really want to support both?)
    if units == "m":
        a = _a
        b = _b
    elif units == "ft":
        a = _a * M2FT
        b = _b * M2FT
    else:
        raise ValueError(f'Unexpected value for units: "{units}"')

    px = position[0, ...]
    py = position[1, ...]
    pz = position[2, ...]
    ux = pointing[0, ...]
    uy = pointing[1, ...]
    uz = pointing[2, ...]

    component = -(a**2) * pz * uz - b**2 * px * ux - b**2 * py * uy
    radical = (
        a**4*uz**2 + a**2*b**2*ux**2 + a**2*b**2*uy**2 - a**2*px**2*uz**2 + 2*a**2*px*pz*ux*uz
        - a**2*py**2*uz**2 + 2*a**2*py*pz*uy*uz - a**2*pz**2*ux**2 - a**2*pz**2*uy**2
        - b**2*px**2*uy**2 + 2*b**2*px*py*ux*uy - b**2*py**2*ux**2
    )  # fmt: skip
    magnitude = a**2 * uz**2 + b**2 * ux**2 + b**2 * uy**2
    # a pointing vector of all zeros has no direction, so it can't intersect anything
    magnitude = np.where(magnitude == 0, np.nan, magnitude)

    if use_backside:
        d = (component + b * np.sqrt(radical, where=radical >= 0, out=np.full(radical.shape, np.nan))) / magnitude
    else:
        d = (component - b * np.sqrt(radical, where=radical >= 0, out=np.full(radical.shape, np.nan))) / magnitude
    # ignore intersections that are behind the position, with a small tolerance for positions already on the surface
    d = np.where(d < -1e-9 * a, np.nan, d)
    return np.squeeze(np.vstack([px + d * ux, py + d * uy, pz + d * uz]))


# %% Functions - find_earth_intersect_wrapper
def find_earth_intersect_wrapper(
    position_eci: _V,
    q_body_eci: _Q,
    vec_body: _V,
    q_eci2ecf: _Q,
    *,
    units: str = "m",
    output: str = "combined",
    algorithm: str = "gersten",
    use_backside: bool = False,
) -> _N | tuple[_N, _N, _N]:
    r"""
    Find where a given body unit vector may intersect the Earth with given quaternion rotations.

    Parameters
    ----------
    position_eci : (3, ) or (3, N) ndarray
        Position to look from, in earth centered inertial coordinates
    q_body_eci : (4, ) or (4, N) ndarray
        Quaternion that rotates vectors from the body frame to the inertial frame
    vec_body : (3, ) or (3, N) ndarray
        Unit vector for the direction to look, in the body frame
    q_eci2ecf : (4, ) or (4, N) ndarray
        Quaternion that rotates vectors from the inertial frame to the earth fixed frame
    units : str, optional, from {"m", "ft"}
        Units for the position and the output altitude, default is meters
    output : str, optional, from {"combined", "split"}
        Whether to return one combined array, or separate latitude, longitude and altitude
    algorithm : str, optional, from {"gersten", "olson", "sofair"}
        Algorithm to use to convert to geodetic coordinates, see ecf2geod for more details
    use_backside : bool, optional, default is False
        Whether to return the point where the line exits the far side of the Earth instead of where it enters

    Returns
    -------
    (3, ) or (3, N) ndarray, or tuple of three ndarrays if output is "split"
        Geodetic latitude [rad], longitude [rad] and altitude, or NaNs if the Earth isn't in the direction being
        looked at

    Notes
    -----
    #.  The point is on the surface of the Earth, so the altitude is nominally zero, to within the accuracy of the
        chosen algorithm.

    See Also
    --------
    find_earth_intersect : Finds the intersection in cartesian coordinates.

    Examples
    --------
    >>> from dstauffman import RAD2DEG
    >>> from dstauffman.aerospace import find_earth_intersect_wrapper
    >>> import numpy as np
    >>> position_eci = np.array([1.0e7, 1.0e7, 1.0e7])
    >>> q_body_eci = np.array([0.0, 0.0, 0.0, 1.0])
    >>> vec_body = np.array([-0.7274, -0.3637, -0.5819])
    >>> q_eci2ecf = np.array([0.0, 0.0, 0.0, 1.0])
    >>> earth_lla = find_earth_intersect_wrapper(position_eci, q_body_eci, vec_body, q_eci2ecf)
    >>> print(f"lat={RAD2DEG * earth_lla[0]:.4f} deg, lon={RAD2DEG * earth_lla[1]:.4f} deg")
    lat=27.2269 deg, lon=78.5624 deg

    """
    pointing_eci = quat_times_vector(q_body_eci, vec_body)
    if False:  # pylint: disable=using-constant-test
        # Do calculations in ECI
        earth_eci = find_earth_intersect(position_eci, pointing_eci, units=units, use_backside=use_backside)  # type: ignore[unreachable]
        earth_ecf = quat_times_vector(q_eci2ecf, earth_eci)
    else:
        # Do calculations in ECF
        position_ecf = quat_times_vector(q_eci2ecf, position_eci)
        pointing_ecf = quat_times_vector(q_eci2ecf, pointing_eci)
        earth_ecf = find_earth_intersect(position_ecf, pointing_ecf, units=units, use_backside=use_backside)
    return ecf2geod(earth_ecf, units=units, output=output, algorithm=algorithm)


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_aerospace_earth", exit=False)
    doctest.testmod(verbose=False)
