r"""
Generic time based utilities.

Notes
-----
#.  Written by David C. Stauffer in May 2020.

"""

# %% Imports
from __future__ import annotations

import datetime as dt
import doctest
import re
from time import gmtime, strftime
from typing import Any, overload, TYPE_CHECKING
import unittest
import warnings

from dstauffman.constants import HAVE_MPL, HAVE_NUMPY, NP_DATETIME_UNITS, NP_NAT, NP_TIMEDELTA_FORM
from dstauffman.units import get_time_factor, ONE_DAY
from dstauffman.utils import is_datetime

__lazy_modules__ = ["matplotlib"]
if HAVE_MPL:
    from matplotlib import dates
if HAVE_NUMPY:
    import numpy as np

    isfinite = np.isfinite
    nan = np.nan
else:
    from math import isfinite, nan  # type: ignore[assignment]

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _D = NDArray[np.datetime64]
    _I = NDArray[np.int_]
    _N = NDArray[np.floating]
    _TD = NDArray[np.timedelta64]
    _AllDates = int | float | dt.datetime | dt.date | np.datetime64 | _D | _I | _N | None
    _NPDates = np.datetime64 | _D | _N

# %% Constants
# maps other names of units to the ones expected by numpy
_NP_MAP = {
    "year": "Y",
    "month": "M",
    "week": "W",
    "day": "D",
    "hour": "h",
    "hr": "h",
    "minute": "m",
    "min": "m",
    "second": "s",
    "sec": "s",
}


# %% Functions - get_np_time_units
def get_np_time_units(date: np.datetime64 | np.timedelta64 | str) -> str | None:
    r"""
    Gets the units for a given datetime64 or timedelta64.

    Parameters
    ----------
    date : ndarray
        Date to get the units for

    Returns
    -------
    str
        Name of the units

    See Also
    --------
    numpy.datetime64, numpy.timedelta64

    Notes
    -----
    #.  Written by David C. Stauffer in May 2020.

    Examples
    --------
    >>> from dstauffman import get_np_time_units
    >>> import numpy as np
    >>> x = np.datetime64("now")
    >>> units = get_np_time_units(x)
    >>> print(units)
    s

    """
    # convert the type to a string
    unit_str = date if isinstance(date, str) else str(date.dtype)
    # parse for a name and units in brackets
    matches = re.split(r"\[(.*)\]$", unit_str)
    form = matches[0]
    # do a sanity check and return the result
    assert form in {"datetime64", "timedelta64"}, f'Only expecting datetime64 or timedelta64, not "{form}".'
    return None if len(matches) == 1 else matches[1]


# %% Functions - get_ymd_from_np
def get_ymd_from_np(date: _NPDates) -> tuple[_I, _I, _I]:
    r"""
    Gets the year, month, and day for a given numpy datetime64.

    Parameters
    ----------
    date : numpy.datetime64 or (N, ) ndarray of datetime64
        Date

    Returns
    -------
    year : (N, ) ndarray of int
        Year
    month : (N, ) ndarray of int
        Month, from 1 to 12
    day : (N, ) ndarray of int
        Day of the month, from 1 to 31

    Notes
    -----
    #.  This functionality should absolutely already be included within numpy.
    #.  Written by David C. Stauffer in July 2022 based on https://stackoverflow.com/questions/13648774/get-year-month-or-day-from-numpy-datetime64

    Examples
    --------
    >>> from dstauffman import get_ymd_from_np
    >>> import numpy as np
    >>> date = np.array([np.datetime64('2022-07-15T12:34:56'), np.datetime64('1905-03-30T23:15:00')])
    >>> (y, m, d) = get_ymd_from_np(date)
    >>> print(y)
    [2022 1905]

    >>> print(m)
    [7 3]

    >>> print(d)
    [15 30]

    """
    year = date.astype("datetime64[Y]").astype(int) + 1970
    month = date.astype("datetime64[M]").astype(int) % 12 + 1
    day = (date - date.astype("datetime64[M]")).astype("timedelta64[D]").astype(int) + 1
    return (year, month, day)


# %% Functions - round_datetime
def round_datetime(date_time: dt.datetime | None = None, /, round_to_sec: float = 60, floor: bool = False) -> dt.datetime:
    r"""
    Round a datetime object to any time lapse in seconds.

    Parameters
    ----------
    date_time : datetime.datetime
        time to round, default now.
    round_to_sec : int or float
        Closest number of seconds to round to, default 60 seconds (i.e. rounds to nearest minute)
    floor : bool, optional default is False
        Whether to floor the time, instead of rounding to the nearest round_to_sec value

    Returns
    -------
    datetime.datetime
        Time rounded as specified

    See Also
    --------
    datetime.datetime

    Notes
    -----
    #. Originally written by Thierry Husson 2012.  Freely distributed.
    #. Adapted by David C. Stauffer in Feb 2015.
    #. Updated by David C. Stauffer in December 2026 to include the fractional seconds when rounding.

    Examples
    --------
    >>> from dstauffman import round_datetime
    >>> import datetime as dt
    >>> date_time = dt.datetime(2015, 3, 13, 8, 4, 10)
    >>> rounded_time = round_datetime(date_time)
    >>> print(rounded_time)
    2015-03-13 08:04:00

    """
    # set default for date_time
    if date_time is None:
        date_time = dt.datetime.now()
    # get the elapsed time since midnight, keeping it as a timedelta to be exact and include the microseconds
    midnight = date_time.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = date_time - midnight
    interval = dt.timedelta(seconds=round_to_sec)
    if not floor:
        elapsed += interval // 2
    # return the rounded result
    return midnight + (elapsed // interval) * interval


# %% Functions - round_np_datetime
@overload
def round_np_datetime(date_in: np.datetime64, /, time_delta: np.timedelta64, floor: bool = False) -> np.datetime64: ...
@overload
def round_np_datetime(date_in: _D, /, time_delta: np.timedelta64 | _TD, floor: bool = False) -> _D: ...
def round_np_datetime(
    date_in: np.datetime64 | _D, /, time_delta: np.timedelta64 | _TD, floor: bool = False
) -> np.datetime64 | _D:
    r"""
    Rounds a numpy datetime64 time to the specified delta.

    Parameters
    ----------
    date_in : numpy.datetime64
        Date to round
    time_delta : numpy.timedelta64
        Delta time to round the date to
    floor : bool
        Whether to round or floor the result, default is False, meaning round

    Returns
    -------
    date_out : numpy.datetime64
        Rounded date

    Notes
    -----
    #.  The date_in and time_delta values need to be in the same integer time unit basis
    #.  Values halfway between are rounded up, and NaTs are passed through to the output.
    #.  Written by David C. Stauffer in May 2020.

    Examples
    --------
    >>> from dstauffman import round_np_datetime
    >>> import datetime as dt
    >>> import numpy as np
    >>> date_zero  = np.datetime64(dt.date(2020, 1, 1))
    >>> dt_sec     = np.array([0, 0.2, 0.35, 0.45, 0.59, 0.61])
    >>> date_in    = date_zero + np.round(1000*dt_sec).astype("timedelta64[ms]")
    >>> time_delta = np.timedelta64(200, "ms")
    >>> date_out   = round_np_datetime(date_in, time_delta)
    >>> expected   = date_zero + np.array([0, 200, 400, 400, 600, 600]).astype("timedelta64[ms]")
    >>> print(all(date_out == expected))
    True

    """
    # check for consistent types
    assert (t1 := get_np_time_units(date_in)) == (  # type: ignore[arg-type]
        t2 := get_np_time_units(time_delta)  # type: ignore[arg-type]
    ), f'The time refernce types must be the same, not "{t1}" and "{t2}".'
    # check the 64 bit integer representations, using zero in place of any NaTs
    is_nat = np.isnat(date_in)
    date_in_int: _I = np.where(is_nat, 0, date_in.astype(np.int64))
    dt_int: _I = time_delta.astype(np.int64)  # type: ignore[assignment]
    # quantize to the desired unit
    quants = date_in_int // dt_int
    if not floor:
        # round up when at least half way, without dividing by two, as the delta may be odd
        remainder = date_in_int % dt_int
        quants = quants + (remainder >= dt_int - remainder)
    # scale and convert back to datetime outputs
    date_out: _D = (dt_int * quants).astype(date_in.dtype)
    if np.any(is_nat):
        # the empty index converts zero dimensional arrays back to scalars
        date_out = np.where(is_nat, NP_NAT, date_out).astype(date_in.dtype)[()]
    return date_out


# %% Functions - round_num_datetime
def round_num_datetime(date_in: _N, /, time_delta: float, floor: bool = False) -> _N:
    r"""
    Rounds a numerical datetime to the given value.

    Parameters
    ----------
    date_in : float
        Date to round
    time_delta : float
        Delta time to round the date to
    floor : bool
        Whether to round or floor the result, default is False, meaning round

    Returns
    -------
    date_out: float
        Rounded date

    Notes
    -----
    #.  The date_in and time_delta values need to be in the same time units, typically could be
        seconds or days.
    #.  Written by David C. Stauffer in June 2020.

    Examples
    --------
    >>> from dstauffman import round_num_datetime
    >>> import numpy as np
    >>> date_exact = np.arange(0, 10.1, 0.1)
    >>> date_in    = date_exact + 0.001 * np.random.default_rng().random(101)
    >>> time_delta = 0.1
    >>> date_out   = round_num_datetime(date_in, time_delta)
    >>> print(np.all(np.abs(date_out - date_exact) < 1e-12))
    True

    """
    # check if date value is too close to the tolerance floor
    max_date = np.max(np.abs(date_in), initial=0)
    if (max_date / time_delta) > (0.01 / np.finfo(float).eps):
        warnings.warn("This function may have problems if time_delta gets too small.")
    quants = date_in / time_delta
    rounded = np.floor(quants) if floor else np.round(quants)
    date_out: _N = rounded * time_delta
    return date_out


# %% Functions - round_time
@overload
def round_time(x: np.datetime64, /, t_round: np.timedelta64) -> np.datetime64: ...
@overload
def round_time(x: _D, /, t_round: np.timedelta64) -> _D: ...
def round_time(x: _NPDates, /, t_round: np.timedelta64) -> _NPDates:
    r"""
    Rounding function that handles either numpy datetimes or doubles (seconds).

    Parameters
    ----------
    x : (N, ) ndarray of float or datetime64
        Date to round
    t_round : np.timedelta64
        Time to round to, which must be in the same units as x when using numpy datetimes

    Returns
    -------
    (N, ) ndarray of float or datetime64
        Rounded time

    Notes
    -----
    #.  Written by David C. Stauffer in October 2020.

    Examples
    --------
    >>> from dstauffman import NP_DATETIME_FORM, NP_INT64_PER_SEC, NP_TIMEDELTA_FORM, round_time
    >>> import datetime as dt
    >>> import numpy as np
    >>> date_zero = np.datetime64(dt.date(2020, 1, 1)).astype(NP_DATETIME_FORM)
    >>> x_sec     = np.array([0, 0.2, 0.35, 0.45, 0.59, 0.61])
    >>> x_np      = date_zero + np.round(NP_INT64_PER_SEC * x_sec).astype(NP_TIMEDELTA_FORM)
    >>> t_round   = np.timedelta64(200, "ms").astype(NP_TIMEDELTA_FORM)

    >>> date_out1 = round_time(x_sec, t_round)
    >>> expected1 = np.array([0., 0.2, 0.4, 0.4, 0.6, 0.6])
    >>> print(all(abs(date_out1 - expected1) < 1e-14))
    True

    >>> date_out2 = round_time(x_np, t_round)
    >>> expected2 = date_zero + np.array([0, 200, 400, 400, 600, 600]).astype("timedelta64[ms]" \
    ...     ).astype(NP_TIMEDELTA_FORM)
    >>> print(all(date_out2 == expected2))
    True

    """
    if is_datetime(x):
        assert np.issubdtype(x.dtype, np.datetime64)  # for typing
        return round_np_datetime(x, t_round)  # type: ignore[arg-type]
    assert isinstance(x, np.ndarray)  # for typing
    return round_num_datetime(x, t_round / np.timedelta64(1, "s"))  # type: ignore[arg-type]


# %% Functions - floor_datetime
def floor_datetime(date_time: dt.datetime | None = None) -> dt.datetime:
    r"""
    Floors a datetime object to an integer date.

    Parameters
    ----------
    date_time : datetime.datetime
        time to round, default now.

    Returns
    -------
    datetime.datetime
        Time floored to given date

    See Also
    --------
    datetime.datetime

    Notes
    -----
    #. Written by David C. Stauffer in July 2026.

    Examples
    --------
    >>> from dstauffman import floor_datetime
    >>> import datetime as dt
    >>> date_time = dt.datetime(2015, 3, 13, 8, 4, 10)
    >>> floored_time = floor_datetime(date_time)
    >>> print(floored_time)
    2015-03-13 00:00:00

    """
    return round_datetime(date_time, round_to_sec=ONE_DAY, floor=True)


# %% Functions - floor_np_datetime
@overload
def floor_np_datetime(date_in: np.datetime64) -> np.datetime64: ...
@overload
def floor_np_datetime(date_in: _D) -> _D: ...
def floor_np_datetime(date_in: np.datetime64 | _D) -> np.datetime64 | _D:
    r"""
    Floors a numpy datetime64 time to the specified day.

    Parameters
    ----------
    date_in : numpy.datetime64
        Date to round

    Returns
    -------
    date_out : numpy.datetime64
        Floored date

    Notes
    -----
    #.  Written by David C. Stauffer in July 2026.

    Examples
    --------
    >>> from dstauffman import floor_np_datetime
    >>> import datetime as dt
    >>> import numpy as np
    >>> date_zero  = np.datetime64(dt.date(2020, 1, 1))
    >>> dt_sec     = np.array([0, 0.2, 0.35, 0.45, 86400.59, 0.61])
    >>> date_in    = date_zero + np.round(1000*dt_sec).astype("timedelta64[ms]")
    >>> date_out   = floor_np_datetime(date_in)
    >>> expected   = date_zero + np.array([0, 0, 0, 0, 86400000, 0]).astype("timedelta64[ms]")
    >>> print(all(date_out == expected))
    True

    """
    time_units = np.datetime_data(date_in.dtype)[0]
    time_delta = np.timedelta64(ONE_DAY, "s").astype(f"timedelta64[{time_units}]")
    return round_np_datetime(date_in, time_delta=time_delta, floor=True)


# %% Functions - floor_num_datetime
def floor_num_datetime(date_in: _N) -> _N:
    r"""
    Floors a numerical datetime to a given day.

    Parameters
    ----------
    date_in : float
        Date to round

    Returns
    -------
    date_out: float
        Rounded date

    Notes
    -----
    #.  This date_in is assumed to be in seconds.
    #.  Written by David C. Stauffer in July 2026.

    Examples
    --------
    >>> from dstauffman import floor_num_datetime
    >>> import numpy as np
    >>> date_exact = np.arange(0, 10.1, 0.1)
    >>> date_exact[5] += 86400.0
    >>> date_exact[10] += 129600.0
    >>> date_exact[15] += 172800.0
    >>> date_in = date_exact + 0.001 * np.random.default_rng().random(101)
    >>> date_out = floor_num_datetime(date_in)
    >>> expected = np.zeros(date_in.shape)
    >>> expected[5] += 86400.0
    >>> expected[10] += 86400.0
    >>> expected[15] += 2 * 86400.0
    >>> print(np.all(np.abs(date_out - expected) < 1e-12))
    True

    """
    return round_num_datetime(date_in, time_delta=ONE_DAY, floor=True)


# %% Functions - convert_date
def convert_date(  # noqa: C901
    date: Any,
    form: str,
    date_zero: dt.datetime | None = None,
    *,
    old_form: str = "sec",
    numpy_form: str = "datetime64[ns]",
) -> _AllDates:
    r"""
    Converts the given date between different forms.

    Parameters
    ----------
    date : as `old_form`
        Date
    form : str
        Desired date output form, from: {"datetime", "numpy", "matplotlib", "sec", "min", "hr",
            "day", "month", "year"}
    date_zero : class datetime.datetime
        Date represented by zero when using numeric forms
    old_form : str
        Form of given date input, same options as `form`
    numpy_form : str
        If using numpy datetimes, then they are in this form

    Returns
    -------
    out : as `form`
        Date in new desired form

    Raises
    ------
    ValueError
        If a form isn't one of the allowed options, or date_zero is needed, but isn't a datetime
    RuntimeError
        If using the matplotlib form and it is not installed

    Notes
    -----
    #.  Can handle NaNs, NaTs, and Infs
    #.  Written by David C. Stauffer in June 2020.
    #.  This function fails the do one thing principle and is impossible to statically type well.
        Consider splitting into several smaller subfunctions with a wrapper.

    Examples
    --------
    >>> from dstauffman import convert_date
    >>> import datetime as dt
    >>> date = 3725.5
    >>> form = "datetime"
    >>> date_zero = dt.datetime(2020, 6, 1, 0, 0, 0)
    >>> out = convert_date(date, form, date_zero)
    >>> print(out)
    2020-06-01 01:02:05.500000

    """
    # hard-coded values
    # fmt: off
    date_forms = {"datetime", "numpy", "matplotlib"}
    # TODO: allow time forms for "min", "hr", "day", "month", "year", etc.
    time_forms = {"sec"}
    # fmt: on
    all_forms = date_forms | time_forms
    # data checks
    if form not in all_forms:
        raise ValueError(f'Unexpected form of "{form}".')
    if old_form not in all_forms:
        raise ValueError(f'Unexpected old_form of "{old_form}".')
    # exit if not changing anything
    if form == old_form:
        return date  # type: ignore[no-any-return]
    out: _AllDates
    # check MPL conditions
    if not HAVE_MPL and (form == "matplotlib" or old_form == "matplotlib"):
        raise RuntimeError("You must have matplotlib installed to do this conversion.")
    # convert to array as necessary
    is_actual_date: bool
    if form != "datetime" and old_form != "datetime":
        date = np.asanyarray(date)
        is_actual_date = np.any(isfinite(date))  # type: ignore[assignment]
    # determine if you have real dates to process
    elif date is None:
        is_actual_date = False
    elif isinstance(date, (dt.datetime, dt.date)):
        is_actual_date = True
    elif isinstance(date, list):
        # Note: this assumes all entries of the list are the same
        is_actual_date = len(date) > 0 and isinstance(date[0], (dt.datetime, dt.date))
    elif isinstance(date, (int, float)):
        is_actual_date = isfinite(date)
    else:
        is_actual_date = np.any(isfinite(date))  # type: ignore[assignment]
    # check for bad date_zero
    if form in time_forms or (old_form in time_forms and is_actual_date):
        if date_zero is None:
            raise ValueError("You must specify a date_zero.")
        if not isinstance(date_zero, dt.datetime):
            raise ValueError("The date_zero is expected to be a datetime object.")
    # do all possible conversions
    # from seconds
    if old_form in time_forms:
        is_num = isfinite(date) if is_actual_date else False
        if form == "datetime":
            out = date_zero + dt.timedelta(seconds=date) if is_num else None  # type: ignore[assignment, operator]  # ty: ignore[unsupported-operator]
        elif form == "numpy":
            out = np.full(date.shape, NP_NAT, dtype=numpy_form)
            if np.any(is_num):
                datetime_units = get_np_time_units(numpy_form)
                with warnings.catch_warnings(action="ignore", category=UserWarning):
                    date_zero_np = (
                        np.datetime64(date_zero) if datetime_units is None else np.datetime64(date_zero, datetime_units)  # type: ignore[call-overload]
                    )
                if np.issubdtype(date.dtype, np.signedinteger):
                    out[is_num] = (date_zero_np + (date[is_num].astype(np.int64) * 10**9).astype("timedelta64[ns]")).astype(numpy_form)  # fmt: skip
                else:
                    out[is_num] = (date_zero_np + np.round(date[is_num] * 1e9).astype("timedelta64[ns]")).astype(numpy_form)  # fmt: skip
        elif form == "matplotlib":  # pragma: no branch
            out = date.copy()
            if np.any(is_num):
                out[is_num] = dates.date2num(date_zero) + date[is_num] / ONE_DAY
    # from datetime
    elif old_form == "datetime":
        is_num = date is not None
        if form == "numpy":
            with warnings.catch_warnings(action="ignore", category=UserWarning):
                out = np.array(date, dtype=numpy_form)
        elif form == "matplotlib":
            out = dates.date2num(date) if is_num else np.nan
        elif form in time_forms:  # pragma: no branch
            if is_num:
                delta_time = date - date_zero
                out = ONE_DAY * delta_time.days + delta_time.seconds + delta_time.microseconds / 1000000
            else:
                out = nan
    # from numpy
    elif old_form == "numpy":
        is_num = ~np.isnat(date)
        if form == "datetime":
            out = dt.datetime.fromtimestamp(date.astype("datetime64[ns]").astype(np.int64) / 10**9, tz=dt.UTC) if is_num else None  # fmt: skip
        elif form == "matplotlib":
            out = dates.date2num(date)
        elif form in time_forms:  # pragma: no branch
            out = np.full(date.shape, np.nan)
            if np.any(is_num):
                with warnings.catch_warnings(action="ignore", category=UserWarning):
                    out[is_num] = (date[is_num] - np.array(date_zero, dtype="datetime64[ns]")).astype("timedelta64[ns]").astype(np.int64) / 10**9  # fmt: skip
    # from matplotlib
    elif old_form == "matplotlib":  # pragma: no branch
        is_num = np.isfinite(date)
        if form == "datetime":
            out = dates.num2date(date) if is_num else None
        elif form == "numpy":
            out = np.full(date.shape, NP_NAT, dtype=numpy_form)
            if np.any(is_num):
                # TODO: I don't like this method, but the dates.num2date always returns a timezone aware datetime
                out[is_num] = np.array([x.replace(tzinfo=None) for x in dates.num2date(date[is_num])], dtype=numpy_form)
        elif form in time_forms:  # pragma: no branch
            out = ONE_DAY * (date - dates.date2num(date_zero))
    # convert from seconds to other time forms if necessary
    if form in time_forms and form != "sec":
        raise ValueError("Time forms other than seconds are not yet implemented.")  # pragma: no cover
    return out


# %% Functions - convert_time_units
def convert_time_units(time: float, old_unit: str, new_unit: str) -> int | float:
    r"""
    Converts the given time history from the old units to the new units.

    Parameters
    ----------
    time : array_like
        Time history in the old units
    old_unit : str
        Name of the old units
    new_unit : str
        Name of the desired new units

    Returns
    -------
    out : ndarray
        New time history in the new units

    Notes
    -----
    #.  Written by David C. Stauffer in June 2020.

    Examples
    --------
    >>> from dstauffman import convert_time_units
    >>> time = 7200.
    >>> old_unit = "sec"
    >>> new_unit = "hr"
    >>> out = convert_time_units(time, old_unit, new_unit)
    >>> print(out)
    2.0

    """
    if old_unit == new_unit:
        return time
    mult_old = get_time_factor(old_unit)
    mult_new = get_time_factor(new_unit)
    mult = mult_old / mult_new
    return time * mult


# %% Functions - convert_datetime_to_np
@overload
def convert_datetime_to_np(time: dt.datetime, /, units: str = ...) -> np.datetime64: ...
@overload
def convert_datetime_to_np(time: list[dt.datetime], /, units: str = ...) -> _D: ...
def convert_datetime_to_np(time: dt.datetime | list[dt.datetime], /, units: str = NP_DATETIME_UNITS) -> np.datetime64 | _D:
    r"""
    Convenience wrapper to convert a datetime.datetime to a numpy.datetime64 with the desired units.

    Parameters
    ----------
    time : datetime.datetime
        Date/time
    units : str, optional
        Units to use within numpy.datetime64

    Returns
    -------
    np.datetime64
        Date/time as np.datetime64 equivalent

    Notes
    -----
    #.  Written by David C. Stauffer in October 2020.

    Examples
    --------
    >>> from dstauffman import convert_datetime_to_np
    >>> import datetime as dt
    >>> time = dt.datetime(2020, 10, 1, 12, 34, 56, 789)
    >>> print(convert_datetime_to_np(time))
    2020-10-01T12:34:56.000789000

    """
    if isinstance(time, list):
        out = np.empty(len(time), dtype="datetime64[" + units + "]")
        for ix, t in enumerate(time):
            out[ix] = np.datetime64(t, units)  # type: ignore[call-overload]
        return out
    return np.datetime64(time, units)  # type: ignore[call-overload, no-any-return]


# %% Functions - convert_duration_to_np
def convert_duration_to_np(date_time: dt.timedelta, /, units: str = NP_DATETIME_UNITS) -> np.timedelta64:
    r"""
    Convenience wrapper to convert a datetime.timedelta to a numpy.timedelta64 with the desired units.

    Parameters
    ----------
    date_time : datetime.timedelta
        time duration
    units : str, optional
        Units to use within numpy.datetime64

    Returns
    -------
    np.timedelta64
        Time duration as np.timedelta64 equivalent

    Notes
    -----
    #.  Written by David C. Stauffer in October 2020.

    Examples
    --------
    >>> from dstauffman import convert_duration_to_np
    >>> import datetime as dt
    >>> date_time = dt.timedelta(minutes=90)
    >>> print(convert_duration_to_np(date_time))
    5400000000000 nanoseconds

    """
    return np.timedelta64(date_time, units)  # type: ignore[call-overload, no-any-return]


# %% Functions - convert_num_dt_to_np
@overload
def convert_num_dt_to_np(date_time: float, /, units: str = ..., np_units: str = ...) -> np.timedelta64: ...
@overload
def convert_num_dt_to_np(date_time: _I | _N, /, units: str = ..., np_units: str = ...) -> _TD: ...
def convert_num_dt_to_np(
    date_time: float | _I | _N, /, units: str = "sec", np_units: str = NP_TIMEDELTA_FORM
) -> np.timedelta64 | _TD:
    r"""
    Converts a numeric duration, in seconds by default, to a numpy.timedelta64 with the desired units.

    Parameters
    ----------
    date_time : int or float or ndarray
        Time duration in the given units
    units : str, optional, default is "sec"
        Units of the input, as a numpy abbreviation or from {"year", "month", "week", "day", "hour", "hr", "minute", "min",
        "second", "sec"}
    np_units : str, optional, default is "timedelta64[ns]"
        Type to use for the output

    Returns
    -------
    np.timedelta64 or ndarray of np.timedelta64
        Time duration as np.timedelta64 equivalent

    Raises
    ------
    ValueError
        If given a fraction of a month or year, as they don't have a fixed length

    Notes
    -----
    #.  Any fractional part is rounded to the nearest nanosecond.
    #.  NaNs and infinities are returned as NaTs.
    #.  Written by David C. Stauffer in October 2020.
    #.  Updated by David C. Stauffer in December 2026 to work with floats and arrays.

    Examples
    --------
    >>> from dstauffman import convert_num_dt_to_np, ONE_MINUTE
    >>> date_time = 90 * ONE_MINUTE
    >>> print(convert_num_dt_to_np(date_time))
    5400000000000 nanoseconds

    >>> print(convert_num_dt_to_np(1.5, units="min", np_units="timedelta64[s]"))
    90 seconds

    """
    units = _NP_MAP.get(units, units)
    value = np.asanyarray(date_time)
    # integers can be converted directly, where the empty index converts zero dimensional arrays back to scalars
    if np.issubdtype(value.dtype, np.integer):
        return value.astype(np.int64).astype(f"timedelta64[{units}]").astype(np_units)[()]
    # convert the whole and fractional parts separately, as numpy only allows integers
    is_num = np.isfinite(value)
    value = np.where(is_num, value, 0.0)
    whole = np.floor(value)
    fraction = value - whole
    out = whole.astype(np.int64).astype(f"timedelta64[{units}]").astype(np_units)
    if np.any(fraction):
        if units in {"M", "Y"}:
            raise ValueError("Fractions of a month or year are not allowed, as they don't have a fixed length.")
        ns_per_unit = np.timedelta64(1, units) / np.timedelta64(1, "ns")  # type: ignore[call-overload]
        out = out + np.round(fraction * ns_per_unit).astype("timedelta64[ns]").astype(np_units)
    return np.where(is_num, out, np.timedelta64("NaT", "ns").astype(np_units))[()]


# %% Functions - get_delta_time_str
def get_delta_time_str(
    start_time: dt.datetime | dt.timedelta,
    final_time: dt.datetime | None = None,
    *,
    format_: str = "%H:%M:%S",
) -> str:
    r"""
    Determine the elapsed time in a form useful for logging.

    Parameters
    ----------
    start_time : class datetime.datetime or datetime.timedelta
        Initial time, or a duration, in which case you don't need a final time
    final_time : class datetime.datetime
        Final time to be differenced with the start_time
    format_ : str
        Format used to display the results

    Returns
    -------
    str
        Duration as a string

    Notes
    -----
    #.  Written by David C. Stauffer in May 2021.
    #.  This function would be completely superfluous if datetime.timedelta had a strftime method.
    #.  Any whole days are intentionally dropped, so a duration of 25 hours is displayed as one hour.

    Examples
    --------
    >>> from dstauffman import get_delta_time_str
    >>> import datetime as dt
    >>> start_time = dt.datetime.now()
    >>> final_time = start_time + dt.timedelta(seconds=5, microseconds=10000)
    >>> print(get_delta_time_str(start_time, final_time))
    00:00:05

    Whole days are not included
    >>> print(get_delta_time_str(dt.timedelta(days=1, hours=1)))
    01:00:00

    """
    if isinstance(start_time, dt.timedelta):
        delta_time = start_time
        assert final_time is None
    elif final_time is None:
        delta_time = dt.datetime.now() - start_time
    else:
        delta_time = final_time - start_time
    return strftime(format_, gmtime(delta_time.total_seconds()))


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_time", exit=False)
    doctest.testmod(verbose=False)
