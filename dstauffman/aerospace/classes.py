r"""
Classes related to Kalman Filter analysis.

Notes
-----
#.  Written by David C. Stauffer in April 2019.

"""

# %% Imports
from __future__ import annotations

import copy
import doctest
from typing import Any, Literal, NotRequired, overload, TYPE_CHECKING, TypedDict, Unpack
import unittest

from dstauffman import chop_time, Frozen, HAVE_H5PY, HAVE_NUMPY, is_datetime, load_method, NP_DATETIME_FORM, save_method

if HAVE_H5PY:
    import h5py
if HAVE_NUMPY:
    import numpy as np
if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import DTypeLike, NDArray

    _B = NDArray[np.bool_]
    _D = NDArray[np.datetime64]
    _I = NDArray[np.int_]
    _N = NDArray[np.floating]
    _Chan = list[str] | tuple[str, ...]
    _Sets = set[str] | frozenset[str]
    _Time = float | np.datetime64
    _Array = _B | _D | _I | _N

    class _KfKwargs(TypedDict):
        units: NotRequired[str]
        num_innovs: NotRequired[int]
        num_axes: NotRequired[int]


# %% Support Functions
@overload
def _chop_wrapper[T](
    orig: T,
    exclude: _Sets,
    ti: _Time = ...,
    tf: _Time = ...,
    *,
    include_last: bool = ...,
    inplace: bool = ...,
    return_ends: Literal[True],
    subclasses: _Sets = ...,
) -> tuple[T, T, T]: ...
@overload
def _chop_wrapper[T](
    orig: T,
    exclude: _Sets,
    ti: _Time = ...,
    tf: _Time = ...,
    *,
    include_last: bool = ...,
    inplace: bool = ...,
    return_ends: Literal[False] = ...,
    subclasses: _Sets = ...,
) -> T: ...
def _chop_wrapper[T](
    orig: T,
    exclude: _Sets,
    ti: _Time | None = None,
    tf: _Time | None = None,
    *,
    include_last: bool = True,
    inplace: bool = False,
    return_ends: bool = False,
    subclasses: _Sets | None = None,
) -> T | tuple[T, T, T]:
    r"""
    Chops the given data structure to the given time bounds.

    Parameters
    ----------
    orig : class
        Data structure to chop, which must have a `time` field
    exclude : set of str
        Names of the fields that are not a function of time, and thus should not be chopped
    ti : float or numpy.datetime64, optional
        Initial time to keep, inclusive, default is to start from the beginning
    tf : float or numpy.datetime64, optional
        Final time to keep, default is to go to the end
    include_last : bool, optional, default is True
        Whether to include the point at the final time, otherwise it is part of the data after the final time
    inplace : bool, optional, default is False
        Whether to modify the original instance instead of a copy
    return_ends : bool, optional, default is False
        Whether to also return the data from before and after the given time bounds
    subclasses : set of str, optional
        Names of any fields that are data structures with their own `chop` method. These should also be in `exclude`

    Returns
    -------
    left : class
        Data from before the initial time, only returned if return_ends is True
    out : class
        Data within the time bounds
    right : class
        Data from after the final time, only returned if return_ends is True

    Examples
    --------
    >>> from dstauffman.aerospace import KfInnov
    >>> from dstauffman.aerospace.classes import _chop_wrapper
    >>> import numpy as np
    >>> innov = KfInnov()
    >>> innov.time = np.arange(6)
    >>> exclude = {"name", "chan", "units"}
    >>> (left, out, right) = _chop_wrapper(innov, exclude, ti=2, tf=4, return_ends=True)
    >>> print(left.time, out.time, right.time)
    [0 1] [2 3 4] [5]

    """
    assert orig.time is not None, "You can't chop an uninitialized time field."  # type: ignore[attr-defined]
    # Note: infinity also works as an open bound for dates, while NaT does not
    if ti is None:
        ti = -np.inf
    if tf is None:
        tf = np.inf
    if return_ends:
        left = copy.deepcopy(orig)
        right = copy.deepcopy(orig)
        # Note: when there isn't a bound, then there isn't any data past it, so mask everything out
        if np.isfinite(ti):
            chop_time(left, time_field="time", exclude=exclude, ti=-np.inf, tf=ti, right=False)
        else:
            chop_time(left, time_field="time", exclude=exclude, mask=False)
        if np.isfinite(tf):
            chop_time(right, time_field="time", exclude=exclude, ti=tf, tf=np.inf, left=not include_last)
        else:
            chop_time(right, time_field="time", exclude=exclude, mask=False)
    out = orig if inplace else copy.deepcopy(orig)
    chop_time(out, time_field="time", exclude=exclude, ti=ti, tf=tf, right=include_last)
    if subclasses is not None:
        for sub in subclasses:
            temp = getattr(out, sub).chop(ti=ti, tf=tf, include_last=include_last, inplace=inplace, return_ends=return_ends)
            if return_ends:
                setattr(left, sub, temp[0])
                setattr(out, sub, temp[1])
                setattr(right, sub, temp[2])
            else:
                setattr(out, sub, temp)
    if return_ends:
        return (left, out, right)
    return out


# %% KfInnov
class KfInnov(Frozen):
    r"""
    A class for Kalman Filter innovations outputs.

    Attributes
    ----------
    name : str
        Name of the innovation structure, often specifying which sensor it comes from, like GPS
    chan : [M, ] list of str
        Names of the different axes found within the innovations
    units : str
        Units for the innovations
    time : (N, ) ndarray
        Time vector
    innov : (M, N) ndarray
        Time history of the raw innovations
    norm : (M, N) ndarray
        Time history of the normalized innovations
    status : (N,)
        Status of the innovation, such as applied, or reason for rejection
    fploc : (2, N), optional
        Focal plane location for sightings that are on a 2D focal plane
    snr : (N, ), optional
        Information about the signal to noise ratio (SNR) or about the magnitude or brightness

    Notes
    -----
    #.  Written by David C. Stauffer in April 2019.
    #.  Uses Fortran (columnwise) ordering on matrices, as that is the way they will be sliced when
        running within the Kalman filter

    Examples
    --------
    >>> from dstauffman.aerospace import KfInnov
    >>> innov = KfInnov()

    """

    def __init__(
        self,
        *,
        name: str = "",
        units: str = "",
        chan: _Chan | None = None,
        num_innovs: int = 0,
        num_axes: int = 0,
        time_dtype: DTypeLike = float,
    ) -> None:
        r"""Initializes a new KfInnov instance."""
        self.name = name
        self.chan: _Chan | None
        if chan is not None:
            self.chan = chan
        elif num_axes > 0:
            self.chan = ["" for i in range(num_axes)]
        else:
            self.chan = None
        self.units = units
        self.time: _N | _D | None
        self.innov: _N | None
        self.norm: _N | None
        self.status: _I | None
        # fmt: off
        if num_innovs > 0:
            self.time   = np.empty(num_innovs, dtype=time_dtype)
            innov_shape = (num_axes, num_innovs) if num_axes > 1 else (num_innovs,)
            self.innov  = np.full(innov_shape, np.nan, order="F")
            self.norm   = np.full(innov_shape, np.nan, order="F")
            self.status = np.empty(num_innovs, dtype=int)
        else:
            self.time   = None
            self.innov  = None
            self.norm   = None
            self.status = None
        # fmt: on
        self.fploc: _N | None = None
        self.snr: _N | None = None

    def combine(self, kfinnov2: KfInnov, /, *, inplace: bool = False) -> KfInnov:
        r"""
        Combines two KfInnov structures together.

        Parameters
        ----------
        kfinnov2 : class KfInnov
            Data to add to the end of this instance
        inplace : bool, optional, default is False
            Whether to modify this instance instead of a copy

        Returns
        -------
        class KfInnov
            Combined data

        Notes
        -----
        #.  If either instance has no time, then the other is returned.

        Examples
        --------
        >>> from dstauffman.aerospace import KfInnov
        >>> import numpy as np
        >>> innov1 = KfInnov(name="GPS", num_innovs=3, num_axes=2)
        >>> innov1.time[:] = [0.0, 1.0, 2.0]
        >>> innov2 = KfInnov(name="GPS", num_innovs=2, num_axes=2)
        >>> innov2.time[:] = [3.0, 4.0]
        >>> innov = innov1.combine(innov2)
        >>> print(innov.time)
        [0. 1. 2. 3. 4.]
        >>> print(innov.innov.shape)
        (2, 5)

        """
        # allow an empty structure to be passed through
        if self.time is None:
            if inplace:
                for key, value in vars(kfinnov2).items():
                    setattr(self, key, value)
            return kfinnov2  # TODO: make a copy?
        # concatenate fields
        kfinnov = self if inplace else copy.deepcopy(self)
        if kfinnov2.time is None:
            return kfinnov
        assert kfinnov.time is not None
        assert kfinnov2.time is not None
        kfinnov.time = np.hstack((self.time, kfinnov2.time))  # type: ignore[assignment]
        # TODO: deal with Nones
        # Note: hstack works on the time axis for both 1D (single axis) and 2D data
        kfinnov.innov = np.hstack((self.innov, kfinnov2.innov))  # type: ignore[arg-type]
        kfinnov.norm = np.hstack((self.norm, kfinnov2.norm))  # type: ignore[arg-type]
        kfinnov.status = np.hstack((self.status, kfinnov2.status))  # type: ignore[arg-type]
        if self.fploc is not None and kfinnov2.fploc is not None:
            kfinnov.fploc = np.column_stack((self.fploc, kfinnov2.fploc))
        if self.snr is not None and kfinnov2.snr is not None:
            kfinnov.snr = np.hstack((self.snr, kfinnov2.snr))
        return kfinnov

    @overload
    def chop(
        self, ti: _Time = ..., tf: _Time = ..., *, include_last: bool = ..., inplace: bool = ..., return_ends: Literal[True]
    ) -> tuple[KfInnov, KfInnov, KfInnov]: ...
    @overload
    def chop(
        self,
        ti: _Time = ...,
        tf: _Time = ...,
        *,
        include_last: bool = ...,
        inplace: bool = ...,
        return_ends: Literal[False] = ...,
    ) -> KfInnov: ...
    def chop(
        self,
        ti: _Time | None = None,
        tf: _Time | None = None,
        *,
        include_last: bool = True,
        inplace: bool = False,
        return_ends: bool = False,
    ) -> KfInnov | tuple[KfInnov, KfInnov, KfInnov]:
        r"""
        Chops the KfInnov data structure to the given time bounds.

        Parameters
        ----------
        ti : float or numpy.datetime64, optional
            Initial time to keep, inclusive, default is to start from the beginning
        tf : float or numpy.datetime64, optional
            Final time to keep, default is to go to the end
        include_last : bool, optional, default is True
            Whether to include the point at the final time, otherwise it is part of the data after the final time
        inplace : bool, optional, default is False
            Whether to modify this instance instead of a copy
        return_ends : bool, optional, default is False
            Whether to also return the data from before and after the time bounds

        Returns
        -------
        left : class KfInnov
            Data from before the initial time, only returned if return_ends is True
        out : class KfInnov
            Data within the time bounds
        right : class KfInnov
            Data from after the final time, only returned if return_ends is True

        Examples
        --------
        >>> from dstauffman.aerospace import KfInnov
        >>> import numpy as np
        >>> innov = KfInnov(name="GPS", num_innovs=6, num_axes=2)
        >>> innov.time[:] = np.arange(6.0)
        >>> out = innov.chop(ti=1.0, tf=3.0)
        >>> print(out.time)
        [1. 2. 3.]

        >>> (left, out, right) = innov.chop(ti=1.0, tf=3.0, return_ends=True)
        >>> print(left.time, right.time)
        [0.] [4. 5.]

        """
        exclude = frozenset({"name", "chan", "units"})
        out = _chop_wrapper(
            self, exclude=exclude, ti=ti, tf=tf, include_last=include_last, inplace=inplace, return_ends=return_ends
        )  # type: ignore[call-overload]
        return out  # type: ignore[no-any-return]


# %% Kf
class Kf(Frozen):
    r"""
    A class for doing Kalman Filter analysis.

    Attributes
    ----------
    name : str
        Name of the structure, used when comparing multiple sources or runs
    chan : list of str
        Name of the states in the state and covar fields
    time : (N, ) ndarray
        Time vector
    att : (4, N) ndarray
        Attitude quaternion history
    pos : (3, N) ndarray
        Position history
    vel : (3, N) ndarray
        Velocity history
    active : (M, ) ndarray
        Active states
    state : (M, N) ndarray
        Active state history
    istate : (M, ) ndarray
        Initial state values
    covar : (M, N) ndarray
        Covariance history
    innov : class KfInnov
        Innovation history for GPS measurements

    Examples
    --------
    >>> from dstauffman.aerospace import Kf
    >>> kf = Kf()

    """

    def __init__(
        self,
        *,
        name: str = "",
        chan: _Chan | None = None,
        num_points: int = 0,
        num_states: int = 0,
        time_dtype: DTypeLike = float,
        active_states: _I | None = None,
        innov_class: Any = None,
        use_pv: bool = True,
        innov_chan: _Chan | None = None,
        **kwargs: Unpack[_KfKwargs],
    ) -> None:
        r"""Initializes a new Kf instance."""
        self.name = name
        self.chan: list[str] | tuple[str, ...] | None
        if chan is not None:
            self.chan = chan
        elif num_states > 0:
            self.chan = ["" for i in range(num_states)]
        else:
            self.chan = None
        self.time: _N | _D | None
        self.att: _N | None
        self.pos: _N | None
        self.vel: _N | None
        self.active: _B | _I | None
        self.state: _N | None
        self.istate: _N | None
        self.covar: _N | None
        # fmt: off
        if num_points > 0:
            num_active   = num_states if active_states is None else len(active_states)
            state_shape  = (num_active, num_points) if num_active > 1 else (num_points,)
            self.time    = np.empty(num_points, dtype=time_dtype)
            self.att     = np.empty((4, num_points), order="F")
            if use_pv:
                self.pos = np.empty((3, num_points), order="F")
                self.vel = np.empty((3, num_points), order="F")
            self.active  = active_states if active_states is not None else np.arange(num_states)
            self.state   = np.empty(state_shape, order="F")
            self.istate  = np.empty(num_states)
            self.covar   = np.empty(state_shape, order="F")
        else:
            self.time    = None
            self.att     = None
            if use_pv:
                self.pos = None
                self.vel = None
            self.active  = None
            self.state   = None
            self.istate  = None
            self.covar   = None
        self.innov: Any
        # fmt: on
        if innov_class is None:
            self.innov = KfInnov(time_dtype=time_dtype, chan=innov_chan, **kwargs)
            self._subclasses = frozenset({"innov"})  # fmt: skip
        elif callable(innov_class):
            self.innov = innov_class(time_dtype=time_dtype, chan=innov_chan, **kwargs)
            self._subclasses = frozenset({"innov"})  # fmt: skip
        else:
            for innov_name, func in innov_class.items():
                setattr(self, innov_name, func(time_dtype=time_dtype, chan=innov_chan, **kwargs))
            self._subclasses = frozenset(innov_class.keys())

    def save(self, filename: Path | None = None) -> None:
        r"""
        Save the object to disk as an HDF5 file.

        Parameters
        ----------
        filename : class pathlib.Path, optional
            Name of the file to save, if not given, then nothing is saved

        Examples
        --------
        >>> from dstauffman.aerospace import Kf
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> kf = Kf(name="KF", num_points=3, num_states=6)
        >>> kf.time[:] = [0.0, 1.0, 2.0]
        >>> with TemporaryDirectory() as folder:
        ...     filename = Path(folder) / "kf.hdf5"
        ...     kf.save(filename)
        ...     kf2 = Kf.load(filename)
        >>> print(kf2.time)
        [0. 1. 2.]

        """
        # exit if no filename is given
        if filename is None:
            return
        # Save data
        value: Any
        with h5py.File(filename, "w") as file:
            grp = file.create_group("self")
            for key in vars(self):
                if key == "_subclasses":
                    # TODO: update to always write this field first
                    value = [x.encode("utf-8") for x in getattr(self, key)]
                    grp.create_dataset(key, data=value)
                elif key in self._subclasses:
                    # handle substructures
                    sub = getattr(self, key)
                    inner_grp = grp.create_group(key)
                    for subkey in vars(sub):
                        value = getattr(sub, subkey)
                        if value is not None:
                            if subkey == "chan":
                                value = [x.encode("utf-8") for x in value]
                            elif subkey == "time" and is_datetime(value):
                                value = value.copy().astype(np.int64)
                            inner_grp.create_dataset(subkey, data=value)
                else:
                    # normal values
                    value = getattr(self, key)
                    if value is not None:
                        # special case to handle lists of strings
                        if key == "chan":
                            value = [x.encode("utf-8") for x in value]
                        elif key == "time" and is_datetime(value):
                            value = value.copy().astype(np.int64)
                        grp.create_dataset(key, data=value)

    @classmethod
    def load(cls, filename: Path | None = None, subclasses: _Sets = frozenset({"innov"})) -> Kf:
        r"""
        Load the object from disk.

        Parameters
        ----------
        filename : class pathlib.Path
            Name of the file to load
        subclasses : set of str, optional
            Names of the fields that are data structures with their own fields, default is just "innov"

        Returns
        -------
        class Kf
            Data from the file

        Raises
        ------
        ValueError
            If no filename is given

        Examples
        --------
        >>> from dstauffman.aerospace import Kf
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> kf = Kf(name="KF", num_points=3, num_states=6)
        >>> kf.time[:] = [0.0, 1.0, 2.0]
        >>> with TemporaryDirectory() as folder:
        ...     filename = Path(folder) / "kf.hdf5"
        ...     kf.save(filename)
        ...     kf2 = Kf.load(filename)
        >>> print(kf2.time)
        [0. 1. 2.]

        """
        if filename is None:
            raise ValueError("No file specified to load.")
        # Load data
        out = cls()  # TODO: dynamically determine subclass field names and pv option?
        with h5py.File(filename, "r") as file:
            for grp in file.values():  # pylint: disable=too-many-nested-blocks
                for field in grp:
                    if field in subclasses:
                        inner_grp = grp[field]
                        for subfield in inner_grp:
                            value = inner_grp[subfield][()]
                            if subfield == "chan":
                                value = [x.decode("utf-8") for x in value]
                            elif subfield == "time":
                                if value.dtype == np.int64:
                                    value = value.view(NP_DATETIME_FORM)
                            elif isinstance(value, bytes):
                                value = value.decode("utf-8")
                            setattr(getattr(out, field), subfield, value)
                    else:
                        value = grp[field][()]
                        if field == "_subclasses":
                            value = frozenset(x.decode("utf-8") for x in value)
                        elif field == "chan":
                            value = [x.decode("utf-8") for x in value]
                        elif field == "time":
                            if value.dtype == np.int64:
                                value = value.view(NP_DATETIME_FORM)
                        elif isinstance(value, bytes):
                            value = value.decode("utf-8")
                        setattr(out, field, value)
        return out

    def combine(self, kf2: Kf, /, *, inplace: bool = False) -> Kf:
        r"""
        Combines two Kf structures together.

        Parameters
        ----------
        kf2 : class Kf
            Data to add to the end of this instance
        inplace : bool, optional, default is False
            Whether to modify this instance instead of a copy

        Returns
        -------
        class Kf
            Combined data

        Notes
        -----
        #.  If either instance has no time, then the other is returned.

        Examples
        --------
        >>> from dstauffman.aerospace import Kf
        >>> import numpy as np
        >>> kf1 = Kf(name="KF", num_points=3, num_states=6)
        >>> kf1.time[:] = [0.0, 1.0, 2.0]
        >>> kf2 = Kf(name="KF", num_points=2, num_states=6)
        >>> kf2.time[:] = [3.0, 4.0]
        >>> kf = kf1.combine(kf2)
        >>> print(kf.time)
        [0. 1. 2. 3. 4.]
        >>> print(kf.state.shape)
        (6, 5)

        """
        # allow an empty structure to be passed through
        if self.time is None:
            if inplace:
                for key, value in vars(kf2).items():
                    setattr(self, key, value)
            return kf2  # TODO: make a copy?
        # concatenate fields
        kf = self if inplace else copy.deepcopy(self)
        if kf2.time is None:
            return kf
        assert kf.time is not None
        assert kf2.time is not None
        kf.time = np.hstack((self.time, kf2.time))  # type: ignore[assignment]
        kf.istate = self.istate.copy() if self.istate is not None else None
        kf.active = self.active.copy() if self.active is not None else None  # TODO: assert that they are the same?
        for field in frozenset({"att", "pos", "vel", "state", "covar"}):
            if (x := getattr(self, field)) is not None and (y := getattr(kf2, field)) is not None:
                setattr(kf, field, np.hstack((x, y)))  # works for 1D (single state) and 2D data
        for sub in self._subclasses:
            setattr(kf, sub, getattr(self, sub).combine(getattr(kf2, sub), inplace=inplace))
        return kf

    @overload
    def chop(
        self, ti: _Time = ..., tf: _Time = ..., *, include_last: bool = ..., inplace: bool = ..., return_ends: Literal[True]
    ) -> tuple[Kf, Kf, Kf]: ...
    @overload
    def chop(
        self,
        ti: _Time = ...,
        tf: _Time = ...,
        *,
        include_last: bool = ...,
        inplace: bool = ...,
        return_ends: Literal[False] = ...,
    ) -> Kf: ...
    def chop(
        self,
        ti: _Time | None = None,
        tf: _Time | None = None,
        *,
        include_last: bool = True,
        inplace: bool = False,
        return_ends: bool = False,
    ) -> Kf | tuple[Kf, Kf, Kf]:
        r"""
        Chops the Kf structure to the given time bounds.

        Parameters
        ----------
        ti : float or numpy.datetime64, optional
            Initial time to keep, inclusive, default is to start from the beginning
        tf : float or numpy.datetime64, optional
            Final time to keep, default is to go to the end
        include_last : bool, optional, default is True
            Whether to include the point at the final time, otherwise it is part of the data after the final time
        inplace : bool, optional, default is False
            Whether to modify this instance instead of a copy
        return_ends : bool, optional, default is False
            Whether to also return the data from before and after the time bounds

        Returns
        -------
        left : class Kf
            Data from before the initial time, only returned if return_ends is True
        out : class Kf
            Data within the time bounds
        right : class Kf
            Data from after the final time, only returned if return_ends is True

        Examples
        --------
        >>> from dstauffman.aerospace import Kf
        >>> import numpy as np
        >>> kf = Kf(name="KF", num_points=6, num_states=6, num_innovs=6, num_axes=2)
        >>> kf.time[:] = np.arange(6.0)
        >>> kf.innov.time[:] = np.arange(6.0) + 0.5
        >>> out = kf.chop(ti=1.0, tf=3.0)
        >>> print(out.time)
        [1. 2. 3.]
        >>> print(out.innov.time)
        [1.5 2.5]

        """
        exclude = frozenset({"name", "chan", "active", "istate"} | self._subclasses)
        out = _chop_wrapper(
            self,
            exclude=exclude,
            ti=ti,
            tf=tf,
            include_last=include_last,
            inplace=inplace,
            return_ends=return_ends,
            subclasses=self._subclasses,
        )  # type: ignore[call-overload]
        return out  # type: ignore[no-any-return]


# %% Classes - KfRecord
class KfRecord(Frozen):
    r"""
    Full records of the Kalman Filter for use in a backwards information smoother.

    Attributes
    ----------
    time : (n_time, ) ndarray
        time points for all subfields
    stm : (n_active, n_active, n_time) ndarray
        State transition matrix data
    P : (n_active, n_active, n_time) ndarray
        Filter error covariance matrix
    H : (n_meas, n_state, n_time) ndarray
        Measurement distribution matrix
    Pz : (n_meas, n_meas, n_time) ndarray
        Innovation covariance matrix
    K : (n_active, n_meas, n_time) ndarray
        Kalman gain matrix
    z : (n_meas, n_time) ndarray
        innovation vector

    Examples
    --------
    >>> from dstauffman.aerospace import KfRecord
    >>> kf_record = KfRecord()

    """

    def __init__(
        self, num_points: int = 0, *, num_states: int = 0, num_active: int = 0, num_axes: int = 0, time_dtype: DTypeLike = float
    ) -> None:
        self.time: _N | _D | None
        self.P: _N | None
        self.stm: _N | None
        self.H: _N | None
        self.Pz: _N | None
        self.K: _N | None
        self.z: _N | None
        # fmt: off
        if num_points > 0:
            self.time = np.empty(num_points, dtype=time_dtype)
            self.P    = np.empty((num_active, num_active, num_points), order="F")
            self.stm  = np.empty((num_active, num_active, num_points), order="F")
            self.H    = np.empty((num_axes, num_states, num_points), order="F")
            self.Pz   = np.empty((num_axes, num_axes, num_points), order="F")
            self.K    = np.empty((num_active, num_axes, num_points), order="F")
            self.z    = np.empty((num_axes, num_points), order="F")
        else:
            self.time = None
            self.P    = None
            self.stm  = None
            self.H    = None
            self.Pz   = None
            self.K    = None
            self.z    = None
        # fmt: on

    def keep_subset(self, ix_keep: _I | _B) -> None:
        r"""
        Keeps only the specified indices (likely only accepted measurements), modifying the instance in place.

        Parameters
        ----------
        ix_keep : (M, ) ndarray of int, or (n_time, ) ndarray of bool
            Indices, or mask, of the points to keep

        Examples
        --------
        >>> from dstauffman.aerospace import KfRecord
        >>> import numpy as np
        >>> record = KfRecord(num_points=6, num_states=6, num_active=6, num_axes=2)
        >>> record.time[:] = np.arange(6.0)
        >>> record.keep_subset(np.array([0, 2, 5]))
        >>> print(record.time)
        [0. 2. 5.]

        """
        # fmt: off
        self.time = self.time[ix_keep].copy() if self.time is not None else None
        self.P    = self.P[:, :, ix_keep].copy() if self.P is not None else None
        self.stm  = self.stm[:, :, ix_keep].copy() if self.stm is not None else None
        self.H    = self.H[:, :, ix_keep].copy() if self.H is not None else None
        self.Pz   = self.Pz[:, :, ix_keep].copy() if self.Pz is not None else None
        self.K    = self.K[:, :, ix_keep].copy() if self.K is not None else None
        self.z    = self.z[:, ix_keep].copy() if self.z is not None else None
        # fmt: on

    def save(self, filename: Path | None = None) -> None:
        r"""
        Save the object to disk.

        Parameters
        ----------
        filename : class pathlib.Path, optional
            Name of the file to save, if not given, then nothing is saved

        Examples
        --------
        >>> from dstauffman.aerospace import KfRecord
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> record = KfRecord(num_points=3, num_states=6, num_active=6, num_axes=2)
        >>> record.time[:] = [0.0, 1.0, 2.0]
        >>> with TemporaryDirectory() as folder:
        ...     filename = Path(folder) / "record.hdf5"
        ...     record.save(filename)
        ...     record2 = KfRecord.load(filename)
        >>> print(record2.time)
        [0. 1. 2.]

        """
        orig_time = self.time
        if orig_time is not None and is_datetime(orig_time):
            self.time = orig_time.view(np.int64)  # type: ignore[assignment]
        try:
            save_method(self, filename=filename)
        finally:
            self.time = orig_time

    @classmethod
    def load(cls, filename: Path | None = None) -> KfRecord:
        r"""
        Load the object from disk.

        Parameters
        ----------
        filename : class pathlib.Path
            Name of the file to load

        Returns
        -------
        class KfRecord
            Data from the file

        Raises
        ------
        ValueError
            If no filename is given

        Examples
        --------
        >>> from dstauffman.aerospace import KfRecord
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> record = KfRecord(num_points=3, num_states=6, num_active=6, num_axes=2)
        >>> record.time[:] = [0.0, 1.0, 2.0]
        >>> with TemporaryDirectory() as folder:
        ...     filename = Path(folder) / "record.hdf5"
        ...     record.save(filename)
        ...     record2 = KfRecord.load(filename)
        >>> print(record2.time)
        [0. 1. 2.]

        """
        out: KfRecord = load_method(cls, filename=filename)
        if out.time is not None and out.time.dtype == np.int64:
            out.time = out.time.view(NP_DATETIME_FORM)
        return out

    def combine(self, kfrecord2: KfRecord, /, *, inplace: bool = False) -> KfRecord:
        r"""
        Combines two KfRecord structures together.

        Parameters
        ----------
        kfrecord2 : class KfRecord
            Data to add to the end of this instance
        inplace : bool, optional, default is False
            Whether to modify this instance instead of a copy

        Returns
        -------
        class KfRecord
            Combined data

        Notes
        -----
        #.  If either instance has no time, then the other is returned.

        Examples
        --------
        >>> from dstauffman.aerospace import KfRecord
        >>> record1 = KfRecord(num_points=3, num_states=6, num_active=6, num_axes=2)
        >>> record1.time[:] = [0.0, 1.0, 2.0]
        >>> record2 = KfRecord(num_points=2, num_states=6, num_active=6, num_axes=2)
        >>> record2.time[:] = [3.0, 4.0]
        >>> record = record1.combine(record2)
        >>> print(record.time)
        [0. 1. 2. 3. 4.]
        >>> print(record.P.shape)
        (6, 6, 5)

        """
        # allow an empty structure to be passed through
        if self.time is None:
            if inplace:
                for key, value in vars(kfrecord2).items():
                    setattr(self, key, value)
            return kfrecord2  # TODO: make a copy?
        # concatenate fields
        kfrecord = self if inplace else copy.deepcopy(self)
        if kfrecord2.time is None:
            return kfrecord
        assert kfrecord.time is not None
        assert kfrecord2.time is not None
        kfrecord.time = np.hstack((self.time, kfrecord2.time))  # type: ignore[assignment]
        for field in frozenset({"P", "stm", "H", "Pz", "K", "z"}):
            if (x := getattr(self, field)) is not None and (y := getattr(kfrecord2, field)) is not None:
                setattr(kfrecord, field, np.concatenate((x, y), axis=x.ndim - 1))
        return kfrecord

    @overload
    def chop(
        self, ti: _Time = ..., tf: _Time = ..., *, include_last: bool = ..., inplace: bool = ..., return_ends: Literal[True]
    ) -> tuple[KfRecord, KfRecord, KfRecord]: ...
    @overload
    def chop(
        self,
        ti: _Time = ...,
        tf: _Time = ...,
        *,
        include_last: bool = ...,
        inplace: bool = ...,
        return_ends: Literal[False] = ...,
    ) -> KfRecord: ...
    def chop(
        self,
        ti: _Time | None = None,
        tf: _Time | None = None,
        *,
        include_last: bool = True,
        inplace: bool = False,
        return_ends: bool = False,
    ) -> KfRecord | tuple[KfRecord, KfRecord, KfRecord]:
        r"""
        Chops the KfRecord structure to the given time bounds.

        Parameters
        ----------
        ti : float or numpy.datetime64, optional
            Initial time to keep, inclusive, default is to start from the beginning
        tf : float or numpy.datetime64, optional
            Final time to keep, default is to go to the end
        include_last : bool, optional, default is True
            Whether to include the point at the final time, otherwise it is part of the data after the final time
        inplace : bool, optional, default is False
            Whether to modify this instance instead of a copy
        return_ends : bool, optional, default is False
            Whether to also return the data from before and after the time bounds

        Returns
        -------
        left : class KfRecord
            Data from before the initial time, only returned if return_ends is True
        out : class KfRecord
            Data within the time bounds
        right : class KfRecord
            Data from after the final time, only returned if return_ends is True

        Examples
        --------
        >>> from dstauffman.aerospace import KfRecord
        >>> import numpy as np
        >>> record = KfRecord(num_points=6, num_states=6, num_active=6, num_axes=2)
        >>> record.time[:] = np.arange(6.0)
        >>> out = record.chop(ti=1.0, tf=3.0)
        >>> print(out.time)
        [1. 2. 3.]
        >>> print(out.P.shape)
        (6, 6, 3)

        """
        exclude: frozenset[str] = frozenset({})
        out = _chop_wrapper(
            self, exclude=exclude, ti=ti, tf=tf, include_last=include_last, inplace=inplace, return_ends=return_ends
        )  # type: ignore[call-overload]
        return out  # type: ignore[no-any-return]


# %% Unit Test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_aerospace_classes", exit=False)
    doctest.testmod(verbose=False)
