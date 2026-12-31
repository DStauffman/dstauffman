r"""
Defines useful plotting utilities.

Notes
-----
#.  Written by David C. Stauffer in March 2015.

"""  # pylint: disable=too-many-lines

# %% Imports
from __future__ import annotations

import datetime as dt
import doctest
import logging
from typing import Any, Literal, NotRequired, overload, TYPE_CHECKING, TypedDict, Unpack
import unittest
import warnings

from slog import is_dunder, LogLevel

from dstauffman import (
    convert_date,
    convert_time_units,
    find_in_range,
    Frozen,
    get_unit_conversion,
    HAVE_MPL,
    HAVE_NUMPY,
    histcounts,
    is_datetime,
)
from dstauffman.plotting.generic import make_bar_plot, make_difference_plot, make_time_plot
from dstauffman.plotting.support import (
    ColorMap,
    ExtraPlotter,
    figmenu,
    get_classification,
    ignore_plot_data,
    is_notebook,
    plot_classification,
    plot_second_yunits,
    storefig,
    titleprefix,
)

if HAVE_MPL:
    from matplotlib import colors, transforms
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt
if HAVE_NUMPY:
    import numpy as np

    inf = np.inf
    isfinite = np.isfinite
else:
    from math import inf, isfinite  # type: ignore[assignment]

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from dstauffman.aerospace import Kf, KfInnov

    _D = NDArray[np.datetime64]
    _I = NDArray[np.int_]
    _N = NDArray[np.floating]
    _M = NDArray[np.floating]  # 2D
    _CM = str | colors.Colormap | colors.ListedColormap | ColorMap
    _Data = int | float | np.floating | _I | _N | _M | list[_I] | list[_N] | list[_I | _N] | tuple[_I, ...] | tuple[_N, ...] | tuple[_I | _N, ...]  # fmt: skip
    _Time = int | float | np.floating | dt.datetime | dt.date | np.datetime64 | None
    _Times = int | float | np.floating | dt.datetime | np.datetime64 | _D | _I | _N | list[_N] | list[_D] | tuple[_N, ...] | tuple[_D, ...]  # fmt: skip
    _DeltaTime = int | float | np.floating | np.timedelta64
    _Figs = list[Figure]
    _Gnds = Kf | KfInnov | None

    class _OptsKwargs(TypedDict):
        case_name: NotRequired[str]
        date_zero: NotRequired[dt.datetime | None]
        save_plot: NotRequired[bool]
        save_path: NotRequired[Path | None]
        show_plot: NotRequired[bool]
        show_link: NotRequired[bool]
        plot_type: NotRequired[str]
        show_warn: NotRequired[bool]
        sub_plots: NotRequired[bool]
        sing_line: NotRequired[bool]
        disp_xmin: NotRequired[_Time]
        disp_xmax: NotRequired[_Time]
        rms_xmin: NotRequired[_Time]
        rms_xmax: NotRequired[_Time]
        show_rms: NotRequired[bool]
        use_mean: NotRequired[bool]
        lab_vert: NotRequired[bool]
        show_zero: NotRequired[bool]
        quat_comp: NotRequired[bool]
        show_xtra: NotRequired[bool]
        time_base: NotRequired[str]
        time_unit: NotRequired[str]
        colormap: NotRequired[_CM | None]
        leg_spot: NotRequired[str]
        classify: NotRequired[str]
        names: NotRequired[list[str]]

    class _TimeKwargs(TypedDict):
        name: NotRequired[str]
        case_name: NotRequired[str]
        save_plot: NotRequired[bool]
        save_path: NotRequired[Path | None]
        elements: NotRequired[list[str] | tuple[str, ...] | None]
        units: NotRequired[str]
        time_units: NotRequired[str]
        start_date: NotRequired[str]
        rms_xmin: NotRequired[_Time]
        rms_xmax: NotRequired[_Time]
        disp_xmin: NotRequired[_Time]
        disp_xmax: NotRequired[_Time]
        single_lines: NotRequired[bool]
        colormap: NotRequired[_CM | None]
        use_mean: NotRequired[bool]
        plot_zero: NotRequired[bool]
        show_rms: NotRequired[bool]
        legend_loc: NotRequired[str]
        second_units: NotRequired[str | int | float | tuple[str, float] | None]
        leg_scale: NotRequired[str | int | float | tuple[str, float] | None]
        ylabel: NotRequired[str | list[str] | None]
        ylims: NotRequired[tuple[int, int] | tuple[float, float] | None]
        data_as_rows: NotRequired[bool]
        extra_plotter: NotRequired[ExtraPlotter | None]
        use_zoh: NotRequired[bool]
        label_vert_lines: NotRequired[bool]
        use_datashader: NotRequired[bool]
        fig_ax: NotRequired[tuple[tuple[Figure, Axes], ...] | None]
        plot_type: NotRequired[str]
        classify: NotRequired[str]

    class _DiffKwargs(TypedDict):
        name_one: NotRequired[str]
        name_two: NotRequired[str]
        elements: NotRequired[list[str] | tuple[str, ...] | None]
        units: NotRequired[str]
        save_plot: NotRequired[bool]
        save_path: NotRequired[Path | None]
        time_units: NotRequired[str]
        start_date: NotRequired[str]
        rms_xmin: NotRequired[_Time]
        rms_xmax: NotRequired[_Time]
        disp_xmin: NotRequired[_Time]
        disp_xmax: NotRequired[_Time]
        make_subplots: NotRequired[bool]
        single_lines: NotRequired[bool | tuple[bool, bool]]
        colormap: NotRequired[_CM | None]
        use_mean: NotRequired[bool]
        label_vert_lines: NotRequired[bool]
        plot_zero: NotRequired[bool]
        show_rms: NotRequired[bool]
        legend_loc: NotRequired[str]
        second_units: NotRequired[str | int | float | tuple[str, float] | None]
        show_extra: NotRequired[bool]
        leg_scale: NotRequired[str | int | float | tuple[str, float] | None]
        data_as_rows: NotRequired[bool]
        tolerance: NotRequired[_DeltaTime]
        use_zoh: NotRequired[bool]
        extra_plotter: NotRequired[ExtraPlotter | None]
        use_datashader: NotRequired[bool]
        fig_ax: NotRequired[tuple[tuple[Figure, Axes], ...] | None]
        classify: NotRequired[str]

    class _BarKwargs(TypedDict):
        name: NotRequired[str]
        save_plot: NotRequired[bool]
        save_path: NotRequired[Path | None]
        elements: NotRequired[list[str] | tuple[str, ...] | None]
        units: NotRequired[str]
        time_units: NotRequired[str]
        start_date: NotRequired[str]
        rms_xmin: NotRequired[_Time]
        rms_xmax: NotRequired[_Time]
        disp_xmin: NotRequired[_Time]
        disp_xmax: NotRequired[_Time]
        colormap: NotRequired[_CM | None]
        use_mean: NotRequired[bool]
        plot_zero: NotRequired[bool]
        show_rms: NotRequired[bool]
        legend_loc: NotRequired[str]
        second_units: NotRequired[str | int | float | tuple[str, float] | None]
        ylabel: NotRequired[str | list[str] | None]
        data_as_rows: NotRequired[bool]
        extra_plotter: NotRequired[ExtraPlotter | None]
        use_zoh: NotRequired[bool]
        label_vert_lines: NotRequired[bool]
        fig_ax: NotRequired[tuple[Figure, Axes] | None]
        classify: NotRequired[str]

    class _HistKwargs(TypedDict):
        legend_loc: NotRequired[str]

    class _NameKwargs(TypedDict):
        name_one: NotRequired[str]
        name_two: NotRequired[str]


# %% Globals
logger = logging.getLogger(__name__)

_Plotter: bool = True


# %% Classes - Opts
class Opts(Frozen):
    r"""
    Optional plotting configurations.

    Parameters
    ----------
    *args : class Opts, optional
        Existing options to copy the values from
    **kwargs : dict
        Names and values of any options to change from their defaults

    Raises
    ------
    ValueError
        If any option doesn't exist
    TypeError
        If any positional argument is not an instance of Opts

    Notes
    -----
    #.  See `Opts.__init__` for a description of all the options.

    Examples
    --------
    >>> from dstauffman.plotting import Opts
    >>> opts = Opts(case_name="Baseline", save_plot=True)
    >>> opts.show_rms = False
    >>> opts.pprint_non_defaults()
    Opts
     case_name = Baseline
     save_plot = True
     show_rms  = False

    Make a copy that also changes one of the options
    >>> opts2 = Opts(opts, case_name="Trial 1")
    >>> print(opts2.case_name)
    Trial 1

    """

    def __init__(self, *args: Opts | None, **kwargs: Unpack[_OptsKwargs]) -> None:
        r"""
        Default configuration for plots.

        .case_name : str
            Name of the case to be plotted
        .date_zero : datetime
            Date of t = 0 time [year month day hour minute second]
        .save_plot : bool
            Flag for whether to save the plots
        .save_path : str
            Location for the plots to be saved
        .show_plot : bool
            Flag to show the plots or only save to disk
        .show_link : bool
            Flag to show a link to the folder where the plots were saved
        .plot_type : str
            Type of plot to save to disk, from {"png", "jpg", "fig", "emf"}
        .show_warn : bool
            Whether to show warning if saving by title instead of window (i.e. no display is found)
        .sub_plots : bool
            Flag specifying whether to plot as subplots or separate figures
        .sing_line : bool
            Flag specifying whether to plot only one line per axes, using subplots as necessary
        .disp_xmin : float
            Minimum time to display on plot [sec]
        .disp_xmax : float
            Maximum time to display on plot [sec]
        .rms_xmin  : float
            Minimum time from which to begin RMS calculations [sec]
        .rms_xmax  : float
            Maximum time from which to end RMS calculations [sec]
        .show_rms  : bool
            Flag for whether to show the RMS in the legend
        .use_mean  : bool
            Flag for using mean instead of RMS for legend calculations
        .lab_vert  : bool
            Flag for labeling the vertical lines in the legend when showing the RMS
        .show_zero : bool
            Flag for whether to show Y=0 on the plot axis
        .quat_comp : bool
            Flag to plot quaternion component differences or just the angle
        .show_xtra : bool
            Flag to show extra points in one vector or the other when plotting differences
        .time_base : str
            Base units of time, typically from {"sec", "months"}
        .time_unit : str
            Time unit for the x axis, from {"", "sec", "min", "hr", "day", "month", "year"}
        .colormap  : str
            Name of the colormap to use
        .leg_spot  : str
            Location to place the legend, from {"best", "upper right", "upper left",
            "lower left", "lower right", "right", "center left", "center right", "lower center",
            "upper center", "center" or tuple of position}
        .classify  : str
            Classification level to put on plots
        .names     : list of str
            Names of the data structures to be plotted
        """
        # fmt: off
        self.case_name: str   = ""
        self.date_zero: dt.datetime | None = None
        self.save_plot: bool  = False
        self.save_path: Path | None = None
        self.show_plot: bool  = True
        self.show_link: bool  = False
        self.plot_type: str   = "png"
        self.show_warn: bool  = not is_notebook()
        self.sub_plots: bool  = True
        self.sing_line: bool  = False
        self.disp_xmin: _Time = -inf
        self.disp_xmax: _Time =  inf
        self.rms_xmin: _Time  = -inf
        self.rms_xmax: _Time  =  inf
        self.show_rms: bool   = True
        self.use_mean: bool   = False
        self.lab_vert: bool   = True
        self.show_zero: bool  = False
        self.quat_comp: bool  = True
        self.show_xtra: bool  = True
        self.time_base: str   = "sec"
        self.time_unit: str   = "sec"
        self.colormap: _CM | None = None
        self.leg_spot: str    = "best"
        self.classify: str    = ""
        self.names: list[str] = []
        # fmt: on
        for arg in args:
            if arg is None:
                continue
            if isinstance(arg, self.__class__):
                for key, value in vars(arg).items():
                    if hasattr(self, key):
                        setattr(self, key, value)
                    else:
                        raise ValueError(f'Unexpected option of "{key}" passed to Opts initializer."')
            else:
                raise TypeError("Unexpected input argument receieved.")
        use_datetime = False
        for key, value in kwargs.items():
            if key == "use_datetime":
                use_datetime = value  # type: ignore[assignment]
            elif hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f'Unexpected option of "{key}" passed to Opts initializer."')
        if use_datetime:
            self.convert_dates("datetime")

    def __copy__(self) -> Opts:
        r"""Allows a new copy to be generated with data from the original."""
        new = type(self)(self)
        return new

    def get_names(self, ix: int) -> str:
        r"""
        Get the specified name from the list, or an empty string if there isn't one.

        Parameters
        ----------
        ix : int
            Index into the list of names

        Returns
        -------
        name : str
            Name at the given index

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> opts = Opts(names=["Truth", "Estimate"])
        >>> print(opts.get_names(1))
        Estimate

        """
        name = self.names[ix] if hasattr(self, "names") and len(self.names) >= ix + 1 else ""
        return name

    def get_name_one_and_two(self, kwargs: _NameKwargs, *, kf1: _Gnds = None, kf2: _Gnds = None) -> tuple[str, str]:
        r"""
        Get the first and second names from kwargs, or class names, or this opts structure.

        Parameters
        ----------
        kwargs : dict
            Keyword arguments to look for "name_one" and "name_two" in, which are removed if found
        kf1 : class Kf or KfInnov, optional
            First data structure, whose name is used if it's not in kwargs
        kf2 : class Kf or KfInnov, optional
            Second data structure, whose name is used if it's not in kwargs

        Returns
        -------
        name_one : str
            First name
        name_two : str
            Second name

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> opts = Opts(names=["Truth", "Estimate"])
        >>> kwargs = {"name_two": "Override"}
        >>> print(opts.get_name_one_and_two(kwargs))
        ('Truth', 'Override')

        """
        name_one = kwargs.pop("name_one", kf1.name if kf1 is not None and bool(kf1.name) else self.get_names(0))
        name_two = kwargs.pop("name_two", kf2.name if kf2 is not None and bool(kf2.name) else self.get_names(1))
        return (name_one, name_two)

    def get_date_zero_str(self, date: dt.datetime | list[int] | None = None) -> str:
        r"""
        Gets a string representation of date_zero, typically used to print on an X axis.

        Parameters
        ----------
        date : datetime.datetime or list of int, optional
            Date to use instead of date_zero, where a list has the year, month, day, etc.

        Returns
        -------
        start_date : str
            String representing the date of time zero.

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> import datetime as dt
        >>> opts = Opts()
        >>> opts.date_zero = dt.datetime(2019, 4, 1, 18, 0, 0)
        >>> print(opts.get_date_zero_str())
          t(0) = 01-Apr-2019 18:00:00 Z

        """
        TIMESTR_FORMAT = "%d-%b-%Y %H:%M:%S"  # noqa: N806
        if date is None:
            if self.date_zero is None:
                start_date: str = ""
            else:
                start_date = "  t(0) = " + self.date_zero.strftime(TIMESTR_FORMAT) + " Z"
        elif isinstance(date, dt.datetime):
            start_date = "  t(0) = " + date.strftime(TIMESTR_FORMAT) + " Z"
        else:
            temp_date = dt.datetime(*date)  # type: ignore[arg-type]
            start_date = "  t(0) = " + temp_date.strftime(TIMESTR_FORMAT) + " Z"
        return start_date

    def get_time_limits(self) -> tuple[_Time, _Time, _Time, _Time]:
        r"""
        Returns the display and RMS limits in the current time units.

        Returns
        -------
        disp_xmin : float or datetime
            Minimum time to display on plot
        disp_xmax : float or datetime
            Maximum time to display on plot
        rms_xmin : float or datetime
            Minimum time from which to begin RMS calculations
        rms_xmax : float or datetime
            Maximum time from which to end RMS calculations

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> opts = Opts(disp_xmin=0.0, disp_xmax=7200.0, time_base="sec", time_unit="hr")
        >>> disp_xmin, disp_xmax, rms_xmin, rms_xmax = opts.get_time_limits()
        >>> print(disp_xmax)
        2.0

        """

        def _convert(value: _Time) -> _Time:
            if value is not None and isfinite(value):  # type: ignore[arg-type]
                return convert_time_units(value, self.time_base, self.time_unit)  # type: ignore[arg-type]
            return value

        if self.time_base == "datetime":
            return (self.disp_xmin, self.disp_xmax, self.rms_xmin, self.rms_xmax)

        disp_xmin = _convert(self.disp_xmin)
        disp_xmax = _convert(self.disp_xmax)
        rms_xmin  = _convert(self.rms_xmin)  # fmt: skip
        rms_xmax  = _convert(self.rms_xmax)  # fmt: skip
        return (disp_xmin, disp_xmax, rms_xmin, rms_xmax)

    def convert_dates(self, form: str, old_form: str = "sec", numpy_form: str = "datetime64[ns]") -> Opts:
        r"""
        Converts the display and RMS limits between numeric and date representations, modifying the instance in place.

        Parameters
        ----------
        form : str, from {"datetime", "numpy", "sec"}
            Desired form for the limits
        old_form : str, optional, default is "sec"
            Current form of the limits
        numpy_form : str, optional, default is "datetime64[ns]"
            Type to use for numpy dates

        Returns
        -------
        class Opts
            This same instance

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> import datetime as dt
        >>> opts = Opts(date_zero=dt.datetime(2026, 1, 1), disp_xmin=0.0, disp_xmax=3600.0)
        >>> _ = opts.convert_dates("datetime")
        >>> print(opts.disp_xmax)
        2026-01-01 01:00:00

        """
        assert form in {"datetime", "numpy", "sec"}, f'Unexpected form of "{form}".'
        self.time_base = form
        self.time_unit = form
        self.disp_xmin = convert_date(  # type: ignore[assignment]
            self.disp_xmin, form=form, date_zero=self.date_zero, old_form=old_form, numpy_form=numpy_form
        )
        self.disp_xmax = convert_date(  # type: ignore[assignment]
            self.disp_xmax, form=form, date_zero=self.date_zero, old_form=old_form, numpy_form=numpy_form
        )
        self.rms_xmin = convert_date(  # type: ignore[assignment]
            self.rms_xmin, form=form, date_zero=self.date_zero, old_form=old_form, numpy_form=numpy_form
        )
        self.rms_xmax = convert_date(  # type: ignore[assignment]
            self.rms_xmax, form=form, date_zero=self.date_zero, old_form=old_form, numpy_form=numpy_form
        )
        return self

    def match_date_form(self, *times: Any) -> Opts:
        r"""
        Converts the time units and limits to match the form of the given times, modifying the instance in place.

        If any of the times are dates, then everything is converted to numpy dates, otherwise any dates are converted to numbers.

        Parameters
        ----------
        *times : array_like or list of array_like or None
            Time vectors that will be plotted

        Returns
        -------
        class Opts
            This same instance

        Raises
        ------
        ValueError
            If date_zero is needed to convert a limit, but is not set

        Notes
        -----
        #.  Each limit is converted based on its own type, so they can be any mix of numbers, datetimes and numpy dates. Limits
            that are not set are left alone.
        #.  Use `convert_dates` instead to convert to a specific form.

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> import datetime as dt
        >>> import numpy as np
        >>> opts = Opts(date_zero=dt.datetime(2026, 1, 1), rms_xmin=60.0)
        >>> time = np.datetime64("2026-01-01", "ns") + np.arange(0, 300, 10).astype("timedelta64[s]")
        >>> _ = opts.match_date_form(time)
        >>> print(opts.time_base)
        numpy

        >>> print(opts.rms_xmin)
        2026-01-01T00:01:00.000000000

        """
        date_forms = {"datetime", "numpy"}
        is_date = any(is_datetime(x) for time in times for x in (time if isinstance(time, (list, tuple)) else (time,)))
        # units for any numeric limits
        num_form = "sec" if self.time_base in date_forms else self.time_base
        new_form = "numpy" if is_date else num_form
        # Note: check each limit individually, as they may already be dates even when the time units are not
        for field, default in (("disp_xmin", -inf), ("disp_xmax", inf), ("rms_xmin", -inf), ("rms_xmax", inf)):
            value = getattr(self, field)
            if is_datetime(value) and not isinstance(value, dt.datetime):
                if np.isnat(value):
                    setattr(self, field, default)
                    continue
                old_form = "numpy"
            elif isinstance(value, (dt.datetime, dt.date)):
                old_form = "datetime"
            elif value is not None and isfinite(value):
                old_form = num_form
            else:
                continue
            if old_form != new_form:
                setattr(self, field, convert_date(value, form=new_form, date_zero=self.date_zero, old_form=old_form))
        # update the units
        if is_date:
            self.time_base = self.time_unit = "numpy"
        else:
            self.time_base = num_form
            if self.time_unit in date_forms:
                self.time_unit = num_form
        return self

    def pprint_non_defaults(self, return_text: bool = False, **kwargs: Any) -> str | None:
        r"""
        Displays only the non-default values within the structure.

        Parameters
        ----------
        return_text : bool, optional, default is False
            Whether to return the text
        **kwargs : dict
            Additional arguments to pass to `pprint_dict`, such as {"name", "indent", "align", "disp", "exclude"}

        Returns
        -------
        str
            Text that was displayed, only returned if return_text is True

        Examples
        --------
        >>> from dstauffman.plotting import Opts
        >>> opts = Opts(case_name="Baseline", save_plot=True)
        >>> opts.pprint_non_defaults()
        Opts
         case_name = Baseline
         save_plot = True

        """
        # create default for comparison
        nom = self.__class__()
        # initialize a structure to hold the non-defaults
        exclude: set[str] = kwargs.pop("exclude", set())
        # loop through the fields
        for key, value in vars(nom).items():
            if key in exclude:
                continue
            if is_dunder(key):
                continue
            # compare field values
            if hasattr(self, key) and getattr(self, key) == value:
                exclude.add(key)
        # display the resulting structure using built-in matlab options
        return self.pprint(exclude=exclude, return_text=return_text, **kwargs)  # type: ignore[call-overload, no-any-return]


# %% Functions - suppress_plots
def suppress_plots() -> None:
    r"""
    Function that allows you to globally suppress the display of any plots generated by the library.

    Notes
    -----
    #.  Modified from a class to a function based version by David C. Stauffer in November 2020.

    Examples
    --------
    >>> from dstauffman.plotting import suppress_plots
    >>> suppress_plots()

    """
    global _Plotter  # pylint: disable=global-statement  # noqa: PLW0603
    _Plotter = False
    if HAVE_MPL:
        plt.ioff()


# %% Functions - unsuppress_plots
def unsuppress_plots() -> None:
    r"""
    Function that allows you to globally un-suppress the display of any plots so they will be shown again.

    Notes
    -----
    #.  Modified from a class to a function based version by David C. Stauffer in November 2020.

    Examples
    --------
    >>> from dstauffman.plotting import unsuppress_plots
    >>> unsuppress_plots()

    """
    global _Plotter  # pylint: disable=global-statement  # noqa: PLW0603
    _Plotter = True


# %% Functions - plot_time_history
def plot_time_history(
    description: str,
    time: _Times | None,
    data: _Data | None,
    *,
    opts: Opts | None = None,
    ignore_empties: bool = False,
    skip_setup_plots: bool = False,
    **kwargs: Unpack[_TimeKwargs],
) -> list[Figure]:
    r"""
    Plot multiple metrics over time.

    Parameters
    ----------
    description : str
        Name to label on the plots
    time : 1D ndarray
        time history
    data : 0D, 1D, or 2D ndarray
        data for corresponding time history, time is last dimension unless passing data_as_rows=False through
    opts : class Opts, optional
        plotting options
    ignore_empties : bool, optional
        Removes any entries from the plot and legend that contain only zeros or only NaNs
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step, in case you are manually adding to an existing axis
    save_plot : bool, optional
        Ability to override the option in opts
    kwargs : dict
        Remaining keyword arguments will be passed to make_time_plot

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        figure handles

    See Also
    --------
    make_time_plot

    Notes
    -----
    #.  Written by David C. Stauffer in September 2015.
    #.  Updated by David C. Stauffer in October 2017 to do comparisons of multiple runs.

    Examples
    --------
    >>> from dstauffman.plotting import plot_time_history
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> description = "Random Data"
    >>> time = np.arange(0, 5, 1./12) + 2000
    >>> data = np.random.default_rng().random((5, len(time))).cumsum(axis=1)
    >>> data = 10 * data / np.expand_dims(data[:, -1], axis=1)
    >>> figs = plot_time_history(description, time, data)

    Date based version
    >>> time2 = np.datetime64("2020-05-01 00:00:00", "ns") + 10**9*np.arange(0, 5*60, 5, dtype=np.int64)
    >>> figs2 = plot_time_history(description, time2, data, time_units="datetime")

    Close plots
    >>> for fig in figs:
    ...     plt.close(fig)
    >>> for fig in figs2:
    ...     plt.close(fig)

    """
    # check for valid data
    if ignore_plot_data(data, ignore_empties):
        logger.log(LogLevel.L5, " %s plot skipped due to missing data.", description)
        return []
    assert time is not None
    assert data is not None

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    this_opts.match_date_form(time)
    # opts overrides
    this_opts.case_name = kwargs.pop("case_name", this_opts.case_name)
    this_opts.save_plot = kwargs.pop("save_plot", this_opts.save_plot)
    this_opts.save_path = kwargs.pop("save_path", this_opts.save_path)
    if "classify" in kwargs:
        this_opts.classify = kwargs.pop("classify")

    # alias opts
    # fmt: off
    time_units   = kwargs.pop("time_units", this_opts.time_base)
    start_date   = kwargs.pop("start_date", this_opts.get_date_zero_str())
    rms_xmin     = kwargs.pop("rms_xmin", this_opts.rms_xmin)
    rms_xmax     = kwargs.pop("rms_xmax", this_opts.rms_xmax)
    disp_xmin    = kwargs.pop("disp_xmin", this_opts.disp_xmin)
    disp_xmax    = kwargs.pop("disp_xmax", this_opts.disp_xmax)
    single_lines = kwargs.pop("single_lines", this_opts.sing_line)
    colormap     = kwargs.pop("colormap", this_opts.colormap)
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    # fmt: on

    # call wrapper function for most of the details
    fig = make_time_plot(  # type: ignore[misc]
        description,
        time,
        data,
        time_units=time_units,
        start_date=start_date,
        rms_xmin=rms_xmin,
        rms_xmax=rms_xmax,
        disp_xmin=disp_xmin,
        disp_xmax=disp_xmax,
        single_lines=single_lines,
        colormap=colormap,
        use_mean=use_mean,
        label_vert_lines=lab_vert,
        plot_zero=plot_zero,
        show_rms=show_rms,
        legend_loc=legend_loc,
        **kwargs,
    )

    # setup plots
    if not skip_setup_plots:
        setup_plots(fig, this_opts)
    return [fig]


# %% Functions - plot_time_difference
@overload
def plot_time_difference(
    description: str,
    time_one: _Times | None,
    data_one: _Data | None,
    time_two: _Times | None,
    data_two: _Data | None,
    *,
    opts: Opts | None,
    ignore_empties: bool,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    **kwargs: Unpack[_DiffKwargs],
) -> _Figs: ...
@overload
def plot_time_difference(
    description: str,
    time_one: _Times | None,
    data_one: _Data | None,
    time_two: _Times | None,
    data_two: _Data | None,
    *,
    opts: Opts | None,
    ignore_empties: bool,
    skip_setup_plots: bool,
    return_err: Literal[True],
    **kwargs: Unpack[_DiffKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_time_difference(
    description: str,
    time_one: _Times | None,
    data_one: _Data | None,
    time_two: _Times | None,
    data_two: _Data | None,
    *,
    opts: Opts | None = None,
    ignore_empties: bool = False,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    **kwargs: Unpack[_DiffKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plot the comparison of two sets of metrics over time, along with their differences.

    Parameters
    ----------
    description : str
        Name to label on the plots
    time_one : 1D ndarray
        time history
    data_one : 0D, 1D, or 2D ndarray
        data for corresponding time history, time is last dimension unless passing data_as_rows=False through
    time_two : 1D ndarray
        time history for series two
    data_two : 0D, 1D, or 2D ndarray
        data for corresponding time history, time is last dimension unless passing data_as_rows=False through
    opts : class Opts, optional
        plotting options
    ignore_empties : bool, optional
        Removes any entries from the plot and legend that contain only zeros or only NaNs
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step, in case you are manually adding to an existing axis
    save_plot : bool, optional
        Ability to override the option in opts
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    **kwargs : dict
        Remaining keyword arguments will be passed to make_difference_plot

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        figure handles
    err : dict
        Differences, only returned if return_err is True

    See Also
    --------
    make_difference_plot

    Notes
    -----
    #.  Written by David C. Stauffer in December 2022.

    Examples
    --------
    >>> from dstauffman.plotting import plot_time_difference
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> prng = np.random.default_rng()
    >>> description = "Random Data"
    >>> time_one = np.arange(0, 5, 1./12) + 2000
    >>> data_one = prng.random((5, len(time_one))).cumsum(axis=1)
    >>> data_one[:] = 10 * data_one / np.expand_dims(data_one[:, -1], axis=1)
    >>> time_two = np.arange(0, 5, 0.5) + 2000
    >>> data_two = prng.random((5, len(time_two))).cumsum(axis=1)
    >>> data_two[:] = 10 * data_two / np.expand_dims(data_two[:, -1], axis=1)
    >>> figs1 = plot_time_difference(description, time_one, data_one, time_two, data_two)

    Date based version
    >>> time1 = np.datetime64("2020-05-01 00:00:00", "ns") + 10**9*np.arange(0, 5*60, 5, dtype=np.int64)
    >>> time2 = np.datetime64("2020-05-01 00:00:00", "ns") + 10**9*np.arange(0, 5*60, 30, dtype=np.int64)
    >>> figs2 = plot_time_difference(description, time1, data_one, time2, data_two, time_units="datetime")

    Close plots
    >>> for fig in figs1:
    ...     plt.close(fig)
    >>> for fig in figs2:
    ...     plt.close(fig)

    """
    # check for valid data
    if ignore_plot_data(data_one, ignore_empties) and ignore_plot_data(data_two, ignore_empties):
        logger.log(LogLevel.L5, " %s plot skipped due to missing data.", description)
        if return_err:
            return ([], {})
        return []

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    this_opts.match_date_form(time_one, time_two)
    # opts overrides
    this_opts.save_plot = kwargs.pop("save_plot", this_opts.save_plot)
    this_opts.save_path = kwargs.pop("save_path", this_opts.save_path)
    if "classify" in kwargs:
        this_opts.classify = kwargs.pop("classify")

    # alias opts
    # fmt: off
    time_units   = kwargs.pop("time_units", this_opts.time_base)
    start_date   = kwargs.pop("start_date", this_opts.get_date_zero_str())
    rms_xmin     = kwargs.pop("rms_xmin", this_opts.rms_xmin)
    rms_xmax     = kwargs.pop("rms_xmax", this_opts.rms_xmax)
    disp_xmin    = kwargs.pop("disp_xmin", this_opts.disp_xmin)
    disp_xmax    = kwargs.pop("disp_xmax", this_opts.disp_xmax)
    sub_plots    = kwargs.pop("make_subplots", this_opts.sub_plots)
    single_lines = kwargs.pop("single_lines", this_opts.sing_line)
    colormap     = kwargs.pop("colormap", this_opts.colormap)
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    show_extra   = kwargs.pop("show_extra", this_opts.show_xtra)
    name_one, name_two = this_opts.get_name_one_and_two(kwargs)
    # fmt: on

    # initialize outputs
    figs: _Figs = []

    # print status
    logger.log(LogLevel.L4, "Plotting %s plots ...", description)

    # call wrapper function for most of the details
    out = make_difference_plot(  # type: ignore[call-overload, misc]
        description=description,
        time_one=time_one,
        time_two=time_two,
        data_one=data_one,
        data_two=data_two,
        name_one=name_one,
        name_two=name_two,
        time_units=time_units,
        start_date=start_date,
        rms_xmin=rms_xmin,
        rms_xmax=rms_xmax,
        disp_xmin=disp_xmin,
        disp_xmax=disp_xmax,
        make_subplots=sub_plots,
        single_lines=single_lines,
        colormap=colormap,
        use_mean=use_mean,
        label_vert_lines=lab_vert,
        plot_zero=plot_zero,
        show_rms=show_rms,
        legend_loc=legend_loc,
        show_extra=show_extra,
        return_err=return_err,
        **kwargs,
    )
    if return_err:
        figs += out[0]
        err: dict[str, _N] = out[1]
    else:
        figs += out

    # setup plots
    if not skip_setup_plots:
        setup_plots(figs, this_opts)
    logger.log(LogLevel.L4, "... done.")
    if return_err:
        return (figs, err)
    return figs


# %% Functions - plot_correlation_matrix
def plot_correlation_matrix(
    data: _M,
    labels: list[str] | tuple[str, ...] | list[list[str]] | None = None,
    units: str = "",
    *,
    opts: Opts | None = None,
    matrix_name: str = "Correlation Matrix",
    cmin: float = 0,
    cmax: float = 1,
    xlabel: str = "",
    ylabel: str = "",
    plot_lower_only: bool = True,
    label_values: bool = False,
    x_lab_rot: float = 90,
    colormap: _CM | None = None,
    plot_border: str | None = None,
    leg_scale: str | float | tuple[str, float] | None = "unity",
    fig_ax: tuple[Figure, Axes] | None = None,
    skip_setup_plots: bool = False,
) -> Figure:
    r"""
    Visually plot a correlation matrix.

    Parameters
    ----------
    data : array_like
        data for corresponding time history
    labels : list of str, optional
        Names to put on row and column headers
    units : str, optional
        units of the data to be displayed on the plot
    opts : class Opts, optional
        plotting options
    matrix_name : str, optional
        Name to put on figure and plot title
    cmin : float, optional
        Minimum value for color range, default is zero
    cmax : float, optional
        Maximum value for color range, default is one
    xlabel : str, optional
        X label to put on plot
    ylabel : str, optional
        Y label to put on plot
    plot_lower_only : bool, optional
        Plots only the lower half of a symmetric matrix, default is True
    label_values : bool, optional
        Annotate the numerical values of each square in addition to the color code, default is False
    x_lab_rot : float, optional
        Amount in degrees to rotate the X labels, default is 90
    colormap : str or matplotlib.colors.Colormap, optional
        Name of colormap to use, if specified, overrides the opts.colormap
    plot_border : str, optional
        Color of the border to plot
    leg_scale : str, optional
        factor to use when scaling the value in the legend, default is "unity"
    fig_ax : (fig, ax) tuple, optional
        Figure and axis to use, otherwise create new ones
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step, in case you are manually adding to an existing axis

    Returns
    -------
    fig : class matplotlib.figure.Figure
        Figure handle

    Raises
    ------
    ValueError
        If the number of labels doesn't match the size of the data

    Notes
    -----
    #.  Written by David C. Stauffer in July 2015.

    Examples
    --------
    >>> from dstauffman.plotting import plot_correlation_matrix
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> data = np.array([[1.0, 0.5, -0.2], [0.5, 1.0, 0.1], [-0.2, 0.1, 1.0]])
    >>> labels = ["Bias", "Scale", "Drift"]
    >>> fig = plot_correlation_matrix(data, labels, cmin=-1, label_values=True)

    Close plot
    >>> plt.close(fig)

    """
    # check optional inputs
    if opts is None:
        opts = Opts()
    if colormap is None:
        colormap = "cool" if opts.colormap is None else opts.colormap
    new_units, scale = get_unit_conversion(leg_scale, units)

    # Hard-coded values
    box_size = 1
    precision = 1e-12

    # get sizes
    n, m = data.shape

    # check labels
    if labels is None:
        xlab = [str(i) for i in range(m)]
        ylab = [str(i) for i in range(n)]
    elif isinstance(labels[0], list):
        xlab = labels[0]
        ylab = labels[1]
    else:
        xlab = labels  # type: ignore[assignment]
        ylab = labels  # type: ignore[assignment]
    # check lengths
    if len(xlab) != m or len(ylab) != n:
        raise ValueError("Incorrectly sized labels.")

    # Determine if symmetric
    if m == n and np.all(  # pylint: disable=simplifiable-if-statement
        np.abs(np.subtract(data, np.transpose(data), out=np.zeros(data.shape, dtype=data.dtype), where=~np.isnan(data)))
        < precision
    ):
        is_symmetric = True
    else:
        is_symmetric = False
    plot_lower_only = plot_lower_only and is_symmetric

    # Override color ranges based on data
    # test if in -1 to 1 range instead of 0 to 1
    if np.all(find_in_range(data, min_=-1, max_=0, inclusive=True, precision=precision)) and cmin == 0 and cmax == 1:
        cmin = -1
    # test if outside the cmin to cmax range, and if so, adjust range.
    temp = np.min(data)
    if temp < cmin:  # pylint: disable=consider-using-min-builtin  # noqa: PLR1730
        cmin = temp  # type: ignore[assignment]
    temp = np.max(data)
    if temp > cmax:  # pylint: disable=consider-using-max-builtin  # noqa: PLR1730
        cmax = temp  # type: ignore[assignment]

    # determine which type of data to plot
    this_title = matrix_name + (" [" + new_units + "]" if new_units else "")

    # Create plots
    if fig_ax is None:
        # create figure
        fig = plt.figure()
        # get handle to axes for use later
        ax = fig.add_subplot(1, 1, 1)
    else:
        fig, ax = fig_ax
    # set figure title
    assert fig.canvas.manager is not None
    if (sup := fig._suptitle) is None:  # type: ignore[attr-defined]  # pylint: disable=protected-access  # noqa: SLF001
        fig.canvas.manager.set_window_title(matrix_name)
    else:
        fig.canvas.manager.set_window_title(sup.get_text())
    # set axis color to none
    ax.patch.set_facecolor("none")
    # set title
    ax.set_title(this_title)
    # get colormap based on high and low limits
    cm = ColorMap(colormap, low=scale * cmin, high=scale * cmax)
    # loop through and plot each element with a corresponding color
    for i in range(m):
        for j in range(n):
            if not plot_lower_only or (i <= j):
                if not np.isnan(data[j, i]):
                    ax.add_patch(
                        Rectangle(
                            (box_size * i, box_size * j),
                            box_size,
                            box_size,
                            facecolor=cm.get_color(scale * data[j, i]),
                            edgecolor=plot_border,
                        )
                    )
                if label_values:
                    ax.annotate(
                        f"{scale * data[j, i]:.2g}",
                        xy=(box_size * i + box_size / 2, box_size * j + box_size / 2),
                        xycoords="data",
                        horizontalalignment="center",
                        verticalalignment="center",
                        fontsize=15,
                    )
    # show colorbar
    fig.colorbar(cm.get_smap(), ax=ax, shrink=0.9)
    # make square
    ax.set_aspect("equal")
    # set limits and tick labels
    ax.set_xlim(0, m)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(0, m) + box_size / 2)
    ax.set_xticklabels(xlab, rotation=x_lab_rot)
    ax.set_yticks(np.arange(0, n) + box_size / 2)
    ax.set_yticklabels(ylab)
    # label axes
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # reverse the y axis
    ax.invert_yaxis()

    # Setup plots
    if not skip_setup_plots:
        setup_plots(fig, opts)
    return fig


# %% Functions - plot_bar_breakdown
def plot_bar_breakdown(
    description: str,
    time: _Times | None,
    data: _Data | None,
    *,
    opts: Opts | None = None,
    ignore_empties: bool = False,
    skip_setup_plots: bool = False,
    slide_by: int = 0,
    sub_by: int = 0,
    **kwargs: Unpack[_BarKwargs],
) -> list[Figure]:
    r"""
    Plot the pie chart like breakdown by percentage in each category over time.

    Parameters
    ----------
    description : str
        Name to label on the plots
    time : array_like
        time history
    data : array_like
        data for corresponding time history, 2D: time by ratio in each category
    opts : class Opts, optional
        plotting options
    ignore_empties : bool, optional
        Removes any entries from the plot and legend that contain only zeros or only NaNs
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step, in case you are manually adding to an existing axis
    slide_by : int, optional, default is 0
        If non-zero, then calculate a sliding mean over the given number of data points
    sub_by : int, optional, default is 0
        If non-zero, then only plot zero sub_by time point, holding values in-between
    **kwargs : dict
        Additional keyword arguments to override Opts

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles

    Raises
    ------
    NotImplementedError
        If data_as_rows is False, as that isn't implemented yet

    Notes
    -----
    #.  Written by David C. Stauffer in June 2015.
    #.  Updated by David C. Stauffer in May 2021 to use wrap generic lower level function.
    #.  Updated by David C. Stauffer in October 2025 to have slide_by and sub_by options.

    Examples
    --------
    >>> from dstauffman.plotting import plot_bar_breakdown
    >>> import numpy as np
    >>> description = "Test"
    >>> time = np.arange(0, 5, 1./12) + 2000
    >>> data = np.random.default_rng().random((5, len(time)))
    >>> mag  = np.sum(data, axis=0)
    >>> data = data / np.expand_dims(mag, axis=0)
    >>> figs = plot_bar_breakdown(description, time, data)

    Close plot
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check for valid data
    if ignore_plot_data(data, ignore_empties):
        logger.log(LogLevel.L5, " %s plot skipped due to missing data.", description)
        return []
    assert time is not None
    assert data is not None

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    this_opts.match_date_form(time)
    # opts overrides
    this_opts.save_plot = kwargs.pop("save_plot", this_opts.save_plot)
    this_opts.save_path = kwargs.pop("save_path", this_opts.save_path)
    if "classify" in kwargs:
        this_opts.classify = kwargs.pop("classify")

    # alias opts
    # fmt: off
    time_units   = kwargs.pop("time_units", this_opts.time_base)
    start_date   = kwargs.pop("start_date", this_opts.get_date_zero_str())
    rms_xmin     = kwargs.pop("rms_xmin", this_opts.rms_xmin)
    rms_xmax     = kwargs.pop("rms_xmax", this_opts.rms_xmax)
    disp_xmin    = kwargs.pop("disp_xmin", this_opts.disp_xmin)
    disp_xmax    = kwargs.pop("disp_xmax", this_opts.disp_xmax)
    colormap     = kwargs.pop("colormap", this_opts.colormap)
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    # fmt: on

    # hard-coded values
    scale = 100
    units = "%"

    # smooth over the given number of data points
    if slide_by != 0:
        if not kwargs.get("data_as_rows", True):
            raise NotImplementedError("This has not been coded.")
        smooth_time = np.copy(time)  # type: ignore[arg-type]
        smooth_data = np.copy(data)
        axis = np.ndim(smooth_data) - 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice")
            for i in range(smooth_data.shape[-1]):
                smooth_data[..., i] = np.nanmean(smooth_data[..., i : i + slide_by], axis=axis)
            smooth_data[np.isnan(data)] = np.nan
    else:
        smooth_time = np.asanyarray(time)
        smooth_data = np.asanyarray(data)

    # subsample the (potentially smoothed) data points
    if sub_by != 0:
        if kwargs.get("data_as_rows", True):
            sub_time = smooth_time[..., ::sub_by]
            sub_data = smooth_data[..., ::sub_by]
        else:
            sub_time = smooth_time[::sub_by, ...]
            sub_data = smooth_data[::sub_by, ...]
    else:
        sub_time = smooth_time
        sub_data = smooth_data

    # call wrapper function for most of the details
    fig = make_bar_plot(  # type: ignore[misc]
        description,
        sub_time,  # type: ignore[arg-type]
        scale * sub_data,
        units=units,
        time_units=time_units,
        start_date=start_date,
        rms_xmin=rms_xmin,
        rms_xmax=rms_xmax,
        disp_xmin=disp_xmin,
        disp_xmax=disp_xmax,
        colormap=colormap,
        use_mean=use_mean,
        label_vert_lines=lab_vert,
        plot_zero=plot_zero,
        show_rms=show_rms,
        legend_loc=legend_loc,
        **kwargs,
    )

    # Setup plots
    if not skip_setup_plots:
        setup_plots(fig, this_opts)
    return [fig]


# %% Functions - plot_histogram
def plot_histogram(  # noqa: C901
    description: str,
    data: _I | _N | None,
    bins: _I | _N | list[float] | list[int],
    *,
    counts: _N | None = None,
    opts: Opts | None = None,
    color: str = "#1f77b4",
    xlabel: str = "Data",
    ylabel: str = "Number",
    second_ylabel: str = "Distribution [%]",
    xlim: tuple[float, float] | None = None,
    units: str = "",
    formatter: str = ".3g",
    normalize_spacing: bool = False,
    use_exact_counts: bool = False,
    show_cdf: bool = False,
    cdf_x: float | list[float] | tuple[float, ...] | None = None,
    cdf_y: float | list[float] | tuple[float, ...] | None = None,
    cdf_colormap: _CM | None = None,
    cdf_same_axis: bool = False,
    cdf_round_to_bin: bool = False,
    fig_ax: tuple[Figure, Axes] | None = None,
    skip_setup_plots: bool = False,
    **kwargs: Unpack[_HistKwargs],
) -> Figure:
    r"""
    Creates a histogram plot of the given data and bins.

    Parameters
    ----------
    description : str
        Name to label on the plots
    data : (N, ) ndarray
        data to bin into buckets
    bins : (A, ) ndarray
        boundaries of the bins to use for the histogram
    counts : (A-1, ) ndarray, optional
        If specified, use this already processed counts instead of data
    opts : class Opts, optional
        plotting options
    color : str or RGB or RGBA code, optional
        Name of color to use
    xlabel : str, optional
        Name to put on x-axis
    ylabel : str, optional
        Name to put on y-axis
    second_ylabel : str, optional
        Name to put on second y-axis
    xlim : tuple[float, float], optional
        X-limits to override those calculated automatically
    units : str, optional
        Units to label on the x-axis
    formatter : str, optional
        Formatter to use in the legend for CDF calculations
    normalize_spacing : bool, optional, default is False
        Whether to normalize all the bins to the same horizontal size
    use_exact_counts : bool, optional, default is False
        Whether to bin things based only on exactly equal values
    show_cdf : bool, optional, default is False
        Whether to draw the CDF result
    cdf_x : scalar or (B, ) ndarray
        X values to draw lines at the CDF, labeled with the percentage of the data that is less than or equal to them
    cdf_y : scalar or (C, ) ndarray
        Y values to draw lines at the CDF, from 0 to 1, labeled with the first data point where it gets there
    cdf_colormap : str or matplotlib.colors.Colormap, optional
        Colors/colormap to use for CDF lines
    cdf_same_axis : bool, optional, default is False
        Whether to use the same axis for the CDF, or to create a secondary one
    cdf_round_to_bin : bool, optional, default is False
        Whether to round the CDF crossings to bin edges
    fig_ax : (fig, ax) tuple, optional
        Figure and axis to use, otherwise create new ones
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step, in case you are manually adding to an existing axis
    **kwargs : dict
        Additional plotting arguments to override Opts, from {"legend_loc"}

    Returns
    -------
    fig : class matplotlib.figure.Figure
        Figure handle

    Raises
    ------
    ValueError
        If asking for the CDF from counts instead of data, without rounding to the bin edges

    Notes
    -----
    #.  Written by David C. Stauffer in February 2021.

    Examples
    --------
    >>> from dstauffman.plotting import plot_histogram
    >>> import numpy as np
    >>> description = "Histogram"
    >>> data = np.array([0.5, 3.3, 1., 1.5, 1.5, 1.75, 2.5, 2.5])
    >>> bins = np.array([0., 1., 2., 3., 5., 7.])
    >>> fig = plot_histogram(description, data, bins)

    With CDF
    >>> fig2 = plot_histogram(description, data, bins, show_cdf=True, cdf_y=0.5)

    Close plot
    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)
    >>> plt.close(fig2)

    """
    # data checks (do before any figures are generated)
    using_cdf = show_cdf or cdf_x is not None or cdf_y is not None
    if using_cdf and not cdf_round_to_bin and data is None:
        raise ValueError("CDF bins must be rounded to the bin edges if you specified counts instead of data.")
    # check optional inputs
    if opts is None:
        opts = Opts()
    # convert inputs
    all_cdf_x = [] if cdf_x is None else np.atleast_1d(cdf_x).tolist()
    all_cdf_y = [] if cdf_y is None else np.atleast_1d(cdf_y).tolist()
    num_cdf_x = len(all_cdf_x)
    num_cdf_y = len(all_cdf_y)
    num_cdf = 1 if show_cdf else 0
    unit_pad = " " if units else ""
    legend_loc = kwargs.pop("legend_loc", opts.leg_spot)
    assert not bool(kwargs), f"Unexpected keyword arguments were passed in: {list(kwargs.keys())}."
    missing: int
    data_size: int | float
    if counts is None:
        assert data is not None
        data_size = np.size(data)
        if use_exact_counts:
            counts = np.array([np.count_nonzero(data == this_bin) for this_bin in bins], dtype=int)
        else:
            # TODO: optionally allow this to not include 100% of the data by disabling some error
            # checks in np_digitize?
            counts = histcounts(data, bins)  # type: ignore[assignment]
        missing = int(data_size - np.sum(counts))  # type: ignore[arg-type]
    else:
        assert data is None
        data_size = np.sum(counts).item()
        missing = 0
    if data_size == 0:
        # Handle empty data case for scaling and to avoid divide by zero
        data_size = 1
    assert counts is not None, "counts should always be set from this point forward."
    num = np.size(bins)
    plotting_bins: _I | _N
    data_bins: _I | _N  # edges in the units of the data, without any infinities
    if use_exact_counts:
        data_bins = np.arange(num + 1)
    else:
        data_bins = np.asanyarray(bins).copy()
        is_inf = np.isinf(data_bins)
        if np.any(is_inf):
            # replace with the furthest data, but without going past any of the other bins
            if data is None:
                limits = np.array([-1e10, 1e10])
            else:
                limits = np.hstack([np.ravel(data), data_bins[~is_inf]])
            data_bins[is_inf & (data_bins > 0)] = np.max(limits) if limits.size > 0 else 1.0
            data_bins[is_inf & (data_bins < 0)] = np.min(limits) if limits.size > 0 else 0.0
    if normalize_spacing or use_exact_counts:
        xlab = [str(i) for i in bins]
        if use_exact_counts:
            num += 1
        if missing > 0:
            xlab += ["Unbinned Data"]
        plotting_bins = np.arange(num)
    else:
        plotting_bins = data_bins
    rects = [Rectangle((plotting_bins[i], 0), plotting_bins[i + 1] - plotting_bins[i], counts[i]) for i in range(num - 1)]
    if missing > 0:
        rects.append(Rectangle((plotting_bins[-1], 0), 1, missing))
    coll = PatchCollection(rects, facecolor=color, edgecolor="k", zorder=6)
    # create plot
    if fig_ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
    else:
        fig, ax = fig_ax
    assert fig.canvas.manager is not None
    if (sup := fig._suptitle) is None:  # type: ignore[attr-defined]  # pylint: disable=protected-access  # noqa: SLF001
        fig.canvas.manager.set_window_title(description)
    else:
        fig.canvas.manager.set_window_title(sup.get_text())
    ax.set_title(description)
    ax.add_collection(coll)
    ax.grid(True)
    ax.set_xlabel(f"{xlabel} [{units}]" if units else xlabel)
    ax.set_ylabel(ylabel)
    if xlim is None:
        if missing > 0:
            ax.set_xlim((np.min(plotting_bins), np.max(plotting_bins) + 1))  # type: ignore[arg-type]
        else:
            ax.set_xlim((np.min(plotting_bins), np.max(plotting_bins)))  # type: ignore[arg-type]
    else:
        ax.set_xlim(xlim)
    if cdf_same_axis:
        ax.set_ylim((0, data_size))
    else:
        max_count = np.max(counts)
        ax.set_ylim((0, 1.05 * max_count if max_count > 0 else 1.0))  # type: ignore[arg-type]
    if normalize_spacing:
        ax.set_xticks(plotting_bins)
        ax.set_xticklabels(xlab)
    elif use_exact_counts:
        if missing > 0:
            ax.set_xticks(plotting_bins + 0.5)
        else:
            ax.set_xticks(plotting_bins[:-1] + 0.5)
        ax.set_xticklabels(xlab)
    plot_second_yunits(ax, ylab=second_ylabel, multiplier=100 / data_size)
    # Optionally add CDF information
    color_ix = 0
    if using_cdf:
        # prepare the colormap
        if cdf_colormap is None:
            cdf_colormap = colors.ListedColormap(("xkcd:grass green",) * num_cdf + ("xkcd:red",) * num_cdf_x + ("xkcd:hot magenta",) * num_cdf_y)  # fmt: skip
        cm = ColorMap(colormap=cdf_colormap, num_colors=num_cdf + num_cdf_x + num_cdf_y)
        # create fake items to add to legend
        p = Rectangle((0, 0), 1, 1, facecolor=color, linewidth=0, edgecolor="none")
        # create a transform with X in data units and Y in axes units
        trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
        # create the CDF, which starts at zero on the left side of the plot, and use its location in the units of the data
        if cdf_round_to_bin:
            cdf = np.hstack([0.0, np.cumsum(counts)]) / data_size
            cdf_bin = data_bins
        else:
            assert data is not None
            sorted_data = np.sort(data, axis=None)
            cdf = np.arange(sorted_data.size + 1) / data_size
            cdf_bin = np.hstack([sorted_data[:1] if use_exact_counts else data_bins[:1], sorted_data])

        def _get_x_loc(x: Any) -> Any:
            """Convert from the units of the data to the location on the plot."""
            return np.interp(x, data_bins, plotting_bins) if normalize_spacing else x

    if show_cdf:
        # plot the CDF
        if not cdf_same_axis:
            ax3 = ax.twinx()
            ax3.set_ylim(0, 100)
            ax3.spines.right.set_position(("axes", 1.06))
            ax3.yaxis.label.set_color(cm.get_color(color_ix))
            ax3.set_ylabel("CDF Distribution [%]")
            ax3.tick_params(axis="y", colors=cm.get_color(color_ix))
        # Note: plot on transformed axes instead of ax3 to maintain constant pan/zoom
        # Note: with the actual data, each step is exactly at the data point
        ax.step(
            _get_x_loc(cdf_bin),
            cdf,
            color=cm.get_color(color_ix),
            label="CDF",
            zorder=8,
            transform=trans,
            where="pre" if cdf_round_to_bin else "post",
        )
        color_ix += 1
    if num_cdf_x > 0:
        for this_x in all_cdf_x:
            if cdf_round_to_bin:
                # use the next bin edge, or the last one if past the end
                this_ix = min(np.searchsorted(cdf_bin, this_x, side="left"), cdf_bin.size - 1)
                this_bin = _get_x_loc(cdf_bin[this_ix])
            else:
                # use the amount of data that is less than or equal to this value
                this_ix = np.searchsorted(sorted_data, this_x, side="right")
                this_bin = _get_x_loc(this_x)
            this_cdf = cdf[this_ix]
            this_label = format(this_x, formatter) + unit_pad + units + "=" + format(100 * this_cdf, formatter) + "%"
            ax.plot(
                [0, 1],
                [this_cdf, this_cdf],
                color=cm.get_color(color_ix),
                label=this_label,
                zorder=9,
                transform=ax.transAxes,
            )
            ax.plot(
                this_bin,
                this_cdf,
                marker="o",
                markeredgecolor=cm.get_color(color_ix),
                markerfacecolor="none",
                label="",
                zorder=10,
                transform=trans,
            )
            color_ix += 1
    if num_cdf_y > 0:
        for this_cdf in all_cdf_y:
            # use the last point if it never gets there, such as from round-off
            this_ix = min(np.searchsorted(cdf, this_cdf, side="left"), cdf.size - 1)
            this_label = format(100 * this_cdf, formatter) + "%=" + format(cdf_bin[this_ix], formatter) + unit_pad + units
            this_bin = _get_x_loc(cdf_bin[this_ix])
            ax.axvline(this_bin, label=this_label, color=cm.get_color(color_ix), zorder=9)
            ax.plot(this_bin, cdf[this_ix], marker="x", color=cm.get_color(color_ix), label="", zorder=10, transform=trans)
            color_ix += 1
    if using_cdf:
        # Add a legend now, since there is something to display
        handles, labels = ax.get_legend_handles_labels()
        handles.insert(0, p)
        labels.insert(0, "PDF")
        ax.legend(handles, labels, loc=legend_loc)  # type: ignore[call-overload]
    if not skip_setup_plots:
        setup_plots(fig, opts=opts)
    return fig


# %% Functions - setup_plots
def setup_plots(figs: Figure | _Figs, opts: Opts, *, skip_tight: bool = False) -> None:
    r"""
    Combine common plot operations into one easy command.

    Parameters
    ----------
    figs : array_like
        List of figures
    opts : class Opts
        Optional plotting controls
    skip_tight : bool, optional, default is False
        Whether to skip the tight layout when formatting

    Notes
    -----
    #.  Written by David C. Stauffer in May 2015.

    Examples
    --------
    >>> from dstauffman.plotting import setup_plots, Opts
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> fig = plt.figure()
    >>> fig.canvas.manager.set_window_title("Figure Title")
    >>> ax = fig.add_subplot(111)
    >>> x = np.arange(0, 10, 0.1)
    >>> y = np.sin(x)
    >>> _ = ax.plot(x, y)
    >>> _ = ax.set_title("X vs Y")
    >>> _ = ax.set_xlabel("time [years]")
    >>> _ = ax.set_ylabel("value [radians]")
    >>> plt.show(block=False)  # doctest: +SKIP
    >>> opts = Opts()
    >>> opts.case_name = "Testing"
    >>> opts.show_plot = True
    >>> opts.save_plot = False
    >>> setup_plots(fig, opts)

    Close plot
    >>> plt.close(fig)

    """
    # ensure figs is a list
    if not isinstance(figs, list):
        figs = [figs]

    # prepend a title
    if opts.case_name:
        titleprefix(figs, opts.case_name)

    # label plot classification
    classification, caveat = get_classification(opts.classify)
    if classification:
        for fig in figs:
            ax = fig.gca()
            plot_classification(ax, classification, caveat=caveat, location="figure")

    # pack the figures
    if not skip_tight:
        bottom = 0.03 if classification else 0.0
        for fig in figs:
            fig.tight_layout(rect=(0.0, bottom, 1.0, 0.97), h_pad=1.5, w_pad=1.5)

    # things to do if displaying the plots
    if opts.show_plot and _Plotter:  # pragma: no cover
        # add a custom toolbar
        figmenu(figs)
        # force drawing right away
        for fig in figs:
            fig.canvas.draw()
            fig.canvas.flush_events()
        # show the plot
        plt.show(block=False)

    # optionally save the plot
    if opts.save_plot:
        storefig(figs, opts.save_path, opts.plot_type, opts.show_warn)
        if opts.show_link & len(figs) > 0:
            print(f'Plots saved to <a href="{opts.save_path}">{opts.save_path}</a>')


# %% save_zoomed_version
def save_zoomed_version(
    fig: Figure,
    ax: Axes,
    ylims: tuple[float, float] | None,
    *,
    ax2: Axes | None = None,
    title_post: str = " (Zoomed)",
    opts: Opts | None = None,
) -> None:
    r"""
    Create and save a zoomed version of the plot to disk.

    Parameters
    ----------
    fig : class matplotlib.figure.Figure
        Figure handle
    ax : class matplotlib.axes.Axes
        Axes handle
    ylims : tuple of 2 floats, optional
        New y limits
    ax2 : class matplotlib.axes.Axes, optional
        Secondary axes to also scale
    title_post : str, optional, default is " (Zoomed)"
        String to post-pend to the end of the title
    opts : class Opts, optional
        Additional plotting options, for this giving whether to save, where and what form

    Raises
    ------
    ValueError
        If the scale factor for a second Y axis can't be determined

    Examples
    --------
    >>> from dstauffman.plotting import save_zoomed_version, plot_time_history, Opts
    >>> import numpy as np
    >>> time = np.arange(30.0)
    >>> data = np.random.default_rng().random(30)
    >>> data[10] = 1e5
    >>> opts = Opts()
    >>> figs = plot_time_history("Data vs Time", time, data, opts=opts, second_units=("milli", 1e-3))
    >>> ax = figs[0].axes[0]
    >>> ax2 = figs[0].axes[1]
    >>> ylims = (-2.0, 2.0)
    >>> save_zoomed_version(figs[0], ax, ylims, opts=opts, ax2=ax2)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    if ylims is None:
        return
    orig1 = ax.get_ylim()
    if ax2 is not None:
        orig2 = ax2.get_ylim()
        if orig1[0] != 0 and orig2[0] != 0:
            fact = orig2[0] / orig1[0]
        elif orig1[1] != 0 and orig2[1] != 0:
            fact = orig2[1] / orig1[1]
        else:
            raise ValueError("Unable to determine scale factor when limits are both zero.")
    ax.set_ylim(ylims)
    if ax2 is not None:
        ax2.set_ylim(fact * ylims[0], fact * ylims[1])

    if (manager := fig.canvas.manager) is not None:
        manager.set_window_title(manager.get_window_title() + title_post)
    else:
        ax.set_title(ax.get_title() + title_post)
    # resave zoomed plot
    if opts is not None and opts.save_path and opts.save_plot:
        storefig(fig, folder=opts.save_path, plot_type=opts.plot_type, show_warn=opts.show_warn)


# %% Unit test
if __name__ == "__main__":
    plt.ioff()
    unittest.main(module="dstauffman.tests.test_plotting_plotting", exit=False)
    doctest.testmod(verbose=False)
