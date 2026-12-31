r"""
Defines low-level plotting routines meant to be wrapped in higher level ones.

Notes
-----
#.  Written by David C. Stauffer in May 2020.

"""  # pylint: disable=too-many-lines

# %% Imports
from __future__ import annotations

import doctest
from itertools import chain
import logging
from typing import Any, Literal, NotRequired, overload, Protocol, TYPE_CHECKING, TypedDict
import unittest

from slog import LogLevel

from dstauffman import (
    DEGREE_SIGN,
    get_unit_conversion,
    HAVE_DS,
    HAVE_MPL,
    HAVE_NUMPY,
    HAVE_PANDAS,
    intersect,
    is_datetime,
    RAD2DEG,
    rms,
)
from dstauffman.aerospace import quat_angle_diff
from dstauffman.plotting.support import (
    add_datashaders,
    COLOR_LISTS,
    ColorMap,
    DEFAULT_COLORMAP,
    disp_xlimits,
    ExtraPlotter,
    fig_ax_factory,
    get_rms_indices,
    ignore_plot_data,
    plot_second_units_wrapper,
    plot_vert_lines,
    show_zero_ylim,
    zoom_ylim,
)

if HAVE_MPL:
    from matplotlib.collections import LineCollection
    from matplotlib.colors import is_color_like
    import matplotlib.pyplot as plt
if HAVE_NUMPY:
    import numpy as np

    inf = np.inf
else:
    from math import inf
if HAVE_PANDAS:
    import pandas as pd

# %% Constants
# hard-coded values
_LEG_FORMAT = "{:1.3f}"
_TRUTH_COLOR = "k"

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    import datetime as dt

    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from numpy.typing import NDArray

    _B = NDArray[np.bool_]
    _D = NDArray[np.datetime64]
    _I = NDArray[np.int_]
    _N = NDArray[np.floating]
    _M = NDArray[np.floating]  # 2D
    _Q = NDArray[np.floating]
    _CM = str | Colormap | ListedColormap | ColorMap
    _Data = int | float | np.floating | _I | _N | _M | list[_I] | list[_N] | list[_I | _N] | tuple[_I, ...] | tuple[_N, ...] | tuple[_I | _N, ...]  # fmt: skip
    _Time = int | float | np.floating | dt.datetime | dt.date | np.datetime64 | None
    _Times = int | float | np.floating | dt.datetime | np.datetime64 | _D | _I | _N | list[_N] | list[_D] | tuple[_N, ...] | tuple[_D, ...]  # fmt: skip
    _DeltaTime = int | float | np.floating | np.timedelta64
    _Figs = list[Figure]
    _SecUnits = str | int | float | np.floating | tuple[str, float] | tuple[str, np.floating] | None
    _DiffTypes = Literal["comp", "quat_comp", "quat_mag", "quat_all"]

    class _FuncLamb(Protocol):
        def __call__(self, x: _I | _N, *, axis: int | None) -> list[np.floating]: ...

    class _RmsIndices(TypedDict):
        pts: list[int]
        one: list[_B]
        two: list[_B]
        overlap: list[_B]

    class _DataShaders(TypedDict):
        time: _N
        data: _N
        ax: Axes
        value: NotRequired[_N]
        vmin: NotRequired[float]
        vmax: NotRequired[float]
        color: NotRequired[str | tuple[float, float, float, float]]
        colormap: NotRequired[str]
        time_units: NotRequired[str]
        norm: NotRequired[str]
        aspect: NotRequired[str]


# %% Globals
logger = logging.getLogger(__name__)


# %% Functions - _make_time_and_data_lists
def _make_time_and_data_lists(
    time: _Times | None, data: _Data | None, *, data_as_rows: bool, is_quat: bool = False
) -> tuple[list[_N] | list[_D], list[_N]]:
    """Turns the different types of inputs into lists of 1-D data."""
    if data is None:
        # assert time is None, "Time must be None if data is None."  # TODO: include this?
        return ([], [])
    if isinstance(data, (list, tuple)):
        datum = list(data)
    else:
        this_data = np.atleast_2d(data)
        if this_data.ndim >= 3:
            raise AssertionError("data_one must be 0d, 1d or 2d.")
        if data_as_rows:
            datum = [this_data[i, :] for i in range(this_data.shape[0])]
        else:
            datum = [this_data[:, i] for i in range(this_data.shape[1])]
    num_chan = len(datum)
    if is_quat and num_chan != 4:
        raise AssertionError("Must be a 4-element quaternion")
    if isinstance(time, (list, tuple)):
        assert len(time) == num_chan, f"The number of time channels must match the number of data channels, not {len(time)} and {num_chan}."  # fmt: skip
        times = list(time)
    else:
        this_time = np.atleast_1d(time)  # type: ignore[type-var]
        times = [this_time] * num_chan  # type: ignore[list-item]
    return times, datum  # type: ignore[return-value]


# %% Functions - _build_indices
def _build_indices(
    times: list[_N] | list[_D],
    rms_xmin: _Time,
    rms_xmax: _Time,
    *,
    label: Literal["one", "two"] = "one",
) -> _RmsIndices:
    """Builds a dictionary of indices for the given RMS (or mean) start and stop times."""
    ix: _RmsIndices = {"pts": [], label: []}  # type: ignore[misc]
    if not bool(times):
        # no times given, so nothing to calculate
        return ix
    if len({id(time) for time in times}) == 1:
        # case where all the time vectors are exactly the same
        temp_ix = get_rms_indices(times[0], xmin=rms_xmin, xmax=rms_xmax)
        ix["pts"] = temp_ix["pts"]
        ix[label] = [temp_ix["one"]] * len(times)
        return ix
    for i, this_time in enumerate(times):
        # general case
        temp_ix = get_rms_indices(this_time, xmin=rms_xmin, xmax=rms_xmax)  # type: ignore[arg-type]
        if i == 0:
            ix["pts"] = temp_ix["pts"]
        else:
            temp_min = list(chain(ix["pts"][0:1], temp_ix["pts"][0:1]))
            temp_max = list(chain(ix["pts"][1:], temp_ix["pts"][1:]))
            if bool(temp_min) and bool(temp_max):
                ix["pts"] = [min(temp_min), max(temp_max)]
        ix[label].append(temp_ix["one"])
    return ix


# %% Functions - _build_diff_indices
def _build_diff_indices(
    times1: list[_N] | list[_D] | None,
    times2: list[_N] | list[_D] | None,
    time_overlap: list[_N] | list[_D] | None,
    *,
    rms_xmin: _Time,
    rms_xmax: _Time,
) -> _RmsIndices:
    """Builds a dictionary of indices for the given RMS (or mean) start and stop times for multiple time vectors."""
    ix: _RmsIndices = {"pts": [], "one": [], "two": [], "overlap": []}
    if not times1 and not times2:
        # have nothing
        return ix
    if times1 and not times2:
        # only have times1
        return _build_indices(times1, rms_xmin, rms_xmax, label="one")
    if not times1 and times2:
        # only have times2
        return _build_indices(times2, rms_xmin, rms_xmax, label="two")
    # have both times and times2
    assert times1 is not None
    assert times2 is not None
    assert time_overlap is not None, "Must have overlap time when you have both times1 and times2."
    same_time = len({id(time) for time in times1}) == 1 and len({id(time) for time in times2}) == 1
    for i, (this_time1, this_time2, this_overlap) in enumerate(zip(times1, times2, time_overlap)):
        if i == 0 or not same_time:
            temp_ix = get_rms_indices(this_time1, this_time2, this_overlap, xmin=rms_xmin, xmax=rms_xmax)  # type: ignore[arg-type]
        if i == 0:
            ix["pts"] = temp_ix["pts"]
        else:
            ix["pts"] = [min((ix["pts"][0], temp_ix["pts"][0])), max((ix["pts"][1], temp_ix["pts"][1]))]
        ix["one"].append(temp_ix["one"])
        ix["two"].append(temp_ix["two"])
        ix["overlap"].append(temp_ix["overlap"])
    return ix


# %% Functions - _calc_rms
def _calc_rms(datum: list[_N], ix: list[_B], *, use_mean: bool) -> tuple[list[np.floating], str]:
    """Calculates the RMS/mean."""

    # possible RMS/mean functions
    def _nan_rms(x: _I | _N, *, axis: int | None) -> np.floating | _N:
        """Calculate the RMS while ignoring NaNs."""
        try:
            return rms(x, axis=axis, ignore_nans=True)
        except TypeError:
            return np.array(np.nan)

    def _nan_mean(x: _I | _N, *, axis: int | None) -> np.floating | _N:
        """Calculate the mean while ignoring NaNs."""
        try:
            return np.nanmean(x, axis=axis)
        except TypeError:
            return np.array(np.nan)

    func_lamb: _FuncLamb  # TODO: this should work, but isn't typing correctly
    if not use_mean:
        func_name = "RMS"
        func_lamb = _nan_rms  # type: ignore[assignment]
    else:
        func_name = "Mean"
        func_lamb = _nan_mean  # type: ignore[assignment]
    data_func = [func_lamb(data[ix[j]], axis=None) for j, data in enumerate(datum)]
    return data_func, func_name  # type: ignore[return-value]


# %% Functions - _get_units
def _get_units(units: str, second_units: _SecUnits, leg_scale: _SecUnits) -> tuple[str, float, str, float]:
    """Get all the unit conversions."""
    new_units, unit_conv = get_unit_conversion(second_units, units)
    if leg_scale is not None:
        leg_units, leg_conv = get_unit_conversion(leg_scale, units)
    else:
        leg_units = new_units
        leg_conv = unit_conv
    return (new_units, unit_conv, leg_units, leg_conv)


# %% Functions - _get_ylabels
def _get_ylabels(
    num_channels: int,
    ylabel: list[str] | str | None,
    elements: list[str] | tuple[str, ...],
    *,
    single_lines: bool,
    description: str,
    units: str,
) -> list[str]:
    """Build the list of y-labels."""
    if ylabel is None:
        if single_lines:
            ylabels = [f"{elements[i]} [{units}]" for i in range(num_channels)]
        else:
            ylabels = [""] * (num_channels - 1) + [f"{description} [{units}]"]
    elif isinstance(ylabel, list):
        ylabels = ylabel
    else:
        ylabels = [ylabel] * num_channels if single_lines else [""] * (num_channels - 1) + [ylabel]
    return ylabels


# %% Functions - _create_figure
def _create_figure(num_figs: int, num_rows: int, num_cols: int, *, description: str = "") -> tuple[tuple[Figure, Axes], ...]:
    """Create or passthrough the given figures."""
    # % Create plots
    fig_ax: tuple[tuple[Figure, Axes], ...]
    if num_cols == 1:
        fig_ax = fig_ax_factory(num_figs=num_figs, num_axes=num_rows, layout="rows", sharex=True)  # type: ignore[call-overload]
    elif num_rows == 1:
        fig_ax = fig_ax_factory(num_figs=num_figs, num_axes=num_cols, layout="cols", sharex=True)  # type: ignore[call-overload]
    else:
        layout = "colwise"  # TODO: colwise or rowwise?
        fig_ax = fig_ax_factory(num_figs=num_figs, num_axes=[num_rows, num_cols], layout=layout, sharex=True)  # type: ignore[call-overload]
    if description:
        assert fig_ax[0][0].canvas.manager is not None
        fig_ax[0][0].canvas.manager.set_window_title(description)
    return fig_ax  # type: ignore[no-any-return]


# %% Functions - _plot_linear
def _plot_linear(ax: Axes, time: _Times, data: _Data, symbol: str, *args: Any, **kwargs: Any) -> list[Line2D]:
    """Plots a normal linear plot with passthrough options."""
    if len(args) != 0:
        raise AssertionError("Unexpected positional arguments.")
    try:
        if np.all(np.isnan(data)):
            return []
    except TypeError:
        pass  # like categorical data that cannot be safely coerced to NaNs
    return ax.plot(time, data, symbol, **kwargs)  # type: ignore[arg-type]


# %% Functions - _plot_zoh
def _plot_zoh(ax: Axes, time: _Times, data: _Data, symbol: str, *args: Any, **kwargs: Any) -> list[Line2D]:
    """Plots a zero-order hold step plot with passthrough options."""
    if len(args) != 0:
        raise AssertionError("Unexpected positional arguments.")
    try:
        if np.all(np.isnan(data)):
            return []
    except TypeError:
        pass  # like categorical data that cannot be safely coerced to NaNs
    return ax.step(time, data, symbol, where="post", **kwargs)  # type: ignore[arg-type]


# %% Functions - _label_x
def _label_x(  # pylint: disable=too-many-positional-arguments  # noqa: PLR0917
    this_axes: Axes,
    disp_xmin: _Time,
    disp_xmax: _Time,
    time_is_date: bool,
    time_units: str,
    start_date: str,
) -> tuple[float, float]:
    """Build the list of x-labels."""
    if time_is_date:
        this_axes.set_xlabel("Date")
        assert time_units in {"datetime", "numpy"}, f'Expected time units of "datetime" or "numpy", not "{time_units}".'
    else:
        this_axes.set_xlabel(f"Time [{time_units}]{start_date}")
    disp_xlimits(this_axes, xmin=disp_xmin, xmax=disp_xmax)
    return this_axes.get_xlim()


# %% Functions - _draw_lines
def _draw_lines(
    datashaders: list[_DataShaders],
    this_time: _N,
    this_data: _N,
    plot_func: Callable[..., list[Line2D]],
    this_axes: Axes,
    *,
    symbol: str,
    markersize: int,
    color: tuple[float, float, float, float],
    label: str,
    zorder: int,
    markerfacecolor: str | tuple[float, float, float, float] = "none",
    use_datashader: bool = False,
    datashader_pts: int = 2000,
) -> list[Line2D]:
    """Draws the actual plotting lines and markers, with options for datashader."""
    if use_datashader and this_time.size > datashader_pts:
        ix_spot = np.round(np.linspace(0, this_time.size - 1, datashader_pts)).astype(int)
        if not np.issubdtype(this_data.dtype, np.number):
            categories, ix_extras = np.unique(this_data, return_index=True)
            temp_data = pd.Categorical(this_data, categories=categories[np.argsort(ix_extras)], ordered=True)
            ix_spot = np.union1d(ix_spot, ix_extras)
            line = plot_func(
                this_axes,
                this_time[ix_spot],
                this_data[ix_spot],
                symbol[0],
                markersize=markersize,
                markerfacecolor=markerfacecolor,
                label=label,
                color=color,
                zorder=zorder,
                linestyle="none",
            )
            datashaders.append({"time": this_time, "data": temp_data.codes, "ax": this_axes, "color": color})  # type: ignore[typeddict-item]
        else:
            line = plot_func(
                this_axes,
                this_time[ix_spot],
                this_data[ix_spot],
                symbol[0],
                markersize=markersize,
                markerfacecolor=markerfacecolor,
                label=label,
                color=color,
                zorder=zorder,
                linestyle="none",
            )
            datashaders.append({"time": this_time, "data": this_data, "ax": this_axes, "color": color})
    else:
        line = plot_func(
            this_axes,
            this_time,
            this_data,
            symbol,
            markersize=markersize,
            markerfacecolor=markerfacecolor,
            label=label,
            color=color,
            zorder=zorder,
        )
    return line


# %% Functions - make_time_plot
def make_time_plot(
    description: str,
    time: _Times,
    data: _Data,
    *,
    name: str = "",
    elements: list[str] | tuple[str, ...] | None = None,
    units: str = "",
    time_units: str = "sec",
    start_date: str = "",
    rms_xmin: _Time = -inf,
    rms_xmax: _Time = inf,
    disp_xmin: _Time = -inf,
    disp_xmax: _Time = inf,
    single_lines: bool = False,
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool = False,
    plot_zero: bool = False,
    show_rms: bool = True,
    legend_loc: str = "best",
    second_units: _SecUnits = None,
    leg_scale: _SecUnits = None,
    ylabel: str | list[str] | None = None,
    ylims: tuple[int, int] | tuple[float, float] | None = None,
    data_as_rows: bool = True,
    extra_plotter: ExtraPlotter | None = None,
    use_zoh: bool = False,
    label_vert_lines: bool = True,
    use_datashader: bool = False,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None = None,
    plot_type: str = "time",  # {"time", "scatter"}
) -> Figure:
    r"""
    Generic data versus time plotting routine.

    Parameters
    ----------
    description : str
        Name of the data being plotted, used as the plot title and window name
    time : array_like, or list of array_like
        Time vector, or a list with a time vector for each channel
    data : array_like, or list of array_like
        Data to plot, as a vector, a 2D array of channels by time (see `data_as_rows`), or a list of vectors
    name : str, optional
        Name to put before the elements in the legend
    elements : list of str, optional
        Name of each channel, default is "Channel 1", "Channel 2", etc.
    units : str, optional
        Units of the data
    time_units : str, optional, default is "sec"
        Units of the time vector, use "datetime" or "numpy" for dates
    start_date : str, optional
        Text to put after the time units on the X axis, usually the date of time zero
    rms_xmin : float or datetime, optional
        Initial time to include in the RMS (or mean) calculation
    rms_xmax : float or datetime, optional
        Final time to include in the RMS (or mean) calculation
    disp_xmin : float or datetime, optional
        Initial time to display
    disp_xmax : float or datetime, optional
        Final time to display
    single_lines : bool, optional, default is False
        Whether to plot each channel on its own axis
    colormap : str or matplotlib.colors.Colormap, optional
        Colors to use for the channels
    use_mean : bool, optional, default is False
        Whether to use the mean instead of the RMS in the legend
    plot_zero : bool, optional, default is False
        Whether to always include zero on the Y axis
    show_rms : bool, optional, default is True
        Whether to calculate the RMS (or mean) and show it in the legend
    legend_loc : str, optional, default is "best"
        Location of the legend, use "none" to not have one
    second_units : str, float or (str, float), optional
        Units for a second Y axis, as a metric prefix like "micro", a scale factor, or a new label and scale factor
    leg_scale : str, float or (str, float), optional
        Units for the values in the legend, with the same options as `second_units`, which is what it uses by default
    ylabel : str or list of str, optional
        Label for the Y axis, or for each axis, default is to build it from the description and units
    ylims : (float, float), optional
        Limits for the Y axis
    data_as_rows : bool, optional, default is True
        Whether each row of a 2D array is a channel, otherwise each column is
    extra_plotter : callable, optional
        Function to add more information to the plots, called as `extra_plotter(fig=fig, ax=ax)`, see `ExtraPlotter`
    use_zoh : bool, optional, default is False
        Whether to hold each value until the next point (zero-order hold), instead of connecting them with sloped lines
    label_vert_lines : bool, optional, default is True
        Whether to include the vertical lines for the RMS start and stop times in the legend
    use_datashader : bool, optional, default is False
        Whether to use datashader when there are more than 2000 points
    fig_ax : tuple of (fig, ax) tuples, optional
        Existing figures and axes to use, with one pair for each channel
    plot_type : str, optional, from {"time", "scatter"}
        Whether to connect the points with lines, or only show the points

    Returns
    -------
    fig : class matplotlib.Figure
        figure handle

    Raises
    ------
    AssertionError
        If the number of elements doesn't match the number of channels, or the data has more than two dimensions
    ValueError
        If plot_type is not one of the allowed options

    Examples
    --------
    >>> from dstauffman.plotting import make_time_plot
    >>> import numpy as np
    >>> description = "Position Error"
    >>> time = np.arange(0.0, 10.1, 0.1)
    >>> data = 1e-3 * np.vstack((np.sin(time), np.cos(time)))
    >>> fig = make_time_plot(description, time, data, elements=["X", "Y"], units="m", second_units="milli")

    Close plot
    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)

    """
    times, datum = _make_time_and_data_lists(time, data, data_as_rows=data_as_rows)
    num_channels = len(times)
    time_is_date = len(times) > 0 and is_datetime(times[0])

    # optional inputs
    if elements is None:
        elements = [f"Channel {i + 1}" for i in range(num_channels)]
    if len(elements) != num_channels:
        raise AssertionError(f"The given elements need to match the data sizes, got {num_channels} and {len(elements)}.")

    # build RMS (or mean) indices and calculate the values
    if show_rms:
        ix = _build_indices(times, rms_xmin, rms_xmax)
        data_func, func_name = _calc_rms(datum, ix["one"], use_mean=use_mean)

    # create a colormap
    cm = ColorMap(colormap=colormap, num_colors=num_channels)

    # unit conversion value
    new_units, unit_conv, leg_units, leg_conv = _get_units(units, second_units, leg_scale)

    # plotting options
    plot_func = _plot_zoh if use_zoh else _plot_linear
    match plot_type:
        case "time":
            symbol = ".-"
        case "scatter":
            symbol = "."
        case _:
            raise ValueError(f"Unexpected plot_type of {plot_type}.")

    # get labels
    ylabels = _get_ylabels(num_channels, ylabel, elements=elements, single_lines=single_lines, description=description, units=units)  # fmt: skip

    if fig_ax is None:
        # get the number of figures and axes to make
        num_figs = 1
        num_rows = num_channels if single_lines else 1
        num_cols = 1
        fig_ax = _create_figure(num_figs, num_rows, num_cols, description=description)
        if not single_lines:
            fig_ax = fig_ax * num_channels
    assert fig_ax is not None
    assert len(fig_ax) == num_channels, "Expecting a (figure, axes) pair for each channel in data."
    fig = fig_ax[0][0]
    ax: list[Axes] = [f_a[1] for f_a in fig_ax] if single_lines else [fig_ax[0][1]]

    datashaders: list[_DataShaders] = []
    for i, ((_, this_axes), this_time, this_data, this_ylabel) in enumerate(zip(fig_ax, times, datum, ylabels)):  # fmt: skip
        this_label = f"{name} {elements[i]}" if name else f"{elements[i]}"
        if show_rms:
            value = _LEG_FORMAT.format(leg_conv * data_func[i])
            if leg_units:
                this_label += f" ({func_name}: {value} {leg_units})"
            else:
                this_label += f" ({func_name}: {value})"
        _draw_lines(datashaders, this_time, this_data, plot_func, this_axes, symbol=symbol,  # type: ignore[arg-type]
            markersize=4, markerfacecolor=cm.get_color(i), color=cm.get_color(i), label=this_label, zorder=9,
            use_datashader=use_datashader)  # fmt: skip
        xlim = _label_x(this_axes, disp_xmin, disp_xmax, time_is_date, time_units, start_date)
        zoom_ylim(this_axes, t_start=xlim[0], t_final=xlim[1])
        if plot_zero:
            show_zero_ylim(this_axes)
        if ylims is not None:
            this_axes.set_ylim(ylims)
        if i == 0:
            this_axes.set_title(description)
        if bool(this_ylabel):
            this_axes.set_ylabel(this_ylabel)
            this_axes.grid(True)
            # optionally add second Y axis
            plot_second_units_wrapper(this_axes, (new_units, unit_conv))
            # plot RMS lines
            if show_rms:
                vert_labels = None if not use_mean else ["Mean Start Time", "Mean Stop Time"]
                plot_vert_lines(this_axes, ix["pts"], show_in_legend=label_vert_lines, labels=vert_labels)  # type: ignore[arg-type]

    if single_lines:
        fig.supylabel(description)

    # plot any extra information through a generic callable
    if extra_plotter is not None:
        extra_plotter(fig=fig, ax=ax)

    # overlay the datashaders (with appropriate time units information)
    if bool(datashaders):
        for this_ds in datashaders:
            this_ds["time_units"] = time_units
        add_datashaders(datashaders)

    # add legend at the very end once everything has been done
    if legend_loc.lower() != "none":
        for this_axes in ax:
            this_axes.legend(loc=legend_loc)  # type: ignore[call-overload]

    return fig


# %% Functions - make_difference_plot
@overload
def make_difference_plot(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    data_one: _Data | None,
    data_two: _Data | None,
    *,
    name_one: str,
    name_two: str,
    elements: list[str] | tuple[str, ...] | None,
    units: str,
    time_units: str,
    start_date: str,
    rms_xmin: _Time,
    rms_xmax: _Time,
    disp_xmin: _Time,
    disp_xmax: _Time,
    make_subplots: bool,
    single_lines: bool | tuple[bool, bool],
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool,
    plot_zero: bool,
    show_rms: bool,
    legend_loc: str,
    show_extra: bool,
    second_units: _SecUnits,
    leg_scale: _SecUnits,
    ylabel: str | list[str] | None,
    ylims: tuple[int, int] | tuple[float, float] | None,
    data_as_rows: bool,
    tolerance: _DeltaTime,
    return_err: Literal[False] = ...,
    use_zoh: bool,
    label_vert_lines: bool,
    extra_plotter: ExtraPlotter | None,
    use_datashader: bool,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None,
    diff_type: _DiffTypes,
) -> _Figs: ...
@overload
def make_difference_plot(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    data_one: _Data | None,
    data_two: _Data | None,
    *,
    name_one: str,
    name_two: str,
    elements: list[str] | tuple[str, ...] | None,
    units: str,
    time_units: str,
    start_date: str,
    rms_xmin: _Time,
    rms_xmax: _Time,
    disp_xmin: _Time,
    disp_xmax: _Time,
    make_subplots: bool,
    single_lines: bool | tuple[bool, bool],
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool,
    plot_zero: bool,
    show_rms: bool,
    legend_loc: str,
    show_extra: bool,
    second_units: _SecUnits,
    leg_scale: _SecUnits,
    ylabel: str | list[str] | None,
    ylims: tuple[int, int] | tuple[float, float] | None,
    data_as_rows: bool,
    tolerance: _DeltaTime,
    return_err: Literal[True],
    use_zoh: bool,
    label_vert_lines: bool,
    extra_plotter: ExtraPlotter | None,
    use_datashader: bool,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None,
    diff_type: _DiffTypes,
) -> tuple[_Figs, dict[str, _N]]: ...
def make_difference_plot(  # noqa: C901
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    data_one: _Data | None,
    data_two: _Data | None,
    *,
    name_one: str = "",
    name_two: str = "",
    elements: list[str] | tuple[str, ...] | None = None,
    units: str = "",
    time_units: str = "sec",
    start_date: str = "",
    rms_xmin: _Time = -inf,
    rms_xmax: _Time = inf,
    disp_xmin: _Time = -inf,
    disp_xmax: _Time = inf,
    make_subplots: bool = True,
    single_lines: bool | tuple[bool, bool] = False,
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool = False,
    plot_zero: bool = False,
    show_rms: bool = True,
    legend_loc: str = "best",
    show_extra: bool = True,
    second_units: _SecUnits = None,
    leg_scale: _SecUnits = None,
    ylabel: str | list[str] | None = None,
    ylims: tuple[int, int] | tuple[float, float] | None = None,
    data_as_rows: bool = True,
    tolerance: _DeltaTime = 0,
    return_err: bool = False,
    use_zoh: bool = False,
    label_vert_lines: bool = True,
    extra_plotter: ExtraPlotter | None = None,
    use_datashader: bool = False,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None = None,
    diff_type: _DiffTypes = "comp",
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Generic difference comparison plot for use in other wrapper functions.

    Plots two vector histories over time, along with a difference from one another.

    Parameters
    ----------
    description : str
        Name of the data being plotted, used as the plot title and window name
    time_one : array_like, or list of array_like
        Time vector for the first set of data
    time_two : array_like, or list of array_like
        Time vector for the second set of data
    data_one : array_like, or list of array_like
        First set of data, as a vector, a 2D array of channels by time (see `data_as_rows`), or a list of vectors
    data_two : array_like, or list of array_like
        Second set of data, in the same form as the first
    name_one : str, optional
        Name of the first set of data
    name_two : str, optional
        Name of the second set of data
    elements : list of str, optional
        Name of each channel, default is "Channel 1", "Channel 2", etc.
    units : str, optional
        Units of the data
    time_units : str, optional, default is "sec"
        Units of the time vector, use "datetime" or "numpy" for dates
    start_date : str, optional
        Text to put after the time units on the X axis, usually the date of time zero
    rms_xmin : float or datetime, optional
        Initial time to include in the RMS (or mean) calculation
    rms_xmax : float or datetime, optional
        Final time to include in the RMS (or mean) calculation
    disp_xmin : float or datetime, optional
        Initial time to display
    disp_xmax : float or datetime, optional
        Final time to display
    make_subplots : bool, optional, default is True
        Whether to put the values and differences on one figure, instead of using separate ones
    single_lines : bool or (bool, bool), optional, default is False
        Whether to plot each channel on its own axis, optionally given separately for the values and the differences
    colormap : str or matplotlib.colors.Colormap, optional
        Colors to use for the channels
    use_mean : bool, optional, default is False
        Whether to use the mean instead of the RMS in the legend
    plot_zero : bool, optional, default is False
        Whether to always include zero on the Y axis
    show_rms : bool, optional, default is True
        Whether to calculate the RMS (or mean) and show it in the legend
    legend_loc : str, optional, default is "best"
        Location of the legend, use "none" to not have one
    show_extra : bool, optional, default is True
        Whether to mark the points on the difference plot that are only in one of the two time vectors
    second_units : str, float or (str, float), optional
        Units for a second Y axis, as a metric prefix like "micro", a scale factor, or a new label and scale factor
    leg_scale : str, float or (str, float), optional
        Units for the values in the legend, with the same options as `second_units`, which is what it uses by default
    ylabel : str or list of str, optional
        Label for the Y axis, or for each axis, default is to build it from the description and units
    ylims : (float, float), optional
        Limits for the Y axis
    data_as_rows : bool, optional, default is True
        Whether each row of a 2D array is a channel, otherwise each column is
    tolerance : float or numpy.timedelta64, optional, default is zero
        How close two times must be to be considered the same point
    return_err : bool, optional, default is False
        Whether to also return the RMS (or mean) values
    use_zoh : bool, optional, default is False
        Whether to hold each value until the next point (zero-order hold), instead of connecting them with sloped lines
    label_vert_lines : bool, optional, default is True
        Whether to include the vertical lines for the RMS start and stop times in the legend
    extra_plotter : callable, optional
        Function to add more information to the plots, called as `extra_plotter(fig=fig, ax=ax)`, see `ExtraPlotter`
    use_datashader : bool, optional, default is False
        Whether to use datashader when there are more than 2000 points
    fig_ax : tuple of (fig, ax) tuples, optional
        Existing figures and axes to use, with one pair for each channel of values, then one for each channel of differences
    diff_type : str, optional, from {"comp", "quat_comp", "quat_mag", "quat_all"}
        What differences to plot, where "comp" is for each channel, and the others are for quaternions, with the angle about
        each axis, the total angle, or both

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        figure handles
    err : dict[str, ndarray]
        RMS (or mean) of the first data, second data and the difference, as {"one", "two", "diff"}, plus the "mag" of the total
        angle for quaternions, only returned if return_err is True

    Raises
    ------
    AssertionError
        If the number of elements doesn't match the number of channels, or the data has more than two dimensions, or
        the two sets of data have a different number of channels
    NotImplementedError
        If the channels within one set of data have different time vectors

    Notes
    -----
    #.  Written by David C. Stauffer in MATLAB in October 2011, updated in 2018.
    #.  Ported to Python by David C. Stauffer in March 2019.
    #.  Made fully functional by David C. Stauffer in April 2020.
    #.  Wrapped to the generic do everything version by David C. Stauffer in March 2021.

    Examples
    --------
    >>> from dstauffman.plotting import get_nondeg_colorlists, make_difference_plot
    >>> import numpy as np
    >>> description = "Attitude Error"
    >>> time_one = np.arange(11)
    >>> time_two = np.arange(2, 13)
    >>> data_one = 50e-6 * np.vstack((np.sin(time_one), np.cos(time_one)))
    >>> data_two = 50e-6 * np.vstack((np.sin(time_two), np.cos(time_two))) - 1e-6
    >>> figs, err = make_difference_plot(description, time_one, time_two, data_one, data_two, name_one="Test 1", \
    ...     name_two="Test 2", elements=["X", "Y"], units="rad", second_units="micro", \
    ...     colormap=get_nondeg_colorlists(2), return_err=True)
    >>> print(np.round(1e6 * err["diff"], 6))
    [1. 1.]

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # build lists of time and data
    times1, datum1 = _make_time_and_data_lists(time_one, data_one, data_as_rows=data_as_rows)
    times2, datum2 = _make_time_and_data_lists(time_two, data_two, data_as_rows=data_as_rows)
    have_data_one = len(times1) > 0
    have_data_two = len(times2) > 0
    have_both = have_data_one and have_data_two
    if have_data_one:
        time_is_date = is_datetime(times1[0])
        if have_data_two:
            assert is_datetime(times2[0]) == time_is_date, "Both time vectors must be dates if either is."
    elif have_data_two:
        time_is_date = is_datetime(times2[0])
    else:
        time_is_date = False
    # check if doing quaternion diffs
    is_quat_diff = diff_type.startswith("quat")

    # check for valid data
    if not have_data_one and not have_data_two:
        data_type = "quaternions" if is_quat_diff else "differences"
        logger.log(LogLevel.L5, 'No %s data was provided, so no plot was generated for "%s".', data_type, description)
        if not return_err:
            return []
        # TODO: return NaNs instead of None for this case?
        out: tuple[_Figs, dict[str, float | None]] = ([], {"one": None, "two": None, "diff": None})
        return out  # type: ignore[return-value]

    # check sizing information
    if have_data_one:
        num_channels = len(times1)
    elif have_data_two:
        num_channels = len(times2)
    if have_both and len(times1) != len(times2):
        raise AssertionError(f"The given elements need to match the data sizes, got {len(times1)} and {len(times2)}.")
    if is_quat_diff:
        assert num_channels == 4, f"Quaternions must have 4 channels, not {num_channels}."
    match diff_type:
        case "quat_mag":
            ix_diff = [3]
            zorders = [5]
        case "quat_comp":
            ix_diff = [0, 1, 2]
            zorders = [8, 6, 5]
        case "quat_all":
            ix_diff = [0, 1, 2, 3]
            zorders = [8, 6, 5, 4]
        case _:
            ix_diff = list(range(num_channels))
            zorders = [5] * num_channels

    # optional inputs
    if elements is None:
        assert not is_quat_diff, "Quaternion diffs should be explicitly specified outside this function."
        elements = [f"Channel {i + 1}" for i in range(num_channels)]
    if len(elements) != num_channels:
        raise AssertionError(f"The given elements need to match the data sizes, got {num_channels} and {len(elements)}.")

    # build RMS indices
    if have_both:
        if len({id(time) for time in times1}) == 1 and len({id(time) for time in times2}) == 1:
            # find overlapping times
            time_overlap_single, d1_diff_ix, d2_diff_ix = intersect(times1[0], times2[0], tolerance=tolerance, return_indices=True)  # type: ignore[call-overload]  # fmt: skip
            # find differences
            d1_miss_ix = np.setxor1d(np.arange(len(times1[0])), d1_diff_ix)
            d2_miss_ix = np.setxor1d(np.arange(len(times2[0])), d2_diff_ix)
            time_overlap = [time_overlap_single] * num_channels
            if is_quat_diff:
                nondeg_angle, nondeg_error = quat_angle_diff(data_one[:, d1_diff_ix], data_two[:, d2_diff_ix], allow_nans=True)  # type: ignore[arg-type, call-overload, index]
                diffs = [nondeg_error[0, :], nondeg_error[1, :], nondeg_error[2, :], nondeg_angle]
            else:
                diffs = [data_two[d2_diff_ix] - data_one[d1_diff_ix] for data_one, data_two in zip(datum1, datum2)]
        else:
            raise NotImplementedError("Non-same time vectors are not implemented for diff plots yet.")  # TODO: implement this
    else:
        time_overlap = None
    ix = _build_diff_indices(times1, times2, time_overlap, rms_xmin=rms_xmin, rms_xmax=rms_xmax)

    # create a colormap
    cm = ColorMap(colormap=colormap, num_colors=3 * num_channels)

    # calculate the rms (or mean) values
    if show_rms or return_err:
        if have_data_one:
            data_func, func_name = _calc_rms(datum1, ix["one"], use_mean=use_mean)
        else:
            data_func = np.full(num_channels, np.nan)  # type: ignore[assignment]
        if have_data_two:
            data2_func, func_name = _calc_rms(datum2, ix["two"], use_mean=use_mean)
        else:
            data2_func = np.full(num_channels, np.nan)  # type: ignore[assignment]
        if have_both and np.any(ix["overlap"]):
            nondeg_func, _ = _calc_rms(diffs, ix["overlap"], use_mean=use_mean)
        else:
            nondeg_func = np.full(num_channels, np.nan)  # type: ignore[assignment]
        # output errors
        if is_quat_diff:
            err = {"one": np.hstack(data_func), "two": np.hstack(data2_func), "diff": np.hstack(nondeg_func[:3]), "mag": np.hstack(nondeg_func[3:])}  # fmt: skip
        else:
            err = {"one": np.hstack(data_func), "two": np.hstack(data2_func), "diff": np.hstack(nondeg_func)}

    # unit conversion value
    new_units, unit_conv, leg_units, leg_conv = _get_units(units, second_units, leg_scale)

    # plotting options
    plot_func = _plot_zoh if use_zoh else _plot_linear

    if isinstance(single_lines, bool):
        single_lines1 = single_lines
        single_lines2 = single_lines
    else:
        single_lines1, single_lines2 = single_lines
    ylabels = _get_ylabels(num_channels, ylabel, elements=elements, single_lines=single_lines1, description=description, units=units)  # fmt: skip
    symbol_one = "^-" if have_both else ".-"
    symbol_two = "v:" if have_both else ".-"

    if fig_ax is None:  # pylint: disable=too-many-nested-blocks
        # get the number of figures and axes to make
        if have_both:
            if make_subplots:
                if single_lines1:
                    if single_lines2:
                        fig_ax = _create_figure(1, num_channels, 2, description=description)
                    else:
                        fig = plt.figure(constrained_layout=True)
                        gs = fig.add_gridspec(num_channels, 2)
                        ax = [fig.add_subplot(gs[0, 0])]
                        for i in range(1, num_channels):
                            ax.append(fig.add_subplot(gs[i, 0], sharex=ax[0]))
                        ax2 = fig.add_subplot(gs[:, 1], sharex=ax[0])
                        fig_ax = tuple((fig, this_ax) for this_ax in ax) + num_channels * ((fig, ax2),)
                elif single_lines2:
                    fig = plt.figure(constrained_layout=True)
                    gs = fig.add_gridspec(num_channels, 2)
                    ax1 = fig.add_subplot(gs[:, 0])
                    ax = [fig.add_subplot(gs[i, 1], sharex=ax1) for i in range(num_channels)]
                    fig_ax = num_channels * ((fig, ax1),) + tuple((fig, this_ax) for this_ax in ax)
                else:
                    fig_ax = _create_figure(1, 2, 1, description=description)
                    fig_ax = tuple(item for temp in fig_ax for item in [temp] * num_channels)
            elif single_lines1:
                if single_lines2:
                    fig_ax = _create_figure(1, num_channels, 1, description=description) + _create_figure(1, num_channels, 1, description=description + " Difference")  # fmt: skip
                else:
                    fig_ax = _create_figure(1, num_channels, 1, description=description) + num_channels * _create_figure(1, 1, 1, description=description + " Difference")  # fmt: skip
            elif single_lines2:
                fig_ax = num_channels * _create_figure(1, 1, 1, description=description) + _create_figure(1, num_channels, 1, description=description + " Difference")  # fmt: skip
            else:
                fig_ax = num_channels * _create_figure(1, 1, 1, description=description) + num_channels * _create_figure(1, 1, 1, description=description + " Difference")  # fmt: skip
        else:
            fig_ax = _create_figure(1, num_channels if single_lines1 else 1, 1, description=description)
            if not single_lines1:
                fig_ax = tuple(item for temp in fig_ax for item in [temp] * num_channels)
    expected_axes = 2 * num_channels if have_both else num_channels
    assert len(fig_ax) == expected_axes, "Mismatch in the number of figures and axes."

    # Get main figures and axes
    figs: list[Figure] = []
    axes: dict[int, set[int]] = {}
    id_figs: set[int] = set()
    for this_fig, this_axes in fig_ax:
        this_fig_id = id(this_fig)
        this_axes_id = id(this_axes)
        if this_fig_id not in id_figs:
            figs.append(this_fig)
            id_figs |= {this_fig_id}
            axes[this_fig_id] = {this_axes_id}
        else:
            axes[this_fig_id] |= {this_axes_id}

    # Primary plot
    color_offset = len(times1)
    datashaders: list[_DataShaders] = []
    this_zorder = 3 if is_quat_diff else 4
    for i in range(num_channels):
        this_fig, this_axes = fig_ax[i]
        this_ylabel = ylabels[i]
        this_label = f"{name_one} {elements[i]}" if name_one else f"{elements[i]}"
        if have_data_one:
            this_time = times1[i]
            this_data = datum1[i]
            if show_rms:
                value = _LEG_FORMAT.format(leg_conv * data_func[i])
                if leg_units:
                    this_label += f" ({func_name}: {value} {leg_units})"
                else:
                    this_label += f" ({func_name}: {value})"
            _draw_lines(datashaders, this_time, this_data, plot_func, this_axes, symbol=symbol_one, markersize=4,  # type: ignore[arg-type]
                markerfacecolor="none", color=cm.get_color(i), label=this_label, zorder=this_zorder, use_datashader=use_datashader)  # fmt: skip
        this_label = f"{name_two} {elements[i]}" if name_two else f"{elements[i]}"
        if have_data_two:
            this_time2 = times2[i]
            this_data2 = datum2[i]
            if show_rms:
                value = _LEG_FORMAT.format(leg_conv * data2_func[i])
                if leg_units:
                    this_label += f" ({func_name}: {value} {leg_units})"
                else:
                    this_label += f" ({func_name}: {value})"
            _draw_lines(datashaders, this_time2, this_data2, plot_func, this_axes, symbol=symbol_two, markersize=4,  # type: ignore[arg-type]
                markerfacecolor="none", color=cm.get_color(i + color_offset), label=this_label, zorder=this_zorder + 1, use_datashader=use_datashader)  # fmt: skip
        xlim = _label_x(this_axes, disp_xmin, disp_xmax, time_is_date, time_units, start_date)
        zoom_ylim(this_axes, t_start=xlim[0], t_final=xlim[1])
        if plot_zero:
            show_zero_ylim(this_axes)
        if ylims is not None:
            this_axes.set_ylim(ylims)
        if i == 0:
            this_axes.set_title(description + (" Components" if is_quat_diff else ""))
        if bool(this_ylabel):
            this_axes.set_ylabel(this_ylabel)
            this_axes.grid(True)
            # optionally add second Y axis
            plot_second_units_wrapper(this_axes, (new_units, unit_conv))
            # plot RMS lines
            if show_rms:
                vert_labels = None if not use_mean else ["Mean Start Time", "Mean Stop Time"]
                plot_vert_lines(this_axes, ix["pts"], show_in_legend=label_vert_lines, labels=vert_labels)  # type: ignore[arg-type]

    # Difference plots
    if have_both:
        assert time_overlap is not None
        color_offset = len(times1) + len(times2)
        diff_elems = ("X", "Y", "Z", "Magnitude") if is_quat_diff else elements
        ylabels2 = _get_ylabels(len(ix_diff), ylabel, elements=diff_elems, single_lines=single_lines2, description=description, units=units)  # fmt: skip
        for i, this_ylabel, this_zorder in zip(ix_diff, ylabels2, zorders):
            this_fig, this_axes = fig_ax[i + num_channels]
            this_label = f"{diff_elems[i]}"
            if show_rms:
                value = _LEG_FORMAT.format(leg_conv * nondeg_func[i])
                if leg_units:
                    this_label += f" ({func_name}: {value} {leg_units})"
                else:
                    this_label += f" ({func_name}: {value})"
            lines = _draw_lines(datashaders, time_overlap[i], diffs[i], plot_func, this_axes, symbol=".-", markersize=4,
                markerfacecolor=cm.get_color(i + color_offset), color=cm.get_color(i + color_offset), label=this_label,
                zorder=this_zorder, use_datashader=use_datashader)  # fmt: skip
            if bool(datashaders) and bool(lines):
                lines[0].set_linestyle("none")
            if show_extra and i == ix_diff[-1]:
                if d1_miss_ix.size > 0:
                    this_axes.plot(
                        this_time[d1_miss_ix],
                        np.zeros(len(d1_miss_ix)),
                        "kx",
                        markersize=8,
                        markeredgewidth=2,
                        markerfacecolor="none",
                        label=name_one + " Extra",
                    )
                if d2_miss_ix.size > 0:
                    this_axes.plot(
                        times2[i][d2_miss_ix],
                        np.zeros(len(d2_miss_ix)),
                        "go",
                        markersize=8,
                        markeredgewidth=2,
                        markerfacecolor="none",
                        label=name_two + " Extra",
                    )
            xlim = _label_x(this_axes, disp_xmin, disp_xmax, time_is_date, time_units, start_date)
            if not ignore_plot_data(diffs[i], True):
                zoom_ylim(this_axes, t_start=xlim[0], t_final=xlim[1])
            if plot_zero:
                show_zero_ylim(this_axes)
            if ylims is not None:
                this_axes.set_ylim(ylims)
            if i == ix_diff[0]:
                this_axes.set_title(description + " Difference")
            if bool(this_ylabel) or single_lines2:
                this_axes.set_ylabel(this_ylabel)
                this_axes.grid(True)
                # optionally add second Y axis
                plot_second_units_wrapper(this_axes, (new_units, unit_conv))
                # plot RMS lines
                if show_rms:
                    vert_labels = None if not use_mean else ["Mean Start Time", "Mean Stop Time"]
                    plot_vert_lines(this_axes, ix["pts"], show_in_legend=label_vert_lines, labels=vert_labels)  # type: ignore[arg-type]

    if single_lines1 or single_lines2:
        figs[0].supylabel(description)

    # plot any extra information through a generic callable
    if extra_plotter is not None:
        for fig in figs:
            extra_plotter(fig=fig, ax=[ax for ax in fig.axes if id(ax) in axes[id(fig)]])

    # overlay the datashaders (with appropriate time units information)
    if bool(datashaders):
        for this_ds in datashaders:
            this_ds["time_units"] = time_units
        add_datashaders(datashaders)

    # add legend at the very end once everything has been done
    if legend_loc.lower() != "none":
        for fig in figs:
            for this_axes in fig.axes:
                if id(this_axes) in axes[id(fig)]:
                    this_axes.legend(loc=legend_loc)  # type: ignore[call-overload]

    if return_err:
        return (figs, err)
    return figs


# %% Functions - make_quaternion_plot
@overload
def make_quaternion_plot(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    quat_one: _Q | None,
    quat_two: _Q | None,
    *,
    name_one: str,
    name_two: str,
    time_units: str,
    start_date: str,
    plot_components: bool,
    rms_xmin: _Time,
    rms_xmax: _Time,
    disp_xmin: _Time,
    disp_xmax: _Time,
    make_subplots: bool,
    single_lines: bool | tuple[bool, bool],
    use_mean: bool,
    plot_zero: bool,
    show_rms: bool,
    legend_loc: str,
    show_extra: bool,
    second_units: _SecUnits,
    leg_scale: _SecUnits,
    data_as_rows: bool,
    tolerance: _DeltaTime,
    return_err: Literal[False] = ...,
    use_zoh: bool,
    label_vert_lines: bool,
    extra_plotter: ExtraPlotter | None,
    use_datashader: bool,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None,
) -> _Figs: ...
@overload
def make_quaternion_plot(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    quat_one: _Q | None,
    quat_two: _Q | None,
    *,
    name_one: str,
    name_two: str,
    time_units: str,
    start_date: str,
    plot_components: bool,
    rms_xmin: _Time,
    rms_xmax: _Time,
    disp_xmin: _Time,
    disp_xmax: _Time,
    make_subplots: bool,
    single_lines: bool | tuple[bool, bool],
    use_mean: bool,
    plot_zero: bool,
    show_rms: bool,
    legend_loc: str,
    show_extra: bool,
    second_units: _SecUnits,
    leg_scale: _SecUnits,
    data_as_rows: bool,
    tolerance: _DeltaTime,
    return_err: Literal[True],
    use_zoh: bool,
    label_vert_lines: bool,
    extra_plotter: ExtraPlotter | None,
    use_datashader: bool,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None,
) -> tuple[_Figs, dict[str, _N]]: ...
def make_quaternion_plot(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    quat_one: _Q | None,
    quat_two: _Q | None,
    *,
    name_one: str = "",
    name_two: str = "",
    time_units: str = "sec",
    start_date: str = "",
    plot_components: bool = True,
    rms_xmin: _Time = -inf,
    rms_xmax: _Time = inf,
    disp_xmin: _Time = -inf,
    disp_xmax: _Time = inf,
    make_subplots: bool = True,
    single_lines: bool | tuple[bool, bool] = False,
    use_mean: bool = False,
    plot_zero: bool = False,
    show_rms: bool = True,
    legend_loc: str = "best",
    show_extra: bool = True,
    second_units: _SecUnits = "micro",
    leg_scale: _SecUnits = None,
    data_as_rows: bool = True,
    tolerance: _DeltaTime = 0,
    return_err: bool = False,
    use_zoh: bool = False,
    label_vert_lines: bool = True,
    extra_plotter: ExtraPlotter | None = None,
    use_datashader: bool = False,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None = None,
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Generic quaternion comparison plot for use in other wrapper functions.

    Plots two quaternion histories over time, along with a difference from one another.

    Parameters
    ----------
    description : str
        Name of the data being plotted, used as the plot title and window name
    time_one : array_like, or list of array_like
        Time vector for the first set of data
    time_two : array_like, or list of array_like
        Time vector for the second set of data
    quat_one : (4, N) ndarray
        First quaternion history
    quat_two : (4, M) ndarray
        Second quaternion history
    name_one : str, optional
        Name of the first set of data
    name_two : str, optional
        Name of the second set of data
    time_units : str, optional, default is "sec"
        Units of the time vector, use "datetime" or "numpy" for dates
    start_date : str, optional
        Text to put after the time units on the X axis, usually the date of time zero
    plot_components : bool, optional, default is True
        Whether to plot the difference about each axis, instead of only the total angle
    rms_xmin : float or datetime, optional
        Initial time to include in the RMS (or mean) calculation
    rms_xmax : float or datetime, optional
        Final time to include in the RMS (or mean) calculation
    disp_xmin : float or datetime, optional
        Initial time to display
    disp_xmax : float or datetime, optional
        Final time to display
    make_subplots : bool, optional, default is True
        Whether to put the values and differences on one figure, instead of using separate ones
    single_lines : bool or (bool, bool), optional, default is False
        Whether to plot each channel on its own axis, optionally given separately for the values and the differences
    use_mean : bool, optional, default is False
        Whether to use the mean instead of the RMS in the legend
    plot_zero : bool, optional, default is False
        Whether to always include zero on the Y axis
    show_rms : bool, optional, default is True
        Whether to calculate the RMS (or mean) and show it in the legend
    legend_loc : str, optional, default is "best"
        Location of the legend, use "none" to not have one
    show_extra : bool, optional, default is True
        Whether to mark the points on the difference plot that are only in one of the two time vectors
    second_units : str, float or (str, float), optional
        Units for a second Y axis, as a metric prefix like "micro", a scale factor, or a new label and scale factor
    leg_scale : str, float or (str, float), optional
        Units for the values in the legend, with the same options as `second_units`, which is what it uses by default
    data_as_rows : bool, optional, default is True
        Whether each row of a 2D array is a channel, otherwise each column is
    tolerance : float or numpy.timedelta64, optional, default is zero
        How close two times must be to be considered the same point
    return_err : bool, optional, default is False
        Whether to also return the RMS (or mean) values
    use_zoh : bool, optional, default is False
        Whether to hold each value until the next point (zero-order hold), instead of connecting them with sloped lines
    label_vert_lines : bool, optional, default is True
        Whether to include the vertical lines for the RMS start and stop times in the legend
    extra_plotter : callable, optional
        Function to add more information to the plots, called as `extra_plotter(fig=fig, ax=ax)`, see `ExtraPlotter`
    use_datashader : bool, optional, default is False
        Whether to use datashader when there are more than 2000 points
    fig_ax : tuple of (fig, ax) tuples, optional
        Existing figures and axes to use, with four pairs for the quaternion components, then four for the differences

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        figure handles
    err : dict[str, ndarray]
        RMS (or mean) of the first quaternion, second quaternion, difference about each axis and total angle, as
        {"one", "two", "diff", "mag"}, only returned if return_err is True

    Notes
    -----
    #.  Written by David C. Stauffer in MATLAB in October 2011, updated in 2018.
    #.  Ported to Python by David C. Stauffer in December 2018.
    #.  Made fully functional by David C. Stauffer in March 2019.
    #.  Wrapped to the generic do everything version by David C. Stauffer in March 2021.

    Examples
    --------
    >>> from dstauffman.plotting import make_quaternion_plot
    >>> from dstauffman.aerospace import qrot
    >>> import numpy as np
    >>> description = "Attitude"
    >>> time = np.arange(11)
    >>> quat_one = qrot(3, 0.01 * time)
    >>> quat_two = qrot(3, 0.01 * time + 50e-6)
    >>> figs, err = make_quaternion_plot(description, time, time, quat_one, quat_two, name_one="Truth", \
    ...     name_two="Estimate", second_units="micro", return_err=True)
    >>> print(np.round(1e6 * err["mag"], 3))
    [50.]

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    diff_type = "quat_comp" if plot_components else "quat_mag"
    if isinstance(single_lines, bool) and single_lines:
        diff_type = "quat_all"
    if not isinstance(single_lines, bool) and single_lines[1]:
        diff_type = "quat_all"
    return make_difference_plot(  # type: ignore[call-overload, misc, no-any-return]
        description=description,
        time_one=time_one,
        data_one=quat_one,
        time_two=time_two,
        data_two=quat_two,
        name_one=name_one,
        name_two=name_two,
        elements=("X", "Y", "Z", "S"),
        units="rad",
        time_units=time_units,
        start_date=start_date,
        rms_xmin=rms_xmin,
        rms_xmax=rms_xmax,
        disp_xmin=disp_xmin,
        disp_xmax=disp_xmax,
        single_lines=single_lines,
        make_subplots=make_subplots,
        colormap=ColorMap(COLOR_LISTS["quat_comp"]),
        use_mean=use_mean,
        plot_zero=plot_zero,
        show_rms=show_rms,
        legend_loc=legend_loc,
        show_extra=show_extra,
        second_units=second_units,
        leg_scale=leg_scale,
        tolerance=tolerance,
        return_err=return_err,
        data_as_rows=data_as_rows,
        extra_plotter=extra_plotter,
        use_zoh=use_zoh,
        label_vert_lines=label_vert_lines,
        use_datashader=use_datashader,
        fig_ax=fig_ax,
        diff_type=diff_type,
    )


# %% Functions - make_error_bar_plot
def make_error_bar_plot(
    description: str,
    time: _Times,
    data: _Data,
    mins: _N | _M,
    maxs: _N | _M,
    *,
    name: str = "",
    elements: list[str] | tuple[str, ...] | None = None,
    units: str = "",
    time_units: str = "sec",
    start_date: str = "",
    rms_xmin: _Time = -inf,
    rms_xmax: _Time = inf,
    disp_xmin: _Time = -inf,
    disp_xmax: _Time = inf,
    single_lines: bool = False,
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool = False,
    plot_zero: bool = False,
    show_rms: bool = True,
    legend_loc: str = "best",
    second_units: _SecUnits = None,
    leg_scale: _SecUnits = None,
    ylabel: str | list[str] | None = None,
    ylims: tuple[int, int] | tuple[float, float] | None = None,
    data_as_rows: bool = True,
    extra_plotter: ExtraPlotter | None = None,
    use_zoh: bool = False,
    label_vert_lines: bool = True,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None = None,
) -> Figure:
    r"""
    Generic plotting routine to make error bars.

    Parameters
    ----------
    description : str
        Name of the data being plotted, used as the plot title and window name
    time : array_like, or list of array_like
        Time vector, or a list with a time vector for each channel
    data : array_like, or list of array_like
        Data to plot, as a vector, a 2D array of channels by time (see `data_as_rows`), or a list of vectors
    mins : ndarray
        Minimum value for each data point, as an array like data, or a vector to use for all the channels
    maxs : ndarray
        Maximum value for each data point, as an array like data, or a vector to use for all the channels
    name : str, optional
        Name to put before the elements in the legend
    elements : list of str, optional
        Name of each channel, default is "Channel 1", "Channel 2", etc.
    units : str, optional
        Units of the data
    time_units : str, optional, default is "sec"
        Units of the time vector, use "datetime" or "numpy" for dates
    start_date : str, optional
        Text to put after the time units on the X axis, usually the date of time zero
    rms_xmin : float or datetime, optional
        Initial time to include in the RMS (or mean) calculation
    rms_xmax : float or datetime, optional
        Final time to include in the RMS (or mean) calculation
    disp_xmin : float or datetime, optional
        Initial time to display
    disp_xmax : float or datetime, optional
        Final time to display
    single_lines : bool, optional, default is False
        Whether to plot each channel on its own axis
    colormap : str or matplotlib.colors.Colormap, optional
        Colors to use for the channels
    use_mean : bool, optional, default is False
        Whether to use the mean instead of the RMS in the legend
    plot_zero : bool, optional, default is False
        Whether to always include zero on the Y axis
    show_rms : bool, optional, default is True
        Whether to calculate the RMS (or mean) and show it in the legend
    legend_loc : str, optional, default is "best"
        Location of the legend, use "none" to not have one
    second_units : str, float or (str, float), optional
        Units for a second Y axis, as a metric prefix like "micro", a scale factor, or a new label and scale factor
    leg_scale : str, float or (str, float), optional
        Units for the values in the legend, with the same options as `second_units`, which is what it uses by default
    ylabel : str or list of str, optional
        Label for the Y axis, or for each axis, default is to build it from the description and units
    ylims : (float, float), optional
        Limits for the Y axis
    data_as_rows : bool, optional, default is True
        Whether each row of a 2D array is a channel, otherwise each column is
    extra_plotter : callable, optional
        Function to add more information to the plots, called as `extra_plotter(fig=fig, ax=ax)`, see `ExtraPlotter`
    use_zoh : bool, optional, default is False
        Whether to hold each value until the next point (zero-order hold), instead of connecting them with sloped lines
    label_vert_lines : bool, optional, default is True
        Whether to include the vertical lines for the RMS start and stop times in the legend
    fig_ax : tuple of (fig, ax) tuples, optional
        Existing figures and axes to use, with one pair for each channel

    Returns
    -------
    fig : class matplotlib.Figure
        figure handle

    Raises
    ------
    AssertionError
        If the number of elements doesn't match the number of channels, or the data has more than two dimensions

    Notes
    -----
    #.  Written by David C. Stauffer in MATLAB in October 2011, updated in 2018.
    #.  Ported to Python by David C. Stauffer in March 2019.
    #.  Made fully functional by David C. Stauffer in April 2020.
    #.  Wrapped to the generic do everything version by David C. Stauffer in March 2021

    Examples
    --------
    >>> from dstauffman.plotting import make_error_bar_plot
    >>> import numpy as np
    >>> description = "Measured Angle"
    >>> time = np.arange(11)
    >>> data = np.vstack((np.sin(time), np.cos(time)))
    >>> mins = data - 0.1
    >>> maxs = data + 0.3
    >>> fig = make_error_bar_plot(description, time, data, mins, maxs, elements=["X", "Y"], units="rad")

    Close plot
    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)

    """
    # hard-coded values
    return_err = False  # TODO: remove this restriction

    # build lists of time and data
    times, datum = _make_time_and_data_lists(time, data, data_as_rows=data_as_rows)
    num_channels = len(times)
    time_is_date = len(times) > 0 and is_datetime(times[0])

    # optional inputs
    if elements is None:
        elements = [f"Channel {i + 1}" for i in range(num_channels)]
    if len(elements) != num_channels:
        raise AssertionError(f"The given elements need to match the data sizes, got {num_channels} and {len(elements)}.")

    # build RMS indices
    if show_rms or return_err:
        ix = _build_indices(times, rms_xmin, rms_xmax)

    # create a colormap
    cm = ColorMap(colormap=colormap, num_colors=num_channels)

    # calculate the rms (or mean) values
    if show_rms or return_err:
        data_func, func_name = _calc_rms(datum, ix["one"], use_mean=use_mean)

    # unit conversion value
    new_units, unit_conv, leg_units, leg_conv = _get_units(units, second_units, leg_scale)

    # plotting options
    plot_func = _plot_zoh if use_zoh else _plot_linear
    symbol = ".-"

    # extra errorbar calculations
    if mins.ndim == 1:
        err_neg = [data - mins for data in datum]
    elif data_as_rows:
        err_neg = [data - mins[i, :] for i, data in enumerate(datum)]
    else:
        err_neg = [data - mins[:, i] for i, data in enumerate(datum)]
    if maxs.ndim == 1:
        err_pos = [maxs - data for data in datum]
    elif data_as_rows:
        err_pos = [maxs[i, :] - data for i, data in enumerate(datum)]
    else:
        err_pos = [maxs[:, i] - data for i, data in enumerate(datum)]

    # build labels
    ylabels = _get_ylabels(num_channels, ylabel, elements=elements, single_lines=single_lines, description=description, units=units)  # fmt: skip

    if fig_ax is None:
        # get the number of figures and axes to make
        num_figs = 1
        num_rows = num_channels if single_lines else 1
        num_cols = 1
        fig_ax = _create_figure(num_figs, num_rows, num_cols, description=description)
        if not single_lines:
            fig_ax = fig_ax * num_channels
    assert fig_ax is not None
    assert len(fig_ax) == num_channels, "Expecting a (figure, axes) pair for each channel in data."
    fig = fig_ax[0][0]
    ax = [f_a[1] for f_a in fig_ax] if single_lines else [fig_ax[0][1]]

    for i, ((_, this_axes), this_time, this_data, this_err_neg, this_err_pos, this_ylabel) in enumerate(zip(fig_ax, times, datum, err_neg, err_pos, ylabels)):  # fmt: skip
        this_label = f"{name} {elements[i]}" if name else f"{elements[i]}"
        if show_rms:
            value = _LEG_FORMAT.format(leg_conv * data_func[i])
            if leg_units:
                this_label += f" ({func_name}: {value} {leg_units})"
            else:
                this_label += f" ({func_name}: {value})"
        this_color = cm.get_color(i)
        plot_func(
            this_axes,
            this_time,
            this_data,
            symbol,
            markersize=4,
            markerfacecolor="none",
            label=this_label,
            color=this_color,
            zorder=3,
        )
        # plot error bars
        this_yerr = np.vstack([this_err_neg, this_err_pos])
        this_axes.errorbar(
            this_time,
            this_data,
            yerr=this_yerr,
            color="None",
            ecolor=cm.get_color(i),
            zorder=5,
            capsize=2,
        )
        xlim = _label_x(this_axes, disp_xmin, disp_xmax, time_is_date, time_units, start_date)
        zoom_ylim(this_axes, t_start=xlim[0], t_final=xlim[1])
        if plot_zero:
            show_zero_ylim(this_axes)
        if ylims is not None:
            this_axes.set_ylim(ylims)
        if i == 0:
            this_axes.set_title(description)
        if bool(this_ylabel):
            this_axes.set_ylabel(this_ylabel)
            this_axes.grid(True)
            # optionally add second Y axis
            plot_second_units_wrapper(this_axes, (new_units, unit_conv))
            # plot RMS lines
            if show_rms:
                vert_labels = None if not use_mean else ["Mean Start Time", "Mean Stop Time"]
                plot_vert_lines(this_axes, ix["pts"], show_in_legend=label_vert_lines, labels=vert_labels)  # type: ignore[arg-type]

    if single_lines:
        fig.supylabel(description)

    # plot any extra information through a generic callable
    if extra_plotter is not None:
        extra_plotter(fig=fig, ax=ax)

    # add legend at the very end once everything has been done
    if legend_loc.lower() != "none":
        for this_axes in ax:
            this_axes.legend(loc=legend_loc)  # type: ignore[call-overload]

    return fig


# %% Functions - make_bar_plot
def make_bar_plot(
    description: str,
    time: _Times,
    data: _Data,
    *,
    name: str = "",
    elements: list[str] | tuple[str, ...] | None = None,
    units: str = "",
    time_units: str = "sec",
    start_date: str = "",
    rms_xmin: _Time = -inf,
    rms_xmax: _Time = inf,
    disp_xmin: _Time = -inf,
    disp_xmax: _Time = inf,
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool = True,
    plot_zero: bool = False,
    show_rms: bool = True,
    ignore_empties: bool = False,
    legend_loc: str = "best",
    second_units: _SecUnits = None,
    ylabel: str | list[str] | None = None,
    ylims: tuple[int, int] | tuple[float, float] | None = None,
    data_as_rows: bool = True,
    extra_plotter: ExtraPlotter | None = None,
    label_vert_lines: bool = True,
    fig_ax: tuple[Figure, Axes] | None = None,
) -> Figure:
    r"""
    Plots a filled bar chart, using methods optimized for larger data sets.

    Parameters
    ----------
    description : str
        Name of the data being plotted, used as the plot title and window name
    time : array_like, or list of array_like
        Time vector, or a list with a time vector for each channel, which must all be the same
    data : array_like, or list of array_like
        Data to stack, usually as percentages that add up to 100, from a vector, a 2D array of channels by time (see
        `data_as_rows`), or a list of vectors
    name : str, optional
        Name to put before the elements in the legend
    elements : list of str, optional
        Name of each channel, default is "Channel 1", "Channel 2", etc.
    units : str, optional
        Units of the data
    time_units : str, optional, default is "sec"
        Units of the time vector, use "datetime" or "numpy" for dates
    start_date : str, optional
        Text to put after the time units on the X axis, usually the date of time zero
    rms_xmin : float or datetime, optional
        Initial time to include in the RMS (or mean) calculation
    rms_xmax : float or datetime, optional
        Final time to include in the RMS (or mean) calculation
    disp_xmin : float or datetime, optional
        Initial time to display
    disp_xmax : float or datetime, optional
        Final time to display
    colormap : str or matplotlib.colors.Colormap, optional
        Colors to use for the channels
    use_mean : bool, optional, default is True
        Whether to use the mean instead of the RMS in the legend
    plot_zero : bool, optional, default is False
        Whether to always include zero on the Y axis
    show_rms : bool, optional, default is True
        Whether to calculate the RMS (or mean) and show it in the legend
    ignore_empties : bool, optional, default is False
        Whether to leave out any channels that contain only zeros or only NaNs
    legend_loc : str, optional, default is "best"
        Location of the legend, use "none" to not have one
    second_units : str, float or (str, float), optional
        Units for a second Y axis, as a metric prefix like "micro", a scale factor, or a new label and scale factor
    ylabel : str or list of str, optional
        Label for the Y axis, or for each axis, default is to build it from the description and units
    ylims : (float, float), optional
        Limits for the Y axis, default is from 0 to 100
    data_as_rows : bool, optional, default is True
        Whether each row of a 2D array is a channel, otherwise each column is
    extra_plotter : callable, optional
        Function to add more information to the plots, called as `extra_plotter(fig=fig, ax=ax)`, see `ExtraPlotter`
    label_vert_lines : bool, optional, default is True
        Whether to include the vertical lines for the RMS start and stop times in the legend
    fig_ax : (fig, ax) tuple, optional
        Existing figure and axis to use

    Returns
    -------
    fig : class matplotlib.Figure
        figure handle

    Raises
    ------
    AssertionError
        If the number of elements doesn't match the number of channels, or the data has more than two dimensions
    ValueError
        If there is no data to plot, or if the channels have different time vectors

    Notes
    -----
    #.  Written by David C. Stauffer in March 2021.
    #.  Any NaNs are treated as zeros when stacking the channels.

    Examples
    --------
    >>> from dstauffman.plotting import make_bar_plot
    >>> import numpy as np
    >>> description = "Time in Each Mode"
    >>> time = np.arange(5)
    >>> data = np.array([[80.0, 70.0, 60.0, 50.0, 40.0], [20.0, 25.0, 30.0, 35.0, 40.0], [0.0, 5.0, 10.0, 15.0, 20.0]])
    >>> fig = make_bar_plot(description, time, data, elements=["Normal", "Standby", "Off"], units="%")

    Close plot
    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)

    """
    # hard-coded values
    return_err = False  # TODO: remove this restriction
    leg_scale = ("%", 1.0)

    # check for valid data
    if ignore_plot_data(data, ignore_empties):
        raise ValueError("You must have some data to plot.")

    # build lists of time and data
    times, datum = _make_time_and_data_lists(time, data, data_as_rows=data_as_rows)
    num_channels = len(times)
    time_is_date = len(times) > 0 and is_datetime(times[0])

    # optional inputs
    if elements is None:
        elements = [f"Channel {i + 1}" for i in range(num_channels)]
    if len(elements) != num_channels:
        raise AssertionError(f"The given elements need to match the data sizes, got {num_channels} and {len(elements)}.")

    # the channels are stacked on each other, so they must have the same times
    if any(this_time is not times[0] and not np.array_equal(this_time, times[0]) for this_time in times):
        raise ValueError("Every channel must use the same time vector to be able to stack them.")

    # build RMS indices
    if show_rms or return_err:
        ix = _build_indices(times, rms_xmin, rms_xmax)

    # create a colormap
    cm = ColorMap(colormap=colormap, num_colors=num_channels)

    # calculate the rms (or mean) values
    if show_rms or return_err:
        data_func, func_name = _calc_rms(datum, ix["one"], use_mean=use_mean)

    # unit conversion value
    new_units, unit_conv, leg_units, leg_conv = _get_units(units, second_units, leg_scale)

    # extra bar calculations
    last = np.zeros_like(datum[0])
    bottoms = [last]
    for this_data in datum:
        # purposely don't modify last inplace, you want a copy to append to bottoms
        # treat any NaNs as zeros, so that they don't affect the channels stacked on top of this one
        last = last + np.ma.masked_invalid(this_data).filled(0)
        bottoms.append(last)

    # build labels
    ylabels = _get_ylabels(num_channels, ylabel, elements=elements, single_lines=False, description=description, units=units)[::-1]  # fmt: skip

    if fig_ax is None:
        fig_ax = _create_figure(1, 1, 1, description=description)[0]
    assert fig_ax is not None
    fig, ax = fig_ax

    for i in reversed(range(num_channels)):
        this_ylabel = ylabels[i]
        this_label = f"{name} {elements[i]}" if name else f"{elements[i]}"
        if show_rms:
            value = _LEG_FORMAT.format(leg_conv * data_func[i])
            if leg_units:
                this_label += f" ({func_name}: {value} {leg_units})"
            else:
                this_label += f" ({func_name}: {value})"
        if not ignore_plot_data(datum[i], ignore_empties):
            # Note: The performance of ax.bar is really slow with large numbers of bars (>20), so
            # fill_between is a better alternative
            ax.fill_between(
                times[i],
                bottoms[i],
                bottoms[i + 1],
                step="mid",
                label=this_label,
                color=cm.get_color(i),
                edgecolor="none",
            )
        if i == 0:
            _label_x(ax, disp_xmin, disp_xmax, time_is_date, time_units, start_date)
            ax.set_ylim(0, 100)
            if plot_zero:
                show_zero_ylim(ax)
            if ylims is not None:
                ax.set_ylim(ylims)
            ax.set_title(description)
            if bool(this_ylabel):
                ax.set_ylabel(this_ylabel)
                ax.grid(True)
                # optionally add second Y axis
                plot_second_units_wrapper(ax, (new_units, unit_conv))
                # plot RMS lines
                if show_rms:
                    vert_labels = None if not use_mean else ["Mean Start Time", "Mean Stop Time"]
                    plot_vert_lines(ax, ix["pts"], show_in_legend=label_vert_lines, labels=vert_labels)  # type: ignore[arg-type]

    # plot any extra information through a generic callable
    if extra_plotter is not None:
        extra_plotter(fig=fig, ax=[ax])

    # add legend at the very end once everything has been done
    if legend_loc.lower() != "none":
        ax.legend(loc=legend_loc)  # type: ignore[call-overload]

    return fig


# %% Functions - make_categories_plot
def make_categories_plot(  # noqa: C901
    description: str,
    time: _Times | None,
    data: _Data | None,
    cats: Iterable[Any],
    *,
    cat_names: dict[Any, str] | None = None,
    name: str = "",
    elements: list[str] | tuple[str, ...] | None = None,
    units: str = "",
    time_units: str = "sec",
    start_date: str = "",
    rms_xmin: _Time = -inf,
    rms_xmax: _Time = inf,
    disp_xmin: _Time = -inf,
    disp_xmax: _Time = inf,
    make_subplots: bool = True,
    single_lines: bool = False,
    colormap: _CM | None = DEFAULT_COLORMAP,
    use_mean: bool = False,
    plot_zero: bool = False,
    show_rms: bool = True,
    legend_loc: str = "best",
    second_units: _SecUnits = None,
    leg_scale: _SecUnits = None,
    ylabel: str | list[str] | None = None,
    ylims: tuple[int, int] | tuple[float, float] | None = None,
    data_as_rows: bool = True,
    use_zoh: bool = False,
    label_vert_lines: bool = True,
    extra_plotter: ExtraPlotter | None = None,
    use_datashader: bool = False,
    fig_ax: tuple[tuple[Figure, Axes], ...] | None = None,
) -> _Figs:
    r"""
    Data versus time plotting routine when grouped into categories.

    Parameters
    ----------
    description : str
        Name of the data being plotted, used as the plot title and window name
    time : array_like
        Time vector
    data : array_like, or list of array_like
        Data to plot, as a vector, a 2D array of channels by time (see `data_as_rows`), or a list of vectors
    cats : array_like
        Category of each point in time
    cat_names : dict, optional
        Name of each category, default is "Status=" plus the value
    name : str, optional
        Name to put before the elements in the legend
    elements : list of str, optional
        Name of each channel, default is "Channel 1", "Channel 2", etc.
    units : str, optional
        Units of the data
    time_units : str, optional, default is "sec"
        Units of the time vector, use "datetime" or "numpy" for dates
    start_date : str, optional
        Text to put after the time units on the X axis, usually the date of time zero
    rms_xmin : float or datetime, optional
        Initial time to include in the RMS (or mean) calculation
    rms_xmax : float or datetime, optional
        Final time to include in the RMS (or mean) calculation
    disp_xmin : float or datetime, optional
        Initial time to display
    disp_xmax : float or datetime, optional
        Final time to display
    make_subplots : bool, optional, default is True
        Whether to put all the channels on one figure, instead of using separate ones
    single_lines : bool, optional, default is False
        Whether to plot each category on its own axis
    colormap : str or matplotlib.colors.Colormap, optional
        Colors to use for the channels
    use_mean : bool, optional, default is False
        Whether to use the mean instead of the RMS in the legend
    plot_zero : bool, optional, default is False
        Whether to always include zero on the Y axis
    show_rms : bool, optional, default is True
        Whether to calculate the RMS (or mean) for each category and show it in the legend
    legend_loc : str, optional, default is "best"
        Location of the legend, use "none" to not have one
    second_units : str, float or (str, float), optional
        Units for a second Y axis, as a metric prefix like "micro", a scale factor, or a new label and scale factor
    leg_scale : str, float or (str, float), optional
        Units for the values in the legend, with the same options as `second_units`, which is what it uses by default
    ylabel : str or list of str, optional
        Label for the Y axis, or for each axis, default is to build it from the description and units
    ylims : (float, float), optional
        Limits for the Y axis
    data_as_rows : bool, optional, default is True
        Whether each row of a 2D array is a channel, otherwise each column is
    use_zoh : bool, optional, default is False
        Whether to hold each value until the next point (zero-order hold), instead of connecting them with sloped lines
    label_vert_lines : bool, optional, default is True
        Whether to include the vertical lines for the RMS start and stop times in the legend
    extra_plotter : callable, optional
        Function to add more information to the plots, called as `extra_plotter(fig=fig, ax=ax)`, see `ExtraPlotter`
    use_datashader : bool, optional, default is False
        Whether to use datashader when there are more than 2000 points
    fig_ax : tuple of (fig, ax) tuples, optional
        Existing figures and axes to use, with a pair for each category of each channel

    Returns
    -------
    figs : list of class matplotlib.Figure
        Figure handles

    Raises
    ------
    AssertionError
        If the number of elements doesn't match the number of channels, or the data has more than two dimensions

    Notes
    -----
    #.  Written by David C. Stauffer in May 2020.
    #.  Wrapped to the generic do everything version by David C. Stauffer in March 2021.

    Examples
    --------
    >>> from dstauffman.plotting import make_categories_plot
    >>> import numpy as np
    >>> description = "Innovations"
    >>> time = np.arange(100)
    >>> data = np.vstack((np.sin(time), np.cos(time)))
    >>> cats = np.ones(100, dtype=int)
    >>> cats[40:50] = 0
    >>> cat_names = {0: "rejected", 1: "accepted"}
    >>> figs = make_categories_plot(description, time, data, cats, cat_names=cat_names, elements=["X", "Y"], units="m")

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # hard-coded defaults
    datashader_pts = 2000  # Plot this many points on top of datashader plots, or skip if fewer exist

    # build lists of time and data
    times, datum = _make_time_and_data_lists(time, data, data_as_rows=data_as_rows)
    num_channels = len(times)
    time_is_date = len(times) > 0 and is_datetime(times[0])

    # check for valid data
    if not datum:
        logger.log(LogLevel.L5, 'No categories data was provided, so no plot was generated for "%s".', description)
        return []

    # optional inputs
    if elements is None:
        elements = [f"Channel {i + 1}" for i in range(num_channels)]
    if len(elements) != num_channels:
        raise AssertionError(f"The given elements need to match the data sizes, got {num_channels} and {len(elements)}.")

    # build RMS indices
    if show_rms:
        ix = _build_indices(times, rms_xmin, rms_xmax)

    # create a colormap
    cm = ColorMap(colormap=colormap, num_colors=3 * num_channels)

    # Category calculations
    unique_cats = set(cats)
    num_cats = len(unique_cats)
    if cat_names is None:
        cat_names = {}
    # Add any missing dictionary values
    for x in unique_cats:
        if x not in cat_names:
            cat_names[x] = "Status=" + str(x)
    ordered_cats = [x for x in cat_names if x in unique_cats]
    cat_keys = np.array(list(cat_names.keys()), dtype=int)

    # calculate the rms (or mean) values
    if show_rms:
        data_func = {}
        for cat in ordered_cats:
            # TODO: handle isinstance(cats, list) case
            ix_cat = cats == cat
            this_datum = [data[ix_cat] for data in datum]
            temp_ix_one = [i[ix_cat] for i in ix["one"]]
            data_func[cat], func_name = _calc_rms(this_datum, temp_ix_one, use_mean=use_mean)

    # unit conversion value
    new_units, unit_conv, leg_units, leg_conv = _get_units(units, second_units, leg_scale)

    # plotting options
    plot_func = _plot_zoh if use_zoh else _plot_linear

    # get labels
    ylabels = _get_ylabels(num_channels, ylabel, elements=elements, single_lines=True, description=description, units=units)

    if fig_ax is None:
        # get the figure titles
        if single_lines:
            titles = [f"{description} {e} {cat_names[cat]}" for e in elements for cat in ordered_cats]
        else:
            titles = [f"{description} {e}" for e in elements]
        # get the number of figures and axes to make
        if make_subplots:
            num_figs = 1
            num_rows = num_channels
            num_cols = num_cats if single_lines else 1
        else:
            num_figs = num_channels * num_cats if single_lines else num_channels
            num_cols = 1
            num_rows = 1
        fig_ax = _create_figure(num_figs, num_rows, num_cols, description=description)
        assert fig_ax is not None
        if single_lines and make_subplots:
            # reorder from column-wise to have one row per channel and one column per category
            fig_ax = tuple(fig_ax[j * num_channels + i] for i in range(num_channels) for j in range(num_cats))
        if make_subplots:
            figs = [fig_ax[0][0]]
            axes = [[ax for _, ax in fig_ax]]
        else:
            figs = [fig for fig, _ in fig_ax]
            axes = [fig.axes[0:1] for fig in figs]
        if not single_lines:
            fig_ax = tuple(item for temp in fig_ax for item in [temp] * num_cats)
        for fig, title in zip(figs, titles):
            assert fig.canvas.manager is not None
            fig.canvas.manager.set_window_title(title)

    # Primary plot
    datashaders: list[_DataShaders] = []
    for i, (this_time, this_data, this_ylabel) in enumerate(zip(times, datum, ylabels)):
        this_label = f"{name} {elements[i]}" if name else f"{elements[i]}"
        this_axes = fig_ax[i * num_cats][1]
        # plot the full underlying line once
        if not use_datashader or this_time.size <= datashader_pts:
            plot_func(this_axes, this_time, this_data, ":", label="", color="xkcd:slate", linewidth=1, zorder=2)  # type: ignore[arg-type]
        # plot the data with this category value
        for j, cat in enumerate(ordered_cats):
            _, sub_axes = fig_ax[i * num_cats + j]
            this_cat_name = cat_names[cat]
            if show_rms:
                value = _LEG_FORMAT.format(leg_conv * data_func[cat][i])
                if leg_units:
                    cat_label = f"{this_label} {this_cat_name} ({func_name}: {value} {leg_units})"
                else:
                    cat_label = f"{this_label} {this_cat_name} ({func_name}: {value})"
            else:
                cat_label = f"{this_label} {this_cat_name}"
            this_cats = cats == cat
            # Note: Use len(cat_keys) here instead of num_cats so that potentially missing categories
            # won't mess up the color scheme by skipping colors
            this_cat_ix = np.argmax(cat == cat_keys)
            this_color = cm.get_color(i * len(cat_keys) + this_cat_ix)
            lines = _draw_lines(datashaders, this_time[this_cats], this_data[this_cats], plot_func, sub_axes, symbol=".",
                markersize=6, markerfacecolor=this_color, color=this_color, label=cat_label, zorder=3, use_datashader=use_datashader)  # fmt: skip
            if bool(lines):
                lines[0].set_linestyle("none" if bool(datashaders) or not single_lines else "-")
        subs = [fig_ax[i * num_cats + j][1] for j in range(num_cats)] if single_lines else [this_axes]
        for sub in subs:
            xlim = _label_x(sub, disp_xmin, disp_xmax, time_is_date, time_units, start_date)
            zoom_ylim(sub, t_start=xlim[0], t_final=xlim[1])
            if plot_zero:
                show_zero_ylim(sub)
            if ylims is not None:
                sub.set_ylim(ylims)
        if i == 0:
            this_axes.set_title(description)
        if bool(this_ylabel) or single_lines:
            for sub in subs:
                sub.set_ylabel(this_ylabel)
                sub.grid(True)
                # optionally add second Y axis
                plot_second_units_wrapper(sub, (new_units, unit_conv))
                # plot RMS lines
                if show_rms:
                    vert_labels = None if not use_mean else ["Mean Start Time", "Mean Stop Time"]
                    plot_vert_lines(sub, ix["pts"], show_in_legend=label_vert_lines, labels=vert_labels)  # type: ignore[arg-type]

    if single_lines:
        figs[0].supylabel(description)

    # plot any extra information through a generic callable
    if extra_plotter is not None:
        for fig, ax in zip(figs, axes):
            extra_plotter(fig=fig, ax=ax)

    # add legend at the very end once everything has been done
    if legend_loc.lower() != "none":
        for ax in axes:
            for this_axes in ax:
                this_axes.legend(loc=legend_loc)  # type: ignore[call-overload]

    return figs


# %% make_connected_sets
def make_connected_sets(
    description: str,
    points: _M,
    innovs: _M | None,
    *,
    color_by: str = "none",
    hide_innovs: bool = False,
    center_origin: bool = False,
    legend_loc: str = "best",
    units: str = "",
    mag_ratio: float | None = None,
    leg_scale: _SecUnits = "unity",
    colormap: str | ColorMap | None = None,
    use_datashader: bool = False,
    add_quiver: bool = False,
    quiver_scale: float | None = None,
    fig_ax: tuple[Figure, Axes] | None = None,
) -> Figure:
    r"""
    Plots two sets of X-Y pairs, with lines drawn between them.

    Parameters
    ----------
    description : str
        Plot description
    points : (2, N) ndarray
        Focal plane sightings
    innovs : (2, N) ndarray
        Innovations (implied to be in focal plane frame)
    hide_innovs : bool, optional, default is False
        Whether to hide the innovations and only show the sightings
    color_by : str
        How to color the innovations, "none" for same color, "magnitude" to color by innovation
        magnitude, or "direction" to color by polar direction
    center_origin : bool, optional, default is False
        Whether to center the origin in the plot
    legend_loc : str, optional, default is "best"
        Location of the legend in the plot
    units : str, optional
        Units to label on the plot
    mag_ratio : float, optional
        Percentage highest innovation magnitude to use, typically 0.95-1.0, but lets you exclude
        outliers that otherwise make the colorbar less useful
    leg_scale : str, optional, default is "unity"
        Amount to scale the colorbar legend
    colormap : str, optional
        Name to use instead of the default colormaps, which depend on the mode. If all the points are the same color, then
        this can also be the name of a color, otherwise it uses the first color in the colormap
    use_datashader : bool, optional, default is False
        Whether to use datashader to calculate colors by pixels for large datasets
    add_quiver : bool, optional, default is False
        Whether to add matplotlib quiver lines to the plot, which needs innovations
    quiver_scale : float, optional
        quiver line scale factor
    fig_ax : (fig, ax) tuple, optional
        Figure and axis to use, otherwise create new ones

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle

    Raises
    ------
    ValueError
        If color_by is not one of the allowed options, or if adding quiver lines without any innovations

    Examples
    --------
    >>> from dstauffman.plotting import make_connected_sets
    >>> import numpy as np
    >>> description = "Focal Plane Sightings"
    >>> points = np.array([[0.1, 0.6, 0.7], [1.1, 1.6, 1.7]])
    >>> innovs = 5*np.array([[0.01, 0.02, 0.03], [-0.01, -0.015, -0.01]])
    >>> fig = make_connected_sets(description, points, innovs)

    >>> prng = np.random.default_rng()
    >>> points2 = 2 * prng.uniform(-1.0, 0.0, (2, 100))
    >>> innovs2 = 0.1 * prng.normal(size=points2.shape)
    >>> fig2 = make_connected_sets(description, points2, innovs2, color_by="direction")

    >>> fig3 = make_connected_sets(description, points2, innovs2, color_by="magnitude", \
    ...     leg_scale="milli", units="m")

    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)
    >>> plt.close(fig2)
    >>> plt.close(fig3)

    """
    # hard-coded defaults
    datashader_pts = 2000  # Plot this many points on top of datashader plots, or skip if fewer exist
    colors_meas = "xkcd:black"
    null_options = {"none", "density"}

    # calculations
    if add_quiver and innovs is None:
        raise ValueError("You must have innovations to be able to add the quiver lines.")
    if innovs is None:
        assert color_by in null_options, 'If no innovations are given, then you must color by "none" or "density".'
        plot_innovs = False
    elif hide_innovs:
        plot_innovs = False
    else:
        plot_innovs = True
        predicts = points - innovs
    datashaders: list[_DataShaders] = []

    # get index to subset of points for datashading
    if use_datashader:
        assert HAVE_PANDAS and HAVE_DS, "You must have pandas and datashader to run datashader plots."  # noqa: PT018
        if points.shape[1] < datashader_pts:
            ix = np.arange(points.shape[1])
        else:
            ix = np.round(np.linspace(0, points.shape[1] - 1, datashader_pts // 10)).astype(int)
            # include the mins and maxes in both axes
            ix_xmin = np.argmin(points[0, :])
            ix_xmax = np.argmax(points[0, :])
            ix_ymin = np.argmin(points[1, :])
            ix_ymax = np.argmax(points[1, :])
            ix = np.union1d(ix, np.array([ix_xmin, ix_xmax, ix_ymin, ix_ymax]))
            if plot_innovs:
                ix_xmin = np.argmin(predicts[0, :])
                ix_xmax = np.argmax(predicts[0, :])
                ix_ymin = np.argmin(predicts[1, :])
                ix_ymax = np.argmax(predicts[1, :])
                ix = np.union1d(ix, np.array([ix_xmin, ix_xmax, ix_ymin, ix_ymax]))
    else:
        ix = np.arange(points.shape[1])

    # color options
    colors_line: str | ColorMap | tuple[Any, ...]
    colors_pred: str | ColorMap | tuple[Any, ...]
    ds_value: _N | None
    # fmt: off
    if color_by in null_options:
        colors_line = "xkcd:red"
        ds_color    = "xkcd:blue"
        if colormap is None:
            colors_pred = "xkcd:blue"
        elif is_color_like(colormap):
            colors_pred = colormap
            ds_color    = colormap  # type: ignore[assignment]
        else:
            single_cmap = colormap if isinstance(colormap, ColorMap) else ColorMap(colormap, low=0, high=1)
            colors_pred = (single_cmap.get_color(0),)
            if color_by == "density" and isinstance(colormap, str):
                ds_color = colormap
        if color_by == "none":
            extra_text = ""
            ds_value   = np.zeros(points.shape[1])
        else:
            extra_text = " (Colored by Density)"
            ds_value   = None
        ds_low      = None
        ds_high     = None
    elif color_by == "direction":
        polar_ang   = RAD2DEG * np.arctan2(innovs[1, :], innovs[0, :])  # type: ignore[index]
        innov_cmap  = ColorMap("hsv" if colormap is None else colormap, low=-180, high=180)  # hsv or twilight?
        colors_line = tuple(innov_cmap.get_color(x) for x in polar_ang[ix])
        colors_pred = colors_line
        extra_text  = " (Colored by Direction)"
        ds_value    = polar_ang
        ds_low      = -180
        ds_high     = 180
        ds_color = "hsv" if not isinstance(colormap, str) else colormap
    elif color_by == "magnitude":
        (new_units, unit_conv) = get_unit_conversion(leg_scale, units)
        innov_mags = unit_conv * np.sqrt(np.sum(innovs**2, axis=0))  # type: ignore[operator]  # ty: ignore[unsupported-operator]
        sorted_innovs = np.sort(innov_mags[~np.isnan(innov_mags)])
        if sorted_innovs.size == 0:
            max_innov = 0.0
        elif mag_ratio is None:
            max_innov = sorted_innovs[-1]
        else:
            max_innov = sorted_innovs[max(int(np.ceil(mag_ratio * sorted_innovs.size)) - 1, 0)]
        innov_cmap  = ColorMap(colormap="autumn_r" if colormap is None else colormap, low=0, high=max_innov)
        colors_line = tuple(innov_cmap.get_color(x) for x in innov_mags[ix])
        colors_pred = colors_line
        extra_text  = " (Colored by Magnitude)"
        ds_value    = innov_mags
        ds_low      = 0
        ds_high     = max_innov  # type: ignore[assignment]
        ds_color    = "autumn_r" if not isinstance(colormap, str) else colormap
    else:
        raise ValueError(f'Unexpected value for color_by of "{color_by}"')
    # fmt: on

    # create figure and axes (needs to be done before building datashader information)
    if fig_ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
    else:
        fig, ax = fig_ax
    assert fig.canvas.manager is not None
    if (sup := fig._suptitle) is None:  # type: ignore[attr-defined]  # pylint: disable=protected-access  # noqa: SLF001
        fig.canvas.manager.set_window_title(description + extra_text)
    else:
        fig.canvas.manager.set_window_title(sup.get_text())

    # build datashader information for use later
    color_key = "color" if color_by in null_options and is_color_like(ds_color) else "colormap"
    if use_datashader and points.shape[1] >= datashader_pts:
        datashaders.append(
            {
                "time": points[0, :],
                "data": points[1, :],
                "ax": ax,
                color_key: ds_color,  # type: ignore[misc]
                "vmin": ds_low,
                "vmax": ds_high,
                "value": ds_value,
                "norm": "eq_hist",
                "aspect": "equal",
            }
        )
        if plot_innovs:
            datashaders.append(
                {"time": predicts[0, :], "data": predicts[1, :], "ax": ax, "color": "xkcd:black", "aspect": "equal"}
            )

    # populate the normal plot, potentially with a subset of points
    if plot_innovs:
        ax.plot(points[0, ix], points[1, ix], ".", color=colors_meas, label="Sighting", zorder=5)
        ax.scatter(predicts[0, ix], predicts[1, ix], c=colors_pred, marker=".", label="Predicted", zorder=8)  # type: ignore[arg-type]
        # create fake line to add to legend
        line_leg_color = colors_line if isinstance(colors_line, str) else "xkcd:black"
        ax.plot(np.nan, np.nan, "-", color=line_leg_color, label="Innov")
        # create segments
        segments = np.zeros((ix.size, 2, 2))
        segments[:, 0, :] = points[:, ix].T
        segments[:, 1, :] = predicts[:, ix].T
        lines = LineCollection(segments, colors=colors_line, zorder=3)  # type: ignore[arg-type]
        ax.add_collection(lines)
    else:
        ax.scatter(points[0, ix], points[1, ix], c=colors_pred, marker=".", label="Sighting", zorder=5)  # type: ignore[arg-type]
    if add_quiver:
        ax.quiver(points[0, ix], points[1, ix], innovs[0, ix], innovs[1, ix], color="xkcd:black", units="x", scale=quiver_scale)  # type: ignore[index]
    if color_by not in null_options:
        cbar = fig.colorbar(innov_cmap.get_smap(), ax=ax, shrink=0.9)
        cbar_units = DEGREE_SIGN if color_by == "direction" else new_units
        cbar.ax.set_ylabel("Innovation " + color_by.capitalize() + " [" + cbar_units + "]")
    ax.set_title(description + extra_text)
    ax.set_xlabel("FP X Loc [" + units + "]")  # TODO: pass in X, Y labels
    ax.set_ylabel("FP Y Loc [" + units + "]")
    ax.grid(True)
    if center_origin:
        xlims = np.max(np.abs(ax.get_xlim()))
        ylims = np.max(np.abs(ax.get_ylim()))
        ax.set_xlim(-xlims, xlims)
        ax.set_ylim(-ylims, ylims)
    ax.set_aspect("equal", "box")

    if bool(datashaders):
        add_datashaders(datashaders)
    if legend_loc.lower() != "none":
        ax.legend(loc=legend_loc)  # type: ignore[call-overload]

    return fig


# %% Unit test
if __name__ == "__main__":
    plt.ioff()
    unittest.main(module="dstauffman.tests.test_plotting_generic", exit=False)
    doctest.testmod(verbose=False)
