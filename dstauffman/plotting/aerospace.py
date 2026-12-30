r"""
Plots related to Kalman Filter analysis.

Notes
-----
#.  Written by David C. Stauffer in April 2019.

"""  # pylint: disable=too-many-lines

# %% Imports
from __future__ import annotations

import doctest
import logging
from typing import Any, Literal, NotRequired, overload, TYPE_CHECKING, TypedDict, Unpack
import unittest

from slog import LogLevel

from dstauffman import HAVE_MPL, HAVE_NUMPY, intersect, is_datetime, np_digitize
from dstauffman.aerospace import Kf, KfInnov
from dstauffman.plotting.generic import (
    make_categories_plot,
    make_connected_sets,
    make_difference_plot,
    make_quaternion_plot,
    make_time_plot,
)
from dstauffman.plotting.plotting import Opts, plot_histogram, setup_plots
from dstauffman.plotting.support import (
    ColorMap,
    ExtraPlotter,
    fig_ax_factory,
    get_nondeg_colorlists,
    get_rms_indices,
    plot_phases,
)

if HAVE_MPL:
    from matplotlib.colors import Colormap, ListedColormap
    from matplotlib.dates import date2num
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt
if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    import datetime as dt
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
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

    class _KfQuatKwargs(TypedDict):
        name_one: NotRequired[str]
        name_two: NotRequired[str]
        save_plot: NotRequired[bool]
        save_path: NotRequired[Path | None]
        time_units: NotRequired[str]
        start_date: NotRequired[str]
        rms_xmin: NotRequired[_Time]
        rms_xmax: NotRequired[_Time]
        disp_xmin: NotRequired[_Time]
        disp_xmax: NotRequired[_Time]
        make_subplots: NotRequired[bool]
        plot_components: NotRequired[bool]  # quat-only
        single_lines: NotRequired[bool]
        use_mean: NotRequired[bool]
        label_vert_lines: NotRequired[bool]
        plot_zero: NotRequired[bool]
        show_rms: NotRequired[bool]
        legend_loc: NotRequired[str]
        second_units: NotRequired[_SecUnits]
        show_extra: NotRequired[bool]
        leg_scale: NotRequired[_SecUnits]
        data_as_rows: NotRequired[bool]
        tolerance: NotRequired[_DeltaTime]
        use_zoh: NotRequired[bool]
        extra_plotter: NotRequired[ExtraPlotter | None]
        use_datashader: NotRequired[bool]
        fig_ax: NotRequired[tuple[tuple[Figure, Axes], ...] | None]
        classify: NotRequired[str]

    class _KfDiffKwargs(TypedDict):
        name_one: NotRequired[str]
        name_two: NotRequired[str]
        elements: NotRequired[list[str] | tuple[str, ...] | None]  # diff-only
        units: NotRequired[str]  # diff-only
        save_plot: NotRequired[bool]
        save_path: NotRequired[Path | None]
        time_units: NotRequired[str]
        start_date: NotRequired[str]
        rms_xmin: NotRequired[_Time]
        rms_xmax: NotRequired[_Time]
        disp_xmin: NotRequired[_Time]
        disp_xmax: NotRequired[_Time]
        make_subplots: NotRequired[bool]
        single_lines: NotRequired[bool]
        colormap: NotRequired[_CM | None]  # diff-only
        use_mean: NotRequired[bool]
        label_vert_lines: NotRequired[bool]
        plot_zero: NotRequired[bool]
        show_rms: NotRequired[bool]
        legend_loc: NotRequired[str]
        second_units: NotRequired[_SecUnits]
        show_extra: NotRequired[bool]
        leg_scale: NotRequired[_SecUnits]
        data_as_rows: NotRequired[bool]
        tolerance: NotRequired[_DeltaTime]
        use_zoh: NotRequired[bool]
        extra_plotter: NotRequired[ExtraPlotter | None]
        use_datashader: NotRequired[bool]
        fig_ax: NotRequired[tuple[tuple[Figure, Axes], ...] | None]
        classify: NotRequired[str]

    class _SetsKwargs(TypedDict):
        color_by: NotRequired[str]
        legend_loc: NotRequired[str]
        hide_innovs: NotRequired[bool]
        center_origin: NotRequired[bool]
        units: NotRequired[str]
        mag_ratio: NotRequired[float | None]
        leg_scale: NotRequired[_SecUnits]
        colormap: NotRequired[_CM | None]
        use_datashader: NotRequired[bool]
        add_quiver: NotRequired[bool]
        quiver_scale: NotRequired[float | None]
        fig_ax: NotRequired[tuple[Figure, Axes] | None]


# %% Globals
logger = logging.getLogger(__name__)

# %% Constants
# hard-coded values
_LEG_FORMAT = "{:1.3f}"
_TRUTH_COLOR = "k"


# %% Functions - minimize_names
def minimize_names(names: tuple[str, ...], *, sep: str = ",") -> str:
    r"""
    Combine the unique characters in a name to make them simpler.

    Parameters
    ----------
    names : tuple[str, ...]
        Names of the fields to be combined
    sep : str, optional, default is ","
        String to combine between the shortened names

    Returns
    -------
    str
        Combined string of shortened names

    See Also
    --------
    plot_covariance

    Notes
    -----
    #.  Written by David C. Stauffer in July 2024

    Examples
    --------
    >>> from dstauffman.plotting import minimize_names
    >>> names = ("Gyro Bias 1", "Gyro Bias 2", "Gyro Bias 3")
    >>> print(minimize_names(names))
    Gyro Bias 1,2,3

    """
    if len(names) == 0:
        return ""
    if len(names) == 1:
        return names[0]
    all_chars = set()
    for name in names:
        all_chars |= set(name)
    if len(all_chars - frozenset({"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"})) == 0:
        return sep.join(names)
    min_len = min(len(name) for name in names)
    for i in range(min_len):
        if names[0][i].isdigit():
            match = i
            break
        shorts = {name[: i + 1] for name in names}
        if len(shorts) > 1:
            match = i
            break
    else:
        match = i + 1
    return names[0][:match] + sep.join(name[match:] for name in names)


# %% _get_active_states
def _get_active_states(kf: Kf, field: str) -> _I:
    r"""Gets the state number for each row of the given field, which is every row when they aren't specified."""
    if getattr(kf, "active", None) is not None:
        return np.asanyarray(kf.active)
    data = getattr(kf, field)
    return np.arange(0 if data is None else data.shape[0])


# %% _get_state_names
def _get_state_names(num_chan: int, kf1: Kf, kf2: Kf) -> list[str]:
    r"""Gets a name for each state number, using the names from the first filter when they are in both."""
    names = [f"Channel {i}" for i in range(num_chan)]
    for kf in (kf2, kf1):
        if not kf.chan:
            continue
        active = getattr(kf, "active", None)
        if active is not None and len(kf.chan) == len(active):
            # the names are only for the active states
            for state, name in zip(active, kf.chan):
                names[state] = name
        else:
            # the names are for every state number
            names[: len(kf.chan)] = kf.chan
    return names


# %% plot_quaternion
@overload
def plot_quaternion(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    quat_one: _Q | None,
    quat_two: _Q | None,
    *,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    **kwargs: Unpack[_KfQuatKwargs],
) -> _Figs: ...
@overload
def plot_quaternion(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    quat_one: _Q | None,
    quat_two: _Q | None,
    *,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    **kwargs: Unpack[_KfQuatKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_quaternion(
    description: str,
    time_one: _Times | None,
    time_two: _Times | None,
    quat_one: _Q | None,
    quat_two: _Q | None,
    *,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    **kwargs: Unpack[_KfQuatKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the attitude quaternion history without making explicit Kf classes.

    Parameters
    ----------
    description : str
        name of the data being plotted, used as title
    time_one : (A,) array_like
        time history for channel one, [sec] or datetime64
    time_two : (B,) array_like
        time history for channel two, [sec] or datetime64
    quat_one : (4,) or (4, A) ndarray, or (A, 4) ndarray if data_as_rows is False
        quaternion history for channel one
    quat_two : (4,) or (4, B) ndarray, or (B, 4) ndarray if data_as_rows is False
        quaternion history for channel two
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step, in case you are manually adding to an existing axis
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison

    Examples
    --------
    >>> from dstauffman.plotting import Opts, plot_quaternion
    >>> from dstauffman.aerospace import quat_from_euler, quat_mult, quat_norm
    >>> import numpy as np

    >>> q1 = quat_norm(np.array([0.1, -0.2, 0.3, 0.4]))
    >>> dq = quat_from_euler(1e-6*np.array([-300, 100, 200]), [3, 1, 2])
    >>> q2 = quat_mult(dq, q1)

    >>> time_one = np.arange(11)
    >>> quat_one = np.tile(q1[:, np.newaxis], (1, time_one.size))

    >>> time_two = np.arange(2, 13)
    >>> quat_two = np.tile(q2[:, np.newaxis], (1, time_two.size))
    >>> quat_two[3, 4] += 50e-6
    >>> quat_two = quat_norm(quat_two)

    >>> opts = Opts()
    >>> opts.case_name = "test_plot"
    >>> opts.quat_comp = True
    >>> opts.sub_plots = True

    >>> figs = plot_quaternion("Quaternion", time_one, time_two, quat_one, quat_two, \
    ...     opts=opts, name_one="KF1", name_two="KF2")

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if opts is None:
        opts = Opts()

    # determine if converting units
    is_date_1 = is_datetime(time_one)
    is_date_2 = is_datetime(time_two)
    is_date_o = opts.time_unit in {"numpy", "datetime"}

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    if is_date_1 or (is_date_2 and not is_date_o):
        this_opts.convert_dates("numpy", old_form=opts.time_base)
    elif is_date_o and not is_date_1 and not is_date_2:
        this_opts.convert_dates("sec", old_form=opts.time_base)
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
    plot_comps   = kwargs.pop("plot_components", this_opts.quat_comp)
    single_lines = kwargs.pop("single_lines", this_opts.sing_line)
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    show_extra   = kwargs.pop("show_extra", this_opts.show_xtra)
    name_one, name_two = this_opts.get_name_one_and_two(kwargs)
    # fmt: on

    # hard-coded defaults
    second_units = kwargs.pop("second_units", "micro")

    # initialize outputs
    figs: _Figs = []

    # print status
    logger.log(LogLevel.L4, "Plotting %s plots ...", description)

    # make plots
    out = make_quaternion_plot(  # type: ignore[call-overload, misc]
        description,
        time_one,
        time_two,
        quat_one,
        quat_two,
        name_one=name_one,
        name_two=name_two,
        time_units=time_units,
        start_date=start_date,
        rms_xmin=rms_xmin,
        rms_xmax=rms_xmax,
        disp_xmin=disp_xmin,
        disp_xmax=disp_xmax,
        make_subplots=sub_plots,
        plot_components=plot_comps,
        single_lines=single_lines,
        use_mean=use_mean,
        label_vert_lines=lab_vert,
        plot_zero=plot_zero,
        show_rms=show_rms,
        legend_loc=legend_loc,
        show_extra=show_extra,
        second_units=second_units,
        return_err=return_err,
        **kwargs,
    )
    if return_err:
        figs += out[0]
        err: dict[str, _N] = out[1]
    else:
        figs += out

    # Setup plots
    if not skip_setup_plots:
        setup_plots(figs, this_opts)
    logger.log(LogLevel.L4, "... done.")
    if return_err:
        return (figs, err)
    return figs


# %% plot_attitude
@overload
def plot_attitude(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfQuatKwargs],
) -> _Figs: ...
@overload
def plot_attitude(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfQuatKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_attitude(
    kf1: Kf | None = None,
    kf2: Kf | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    fields: dict[str, str] | None = None,
    **kwargs: Unpack[_KfQuatKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the attitude quaternion history.

    Parameters
    ----------
    kf1 : class Kf
        Kalman filter output
    kf2 : class Kf, optional
        Second filter output for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    fields : dict[str, str], optional
        Fields to plot, default is {"att": "Attitude Quaternion"}
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison

    Raises
    ------
    NotImplementedError
        If truth is given, as that isn't implemented yet
    ValueError
        If neither input has one of the fields

    Examples
    --------
    >>> from dstauffman.plotting import Opts, plot_attitude
    >>> from dstauffman.aerospace import Kf, quat_from_euler, quat_mult, quat_norm
    >>> import numpy as np

    >>> q1 = quat_norm(np.array([0.1, -0.2, 0.3, 0.4]))
    >>> dq = quat_from_euler(1e-6*np.array([-300, 100, 200]), [3, 1, 2])
    >>> q2 = quat_mult(dq, q1)

    >>> kf1      = Kf()
    >>> kf1.name = "KF1"
    >>> kf1.time = np.arange(11)
    >>> kf1.att  = np.tile(q1[:, np.newaxis], (1, kf1.time.size))

    >>> kf2      = Kf()
    >>> kf2.name = "KF2"
    >>> kf2.time = np.arange(2, 13)
    >>> kf2.att  = np.tile(q2[:, np.newaxis], (1, kf2.time.size))
    >>> kf2.att[3, 4] += 50e-6
    >>> kf2.att = quat_norm(kf2.att)

    >>> opts = Opts()
    >>> opts.case_name = "test_plot"
    >>> opts.quat_comp = True
    >>> opts.sub_plots = True

    >>> figs = plot_attitude(kf1, kf2, opts=opts)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if kf1 is None:
        kf1 = Kf()
    if kf2 is None:
        kf2 = Kf()
    if opts is None:
        opts = Opts()
    if fields is None:
        fields = {"att": "Attitude Quaternion"}

    # determine if converting units
    is_date_1 = is_datetime(kf1.time)
    is_date_2 = is_datetime(kf2.time)
    is_date_o = opts.time_unit in {"numpy", "datetime"}

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    if is_date_1 or (is_date_2 and not is_date_o):
        this_opts.convert_dates("numpy", old_form=opts.time_base)
    elif is_date_o and not is_date_1 and not is_date_2:
        this_opts.convert_dates("sec", old_form=opts.time_base)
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
    plot_comps   = kwargs.pop("plot_components", this_opts.quat_comp)
    single_lines = kwargs.pop("single_lines", this_opts.sing_line)
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    name_one, name_two = this_opts.get_name_one_and_two(kwargs, kf1=kf1, kf2=kf2)
    # fmt: on

    # hard-coded defaults
    second_units = kwargs.pop("second_units", "micro")

    # initialize outputs
    figs: _Figs = []
    err: dict[str, _N] = {}
    printed = False

    if truth is not None:
        raise NotImplementedError("Truth manipulations are not yet implemented.")

    # call wrapper function for most of the details
    for field, description in fields.items():
        # print status
        if not printed:
            logger.log(LogLevel.L4, "Plotting %s plots ...", description)
            printed = True
        # check for the field, which may only exist in one of the inputs, such as when the other is a default Kf
        if not hasattr(kf1, field) and not hasattr(kf2, field):
            raise ValueError(f'Neither input has a "{field}" field.')
        # make plots
        out = make_quaternion_plot(  # type: ignore[call-overload, misc]
            description,
            kf1.time,
            kf2.time,
            getattr(kf1, field, None),
            getattr(kf2, field, None),
            name_one=name_one,
            name_two=name_two,
            time_units=time_units,
            start_date=start_date,
            rms_xmin=rms_xmin,
            rms_xmax=rms_xmax,
            disp_xmin=disp_xmin,
            disp_xmax=disp_xmax,
            make_subplots=sub_plots,
            plot_components=plot_comps,
            single_lines=single_lines,
            use_mean=use_mean,
            label_vert_lines=lab_vert,
            plot_zero=plot_zero,
            show_rms=show_rms,
            legend_loc=legend_loc,
            second_units=second_units,
            return_err=return_err,
            **kwargs,
        )
        if return_err:
            figs += out[0]
            err[field] = out[1]
        else:
            figs += out

    # Setup plots
    if not skip_setup_plots:
        setup_plots(figs, this_opts)
    if printed:
        logger.log(LogLevel.L4, "... done.")
    if return_err:
        return (figs, err)
    return figs


# %% plot_los
@overload
def plot_los(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfQuatKwargs],
) -> _Figs: ...
@overload
def plot_los(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfQuatKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_los(
    kf1: Kf | None = None,
    kf2: Kf | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    fields: dict[str, str] | None = None,
    **kwargs: Unpack[_KfQuatKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the Line of Sight histories.

    Parameters
    ----------
    kf1 : class Kf, optional
        Kalman filter output
    kf2 : class Kf, optional
        Second filter output for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    fields : dict[str, str], optional
        Fields to plot, default is {"los": "LOS"}
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison, only returned if return_err is True

    Raises
    ------
    NotImplementedError
        If truth is given, as that isn't implemented yet
    ValueError
        If neither input has one of the fields

    Notes
    -----
    #.  The line of sight field is not part of `Kf`, so at least one input must be from a class that adds it.
    #.  This is a wrapper to `plot_attitude`, where the line of sight is expressed as a quaternion.

    Examples
    --------
    >>> from dstauffman.plotting import plot_los
    >>> from dstauffman.aerospace import Kf, qrot
    >>> import numpy as np
    >>> class KfLos(Kf):
    ...     def __init__(self, name):
    ...         super().__init__(name=name)
    ...         self.los = None
    >>> kf1 = KfLos("KF1")
    >>> kf1.time = np.arange(11)
    >>> kf1.los = qrot(3, 0.01 * kf1.time)
    >>> kf2 = KfLos("KF2")
    >>> kf2.time = np.arange(11)
    >>> kf2.los = qrot(3, 0.01 * kf2.time + 50e-6)
    >>> figs = plot_los(kf1, kf2)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    if fields is None:
        fields = {"los": "LOS"}
    out = plot_attitude(  # type: ignore[call-overload]
        kf1, kf2, truth=truth, opts=opts, skip_setup_plots=skip_setup_plots, return_err=return_err, fields=fields, **kwargs
    )
    return out  # type: ignore[no-any-return]


# %% plot_position
@overload
def plot_position(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs: ...
@overload
def plot_position(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_position(
    kf1: Kf | None = None,
    kf2: Kf | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    fields: dict[str, str] | None = None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the position history.

    Parameters
    ----------
    kf1 : class Kf
        Kalman filter output
    kf2 : class Kf, optional
        Second filter output for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    fields : dict[str, str], optional
        Fields to plot, default is {"pos": "Position"}
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison

    Raises
    ------
    NotImplementedError
        If truth is given, as that isn't implemented yet

    Examples
    --------
    >>> from dstauffman.plotting import plot_position
    >>> from dstauffman.aerospace import Kf
    >>> import numpy as np

    >>> prng = np.random.default_rng()

    >>> kf1      = Kf()
    >>> kf1.name = "KF1"
    >>> kf1.time = np.arange(11)
    >>> kf1.pos  = 1e6 * prng.random((3, 11))
    >>> kf1.vel  = 1e3 * prng.random((3, 11))

    >>> kf2      = Kf()
    >>> kf2.name = "KF2"
    >>> kf2.time = np.arange(2, 13)
    >>> kf2.pos  = kf1.pos[:, [2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1]] - 1e5
    >>> kf2.vel  = kf1.vel[:, [2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1]] - 100

    >>> figs = plot_position(kf1, kf2)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if kf1 is None:
        kf1 = Kf()
    if kf2 is None:
        kf2 = Kf()
    if opts is None:
        opts = Opts()
    if fields is None:
        fields = {"pos": "Position"}

    # determine if converting units
    is_date_1 = is_datetime(kf1.time)
    is_date_2 = is_datetime(kf2.time)
    is_date_o = opts.time_unit in {"numpy", "datetime"}

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    if is_date_1 or (is_date_2 and not is_date_o):
        this_opts.convert_dates("numpy", old_form=opts.time_base)
    elif is_date_o and not is_date_1 and not is_date_2:
        this_opts.convert_dates("sec", old_form=opts.time_base)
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
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    show_extra   = kwargs.pop("show_extra", this_opts.show_xtra)

    # hard-coded defaults
    elements     = kwargs.pop("elements", ["x", "y", "z"])
    units        = kwargs.pop("units", None)
    second_units = kwargs.pop("second_units", "kilo")
    colormap     = get_nondeg_colorlists(3)
    name_one, name_two = this_opts.get_name_one_and_two(kwargs, kf1=kf1, kf2=kf2)
    # fmt: on

    # initialize outputs
    figs: _Figs = []
    err = {}
    printed = False

    if truth is not None:
        raise NotImplementedError("Truth manipulations are not yet implemented.")

    # call wrapper function for most of the details
    for field, description in fields.items():
        # print status
        if not printed:
            logger.log(LogLevel.L4, "Plotting %s plots ...", description)
            printed = True
        # use the given units for everything, otherwise determine them from the field
        this_units = units if units is not None else {"pos": "m", "vel": "m/s"}.get(field, "")
        # make plots
        out = make_difference_plot(  # type: ignore[call-overload, misc]
            description,
            kf1.time,
            kf2.time,
            getattr(kf1, field),
            getattr(kf2, field),
            name_one=name_one,
            name_two=name_two,
            elements=elements,
            time_units=time_units,
            units=this_units,
            start_date=start_date,
            rms_xmin=rms_xmin,
            rms_xmax=rms_xmax,
            disp_xmin=disp_xmin,
            disp_xmax=disp_xmax,
            make_subplots=sub_plots,
            colormap=colormap,
            use_mean=use_mean,
            label_vert_lines=lab_vert,
            plot_zero=plot_zero,
            single_lines=single_lines,
            show_rms=show_rms,
            legend_loc=legend_loc,
            show_extra=show_extra,
            second_units=second_units,
            return_err=return_err,
            **kwargs,
        )
        if return_err:
            figs += out[0]
            err[field] = out[1]
        else:
            figs += out

    # Setup plots
    if not skip_setup_plots:
        setup_plots(figs, this_opts)
    if printed:
        logger.log(LogLevel.L4, "... done.")
    if return_err:
        return (figs, err)
    return figs


# %% plot_velocity
@overload
def plot_velocity(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs: ...
@overload
def plot_velocity(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_velocity(
    kf1: Kf | None = None,
    kf2: Kf | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    fields: dict[str, str] | None = None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the velocity histories.

    Parameters
    ----------
    kf1 : class Kf, optional
        Kalman filter output
    kf2 : class Kf, optional
        Second filter output for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    fields : dict[str, str], optional
        Fields to plot, default is {"vel": "Velocity"}
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison, only returned if return_err is True

    Raises
    ------
    NotImplementedError
        If truth is given, as that isn't implemented yet

    Examples
    --------
    >>> from dstauffman.plotting import plot_velocity
    >>> from dstauffman.aerospace import Kf
    >>> import numpy as np
    >>> kf1 = Kf(name="KF1")
    >>> kf1.time = np.arange(11)
    >>> kf1.vel = 1e3 * np.vstack((np.sin(kf1.time), np.cos(kf1.time), np.ones(11)))
    >>> kf2 = Kf(name="KF2")
    >>> kf2.time = np.arange(11)
    >>> kf2.vel = kf1.vel + 0.1
    >>> figs = plot_velocity(kf1, kf2)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    if fields is None:
        fields = {"vel": "Velocity"}
    out = plot_position(
        kf1, kf2, truth=truth, opts=opts, skip_setup_plots=skip_setup_plots, return_err=return_err, fields=fields, **kwargs
    )  # type: ignore[call-overload]
    return out  # type: ignore[no-any-return]


# %% plot_innovations
@overload
def plot_innovations(
    kf1: KfInnov | None,
    kf2: KfInnov | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    fields: dict[str, str] | None,
    plot_by_status: bool,
    plot_by_number: bool,
    show_one: _B | None,
    show_two: _B | None,
    cat_names: dict[Any, str] | None,
    cat_colors: _CM | None,
    number_field: dict[str, str] | None,
    number_colors: _CM | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs: ...
@overload
def plot_innovations(
    kf1: KfInnov | None,
    kf2: KfInnov | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    fields: dict[str, str] | None,
    plot_by_status: bool,
    plot_by_number: bool,
    show_one: _B | None,
    show_two: _B | None,
    cat_names: dict[Any, str] | None,
    cat_colors: _CM | None,
    number_field: dict[str, str] | None,
    number_colors: _CM | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_innovations(  # noqa: C901
    kf1: KfInnov | None = None,
    kf2: KfInnov | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    fields: dict[str, str] | None = None,
    plot_by_status: bool = False,
    plot_by_number: bool = False,
    show_one: _B | None = None,
    show_two: _B | None = None,
    cat_names: dict[Any, str] | None = None,
    cat_colors: _CM | None = None,
    number_field: dict[str, str] | None = None,
    number_colors: _CM | None = None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the Kalman Filter innovation histories.

    Parameters
    ----------
    kf1 : class KfInnov
        Kalman filter innovations
    kf2 : class KfInnov, optional
        Second set of innovations for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    fields : dict, optional
        Name of the innovation fields to plot
    plot_by_status : bool, optional, default is False
        Whether to make an additional plot of all innovations by status (including rejected ones)
    plot_by_number : bool, optional, default is False
        Whether to plot innovations by number (quad/SCA etc.)
    show_one : ndarray of bool, optional
        Index to the innovations to plot from kf1, shows all if not given
    show_two : ndarray of bool, optional
        Index to the innovations to plot from kf2, shows all if not given
    cat_names : dict[int, str], optional
        Name of the different possible categories for innovation status, otherwise uses their numeric values
    cat_colors : list or colormap, optional
        colors to use on the categories plot
    number_field : dict[int, str], optional
        Field name and label to use for plotting by number (quad/SCA etc.)
    number_colors : list or colormap, optional
        colors to use on the quad/SCA number plot
    kwargs : dict
        Additional arguments passed on to the lower level plotting functions

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison

    Examples
    --------
    >>> from dstauffman.plotting import Opts, plot_innovations
    >>> from dstauffman.aerospace import KfInnov
    >>> import numpy as np

    >>> num_axes   = 2
    >>> num_innovs = 11
    >>> prng = np.random.default_rng()

    >>> kf1       = KfInnov()
    >>> kf1.units = "m"
    >>> kf1.time  = np.arange(num_innovs, dtype=float)
    >>> kf1.innov = 1e-6 * np.ones((num_axes, num_innovs)) * np.sign(prng.uniform(-0.5, 0.5, (num_axes, num_innovs)))
    >>> kf1.norm  = np.ones((num_axes, num_innovs)) * np.sign(prng.uniform(-0.5, 0.5, (num_axes, num_innovs)))

    >>> ix        = np.hstack((np.arange(7), np.arange(8, num_innovs)))
    >>> kf2       = KfInnov()
    >>> kf2.time  = kf1.time[ix]
    >>> kf2.innov = kf1.innov[:, ix] + 1e-8 * prng.random((num_axes, ix.size))
    >>> kf2.norm  = kf1.norm[:, ix] + 0.1 * prng.random((num_axes, ix.size))

    >>> opts = Opts()
    >>> opts.case_name = "test_plot"
    >>> opts.sub_plots = True

    >>> figs = plot_innovations(kf1, kf2, opts=opts)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if kf1 is None:
        kf1 = KfInnov()
    if kf2 is None:
        kf2 = KfInnov()
    if truth is None:
        pass  # Note: truth is not used within this function, but kept for argument consistency
    if opts is None:
        opts = Opts()
    if fields is None:
        fields = {"innov": "Innovations", "norm": "Normalized Innovations"}
    if number_field is None:
        number_field = {"quad": "Quad", "sca": "SCA"}

    # aliases and defaults
    num_chan = 0
    for key in fields:
        if getattr(kf1, key) is not None:
            temp = getattr(kf1, key).shape[0]
        elif getattr(kf2, key) is not None:
            temp = getattr(kf2, key).shape[0]
        else:
            temp = 0
        num_chan = max(num_chan, temp)
    # fmt: off
    elements: list[str] | tuple[str, ...] | None
    elements     = kf1.chan or (kf2.chan or [f"Channel {i+1}" for i in range(num_chan)])
    elements     = kwargs.pop("elements", elements)
    units        = kwargs.pop("units", kf1.units or kf2.units)
    second_units = kwargs.pop("second_units", "micro")
    # fmt: on

    # determine if converting units
    is_date_1 = is_datetime(kf1.time)
    is_date_2 = is_datetime(kf2.time)
    is_date_o = opts.time_unit in {"numpy", "datetime"}

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    if is_date_1 or (is_date_2 and not is_date_o):
        this_opts.convert_dates("numpy", old_form=opts.time_base)
    elif is_date_o and not is_date_1 and not is_date_2:
        this_opts.convert_dates("sec", old_form=opts.time_base)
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
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    show_extra   = kwargs.pop("show_extra", this_opts.show_xtra)
    colormap     = kwargs.pop("colormap", this_opts.colormap)
    tolerance    = kwargs.pop("tolerance", 0)
    name_one, name_two = this_opts.get_name_one_and_two(kwargs, kf1=kf1, kf2=kf2)
    description  = name_one or (name_two or "")
    # fmt: on

    # Initialize outputs
    figs: _Figs = []
    err = {}
    printed = False

    # % call wrapper functions for most of the details
    for field, sub_description in fields.items():
        full_description = description + " - " + sub_description if description else sub_description
        # print status
        if not printed:
            logger.log(LogLevel.L4, "Plotting %s plots ...", full_description)
            printed = True
        # make plots
        if "Normalized" in sub_description:
            this_units = "σ"  # noqa: RUF001
            this_second_units = "unity"
        else:
            this_units = units
            this_second_units = second_units  # type: ignore[assignment]
        field_one = getattr(kf1, field)
        field_two = getattr(kf2, field)
        if field_one is not None and show_one is not None:
            t1 = kf1.time[show_one]  # type: ignore[index]
            f1 = field_one[:, show_one]
        else:
            t1 = kf1.time
            f1 = field_one
        if field_two is not None and show_two is not None:
            t2 = kf2.time[show_two]  # type: ignore[index]
            f2 = field_two[:, show_two]
        else:
            t2 = kf2.time
            f2 = field_two
        out = make_difference_plot(  # type: ignore[call-overload, misc]
            full_description,
            t1,
            t2,
            f1,
            f2,
            name_one=name_one,
            name_two=name_two,
            elements=elements,
            units=this_units,
            time_units=time_units,
            start_date=start_date,
            rms_xmin=rms_xmin,
            rms_xmax=rms_xmax,
            disp_xmin=disp_xmin,
            disp_xmax=disp_xmax,
            make_subplots=sub_plots,
            use_mean=use_mean,
            label_vert_lines=lab_vert,
            plot_zero=plot_zero,
            show_rms=show_rms,
            single_lines=single_lines,
            legend_loc=legend_loc,
            show_extra=show_extra,
            second_units=this_second_units,
            colormap=colormap,
            return_err=return_err,
            tolerance=tolerance,
            **kwargs,
        )
        if return_err:
            figs += out[0]
            err[field] = out[1]
        else:
            figs += out
        this_ylabel = [e + " Innovation [" + this_units + "]" for e in elements] if elements is not None else None
        if plot_by_status and field_one is not None and kf1.status is not None:
            figs += make_categories_plot(  # type: ignore[misc]
                full_description + " by Category",
                kf1.time,
                field_one,
                kf1.status,
                name=name_one,
                cat_names=cat_names,
                elements=elements,
                units=this_units,
                time_units=time_units,
                start_date=start_date,
                rms_xmin=rms_xmin,
                rms_xmax=rms_xmax,
                disp_xmin=disp_xmin,
                disp_xmax=disp_xmax,
                make_subplots=sub_plots,
                use_mean=use_mean,
                label_vert_lines=lab_vert,
                plot_zero=plot_zero,
                show_rms=show_rms,
                single_lines=single_lines,
                legend_loc=legend_loc,
                second_units=this_second_units,
                ylabel=this_ylabel,
                colormap=cat_colors,
                **kwargs,
            )
        if plot_by_status and field_two is not None and kf2.status is not None:
            figs += make_categories_plot(  # type: ignore[misc]
                full_description + " by Category",
                kf2.time,
                field_two,
                kf2.status,
                name=name_two,
                cat_names=cat_names,
                elements=elements,
                units=this_units,
                time_units=time_units,
                start_date=start_date,
                rms_xmin=rms_xmin,
                rms_xmax=rms_xmax,
                disp_xmin=disp_xmin,
                disp_xmax=disp_xmax,
                make_subplots=sub_plots,
                use_mean=use_mean,
                label_vert_lines=lab_vert,
                plot_zero=plot_zero,
                show_rms=show_rms,
                single_lines=single_lines,
                legend_loc=legend_loc,
                second_units=this_second_units,
                ylabel=this_ylabel,
                colormap=cat_colors,
                **kwargs,
            )
        if plot_by_number and field_one is not None and ~np.all(np.isnan(field_one)):
            this_number = None
            for quad in number_field:
                if hasattr(kf1, quad):
                    quad_name = number_field[quad]
                    this_number = getattr(kf1, quad)
                    break
            if this_number is not None:
                assert isinstance(quad_name, str), "quad_name should have been set in earlier for loop."
                num_names = {num: quad_name + " " + str(num) for num in np.unique(this_number)}
                figs += make_categories_plot(  # type: ignore[misc]
                    full_description + " by " + quad_name,
                    kf1.time,
                    field_one,
                    this_number,
                    name=name_one,
                    cat_names=num_names,
                    elements=elements,
                    units=this_units,
                    time_units=time_units,
                    start_date=start_date,
                    rms_xmin=rms_xmin,
                    rms_xmax=rms_xmax,
                    disp_xmin=disp_xmin,
                    disp_xmax=disp_xmax,
                    make_subplots=sub_plots,
                    use_mean=use_mean,
                    label_vert_lines=lab_vert,
                    plot_zero=plot_zero,
                    show_rms=show_rms,
                    single_lines=single_lines,
                    legend_loc=legend_loc,
                    second_units=this_second_units,
                    ylabel=this_ylabel,
                    colormap=number_colors,
                    **kwargs,
                )
        if plot_by_number and field_two is not None and ~np.all(np.isnan(field_two)):
            this_number = None
            for quad in number_field:
                if hasattr(kf2, quad):
                    quad_name = number_field[quad]
                    this_number = getattr(kf2, quad)
                    break
            if this_number is not None:
                num_names = {num: quad_name + " " + str(num) for num in np.unique(this_number)}
                figs += make_categories_plot(  # type: ignore[misc]
                    full_description + " by " + quad_name,
                    kf2.time,
                    field_two,
                    this_number,
                    name=name_two,
                    cat_names=num_names,
                    elements=elements,
                    units=this_units,
                    time_units=time_units,
                    start_date=start_date,
                    rms_xmin=rms_xmin,
                    rms_xmax=rms_xmax,
                    disp_xmin=disp_xmin,
                    disp_xmax=disp_xmax,
                    make_subplots=sub_plots,
                    use_mean=use_mean,
                    label_vert_lines=lab_vert,
                    plot_zero=plot_zero,
                    show_rms=show_rms,
                    single_lines=single_lines,
                    legend_loc=legend_loc,
                    second_units=this_second_units,
                    ylabel=this_ylabel,
                    colormap=number_colors,
                    **kwargs,
                )

    # Setup plots
    if not skip_setup_plots:
        setup_plots(figs, this_opts)
    if printed:
        logger.log(LogLevel.L4, "... done.")
    if return_err:
        return (figs, err)
    return figs


# %% plot_innov_fplocs
def plot_innov_fplocs(
    kf1: KfInnov | None,
    *,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    t_bounds: list[_Time] | None = None,
    mask: _B | None = None,
    **kwargs: Unpack[_SetsKwargs],
) -> _Figs:
    r"""
    Plots the innovations on the focal plane, connecting the sighting and prediction with the innovation.

    Parameters
    ----------
    kf1 : class KfInnov
        Kalman filter innovations
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    t_bounds : (2,) ndarray, optional
        Minimum and maximum time bounds to plot
    mask : (N,) ndarray, optional
        Mask array
    kwargs : dict
        Additional arguments passed on to the lower level plotting functions

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles

    Notes
    -----
    #.  Written by David C. Stauffer in February 2021.

    Examples
    --------
    >>> from dstauffman.plotting import Opts, plot_innov_fplocs
    >>> from dstauffman.aerospace import KfInnov
    >>> import numpy as np

    >>> num_axes   = 2
    >>> num_innovs = 11
    >>> prng = np.random.default_rng()

    >>> kf1       = KfInnov()
    >>> kf1.units = "m"
    >>> kf1.time  = np.arange(num_innovs, dtype=float)
    >>> kf1.innov = np.full((num_axes, num_innovs), 5e-3) * np.sign(prng.uniform(-0.5, 0.5, (num_axes, num_innovs)))
    >>> kf1.innov[:, :5] *= 0.1
    >>> kf1.fploc = np.full((num_axes, num_innovs), 0.05) + 0.2 * prng.random((num_axes, num_innovs)) - 0.1

    >>> opts = Opts()
    >>> opts.case_name = "test_plot"
    >>> opts.sub_plots = True

    >>> figs = plot_innov_fplocs(kf1, opts=opts, color_by="magnitude")

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if kf1 is None:
        kf1 = KfInnov()
    if opts is None:
        opts = Opts()

    name = kf1.name + " - " if kf1.name else ""
    description = name + "Focal Plane Sightings"
    extra_text = f"(by {kwargs['color_by']}) " if "color_by" in kwargs and kwargs["color_by"] != "none" else ""
    logger.log(LogLevel.L4, "Plotting %s plots %s...", description, extra_text)

    # check for data
    if kf1.fploc is None:
        logger.log(LogLevel.L5, "No focal plane data was provided, so no plots were generated.")
        return []

    # alias opts
    legend_loc = kwargs.pop("legend_loc", opts.leg_spot)

    # pull out time subset
    if t_bounds is None:
        if mask is None:
            fplocs = kf1.fploc
            innovs = kf1.innov
        else:
            fplocs = kf1.fploc[:, mask]
            innovs = kf1.innov[:, mask]  # type: ignore[index]
    else:
        ix = get_rms_indices(kf1.time, xmin=t_bounds[0], xmax=t_bounds[1])
        this_mask = ix["one"] if mask is None else mask & ix["one"]
        fplocs = kf1.fploc[:, this_mask]
        innovs = kf1.innov[:, this_mask]  # type: ignore[index]

    # call wrapper functions for most of the details
    fig = make_connected_sets(description, fplocs, innovs, units=kf1.units, legend_loc=legend_loc, **kwargs)  # type: ignore[arg-type, misc]

    # Setup plots
    figs = [fig]
    if not skip_setup_plots:
        setup_plots(figs, opts)
    logger.log(LogLevel.L4, "... done.")
    return figs


# %% plot_innov_hist
def plot_innov_hist(
    kf1: KfInnov | None,
    bins: _N | list[float],
    *,
    opts: Opts | None = None,
    fields: dict[str, str] | None = None,
    normalize_spacing: bool = False,
    use_exact_counts: bool = False,
    show_cdf: bool = False,
    cdf_x: float | list[float] | None = None,
    cdf_y: float | list[float] | None = None,
) -> _Figs:
    r"""
    Plots the innovation histogram.

    Parameters
    ----------
    kf1 : class KfInnov
        Kalman filter innovations
    bins : (A, ) array_like
        Boundaries of the bins, which are used for every field
    opts : class Opts, optional
        Plotting options
    fields : dict[str, str], optional
        Fields to plot, default is {"innov": "Innovations", "norm": "Normalized Innovations"}
    normalize_spacing : bool, optional, default is False
        Whether to normalize all the bins to the same horizontal size
    use_exact_counts : bool, optional, default is False
        Whether to bin things based only on exactly equal values
    show_cdf : bool, optional, default is False
        Whether to draw the cumulative distribution function (CDF)
    cdf_x : float or list of float, optional
        X values at which to draw lines on the CDF
    cdf_y : float or list of float, optional
        Y values at which to draw lines on the CDF

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles, with one figure for each axis of each field, where the axis is included in the title when there is
        more than one

    Examples
    --------
    >>> from dstauffman.plotting import plot_innov_hist
    >>> from dstauffman.aerospace import KfInnov
    >>> import numpy as np
    >>> prng = np.random.default_rng()
    >>> kf1 = KfInnov(name="GPS", units="m", num_innovs=100, num_axes=2)
    >>> kf1.time[:] = np.arange(100.0)
    >>> kf1.innov[:] = prng.normal(size=(2, 100))
    >>> kf1.norm[:] = kf1.innov
    >>> bins = np.arange(-6.0, 7.0)
    >>> figs = plot_innov_hist(kf1, bins)
    >>> print(len(figs))
    4

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if kf1 is None:
        kf1 = KfInnov()
    if opts is None:
        opts = Opts()
    if fields is None:
        fields = {"innov": "Innovations", "norm": "Normalized Innovations"}

    description = kf1.name or ""
    logger.log(LogLevel.L4, "Plotting %s plots ...", description)

    # check for data
    if kf1.innov is None:
        logger.log(LogLevel.L5, "No innovation data was provided, so no plots were generated.")
        return []

    figs: _Figs = []
    printed = False

    # % call wrapper functions for most of the details
    for field, sub_description in fields.items():
        full_description = (
            description + " - " + sub_description + " Histogram" if description else sub_description + " Histogram"
        )
        # print status
        if not printed:
            logger.log(LogLevel.L4, "Plotting %s plots ...", full_description)
            printed = True
        data = getattr(kf1, field)
        if data is None:
            logger.log(LogLevel.L5, "No %s data was provided, so skipping this field.", sub_description)
            continue
        for i in range(data.shape[0]):
            # use a unique title for each axis, as it's also used for the filename when saving
            axis_name = (kf1.chan[i] if kf1.chan else "") or f"Channel {i + 1}"
            fig = plot_histogram(
                full_description + " - " + axis_name if data.shape[0] > 1 else full_description,
                data[i, :],
                bins,
                opts=opts,
                color="#1f77b4",
                xlabel="Data",
                ylabel="Number",
                second_ylabel="Distribution [%]",
                normalize_spacing=normalize_spacing,
                use_exact_counts=use_exact_counts,
                show_cdf=show_cdf,
                cdf_x=cdf_x,
                cdf_y=cdf_y,
            )
            figs.append(fig)
    return figs


# %% plot_covariance
@overload
def plot_covariance(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    groups: list[int | _I] | tuple[int, ...] | None,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs: ...
@overload
def plot_covariance(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    groups: list[int | _I] | tuple[int, ...] | None,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> tuple[_Figs, dict[str, dict[str, _N]]]: ...
def plot_covariance(
    kf1: Kf | None = None,
    kf2: Kf | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    groups: list[int | _I] | tuple[int, ...] | None = None,
    fields: dict[str, str] | None = None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs | tuple[_Figs, dict[str, dict[str, _N]]]:
    r"""
    Plots the Kalman Filter square root diagonal variance value.

    Parameters
    ----------
    kf1 : class Kf
        Kalman filter output
    kf2 : class Kf, optional
        Second filter output for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    groups : iterable of ints
        How to group plots based on state numbers
    fields : dict[str, str], optional
        Fields to plot, default is {"covar": "Covariance"}
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison

    Notes
    -----
    #.  The channel names in the filters can be for every state number, or for only the active states. If using the elements
        keyword argument instead, then it must have a name for every state number.

    Examples
    --------
    >>> from dstauffman.plotting import Opts, plot_covariance
    >>> from dstauffman.aerospace import Kf
    >>> import numpy as np

    >>> num_points = 11
    >>> num_states = 6
    >>> prng = np.random.default_rng()

    >>> kf1        = Kf()
    >>> kf1.name   = "KF1"
    >>> kf1.time   = np.arange(num_points, dtype=float)
    >>> kf1.covar  = 1e-6 * np.tile(np.arange(1, num_states+1, dtype=float)[:, np.newaxis], (1, num_points))
    >>> kf1.active = np.array([1, 2, 3, 4, 8, 12])

    >>> kf2        = Kf(name="KF2")
    >>> kf2.time   = kf1.time
    >>> kf2.covar  = kf1.covar + 1e-9 * prng.random(kf1.covar.shape)
    >>> kf2.active = kf1.active

    >>> opts = Opts()
    >>> opts.case_name = "test_plot"
    >>> opts.sub_plots = True
    >>> groups = [np.array([1, 2, 3]), np.arange(4, 36, 4)]

    >>> elements = {
    ...     1: "Attitude X",
    ...     2: "Attitude Y",
    ...     3: "Attitude Z",
    ...     4: "Gyro Bias 1A",
    ...     8: "Gyro Bias 1B",
    ...     12: "Gyro Bias 1C",
    ...     16: "Gyro Bias 1D",
    ...     20: "Gyro Bias 2A",
    ...     24: "Gyro Bias 2B",
    ...     28: "Gyro Bias 2C",
    ...     32: "Gyro Bias 2D",
    ... }

    >>> figs = plot_covariance(kf1, kf2, opts=opts, groups=groups, elements=elements)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    # check optional inputs
    if kf1 is None:
        kf1 = Kf()
    if kf2 is None:
        kf2 = Kf()
    if truth is None:
        pass  # Note: truth is not used within this function, but kept for argument consistency
    if opts is None:
        opts = Opts()
    if fields is None:
        fields = {"covar": "Covariance"}

    # TODO: allow different sets of states in the different structures

    # aliases and defaults
    num_chan = 0
    for key in fields:
        if hasattr(kf1, "active") and kf1.active is not None:
            temp1 = max(kf1.active) + 1
        elif getattr(kf1, key) is not None:
            temp1 = getattr(kf1, key).shape[0]
        else:
            temp1 = 0
        if hasattr(kf2, "active") and kf2.active is not None:
            temp2 = max(kf2.active) + 1
        elif getattr(kf2, key) is not None:
            temp2 = getattr(kf2, key).shape[0]
        else:
            temp2 = 0
        num_chan = max(num_chan, temp1, temp2)
    # fmt: off
    elements: list[str] | tuple[str, ...] | None
    elements     = kwargs.pop("elements", _get_state_names(num_chan, kf1, kf2))
    units        = kwargs.pop("units", "mixed")
    second_units = kwargs.pop("second_units", "micro")
    # fmt: on
    if groups is None:
        groups = list(range(num_chan))

    # determine if converting units
    is_date_1 = is_datetime(kf1.time)
    is_date_2 = is_datetime(kf2.time)
    is_date_o = opts.time_unit in {"numpy", "datetime"}

    # make local copy of opts that can be modified without changing the original
    this_opts = Opts() if opts is None else opts.__class__(opts)
    # allow opts to convert as necessary
    if is_date_1 or (is_date_2 and not is_date_o):
        this_opts.convert_dates("numpy", old_form=opts.time_base)
    elif is_date_o and not is_date_1 and not is_date_2:
        this_opts.convert_dates("sec", old_form=opts.time_base)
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
    use_mean     = kwargs.pop("use_mean", this_opts.use_mean)
    lab_vert     = kwargs.pop("label_vert_lines", this_opts.lab_vert)
    plot_zero    = kwargs.pop("plot_zero", this_opts.show_zero)
    show_rms     = kwargs.pop("show_rms", this_opts.show_rms)
    legend_loc   = kwargs.pop("legend_loc", this_opts.leg_spot)
    show_extra   = kwargs.pop("show_extra", this_opts.show_xtra)
    name_one, name_two = this_opts.get_name_one_and_two(kwargs, kf1=kf1, kf2=kf2)
    # fmt: on

    # initialize output
    figs: _Figs = []
    err: dict[str, dict[str, _N]] = {}

    # % call wrapper functions for most of the details
    for field, description in fields.items():
        logger.log(LogLevel.L4, "Plotting %s plots ...", description)
        err[field] = {}
        for ix, states in enumerate(groups):
            this_units = units if isinstance(units, str) else units[ix]
            this_2units = second_units[ix] if isinstance(second_units, list) else second_units
            this_ylabel = description + f" [{this_units}]"
            states_array = np.atleast_1d(states)
            active1 = _get_active_states(kf1, field)
            active2 = _get_active_states(kf2, field)
            this_state_nums1, this_state_rows1, found_rows1 = intersect(active1, states_array, return_indices=True)  # type: ignore[call-overload]
            this_state_nums2, this_state_rows2, found_rows2 = intersect(active2, states_array, return_indices=True)  # type: ignore[call-overload]
            this_state_nums = np.union1d(this_state_nums1, this_state_nums2)
            data_one = np.atleast_2d(getattr(kf1, field)[this_state_rows1, :]) if getattr(kf1, field) is not None else None
            data_two = np.atleast_2d(getattr(kf2, field)[this_state_rows2, :]) if getattr(kf2, field) is not None else None
            have_data1 = data_one is not None and np.any(~np.isnan(data_one))
            have_data2 = data_two is not None and np.any(~np.isnan(data_two))
            if have_data1 and this_state_nums1.size < this_state_nums.size:
                assert data_one is not None  # because type checkers can't figure it out yet
                temp = np.full((this_state_nums.size, data_one.shape[1]), np.nan)
                temp[found_rows1, :] = data_one
                data_one = temp
            if have_data2 and this_state_nums2.size < this_state_nums.size:
                assert data_two is not None  # because type checkers can't figure it out yet
                temp = np.full((this_state_nums.size, data_two.shape[1]), np.nan)
                temp[found_rows2, :] = data_two
                data_two = temp
            if have_data1 or have_data2:
                state_names = tuple(str(state) if elements is None else elements[state] for state in this_state_nums)
                this_description = description + " for State " + minimize_names(state_names)
                this_elements = [elements[state] for state in this_state_nums] if elements is not None else None
                colormap = get_nondeg_colorlists(len(this_elements)) if this_elements is not None else None
                out = make_difference_plot(  # type: ignore[call-overload, misc]
                    this_description,
                    kf1.time,
                    kf2.time,
                    data_one,
                    data_two,
                    name_one=name_one,
                    name_two=name_two,
                    elements=this_elements,
                    units=this_units,
                    time_units=time_units,
                    start_date=start_date,
                    rms_xmin=rms_xmin,
                    rms_xmax=rms_xmax,
                    disp_xmin=disp_xmin,
                    disp_xmax=disp_xmax,
                    make_subplots=sub_plots,
                    use_mean=use_mean,
                    label_vert_lines=lab_vert,
                    plot_zero=plot_zero,
                    show_rms=show_rms,
                    single_lines=single_lines,
                    legend_loc=legend_loc,
                    show_extra=show_extra,
                    second_units=this_2units,
                    return_err=return_err,
                    ylabel=this_ylabel,
                    colormap=colormap,
                    **kwargs,
                )
                if return_err:
                    figs += out[0]
                    err[field][f"Group {ix + 1}"] = out[1]
                else:
                    figs += out
        logger.log(LogLevel.L4, "... done.")

    # Setup plots
    if not skip_setup_plots:
        setup_plots(figs, this_opts)
    if not figs:
        msg = f"No {'/'.join(fields.values())} data was provided, so no plots were generated."
        logger.log(LogLevel.L5, msg)
    if return_err:
        return (figs, err)
    return figs


# %% plot_states
@overload
def plot_states(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[False] = ...,
    groups: list[int | _I] | tuple[int, ...] | None,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs: ...
@overload
def plot_states(
    kf1: Kf | None,
    kf2: Kf | None,
    *,
    truth: Kf | None,
    opts: Opts | None,
    skip_setup_plots: bool,
    return_err: Literal[True],
    groups: list[int | _I] | tuple[int, ...] | None,
    fields: dict[str, str] | None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> tuple[_Figs, dict[str, _N]]: ...
def plot_states(
    kf1: Kf | None = None,
    kf2: Kf | None = None,
    *,
    truth: Kf | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
    return_err: bool = False,
    groups: list[int | _I] | tuple[int, ...] | None = None,
    fields: dict[str, str] | None = None,
    **kwargs: Unpack[_KfDiffKwargs],
) -> _Figs | tuple[_Figs, dict[str, _N]]:
    r"""
    Plots the Kalman Filter state histories.

    Parameters
    ----------
    kf1 : class Kf, optional
        Kalman filter output
    kf2 : class Kf, optional
        Second filter output for potential comparison
    truth : class Kf, optional
        Third filter output that is considered truth
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step
    return_err : bool, optional, default is False
        Whether the function should return the error differences in addition to the figure handles
    groups : iterable of ints, optional
        How to group plots based on state numbers
    fields : dict[str, str], optional
        Fields to plot, default is {"state": "State Estimates"}
    **kwargs : dict
        Additional keyword arguments to override plotting options or pass to lower level plot function

    Returns
    -------
    figs : list of class matplotlib.figure.Figure
        Figure handles
    err : dict
        Numerical outputs of comparison, only returned if return_err is True

    Examples
    --------
    >>> from dstauffman.plotting import plot_states
    >>> from dstauffman.aerospace import Kf
    >>> import numpy as np
    >>> kf1 = Kf(name="KF1", num_points=11, num_states=6, active_states=np.arange(6))
    >>> kf1.time[:] = np.arange(11.0)
    >>> kf1.state[:] = np.arange(6.0)[:, np.newaxis]
    >>> groups = [np.array([0, 1, 2]), np.array([3, 4, 5])]
    >>> figs = plot_states(kf1, groups=groups)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> for fig in figs:
    ...     plt.close(fig)

    """
    if fields is None:
        fields = {"state": "State Estimates"}
    out = plot_covariance(  # type: ignore[call-overload, misc]
        kf1,
        kf2,
        truth=truth,
        opts=opts,
        skip_setup_plots=skip_setup_plots,
        return_err=return_err,
        groups=groups,
        fields=fields,
        **kwargs,
    )
    return out  # type: ignore[no-any-return]


# %% Functions - plot_tci
def plot_tci(
    time: _D,
    data: _N,
    *,
    solar_cycles: _D | None = None,
    solar_labels: list[str] | None = None,
    opts: Opts | None = None,
    skip_setup_plots: bool = False,
) -> Figure:
    """
    Plots the Thermosphere Climate Index (TCI).

    Parameters
    ----------
    time : (N,)
        Time
    data : (N,)
        Thermosphere Climate Index data
    solar_cycles : (A,) optional
        Solar cycle start times
    solar_labels : (A,) list of str
        Solar cycle labels
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle

    Notes
    -----
    #.  Written by David C. Stauffer in October 2023.

    Examples
    --------
    >>> from dstauffman.plotting import plot_tci
    >>> from dstauffman.aerospace import read_solar_cycles, read_tci_data
    >>> from dstauffman import get_data_dir
    >>> from matplotlib.dates import date2num
    >>> import numpy as np
    >>> folder = get_data_dir()
    >>> tci_file = folder / "tci_info.txt"
    >>> tci_data = read_tci_data(tci_file)
    >>> solar_file = folder / "Solar_Cycles.txt"
    >>> solar_data = read_solar_cycles(solar_file)
    >>> time = tci_data.Date.to_numpy()
    >>> data = tci_data.TCI.to_numpy().copy()
    >>> data[data < 0.0] = np.nan
    >>> solar_cycles = date2num(solar_data.Start[16:].to_numpy())
    >>> solar_labels = [f"SC {name}" for name in solar_data.Solar_Cycle[16:]]
    >>> fig = plot_tci(time, data, solar_cycles=solar_cycles, solar_labels=solar_labels)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)

    """
    if opts is None:
        opts = Opts()
    # Find the quintiles
    quintiles = np.nanpercentile(data, [20, 40, 60, 80, 100])
    quintile_names = ("Cold", "Cool", "Neutral", "Warm", "Hot")
    quintile_colors = ("xkcd:royal blue", "xkcd:azure", "xkcd:grey", "xkcd:tangerine", "xkcd:bright red")
    # Create the figure
    fig_ax: tuple[tuple[Figure, Axes]] = fig_ax_factory(1, 1)  # type: ignore[call-overload]
    fig, ax = fig_ax[0]
    # Plot the basic data
    title = "Thermosphere Climate Index"
    assert fig.canvas.manager is not None
    fig.canvas.manager.set_window_title(title)
    # fmt: off
    make_time_plot(
        title, time, data, units="W", second_units=("10^11 W", 1e-11), time_units="numpy",
        fig_ax=fig_ax, show_rms=False, legend_loc="none", ylabel="Power [W]", ylims=(0.0, 6.0e11),
    )
    # fmt: on
    if solar_cycles is not None:
        plot_phases(ax, solar_cycles, labels=solar_labels)
    for name, color, value in zip(quintile_names, quintile_colors, quintiles):
        ax.axhline(value, label=name, color=color)
        ax.annotate(name, (time[0], value), color=color, fontsize=16, verticalalignment="top", zorder=10)
    if not skip_setup_plots:
        setup_plots(fig, opts=opts)
    return fig


# %% Functions - plot_kp
def plot_kp(time: _D, data: _N, *, opts: Opts | None = None, skip_setup_plots: bool = False) -> Figure:
    """
    Plots the K planetary index 3-hourly data.

    Parameters
    ----------
    time : (N,)
        Time
    data : (N,)
        Planetary K index
    opts : class Opts, optional
        Plotting options
    skip_setup_plots : bool, optional, default is False
        Whether to skip the setup_plots step

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle

    Notes
    -----
    #.  Written by David C. Stauffer in May 2024.

    Examples
    --------
    >>> from dstauffman.plotting import plot_kp
    >>> from dstauffman.aerospace import read_kp_ap_nowcast
    >>> from dstauffman import get_data_dir
    >>> import numpy as np
    >>> folder = get_data_dir()
    >>> kp_file = folder / "Kp_ap_nowcast.txt"
    >>> kp_data = read_kp_ap_nowcast(kp_file)
    >>> time = kp_data.GMT.to_numpy()
    >>> data = kp_data.Kp.to_numpy().copy()
    >>> data[data < 0.0] = np.nan
    >>> fig = plot_kp(time, data)

    Close plots
    >>> import matplotlib.pyplot as plt
    >>> plt.close(fig)

    """
    if opts is None:
        opts = Opts()
    # calculate the colors
    kp_bins = np.array([-1e-5, 5.0, 6.0, 7.0, 8.0, 8.99, 100.0])
    delta_time = 0.120  # days
    data_clean = np.where(np.isnan(data) | (data < 0.0), 0.0, data)
    kp_color_ix = np_digitize(data_clean, kp_bins, right=True)
    kp_colormap = ListedColormap(
        ("xkcd:easter green", "xkcd:dandelion", "xkcd:tangerine", "xkcd:orange", "xkcd:bright red", "xkcd:red")
    )
    # create the figure
    fig_ax: tuple[tuple[Figure, Axes]] = fig_ax_factory(1, 1)  # type: ignore[call-overload]
    fig, ax = fig_ax[0]
    # plot the data
    title = "Estimated Planetary K index (3 hour data)"
    assert fig.canvas.manager is not None
    fig.canvas.manager.set_window_title(title)
    ax.plot([time[0], time[-1]], [data[0], data[-1]], ".", alpha=0.05)
    for t, d, b in zip(date2num(time), data, kp_color_ix):
        if ~np.isnan(d):
            ax.add_patch(
                Rectangle(
                    (t, 0),
                    delta_time,
                    d,
                    facecolor=kp_colormap.colors[b],  # type: ignore[index]
                    edgecolor="none",
                )
            )
    ax.set_ylabel("Kp index")
    ax.grid(True)
    ax.set_ylim(0.0, 9.0)
    ax.set_title(title)

    if not skip_setup_plots:
        setup_plots(fig, opts=opts)
    return fig


# %% Unit Test
if __name__ == "__main__":
    plt.ioff()
    unittest.main(module="dstauffman.tests.test_plotting_aerospace", exit=False)
    doctest.testmod(verbose=False)
