r"""
Test file for the `support` module of the "dstauffman.plotting" library.

Notes
-----
#.  Written by David C. Stauffer in December 2018.

"""

# %% Imports
from __future__ import annotations

import datetime as dt
import os
import pathlib
import platform
import tempfile
from types import SimpleNamespace
from typing import NotRequired, TYPE_CHECKING, TypedDict
import unittest
from unittest.mock import MagicMock, patch

from dstauffman import (
    get_tests_dir,
    HAVE_DS,
    HAVE_MPL,
    HAVE_NUMPY,
    HAVE_SCIPY,
    IS_WINDOWS,
    NP_DATETIME_UNITS,
    NP_NAT,
    NP_ONE_SECOND,
)
import dstauffman.plotting as plot

if HAVE_MPL:
    import matplotlib as mpl
    from matplotlib import colors
    import matplotlib.cm as cmx
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from PIL import PdfParser
if HAVE_NUMPY:
    import numpy as np
try:
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    _HAVE_QT = True
except ModuleNotFoundError:
    _HAVE_QT = False
except ImportError:
    _HAVE_QT = False

_HAVE_DISPLAY = plot.support._HAVE_DISPLAY
_HAVE_QT_PLATFORM = "QT_QPA_PLATFORM" not in os.environ or os.environ["QT_QPA_PLATFORM"] != "offscreen"

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    _N = NDArray[np.floating]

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


# %% plotting.DEFAULT_COLORMAP
class Test_plotting_DEFAULT_COLORMAP(unittest.TestCase):
    r"""
    Tests the plotting.DEFAULT_COLORMAP constant with the following cases:
        Exists
    """

    def test_exists(self) -> None:
        self.assertTrue(isinstance(plot.DEFAULT_COLORMAP, str))


# %% plotting.DEFAULT_CLASSIFICATION
class Test_plotting_DEFAULT_CLASSIFICATION(unittest.TestCase):
    r"""
    Tests the plotting.DEFAULT_CLASSIFICATION constant with the following cases:
        Exists
    """

    def test_exists(self) -> None:
        self.assertTrue(isinstance(plot.DEFAULT_CLASSIFICATION, str))


# %% plotting.COLOR_LISTS
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_COLOR_LISTS(unittest.TestCase):
    r"""
    Tests the plotting.COLOR_LISTS dictionary with the following cases:
        Nominal
    """

    def setUp(self) -> None:
        self.exp_keys = {
            "default", "same", "same_old", "single", "sing_off",
            "double", "vec", "quat", "dbl_off", "vec_off", "quat_off",
            "sing_diff", "dbl_diff", "vec_diff", "quat_diff", "sing_diff_r", "dbl_diff_r", "vec_diff_r", "quat_diff_r",
            "sing_comp", "dbl_comp", "vec_comp", "quat_comp", "sing_comp_r", "dbl_comp_r", "vec_comp_r", "quat_comp_r",
            "matlab", "matlab_gem", "matlab_glow", "matlab_old", "ltt_minmax", "gps_sats"
        }  # fmt: skip

    def test_nominal(self) -> None:
        self.assertEqual(set(plot.COLOR_LISTS.keys()), self.exp_keys)
        colormap = plot.COLOR_LISTS["quat_diff"]
        self.assertEqual(colormap.N, 8)
        self.assertEqual(colormap.colors[0], "xkcd:fuchsia")  # type: ignore[index]
        self.assertEqual(colormap.colors[7], "xkcd:chocolate")  # type: ignore[index]


# %% plotting.MyCustomToolbar
@unittest.skipIf(not HAVE_MPL or not _HAVE_QT, "Skipping due to missing matplotlib/Qt dependency.")
class Test_plotting_MyCustomToolbar(unittest.TestCase):
    r"""
    Tests the plotting.MyCustomToolbar class with the following cases:
        No nothing
        Next plot
        Prev plot
        Close all
        Multiple nexts
        Multiple prevs
    """

    def setUp(self) -> None:
        self.fig1 = plt.figure()
        self.fig2 = plt.figure()
        if not hasattr(self.fig1.canvas.toolbar, "addWidget"):
            self.tearDown()
            self.skipTest("Skipping due to matplotlib not using a Qt backend.")
        # TODO: note that all these attr-defined are false positives in matplotlib v3.8
        self.fig1.toolbar_custom_ = plot.MyCustomToolbar(self.fig1)  # type: ignore[attr-defined]
        self.fig2.toolbar_custom_ = plot.MyCustomToolbar(self.fig2)  # type: ignore[attr-defined]

    def test_do_nothing(self) -> None:
        self.assertEqual(plt.gcf().number, self.fig2.number)

    def test_next_plot(self) -> None:
        QTest.mouseClick(self.fig2.toolbar_custom_.btn_next_plot, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertEqual(plt.gcf().number, self.fig1.number)

    def test_prev_plot(self) -> None:
        QTest.mouseClick(self.fig2.toolbar_custom_.btn_prev_plot, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertEqual(plt.gcf().number, self.fig1.number)

    def test_close_all(self) -> None:
        self.assertTrue(plt.fignum_exists(self.fig1.number))
        self.assertTrue(plt.fignum_exists(self.fig2.number))
        QTest.mouseClick(self.fig1.toolbar_custom_.btn_close_all, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertFalse(plt.fignum_exists(self.fig1.number))
        self.assertFalse(plt.fignum_exists(self.fig2.number))

    def test_multiple_nexts(self) -> None:
        QTest.mouseClick(self.fig2.toolbar_custom_.btn_next_plot, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertEqual(plt.gcf().number, self.fig1.number)
        QTest.mouseClick(self.fig1.toolbar_custom_.btn_next_plot, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertEqual(plt.gcf().number, self.fig2.number)

    def test_multiple_prevs(self) -> None:
        QTest.mouseClick(self.fig2.toolbar_custom_.btn_prev_plot, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertEqual(plt.gcf().number, self.fig1.number)
        QTest.mouseClick(self.fig1.toolbar_custom_.btn_prev_plot, Qt.LeftButton)  # type: ignore[attr-defined]
        self.assertEqual(plt.gcf().number, self.fig2.number)

    def test_enter_and_exit_events(self) -> None:
        # TODO: this is not causing what I want to happen, the style changes aren't happening.
        QTest.mouseMove(self.fig1.toolbar_custom_.btn_next_plot, delay=100)  # type: ignore[attr-defined]
        QTest.mouseMove(self.fig1.toolbar_custom_.btn_prev_plot, delay=100)  # type: ignore[attr-defined]

    def tearDown(self) -> None:
        plt.close(self.fig1)
        plt.close(self.fig2)


# %% plotting.MyCustomToolbar - without Qt windows
@unittest.skipIf(not HAVE_MPL or not _HAVE_QT, "Skipping due to missing matplotlib/Qt dependency.")
class Test_plotting_MyCustomToolbar_no_qt_window(unittest.TestCase):
    r"""
    Tests the plotting.MyCustomToolbar class with the following cases:
        No toolbar (no display)
        Toolbar from a different GUI
    """

    def _check_no_buttons(self, toolbar: object) -> None:
        fig = SimpleNamespace(number=5, canvas=SimpleNamespace(toolbar=toolbar))
        with patch("dstauffman.plotting.support.QApplication") as mock_qapp:
            custom = plot.MyCustomToolbar(fig)  # type: ignore[arg-type]
        self.assertEqual(custom.fig_number, 5)
        self.assertFalse(hasattr(custom, "btn_next_plot"))
        # creating an application without a display would kill the whole process
        mock_qapp.assert_not_called()

    def test_no_toolbar(self) -> None:
        self._check_no_buttons(None)

    def test_other_gui(self) -> None:
        self._check_no_buttons(object())


# %% plotting.ColorMap
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_ColorMap(unittest.TestCase):
    r"""
    Tests the plotting.ColorMap class with the following cases:
        Nominal mode
        Using num_colors specifier
        No inputs
        get_color method
        get_smap method
        set_colors method
    """

    def setUp(self) -> None:
        # fmt: off
        self.colormap   = "Paired"
        self.low        = 0
        self.high       = 1
        self.num_colors = 5
        self.fig: Figure | None = None
        # fmt: on

    def test_nominal(self) -> None:
        cm = plot.ColorMap(self.colormap, self.low, self.high)
        self.assertTrue(cm.get_color(self.low))

    def test_num_colors(self) -> None:
        cm = plot.ColorMap(self.colormap, num_colors=self.num_colors)
        self.assertTrue(cm.get_color(self.low))

    def test_no_inputs(self) -> None:
        cm = plot.ColorMap()
        self.assertTrue(cm.get_color(self.low))

    def test_get_color(self) -> None:
        cm = plot.ColorMap(num_colors=self.num_colors)
        for i in range(self.num_colors):
            self.assertTrue(cm.get_color(i))

    def test_get_smap(self) -> None:
        cm = plot.ColorMap()
        smap = cm.get_smap()
        self.assertTrue(isinstance(smap, cmx.ScalarMappable))

    def test_set_colors(self) -> None:
        cm = plot.ColorMap(num_colors=5)
        self.fig = plt.figure()
        ax = self.fig.add_subplot(111)
        cm.set_colors(ax)
        ax.plot(0, 0)
        self.assertTrue(True)

    def test_set_color_failure(self) -> None:
        cm = plot.ColorMap()
        self.fig = plt.figure()
        ax = self.fig.add_subplot(111)
        ax.plot(0, 0)
        with self.assertRaises(ValueError):
            cm.set_colors(ax)

    def test_existing_colormap(self) -> None:
        colormap = colors.ListedColormap(["r", "g", "b"])
        cm = plot.ColorMap(colormap, num_colors=3)
        red = cm.get_color(0)
        green = cm.get_color(1)
        blue = cm.get_color(2)
        self.assertEqual(red, (1.0, 0, 0, 1))
        self.assertEqual(green, (0.0, 0.5, 0, 1))
        self.assertEqual(blue, (0.0, 0, 1, 1))

    def test_colormap_rollovers(self) -> None:
        colormap = colors.ListedColormap(["r", "g", "b"])
        cm = plot.ColorMap(colormap, num_colors=12)
        r = (1.0, 0.0, 0.0, 1.0)  # colors 0-3
        g = (0.0, 0.5, 0.0, 1.0)  # colors 4-7
        b = (0.0, 0.0, 1.0, 1.0)  # colors 8-11, then repeats at 12 (mod by 12)
        self.assertEqual(cm.get_color(0), r)
        self.assertEqual(cm.get_color(1), r)
        self.assertEqual(cm.get_color(4), g)
        self.assertEqual(cm.get_color(10), b)
        self.assertEqual(cm.get_color(11), b)
        self.assertEqual(cm.get_color(12), r)
        self.assertEqual(cm.get_color(20), b)

    def test_specific_cmaps(self) -> None:
        cm_viridis = plot.ColorMap("viridis", num_colors=4)
        exp_vir_color1 = (0.190631, 0.407061, 0.556089, 1.0)
        self.assertEqual(cm_viridis.get_color(1), exp_vir_color1)
        cm_tab10 = plot.ColorMap("tab10", num_colors=4)
        exp_tab_color1 = (1.0, 0.4980392156862745, 0.054901960784313725, 1.0)
        tab_color1 = cm_tab10.get_color(1)
        for i in range(4):
            self.assertAlmostEqual(tab_color1[i], exp_tab_color1[i], 12)

    def tearDown(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)


# %% plotting.is_notebook
class Test_plotting_is_notebook(unittest.TestCase):
    r"""
    Tests the plotting.is_notebook function with the following cases:
        Nominal (assumed to not be a notebook)
    """

    def test_nominal(self) -> None:
        self.assertFalse(plot.is_notebook())


# %% plotting.close_all
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_close_all(unittest.TestCase):
    r"""
    Tests the plotting.close_all function with the following cases:
        Nominal
        Specified list
    """

    def test_nominal(self) -> None:
        fig1 = plt.figure()
        fig2 = plt.figure()
        self.assertTrue(plt.fignum_exists(fig1.number))
        self.assertTrue(plt.fignum_exists(fig2.number))
        plot.close_all()
        self.assertFalse(plt.fignum_exists(fig1.number))
        self.assertFalse(plt.fignum_exists(fig2.number))

    def test_list_and_single_fig(self) -> None:
        fig1 = plt.figure()
        fig2 = plt.figure()
        self.assertTrue(plt.fignum_exists(fig1.number))
        self.assertTrue(plt.fignum_exists(fig2.number))
        plot.close_all([fig1])
        self.assertFalse(plt.fignum_exists(fig1.number))
        self.assertTrue(plt.fignum_exists(fig2.number))
        plot.close_all(fig2)
        self.assertFalse(plt.fignum_exists(fig1.number))
        self.assertFalse(plt.fignum_exists(fig2.number))


# %% plotting.get_nondeg_colorlists
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_get_nondeg_colorlists(unittest.TestCase):
    r"""
    Tests the plotting.get_nondeg_colorlists function with the following cases:
        One
        Two
        Three
        Four
        5-10
        More than 10
    """

    def test_one(self) -> None:
        clist = plot.get_nondeg_colorlists(1)
        self.assertEqual(clist.N, 3)
        self.assertEqual(clist.colors[0], "#1f77b4")  # type: ignore[index]
        self.assertEqual(clist.colors[1], "xkcd:blue")  # type: ignore[index]
        self.assertEqual(clist.colors[2], "#1f77b4")  # type: ignore[index]

    def test_two(self) -> None:
        clist = plot.get_nondeg_colorlists(2)
        self.assertEqual(clist.N, 6)
        self.assertEqual(clist.colors[0], "xkcd:red")  # type: ignore[index]
        self.assertEqual(clist.colors[2], "xkcd:fuchsia")  # type: ignore[index]
        self.assertEqual(clist.colors[4], "xkcd:red")  # type: ignore[index]

    def test_three(self) -> None:
        clist = plot.get_nondeg_colorlists(3)
        self.assertEqual(clist.N, 9)
        self.assertEqual(clist.colors[0], "xkcd:red")  # type: ignore[index]
        self.assertEqual(clist.colors[3], "xkcd:fuchsia")  # type: ignore[index]
        self.assertEqual(clist.colors[6], "xkcd:red")  # type: ignore[index]

    def test_four(self) -> None:
        clist = plot.get_nondeg_colorlists(4)
        self.assertEqual(clist.N, 12)
        self.assertEqual(clist.colors[0], "xkcd:red")  # type: ignore[index]
        self.assertEqual(clist.colors[4], "xkcd:fuchsia")  # type: ignore[index]
        self.assertEqual(clist.colors[8], "xkcd:red")  # type: ignore[index]

    def test_five_to_ten(self) -> None:
        cmap = mpl.colormaps["tab20"]
        exp1 = cmap.colors[0]  # type: ignore[attr-defined]
        exp2 = cmap.colors[1]  # type: ignore[attr-defined]
        for i in [5, 8, 10]:
            clist = plot.get_nondeg_colorlists(i)
            self.assertEqual(clist.N, 3 * i)
            self.assertEqual(clist.colors[0], exp1)  # type: ignore[index]
            self.assertEqual(clist.colors[i], exp2)  # type: ignore[index]
            self.assertEqual(clist.colors[2 * i], exp1)  # type: ignore[index]

    def test_lots(self) -> None:
        cmap = mpl.colormaps["tab20"]
        exp1 = cmap.colors[0]  # type: ignore[attr-defined]
        exp2 = cmap.colors[1]  # type: ignore[attr-defined]
        for i in [11, 15, 20, 50]:
            clist = plot.get_nondeg_colorlists(i)
            self.assertEqual(clist.N, 3 * i)
            self.assertEqual(clist.colors[0], exp1)  # type: ignore[index]
            self.assertEqual(clist.colors[i], exp2)  # type: ignore[index]
            self.assertEqual(clist.colors[2 * i], exp1)  # type: ignore[index]


# %% plotting.ignore_plot_data
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_plotting_ignore_plot_data(unittest.TestCase):
    r"""
    Tests the plotting.ignore_plot_data function with the following cases:
        None
        Not ignoring
        Ignoring full data
        Ignoring specific columns
    """

    def setUp(self) -> None:
        self.data = np.zeros((3, 10))
        self.ignore_empties = True

    def test_none(self) -> None:
        ignore = plot.ignore_plot_data(None, True)
        self.assertTrue(ignore)
        ignore = plot.ignore_plot_data(None, False)
        self.assertTrue(ignore)
        ignore = plot.ignore_plot_data(None, False, 0)
        self.assertTrue(ignore)
        ignore = plot.ignore_plot_data(None, True, 0)
        self.assertTrue(ignore)

    def test_not_ignoring(self) -> None:
        ignore = plot.ignore_plot_data(self.data, False)
        self.assertFalse(ignore)
        ignore = plot.ignore_plot_data(self.data, False, 0)
        self.assertFalse(ignore)

    def test_ignoring_no_col(self) -> None:
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties)
        self.assertTrue(ignore)
        self.data[1, 2] = np.nan
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties)
        self.assertTrue(ignore)
        self.data[2, 5] = 0.1
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties)
        self.assertFalse(ignore)

    def test_ignoring_col(self) -> None:
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties, 1)
        self.assertTrue(ignore)
        self.data[1, 2] = np.nan
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties, 0)
        self.assertTrue(ignore)
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties, 1)
        self.assertTrue(ignore)
        self.data[2, 5] = 0.1
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties, 0)
        self.assertTrue(ignore)
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties, 1)
        self.assertTrue(ignore)
        ignore = plot.ignore_plot_data(self.data, self.ignore_empties, 5)
        self.assertFalse(ignore)


# %% plotting.whitten
class Test_plotting_whitten(unittest.TestCase):
    r"""
    Tests the plotting.whitten function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        new_color = plot.whitten((1.0, 0.4, 0.0))
        self.assertEqual(new_color, (1.0, 0.58, 0.3))

    def test_blacken(self) -> None:
        new_color = plot.whitten((1.0, 0.4, 0.0, 0.5), white=(0.0, 0.0, 0.0, 0.0), delta=0.5)
        self.assertEqual(new_color, (0.5, 0.2, 0.0, 0.25))


# %% plotting.get_figure_title
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_get_figure_title(unittest.TestCase):
    r"""
    Tests the plotting.get_figure_title function with the following cases:
        Window title
        Overall title
        Axes title
        No titles
        No window manager
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.manager = self.fig.canvas.manager

    def _check(self, window: str | None, exp: str, throw_warning: bool) -> None:
        with patch.object(self.manager, "get_window_title", return_value=window):
            self.assertEqual(plot.get_figure_title(self.fig), exp)
            self.assertEqual(plot.get_figure_title(self.fig, raise_warning=True), (exp, throw_warning))

    def test_window_title(self) -> None:
        self.fig.suptitle("Overall")
        self._check("Window", "Window", False)

    def test_fallbacks(self) -> None:
        for window in (None, "", "image"):
            with self.subTest(window=window):
                self.fig.clear()
                # no titles
                self._check(window, window or "None", True)
                # only an axes title
                self.fig.add_subplot().set_title("Axes")
                self._check(window, "Axes", True)
                # both titles
                self.fig.suptitle("Overall")
                self._check(window, "Overall", True)
                # an empty overall title
                self.fig.suptitle("")
                self._check(window, "Axes", True)

    def test_empty_axes_title(self) -> None:
        self.fig.add_subplot()
        self._check(None, "None", True)

    def test_no_manager(self) -> None:
        self.fig.suptitle("Overall")
        with patch.object(self.fig.canvas, "manager", None):
            self.assertEqual(plot.get_figure_title(self.fig, raise_warning=True), ("Overall", True))

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.resolve_name
class Test_plotting_resolve_name(unittest.TestCase):
    r"""
    Tests the plotting.resolve_name function with the following cases:
        Nominal (Windows)
        Nominal (Unix)
        No bad chars
        Different replacements (x3)
    """

    def setUp(self) -> None:
        self.bad_name = r"Bad name /\ <>!.png"
        self.exp_win = "Bad name __ __!.png"
        self.exp_unix = r"Bad name _\ <>!.png"

    def test_nominal(self) -> None:
        new_name = plot.resolve_name(self.bad_name)
        if IS_WINDOWS:
            self.assertEqual(new_name, self.exp_win)  # pragma: noc unix
        else:
            self.assertEqual(new_name, self.exp_unix)  # pragma: noc windows

    def test_nominal_win(self) -> None:
        new_name = plot.resolve_name(self.bad_name, force_win=True)
        self.assertEqual(new_name, self.exp_win)

    def test_nominal_unix(self) -> None:
        new_name = plot.resolve_name(self.bad_name, force_win=False)
        self.assertEqual(new_name, self.exp_unix)

    def test_no_bad_chars(self) -> None:
        good_name = "Good name - Nice job.txt"
        new_name = plot.resolve_name(good_name)
        self.assertEqual(new_name, good_name)

    def test_different_replacements(self) -> None:
        bad_name = 'new <>:"/\\|?*text'
        new_name = plot.resolve_name(bad_name, force_win=True, rep_token="X")  # noqa: S106
        self.assertEqual(new_name, "new XXXXXXXXXtext")
        new_name = plot.resolve_name(bad_name, force_win=True, rep_token="")
        self.assertEqual(new_name, "new text")
        new_name = plot.resolve_name(bad_name, force_win=True, rep_token="YY")  # noqa: S106
        self.assertEqual(new_name, "new YYYYYYYYYYYYYYYYYYtext")

    def test_newlines(self) -> None:
        bad_name = "Hello\nWorld.jpg"
        new_name = plot.resolve_name(bad_name)
        self.assertEqual(new_name, "Hello_World.jpg")


# %% plotting.storefig
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_storefig(unittest.TestCase):
    r"""
    Tests the plotting.storefig function with the following cases:
        saving one plot to disk
        saving one plot to multiple plot types
        saving multiple plots to one plot type
        saving to a bad folder location (should raise error)
        specifying a bad plot type (should raise error)
    """

    time: _N
    data: _N
    title: str
    folder: pathlib.Path
    plot_type: str
    fig: Figure
    this_filename: pathlib.Path | None
    show_warn: bool

    @classmethod
    def setUpClass(cls) -> None:
        # create data
        cls.time = np.arange(0, 10, 0.1)
        cls.data = np.sin(cls.time)
        cls.title = "Test Plot"
        cls.folder = get_tests_dir()
        cls.plot_type = "png"
        # create the figure and set the title
        cls.fig = plt.figure()
        assert cls.fig.canvas.manager is not None
        cls.fig.canvas.manager.set_window_title(cls.title)
        # add an axis and plot the data
        ax = cls.fig.add_subplot(111)
        ax.plot(cls.time, cls.data)
        # add labels and legends
        ax.set_xlabel("Time [year]")
        ax.set_ylabel("Value [units]")
        ax.set_title(cls.title)
        # show a grid
        ax.grid(True)
        cls.this_filename = None
        # suppress warnings for no display
        cls.show_warn = _HAVE_DISPLAY

    def test_saving(self) -> None:
        plot.storefig(self.fig, self.folder, self.plot_type, self.show_warn)
        # assert that file exists
        self.this_filename = self.folder.joinpath(self.title + "." + self.plot_type)
        self.assertTrue(self.this_filename.is_file())

    def test_multiple_plot_types(self) -> None:
        plot_types = ["png", "svg"]
        plot.storefig(self.fig, self.folder, plot_types, self.show_warn)
        # assert that files exist
        for this_type in plot_types:
            self.this_filename = self.folder.joinpath(self.title + "." + this_type)
            self.assertTrue(self.this_filename.is_file())

    def test_save_as_jpg(self) -> None:
        # Note: this test case can fail if PIL is not installed, try "pip install Pillow"
        plot.storefig(self.fig, self.folder, "jpg", self.show_warn)
        # assert that files exist
        self.this_filename = self.folder.joinpath(self.title + ".jpg")
        self.assertTrue(self.this_filename.is_file())

    def test_multiple_figures(self) -> None:
        plot.storefig([self.fig, self.fig], self.folder, self.plot_type, self.show_warn)
        # assert that file exists
        self.this_filename = self.folder.joinpath(self.title + "." + self.plot_type)
        self.assertTrue(self.this_filename.is_file())

    def test_bad_folder(self) -> None:
        with self.assertRaises(ValueError):
            plot.storefig(self.fig, "X:\\non_existant_path", show_warn=self.show_warn)
        pass  # TODO: add some more tests

    def test_bad_plot_type(self) -> None:
        with self.assertRaises(ValueError):
            plot.storefig(self.fig, self.folder, "bad_type", self.show_warn)
        self.assertFalse(self.folder.joinpath(self.title + ".bad_type").exists())

    def test_tuple_of_plot_types(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            plot.storefig(self.fig, folder, ("png", "svg"), self.show_warn)
            files = {x.name for x in pathlib.Path(folder).iterdir()}
        self.assertEqual(files, {self.title + ".png", self.title + ".svg"})

    def test_bad_characters(self) -> None:
        # change to bad name
        manager = self.fig.canvas.manager
        assert manager is not None
        manager.set_window_title("Bad < > / names")
        if not _HAVE_DISPLAY:  # pragma: no cover
            self.fig.axes[0].set_title("Bad < > / names")
        # save file
        plot.storefig(self.fig, self.folder, self.plot_type, self.show_warn)
        # restore filename
        manager.set_window_title(self.title)
        if not _HAVE_DISPLAY:  # pragma: no cover
            self.fig.axes[0].set_title(self.title)
        # assert that file exists
        if platform.system() == "Windows":
            self.this_filename = self.folder.joinpath("Bad _ _ _ names" + "." + self.plot_type)  # pragma: noc unix
        else:
            self.this_filename = self.folder.joinpath("Bad < > _ names" + "." + self.plot_type)  # pragma: noc windows
        self.assertTrue(self.this_filename.is_file())

    def tearDown(self) -> None:
        # remove file
        if self.this_filename is not None:
            self.this_filename.unlink(missing_ok=True)

    @classmethod
    def tearDownClass(cls) -> None:
        plt.close(cls.fig)


# %% plotting.titleprefix
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_titleprefix(unittest.TestCase):
    r"""
    Tests the plotting.titleprefix function with the following cases:
        normal use
        null prefix
        multiple figures
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.title = "Figure Title"
        self.prefix = "Prefix"
        assert self.fig.canvas.manager is not None
        self.fig.canvas.manager.set_window_title(self.title)
        x = np.arange(0, 10, 0.1)
        y = np.sin(x)
        ax = self.fig.add_subplot(111)
        ax.plot(x, y)
        ax.set_title("X vs Y")

    def test_normal(self) -> None:
        plot.titleprefix(self.fig, self.prefix)

    def test_null_prefix(self) -> None:
        plot.titleprefix(self.fig)

    def test_multiple_figs(self) -> None:
        plot.titleprefix([self.fig, self.fig], self.prefix)

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.disp_xlimits
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_disp_xlimits(unittest.TestCase):
    r"""
    Tests the plotting.disp_xlimits function with the following cases:
        Normal use
        Null action
        Only xmin
        Only xmax
        Multiple figures
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.xmin = 2
        self.xmax = 5
        x = np.arange(0, 10, 0.1)
        y = np.sin(x)
        ax = self.fig.add_subplot(111)
        ax.plot(x, y)

    def test_normal(self) -> None:
        plot.disp_xlimits(self.fig, self.xmin, self.xmax)

    def test_null_action(self) -> None:
        plot.disp_xlimits(self.fig)

    def test_just_xmin(self) -> None:
        plot.disp_xlimits(self.fig, xmin=self.xmin)

    def test_just_xmax(self) -> None:
        plot.disp_xlimits(self.fig, xmax=self.xmax)

    def test_multiple_figs(self) -> None:
        plot.disp_xlimits([self.fig, self.fig], self.xmin, self.xmax)

    def test_inf(self) -> None:
        plot.disp_xlimits(self.fig, xmin=-np.inf)
        plot.disp_xlimits(self.fig, xmax=np.inf)

    def test_nat(self) -> None:
        plot.disp_xlimits(self.fig, xmin=NP_NAT, xmax=self.xmax)
        plot.disp_xlimits(self.fig, xmax=NP_NAT, xmin=self.xmin)

    def test_datetime(self) -> None:
        plot.disp_xlimits(self.fig, xmin=np.inf, xmax=dt.datetime(2020, 4, 15, 0, 0, 0))

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.zoom_ylim
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_zoom_ylim(unittest.TestCase):
    r"""
    Tests the plotting.zoom_ylim function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        assert self.fig.canvas.manager is not None
        self.fig.canvas.manager.set_window_title("Figure Title")
        self.ax = self.fig.add_subplot(111)
        self.time = np.arange(1, 10, 0.1)
        self.data = self.time**2
        self.ax.plot(self.time, self.data)
        self.ax.set_title("X vs Y")
        self.t_start = 3
        self.t_final = 5.0000001

    def test_nominal(self) -> None:
        plot.disp_xlimits(self.fig, self.t_start, self.t_final)
        old_ymin, old_ymax = self.ax.get_ylim()
        plot.zoom_ylim(self.ax, self.time, self.data, t_start=self.t_start, t_final=self.t_final)
        new_ymin, new_ymax = self.ax.get_ylim()
        self.assertGreater(old_ymax, new_ymax)
        self.assertLess(old_ymin, new_ymin)

    def test_no_zoom_out(self) -> None:
        old_ymin, old_ymax = self.ax.get_ylim()
        plot.zoom_ylim(self.ax, self.time, self.data, pad=2.0, zoom="in")
        new_ymin, new_ymax = self.ax.get_ylim()
        self.assertEqual(old_ymax, new_ymax)
        self.assertEqual(old_ymin, new_ymin)
        plot.zoom_ylim(self.ax, self.time, self.data, pad=2.0)
        new_ymin, new_ymax = self.ax.get_ylim()
        self.assertLess(old_ymax, new_ymax)
        self.assertGreater(old_ymin, new_ymin)

    def test_no_zoom_in(self) -> None:
        old_ymin, old_ymax = self.ax.get_ylim()
        plot.zoom_ylim(self.ax, self.time, self.data, t_start=self.t_start, t_final=self.t_final, zoom="out")
        new_ymin, new_ymax = self.ax.get_ylim()
        self.assertEqual(old_ymax, new_ymax)
        self.assertEqual(old_ymin, new_ymin)
        plot.zoom_ylim(self.ax, self.time, self.data, t_start=self.t_start, t_final=self.t_final, zoom="in")
        new_ymin, new_ymax = self.ax.get_ylim()
        self.assertGreater(old_ymax, new_ymax)
        self.assertLess(old_ymin, new_ymin)

    def test_bad_pad(self) -> None:
        with self.assertRaises(ValueError):
            plot.zoom_ylim(self.ax, self.time, self.data, pad=-10)

    def test_no_pad(self) -> None:
        plot.disp_xlimits(self.fig, self.t_start, self.t_final)
        old_ymin, old_ymax = self.ax.get_ylim()
        plot.zoom_ylim(self.ax, self.time, self.data, t_start=self.t_start, t_final=self.t_final, pad=0)
        new_ymin, new_ymax = self.ax.get_ylim()
        self.assertGreater(old_ymax, new_ymax)
        self.assertLess(old_ymin, new_ymin)
        self.assertAlmostEqual(new_ymin, self.t_start**2)
        self.assertAlmostEqual(new_ymax, self.t_final**2, places=4)

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.figmenu
@unittest.skipIf(not HAVE_MPL or not _HAVE_QT, "Skipping due to missing matplotlib/Qt dependency.")
class Test_plotting_figmenu(unittest.TestCase):
    r"""
    Tests the plotting.figmenu function with the following cases:
        One input
        List input
    """

    def setUp(self) -> None:
        self.fig1 = plt.figure()
        self.fig2 = plt.figure()

    def test_one_input(self) -> None:
        plot.figmenu(self.fig1)

    def test_list_input(self) -> None:
        plot.figmenu([self.fig1, self.fig2])

    def tearDown(self) -> None:
        plt.close(self.fig1)
        plt.close(self.fig2)


# %% plotting.rgb_ints_to_hex
class Test_plotting_rgb_ints_to_hex(unittest.TestCase):
    r"""
    Tests the plotting.rgb_ints_to_hex function with the following cases:
        Nominal
        Out of range
    """

    def setUp(self) -> None:
        self.colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (79, 129, 189), (0, 0, 0)]
        self.hex_codes = ["#ff0000", "#00ff00", "#0000ff", "#4f81bd", "#000000"]

    def test_nominal(self) -> None:
        for ix, this_color in enumerate(self.colors):
            hex_codes = plot.rgb_ints_to_hex(this_color)
            self.assertEqual(hex_codes, self.hex_codes[ix])

    def test_bad_range(self) -> None:
        hex_code = plot.rgb_ints_to_hex((-100, 500, 9))
        self.assertEqual(hex_code, "#00ff09")


# %% plotting.get_screen_resolution
@unittest.skipIf(not _HAVE_QT or not _HAVE_QT_PLATFORM or not _HAVE_DISPLAY, "Skipping due to missing Qt/display dependency.")
class Test_plotting_get_screen_resolution(unittest.TestCase):
    r"""
    Tests the plotting.get_screen_resolution function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        screen_width, screen_height = plot.get_screen_resolution()
        self.assertGreater(screen_width, 0)
        self.assertGreater(screen_height, 0)


@unittest.skipIf(not _HAVE_QT, "Skipping due to missing Qt dependency.")
class Test_plotting_get_screen_resolution_no_display(unittest.TestCase):
    r"""
    Tests the plotting.get_screen_resolution function with the following cases:
        No display
    """

    def test_no_display(self) -> None:
        with (
            patch("dstauffman.plotting.support._HAVE_DISPLAY", False),
            patch("dstauffman.plotting.support.QApplication") as mock_qapp,
        ):
            self.assertEqual(plot.get_screen_resolution(), (0, 0))
        mock_qapp.assert_not_called()


# %% plotting.show_zero_ylim
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_show_zero_ylim(unittest.TestCase):
    r"""
    Tests the plotting.show_zero_ylim function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)

    def test_no_change(self) -> None:
        self.ax.plot([1, 5, 10], [200, -150, 240], ".-")
        plot.show_zero_ylim(self.ax)

    def test_all_positive(self) -> None:
        self.ax.plot([1, 5, 10], [200, 250, 240], ".-")
        plot.show_zero_ylim(self.ax)

    def test_all_negative(self) -> None:
        self.ax.plot([1, 5, 10], [-200, -250, -240], ".-")
        plot.show_zero_ylim(self.ax)

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.plot_second_units_wrapper
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_second_units_wrapper(unittest.TestCase):
    r"""
    Tests the plotting.plot_second_units_wrapper function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.description = "Values over time"
        self.ylabel = "Value [rad]"
        self.second_units: int | float | tuple[str, float] | None = None
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)
        self.ax.plot([1, 5, 10], [1e-6, 3e-6, 2.5e-6], ".-")
        self.ax.set_ylabel(self.ylabel)
        self.ax.set_title(self.description)

    def test_none(self) -> None:
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNone(ax2)

    def test_int(self) -> None:
        self.second_units = 100
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNotNone(ax2)
        self.assertEqual(ax2.get_ylabel(), "")  # type: ignore[union-attr]

    def test_float(self) -> None:
        self.second_units = 100.0
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNotNone(ax2)
        self.assertEqual(ax2.get_ylabel(), "")  # type: ignore[union-attr]

    def test_zero(self) -> None:
        self.second_units = 0.0
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNone(ax2)
        self.second_units = ("new", 0)
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNone(ax2)

    def test_nan(self) -> None:
        self.second_units = np.nan
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNone(ax2)
        self.second_units = ("new", np.nan)
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNone(ax2)

    def test_full_replace(self) -> None:
        self.second_units = ("Better Units [µrad]", 1e6)
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNotNone(ax2)
        self.assertEqual(ax2.get_ylabel(), "Better Units [µrad]")  # type: ignore[union-attr]

    def test_units_only(self) -> None:
        self.second_units = ("mrad", 1e3)
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), self.ylabel)
        self.assertIsNotNone(ax2)
        self.assertEqual(ax2.get_ylabel(), "Value [mrad]")  # type: ignore[union-attr]

    def test_no_units(self) -> None:
        self.ax.set_ylabel("Value")
        self.second_units = ("New Value", 1e3)
        ax2 = plot.plot_second_units_wrapper(self.ax, self.second_units)
        self.assertEqual(self.ax.get_ylabel(), "Value")
        self.assertIsNotNone(ax2)
        self.assertEqual(ax2.get_ylabel(), "New Value")  # type: ignore[union-attr]

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.plot_second_yunits
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_second_yunits(unittest.TestCase):
    r"""
    Tests the plotting.plot_second_yunits function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)
        self.ax.plot([1, 5, 10], [1e-6, 3e-6, 2.5e-6], ".-")
        self.ax.set_ylabel("Value [rad]")
        self.ylab = "Value [µrad]"
        self.multiplier = 1e6

    def test_nominal(self) -> None:
        ax2 = plot.plot_second_yunits(self.ax, self.ylab, self.multiplier)
        self.assertEqual(self.ax.get_ylabel(), "Value [rad]")
        self.assertEqual(ax2.get_ylabel(), self.ylab)

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.get_rms_indices
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_plotting_get_rms_indices(unittest.TestCase):
    r"""
    Tests the plotting.get_rms_indices function with the following cases:
        Nominal
        TBD
    """

    def setUp(self) -> None:
        # fmt: off
        self.time_one       = np.arange(11)
        self.time_two       = np.arange(2, 13)
        self.time_overlap   = np.arange(2, 11)
        self.xmin           = 1
        self.xmax           = 8
        self.exp: plot.support._RmsIndices = {}  # type: ignore[typeddict-item]
        self.exp["one"]     = np.array([False,  True,  True,  True,  True,  True,  True,  True,  True, False, False], dtype=bool)
        self.exp["two"]     = np.array([ True,  True,  True,  True,  True,  True,  True, False, False, False, False], dtype=bool)
        self.exp["overlap"] = np.array([ True,  True,  True,  True,  True,  True,  True, False, False], dtype=bool)
        self.exp["pts"]     = [1, 8]
        # fmt: on

    def test_nominal(self) -> None:
        ix = plot.get_rms_indices(self.time_one, self.time_two, self.time_overlap, xmin=self.xmin, xmax=self.xmax)
        for key in ix:
            np.testing.assert_array_equal(ix[key], self.exp[key])  # type: ignore[literal-required]  # ty: ignore[non-literal-typed-dict-key]

    def test_only_time_one(self) -> None:
        self.exp["two"] = np.array([], dtype=bool)
        self.exp["overlap"] = np.array([], dtype=bool)
        ix = plot.get_rms_indices(self.time_one, None, None, xmin=self.xmin, xmax=self.xmax)
        for key in ix:
            np.testing.assert_array_equal(ix[key], self.exp[key])  # type: ignore[literal-required]  # ty: ignore[non-literal-typed-dict-key]

    def test_no_bounds(self) -> None:
        self.exp["one"].fill(True)
        self.exp["two"].fill(True)
        self.exp["overlap"].fill(True)
        self.exp["pts"] = [0, 12]
        ix = plot.get_rms_indices(self.time_one, self.time_two, self.time_overlap)
        for key in ix:
            np.testing.assert_array_equal(ix[key], self.exp[key])  # type: ignore[literal-required]  # ty: ignore[non-literal-typed-dict-key]

    def test_datetime64(self) -> None:
        date_zero = np.datetime64("2026-01-15T08:00:00", NP_DATETIME_UNITS)
        time_one = date_zero + self.time_one * NP_ONE_SECOND
        time_two = date_zero + self.time_two * NP_ONE_SECOND
        time_overlap = date_zero + self.time_overlap * NP_ONE_SECOND
        xmin = date_zero + self.xmin * NP_ONE_SECOND
        xmax = date_zero + self.xmax * NP_ONE_SECOND
        ix = plot.get_rms_indices(time_one, time_two, time_overlap, xmin=xmin, xmax=xmax)
        self.exp["pts"] = [date_zero + x * NP_ONE_SECOND for x in self.exp["pts"]]  # type: ignore[misc]
        for key in ix:
            np.testing.assert_array_equal(ix[key], self.exp[key])  # type: ignore[literal-required]  # ty: ignore[non-literal-typed-dict-key]

    def test_datetime(self) -> None:
        date_zero = dt.datetime(2026, 1, 15, 9, 0, 0)
        ONE_SECOND = dt.timedelta(seconds=1)
        time_one = date_zero + self.time_one * ONE_SECOND  # type: ignore[operator]  # ty: ignore[unsupported-operator]
        time_two = date_zero + self.time_two * ONE_SECOND  # type: ignore[operator]  # ty: ignore[unsupported-operator]
        time_overlap = date_zero + self.time_overlap * ONE_SECOND  # type: ignore[operator]  # ty: ignore[unsupported-operator]
        xmin = date_zero + self.xmin * ONE_SECOND
        xmax = date_zero + self.xmax * ONE_SECOND
        ix = plot.get_rms_indices(time_one, time_two, time_overlap, xmin=xmin, xmax=xmax)
        self.exp["pts"] = [date_zero + x * ONE_SECOND for x in self.exp["pts"]]  # type: ignore[misc]
        for key in ix:
            np.testing.assert_array_equal(ix[key], self.exp[key])  # type: ignore[literal-required]  # ty: ignore[non-literal-typed-dict-key]


# %% plotting.plot_vert_lines
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_vert_lines(unittest.TestCase):
    r"""
    Tests the plotting.plot_vert_lines function with the following cases:
        Nominal
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)
        self.ax.plot(np.arange(10), np.arange(10), label="Data")
        self.x = (2, 5)

    def test_nominal(self) -> None:
        plot.plot_vert_lines(self.ax, self.x, show_in_legend=False)
        self.ax.legend()

    def test_no_legend(self) -> None:
        plot.plot_vert_lines(self.ax, self.x, show_in_legend=True)
        self.ax.legend()

    def test_multiple_lines(self) -> None:
        labels = ["Line 1", "Line 2", "Line 3", "Line 4"]
        colormap = colors.ListedColormap(["r", "g", "b", "k"])
        plot.plot_vert_lines(self.ax, [1, 2.5, 3.5, 8], show_in_legend=True, labels=labels, colormap=colormap)  # type: ignore[arg-type]
        self.ax.legend()

    def test_multiple_unlabeled(self) -> None:
        plot.plot_vert_lines(self.ax, np.arange(0.5, 7.5, 1.0), show_in_legend=False)
        self.ax.legend()

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.plot_phases
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_phases(unittest.TestCase):
    r"""
    Tests the plotting.plot_phases function with the following cases:
        Single time
        End times
        No labels
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        assert self.fig.canvas.manager is not None
        self.fig.canvas.manager.set_window_title("Sine Wave")
        self.ax = self.fig.add_subplot(111)
        time = np.arange(101)
        data = np.cos(time / 10)
        self.times = np.array([5, 20, 60, 90])
        self.times2 = np.array([[5, 20, 60, 90], [10, 60, 90, 95]])
        self.ax.plot(time, data, ".-")
        self.colormap = "tab10"
        self.cm = colors.ListedColormap(("red", "green", "xkcd:red", "xkcd:green"))
        self.labels = ["Part 1", "Phase 2", "Watch Out", "Final"]

    def test_single_time(self) -> None:
        plot.plot_phases(self.ax, self.times, self.colormap, self.labels)

    def test_with_end_times(self) -> None:
        plot.plot_phases(self.ax, self.times2, self.cm, self.labels)

    def test_no_labels(self) -> None:
        plot.plot_phases(self.ax, self.times, colormap=self.colormap)

    def test_no_colormap(self) -> None:
        plot.plot_phases(self.ax, self.times, labels=self.labels)

    def test_group_all_defaults(self) -> None:
        plot.plot_phases(self.ax, self.times, group_all=True)

    def test_group_all(self) -> None:
        plot.plot_phases(self.ax, self.times, group_all=True, labels=self.labels[0], colormap="red")

    def test_tuple(self) -> None:
        plot.plot_phases(self.ax, (10, 30), labels=["Phase"])

    def test_tuple2(self) -> None:
        plot.plot_phases(self.ax, (self.times2[0, :], self.times2[1, :]), colormap=self.colormap, labels=self.labels)

    def test_list(self) -> None:
        plot.plot_phases(self.ax, list(self.times), self.cm, self.labels)

    def test_dates(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + np.arange(101).astype("timedelta64[D]")
        phases = dates[self.times]
        exp = mdates.date2num(phases)
        for times in (phases, list(phases), [dt.datetime(2026, 1, 1) + dt.timedelta(days=int(x)) for x in self.times]):
            with self.subTest(kind=type(times[0])):
                self.ax.clear()
                self.ax.plot(dates, np.zeros(101))
                xlim = self.ax.get_xlim()
                plot.plot_phases(self.ax, times, self.colormap, self.labels)  # type: ignore[arg-type]
                edges = np.array(
                    [box.get_extents().transformed(self.ax.transData.inverted()).intervalx for box in self.ax.patches]
                )
                np.testing.assert_allclose(edges[:, 0], exp)
                np.testing.assert_allclose(edges[:, 1], np.append(exp[1:], xlim[1]))
                self.assertEqual(self.ax.get_xlim(), xlim)

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.get_classification
class Test_plotting_get_classification(unittest.TestCase):
    r"""
    Tests the plotting.get_classification function with the following cases:
        Each classification
        Caveats
        Empty
        Empty with a default
        Invalid
    """

    def test_nominal(self) -> None:
        for text, exp in (
            ("U", "U"),
            ("UNCLASSIFIED", "U"),
            ("CONFIDENTIAL", "C"),
            ("SECRET", "S"),
            ("TS", "T"),
            ("TOP SECRET", "T"),
        ):
            with self.subTest(text=text):
                self.assertEqual(plot.get_classification(text), (exp, ""))

    def test_caveats(self) -> None:
        self.assertEqual(plot.get_classification("U//MADE UP CAVEAT"), ("U", "//MADE UP CAVEAT"))
        self.assertEqual(plot.get_classification("UNCLASSIFIED//ONE//TWO"), ("U", "//ONE//TWO"))

    def test_empty(self) -> None:
        with patch("dstauffman.plotting.support.DEFAULT_CLASSIFICATION", ""):
            self.assertEqual(plot.get_classification(""), ("", ""))

    def test_default(self) -> None:
        with patch("dstauffman.plotting.support.DEFAULT_CLASSIFICATION", "UNCLASSIFIED//DEFAULT"):
            self.assertEqual(plot.get_classification(""), ("U", "//DEFAULT"))

    def test_invalid(self) -> None:
        for text in ("Z", "unclassified", "//CAVEAT"):
            with self.subTest(text=text), self.assertRaises(AssertionError):
                plot.get_classification(text)


# %% plotting.plot_classification
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_classification(unittest.TestCase):
    r"""
    Tests the plotting.plot_classification function with the following cases:
        Inside axes
        Outside axes
        Classified options with test banner
        Bad option (should error)
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111)
        self.ax.plot([0, 10], [0, 10], ".-b")

    def test_inside(self) -> None:
        plot.plot_classification(self.ax, "U", test=False, location="axis")

    def test_outside(self) -> None:
        plot.plot_classification(self.ax, "U", test=False, location="figure")

    def test_caveat(self) -> None:
        plot.plot_classification(self.ax, "U", caveat="//TEXT STR")

    def test_options(self) -> None:
        for opt in ("C", "S", "T", "TS"):
            plot.plot_classification(self.ax, opt, test=True, location="figure")

    def test_bad_option(self) -> None:
        with self.assertRaises(ValueError):
            plot.plot_classification(self.ax, "BadOption")

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.align_plots
class Test_plotting_align_plots(unittest.TestCase):
    r"""
    Tests the plotting.align_plots function with the following cases:
        Given position
        Position from the first figure
        No window (no display)
        Window from a different GUI
        First figure without a window
    """

    @staticmethod
    def _make_fig(x_pos: int, y_pos: int) -> MagicMock:
        fig = MagicMock()
        fig.canvas.manager.window.geometry.return_value.getRect.return_value = (x_pos, y_pos, 640, 480)
        return fig

    def setUp(self) -> None:
        self.fig1 = self._make_fig(10, 20)
        self.fig2 = self._make_fig(30, 40)
        self.no_window = SimpleNamespace(canvas=SimpleNamespace(manager=object()))

    def test_position(self) -> None:
        plot.align_plots([self.fig1, self.fig2], (50, 60))
        self.fig1.canvas.manager.window.move.assert_called_once_with(50, 60)
        self.fig2.canvas.manager.window.move.assert_called_once_with(50, 60)

    def test_position_from_first(self) -> None:
        plot.align_plots([self.fig1, self.fig2])
        self.fig1.canvas.manager.window.move.assert_called_once_with(10, 20)
        self.fig2.canvas.manager.window.move.assert_called_once_with(10, 20)

    def test_no_window(self) -> None:
        plot.align_plots(self.no_window)  # type: ignore[arg-type]
        plot.align_plots(self.no_window, (50, 60))  # type: ignore[arg-type]

    def test_other_gui(self) -> None:
        # Tk windows have a geometry, but it's a string and there is no move method
        window = SimpleNamespace(geometry=lambda: "640x480+10+20")
        fig = SimpleNamespace(canvas=SimpleNamespace(manager=SimpleNamespace(window=window)))
        plot.align_plots(fig)  # type: ignore[arg-type]

    def test_first_without_window(self) -> None:
        plot.align_plots([self.no_window, self.fig2])  # type: ignore[list-item]
        self.fig2.canvas.manager.window.move.assert_called_once_with(30, 40)


# %% plotting.z_from_ci
@unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
class Test_plotting_z_from_ci(unittest.TestCase):
    r"""
    Tests the plotting.z_from_ci function with the following cases:
        Nominal with 4 common values found online
    """

    def setUp(self) -> None:
        # fmt: off
        self.cis = [0.90,  0.95,  0.98,  0.99]
        self.zs  = [1.645, 1.96, 2.326, 2.576]
        # fmt: on

    def test_nominal(self) -> None:
        for ci, exp_z in zip(self.cis, self.zs):
            z = plot.z_from_ci(ci)
            self.assertTrue(abs(z - exp_z) < 0.001, f"{z} and {exp_z} are more than 0.001 from each other.")


# %% plotting.ci_from_z
@unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
class Test_plotting_ci_from_z(unittest.TestCase):
    r"""
    Tests the plotting.ci_from_z function with the following cases:
        Common values
        Zero
        Array
        Round trip
    """

    def test_nominal(self) -> None:
        for z, exp in ((1.0, 0.682689), (2.0, 0.954500), (3.0, 0.997300)):
            with self.subTest(z=z):
                self.assertAlmostEqual(plot.ci_from_z(z), exp, places=6)

    def test_zero(self) -> None:
        self.assertEqual(plot.ci_from_z(0.0), 0.0)

    def test_array(self) -> None:
        ci = plot.ci_from_z(np.array([1.0, 2.0]))  # type: ignore[arg-type]
        np.testing.assert_allclose(ci, [0.682689, 0.954500], atol=1e-6)

    def test_round_trip(self) -> None:
        for z in (0.5, 1.96, 3.0):
            with self.subTest(z=z):
                self.assertAlmostEqual(plot.z_from_ci(plot.ci_from_z(z)), z)


# %% plotting.save_figs_to_pdf
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_save_figs_to_pdf(unittest.TestCase):
    r"""
    Tests the plotting.save_figs_to_pdf function with the following cases:
        Multiple figures
        All open figures
        Single figure
        Rasterized
        Resolution
        Metadata
        No figures
    """

    fig1: Figure
    fig2: Figure
    filename: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.fig1 = plt.figure()
        ax1 = cls.fig1.add_subplot(1, 1, 1)
        ax1.plot(0, 0)
        cls.fig2 = plt.figure()
        ax2 = cls.fig2.add_subplot(1, 1, 1)
        ax2.plot([0, 1, 2], [2, 4, 6])
        cls.filename = get_tests_dir() / "pdf_figures.pdf"

    def _check_pdf(self, num_pages: int) -> None:
        r"""Checks the number of pages, their size and the metadata."""
        with PdfParser.PdfParser(str(self.filename)) as pdf:
            self.assertEqual(len(pdf.pages), num_pages)
            for page in pdf.pages:
                # page is the size of the figure, with 72 points per inch
                exp = 72.0 * self.fig1.get_size_inches()
                np.testing.assert_allclose(pdf.read_indirect(page)[b"MediaBox"], [0.0, 0.0, *exp], atol=1.0)
            info = {key.name.decode(): value for key, value in pdf.info.items()}  # type: ignore[union-attr]
        self.assertEqual(PdfParser.decode_text(info["Title"]), "PDF Figures")
        self.assertEqual(PdfParser.decode_text(info["Author"]), plot.support.get_username())
        now = dt.datetime.now(dt.UTC)
        for key in ("CreationDate", "ModDate"):
            date = dt.datetime.strptime(info[key].decode(), "D:%Y%m%d%H%M%SZ").replace(tzinfo=dt.UTC)
            self.assertLess(abs(now - date), dt.timedelta(minutes=5))

    def test_nominal(self) -> None:
        plot.save_figs_to_pdf([self.fig1, self.fig2], self.filename)
        self._check_pdf(2)

    def test_none(self) -> None:
        for rasterized in (False, True):
            with self.subTest(rasterized=rasterized):
                plot.save_figs_to_pdf(None, self.filename, rasterized=rasterized)
                self._check_pdf(len(plt.get_fignums()))

    def test_single(self) -> None:
        plot.save_figs_to_pdf(self.fig1, self.filename)
        self._check_pdf(1)

    def test_rasterized(self) -> None:
        # page size doesn't change with the resolution, but the number of pixels does
        dpi_type = int | tuple[int, int] | None
        cases: tuple[tuple[dpi_type, int], ...] = (
            (None, int(plt.rcParams["figure.dpi"])),
            (50, 50),
            (200, 200),
            ((50, 150), 150),
        )
        for dpi, exp in cases:
            with self.subTest(dpi=dpi):
                plot.save_figs_to_pdf([self.fig1, self.fig2], self.filename, rasterized=True, dpi=dpi)
                self._check_pdf(2)
                width = int(exp * self.fig1.get_size_inches()[0])
                self.assertIn(f"/Width {width}\n".encode(), self.filename.read_bytes())

    def test_no_figures(self) -> None:
        with self.assertRaisesRegex(AssertionError, "There must be at least one figure"):
            plot.save_figs_to_pdf([], self.filename)

    @classmethod
    def tearDownClass(cls) -> None:
        plt.close(cls.fig1)
        plt.close(cls.fig2)
        cls.filename.unlink(missing_ok=True)


# %% plotting.save_images_to_pdf
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_save_images_to_pdf(unittest.TestCase):
    r"""
    Tests the plotting.save_images_to_pdf function with the following cases:
        Single figure
        Multiple figures
        All open figures
        Different plot type
        Missing image
    """

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.folder = pathlib.Path(temp_dir.name)
        self.filename = self.folder / "figs.pdf"
        self.figs: list[Figure] = []
        for i in range(3):
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, i])
            fig.suptitle(f"Figure {i}")
            assert fig.canvas.manager is not None
            fig.canvas.manager.set_window_title(f"Figure {i}")
            self.figs.append(fig)
        plot.storefig(self.figs, self.folder, "png", show_warn=False)

    def _check(self, num_pages: int) -> None:
        with PdfParser.PdfParser(str(self.filename)) as pdf:
            self.assertEqual(len(pdf.pages), num_pages)
            self.assertEqual(pdf.info.Title, "PDF Figures")
            for key in (b"Author", b"CreationDate", b"ModDate"):
                self.assertIn(key, pdf.info)

    def test_single(self) -> None:
        plot.save_images_to_pdf(self.figs[0], self.folder, "png", self.filename)
        self._check(1)

    def test_multiple(self) -> None:
        plot.save_images_to_pdf(self.figs, self.folder, "png", self.filename)
        self._check(3)

    def test_all_open(self) -> None:
        nums = [fig.number for fig in self.figs[:2]]
        with patch("dstauffman.plotting.support.plt.get_fignums", return_value=nums):
            plot.save_images_to_pdf(None, self.folder, "png", self.filename)
        self._check(2)

    def test_plot_type(self) -> None:
        plot.storefig(self.figs[0], self.folder, "jpg", show_warn=False)
        plot.save_images_to_pdf(self.figs[0], self.folder, "jpg", self.filename)
        self._check(1)

    def test_missing_image(self) -> None:
        with self.assertRaises(FileNotFoundError):
            plot.save_images_to_pdf(self.figs, self.folder, "jpg", self.filename)
        self.assertFalse(self.filename.is_file())

    def tearDown(self) -> None:
        plot.close_all(self.figs)


# %% plotting.add_datashaders
@unittest.skipIf(not HAVE_DS or not HAVE_MPL, "Skipping due to missing datashader dependency.")
class Test_plotting_add_datashaders(unittest.TestCase):
    r"""
    Tests the plotting.add_datashaders function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.prng = np.random.default_rng()
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(1, 1, 1)
        self.ax.plot([0, 0], [1, 1], ".-")
        self.points = 0.5 + 0.25 * self.prng.random((2, 1000))
        self.datashaders: list[_DataShaders] = [{"time": self.points[0, :], "data": self.points[1, :], "ax": self.ax}]

    def test_nominal(self) -> None:
        self.datashaders[0]["color"] = "xkcd:black"
        plot.add_datashaders(self.datashaders)

    def test_datetime(self) -> None:
        self.datashaders[0]["color"] = "xkcd:black"
        self.datashaders.append(
            {
                "color": "xkcd:blue",
                "ax": self.ax,
                "time": np.arange(np.datetime64("now", "ns"), np.timedelta64(1, "m"), np.timedelta64(1, "s")),
                "data": self.prng.random(60),
                "time_units": "numpy",
            }
        )
        plot.add_datashaders(self.datashaders)

    def test_min_max(self) -> None:
        self.datashaders[0]["colormap"] = "autumn_r"
        self.datashaders[0]["vmin"] = 0.2
        self.datashaders[0]["vmax"] = 0.6
        plot.add_datashaders(self.datashaders)

    def test_colormap(self) -> None:
        self.datashaders[0]["colormap"] = "autumn_r"
        plot.add_datashaders(self.datashaders)


# %% plotting.fig_ax_factory
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_fig_ax_factory(unittest.TestCase):
    r"""
    Tests the plotting.fig_ax_factory function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.fig_ax: tuple[tuple[Figure, Axes], ...] | tuple[None, ...] = (None,)

    def test_1d_rows(self) -> None:
        self.fig_ax = plot.fig_ax_factory(num_axes=4, layout="rows", sharex=True)  # type: ignore[call-overload]
        self.assertEqual(len(self.fig_ax), 4)
        # TODO: figure out how to test rows and sharex

    def test_1d_cols(self) -> None:
        self.fig_ax = plot.fig_ax_factory(num_axes=4, layout="cols", sharex=False)  # type: ignore[call-overload]
        self.assertEqual(len(self.fig_ax), 4)
        # TODO: figure out how to test rows and sharex

    def test_1d_bad_layout(self) -> None:
        with self.assertRaises(ValueError):
            plot.fig_ax_factory(num_axes=4, layout="rowwise")  # type: ignore[call-overload]

    def test_multi_figures(self) -> None:
        self.fig_ax = plot.fig_ax_factory(2, 1)  # type: ignore[call-overload]
        self.assertEqual(len(self.fig_ax), 2)
        self.assertIsNot(self.fig_ax[0], self.fig_ax[1])

    def test_2d(self) -> None:
        self.fig_ax = plot.fig_ax_factory(num_axes=[2, 3], layout="rowwise", sharex=True)  # type: ignore[call-overload]
        self.assertEqual(len(self.fig_ax), 6)

    def test_2d_colwise(self) -> None:
        self.fig_ax = plot.fig_ax_factory(num_axes=[3, 2], layout="colwise", sharex=False)  # type: ignore[call-overload]
        self.assertEqual(len(self.fig_ax), 6)

    def test_2d_bad_layout(self) -> None:
        with self.assertRaises(ValueError):
            plot.fig_ax_factory(num_axes=[4, 4], layout="rows")  # type: ignore[call-overload]

    def test_suptitle(self) -> None:
        self.fig_ax = plot.fig_ax_factory(num_axes=1, suptitle="Test Title")  # type: ignore[call-overload]
        self.assertEqual(len(self.fig_ax), 1)
        this_fig = self.fig_ax[0][0]
        if _HAVE_DISPLAY:  # pragma: no cover
            self.assertEqual(this_fig.canvas.manager.get_window_title(), "Test Title")
        self.assertEqual(this_fig._suptitle.get_text(), "Test Title")

    def test_passthrough(self) -> None:
        fig_ax = plot.fig_ax_factory(num_axes=3, passthrough=True)  # type: ignore[call-overload]
        self.assertEqual(len(fig_ax), 3)
        for i in range(3):
            self.assertIsNone(fig_ax[i])

    def tearDown(self) -> None:
        last_fig = None
        for fig_ax in self.fig_ax:
            if fig_ax is not None:
                this_fig = fig_ax[0]
                if this_fig is not last_fig:
                    plt.close(this_fig)
                last_fig = this_fig


# %% plotting.extra_plotter_factory
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_extra_plotter_factory(unittest.TestCase):
    r"""
    Tests the plotting.extra_plotter_factory function with the following cases:
        Nominal
        None
    """

    def test_single_event(self) -> None:
        t_events: dict[str, np.datetime64] = {"Event": np.datetime64("2025-09-02 12:00:00", NP_DATETIME_UNITS)}
        c_events = {"Event": "#000000"}
        extra_plotter = plot.extra_plotter_factory(t_events, c_events)
        self.assertTrue(callable(extra_plotter))

    def test_multiple_events(self) -> None:
        t_events: dict[str, np.datetime64] = {
            "Event 1": np.datetime64("2025-09-02 12:00:00", NP_DATETIME_UNITS),
            "Event 2": np.datetime64("2025-09-15 03:30:00", NP_DATETIME_UNITS),
        }
        c_events = {"Event 1": "#000000", "Event 2": "xkcd:dark red"}
        extra_plotter = plot.extra_plotter_factory(t_events, c_events)
        self.assertTrue(callable(extra_plotter))

    def test_plotting(self) -> None:
        # Arrange
        time = np.datetime64("2025-09-01", NP_DATETIME_UNITS) + np.arange(30) * np.timedelta64(1, "D")
        t_events: dict[str, np.datetime64] = {"Late": time[20], "Early": time[5]}
        c_events = {"Early": "xkcd:red", "Late": "xkcd:blue"}
        fig, axes = plt.subplots(2, 1)
        for ax in axes:
            ax.plot(time, np.arange(30))
        extra_plotter = plot.extra_plotter_factory(t_events, c_events)
        assert extra_plotter is not None
        # Act
        extra_plotter(fig=fig, ax=list(axes))
        # Assert
        for ax in axes:
            lines = {line.get_label(): line for line in ax.lines[1:]}
            self.assertEqual(list(lines), ["Late", "Early"])
            for name, line in lines.items():
                self.assertEqual(colors.to_rgba(line.get_color()), colors.to_rgba(c_events[name]))
                np.testing.assert_allclose(line.get_xdata(orig=False), mdates.date2num(t_events[name]))
        plt.close(fig)

    def test_none(self) -> None:
        extra_plotter = plot.extra_plotter_factory({}, {})
        self.assertIsNone(extra_plotter)


# %% plotting.build_bar_breakdown
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_build_bar_breakdown(unittest.TestCase):
    r"""
    Tests the plotting.build_bar_breakdown function with the following cases:
        Nominal
        Empty
        Single Point
    """

    def test_nominal(self) -> None:
        time = np.array([
            np.datetime64("2026-09-28T15:23:45", "ns"),
            np.datetime64("2026-09-30T03:33:54", "ns"),
            np.datetime64("2026-10-02T18:18:18", "ns"),
            np.datetime64("2026-10-03T21:59:59", "ns"),
        ], dtype="datetime64[ns]")  # fmt: skip
        data = np.array(["On", "Off", "On", "On"])
        # Note: this should get sorted to ("Off", "On")
        bar_time, bar_data = plot.build_bar_breakdown(time, data, left="NaN")
        exp_time = np.array([
            np.datetime64("2026-09-28T00:00:00", "ns"),
            np.datetime64("2026-09-29T00:00:00", "ns"),
            np.datetime64("2026-09-30T00:00:00", "ns"),
            np.datetime64("2026-10-01T00:00:00", "ns"),
            np.datetime64("2026-10-02T00:00:00", "ns"),
            np.datetime64("2026-10-03T00:00:00", "ns"),
        ])  # fmt: skip
        per1 = (15 * 3600 + 23 * 60 + 45) / 86400
        per2 = 1.0
        per3 = (3 * 3600 + 33 * 60 + 54) / 86400
        per4 = 0.0
        per5 = 1.0 - (18 * 3600 + 18 * 60 + 18) / 86400
        per6 = (21 * 3600 + 59 * 60 + 59 + 1) / 86400
        exp_data = np.array([[0, 1 - per2, 1 - per3, 1 - per4, 1 - per5, 0], [1 - per1, per2, per3, per4, per5, per6]])
        np.testing.assert_array_equal(bar_time, exp_time)
        np.testing.assert_array_almost_equal(bar_data, exp_data, 14)

    def test_empty(self) -> None:
        with self.assertRaises(ValueError):
            plot.build_bar_breakdown(np.array([], dtype="datetime64[ns]"), np.array([]))

    def test_single_point(self) -> None:
        time = np.array([np.datetime64("2026-09-28T15:23:45", "ns")])
        data = np.array([5])
        with self.assertRaises(ValueError):
            plot.build_bar_breakdown(time, data)

    def test_short_span(self) -> None:
        time = np.array([np.datetime64("2026-09-28T15:23:45", "ns"), np.datetime64("2026-09-28T15:53:55", "ns")])
        data = np.array([5, 5])
        values = np.array([3, 4, 5])
        bar_time, bar_data = plot.build_bar_breakdown(time, data, values=values)
        exp_time = np.array([np.datetime64("2026-09-28T00:00:00", "ns")])
        per = (30 * 60 + 10 + 1) / 86400
        exp_data = np.array([[0.0], [0.0], [per]])
        np.testing.assert_array_equal(bar_time, exp_time)
        np.testing.assert_array_almost_equal(bar_data, exp_data, 14)

    def test_hold_last(self) -> None:
        time = np.array([np.datetime64("2026-07-01T00:23:45", "ns"), np.datetime64("2026-07-03T15:53:55", "ns")])
        data = np.array([5, 6])
        bar_time, bar_data = plot.build_bar_breakdown(time, data, left=5, hold_last=True)
        exp_time = np.array([
            np.datetime64("2026-07-01T00:00:00", "ns"),
            np.datetime64("2026-07-02T00:00:00", "ns"),
            np.datetime64("2026-07-03T00:00:00", "ns"),
        ])  # fmt: skip
        per = (15 * 3600 + 53 * 60 + 55) / 86400
        exp_data = np.array([[1.0, 1.0, per], [0.0, 0.0, 1 - per]])
        np.testing.assert_array_equal(bar_time, exp_time)
        np.testing.assert_array_almost_equal(bar_data, exp_data, 14)
        bar_time, bar_data = plot.build_bar_breakdown(time, data, left=5, hold_last=False)
        exp_data = np.array([[1.0, 1.0, 86399 / 86400], [0.0, 0.0, 1 / 86400]])
        np.testing.assert_array_almost_equal(bar_data, exp_data, 14)


# %% Unit test execution
if __name__ == "__main__":
    plot.suppress_plots()
    unittest.main(exit=False)
