r"""
Test file for the `plotting` module of the "dstauffman.plotting" library.

Notes
-----
#.  Written by David C. Stauffer in March 2015.

"""

# %% Imports
from __future__ import annotations

import datetime as dt
import pathlib
import tempfile
from typing import Any, TYPE_CHECKING
import unittest
from unittest.mock import Mock, patch

from slog import capture_output, LogLevel

from dstauffman import get_tests_dir, HAVE_MPL, HAVE_NUMPY, NP_DATETIME_FORM, NP_INT64_PER_SEC, NP_TIMEDELTA_FORM, unit
import dstauffman.plotting as plot

if HAVE_MPL:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
if HAVE_NUMPY:
    import numpy as np

    inf = np.inf
else:
    from math import inf

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    _I = NDArray[np.int_]
    _D = NDArray[np.datetime64]
    _N = NDArray[np.floating]


# %% plotting.Opts
class Test_plotting_Opts(unittest.TestCase):
    r"""
    Tests the plotting.Opts class with the following cases:
        normal mode
        add new attribute to existing instance
    """

    def setUp(self) -> None:
        self.opts_fields = ["case_name"]

    def test_calling(self) -> None:
        opts = plot.Opts()
        for field in self.opts_fields:
            self.assertTrue(hasattr(opts, field))

    def test_new_attr(self) -> None:
        opts = plot.Opts()
        with self.assertRaises(AttributeError):
            opts.new_field_that_does_not_exist = 1  # type: ignore[attr-defined]

    def test_get_names_successful(self) -> None:
        opts = plot.Opts()
        opts.names = ["Name 1", "Name 2"]
        name = opts.get_names(0)
        self.assertEqual(name, "Name 1")

    def test_get_names_unsuccessful(self) -> None:
        opts = plot.Opts()
        opts.names = ["Name 1", "Name 2"]
        name = opts.get_names(2)
        self.assertEqual(name, "")

    def test_get_date_zero_str(self) -> None:
        opts = plot.Opts()
        date_str = opts.get_date_zero_str()
        self.assertEqual(date_str, "")
        opts.date_zero = dt.datetime(2019, 4, 1, 18, 0, 0)
        date_str = opts.get_date_zero_str()
        self.assertEqual(date_str, "  t(0) = 01-Apr-2019 18:00:00 Z")

    def test_get_time_limits(self) -> None:
        opts = plot.Opts()
        opts.disp_xmin = 60
        opts.disp_xmax = inf
        opts.rms_xmin = -inf
        opts.rms_xmax = None
        opts.time_base = "sec"
        opts.time_unit = "min"
        d1, d2, r1, r2 = opts.get_time_limits()
        self.assertEqual(d1, 1)
        self.assertEqual(d2, inf)
        self.assertEqual(r1, -inf)
        self.assertIsNone(r2)

    def test_get_time_limits2(self) -> None:
        opts = plot.Opts().convert_dates("datetime")
        opts.disp_xmin = dt.datetime(2020, 6, 1, 0, 0, 0)
        opts.disp_xmax = dt.datetime(2020, 6, 1, 12, 0, 0)
        d1, d2, r1, r2 = opts.get_time_limits()
        self.assertEqual(d1, dt.datetime(2020, 6, 1, 0, 0, 0))
        self.assertEqual(d2, dt.datetime(2020, 6, 1, 12, 0, 0))
        self.assertIsNone(r1)
        self.assertIsNone(r2)

    def test_pprint(self) -> None:
        opts = plot.Opts()
        with capture_output() as ctx:
            opts.pprint(indent=2)
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Opts")
        self.assertEqual(lines[1], "  case_name = ")
        self.assertEqual(lines[3], "  save_plot = False")
        self.assertEqual(lines[-1], "  names     = []")

    def test_pprint_non_defaults(self) -> None:
        opts = plot.Opts()
        opts.case_name = "New"
        opts.save_plot = True
        opts.use_mean = True
        opts.time_base = "sec"
        with capture_output() as ctx:
            opts.pprint_non_defaults()
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Opts")
        self.assertEqual(lines[1], " case_name = New")
        self.assertEqual(lines[2], " save_plot = True")
        self.assertEqual(lines[3], " use_mean  = True")

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_convert_dates(self) -> None:
        opts = plot.Opts()
        self.assertEqual(opts.disp_xmin, -inf)
        self.assertEqual(opts.time_base, "sec")
        opts.convert_dates("datetime")
        self.assertIsNone(opts.disp_xmin)
        self.assertEqual(opts.time_base, "datetime")

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_convert_dates2(self) -> None:
        opts = plot.Opts(date_zero=dt.datetime(2020, 6, 1))
        opts.rms_xmin = -10
        opts.rms_xmax = 10
        opts.disp_xmin = 5
        opts.disp_xmax = 150
        opts.convert_dates("datetime")
        self.assertEqual(opts.time_base, "datetime")
        self.assertEqual(opts.rms_xmin, dt.datetime(2020, 5, 31, 23, 59, 50))
        self.assertEqual(opts.rms_xmax, dt.datetime(2020, 6, 1, 0, 0, 10))
        self.assertEqual(opts.disp_xmin, dt.datetime(2020, 6, 1, 0, 0, 5))
        self.assertEqual(opts.disp_xmax, dt.datetime(2020, 6, 1, 0, 2, 30))

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_match_date_form(self) -> None:
        date = np.datetime64("2026-01-01T00:00:05", "ns")
        dates = np.array([date, date])
        nums = np.arange(2.0)
        for limit in (5.0, dt.datetime(2026, 1, 1, 0, 0, 5), date):
            for times, form, exp in (
                ((dates,), "numpy", date),
                ((None, [dates, dates]), "numpy", date),
                ((nums, None), "sec", 5.0),
            ):
                with self.subTest(limit=limit, form=form):
                    opts = plot.Opts(date_zero=dt.datetime(2026, 1, 1), rms_xmin=limit)
                    self.assertIs(opts.match_date_form(*times), opts)
                    self.assertEqual(opts.rms_xmin, exp)
                    self.assertEqual(opts.time_base, form)
                    self.assertEqual(opts.time_unit, form)
                    # limits that aren't set don't change
                    self.assertEqual(opts.disp_xmin, -inf)
                    self.assertEqual(opts.disp_xmax, inf)

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_match_date_form_converted(self) -> None:
        for form in ("datetime", "numpy"):
            with self.subTest(form=form):
                opts = plot.Opts(date_zero=dt.datetime(2026, 1, 1), rms_xmin=5.0).convert_dates(form)
                opts.match_date_form(np.arange(2.0))
                self.assertEqual(opts.rms_xmin, 5.0)
                self.assertEqual(opts.time_base, "sec")
                self.assertEqual(opts.time_unit, "sec")

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_match_date_form_other_units(self) -> None:
        opts = plot.Opts(rms_xmin=5.0, time_base="min", time_unit="hr")
        opts.match_date_form(np.arange(2.0))
        self.assertEqual((opts.rms_xmin, opts.time_base, opts.time_unit), (5.0, "min", "hr"))

    @unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_match_date_form_no_date_zero(self) -> None:
        opts = plot.Opts(rms_xmin=5.0)
        with self.assertRaises(ValueError):
            opts.match_date_form(np.array(["2026-01-01"], dtype="datetime64[ns]"))


# %% plotting.suppress_plots and plotting.unsupress_plots
class Test_plotting_Plotter(unittest.TestCase):
    r"""
    Tests the plotting.Plotter class with the following cases:
        Suppress and Unsuppress
    """

    orig_flag: bool

    @classmethod
    def setUpClass(cls) -> None:
        cls.orig_flag = plot.plotting._Plotter

    def test_suppress_and_unsupress(self) -> None:
        plot.suppress_plots()
        self.assertFalse(plot.plotting._Plotter)
        plot.unsuppress_plots()
        self.assertTrue(plot.plotting._Plotter)

    def tearDown(self) -> None:  # pragma: no cover
        if self.orig_flag:
            plot.unsuppress_plots()
        else:
            plot.suppress_plots()


# %% plotting.plot_time_history
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_time_history(unittest.TestCase):
    r"""
    Tests the plotting.plot_time_history function with the following cases:
        Nominal
        Defaults
        With label
        With type
        With Opts
        With legend
        No data
        Ignore all zeros
        Bad legend
        Show zero
    """

    def setUp(self) -> None:
        # fmt: off
        self.prng           = np.random.default_rng()
        self.description    = "Plot description"
        self.time           = np.arange(0, 10, 0.1) + 2000
        num_channels        = 5
        self.row_data       = self.prng.random((len(self.time), num_channels))
        mag                 = np.sum(self.row_data, axis=1)
        self.row_data       = 10 * self.row_data / np.expand_dims(mag, axis=1)
        self.col_data       = self.row_data.T.copy()
        self.units          = "percentage"
        self.opts           = plot.Opts()
        self.opts.show_plot = False
        self.elements       = ["Value 1", "Value 2", "Value 3", "Value 4", "Value 5"]
        self.figs: list[Figure] | None = None
        # fmt: on

    def test_nominal(self) -> None:
        self.figs = plot.plot_time_history(self.description, self.time, self.row_data, opts=self.opts, data_as_rows=False)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_defaults(self) -> None:
        self.figs = plot.plot_time_history("", self.time, self.col_data)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_with_units(self) -> None:
        self.figs = plot.plot_time_history(self.description, self.time, self.col_data, units=self.units)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_with_opts(self) -> None:
        self.figs = plot.plot_time_history(self.description, self.time, self.col_data, opts=self.opts)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    @patch("dstauffman.plotting.plotting.logger")
    def test_no_data(self, mock_logger: Mock) -> None:
        self.figs = plot.plot_time_history("", self.time, None)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 0)
        self.assertEqual(mock_logger.log.call_count, 1)
        mock_logger.log.assert_called_with(LogLevel.L5, " %s plot skipped due to missing data.", "")

    def test_ignore_zeros(self) -> None:
        self.figs = plot.plot_time_history(self.description, self.time, self.col_data, ignore_empties=True)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_ignore_zeros2(self) -> None:
        self.col_data[1, :] = 0
        self.col_data[3, :] = 0
        self.figs = plot.plot_time_history(self.description, self.time, self.col_data, ignore_empties=True)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    @patch("dstauffman.plotting.plotting.logger")
    def test_ignore_zeros3(self, mock_logger: Mock) -> None:
        self.col_data = np.zeros(self.col_data.shape)
        self.figs = plot.plot_time_history("All Zeros", self.time, self.col_data, ignore_empties=True)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 0)
        self.assertEqual(mock_logger.log.call_count, 1)
        mock_logger.log.assert_called_with(LogLevel.L5, " %s plot skipped due to missing data.", "All Zeros")

    def test_not_ndarray(self) -> None:
        self.figs = plot.plot_time_history("Zero", 0, 0)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_0d(self) -> None:
        self.figs = plot.plot_time_history("Zero", np.array(0), np.array(0))
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_dates(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + np.arange(100).astype("timedelta64[s]")
        self.opts.date_zero = dt.datetime(2026, 1, 1)
        self.opts.disp_xmin = 20.0
        for name, time, data in (("single", dates, self.col_data), ("list", [dates, dates], list(self.col_data[:2, :]))):
            with self.subTest(name=name):
                figs = plot.plot_time_history("Dates", time, data, opts=self.opts)
                xmin = mdates.num2date(figs[0].axes[0].get_xlim()[0]).replace(tzinfo=None)
                plot.close_all(figs)
                self.assertEqual(xmin, dt.datetime(2026, 1, 1, 0, 0, 20))

    def test_dates_without_opts(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + np.arange(100).astype("timedelta64[s]")
        self.figs = plot.plot_time_history("Dates", dates, self.col_data)
        self.assertEqual(len(self.figs), 1)

    def test_1d(self) -> None:
        self.figs = plot.plot_time_history("Line", np.arange(5), np.arange(5.0))
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_bad_3d(self) -> None:
        bad_data = self.prng.random((self.time.shape[0], 4, 5))
        with self.assertRaises(AssertionError):
            plot.plot_time_history(self.description, self.time, bad_data, opts=self.opts)

    def test_datetime(self) -> None:
        dates = np.datetime64("2020-01-11 12:00:00") + np.arange(0, 1000, 10).astype("timedelta64[ms]")
        self.figs = plot.plot_time_history(self.description, dates, self.col_data, opts=self.opts, time_units="numpy")
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_lists0(self) -> None:
        time = np.arange(100.0)
        data: list[_I] = [np.zeros(100, dtype=int), np.ones(100, dtype=int)]
        self.figs = plot.plot_time_history("", time, data)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_lists1(self) -> None:
        time = np.arange(10)
        data: list[_N] = [self.prng.random(10), 5 * self.prng.random(10)]
        elements = ("Item 1", "5 Times")
        self.figs = plot.plot_time_history(self.description, time, data, opts=self.opts, elements=elements)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_lists2(self) -> None:
        time = [np.arange(5.0), np.arange(10.0)]
        data = [np.array([0.0, 0.1, 0.2, 0.3, 0.5]), np.arange(10.0)]
        self.figs = plot.plot_time_history(self.description, time, data, opts=self.opts)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def tearDown(self) -> None:
        if self.figs is not None:
            for fig in self.figs:
                plt.close(fig)


# %% plotting.plot_time_difference
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_time_difference(unittest.TestCase):
    r"""
    Tests the plotting.plot_time_difference function with the following cases:
        Nominal
        Return errors
        Only one set of data
        Separate plots
        RMS limits
        Dates
        No data
        Ignore all zeros
        Overriding opts
    """

    def setUp(self) -> None:
        self.time_one = np.arange(11.0)
        self.time_two = np.arange(2.0, 13.0)
        self.data_one = np.vstack((np.sin(self.time_one), np.cos(self.time_one)))
        self.data_two = np.vstack((np.sin(self.time_two), np.cos(self.time_two))) + np.array([[0.5], [-0.25]])
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def _get_err(self, time_one: _N | _D, time_two: _N | _D, data_two: _N | None = None) -> dict[str, _N]:
        data_two = self.data_two if data_two is None else data_two
        figs, err = plot.plot_time_difference(  # type: ignore[call-overload]
            "Test", time_one, self.data_one, time_two, data_two, opts=self.opts, return_err=True
        )
        self.figs += figs
        self.assertEqual(len(figs), 1)
        return err  # type: ignore[no-any-return]

    def test_nominal(self) -> None:
        self.figs += plot.plot_time_difference(  # type: ignore[call-overload]
            "Test", self.time_one, self.data_one, self.time_two, self.data_two, opts=self.opts, units="m"
        )
        self.assertEqual(len(self.figs), 1)
        self.assertEqual([ax.get_ylabel() for ax in self.figs[0].axes], ["Test [m]", "Test [m]"])

    def test_errors(self) -> None:
        err = self._get_err(self.time_one, self.time_two)
        np.testing.assert_allclose(err["diff"], [0.5, 0.25])

    def test_one_set(self) -> None:
        self.figs += plot.plot_time_difference("Test", self.time_one, self.data_one, None, None, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(len(self.figs), 1)
        self.assertEqual(len(self.figs[0].axes), 1)

    def test_separate_plots(self) -> None:
        self.opts.sub_plots = False
        self.figs += plot.plot_time_difference(  # type: ignore[call-overload]
            "Test", self.time_one, self.data_one, self.time_two, self.data_two, opts=self.opts
        )
        self.assertEqual(len(self.figs), 2)

    def test_rms_limits(self) -> None:
        # use an error that grows with time, and then limit the RMS to a single point
        data_two = np.vstack((np.sin(self.time_two), np.cos(self.time_two))) + self.time_two
        self.opts.rms_xmin = 5.0
        self.opts.rms_xmax = 5.0
        err = self._get_err(self.time_one, self.time_two, data_two)
        np.testing.assert_allclose(err["diff"], [5.0, 5.0])

    def test_dates(self) -> None:
        # the limits in seconds, as each type of date, or already converted, must have the same results as only using seconds
        date_zero = dt.datetime(2026, 1, 1)
        dates_one, dates_two = (
            np.datetime64(date_zero, "ns") + (10**9 * x).astype("timedelta64[ns]") for x in (self.time_one, self.time_two)
        )
        data_two = self.data_two + self.time_two
        limits: dict[str, float | dt.datetime | np.datetime64] = {
            "seconds": 5.0,
            "datetime": dt.datetime(2026, 1, 1, 0, 0, 5),
            "numpy": np.datetime64("2026-01-01T00:00:05", "ns"),
        }
        self.opts.date_zero = date_zero
        self.opts.rms_xmin = 5.0
        exp = self._get_err(self.time_one, self.time_two, data_two)
        for name, limit in limits.items():
            with self.subTest(limit=name):
                self.opts.rms_xmin = limit
                err = self._get_err(dates_one, dates_two, data_two)
                np.testing.assert_allclose(err["diff"], exp["diff"])
                # the original options are not modified
                self.assertEqual(self.opts.rms_xmin, limit)
                self.assertEqual(self.opts.time_base, "sec")
        self.opts.rms_xmin = 5.0
        self.opts.convert_dates("numpy")
        for name, time_one, time_two in (("dates", dates_one, dates_two), ("seconds", self.time_one, self.time_two)):
            with self.subTest(converted=name):
                np.testing.assert_allclose(self._get_err(time_one, time_two, data_two)["diff"], exp["diff"])

    @patch("dstauffman.plotting.plotting.logger")
    def test_no_data(self, mock_logger: Mock) -> None:
        self.assertEqual(plot.plot_time_difference("Test", self.time_one, None, self.time_two, None), [])  # type: ignore[call-overload]
        mock_logger.log.assert_called_once_with(LogLevel.L5, " %s plot skipped due to missing data.", "Test")
        out = plot.plot_time_difference("Test", self.time_one, None, self.time_two, None, return_err=True)  # type: ignore[call-overload]
        self.assertEqual(out, ([], {}))

    def test_ignore_zeros(self) -> None:
        zeros = np.zeros((2, 11))
        out = plot.plot_time_difference("Test", self.time_one, zeros, self.time_two, zeros, ignore_empties=True)  # type: ignore[call-overload]
        self.assertEqual(out, [])

    def test_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.figs += plot.plot_time_difference(  # type: ignore[call-overload]
                "Test",
                self.time_one,
                self.data_one,
                self.time_two,
                self.data_two,
                opts=self.opts,
                save_plot=True,
                save_path=pathlib.Path(folder),
            )
            self.assertEqual([x.name for x in pathlib.Path(folder).iterdir()], ["Test.png"])
        self.assertFalse(self.opts.save_plot)

    def tearDown(self) -> None:
        plot.close_all(self.figs)


# %% plotting.plot_correlation_matrix
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_correlation_matrix(unittest.TestCase):
    r"""
    Tests the plotting.plot_correlation_matrix function with the following cases:
        normal mode
        non-square inputs
        default labels
        all arguments passed in
        symmetric matrix
        coloring with values above 1
        coloring with values below -1
        coloring with values in -1 to 1 instead of 0 to 1
        x label rotation
        bad labels (should raise error)
    """

    def setUp(self) -> None:
        num = 10
        self.data = unit(np.random.default_rng().random((num, num)), axis=0)
        self.labels = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
        self.units = "percentage"
        self.opts = plot.Opts()
        self.opts.case_name = "Testing Correlation"
        self.matrix_name = "Not a Correlation Matrix"
        self.sym = self.data.copy()
        for j in range(num):
            for i in range(num):
                if i == j:
                    self.sym[i, j] = 1
                elif i > j:
                    self.sym[i, j] = self.data[j, i]
        self.fig: Figure | None = None

    def test_normal(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, self.labels)

    def test_nonsquare(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data[:5, :3], [self.labels[:3], self.labels[:5]])

    def test_default_labels(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data[:5, :3])

    def test_type(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, units=self.units)

    def test_all_args(self) -> None:
        self.fig = plot.plot_correlation_matrix(
            self.data,
            self.labels,
            self.units,
            opts=self.opts,
            matrix_name=self.matrix_name,
            cmin=0,
            cmax=1,
            xlabel="",
            ylabel="",
            plot_lower_only=False,
            label_values=True,
            x_lab_rot=180,
            colormap="Paired",
            plot_border="xkcd:black",
            leg_scale="micro",
            skip_setup_plots=False,
        )

    def test_symmetric(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.sym)

    def test_symmetric_all(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.sym, plot_lower_only=False)

    def test_above_one(self) -> None:
        large_data = self.data * 1000.0
        self.fig = plot.plot_correlation_matrix(large_data, self.labels)

    def test_above_one_part2(self) -> None:
        large_data = self.data * 1000.0
        self.fig = plot.plot_correlation_matrix(large_data, self.labels, cmax=2000)

    def test_below_one(self) -> None:
        large_data = 1000.0 * (self.data - 0.5)
        self.fig = plot.plot_correlation_matrix(large_data, self.labels)

    def test_below_one_part2(self) -> None:
        large_data = 1000.0 * (self.data - 0.5)
        self.fig = plot.plot_correlation_matrix(large_data, self.labels, cmin=-2)

    def test_within_minus_one(self) -> None:
        large_data = self.data - 0.5
        self.fig = plot.plot_correlation_matrix(large_data, self.labels)

    def test_within_minus_one_part2(self) -> None:
        large_data = self.data - 0.5
        self.fig = plot.plot_correlation_matrix(large_data, self.labels, cmin=-1, cmax=1)

    def test_xlabel(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, xlabel="Testing Label")

    def test_ylabel(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, ylabel="Testing Label")

    def test_x_label_rotation(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, self.labels, x_lab_rot=0)

    def test_colormap(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, self.labels, colormap="autumn_r")

    def test_matrix_name(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, matrix_name="Not a Correlation Matrix")

    def test_plot_border(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, plot_border="xkcd:white")

    def test_nans(self) -> None:
        self.data[0, 0] = np.nan
        self.fig = plot.plot_correlation_matrix(self.data, self.labels)

    def test_bad_labels(self) -> None:
        with self.assertRaises(ValueError):
            plot.plot_correlation_matrix(self.data, ["a"])

    def test_label_values(self) -> None:
        self.fig = plot.plot_correlation_matrix(self.data, label_values=True)

    def tearDown(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)


# %% plotting.plot_bar_breakdown
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_bar_breakdown(unittest.TestCase):
    r"""
    Tests the plotting.plot_bar_breakdown function with the following cases:
        Nominal
        Defaults
        With label
        With opts
        With legend
        Null data
        Bad legend
        With Colormap
    """

    def setUp(self) -> None:
        self.time = np.arange(0, 5, 1.0 / 12) + 2000
        num_bins = 5
        self.data = np.random.default_rng().random((num_bins, len(self.time)))
        mag = np.sum(self.data, axis=0)
        self.data = self.data / np.expand_dims(mag, axis=0)
        self.description = "Plot bar testing"
        self.elements = ["Value 1", "Value 2", "Value 3", "Value 4", "Value 5"]
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] | None = None

    def test_nominal(self) -> None:
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data, opts=self.opts, elements=self.elements)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_defaults(self) -> None:
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_opts(self) -> None:
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data, opts=self.opts)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_elements(self) -> None:
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data, elements=self.elements)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_ignore_zeros(self) -> None:
        self.data[:, 1] = 0
        self.data[:, 3] = np.nan
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data, ignore_empties=True)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    @patch("dstauffman.plotting.plotting.logger")
    def test_null_data(self, mock_logger: Mock) -> None:
        self.figs = plot.plot_bar_breakdown("", self.time, None)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 0)
        self.assertEqual(mock_logger.log.call_count, 1)
        mock_logger.log.assert_called_with(LogLevel.L5, " %s plot skipped due to missing data.", "")

    def test_colormap(self) -> None:
        self.opts.colormap = "Dark2"
        colormap = "Paired"
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data, opts=self.opts, colormap=colormap)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_bad_elements(self) -> None:
        with self.assertRaises(AssertionError):
            plot.plot_bar_breakdown(self.description, self.time, self.data, elements=self.elements[:-1])

    def test_single_point(self) -> None:
        self.figs = plot.plot_bar_breakdown(self.description, self.time[:1], self.data[:, :1])
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_new_colormap(self) -> None:
        self.opts.colormap = "seismic"
        self.figs = plot.plot_bar_breakdown(self.description, self.time, self.data, opts=self.opts)
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_datetime(self) -> None:
        dates = np.datetime64("2020-01-11 12:00:00") + np.arange(0, 7200, 120).astype("timedelta64[s]")
        self.figs = plot.plot_bar_breakdown(self.description, dates, self.data, opts=self.opts, time_units="numpy")
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_data_as_rows(self) -> None:
        self.figs = plot.plot_bar_breakdown(
            self.description, self.time, self.data.T.copy(), opts=self.opts, elements=self.elements, data_as_rows=False
        )
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 1)

    def test_dates(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + np.arange(self.data.shape[1]).astype("timedelta64[s]")
        opts = plot.Opts(show_plot=False, date_zero=dt.datetime(2026, 1, 1), rms_xmin=2.0)
        self.figs = plot.plot_bar_breakdown("Dates", dates, self.data, opts=opts)
        self.assertEqual(len(self.figs), 1)

    def tearDown(self) -> None:
        if self.figs is not None:
            for fig in self.figs:
                plt.close(fig)


# %% plotting.plot_histogram
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_histogram(unittest.TestCase):
    r"""
    Tests the plotting.plot_histogram function with the following cases:
        Nominal
        All inputs
        Count and axes values
        CDF, including the crossings, rounding, negative data and same axis
        Normalized spacing
        Infinite bins
        Fractional counts
        Empty data
        Exact counts
        Existing figure
        Bad inputs
        Datetimes
    """

    def setUp(self) -> None:
        self.description = "Histogram"
        self.data = np.array([0.5, 3.3, 1.0, 1.5, 1.5, 1.75, 2.5, 2.5])
        self.bins = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 7.0])
        self.counts = np.array([0.1, 0.2, 0.25, 0.15, 0.3])
        self.fig: Figure | None = None

    def test_nominal(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins)

    def test_with_opts(self) -> None:
        opts = plot.Opts()
        self.fig = plot.plot_histogram(
            self.description,
            self.data,
            self.bins,
            opts=opts,
            color="xkcd:black",
            xlabel="Text",
            ylabel="Num",
            second_ylabel="Dist",
        )

    def _get_info(self) -> tuple[dict[str, Any], list[tuple[float, float]]]:
        r"""Gets the labeled lines and the location of each of the markers."""
        assert self.fig is not None
        lines = self.fig.axes[0].lines
        labeled = {str(line.get_label()): line for line in lines if not str(line.get_label()).startswith("_")}
        markers = [
            (float(np.ravel(line.get_xdata())[0]), float(np.ravel(line.get_ydata())[0]))
            for line in lines
            if line.get_marker() in {"o", "x"}
        ]
        return labeled, markers

    def _get_boxes(self) -> list[list[float]]:
        r"""Gets the left, right and height of each bar."""
        assert self.fig is not None
        boxes = [path.get_extents() for path in self.fig.axes[0].collections[0].get_paths()]
        return [[float(box.x0), float(box.x1), float(box.y1)] for box in boxes]

    def test_counts(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, units="m")
        self.assertEqual(self._get_boxes(), [[0, 1, 1], [1, 2, 4], [2, 3, 2], [3, 5, 1], [5, 7, 0]])
        ax, ax2 = self.fig.axes
        self.assertEqual(ax.get_xlim(), (0.0, 7.0))
        self.assertEqual(ax.get_xlabel(), "Data [m]")
        # second axis is in percent of the data
        np.testing.assert_allclose(ax2.get_ylim(), (0.0, 1.05 * 50.0))

    def test_cdf(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, show_cdf=True)
        lines, _ = self._get_info()
        np.testing.assert_array_equal(lines["CDF"].get_xdata(), [0.0, 0.5, 1.0, 1.5, 1.5, 1.75, 2.5, 2.5, 3.3])
        np.testing.assert_array_equal(lines["CDF"].get_ydata(), np.arange(9) / 8)
        self.assertEqual(lines["CDF"].get_drawstyle(), "steps-post")
        self.assertEqual(self.fig.axes[2].get_ylabel(), "CDF Distribution [%]")
        legend = self.fig.axes[0].get_legend()
        assert legend is not None
        self.assertEqual([text.get_text() for text in legend.get_texts()], ["PDF", "CDF"])

    def test_cdf_same_axis(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, show_cdf=True, cdf_same_axis=True)
        self.assertEqual(len(self.fig.axes), 2)
        self.assertEqual(self.fig.axes[0].get_ylim(), (0.0, 8.0))

    def test_cdf_negative(self) -> None:
        # should start at the left side of the plot and never go backwards
        self.fig = plot.plot_histogram(self.description, self.data - 5.0, self.bins - 5.0, show_cdf=True)
        x = self._get_info()[0]["CDF"].get_xdata()
        self.assertEqual(x[0], -5.0)
        self.assertTrue(np.all(np.diff(x) >= 0))

    def test_cdf_x(self) -> None:
        # percentage of the data that is less than or equal to each value
        cdf_x = [-1.0, 2.0, 2.5, 6.0]
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, units="m", cdf_x=cdf_x)
        lines, markers = self._get_info()
        self.assertEqual(list(lines), ["-1 m=0%", "2 m=62.5%", "2.5 m=87.5%", "6 m=100%"])
        self.assertEqual(markers, [(-1.0, 0.0), (2.0, 0.625), (2.5, 0.875), (6.0, 1.0)])

    def test_cdf_y(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, cdf_y=(0.5, 0.6, 1.0), formatter=".4g")
        lines, markers = self._get_info()
        self.assertEqual(list(lines), ["50%=1.5", "60%=1.75", "100%=3.3"])
        self.assertEqual(markers, [(1.5, 0.5), (1.75, 0.625), (3.3, 1.0)])

    def test_cdf_scalars(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, show_cdf=True, cdf_x=2, cdf_y=0.5)
        self.assertEqual(list(self._get_info()[0]), ["CDF", "2=62.5%", "50%=1.5"])

    def test_cdf_round_to_bin(self) -> None:
        # uses the next edge
        self.fig = plot.plot_histogram(
            self.description, self.data, self.bins, show_cdf=True, cdf_x=[1.5, 9.0], cdf_y=0.7, cdf_round_to_bin=True
        )
        lines, markers = self._get_info()
        np.testing.assert_array_equal(lines["CDF"].get_xdata(), self.bins)
        np.testing.assert_array_equal(lines["CDF"].get_ydata(), [0.0, 0.125, 0.625, 0.875, 1.0, 1.0])
        self.assertEqual(list(lines), ["CDF", "1.5=62.5%", "9=100%", "70%=3"])
        self.assertEqual(markers, [(2.0, 0.625), (7.0, 1.0), (3.0, 0.875)])

    def test_normalize_spacing(self) -> None:
        bins = np.array([0.5, 1.0, 2.0, 4.0])
        self.fig = plot.plot_histogram(self.description, self.data, bins, normalize_spacing=True)
        self.assertEqual(self._get_boxes(), [[0, 1, 1], [1, 2, 4], [2, 3, 3]])
        ax = self.fig.axes[0]
        self.assertEqual([text.get_text() for text in ax.get_xticklabels()], ["0.5", "1.0", "2.0", "4.0"])

    def test_normalize_spacing_cdf(self) -> None:
        # labels are in the units of the data, but the locations are by bin number, also when not showing the CDF itself
        bins = np.array([0.5, 1.0, 2.0, 4.0])
        for show_cdf in (True, False):
            for cdf_round_to_bin, exp_labels, exp_markers in (
                (False, ["3=87.5%", "50%=1.5"], [(2.5, 0.875), (1.5, 0.5)]),
                (True, ["3=100%", "50%=2"], [(3.0, 1.0), (2.0, 0.625)]),
            ):
                with self.subTest(show_cdf=show_cdf, cdf_round_to_bin=cdf_round_to_bin):
                    self.fig = plot.plot_histogram(
                        self.description,
                        self.data,
                        bins,
                        normalize_spacing=True,
                        show_cdf=show_cdf,
                        cdf_x=3.0,
                        cdf_y=0.5,
                        cdf_round_to_bin=cdf_round_to_bin,
                    )
                    lines, markers = self._get_info()
                    self.assertEqual(list(lines), (["CDF"] if show_cdf else []) + exp_labels)
                    self.assertEqual(markers, exp_markers)
                    plt.close(self.fig)

    def test_infinite_bins(self) -> None:
        # infinite edges use the limits of the data, but don't go backwards past the other bins
        self.fig = plot.plot_histogram(self.description, self.data, np.array([-np.inf, 1.0, 2.0, np.inf]))
        self.assertEqual(self._get_boxes(), [[0.5, 1, 1], [1, 2, 4], [2, 3.3, 3]])
        plt.close(self.fig)
        self.fig = plot.plot_histogram(self.description, self.data, np.array([-np.inf, 0.0, 5.0, np.inf]))
        self.assertEqual(self._get_boxes(), [[0, 0, 0], [0, 5, 8], [5, 5, 0]])

    def test_infinite_bins_cdf(self) -> None:
        bins = np.array([-np.inf, 1.0, 2.0, np.inf])
        self.fig = plot.plot_histogram(self.description, self.data, bins, normalize_spacing=True, show_cdf=True, cdf_x=1.5)
        lines, markers = self._get_info()
        self.assertEqual(list(lines), ["CDF", "1.5=50%"])
        self.assertEqual(markers, [(1.5, 0.5)])
        x = lines["CDF"].get_xdata()
        self.assertEqual((x[0], x[-1]), (0.0, 3.0))

    def test_fractional_counts(self) -> None:
        # total is not a whole number
        counts = np.array([1.5, 3.0, 0.0, 0.4, 0.1])
        self.fig = plot.plot_histogram(
            self.description, None, self.bins, counts=counts, show_cdf=True, cdf_round_to_bin=True, cdf_y=1.0
        )
        np.testing.assert_allclose(self.fig.axes[1].get_ylim(), (0.0, 1.05 * 60.0))
        lines, _ = self._get_info()
        np.testing.assert_allclose(lines["CDF"].get_ydata(), [0.0, 0.3, 0.9, 0.9, 0.98, 1.0])
        self.assertIn("100%=7", lines)

    def test_empty(self) -> None:
        self.fig = plot.plot_histogram(self.description, np.array([]), self.bins, show_cdf=True, cdf_x=2.0)
        self.assertEqual([box[2] for box in self._get_boxes()], [0.0] * 5)
        self.assertEqual(self.fig.axes[0].get_ylim(), (0.0, 1.0))
        self.assertEqual(list(self._get_info()[0]), ["CDF", "2=0%"])

    def test_exact_all_binned(self) -> None:
        self.fig = plot.plot_histogram(self.description, np.array([3, 1, 1]), np.array([1, 3]), use_exact_counts=True)
        self.assertEqual(self._get_boxes(), [[0, 1, 2], [1, 2, 1]])
        ax = self.fig.axes[0]
        np.testing.assert_array_equal(ax.get_xticks(), [0.5, 1.5])
        self.assertEqual([text.get_text() for text in ax.get_xticklabels()], ["1", "3"])

    def test_xlim(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, self.bins, xlim=(1.0, 4.0))
        self.assertEqual(self.fig.axes[0].get_xlim(), (1.0, 4.0))

    def test_fig_ax(self) -> None:
        fig, axes = plt.subplots(1, 2)
        self.fig = fig
        fig.suptitle("Overall")
        fig2 = plot.plot_histogram(self.description, self.data, self.bins, fig_ax=(fig, axes[1]), skip_setup_plots=True)
        self.assertIs(fig2, fig)
        self.assertEqual(axes[1].get_title(), self.description)
        assert fig.canvas.manager is not None
        self.assertEqual(fig.canvas.manager.get_window_title(), "Overall")

    def test_bad_kwargs(self) -> None:
        with self.assertRaisesRegex(AssertionError, "Unexpected keyword arguments"):
            plot.plot_histogram(self.description, self.data, self.bins, bad_option=True)  # type: ignore[call-arg]

    def test_datetimes(self) -> None:
        date_zero = np.datetime64(dt.date(2021, 2, 1)).astype(NP_DATETIME_FORM)
        data_np = date_zero + np.round(NP_INT64_PER_SEC * self.data).astype(NP_TIMEDELTA_FORM)
        bins_np = date_zero + np.round(NP_INT64_PER_SEC * self.bins).astype(NP_TIMEDELTA_FORM)
        # TODO: would prefer to handle this case better
        self.fig = plot.plot_histogram(self.description, data_np.astype(np.int64), bins_np.astype(np.int64))

    def test_infs(self) -> None:
        self.fig = plot.plot_histogram(self.description, self.data, np.array([-np.inf, -1.0, 0.0, 1.0, np.inf]))

    def test_int_cats(self) -> None:
        data = np.array([3, 3, 5, 8, 2, 2, 2])
        bins = np.array([1, 2, 3, 4, 5])
        self.fig = plot.plot_histogram(self.description, data, bins, use_exact_counts=True)

    def test_string_cats(self) -> None:
        data = np.full(10, "yes", dtype="S8")
        data[2] = "no"
        data[8] = "no"
        data[5] = "unknown"
        bins = [b"yes", b"no"]
        self.fig = plot.plot_histogram(self.description, data, bins, use_exact_counts=True)  # type: ignore[arg-type]

    def test_missing_data(self) -> None:
        with self.assertRaises(ValueError):
            plot.plot_histogram(self.description, self.data, np.array([3, 10, 15]))

    def test_missing_exacts(self) -> None:
        self.fig = plot.plot_histogram(
            self.description, np.array([1, 1, 1, 2, 3, 3, 3]), np.array([0, 3, 6]), use_exact_counts=True
        )
        self.assertEqual(self._get_boxes(), [[0, 1, 0], [1, 2, 3], [2, 3, 0], [3, 4, 4]])
        ax = self.fig.axes[0]
        # the unbinned data is the tallest bar, and should be fully visible
        np.testing.assert_allclose(ax.get_ylim(), (0.0, 1.05 * 4))
        self.assertEqual([text.get_text() for text in ax.get_xticklabels()], ["0", "3", "6", "Unbinned Data"])

    def test_counts_replacement1(self) -> None:
        self.fig = plot.plot_histogram(self.description, None, self.bins, counts=self.counts)

    def test_counts_replacement2(self) -> None:
        self.fig = plot.plot_histogram(
            self.description, None, self.bins, counts=self.counts, second_ylabel="%", show_cdf=True, cdf_round_to_bin=True
        )

    def test_counts_replacement3(self) -> None:
        with self.assertRaises(ValueError):
            plot.plot_histogram(self.description, None, self.bins, counts=self.counts, show_cdf=True)

    def test_counts_replacement4(self) -> None:
        self.fig = plot.plot_histogram(self.description, None, np.array([-np.inf, 0, np.inf]), counts=np.array([0.2, 0.5, 0.3]))

    def tearDown(self) -> None:
        if self.fig:
            plt.close(self.fig)


# %% plotting.setup_plots
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_setup_plots(unittest.TestCase):
    r"""
    Tests the plotting.setup_plots function with the following cases:
        Prepend a title
        Don't prepend a title
        Don't show the plot
        Multiple figures
        Save the plot
        Show the plot link
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        manager = self.fig.canvas.manager
        assert manager is not None
        manager.set_window_title("Figure Title")
        ax = self.fig.add_subplot(111)
        x = np.arange(0, 10, 0.1)
        y = np.sin(x)
        ax.plot(x, y)
        ax.set_title("X vs Y")
        ax.set_xlabel("time [years]")
        ax.set_ylabel("value [radians]")
        self.opts = plot.Opts()
        self.opts.case_name = "Testing"
        self.opts.show_plot = True
        self.opts.save_plot = False
        self.opts.save_path = get_tests_dir()

    def test_title(self) -> None:
        plot.setup_plots(self.fig, self.opts)

    def test_no_title(self) -> None:
        self.opts.case_name = ""
        plot.setup_plots(self.fig, self.opts)

    def test_not_showing_plot(self) -> None:
        self.opts.show_plot = False
        plot.setup_plots(self.fig, self.opts)

    def test_multiple_figs(self) -> None:
        fig_list = [self.fig]
        new_fig, ax = plt.subplots()
        ax.plot(0, 0)
        fig_list.append(new_fig)
        plot.setup_plots(fig_list, self.opts)
        plt.close(new_fig)

    def test_saving_plot(self) -> None:
        this_filename = get_tests_dir().joinpath(self.opts.case_name + " - Figure Title.png")
        self.opts.save_plot = True
        plot.setup_plots(self.fig, self.opts)
        # remove file
        this_filename.unlink(missing_ok=True)

    def test_show_link(self) -> None:
        this_filename = get_tests_dir().joinpath(self.opts.case_name + " - Figure Title.png")
        self.opts.save_plot = True
        self.opts.show_link = True
        with capture_output() as ctx:
            plot.setup_plots(self.fig, self.opts)
        output = ctx.get_output()
        ctx.close()
        # remove file
        this_filename.unlink(missing_ok=True)
        self.assertTrue(output.startswith('Plots saved to <a href="'))

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% plotting.save_zoomed_version
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_save_zoomed_version(unittest.TestCase):
    r"""
    Tests the plotting.save_zoomed_version function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        self.fig = plt.figure()
        manager = self.fig.canvas.manager
        assert manager is not None
        manager.set_window_title("Figure Title")
        self.ax = self.fig.add_subplot(111)
        x = np.arange(0, 10, 0.1)
        y = 4.5 * np.sin(x)
        self.ax.plot(x, y)
        self.ax.set_title("X vs Y")
        self.ax.set_xlabel("time [years]")
        self.ax.set_ylabel("value [radians]")
        self.ax.set_ylim((-5.0, 5.0))
        self.opts = plot.Opts()
        self.opts.case_name = "Testing"
        self.opts.show_plot = True
        self.opts.save_plot = False
        self.opts.save_path = get_tests_dir()

    def test_no_change(self) -> None:
        init_ylim = self.ax.get_ylim()
        ylims = None
        plot.save_zoomed_version(self.fig, self.ax, ylims, opts=self.opts)
        self.assertEqual(self.ax.get_ylim(), init_ylim)

    def test_nominal(self) -> None:
        ylims = (-0.2, 0.2)
        self.assertNotEqual(self.ax.get_ylim(), ylims)
        plot.save_zoomed_version(self.fig, self.ax, ylims, opts=self.opts)
        self.assertEqual(self.ax.get_ylim(), ylims)

    def test_dual_axis(self) -> None:
        init_ylim = self.ax.get_ylim()
        ax2 = self.ax.twinx()
        ax2.set_ylim((init_ylim[0] * 1e3, init_ylim[1] * 1e3))
        ax2.set_ylabel("New Axis")
        ylims = (init_ylim[0] * 10, init_ylim[1] * 10)
        self.assertEqual(self.ax.get_ylim(), init_ylim)
        plot.save_zoomed_version(self.fig, self.ax, ylims, opts=self.opts, ax2=ax2)
        self.assertEqual(self.ax.get_ylim(), ylims)
        self.assertEqual(ax2.get_ylim(), (init_ylim[0] * 1e4, init_ylim[1] * 1e4))

    def test_dual_zero_axis(self) -> None:
        self.ax.set_ylim((0, 5))
        ax2 = self.ax.twinx()
        ax2.set_ylim((0, 1))
        plot.save_zoomed_version(self.fig, self.ax, (-1, 1), opts=self.opts, ax2=ax2)
        self.assertEqual(self.ax.get_ylim(), (-1, 1))
        self.assertEqual(ax2.get_ylim(), (-0.2, 0.2))

    def test_bad_limits(self) -> None:
        self.ax.set_ylim((0, 5))
        ax2 = self.ax.twinx()
        ax2.set_ylim((-1, 0))
        with self.assertRaises(ValueError):
            plot.save_zoomed_version(self.fig, self.ax, (-1, 1), opts=self.opts, ax2=ax2)

    def tearDown(self) -> None:
        plt.close(self.fig)


# %% Unit test execution
if __name__ == "__main__":
    plot.suppress_plots()
    unittest.main(exit=False)
