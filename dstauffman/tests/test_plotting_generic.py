r"""
Test file for the `generic` module of the "dstauffman.plotting" library.

Notes
-----
#.  Written by David C. Stauffer in May 2020.

"""

# %% Imports
from __future__ import annotations

import datetime as dt
from typing import Any, TYPE_CHECKING
import unittest
from unittest.mock import Mock, patch

from slog import LogLevel

from dstauffman import HAVE_DS, HAVE_MPL, HAVE_NUMPY, NP_DATETIME_UNITS, NP_INT64_PER_SEC, NP_TIMEDELTA_FORM
from dstauffman.aerospace import quat_norm
import dstauffman.plotting as plot

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

if HAVE_MPL:
    import matplotlib.pyplot as plt
if HAVE_NUMPY:
    import numpy as np


# %% plotting.generic._build_indices
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_plotting_generic__build_indices(unittest.TestCase):
    r"""
    Tests the plotting.generic._build_indices function with the following cases:
        No times
        All empty
        Some empty (x2)
        Different times
        Shared time
    """

    def setUp(self) -> None:
        self.time = np.arange(5.0)
        self.empty = np.array([])

    def test_no_times(self) -> None:
        ix = plot.generic._build_indices([], -np.inf, np.inf)
        self.assertEqual(ix, {"pts": [], "one": []})

    def test_all_empty(self) -> None:
        ix = plot.generic._build_indices([self.empty, self.empty.copy()], -np.inf, np.inf)
        self.assertEqual(ix["pts"], [])
        self.assertEqual([x.size for x in ix["one"]], [0, 0])

    def test_first_empty(self) -> None:
        ix = plot.generic._build_indices([self.empty, self.time], -np.inf, np.inf)
        self.assertEqual(ix["pts"], [0.0, 4.0])
        self.assertEqual([x.size for x in ix["one"]], [0, 5])

    def test_last_empty(self) -> None:
        ix = plot.generic._build_indices([self.time, self.empty], -np.inf, np.inf)
        self.assertEqual(ix["pts"], [0.0, 4.0])
        self.assertEqual([x.size for x in ix["one"]], [5, 0])

    def test_different_times(self) -> None:
        ix = plot.generic._build_indices([self.time, self.time + 2.0], 1.0, 5.0)
        self.assertEqual(ix["pts"], [1.0, 5.0])
        self.assertEqual(len(ix["one"]), 2)
        np.testing.assert_array_equal(ix["one"][0], [False, True, True, True, True])
        np.testing.assert_array_equal(ix["one"][1], [True, True, True, True, False])

    def test_shared_time(self) -> None:
        # should have exactly one set of indices per channel
        ix = plot.generic._build_indices([self.time, self.time, self.time], 1.0, 3.0, label="two")
        self.assertEqual(ix["pts"], [1.0, 3.0])
        self.assertEqual(len(ix["two"]), 3)
        for this_ix in ix["two"]:
            np.testing.assert_array_equal(this_ix, [False, True, True, True, False])


# %% plotting.make_time_plot
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_time_plot(unittest.TestCase):
    r"""
    Tests the plotting.make_time_plot function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        # fmt: off
        self.description      = "Values vs Time"
        self.time             = np.arange(-10.0, 10.1, 0.1)
        self.data             = self.time + np.cos(self.time)
        self.name             = ""
        self.elements         = None
        self.units            = ""
        self.time_units       = "sec"
        self.start_date       = ""
        self.rms_xmin         = -np.inf
        self.rms_xmax         = np.inf
        self.disp_xmin        = -np.inf
        self.disp_xmax        = np.inf
        self.single_lines     = False
        self.colormap         = "Paired"
        self.use_mean         = False
        self.plot_zero        = False
        self.show_rms         = True
        self.legend_loc       = "best"
        self.second_units     = None
        self.leg_scale        = None
        self.ylabel           = None
        self.data_as_rows     = True
        self.extra_plotter    = None
        self.use_zoh          = False
        self.label_vert_lines = True
        self.fig: Figure | None = None
        # fmt: on

    def test_simple(self) -> None:
        self.fig = plot.make_time_plot(self.description, self.time, self.data)
        self.assertIsNotNone(self.fig)

    def test_nominal(self) -> None:
        self.fig = plot.make_time_plot(
            self.description,
            self.time,
            self.data,
            name=self.name,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            second_units=self.second_units,
            leg_scale=self.leg_scale,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            extra_plotter=self.extra_plotter,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.fig)

    def test_scalars(self) -> None:
        self.fig = plot.make_time_plot("", 0, 0)
        self.assertIsNotNone(self.fig)

    def test_0d(self) -> None:
        self.fig = plot.make_time_plot("", np.array(5), np.array(10.0))
        self.assertIsNotNone(self.fig)

    def test_list1(self) -> None:
        data = [self.data, self.data + 0.5, self.data + 1.0]
        self.fig = plot.make_time_plot(self.description, self.time, data)
        self.assertIsNotNone(self.fig)

    def test_list2(self) -> None:
        time = [self.time, self.time[:-1]]
        data = [self.data, 2 * self.data[:-1]]
        self.fig = plot.make_time_plot(self.description, time, data)
        self.assertIsNotNone(self.fig)

    def test_row_vectors(self) -> None:
        data = np.vstack((self.data, np.sin(self.time)))
        self.fig = plot.make_time_plot(self.description, self.time, data)
        self.assertIsNotNone(self.fig)

    def test_col_vectors(self) -> None:
        data = np.column_stack((self.data, np.sin(self.time)))
        self.fig = plot.make_time_plot(self.description, self.time, data, data_as_rows=False)
        self.assertIsNotNone(self.fig)

    def test_datetimes(self) -> None:
        time = np.datetime64("2021-06-01T00:00:00", NP_DATETIME_UNITS) + np.round(self.time * NP_INT64_PER_SEC).astype(
            np.int64
        ).astype(NP_TIMEDELTA_FORM)
        self.fig = plot.make_time_plot(
            self.description,
            time,
            self.data,
            name=self.name,
            elements=self.elements,
            units=self.units,
            time_units="numpy",
            start_date="",
            rms_xmin=time[5],
            rms_xmax=time[25],
            disp_xmin=time[1],
            disp_xmax=time[-2],
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            extra_plotter=self.extra_plotter,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.fig)

    def test_strings(self) -> None:
        time = np.arange(100.0)
        data = np.full(100, "open", dtype="S6")
        data[10:20] = "closed"
        self.fig = plot.make_time_plot(self.description, time, data, show_rms=False)
        self.assertIsNotNone(self.fig)

    @unittest.skipIf(not HAVE_DS, "Skipping due to missing datashader dependency.")
    def test_datashader(self) -> None:
        time = np.linspace(0.0, 1000.0, 10**6)
        data = np.random.default_rng().random(10**6)
        self.fig = plot.make_time_plot(self.description, time, data, use_datashader=True)
        self.assertIsNotNone(self.fig)

    @unittest.skipIf(not HAVE_DS, "Skipping due to missing datashader dependency.")
    def test_datashader_dates(self) -> None:
        temp = np.linspace(0.0, 1000.0, 10**6)
        time = np.datetime64("2021-06-01T00:00:00", NP_DATETIME_UNITS) + np.round(temp * NP_INT64_PER_SEC).astype(
            np.int64
        ).astype(NP_TIMEDELTA_FORM)
        data = np.random.default_rng().random(10**6)
        self.fig = plot.make_time_plot(self.description, time, data, time_units="numpy", use_datashader=True)
        self.assertIsNotNone(self.fig)

    @unittest.skipIf(not HAVE_DS, "Skipping due to missing datashader dependency.")
    def test_datashader_strings(self) -> None:
        time = np.linspace(0.0, 1000.0, 10**4)
        data = np.full(10**4, "open", dtype="S6")
        data[1000:2000] = "closed"
        self.fig = plot.make_time_plot(self.description, time, data, show_rms=False, use_datashader=True)
        self.assertIsNotNone(self.fig)

    def tearDown(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)


# %% plotting.make_difference_plot
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_difference_plot(unittest.TestCase):
    r"""
    Tests the plotting.make_difference_plot function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        # fmt: off
        self.description      = "example"
        self.time_one         = np.arange(11)
        self.time_two         = np.arange(2, 13)
        self.data_one         = 1e-6 * np.random.default_rng().random((2, 11))
        self.data_two         = self.data_one[:, [2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1]] - 1e-6
        self.name_one         = "test1"
        self.name_two         = "test2"
        self.elements         = ["x", "y"]
        self.units            = "rad"
        self.time_units       = "sec"
        self.start_date       = str(dt.datetime.now())
        self.rms_xmin         = 0
        self.rms_xmax         = 10
        self.disp_xmin        = -2
        self.disp_xmax        = np.inf
        self.make_subplots    = True
        self.single_lines     = False
        self.colormap         = plot.COLOR_LISTS["dbl_comp"]
        self.use_mean         = False
        self.plot_zero        = False
        self.show_rms         = True
        self.legend_loc       = "best"
        self.show_extra       = True
        self.second_units     = "micro"
        self.ylabel           = None
        self.data_as_rows     = True
        self.tolerance        = 0
        self.return_err       = True
        self.use_zoh          = False
        self.label_vert_lines = True
        self.figs: list[Figure] | None = None
        # fmt: on

    def test_nominal(self) -> None:
        self.return_err = False
        self.figs = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_no_subplots(self) -> None:
        self.make_subplots = False
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_no_start_date(self) -> None:
        self.start_date = ""
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_only_data_one(self) -> None:
        self.data_two.fill(np.nan)
        self.name_two = ""
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)
        self.assertTrue(np.all(np.isnan(err["diff"])))

    def test_only_data_two(self) -> None:
        self.data_one = None  # type: ignore[assignment]
        self.name_one = ""
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)
        self.assertTrue(np.all(np.isnan(err["diff"])))

    def test_rms_bounds(self) -> None:
        self.rms_xmin = 5
        self.rms_xmax = 7
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_use_mean(self) -> None:
        self.use_mean = True
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_no_rms_in_legend(self) -> None:
        self.show_rms = False
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_plot_zero(self) -> None:
        self.plot_zero = True
        self.figs, err = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_disp_bounds(self) -> None:
        self.figs = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.data_one,
            self.data_two,
            elements=self.elements,
            units=self.units,
            disp_xmin=2,
            disp_xmax=5,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_no_overlap(self) -> None:
        time_one = np.arange(11.0)
        time_two = np.arange(2.0, 13.0) + 0.5
        self.return_err = False
        self.figs = plot.make_difference_plot(  # type: ignore[call-overload]
            self.description,
            time_one,
            time_two,
            self.data_one,
            self.data_two,
            name_one=self.name_one,
            name_two=self.name_two,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_none1(self) -> None:
        self.figs = plot.make_difference_plot(self.description, self.time_one, None, self.data_one, None)  # type: ignore[call-overload]
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    def test_none2(self) -> None:
        self.figs = plot.make_difference_plot(self.description, None, self.time_two, None, self.data_two)  # type: ignore[call-overload]
        self.assertIsNotNone(self.figs)
        self.assertGreaterEqual(len(self.figs), 1)

    @patch("dstauffman.plotting.generic.logger")
    def test_none3(self, mock_logger: Mock) -> None:
        self.figs = plot.make_difference_plot("", None, None, None, None)  # type: ignore[call-overload]
        self.assertEqual(mock_logger.log.call_count, 1)
        mock_logger.log.assert_called_with(
            LogLevel.L5, 'No %s data was provided, so no plot was generated for "%s".', "differences", ""
        )
        self.assertIsNotNone(self.figs)
        self.assertEqual(len(self.figs), 0)

    def tearDown(self) -> None:
        if self.figs:
            for this_fig in self.figs:
                plt.close(this_fig)


# %% plotting.make_quaternion_plot
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_quaternion_plot(unittest.TestCase):
    r"""
    Tests the plotting.make_quaternion_plot function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        prng = np.random.default_rng()
        # fmt: off
        self.description      = "example"
        self.time_one         = np.arange(11)
        self.time_two         = np.arange(2, 13)
        self.quat_one         = quat_norm(prng.random((4, 11)))
        self.quat_two         = quat_norm(prng.random((4, 11)))
        self.name_one         = "test1"
        self.name_two         = "test2"
        self.time_units       = "sec"
        self.start_date       = str(dt.datetime.now())
        self.plot_components  = True
        self.rms_xmin         = 0
        self.rms_xmax         = 10
        self.disp_xmin        = -2
        self.disp_xmax        = np.inf
        self.make_subplots    = True
        self.single_lines     = False
        self.use_mean         = False
        self.plot_zero        = False
        self.show_rms         = True
        self.legend_loc       = "best"
        self.show_extra       = True
        self.second_units     = ("µrad", 1e6)
        self.data_as_rows     = True
        self.tolerance        = 0
        self.return_err       = False
        self.use_zoh          = False
        self.label_vert_lines = True
        self.figs: list[Figure] | None = None
        # fmt: on

    def test_nominal(self) -> None:
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.quat_one,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        for i in range(3):
            self.assertLess(abs(err["diff"][i]), 3.15)

    def test_no_subplots(self) -> None:
        self.make_subplots = False
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.quat_one,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        for i in range(3):
            self.assertLess(abs(err["diff"][i]), 3.15)

    def test_no_components(self) -> None:
        self.plot_components = False
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.quat_one,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        for i in range(3):
            self.assertLess(abs(err["diff"][i]), 3.15)
        self.assertLess(abs(err["mag"]), 3.15)

    def test_no_start_date(self) -> None:
        self.start_date = ""
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.quat_one,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        for i in range(3):
            self.assertLess(abs(err["diff"][i]), 3.15)

    def test_only_quat_one(self) -> None:
        self.quat_two.fill(np.nan)
        self.name_two = ""
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.quat_one,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertTrue(np.all(np.isnan(err["diff"])))

    def test_only_quat_two(self) -> None:
        self.name_one = ""
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            None,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        self.assertTrue(np.all(np.isnan(err["diff"])))

    def test_rms_bounds(self) -> None:
        self.rms_xmin = 5
        self.rms_xmax = 7
        self.return_err = True
        self.figs, err = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description,
            self.time_one,
            self.time_two,
            self.quat_one,
            self.quat_two,
            name_one=self.name_one,
            name_two=self.name_two,
            time_units=self.time_units,
            start_date=self.start_date,
            plot_components=self.plot_components,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            show_extra=self.show_extra,
            data_as_rows=self.data_as_rows,
            tolerance=self.tolerance,
            return_err=self.return_err,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )
        for i in range(3):
            self.assertLess(abs(err["diff"][i]), 3.15)

    def test_use_mean(self) -> None:
        self.figs = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description, self.time_one, self.time_two, self.quat_one, self.quat_two, use_mean=True
        )

    def test_no_rms_in_legend(self) -> None:
        self.figs = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description, self.time_one, self.time_two, self.quat_one, self.quat_two, use_mean=True, show_rms=False
        )

    def test_plot_zero(self) -> None:
        self.figs = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description, self.time_one, self.time_two, self.quat_one, self.quat_two, plot_zero=True
        )

    def test_disp_bounds(self) -> None:
        self.figs = plot.make_quaternion_plot(  # type: ignore[call-overload]
            self.description, self.time_one, self.time_two, self.quat_one, self.quat_two, disp_xmin=2, disp_xmax=5
        )

    def test_no_overlap(self) -> None:
        time_one = np.arange(11.0).astype(float)
        time_two = np.arange(2.0, 13.0) + 0.5
        self.figs = plot.make_quaternion_plot(self.description, time_one, time_two, self.quat_one, self.quat_two)  # type: ignore[call-overload]

    def test_none1(self) -> None:
        self.figs = plot.make_quaternion_plot(self.description, self.time_one, None, self.quat_one, None)  # type: ignore[call-overload]

    def test_none2(self) -> None:
        self.figs = plot.make_quaternion_plot(self.description, None, self.time_two, None, self.quat_two)  # type: ignore[call-overload]

    @patch("dstauffman.plotting.generic.logger")
    def test_none3(self, mock_logger: Mock) -> None:
        self.figs = plot.make_quaternion_plot("", None, None, None, None)  # type: ignore[call-overload]
        mock_logger.log.assert_called_once()
        mock_logger.log.assert_called_with(
            LogLevel.L5, 'No %s data was provided, so no plot was generated for "%s".', "quaternions", ""
        )

    def tearDown(self) -> None:
        if self.figs:
            plot.close_all(self.figs)


# %% plotting.make_error_bar_plot
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_error_bar_plot(unittest.TestCase):
    r"""
    Tests the plotting.make_error_bar_plot function with the following cases:
        TBD
    """

    def setUp(self) -> None:
        prng = np.random.default_rng()
        # fmt: off
        self.description      = "Random Data Error Bars"
        self.time             = np.arange(11)
        self.data             = np.array([[3.0], [-2.0], [5]]) + prng.random((3, 11))
        self.mins             = self.data - 0.5 * prng.random((3, 11))
        self.maxs             = self.data + 1.5 * prng.random((3, 11))
        self.elements         = ["x", "y", "z"]
        self.units            = "rad"
        self.time_units       = "sec"
        self.start_date       = "  t0 = " + str(dt.datetime.now())
        self.rms_xmin         = 1
        self.rms_xmax         = 10
        self.disp_xmin        = -2
        self.disp_xmax        = np.inf
        self.single_lines     = False
        self.colormap         = "tab10"
        self.use_mean         = False
        self.plot_zero        = False
        self.show_rms         = True
        self.legend_loc       = "best"
        self.second_units     = "milli"
        self.ylabel           = None
        self.data_as_rows     = True
        self.label_vert_lines = True
        self.fig: Figure | None = None
        # fmt: on

    def test_nominal(self) -> None:
        self.fig = plot.make_error_bar_plot(
            self.description,
            self.time,
            self.data,
            self.mins,
            self.maxs,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            label_vert_lines=self.label_vert_lines,
        )

    def tearDown(self) -> None:
        if self.fig:
            plt.close(self.fig)


# %% plotting.make_bar_plot
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_bar_plot(unittest.TestCase):
    r"""
    Tests the plotting.make_bar_plot function with the following cases:
        Nominal
        Data by columns
        Lists of data
        Missing data
        RMS instead of mean
        Without the RMS
        Ignoring empty channels
        Dates
        Limits
        Second units
        Extra plotter
        Existing figure
        No data
        Bad elements
        Different times
    """

    def setUp(self) -> None:
        self.time = np.arange(5.0)
        self.data = np.array([[60.0, 60.0, 70.0, 60.0, 60.0], [30.0, 30.0, 20.0, 40.0, 30.0]])
        self.figs: list[Figure] = []

    def _plot(self, time: Any, data: Any, **kwargs: Any) -> Axes:
        fig = plot.make_bar_plot("Bars", time, data, units="%", **kwargs)
        self.figs.append(fig)
        return fig.axes[0]

    def _check_heights(self, ax: Axes, exp: list[tuple[float, float]]) -> None:
        # Note: the channels are drawn from the top of the stack to the bottom
        heights = []
        for bars in ax.collections:
            y_values = np.vstack([path.vertices for path in bars.get_paths()])[:, 1]
            heights.append((np.min(y_values), np.max(y_values)))
        np.testing.assert_allclose(heights[::-1], exp)

    @staticmethod
    def _get_labels(ax: Axes) -> list[str]:
        legend = ax.get_legend()
        assert legend is not None
        return [text.get_text() for text in legend.get_texts()]

    def test_nominal(self) -> None:
        ax = self._plot(self.time, self.data, elements=["One", "Two"], name="Test")
        self._check_heights(ax, [(0.0, 70.0), (60.0, 100.0)])
        exp = ["Test Two (Mean: 30.000 %)", "Test One (Mean: 62.000 %)", "Mean Start Time", "Mean Stop Time"]
        self.assertEqual(self._get_labels(ax), exp)
        self.assertEqual(ax.get_title(), "Bars")
        self.assertEqual(ax.get_ylim(), (0.0, 100.0))

    def test_columns(self) -> None:
        ax = self._plot(self.time, self.data.T, data_as_rows=False)
        self._check_heights(ax, [(0.0, 70.0), (60.0, 100.0)])

    def test_lists(self) -> None:
        for time in (self.time, [self.time, self.time.copy()]):
            with self.subTest(kind=type(time)):
                ax = self._plot(time, [self.data[0, :], self.data[1, :]])
                self._check_heights(ax, [(0.0, 70.0), (60.0, 100.0)])

    def test_missing_data(self) -> None:
        self.data[0, 2] = np.nan
        ax = self._plot(self.time, self.data)
        # the second channel is still plotted, but starts from zero at the missing point
        self._check_heights(ax, [(0.0, 60.0), (0.0, 100.0)])
        self.assertEqual(len(ax.collections[0].get_paths()), 1)
        self.assertEqual(self._get_labels(ax)[:2], ["Channel 2 (Mean: 30.000 %)", "Channel 1 (Mean: 60.000 %)"])

    def test_rms(self) -> None:
        ax = self._plot(self.time, self.data, use_mean=False, rms_xmin=1.0, rms_xmax=1.0)
        exp = ["Channel 2 (RMS: 30.000 %)", "Channel 1 (RMS: 60.000 %)", "RMS Start Time", "RMS Stop Time"]
        self.assertEqual(self._get_labels(ax), exp)

    def test_no_rms(self) -> None:
        ax = self._plot(self.time, self.data, show_rms=False)
        self.assertEqual(self._get_labels(ax), ["Channel 2", "Channel 1"])

    def test_ignore_empties(self) -> None:
        data = np.vstack((np.zeros(5), self.data))
        ax = self._plot(self.time, data, ignore_empties=True, show_rms=False)
        self.assertEqual(self._get_labels(ax), ["Channel 3", "Channel 2"])
        self._check_heights(ax, [(0.0, 70.0), (60.0, 100.0)])

    def test_dates(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + self.time.astype("timedelta64[s]")
        ax = self._plot(dates, self.data, time_units="numpy", rms_xmin=dates[2], rms_xmax=dates[2])
        self.assertEqual(self._get_labels(ax)[:2], ["Channel 2 (Mean: 20.000 %)", "Channel 1 (Mean: 70.000 %)"])

    def test_limits(self) -> None:
        ax = self._plot(self.time, self.data, disp_xmin=1.0, disp_xmax=3.0, ylims=(10.0, 50.0), legend_loc="none")
        self.assertEqual(ax.get_xlim(), (1.0, 3.0))
        self.assertEqual(ax.get_ylim(), (10.0, 50.0))
        self.assertIsNone(ax.get_legend())

    def test_second_units(self) -> None:
        self._plot(self.time, self.data, second_units=("Fraction", 0.01))
        self.assertEqual(len(self.figs[0].axes), 2)
        np.testing.assert_allclose(self.figs[0].axes[1].get_ylim(), (0.0, 1.0))

    def test_extra_plotter(self) -> None:
        plotter = Mock()
        ax = self._plot(self.time, self.data, extra_plotter=plotter)
        plotter.assert_called_once_with(fig=self.figs[0], ax=[ax])

    def test_fig_ax(self) -> None:
        fig, ax = plt.subplots()
        self.assertIs(self._plot(self.time, self.data, fig_ax=(fig, ax)), ax)
        self.assertIs(self.figs[0], fig)

    def test_no_data(self) -> None:
        with self.assertRaises(ValueError):
            plot.make_bar_plot("Bars", self.time, None)  # type: ignore[arg-type]

    def test_bad_elements(self) -> None:
        with self.assertRaises(AssertionError):
            plot.make_bar_plot("Bars", self.time, self.data, elements=["One"])

    def test_different_times(self) -> None:
        for time_two, data_two in ((self.time[:3], self.data[1, :3]), (self.time + 1.0, self.data[1, :])):
            with self.subTest(size=time_two.size), self.assertRaisesRegex(ValueError, "same time vector"):
                plot.make_bar_plot("Bars", [self.time, time_two], [self.data[0, :], data_two])

    def tearDown(self) -> None:
        plot.close_all(self.figs)


# %% plotting.make_categories_plot
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_categories_plot(unittest.TestCase):
    r"""
    Tests the plotting.make_categories_plot function with the following cases:
        Nominal
        Minimal
        Single lines (as subplots and as separate figures)
        Datashader
    """

    def setUp(self) -> None:
        # fmt: off
        self.description      = "Values vs Time"
        self.time             = np.arange(-10.0, 10.1, 0.1)
        self.data             = self.time + np.cos(self.time)
        self.MeasStatus       = type("MeasStatus", (object,), {"rejected": 0, "accepted": 1})
        self.cats             = np.full(self.time.shape, self.MeasStatus.accepted, dtype=int)  # type: ignore[attr-defined, type-var]
        self.cats[50:100]     = self.MeasStatus.rejected  # type: ignore[attr-defined]
        self.cat_names        = {0: "rejected", 1: "accepted"}
        self.name             = ""
        self.elements         = None
        self.units            = ""
        self.time_units       = "sec"
        self.start_date       = ""
        self.rms_xmin         = -np.inf
        self.rms_xmax         = np.inf
        self.disp_xmin        = -np.inf
        self.disp_xmax        = np.inf
        self.make_subplots    = True
        self.single_lines     = False
        self.colormap         = "Paired"
        self.use_mean         = False
        self.plot_zero        = False
        self.show_rms         = True
        self.legend_loc       = "best"
        self.second_units     = "unity"
        self.ylabel           = None
        self.data_as_rows     = True
        self.use_zoh          = False
        self.label_vert_lines = True
        self.figs: list[Figure] | None = None
        # fmt: on

    def test_nominal(self) -> None:
        self.figs = plot.make_categories_plot(
            self.description,
            self.time,
            self.data,
            self.cats,
            cat_names=self.cat_names,
            name=self.name,
            elements=self.elements,
            units=self.units,
            time_units=self.time_units,
            start_date=self.start_date,
            rms_xmin=self.rms_xmin,
            rms_xmax=self.rms_xmax,
            disp_xmin=self.disp_xmin,
            disp_xmax=self.disp_xmax,
            make_subplots=self.make_subplots,
            single_lines=self.single_lines,
            colormap=self.colormap,
            use_mean=self.use_mean,
            plot_zero=self.plot_zero,
            show_rms=self.show_rms,
            legend_loc=self.legend_loc,
            second_units=self.second_units,
            ylabel=self.ylabel,
            data_as_rows=self.data_as_rows,
            use_zoh=self.use_zoh,
            label_vert_lines=self.label_vert_lines,
        )

    def test_minimal(self) -> None:
        self.figs = plot.make_categories_plot(self.description, self.time, self.data, self.cats)

    def test_single_lines_subplots(self) -> None:
        data = np.vstack((self.data, self.data / 2.0, -self.data))
        self.figs = plot.make_categories_plot(
            self.description,
            self.time,
            data,
            self.cats,
            cat_names=self.cat_names,
            single_lines=True,
            make_subplots=True,
            show_rms=False,
            units="m",
            disp_xmin=-8.0,
        )
        self.assertEqual(len(self.figs), 1)
        self.assertEqual(len(self.figs[0].axes), 6)
        for ax in self.figs[0].axes:
            # one row per channel and one column per category
            spec = ax.get_subplotspec()
            assert spec is not None
            row = spec.rowspan.start
            col = spec.colspan.start
            line = ax.lines[-1]
            self.assertEqual(line.get_label(), f"Channel {row + 1} {self.cat_names[col]}")
            np.testing.assert_array_equal(line.get_ydata(), data[row, self.cats == col])
            self.assertEqual(ax.get_ylabel(), f"Channel {row + 1} [m]")
            self.assertEqual(ax.get_xlabel(), "Time [sec]")
            self.assertEqual(ax.get_xlim()[0], -8.0)

    def test_single_lines_figures(self) -> None:
        data = np.vstack((self.data, self.data / 2.0))
        self.figs = plot.make_categories_plot(
            self.description,
            self.time,
            data,
            self.cats,
            cat_names=self.cat_names,
            single_lines=True,
            make_subplots=False,
            show_rms=False,
            disp_xmin=-8.0,
            ylims=(-20.0, 20.0),
        )
        exp = ["Channel 1 rejected", "Channel 1 accepted", "Channel 2 rejected", "Channel 2 accepted"]
        self.assertEqual(len(self.figs), 4)
        for fig, label in zip(self.figs, exp):
            assert fig.canvas.manager is not None
            self.assertEqual(fig.canvas.manager.get_window_title(), f"{self.description} {label}")
            ax = fig.axes[0]
            self.assertEqual(ax.lines[-1].get_label(), label)
            self.assertEqual(ax.get_xlabel(), "Time [sec]")
            self.assertEqual(ax.get_xlim()[0], -8.0)
            self.assertEqual(ax.get_ylim(), (-20.0, 20.0))

    def test_single_lines_plot_zero(self) -> None:
        self.figs = plot.make_categories_plot(
            self.description, self.time, self.data + 100.0, self.cats, single_lines=True, plot_zero=True
        )
        self.assertEqual(len(self.figs[0].axes), 2)
        for ax in self.figs[0].axes:
            self.assertLessEqual(ax.get_ylim()[0], 0.0)

    @unittest.skipIf(not HAVE_DS, "Skipping due to missing datashader dependency.")
    def test_datashader_cats(self) -> None:
        time = np.arange(10000.0)
        data = time + np.sin(time / np.pi / 100.0)
        cats = np.full(time.shape, self.MeasStatus.accepted, dtype=int)  # type: ignore[attr-defined, type-var]
        cats[500:1000] = self.MeasStatus.rejected  # type: ignore[attr-defined]
        self.figs = plot.make_categories_plot(self.description, time, data, cats, use_datashader=True)

    def tearDown(self) -> None:
        if self.figs:
            for this_fig in self.figs:
                plt.close(this_fig)


# %% plotting.make_connected_sets
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_make_connected_sets(unittest.TestCase):
    r"""
    Tests the plotting.make_connected_sets function with the following cases:
        Nominal
        Color by Quad
        Color by Magnitude
        Center Origin
    """

    def setUp(self) -> None:
        prng = np.random.default_rng()
        self.description = "Focal Plane Sightings"
        self.points = 2 * prng.uniform(-1.0, 0, (2, 100))
        self.innovs = 0.1 * prng.normal(size=self.points.shape)
        self.fig: Figure | None = None

    def test_nominal(self) -> None:
        self.fig = plot.make_connected_sets(self.description, self.points, self.innovs)

    def test_color_by_direction(self) -> None:
        self.fig = plot.make_connected_sets(self.description, self.points, self.innovs, color_by="direction")

    def test_color_by_magnitude(self) -> None:
        self.fig = plot.make_connected_sets(self.description, self.points, self.innovs, color_by="magnitude")

    def test_center_origin(self) -> None:
        self.fig = plot.make_connected_sets(self.description, self.points, self.innovs, center_origin=True)

    def test_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            plot.make_connected_sets(self.description, self.points, self.innovs, color_by="bad_option")

    def tearDown(self) -> None:
        if self.fig:
            plt.close(self.fig)


# %% Unit test execution
if __name__ == "__main__":
    if HAVE_MPL:
        plt.ioff()
    unittest.main(exit=False)
