r"""
Test file for the `aerospace` module of the "dstauffman.plotting" library.

Notes
-----
#.  Written by David C. Stauffer in December 2018.

"""

# %% Imports
from __future__ import annotations

import datetime as dt
import pathlib
import tempfile
from typing import Any, TYPE_CHECKING
import unittest
from unittest.mock import patch
import warnings

from slog import LogLevel

from dstauffman import HAVE_MPL, HAVE_NUMPY
from dstauffman.aerospace import Kf, KfInnov, qrot
import dstauffman.plotting as plot

if HAVE_MPL:
    from matplotlib.colors import to_rgba
    from matplotlib.dates import date2num
if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

if HAVE_MPL:
    import matplotlib.pyplot as plt
if HAVE_NUMPY:
    import numpy as np


# %% Setup for testing
def _get_kf(name: str, active: NDArray[np.int_]) -> Kf:
    r"""Build a filter output, where the covariance for each state is one more than the state number."""
    time = np.arange(20.0)
    kf = Kf(name=name, num_points=time.size, num_states=active.size, active_states=active)
    kf.time = time
    kf.pos = 1000.0 * np.vstack((np.cos(time), np.sin(time), time))
    kf.vel = np.vstack((-np.sin(time), np.cos(time), np.ones(time.size)))
    kf.covar[:] = active[:, np.newaxis] + 1.0  # type: ignore[index]
    return kf


def _get_innov(name: str) -> KfInnov:
    r"""Build a set of innovations with two axes."""
    time = np.arange(20.0)
    kf = KfInnov(name=name, units="m", num_innovs=time.size, num_axes=2)
    kf.time = time
    kf.innov = np.vstack((np.cos(time), np.sin(time)))
    kf.norm = 1.5 * kf.innov
    return kf


def _get_ylabels(figs: list[Figure]) -> list[list[str]]:
    r"""Get the Y label from every axis of each figure."""
    return [[ax.get_ylabel() for ax in fig.axes] for fig in figs]


# %% plotting.minimize_names
class Test_minimize_names(unittest.TestCase):
    r"""
    Tests the plotting.minimize_names function with the following cases:
        Nominal with numbers
    """

    def test_nominal(self) -> None:
        out = plot.minimize_names(("1", "2", "3"))
        self.assertEqual(out, "1,2,3")

    def test_single(self) -> None:
        out = plot.minimize_names(("Single Name",))
        self.assertEqual(out, "Single Name")

    def test_same_names(self) -> None:
        names = ("Gyro Bias", "Gyro Bias", "Gyro Bias")
        exp = "Gyro Bias,,"
        out = plot.minimize_names(names)
        self.assertEqual(out, exp)

    def test_similar_names(self) -> None:
        names = ("Gyro Bias", "Gyro Bias ARW", "Gyro Bias RRW")
        exp = "Gyro Bias, ARW, RRW"
        out = plot.minimize_names(names)
        self.assertEqual(out, exp)

    def test_almost_same_names(self) -> None:
        names = ("Attitude X", "Attitude Y", "Attitude Z")
        exp = "Attitude X,Y,Z"
        out = plot.minimize_names(names)
        self.assertEqual(out, exp)

    def test_bad_numbers(self) -> None:
        out = plot.minimize_names(("11", "12", "13"))
        self.assertEqual(out, "11,12,13")

    def test_combine(self) -> None:
        names = ("Gyro Bias 1", "Gyro Bias 2", "Gyro Bias 444")
        exp = "Gyro Bias 1,2,444"
        out = plot.minimize_names(names)
        self.assertEqual(out, exp)

    def test_bad_combine(self) -> None:
        names = ("Gyro Bias 21", "Gyro Bias 22", "Gyro Bias 24")
        exp = "Gyro Bias 21,22,24"
        out = plot.minimize_names(names)
        self.assertEqual(out, exp)

    def test_mixed(self) -> None:
        names = ("Gyro Bias 1", "Gyro Bias 2", "Gyro Bias 3", "Gyro Drift 1", "Gyro Drift 5")
        exp = "Gyro Bias 1,Bias 2,Bias 3,Drift 1,Drift 5"
        out = plot.minimize_names(names)
        self.assertEqual(out, exp)

    def test_seperator(self) -> None:
        names = ("Gyro Bias 1", "Gyro Bias 2", "Gyro Bias 4", "Gyro Bias 5")
        exp = "Gyro Bias 1||2||4||5"
        out = plot.minimize_names(names, sep="||")
        self.assertEqual(out, exp)

    def test_no_matches(self) -> None:
        names = ("Bias 1", "Scale Factor 2", "Misalignment 3")
        exp = "Bias 1, Scale Factor 2, Misalignment 3"
        out = plot.minimize_names(names, sep=", ")
        self.assertEqual(out, exp)


# %% plotting.plot_quaternion
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_quaternion(unittest.TestCase):
    r"""
    Tests the plotting.plot_quaternion function with the following cases:
        Comparison
        Only one quaternion
        Total angle only
        Dates
        Overriding opts
    """

    def setUp(self) -> None:
        self.time = np.arange(20.0)
        self.quat1 = qrot(3, 0.01 * self.time)
        self.quat2 = qrot(3, 0.01 * self.time + 50e-6)
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def test_comparison(self) -> None:
        with patch("dstauffman.plotting.aerospace.logger") as mock_logger:
            figs, err = plot.plot_quaternion(  # type: ignore[call-overload]
                "Attitude", self.time, self.time, self.quat1, self.quat2, opts=self.opts, return_err=True
            )
        self.figs += figs
        self.assertEqual([plot.get_figure_title(fig) for fig in figs], ["Attitude"])
        np.testing.assert_allclose(np.abs(err["diff"]), [0.0, 0.0, 50e-6], atol=1e-12)
        np.testing.assert_allclose(err["mag"], 50e-6, rtol=1e-6)
        mock_logger.log.assert_any_call(LogLevel.L4, "Plotting %s plots ...", "Attitude")
        mock_logger.log.assert_called_with(LogLevel.L4, "... done.")

    def test_only_one(self) -> None:
        for args in ((self.time, None, self.quat1, None), (None, self.time, None, self.quat1)):
            with self.subTest(first=args[0] is not None):
                figs = plot.plot_quaternion("Attitude", *args, opts=self.opts, second_units=None)  # type: ignore[call-overload]
                self.figs += figs
                self.assertEqual(len(figs), 1)
                self.assertEqual(len(figs[0].axes), 1)
                np.testing.assert_array_equal(figs[0].axes[0].lines[2].get_ydata(), self.quat1[2, :])

    def test_magnitude(self) -> None:
        num_lines = []
        for plot_components in (True, False):
            self.opts.quat_comp = plot_components
            figs = plot.plot_quaternion("Attitude", self.time, self.time, self.quat1, self.quat2, opts=self.opts)  # type: ignore[call-overload]
            self.figs += figs
            num_lines.append(len(figs[0].axes[1].lines))
        self.assertGreater(num_lines[0], num_lines[1])

    def test_dates(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + self.time.astype("timedelta64[s]")
        self.opts.date_zero = dt.datetime(2026, 1, 1)
        self.opts.rms_xmin = 5.0
        # use an angle that is too big before the start of the RMS
        self.quat2[:, 0] = qrot(3, 1.0)
        for time in (self.time, dates):
            with self.subTest(dtype=time.dtype):
                figs, err = plot.plot_quaternion(  # type: ignore[call-overload]
                    "Attitude", time, time, self.quat1, self.quat2, opts=self.opts, return_err=True
                )
                self.figs += figs
                np.testing.assert_allclose(err["mag"], 50e-6, rtol=1e-6)

    def test_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            kwargs = {"save_plot": True, "save_path": pathlib.Path(folder)}
            self.figs += plot.plot_quaternion("Attitude", self.time, None, self.quat1, None, opts=self.opts, **kwargs)  # type: ignore[call-overload]
            self.assertEqual([x.name for x in pathlib.Path(folder).iterdir()], ["Attitude.png"])
        self.assertFalse(self.opts.save_plot)

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_attitude
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_attitude(unittest.TestCase):
    r"""
    Tests the plotting.plot_attitude function with the following cases:
        Single filter
        Comparison
        Multiple fields
        Dates
        No data
        Truth
    """

    class _KfAtt2(Kf):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.att2: NDArray[np.floating] | None = None

    def setUp(self) -> None:
        self.time = np.arange(20.0)
        self.kf1 = self._KfAtt2(name="KF1")
        self.kf1.time = self.time
        self.kf1.att = qrot(3, 0.01 * self.time)
        self.kf1.att2 = qrot(1, 0.02 * self.time)
        self.kf2 = Kf(name="KF2")
        self.kf2.time = self.time
        self.kf2.att = qrot(3, 0.01 * self.time + 50e-6)
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def _get_titles(self) -> list[str]:
        return [plot.get_figure_title(fig) for fig in self.figs]

    def test_single(self) -> None:
        self.figs += plot.plot_attitude(self.kf1, opts=self.opts, second_units=None)  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), ["Attitude Quaternion"])
        self.assertEqual(len(self.figs[0].axes), 1)
        self.assertIn("KF1", str(self.figs[0].axes[0].lines[0].get_label()))

    def test_comparison(self) -> None:
        figs, err = plot.plot_attitude(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        self.assertEqual(len(figs), 1)
        np.testing.assert_allclose(err["att"]["mag"], 50e-6, rtol=1e-6)

    def test_fields(self) -> None:
        fields = {"att": "Body Attitude", "att2": "Sensor Attitude"}
        figs, err = plot.plot_attitude(self.kf1, opts=self.opts, fields=fields, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        self.assertEqual(self._get_titles(), ["Body Attitude", "Sensor Attitude"])
        self.assertEqual(list(err), ["att", "att2"])

    def test_dates(self) -> None:
        dates = np.datetime64("2026-01-01", "ns") + self.time.astype("timedelta64[s]")
        self.kf1.time = dates
        self.kf2.time = dates
        self.opts.date_zero = dt.datetime(2026, 1, 1)
        self.opts.rms_xmin = 5.0
        # use an angle that is too big before the start of the RMS
        self.kf2.att[:, 0] = qrot(3, 1.0)  # type: ignore[index]
        figs, err = plot.plot_attitude(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        np.testing.assert_allclose(err["att"]["mag"], 50e-6, rtol=1e-6)

    def test_no_data(self) -> None:
        self.assertEqual(plot.plot_attitude(opts=self.opts), [])  # type: ignore[call-overload]

    def test_truth(self) -> None:
        with self.assertRaises(NotImplementedError):
            plot.plot_attitude(self.kf1, truth=self.kf2, opts=self.opts)  # type: ignore[call-overload]

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_los
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_los(unittest.TestCase):
    r"""
    Tests the plotting.plot_los function with the following cases:
        Single input
        Only in second input
        Comparison
        Second input without the field
        No field in either input
    """

    class _KfLos(Kf):
        def __init__(self, name: str, offset: float = 0.0) -> None:
            super().__init__(name=name)
            time = np.arange(11.0)
            self.time = time
            self.los = qrot(3, 0.01 * time + offset)

    def setUp(self) -> None:
        self.kf1 = self._KfLos("KF1")
        self.kf2 = self._KfLos("KF2", offset=50e-6)
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def test_single(self) -> None:
        self.figs += plot.plot_los(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(len(self.figs), 1)

    def test_only_second(self) -> None:
        self.figs += plot.plot_los(kf2=self.kf2, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(len(self.figs), 1)

    def test_comparison(self) -> None:
        figs, err = plot.plot_los(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        np.testing.assert_allclose(err["los"]["mag"], 50e-6, rtol=1e-6)

    def test_missing_in_second(self) -> None:
        kf2 = Kf(name="KF2")
        kf2.time = np.arange(11.0)
        self.figs += plot.plot_los(self.kf1, kf2, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(len(self.figs), 1)

    def test_missing_in_both(self) -> None:
        with self.assertRaises(ValueError) as context:
            plot.plot_los(Kf(), opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(str(context.exception), 'Neither input has a "los" field.')

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_position
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_position(unittest.TestCase):
    r"""
    Tests the plotting.plot_position function with the following cases:
        Single filter
        Comparison
        Position and velocity together
        Given units
        Dates
        No data
        Truth
    """

    def setUp(self) -> None:
        self.kf1 = _get_kf("KF1", np.arange(3))
        self.kf2 = _get_kf("KF2", np.arange(3))
        self.kf2.pos = self.kf1.pos + np.array([[3.0], [0.0], [-4.0]])
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def test_single(self) -> None:
        self.figs += plot.plot_position(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(_get_ylabels(self.figs), [["Position [m]", "Position [km]"]])
        np.testing.assert_array_equal(self.figs[0].axes[0].lines[0].get_ydata(), self.kf1.pos[0, :])  # type: ignore[index]

    def test_comparison(self) -> None:
        figs, err = plot.plot_position(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        self.assertEqual(len(figs), 1)
        np.testing.assert_allclose(err["pos"]["diff"], [3.0, 0.0, 4.0], atol=1e-12)

    def test_units_by_field(self) -> None:
        for fields in ({"pos": "Position", "vel": "Velocity"}, {"vel": "Velocity", "pos": "Position"}):
            with self.subTest(fields=fields):
                figs = plot.plot_position(self.kf1, opts=self.opts, fields=fields)  # type: ignore[call-overload]
                self.figs += figs
                exp = {"pos": ["Position [m]", "Position [km]"], "vel": ["Velocity [m/s]", "Velocity [km/s]"]}
                self.assertEqual(_get_ylabels(figs), [exp[field] for field in fields])

    def test_given_units(self) -> None:
        self.figs += plot.plot_position(self.kf1, opts=self.opts, units="ft", second_units=None)  # type: ignore[call-overload]
        self.assertEqual(_get_ylabels(self.figs), [["Position [ft]"]])

    def test_dates(self) -> None:
        self.kf1.time = np.datetime64("2026-01-01", "ns") + 10**9 * np.arange(20).astype("timedelta64[ns]")
        self.opts.date_zero = dt.datetime(2026, 1, 1)
        self.opts.rms_xmin = 5.0
        self.figs += plot.plot_position(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(len(self.figs), 1)
        # the original options are not modified
        self.assertEqual(self.opts.rms_xmin, 5.0)

    def test_no_data(self) -> None:
        self.assertEqual(plot.plot_position(opts=self.opts), [])  # type: ignore[call-overload]

    def test_truth(self) -> None:
        with self.assertRaises(NotImplementedError):
            plot.plot_position(self.kf1, truth=self.kf2, opts=self.opts)  # type: ignore[call-overload]

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_velocity
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_velocity(unittest.TestCase):
    r"""
    Tests the plotting.plot_velocity function with the following cases:
        Single filter
        Comparison
        Truth
    """

    def setUp(self) -> None:
        self.kf1 = _get_kf("KF1", np.arange(3))
        self.kf2 = _get_kf("KF2", np.arange(3))
        assert self.kf1.vel is not None
        self.kf2.vel = self.kf1.vel + 0.5
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def test_single(self) -> None:
        self.figs += plot.plot_velocity(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(_get_ylabels(self.figs), [["Velocity [m/s]", "Velocity [km/s]"]])
        np.testing.assert_array_equal(self.figs[0].axes[0].lines[0].get_ydata(), self.kf1.vel[0, :])  # type: ignore[index]

    def test_comparison(self) -> None:
        figs, err = plot.plot_velocity(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        np.testing.assert_allclose(err["vel"]["diff"], [0.5, 0.5, 0.5])

    def test_truth(self) -> None:
        with self.assertRaises(NotImplementedError):
            plot.plot_velocity(self.kf1, truth=self.kf2, opts=self.opts)  # type: ignore[call-overload]

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_innovations
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_innovations(unittest.TestCase):
    r"""
    Tests the plotting.plot_innovations function with the following cases:
        Single filter
        Only in second filter
        Comparison
        Normalized field first
        Subset of points
        By status
        By number
        Channel names
        No data
    """

    class _KfQuad(KfInnov):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.quad: NDArray[np.int_] | None = None

    def setUp(self) -> None:
        self.kf1 = _get_innov("GPS")
        self.kf2 = _get_innov("GPS2")
        assert self.kf2.innov is not None
        self.kf2.innov += 0.25
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def test_single(self) -> None:
        self.figs += plot.plot_innovations(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        exp = [["GPS - Innovations [m]", "GPS - Innovations [µm]"], ["GPS - Normalized Innovations [σ]"]]  # noqa: RUF001
        self.assertEqual(_get_ylabels(self.figs), exp)

    def test_only_second(self) -> None:
        self.figs += plot.plot_innovations(kf2=self.kf2, opts=self.opts)  # type: ignore[call-overload]
        exp = [["GPS2 - Innovations [m]", "GPS2 - Innovations [µm]"], ["GPS2 - Normalized Innovations [σ]"]]  # noqa: RUF001
        self.assertEqual(_get_ylabels(self.figs), exp)

    def test_comparison(self) -> None:
        figs, err = plot.plot_innovations(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        self.assertEqual(len(figs), 2)
        np.testing.assert_allclose(err["innov"]["diff"], [0.25, 0.25])
        np.testing.assert_allclose(err["norm"]["diff"], [0.0, 0.0])

    def test_normalized_first(self) -> None:
        fields = {"norm": "Normalized Innovations", "innov": "Innovations"}
        self.figs += plot.plot_innovations(self.kf1, opts=self.opts, fields=fields, second_units=None)  # type: ignore[call-overload]
        exp = [["GPS - Normalized Innovations [σ]"], ["GPS - Innovations [m]"]]  # noqa: RUF001
        self.assertEqual(_get_ylabels(self.figs), exp)

    def test_subset(self) -> None:
        show = np.arange(20) >= 8
        for kwargs in ({"kf1": self.kf1, "show_one": show}, {"kf2": self.kf2, "show_two": show}):
            with self.subTest(names=list(kwargs)):
                figs = plot.plot_innovations(**kwargs, opts=self.opts)  # type: ignore[call-overload]
                self.figs += figs
                for fig in figs:
                    np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), np.arange(8.0, 20.0))

    def test_by_status(self) -> None:
        for kf in (self.kf1, self.kf2):
            kf.status = np.ones(20, dtype=int)
            kf.status[5:8] = 0
        cat_names = {0: "Rejected", 1: "Accepted"}
        self.figs += plot.plot_innovations(self.kf1, self.kf2, opts=self.opts, plot_by_status=True, cat_names=cat_names)  # type: ignore[call-overload]
        titles = [plot.get_figure_title(fig) for fig in self.figs]
        self.assertEqual(len(titles), 6)
        self.assertEqual(sum("Innovations by Category" in title for title in titles), 4)

    def test_by_number(self) -> None:
        kf = self._KfQuad(name="GPS", units="m", num_innovs=20, num_axes=2)
        kf.time, kf.innov = self.kf1.time, self.kf1.innov
        fields = {"innov": "Innovations"}
        for name in ("kf1", "kf2"):
            with self.subTest(name=name):
                # nothing extra without the numbers
                kf.quad = None
                figs = plot.plot_innovations(**{name: kf}, opts=self.opts, fields=fields, plot_by_number=True)  # type: ignore[call-overload]
                self.figs += figs
                self.assertEqual(len(figs), 1)
                kf.quad = np.arange(20) % 4
                figs = plot.plot_innovations(**{name: kf}, opts=self.opts, fields=fields, plot_by_number=True)  # type: ignore[call-overload]
                self.figs += figs
                self.assertEqual(sum("by Quad" in plot.get_figure_title(fig) for fig in figs), 1)

    def test_dates(self) -> None:
        # the limits can already be dates, even when the time units haven't been converted
        dates = np.datetime64("2026-01-01", "ns") + np.arange(20).astype("timedelta64[s]")
        self.kf1.time = self.kf2.time = dates
        self.kf2.innov[:, :5] += 100.0  # type: ignore[index]
        self.opts.date_zero = dt.datetime(2026, 1, 1)
        for limit in (5.0, dt.datetime(2026, 1, 1, 0, 0, 5), np.datetime64("2026-01-01T00:00:05", "ns")):
            with self.subTest(limit=limit):
                self.opts.rms_xmin = limit
                figs, err = plot.plot_innovations(self.kf1, self.kf2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
                self.figs += figs
                np.testing.assert_allclose(err["innov"]["diff"], [0.25, 0.25])

    def test_no_data(self) -> None:
        self.assertEqual(plot.plot_innovations(opts=self.opts), [])  # type: ignore[call-overload]

    def test_channel_names(self) -> None:
        default = ["Channel 1", "Channel 2"]
        cases: list[tuple[list[str] | None, list[str] | None, list[str]]] = [
            (["", ""], ["", ""], default),
            (None, None, default),
            (["X", ""], ["U", "V"], ["X", "Channel 2"]),
            (["", ""], ["U", "V"], ["U", "V"]),
        ]
        for chan1, chan2, exp in cases:
            with self.subTest(chan1=chan1, chan2=chan2):
                self.kf1.chan, self.kf2.chan = chan1, chan2
                with patch("dstauffman.plotting.aerospace.make_difference_plot", return_value=[]) as mocker:
                    plot.plot_innovations(self.kf1, self.kf2, opts=self.opts)  # type: ignore[call-overload]
                self.assertEqual(mocker.call_args.kwargs["elements"], exp)

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_innov_fplocs
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_innov_fplocs(unittest.TestCase):
    r"""
    Tests the plotting.plot_innov_fplocs function with the following cases:
        All points
        Mask
        Time bounds
        Mask and time bounds
        No data
    """

    def setUp(self) -> None:
        self.kf1 = _get_innov("Tracker")
        self.kf1.fploc = np.vstack((np.linspace(-1.0, 1.0, 20), np.linspace(0.0, 0.5, 20)))
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def _check(self, exp: NDArray[np.bool_], **kwargs: Any) -> None:
        with patch("dstauffman.plotting.aerospace.make_connected_sets", wraps=plot.make_connected_sets) as mocker:
            figs = plot.plot_innov_fplocs(self.kf1, opts=self.opts, **kwargs)
        self.figs += figs
        self.assertEqual(len(figs), 1)
        self.assertEqual(mocker.call_args.args[0], "Tracker - Focal Plane Sightings")
        np.testing.assert_array_equal(mocker.call_args.args[1], self.kf1.fploc[:, exp])  # type: ignore[index]
        np.testing.assert_array_equal(mocker.call_args.args[2], self.kf1.innov[:, exp])  # type: ignore[index]

    def test_nominal(self) -> None:
        self._check(np.ones(20, dtype=bool))

    def test_mask(self) -> None:
        mask = np.arange(20) % 2 == 0
        self._check(mask, mask=mask)

    def test_bounds(self) -> None:
        time = np.arange(20)
        self._check((time >= 3) & (time <= 9), t_bounds=(3.0, 9.0))

    def test_mask_and_bounds(self) -> None:
        time = np.arange(20)
        self._check((time >= 5) & (time <= 9), t_bounds=(3.0, 9.0), mask=time >= 5)

    def test_no_data(self) -> None:
        self.kf1.fploc = None
        self.assertEqual(plot.plot_innov_fplocs(self.kf1, opts=self.opts), [])
        self.assertEqual(plot.plot_innov_fplocs(None, opts=self.opts), [])

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_innov_hist
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_innov_hist(unittest.TestCase):
    r"""
    Tests the plotting.plot_innov_hist function with the following cases:
        Nominal
        Named channels
        Single axis
        Saving
        Without normalized innovations
        No data
    """

    def setUp(self) -> None:
        self.kf1 = _get_innov("GPS")
        self.bins = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def _get_titles(self) -> list[str]:
        return [plot.get_figure_title(fig) for fig in self.figs]

    def test_nominal(self) -> None:
        self.figs += plot.plot_innov_hist(self.kf1, self.bins, opts=self.opts)
        exp = [f"GPS - {x} Histogram - Channel {i}" for x in ("Innovations", "Normalized Innovations") for i in (1, 2)]
        self.assertEqual(self._get_titles(), exp)

    def test_named_channels(self) -> None:
        self.kf1.chan = ["East", "North"]
        self.figs += plot.plot_innov_hist(self.kf1, self.bins, opts=self.opts, fields={"innov": "Innovations"})
        self.assertEqual(self._get_titles(), ["GPS - Innovations Histogram - East", "GPS - Innovations Histogram - North"])

    def test_single_axis(self) -> None:
        self.kf1.innov = self.kf1.innov[:1, :]  # type: ignore[index]
        self.figs += plot.plot_innov_hist(self.kf1, self.bins, opts=self.opts, fields={"innov": "Innovations"})
        self.assertEqual(self._get_titles(), ["GPS - Innovations Histogram"])

    def test_saving(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.opts.save_plot = True
            self.opts.save_path = pathlib.Path(folder)
            self.figs += plot.plot_innov_hist(self.kf1, self.bins, opts=self.opts, fields={"innov": "Innovations"})
            self.assertEqual(len(self.figs), 2)
            self.assertEqual(len(list(pathlib.Path(folder).glob("*.png"))), 2)

    def test_no_norm(self) -> None:
        self.kf1.norm = None
        self.figs += plot.plot_innov_hist(self.kf1, self.bins, opts=self.opts)
        self.assertEqual(len(self.figs), 2)

    def test_no_data(self) -> None:
        self.assertEqual(plot.plot_innov_hist(KfInnov(), self.bins, opts=self.opts), [])

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_covariance
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_covariance(unittest.TestCase):
    r"""
    Tests the plotting.plot_covariance function with the following cases:
        Single filter
        Groups with different units
        Filters with different states
        Groups with states that are out of order or not in either filter
        States that skip a number
        Names for the active states or every state
        Blank names
        Saving with blank names
        No active states given
        No data
    """

    def setUp(self) -> None:
        self.kf1 = _get_kf("KF1", np.array([0, 1, 2]))
        self.kf2 = _get_kf("KF2", np.array([0, 1, 3]))
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def _get_titles(self) -> list[str]:
        return [plot.get_figure_title(fig) for fig in self.figs]

    def test_single(self) -> None:
        self.figs += plot.plot_covariance(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(len(self.figs), 3)
        for ix, fig in enumerate(self.figs):
            np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), self.kf1.covar[ix, :])  # type: ignore[index]

    def test_groups(self) -> None:
        units = {"units": ["rad", "m"], "second_units": ["micro", "milli"]}
        self.figs += plot.plot_covariance(self.kf1, opts=self.opts, groups=[(0, 1), (2,)], **units)  # type: ignore[call-overload]
        exp = [["Covariance [rad]", "Covariance [µrad]"], ["Covariance [m]", "Covariance [mm]"]]
        self.assertEqual(_get_ylabels(self.figs), exp)

    def test_different_states(self) -> None:
        groups = [(0, 1), (2, 3)]
        figs, err = plot.plot_covariance(self.kf1, self.kf2, opts=self.opts, groups=groups, return_err=True)  # type: ignore[call-overload]
        self.figs += figs
        self.assertEqual(len(figs), 2)
        np.testing.assert_allclose(err["covar"]["Group 1"]["diff"], [0.0, 0.0])
        # state 2 is only in the first filter, and state 3 is only in the second
        np.testing.assert_allclose(err["covar"]["Group 2"]["one"], [3.0, np.nan])
        np.testing.assert_allclose(err["covar"]["Group 2"]["two"], [np.nan, 4.0])

    def test_group_order(self) -> None:
        kf1 = _get_kf("KF1", np.array([0, 2]))
        kf2 = _get_kf("KF2", np.array([2, 3]))
        # state 1 is not in either filter, so it doesn't have a row, and the rows are always in order
        for group in ((0, 1, 2, 3), (3, 2, 1, 0)):
            with self.subTest(group=group):
                figs, err = plot.plot_covariance(kf1, kf2, opts=self.opts, groups=[group], return_err=True)  # type: ignore[call-overload]
                self.figs += figs
                np.testing.assert_allclose(err["covar"]["Group 1"]["one"], [1.0, 3.0, np.nan])
                np.testing.assert_allclose(err["covar"]["Group 1"]["two"], [np.nan, 3.0, 4.0])

    def test_skipped_state(self) -> None:
        self.kf2.chan = ["a", "b", "d"]
        self.figs += plot.plot_covariance(self.kf2, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), [f"Covariance for State {name}" for name in ("a", "b", "d")])

    def test_names_for_every_state(self) -> None:
        self.kf2.chan = ["a", "b", "c", "d"]
        self.figs += plot.plot_covariance(self.kf2, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), [f"Covariance for State {name}" for name in ("a", "b", "d")])

    def test_names_from_both(self) -> None:
        self.kf1.chan = ["a", "b", "c"]
        self.kf2.chan = ["not", "used", "d"]
        self.figs += plot.plot_covariance(self.kf1, self.kf2, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), [f"Covariance for State {name}" for name in ("a", "b", "c", "d")])

    def test_blank_names(self) -> None:
        # a blank name uses the one from the other filter, and then the state number
        self.kf1.chan = ["a", "", ""]
        self.kf2.chan = ["", "b", ""]
        self.figs += plot.plot_covariance(self.kf1, self.kf2, opts=self.opts, groups=[(0, 1), 2, 3])  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), [f"Covariance for State {name}" for name in ("a,b", "Channel 2", "Channel 3")])

    def test_saving_blank_names(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            kwargs = {"save_plot": True, "save_path": pathlib.Path(folder)}
            self.figs += plot.plot_covariance(self.kf2, opts=self.opts, **kwargs)  # type: ignore[call-overload]
            files = {file.name for file in pathlib.Path(folder).iterdir()}
        # each state needs its own file
        self.assertEqual(files, {f"Covariance for State Channel {i}.png" for i in (0, 1, 3)})

    def test_no_active(self) -> None:
        self.kf1.active = None
        self.kf1.chan = None
        self.figs += plot.plot_covariance(self.kf1, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), [f"Covariance for State Channel {i}" for i in range(3)])

    def test_no_data(self) -> None:
        self.assertEqual(plot.plot_covariance(opts=self.opts), [])  # type: ignore[call-overload]

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_states
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_states(unittest.TestCase):
    r"""
    Tests the plotting.plot_states function with the following cases:
        Single Kf structure
        Comparison
        Comparison with mismatched states
        Error output
    """

    def setUp(self) -> None:
        # every state is its own figure unless they are grouped, so only use as many as necessary
        self.gnd1 = Kf(name="GARSE", num_points=30, num_states=4, active_states=np.arange(4))
        self.gnd2 = Kf(name="GBARS", num_points=60, num_states=3, active_states=np.array([0, 1, 3]))
        self.gnd1.chan = [f"Name {i}" for i in self.gnd1.active]  # type: ignore[union-attr]
        self.gnd2.chan = [f"Name {i}" for i in self.gnd2.active]  # type: ignore[union-attr]
        self.gnd1.time[:] = np.arange(30.0)  # type: ignore[index]
        self.gnd2.time[:] = np.arange(60.0) - 10.0  # type: ignore[index]
        self.gnd1.state.fill(1.0)  # type: ignore[union-attr]
        self.gnd2.state.fill(0.99)  # type: ignore[union-attr]
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.figs: list[Figure] = []

    def _get_titles(self) -> list[str]:
        return [plot.get_figure_title(fig) for fig in self.figs]

    def test_skipped_state(self) -> None:
        self.figs += plot.plot_states(self.gnd2, opts=self.opts)  # type: ignore[call-overload]
        self.assertEqual(self._get_titles(), [f"State Estimates for State Name {i}" for i in (0, 1, 3)])

    def test_single(self) -> None:
        # the names are blank by default, and then the state numbers are used instead
        self.gnd1.chan = [""] * 4
        with patch("dstauffman.plotting.aerospace.logger") as mock_logger:
            self.figs += plot.plot_states(self.gnd1, opts=self.opts)  # type: ignore[call-overload]
        mock_logger.log.assert_any_call(LogLevel.L4, "Plotting %s plots ...", "State Estimates")
        mock_logger.log.assert_called_with(LogLevel.L4, "... done.")
        self.assertEqual(self._get_titles(), [f"State Estimates for State Channel {i}" for i in range(4)])

    def test_comp(self) -> None:
        with patch("dstauffman.plotting.aerospace.logger") as mock_logger:
            self.figs += plot.plot_states(self.gnd1, self.gnd2, opts=self.opts)  # type: ignore[call-overload]
        mock_logger.log.assert_any_call(LogLevel.L4, "Plotting %s plots ...", "State Estimates")
        mock_logger.log.assert_called_with(LogLevel.L4, "... done.")
        self.assertEqual(self._get_titles(), [f"State Estimates for State Name {i}" for i in range(4)])

    def test_errs(self) -> None:
        with patch("dstauffman.plotting.aerospace.logger") as mock_logger:
            figs, err = plot.plot_states(self.gnd1, self.gnd2, opts=self.opts, return_err=True)  # type: ignore[call-overload]
        mock_logger.log.assert_any_call(LogLevel.L4, "Plotting %s plots ...", "State Estimates")
        mock_logger.log.assert_called_with(LogLevel.L4, "... done.")
        self.figs += figs
        self.assertEqual(self._get_titles(), [f"State Estimates for State Name {i}" for i in range(4)])
        self.assertEqual(err.keys(), {"state"})
        np.testing.assert_allclose(err["state"]["Group 1"]["diff"], 0.01)
        # state 2 is only in the first filter
        np.testing.assert_allclose(err["state"]["Group 3"]["one"], 1.0)
        np.testing.assert_array_equal(err["state"]["Group 3"]["two"], np.nan)

    def test_groups(self) -> None:
        groups: list[tuple[int, ...]] = [(0, 1), (2, 3)]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice")
            with patch("dstauffman.plotting.aerospace.logger") as mock_logger:
                self.figs += plot.plot_states(self.gnd1, self.gnd2, groups=groups, opts=self.opts)  # type: ignore[call-overload]
        mock_logger.log.assert_any_call(LogLevel.L4, "Plotting %s plots ...", "State Estimates")
        mock_logger.log.assert_called_with(LogLevel.L4, "... done.")
        self.assertEqual(self._get_titles(), [f"State Estimates for State Name {x}" for x in ("0,1", "2,3")])

    def test_groups2(self) -> None:
        groups: list[tuple[int, ...]] = [(0, 1), (2, 3, 6, 9, 12)]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice")
            with patch("dstauffman.plotting.aerospace.logger") as mock_logger:
                self.figs += plot.plot_states(self.gnd1, self.gnd2, groups=groups, opts=self.opts)  # type: ignore[call-overload]
        mock_logger.log.assert_any_call(LogLevel.L4, "Plotting %s plots ...", "State Estimates")
        mock_logger.log.assert_called_with(LogLevel.L4, "... done.")
        self.assertEqual(self._get_titles(), [f"State Estimates for State Name {x}" for x in ("0,1", "2,3")])

    def tearDown(self) -> None:
        for fig in self.figs:
            plt.close(fig)


# %% plotting.plot_tci
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_tci(unittest.TestCase):
    r"""
    Tests the plotting.plot_tci function with the following cases:
        Nominal
        Solar cycles
        Missing data
        Skipping the setup
    """

    def setUp(self) -> None:
        self.time = np.arange("2000-01", "2010-01", dtype="datetime64[M]").astype("datetime64[ns]")
        self.data = np.linspace(1e11, 5e11, self.time.size)
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.fig: Figure | None = None

    def _get_quintiles(self) -> list[float]:
        assert self.fig is not None
        # the first line is the data, and then there is one for each quintile
        return [line.get_ydata()[0] for line in self.fig.axes[0].lines[1:]]  # type: ignore[index, misc]

    def test_nominal(self) -> None:
        self.fig = plot.plot_tci(self.time, self.data, opts=self.opts)
        self.assertEqual(plot.get_figure_title(self.fig), "Thermosphere Climate Index")
        np.testing.assert_allclose(self._get_quintiles(), [1.8e11, 2.6e11, 3.4e11, 4.2e11, 5e11])
        names = [text.get_text() for text in self.fig.axes[0].texts]
        self.assertEqual(names, ["Cold", "Cool", "Neutral", "Warm", "Hot"])
        # the second axis is in the units normally used for the index
        self.assertEqual(self.fig.axes[1].get_ylabel(), "Power [10^11 W]")
        np.testing.assert_allclose(self.fig.axes[1].get_ylim(), (0.0, 6.0))

    def test_solar_cycles(self) -> None:
        cycles = np.array(["2001-01-01", "2006-01-01"], dtype="datetime64[ns]")
        for solar_cycles in (cycles, date2num(cycles)):
            with self.subTest(dtype=solar_cycles.dtype):
                fig = plot.plot_tci(
                    self.time, self.data, solar_cycles=solar_cycles, solar_labels=["SC 23", "SC 24"], opts=self.opts
                )
                num_patches = len(fig.axes[0].patches)
                names = [text.get_text() for text in fig.axes[0].texts]
                plt.close(fig)
                self.assertEqual(num_patches, 2)
                self.assertEqual(names[:2], ["SC 23", "SC 24"])

    def test_missing_data(self) -> None:
        self.data = np.insert(self.data[1:], 60, np.nan)
        exp = np.nanpercentile(self.data, [20, 40, 60, 80, 100])
        self.fig = plot.plot_tci(self.time, self.data, opts=self.opts)
        np.testing.assert_allclose(self._get_quintiles(), exp)

    def test_skip_setup(self) -> None:
        with patch("dstauffman.plotting.aerospace.setup_plots") as mocker:
            self.fig = plot.plot_tci(self.time, self.data, opts=self.opts, skip_setup_plots=True)
        mocker.assert_not_called()

    def tearDown(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)


# %% plotting.plot_kp
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_kp(unittest.TestCase):
    r"""
    Tests the plotting.plot_kp function with the following cases:
        Nominal
        Storm level colors
        Missing data
        Skip setup
    """

    def setUp(self) -> None:
        self.time = np.datetime64("2026-12-30T00:00:00", "ns") + np.arange(6) * np.timedelta64(3, "h")
        self.data = np.array([1.0, 2.333, 4.667, 3.0, 0.0, 6.0])
        self.opts = plot.Opts()
        self.opts.show_plot = False
        self.fig: Figure | None = None

    def _get_bars(self) -> list[Any]:
        assert self.fig is not None
        return list(self.fig.axes[0].patches)

    def test_nominal(self) -> None:
        self.fig = plot.plot_kp(self.time, self.data, opts=self.opts)
        bars = self._get_bars()
        np.testing.assert_allclose([bar.get_x() for bar in bars], date2num(self.time))
        np.testing.assert_array_equal([bar.get_height() for bar in bars], self.data)
        # bars are not quite three hours wide
        np.testing.assert_allclose([bar.get_width() for bar in bars], 0.12)
        ax = self.fig.axes[0]
        self.assertEqual(ax.get_title(), "Estimated Planetary K index (3 hour data)")
        self.assertEqual(ax.get_ylabel(), "Kp index")
        self.assertEqual(ax.get_ylim(), (0.0, 9.0))

    def test_colors(self) -> None:
        # each NOAA storm level starts at the whole number, from G1 at 5 to G5 at 9
        colors = ("xkcd:easter green", "xkcd:dandelion", "xkcd:tangerine", "xkcd:orange", "xkcd:bright red", "xkcd:red")
        cases = {0.0: 0, 4.667: 0, 5.0: 1, 5.667: 1, 6.0: 2, 6.667: 2, 7.0: 3, 8.0: 4, 8.667: 4, 9.0: 5}
        time = self.time[0] + np.arange(len(cases)) * np.timedelta64(3, "h")
        self.fig = plot.plot_kp(time, np.array(list(cases)), opts=self.opts)
        for bar, (value, level) in zip(self._get_bars(), cases.items(), strict=True):
            with self.subTest(value=value):
                self.assertEqual(bar.get_facecolor(), to_rgba(colors[level]))

    def test_missing_data(self) -> None:
        self.data[[0, 3, 5]] = np.nan
        self.fig = plot.plot_kp(self.time, self.data)
        np.testing.assert_allclose([bar.get_x() for bar in self._get_bars()], date2num(self.time[[1, 2, 4]]))

    def test_skip_setup(self) -> None:
        with patch("dstauffman.plotting.aerospace.setup_plots") as mocker:
            self.fig = plot.plot_kp(self.time, self.data, skip_setup_plots=True)
        mocker.assert_not_called()

    def tearDown(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)


# %% Unit test execution
if __name__ == "__main__":
    if HAVE_MPL:
        plt.ioff()
    unittest.main(exit=False)
