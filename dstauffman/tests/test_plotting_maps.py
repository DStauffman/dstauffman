r"""
Test file for the `maps` module of the "dstauffman.plotting" library.

Notes
-----
#.  Written by David C. Stauffer in December 2024.

"""

# %% Imports
from __future__ import annotations

import json
import pathlib
import tempfile
from typing import Any, TYPE_CHECKING
import unittest
from unittest.mock import patch

from dstauffman import DEG2RAD, HAVE_MPL, HAVE_NUMPY, M2FT, RAD2DEG
from dstauffman.aerospace import EARTH, geod2ecf
import dstauffman.plotting as plot

if HAVE_MPL:
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Circle, Polygon
    from matplotlib.quiver import Quiver
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Path3DCollection, Poly3DCollection  # type: ignore[import-untyped]
if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    _N = NDArray[np.floating]


# %% Local functions
def _get_box_data() -> dict[str, _N]:
    r"""Gets two simple pieces of land in degrees, where the second is in two parts."""
    nan = np.nan
    return {
        "Box": np.array([[nan, 0.0, 0.0, 10.0, 10.0, 0.0], [nan, 0.0, 20.0, 20.0, 0.0, 0.0]]),
        "Isles": np.array(
            [
                [nan, 40.0, 40.0, 50.0, 40.0, nan, -30.0, -30.0, -20.0, -30.0],
                [nan, 60.0, 70.0, 70.0, 60.0, nan, 5.0, 9.0, 9.0, 5.0],
            ]
        ),
    }


def _get_texts(ax: Axes) -> dict[str, Any]:
    r"""Gets all the text labels by name."""
    return {text.get_text(): text for text in ax.texts}


def _get_land(ax: Axes) -> list[Any]:
    r"""Gets the 3D land polygons, which unlike the globe have some transparency."""
    return [this for this in ax.collections if isinstance(this, Poly3DCollection) and this.get_alpha() is not None]


def _get_points(collection: Any) -> _N:
    r"""Gets the 3D points from a scatter plot."""
    return np.column_stack([np.ma.getdata(this) for this in collection._offsets3d])


# %% plotting.get_map_data
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_plotting_get_map_data(unittest.TestCase):
    r"""
    Tests the plotting.get_map_data function with the following cases:
        Nominal
        Locations
        Polygons with holes and multiple pieces
        Bad source
    """

    def test_nominal(self) -> None:
        map_data, map_labels, map_colors = plot.get_map_data()
        exp = ["Afghanistan", "Albania", "Algeria", "Angola", "Antarctica"]
        self.assertEqual(sorted(map_data.keys())[:5], exp)
        self.assertEqual(len(map_data), 177)
        self.assertEqual(map_data.keys(), map_labels.keys())
        self.assertEqual(map_data.keys(), map_colors.keys())
        self.assertEqual(set(map_colors.values()), set(range(1, 10)))

    def test_locations(self) -> None:
        # borders are latitude then longitude, but labels are longitude then latitude
        map_data, map_labels, _ = plot.get_map_data()
        lat, lon = map_data["Japan"]
        self.assertTrue(30.0 < np.nanmin(lat) < np.nanmax(lat) < 46.0)
        self.assertTrue(129.0 < np.nanmin(lon) < np.nanmax(lon) < 146.0)
        label_lon, label_lat = map_labels["Japan"]
        self.assertTrue(np.nanmin(lon) < label_lon < np.nanmax(lon))
        self.assertTrue(np.nanmin(lat) < label_lat < np.nanmax(lat))

    def test_holes(self) -> None:
        # Arrange
        outer = [[0, 0], [9, 0], [9, 9], [0, 0]]
        inner = [[2, 1], [3, 1], [3, 2], [2, 1], [2, 1]]
        island = [[20, 30], [21, 30], [21, 31], [20, 30]]
        geometries = {
            "Hole": {"type": "Polygon", "coordinates": [outer, inner]},
            "Both": {"type": "MultiPolygon", "coordinates": [[outer, inner], [island]]},
        }
        features = [
            {"properties": {"name_en": name, "label_x": 1.0, "label_y": 2.0, "mapcolor9": 3}, "geometry": geometry}
            for name, geometry in geometries.items()
        ]
        with tempfile.TemporaryDirectory() as folder:
            pathlib.Path(folder).joinpath("earth_50m.geo.json").write_text(json.dumps({"features": features}), encoding="utf-8")
            # Act
            with patch("dstauffman.plotting.maps.get_data_dir", return_value=pathlib.Path(folder)):
                map_data, map_labels, map_colors = plot.get_map_data("50m")
        # Assert
        nan2 = [[np.nan, np.nan]]
        np.testing.assert_array_equal(map_data["Hole"][::-1].T, np.vstack([nan2, outer, nan2, inner]))
        np.testing.assert_array_equal(map_data["Both"][::-1].T, np.vstack([nan2, outer, nan2, inner, nan2, island]))
        self.assertEqual(map_labels["Both"], (1.0, 2.0))
        self.assertEqual(map_colors["Both"], 3)

    def test_bad_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown data source: 10m"):
            plot.get_map_data("10m")


# %% plotting.plot_map
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_map(unittest.TestCase):
    r"""
    Tests the plotting.plot_map function with the following cases:
        Nominal
        Radians
        Land colors
        Custom colors
        Custom data without colors
        Ground track in all units
        Color by
        Direction arrows
        Arrows across the edge of the map
        Longitudes outside of +/- 180 degrees
        Events
        Labels
        Extra plotter
        Options
        Bad inputs
    """

    def setUp(self) -> None:
        self.map_data = _get_box_data()
        self.lat = np.array([-0.5, 0.0, 0.5, 0.25])
        self.lon = np.array([-1.0, 0.0, 1.0, 2.0])
        self.opts = plot.Opts()
        self.opts.show_plot = False

    def _plot(self, *args: Any, **kwargs: Any) -> Any:
        r"""Makes the plot and returns the main axes."""
        self.fig: Figure = plot.plot_map(*args, opts=self.opts, **kwargs)
        return self.fig.axes[0]

    def _get_faces(self, ax: Axes) -> list[Any]:
        return [this.get_facecolor() for this in ax.patches]

    def test_nominal(self) -> None:
        # simple Earth plot
        ax = self._plot()
        self.assertEqual(len(ax.patches), 177)
        self.assertEqual(ax.get_title(), "Ground Track")
        self.assertEqual(ax.get_xlabel(), "Longitude [deg]")
        self.assertEqual(ax.get_ylabel(), "Latitude [deg]")
        self.assertEqual(ax.get_xlim(), (-180.0, 180.0))
        self.assertEqual(ax.get_ylim(), (-90.0, 90.0))

    def test_radians(self) -> None:
        map_data, _, _ = plot.get_map_data()
        ax = self._plot(units="rad")
        self.assertEqual(ax.get_xlabel(), "Longitude [rad]")
        self.assertEqual(ax.get_xlim(), (-np.pi, np.pi))
        self.assertEqual(ax.get_ylim(), (-np.pi / 2, np.pi / 2))
        land = ax.patches[0]
        assert isinstance(land, Polygon)
        exp = DEG2RAD * next(iter(map_data.values()))[::-1].T
        np.testing.assert_allclose(land.get_xy()[: len(exp)], exp)

    def test_land_colors(self) -> None:
        for land_colors, face, edge, back in (
            ("same", "xkcd:light green", "xkcd:green", "xkcd:pale blue"),
            ("none", "xkcd:white", "C0", "xkcd:white"),
        ):
            with self.subTest(land_colors=land_colors):
                ax = self._plot(self.map_data, land_colors=land_colors)
                self.assertEqual(self._get_faces(ax), [to_rgba(face), to_rgba(face)])
                self.assertEqual(ax.patches[0].get_edgecolor(), to_rgba(edge))
                self.assertEqual(ax.get_facecolor(), to_rgba(back))
                plot.close_all(self.fig)

    def test_multi(self) -> None:
        # neighbors should be different colors
        map_data, _, map_colors = plot.get_map_data()
        ax = self._plot(land_colors="multi")
        faces = dict(zip(map_data, self._get_faces(ax)))
        self.assertEqual(len(set(faces.values())), 9)
        self.assertNotEqual(map_colors["France"], map_colors["Germany"])
        self.assertNotEqual(faces["France"], faces["Germany"])

    def test_custom_colors(self) -> None:
        ax = self._plot(
            self.map_data,
            land_colors="multi",
            map_colors={"Box": "xkcd:red", "Isles": 3},
            land_colormap="tab10",
            background="xkcd:cyan",
            border="xkcd:yellow",
        )
        np.testing.assert_allclose(self._get_faces(ax), [to_rgba("xkcd:red"), to_rgba("tab:red")])
        self.assertEqual(ax.patches[1].get_edgecolor(), to_rgba("xkcd:yellow"))
        self.assertEqual(ax.get_facecolor(), to_rgba("xkcd:cyan"))

    def test_custom_data_without_colors(self) -> None:
        # known names use their normal color, and any others are numbered
        self.map_data["Japan"] = self.map_data["Box"] + 50.0
        _, _, map_colors = plot.get_map_data()
        ax = self._plot(self.map_data, land_colors="multi", land_colormap="tab10")
        exp = [to_rgba("C0"), to_rgba("C1"), to_rgba(f"C{map_colors['Japan']}")]
        np.testing.assert_allclose(self._get_faces(ax), exp)

    def test_track_units(self) -> None:
        for units in ("deg", "rad"):
            for latlon_units in ("deg", "rad"):
                with self.subTest(units=units, latlon_units=latlon_units):
                    scale = 1.0 if latlon_units == "rad" else RAD2DEG
                    ax = self._plot(
                        {}, scale * self.lat, scale * self.lon, units=units, latlon_units=latlon_units, latlon_size=20
                    )
                    exp = (1.0 if units == "rad" else RAD2DEG) * np.column_stack([self.lon, self.lat])
                    np.testing.assert_allclose(ax.collections[0].get_offsets(), exp, atol=1e-14)
                    np.testing.assert_array_equal(ax.collections[0].get_sizes(), 20)
                    plot.close_all(self.fig)

    def test_color_by(self) -> None:
        ax = self._plot({}, self.lat, self.lon, color_by=("Altitude [km]", np.array([400.0, 410.0, np.nan, 420.0])))
        colors = ax.collections[0].get_facecolor()
        np.testing.assert_allclose(colors[[0, 3]], [to_rgba("yellow"), to_rgba("red")])
        self.assertEqual(len(self.fig.axes), 2)
        self.assertEqual(self.fig.axes[1].get_ylabel(), "Altitude [km]")
        self.assertEqual(self.fig.axes[1].get_xlim(), (400.0, 420.0))

    def test_cbar_colormap(self) -> None:
        ax = self._plot({}, self.lat, self.lon, color_by=("Alt", np.arange(4.0)), cbar_colormap="spring")
        np.testing.assert_allclose(ax.collections[0].get_facecolor()[0], to_rgba("magenta"))

    def test_arrows(self) -> None:
        for units, scale in (("deg", RAD2DEG), ("rad", 1.0)):
            with self.subTest(units=units):
                ax = self._plot({}, self.lat, self.lon, units=units, dir_skip=2)
                arrows: Any = ax.collections[1]
                self.assertIsInstance(arrows, Quiver)
                np.testing.assert_allclose(arrows.get_offsets(), scale * np.array([[-1.0, -0.5], [1.0, 0.5]]))
                np.testing.assert_allclose(arrows.U, [1 / np.hypot(1.0, 0.5), 1 / np.hypot(1.0, 0.25)])
                np.testing.assert_allclose(arrows.V, [0.5 / np.hypot(1.0, 0.5), -0.25 / np.hypot(1.0, 0.25)])
                # arrows are two degrees long
                self.assertAlmostEqual(1.0 / arrows.scale, 2.0 * DEG2RAD * scale)
                plot.close_all(self.fig)

    def test_arrows_across_edge(self) -> None:
        for latlon_units, scale in (("deg", 1.0), ("rad", DEG2RAD)):
            with self.subTest(latlon_units=latlon_units):
                lon = scale * np.array([178.0, -178.0, 178.0])
                ax = self._plot({}, np.zeros(3), lon, latlon_units=latlon_units, dir_skip=1)
                arrows: Any = ax.collections[1]
                self.assertIsInstance(arrows, Quiver)
                np.testing.assert_allclose(arrows.U, [1.0, -1.0])
                np.testing.assert_allclose(arrows.V, 0.0, atol=1e-14)
                plot.close_all(self.fig)

    def test_events(self) -> None:
        for units, scale in (("deg", RAD2DEG), ("rad", 1.0)):
            with self.subTest(units=units):
                ax = self._plot({}, units=units, xy_events=((1.0, 0.5), (-2.0, 0.25)), xy_annotations=("One", "Two"))
                circles = [this for this in ax.patches if isinstance(this, Circle)]
                np.testing.assert_allclose([this.center for this in circles], scale * np.array([[1.0, 0.5], [-2.0, 0.25]]))
                # circles are five degrees in radius
                np.testing.assert_allclose([this.radius for this in circles], 5.0 * DEG2RAD * scale)
                self.assertEqual(circles[0].get_edgecolor(), to_rgba("xkcd:green"))
                self.assertEqual(list(_get_texts(ax)), ["One", "Two"])
                np.testing.assert_allclose(_get_texts(ax)["Two"].xy, (-2.0 * scale, 0.25 * scale))
                plot.close_all(self.fig)

    def test_longitude_shift(self) -> None:
        lon = np.array([170.0, 180.0, 190.0, 200.0, np.nan, 350.0, 360.0, 370.0, 540.5, -180.0, -190.0])
        exp = np.array([170.0, 180.0, -170.0, -160.0, np.nan, -10.0, 0.0, 10.0, -179.5, -180.0, 170.0])
        orig = lon.copy()
        for latlon_units, scale in (("deg", 1.0), ("rad", DEG2RAD)):
            for units in ("deg", "rad"):
                with self.subTest(latlon_units=latlon_units, units=units):
                    ax = self._plot({}, np.zeros(11), scale * lon, latlon_units=latlon_units, units=units)
                    offsets = np.ma.filled(ax.collections[0].get_offsets(), np.nan)
                    np.testing.assert_allclose(offsets[:, 0], (1.0 if units == "deg" else DEG2RAD) * exp, atol=1e-12)
                    plot.close_all(self.fig)
        # the original data should not be modified
        np.testing.assert_array_equal(lon, orig)

    def test_longitude_shift_arrows(self) -> None:
        # arrows keep their direction and start at the shifted locations
        ax = self._plot({}, np.zeros(4), np.array([179.0, 181.0, 183.0, 185.0]), latlon_units="deg", dir_skip=1)
        arrows = ax.collections[1]
        np.testing.assert_allclose(arrows.get_offsets(), [[179.0, 0.0], [-179.0, 0.0], [-177.0, 0.0]])
        np.testing.assert_allclose(arrows.U, 1.0)

    def test_longitude_shift_events(self) -> None:
        ax = self._plot({}, latlon_units="deg", xy_events=[(270.0, 5.0), (180.0, 5.0)], xy_annotations=["One", "Two"])
        np.testing.assert_allclose([this.center for this in ax.patches], [[-90.0, 5.0], [180.0, 5.0]])
        np.testing.assert_allclose(_get_texts(ax)["One"].xy, (-90.0, 5.0))

    def test_event_colors(self) -> None:
        ax = self._plot({}, xy_events=[(1.0, 0.5), (-2.0, 0.25)], xy_colors=["xkcd:red", "xkcd:blue"])
        self.assertEqual([this.get_edgecolor() for this in ax.patches], [to_rgba("xkcd:red"), to_rgba("xkcd:blue")])
        self.assertEqual(len(ax.texts), 0)

    def test_labels(self) -> None:
        ax = self._plot(self.map_data, map_labels={"Box": (10.0, 5.0)})
        self.assertEqual(_get_texts(ax)["Box"].xy, (10.0, 5.0))

    def test_extra_plotter(self) -> None:
        def _extra_plotter(fig: Figure, ax: list[Axes]) -> None:  # noqa: ARG001
            ax[0].axhline(0, label="Equator")

        ax = self._plot({}, extra_plotter=_extra_plotter)
        self.assertEqual([this.get_label() for this in ax.lines], ["Equator"])

    def test_options(self) -> None:
        # keyword arguments override opts, without changing it
        with tempfile.TemporaryDirectory() as folder:
            self._plot({}, title="Test Map", save_plot=True, save_path=pathlib.Path(folder), classify="U")
            self.assertEqual([this.name for this in pathlib.Path(folder).iterdir()], ["Test Map.png"])
        self.assertFalse(self.opts.save_plot)
        self.assertEqual(self.opts.classify, plot.Opts().classify)

    def test_skip_setup(self) -> None:
        with patch("dstauffman.plotting.maps.setup_plots") as mock_setup:
            self._plot({}, skip_setup_plots=True)
            mock_setup.assert_not_called()
            plot.close_all(self.fig)
            self._plot({})
            mock_setup.assert_called_once()

    def test_bad_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unexpected value for land_colors: bad"):
            self._plot(self.map_data, land_colors="bad")
        with self.assertRaises(AssertionError):
            self._plot(self.map_data, units="bad")
        with self.assertRaises(AssertionError):
            self._plot(self.map_data, latlon_units="bad")

    def tearDown(self) -> None:
        plot.close_all()


# %% plotting.plot_map_3d
@unittest.skipIf(not HAVE_MPL, "Skipping due to missing matplotlib dependency.")
class Test_plotting_plot_map_3d(unittest.TestCase):
    r"""
    Tests the plotting.plot_map_3d function with the following cases:
        Nominal
        Globe in all Earth units
        Land in all Earth units
        Radians
        Land colors
        Custom colors
        Orbit in all Earth units
        Orbit without altitude
        Orbit in degrees
        Color by
        Direction arrows
        Events
        Labels
        Extra plotter
        Options
        Bad inputs
    """

    def setUp(self) -> None:
        self.map_data = _get_box_data()
        self.lat = np.array([-0.5, 0.0, 0.5, 0.25])
        self.lon = np.array([-1.0, 0.0, 1.0, 2.0])
        self.alt = np.array([4e5, 5e5, 6e5, 7e5])
        self.xyz = geod2ecf(self.lat, self.lon, self.alt).T
        self.earth_units = {"m": 1.0, "km": 1e-3, "ft": M2FT, "EU": 1.0 / EARTH["a"]}
        self.opts = plot.Opts()
        self.opts.show_plot = False

    def _plot(self, *args: Any, **kwargs: Any) -> Any:
        r"""Makes the plot and returns the main axes."""
        self.fig: Figure = plot.plot_map_3d(*args, opts=self.opts, **kwargs)
        return self.fig.axes[0]

    def _get_scatters(self, ax: Axes) -> list[Any]:
        return [this for this in ax.collections if isinstance(this, Path3DCollection)]

    def test_nominal(self) -> None:
        # simple Earth plot
        ax = self._plot()
        self.assertEqual(ax.get_title(), "Orbit")
        self.assertEqual(ax.get_xlabel(), "X [m]")
        self.assertEqual(ax.get_ylabel(), "Y [m]")
        self.assertEqual(ax.get_zlabel(), "Z [m]")
        self.assertGreater(len(_get_land(ax)), 177)
        # the whole Earth should fill the plot
        for low, high in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()):
            self.assertTrue(-1.3 * EARTH["a"] < low < -0.99 * EARTH["b"])
            self.assertTrue(0.99 * EARTH["b"] < high < 1.3 * EARTH["a"])

    def test_globe(self) -> None:
        for earth_units, scale in self.earth_units.items():
            with self.subTest(earth_units=earth_units):
                ax = self._plot({}, earth_units=earth_units)
                self.assertEqual(ax.get_zlabel(), f"Z [{earth_units}]")
                points = np.vstack([this._faces[0] for this in ax.collections]) / scale
                # should be the ellipsoid, and just below the land
                radius = (points[:, 0] ** 2 + points[:, 1] ** 2) / EARTH["a"] ** 2 + points[:, 2] ** 2 / EARTH["b"] ** 2
                np.testing.assert_allclose(np.sqrt(radius), 0.9999, rtol=1e-8)
                self.assertAlmostEqual(np.max(points[:, 2]) / EARTH["b"], 0.9999, 8)
                self.assertAlmostEqual(np.min(points[:, 2]) / EARTH["b"], -0.9999, 8)
                plot.close_all(self.fig)

    def test_land(self) -> None:
        for earth_units, scale in self.earth_units.items():
            with self.subTest(earth_units=earth_units):
                ax = self._plot(self.map_data, earth_units=earth_units)
                land = _get_land(ax)
                # one for the box and two for the isles
                self.assertEqual([len(this._faces[0]) for this in land], [5, 4, 4])
                exp = geod2ecf(DEG2RAD * self.map_data["Box"][0, 1:], DEG2RAD * self.map_data["Box"][1, 1:], np.zeros(5))
                np.testing.assert_allclose(land[0]._faces[0], scale * exp.T, rtol=1e-10, atol=1e-8)
                plot.close_all(self.fig)

    def test_radians(self) -> None:
        map_data = {name: DEG2RAD * data for name, data in self.map_data.items()}
        exp = _get_land(self._plot(self.map_data))
        land = _get_land(self._plot(map_data, units="rad"))
        for this_land, this_exp in zip(land, exp, strict=True):
            np.testing.assert_allclose(this_land._faces, this_exp._faces, atol=1e-6)

    def test_radians_default_data(self) -> None:
        exp = _get_land(self._plot(skip_setup_plots=True))
        land = _get_land(self._plot(units="rad", skip_setup_plots=True))
        self.assertEqual(len(land), len(exp))
        np.testing.assert_allclose(land[0]._faces, exp[0]._faces, atol=1e-6)

    def test_land_colors(self) -> None:
        for land_colors, face, back in (
            ("same", "xkcd:light green", "xkcd:pale blue"),
            ("none", "xkcd:white", "xkcd:white"),
        ):
            with self.subTest(land_colors=land_colors):
                ax = self._plot(self.map_data, land_colors=land_colors)
                np.testing.assert_allclose(_get_land(ax)[0]._facecolor3d, [to_rgba(face, alpha=0.9)])
                np.testing.assert_allclose(ax.collections[0]._facecolor3d, [to_rgba(back)])
                plot.close_all(self.fig)

    def test_custom_colors(self) -> None:
        ax = self._plot(
            self.map_data,
            land_colors="multi",
            map_colors={"Box": "xkcd:red", "Isles": 3},
            land_colormap="tab10",
            background="xkcd:cyan",
            border="xkcd:yellow",
        )
        exp = [to_rgba("xkcd:red", alpha=0.9), to_rgba("tab:red", alpha=0.9), to_rgba("tab:red", alpha=0.9)]
        np.testing.assert_allclose([this._facecolor3d[0] for this in _get_land(ax)], exp)
        np.testing.assert_allclose(_get_land(ax)[0]._edgecolor3d[0, :3], to_rgba("xkcd:yellow")[:3])
        np.testing.assert_allclose(ax.collections[0]._facecolor3d, [to_rgba("xkcd:cyan")])

    def test_custom_data_without_colors(self) -> None:
        ax = self._plot(self.map_data, land_colors="multi", land_colormap="tab10")
        exp = [to_rgba("C0", alpha=0.9), to_rgba("C1", alpha=0.9), to_rgba("C1", alpha=0.9)]
        np.testing.assert_allclose([this._facecolor3d[0] for this in _get_land(ax)], exp)

    def test_orbit(self) -> None:
        for earth_units, scale in self.earth_units.items():
            with self.subTest(earth_units=earth_units):
                # altitude is in the same units as the plot
                ax = self._plot({}, self.lat, self.lon, scale * self.alt, earth_units=earth_units, lla_size=20)
                (orbit,) = self._get_scatters(ax)
                np.testing.assert_allclose(_get_points(orbit), scale * self.xyz, rtol=1e-10, atol=1e-8)
                np.testing.assert_array_equal(orbit.get_sizes(), 20)
                plot.close_all(self.fig)

    def test_orbit_no_altitude(self) -> None:
        ax = self._plot({}, self.lat, self.lon)
        exp = geod2ecf(self.lat, self.lon, np.zeros(4))
        np.testing.assert_allclose(_get_points(self._get_scatters(ax)[0]), exp.T, atol=1e-8)

    def test_orbit_degrees(self) -> None:
        ax = self._plot({}, RAD2DEG * self.lat, RAD2DEG * self.lon, self.alt, latlon_units="deg")
        np.testing.assert_allclose(_get_points(self._get_scatters(ax)[0]), self.xyz, atol=1e-6)

    def test_color_by(self) -> None:
        self._plot({}, self.lat, self.lon, self.alt, color_by=("Altitude [km]", 1e-3 * self.alt), cbar_colormap="spring")
        self.assertEqual(len(self.fig.axes), 2)
        self.assertEqual(self.fig.axes[1].get_ylabel(), "Altitude [km]")
        self.assertEqual(self.fig.axes[1].get_xlim(), (400.0, 700.0))

    def test_arrows(self) -> None:
        for earth_units, scale in self.earth_units.items():
            with self.subTest(earth_units=earth_units):
                ax = self._plot({}, self.lat, self.lon, scale * self.alt, earth_units=earth_units, dir_skip=2)
                (arrows,) = (this for this in ax.collections if isinstance(this, Line3DCollection))
                # the shafts are first, followed by the arrow heads
                shafts = np.array(arrows._segments3d)[:2] / scale
                ends = shafts[np.arange(2), np.argmin(np.linalg.norm(shafts - self.xyz[[0, 2], np.newaxis, :], axis=2), axis=1)]
                np.testing.assert_allclose(ends, self.xyz[[0, 2]], rtol=1e-8, atol=1e-4)
                # they point from each point towards the next one
                direction = np.sum(shafts, axis=1) - 2.0 * ends
                np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 0.2 * EARTH["a"])
                exp = self.xyz[[1, 3]] - self.xyz[[0, 2]]
                exp /= np.linalg.norm(exp, axis=1, keepdims=True)
                np.testing.assert_allclose(direction / (0.2 * EARTH["a"]), exp, atol=1e-8)
                plot.close_all(self.fig)

    def test_events(self) -> None:
        for earth_units, scale in self.earth_units.items():
            with self.subTest(earth_units=earth_units):
                events = [(-0.5, -1.0, scale * 4e5), (0.5, 1.0, scale * 6e5)]
                ax = self._plot({}, earth_units=earth_units, lla_events=events, lla_annotations=["One", "Two"])
                points = np.vstack([_get_points(this) for this in self._get_scatters(ax)])
                np.testing.assert_allclose(points, scale * self.xyz[[0, 2]], rtol=1e-10)
                self.assertEqual(list(_get_texts(ax)), ["One", "Two"])
                np.testing.assert_allclose(_get_texts(ax)["Two"].get_position_3d(), scale * self.xyz[2], rtol=1e-10)
                plot.close_all(self.fig)

    def test_events_degrees(self) -> None:
        events = ((RAD2DEG * -0.5, RAD2DEG * -1.0, 4e5),)
        ax = self._plot({}, latlon_units="deg", lla_events=events, lla_colors=("xkcd:red",))
        (event,) = self._get_scatters(ax)
        np.testing.assert_allclose(_get_points(event), self.xyz[:1], rtol=1e-10)
        np.testing.assert_allclose(event.get_facecolor()[:, :3], [to_rgba("xkcd:red")[:3]])
        self.assertEqual(len(ax.texts), 0)

    def test_labels(self) -> None:
        # labels are longitude then latitude, the same as from get_map_data
        exp = geod2ecf(np.array([5.0 * DEG2RAD, 10.0 * DEG2RAD, 0.0]))
        for units, scale in (("deg", 1.0), ("rad", DEG2RAD)):
            with self.subTest(units=units):
                ax = self._plot({}, units=units, map_labels={"Box": (scale * 10.0, scale * 5.0)})
                np.testing.assert_allclose(_get_texts(ax)["Box"].get_position_3d(), exp)
                plot.close_all(self.fig)

    def test_extra_plotter(self) -> None:
        def _extra_plotter(fig: Figure, ax: list[Axes]) -> None:  # noqa: ARG001
            ax[0].plot([0, 0], [0, 0], [-7e6, 7e6], label="Axis")

        ax = self._plot({}, extra_plotter=_extra_plotter)
        self.assertEqual([this.get_label() for this in ax.lines], ["Axis"])

    def test_options(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self._plot({}, title="Test Orbit", save_plot=True, save_path=pathlib.Path(folder), classify="U")
            self.assertEqual([this.name for this in pathlib.Path(folder).iterdir()], ["Test Orbit.png"])
        self.assertFalse(self.opts.save_plot)

    def test_bad_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unexpected option for earth_units: mi"):
            self._plot(self.map_data, earth_units="mi")
        with self.assertRaisesRegex(ValueError, "Unexpected value for land_colors: bad"):
            self._plot(self.map_data, land_colors="bad")
        with self.assertRaises(AssertionError):
            self._plot(self.map_data, units="bad")
        with self.assertRaises(AssertionError):
            self._plot(self.map_data, latlon_units="bad")

    def tearDown(self) -> None:
        plot.close_all()


# %% Unit test execution
if __name__ == "__main__":
    plot.suppress_plots()
    unittest.main(exit=False)
