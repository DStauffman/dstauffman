r"""
Test file for the `classes` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in March 2015.

"""

# %% Imports
from __future__ import annotations

from typing import Any, ClassVar, TYPE_CHECKING
import unittest

from slog import capture_output

import dstauffman as dcs

if dcs.HAVE_H5PY:
    import h5py
if dcs.HAVE_NUMPY:
    import numpy as np

    inf = np.inf
else:
    from math import inf
if dcs.HAVE_PANDAS:
    from pandas import DataFrame

if TYPE_CHECKING:
    from collections.abc import Callable
    import pathlib

    from mypy_extensions import DefaultNamedArg
    from numpy.typing import NDArray

    _I = NDArray[np.int_]
    _N = NDArray[np.floating]


# %% Locals classes for testing
class _Example_Frozen(dcs.Frozen):
    def __init__(self, dummy: int | None = None) -> None:
        self.field_one: int | str = 1
        self.field_two: int = 2
        self.field_ten: int = 10
        self.dummy: int | None = dummy if dummy is not None else 0


class _Example_SaveAndLoad(dcs.Frozen, metaclass=dcs.SaveAndLoad):
    load: ClassVar[
        Callable[
            [pathlib.Path | None, DefaultNamedArg(bool, "return_meta")],  # noqa: F821, RUF100
            _Example_SaveAndLoad,
        ]
    ]
    save: Callable[
        [
            pathlib.Path | None,
            DefaultNamedArg(dict, "meta"),  # noqa: F821, RUF100
            DefaultNamedArg(set, "exclusions"),  # noqa: F821, RUF100
        ],
        None,
    ]
    x: _I | list[int]
    y: _I | list[int]
    z: int | None

    def __init__(self) -> None:
        if dcs.HAVE_NUMPY:
            self.x = np.array([1, 3, 5])
            self.y = np.array([2, 4, 6])
        else:
            self.x = [1, 3, 5]
            self.y = [2, 4, 6]
        self.z = None


class _Example_No_Override(metaclass=dcs.SaveAndLoad):
    @staticmethod
    def save() -> int:
        return 1

    @staticmethod
    def load() -> int:
        return 2


class _Example_Times:
    def __init__(self, time: _N, data: _N, name: str = "name") -> None:
        self.time = time
        self.data = data
        self.name = name

    def chop(self, ti: float = -inf, tf: float = inf) -> None:
        dcs.chop_time(self, ti=ti, tf=tf, time_field="time", exclude=frozenset({"name"}))

    def subsample(self, skip: int = 30, start: int = 0) -> None:
        dcs.subsample_class(self, skip=skip, start=start, skip_fields=frozenset({"name"}))


# %% save_hdf5 & load_hdf5 - mostly covered by SaveAndLoad
@unittest.skipIf(not dcs.HAVE_H5PY or not dcs.HAVE_NUMPY, "Skipping due to missing h5py/numpy dependency.")
class Test_save_and_load_hdf5(unittest.TestCase):
    r"""
    Additionally tests the save and load HDF5 functions with the following cases:
        Pandas DataFrame
        Text, as str and bytes
        Dates
        Nested dictionaries, classes and selected fields
        Dataset options
        Exclusions, None and meta information
        Existing file
        Bad inputs
    """

    def setUp(self) -> None:
        self.filename = dcs.get_tests_dir() / "results_test_df_save.hdf5"

    def _round_trip(self, data: Any, cls: Any = None, **kwargs: Any) -> Any:
        r"""Saves the data to disk and loads it back."""
        dcs.save_hdf5(data, self.filename, **kwargs)
        return dcs.load_hdf5(cls, self.filename)

    def test_text(self) -> None:
        # each kind comes back the same way it was saved
        data = {
            "a": "text é",
            "b": b"text",
            "c": ["x", "yy"],
            "d": [b"x", b"yy"],
            "e": np.array(["x", "é"]),
            "f": np.str_("z"),
            "g": "",
        }
        out = self._round_trip(data)
        self.assertEqual(out.a, "text é")
        self.assertEqual(out.b, b"text")
        self.assertEqual(list(out.c), ["x", "yy"])
        self.assertEqual(list(out.d), [b"x", b"yy"])
        self.assertEqual(list(out.e), ["x", "é"])
        self.assertEqual(out.f, "z")
        self.assertEqual(out.g, "")

    def test_dates(self) -> None:
        date = np.datetime64("2026-12-30T12:34:56.789", "ns")
        data = {
            "array": np.array([date, np.datetime64("NaT", "ns")]),
            "scalar": date,
            "days": np.array(["1950-01-01", "2026-12-30"], dtype="datetime64[D]"),
            "delta": np.array([[1, -2], [3, 4]], dtype="timedelta64[ms]"),
            "empty": np.array([], dtype="datetime64[s]"),
        }
        out = self._round_trip(data)
        for key, value in data.items():
            with self.subTest(key=key):
                result = getattr(out, key)
                self.assertEqual(result.dtype, value.dtype)  # type: ignore[attr-defined]
                self.assertEqual(result.shape, value.shape)  # type: ignore[attr-defined]
                np.testing.assert_array_equal(result, value)

    @unittest.skipIf(not dcs.HAVE_PANDAS, "Skipping due to missing pandas dependency.")
    def test_pandas_dates(self) -> None:
        dates = np.array(["2026-12-30", "2026-12-31"], dtype="datetime64[ns]")
        out = self._round_trip(DataFrame({"a": dates}))
        np.testing.assert_array_equal(out.a, dates)

    def test_nested(self) -> None:
        data = {"one": {"x": 1, "y": {"z": np.arange(3), "text": "abc"}}, "two": 2.0}
        for cls in (None, ["one", "two"], {"one": None, "two": None}):
            with self.subTest(cls=cls):
                out = self._round_trip(data, cls)
                self.assertEqual(out.one.x, 1)
                np.testing.assert_array_equal(out.one.y.z, np.arange(3))
                self.assertEqual(out.one.y.text, "abc")
                self.assertEqual(out.two, 2.0)

    def test_nested_limited(self) -> None:
        # only loads the given fields, without changing the inputs
        fields: dict[str, Any] = {"one": {"x": None, "missing": 5}}
        out = self._round_trip({"one": {"x": 1, "y": 2}, "two": 2.0}, fields)
        self.assertEqual(out.one, {"x": 1, "missing": 5})
        self.assertFalse(hasattr(out, "two"))
        self.assertEqual(fields, {"one": {"x": None, "missing": 5}})

    def test_nested_classes(self) -> None:
        class _Inner(metaclass=dcs.SaveAndLoad):
            def __init__(self) -> None:
                self.x = 0

        class _Outer(metaclass=dcs.SaveAndLoad):
            def __init__(self) -> None:
                self.inner = _Inner()
                self.settings: dict[str, Any] = {}
                self.empty = None

        data = _Outer()
        data.inner = {"x": 7}  # type: ignore[assignment]
        data.settings = {"a": 1, "b": "text"}
        data.empty = {"c": 3}  # type: ignore[assignment]
        out = self._round_trip(data, _Outer)
        self.assertIsInstance(out.inner, _Inner)
        self.assertEqual(out.inner.x, 7)
        self.assertEqual(out.settings, {"a": 1, "b": "text"})
        self.assertEqual(out.empty.c, 3)

    def test_nested_frozen(self) -> None:
        class _Inner(dcs.Frozen, metaclass=dcs.SaveAndLoad):
            def __init__(self) -> None:
                self.x = np.zeros(2)

        inner = _Inner()
        inner.x[:] = [3.0, 4.0]
        out = self._round_trip({"inner": inner})
        np.testing.assert_array_equal(out.inner.x, [3.0, 4.0])

    def test_dataset_options(self) -> None:
        # options also apply to anything nested
        data = {"x": np.arange(100), "inner": {"x": np.arange(100)}, "scalar": 1}
        options: tuple[dict[str, Any], ...] = ({}, {"compression": None, "shuffle": False})
        for kwargs, exp in zip(options, (("gzip", True), (None, False))):
            with self.subTest(kwargs=kwargs):
                dcs.save_hdf5(data, self.filename, **kwargs)
                with h5py.File(self.filename, "r") as file:
                    for name in ("self/x", "self/inner/x"):
                        self.assertEqual((file[name].compression, file[name].shuffle), exp)
                    self.assertIsNone(file["self/scalar"].compression)

    def test_exclusions(self) -> None:
        out = self._round_trip({"x": 1, "y": 2, "none": None, "__dunder__": 3, "inner": {"x": 1, "y": 2}}, exclusions={"x"})
        self.assertFalse(hasattr(out, "x"))
        self.assertFalse(hasattr(out, "none"))
        self.assertFalse(hasattr(out, "__dunder__"))
        self.assertFalse(hasattr(out.inner, "x"))
        self.assertEqual((out.y, out.inner.y), (2, 2))

    def test_meta(self) -> None:
        dcs.save_hdf5({"x": 1}, self.filename, meta={"num": 5, "text": "abc"})
        out, meta = dcs.load_hdf5(None, self.filename, return_meta=True)
        self.assertEqual(out.x, 1)
        self.assertEqual(meta, {"num": 5, "text": "abc"})

    def test_existing_file(self) -> None:
        with h5py.File(self.filename, "w") as file:
            dcs.save_hdf5({"x": 1}, file=file, base_group="first")
            dcs.save_hdf5({"y": "two"}, file=file, base_group="second")
        out: Any = dcs.load_hdf5(None, self.filename)
        self.assertEqual((out.x, out.y), (1, "two"))

    def test_bad_data(self) -> None:
        with self.assertRaisesRegex(TypeError, 'Problem converting field: "x"'):
            dcs.save_hdf5({"x": [{1, 2}, {3}]}, self.filename)

    def test_no_filename(self) -> None:
        dcs.save_hdf5({"x": 1}, None)
        self.assertFalse(self.filename.exists())
        with self.assertRaisesRegex(ValueError, "No file specified to load"):
            dcs.load_hdf5(None, None)

    @unittest.skipIf(not dcs.HAVE_PANDAS or not dcs.HAVE_H5PY, "Skipping due to missing pandas/h5py dependency.")
    def test_pandas(self) -> None:
        data = {"a": np.array([1, 3, 5]), "b": np.array([2.0, 4.0, 6.0])}
        df = DataFrame(data)
        dcs.save_hdf5(df, self.filename)
        data2 = dcs.load_hdf5(None, self.filename)
        for key, value in data.items():
            np.testing.assert_array_equal(value, getattr(data2, key))

    def tearDown(self) -> None:
        self.filename.unlink(missing_ok=True)


# %% save_method & load_method - mostly covered by SaveAndLoad
@unittest.skipIf(not dcs.HAVE_H5PY or not dcs.HAVE_NUMPY, "Skipping due to missing h5py/numpy dependency.")
class Test_save_and_load_method(unittest.TestCase):
    r"""
    Additionally tests the save_method and load_method functions with the following cases:
        Dates and text, with and without the meta information
        Original is not modified, even if there is an error
        Exclusions are not modified
    """

    def setUp(self) -> None:
        class _Data(metaclass=dcs.SaveAndLoad):
            load: ClassVar[Callable[..., Any]]
            save: Callable[..., None]

            def __init__(self) -> None:
                self.time = np.array(["2026-12-30", "NaT"], dtype="datetime64[s]")
                self.name = "abc"
                self.temp: Any = 5
                self.extra: Any = None

            def _exclude_fields(self) -> tuple[str, ...]:
                return ("temp",)

        self.cls = _Data
        self.filename = dcs.get_tests_dir() / "results_test_methods.hdf5"

    def test_dates_and_text(self) -> None:
        data = self.cls()
        data.save(self.filename, meta={"num": 1})
        out1 = self.cls.load(self.filename)
        out2, meta = self.cls.load(self.filename, return_meta=True)
        self.assertEqual(meta, {"num": 1})
        for out in (out1, out2):
            self.assertEqual(out.time.dtype, np.dtype("datetime64[s]"))
            np.testing.assert_array_equal(out.time, data.time)
            self.assertEqual(out.name, "abc")

    def test_original_not_modified(self) -> None:
        data = self.cls()
        time = data.time
        data.save(self.filename)
        self.assertIs(data.time, time)
        data.extra = object()
        with self.assertRaises(TypeError):
            data.save(self.filename)
        self.assertIs(data.time, time)

    def test_exclusions(self) -> None:
        exclusions = {"name"}
        self.cls().save(self.filename, exclusions=exclusions)
        self.assertEqual(exclusions, {"name"})
        out: Any = dcs.load_hdf5(None, self.filename)
        self.assertFalse(hasattr(out, "name"))
        self.assertFalse(hasattr(out, "temp"))

    def tearDown(self) -> None:
        self.filename.unlink(missing_ok=True)


# %% pprint
# TODO: add me to Class examples


# %% pprint_dict
class Test_pprint_dict(unittest.TestCase):
    r"""
    Tests the pprint_dict function with the following cases:
        Nominal
        No name
        Different indentation
        No alignment
    """

    def setUp(self) -> None:
        self.name = "Example"
        self.dct = {"a": 1, "bb": 2, "ccc": 3}

    def test_nominal(self) -> None:
        with capture_output() as ctx:
            dcs.pprint_dict(self.dct, name=self.name)
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Example")
        self.assertEqual(lines[1], " a   = 1")
        self.assertEqual(lines[2], " bb  = 2")
        self.assertEqual(lines[3], " ccc = 3")

    def test_no_name(self) -> None:
        with capture_output() as ctx:
            dcs.pprint_dict(self.dct)
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "a   = 1")
        self.assertEqual(lines[1], " bb  = 2")
        self.assertEqual(lines[2], " ccc = 3")

    def test_indent(self) -> None:
        with capture_output() as ctx:
            dcs.pprint_dict(self.dct, name=self.name, indent=4)
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Example")
        self.assertEqual(lines[1], "    a   = 1")
        self.assertEqual(lines[2], "    bb  = 2")
        self.assertEqual(lines[3], "    ccc = 3")

    def test_no_align(self) -> None:
        with capture_output() as ctx:
            dcs.pprint_dict(self.dct, name=self.name, align=False)
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Example")
        self.assertEqual(lines[1], " a = 1")
        self.assertEqual(lines[2], " bb = 2")
        self.assertEqual(lines[3], " ccc = 3")

    def test_printed(self) -> None:
        with capture_output() as ctx:
            text = dcs.pprint_dict(self.dct, name=self.name, disp=True)
        output = ctx.get_output()
        lines = output.split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Example")
        self.assertEqual(lines[1], " a   = 1")
        self.assertEqual(lines[2], " bb  = 2")
        self.assertEqual(lines[3], " ccc = 3")
        self.assertEqual(text, output)

    def test_not_printed(self) -> None:
        with capture_output() as ctx:
            text = dcs.pprint_dict(self.dct, name=self.name, disp=False)
        output = ctx.get_output()
        lines = text.split("\n")
        ctx.close()
        self.assertEqual(output, "")
        self.assertEqual(lines[0], "Example")
        self.assertEqual(lines[1], " a   = 1")
        self.assertEqual(lines[2], " bb  = 2")
        self.assertEqual(lines[3], " ccc = 3")

    @unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_max_elements(self) -> None:
        self.dct["a"] = np.arange(10)  # type: ignore[assignment]
        text1 = dcs.pprint_dict(self.dct, name=self.name, disp=False, max_elements=2)
        text2 = dcs.pprint_dict(self.dct, name=self.name, disp=False, max_elements=20)
        text3 = dcs.pprint_dict(self.dct, name=self.name, disp=False, max_elements=0)
        lines1 = text1.split("\n")
        lines2 = text2.split("\n")
        lines3 = text3.split("\n")
        self.assertEqual(lines1[1], " a   = [0 1 2 ... 7 8 9]")
        self.assertEqual(lines2[1], " a   = [0 1 2 3 4 5 6 7 8 9]")
        if dcs.IS_WINDOWS and np.__version__.startswith("1."):
            self.assertEqual(lines3[1], " a   = <ndarray int32 (10,)>")  # pragma: no cover
        else:
            self.assertEqual(lines3[1], " a   = <ndarray int64 (10,)>")
        self.assertEqual(lines3[2], " bb  = <class 'int'>")
        self.assertEqual(lines3[3], " ccc = <class 'int'>")

    def test_exclusions(self) -> None:
        exclude = {"bb", "dd", "ee"}
        with capture_output() as ctx:
            dcs.pprint_dict(self.dct, name=self.name, exclude=exclude)
        lines = ctx.get_output().split("\n")
        ctx.close()
        self.assertEqual(lines[0], "Example")
        self.assertEqual(lines[1], " a   = 1")
        self.assertEqual(lines[2], " ccc = 3")


# %% chop_time
@unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_chop_time(unittest.TestCase):
    r"""
    Tests the chop_time method with the following cases:
        Nominal
    """

    def setUp(self) -> None:
        self.time = np.array([7, 1, 3, 5])
        self.data = np.array([2, 4, 6, 8])
        self.name = "name"
        self.telm = _Example_Times(self.time, self.data, name=self.name)
        self.ti = 3
        self.tf = 6
        self.exp_time = np.array([3, 5])
        self.exp_data = np.array([6, 8])

    def test_nominal(self) -> None:
        self.telm.chop(self.ti, self.tf)
        np.testing.assert_array_equal(self.telm.time, self.exp_time)
        np.testing.assert_array_equal(self.telm.data, self.exp_data)
        self.assertEqual(self.telm.name, self.name)


# %% subsample_class
@unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_subsample_class(unittest.TestCase):
    r"""
    Tests the subsample_class method with the following cases:
        Nominal
    """

    def setUp(self) -> None:
        self.time = np.array([1, 7, 5, 3])
        self.data = np.array([8, 6, 4, 2])
        self.name = "nombre"
        self.telm = _Example_Times(self.time, self.data, name=self.name)
        self.skip = 2
        self.start = 1
        self.exp_time = np.array([7, 3])
        self.exp_data = np.array([6, 2])

    def test_nominal(self) -> None:
        self.telm.subsample(self.skip, start=self.start)
        np.testing.assert_array_equal(self.telm.time, self.exp_time)
        np.testing.assert_array_equal(self.telm.data, self.exp_data)
        self.assertEqual(self.telm.name, self.name)


# %% Frozen
class Test_Frozen(unittest.TestCase):
    r"""
    Tests the Frozen class with the following cases:
        normal mode
        add new attribute to existing instance
    """

    def setUp(self) -> None:
        self.fields = ["field_one", "field_two", "field_ten"]

    def test_calling(self) -> None:
        temp = _Example_Frozen()
        for field in self.fields:
            self.assertTrue(hasattr(temp, field))
            setattr(temp, field, getattr(temp, field))

    def test_override_existing(self) -> None:
        temp = _Example_Frozen(dummy=5)
        temp.field_one = "not one"
        temp.dummy = 10
        setattr(temp, "dummy", 15)  # noqa: B010
        self.assertTrue(True)

    def test_new_attr(self) -> None:
        temp = _Example_Frozen()
        with self.assertRaises(AttributeError):
            temp.new_field_that_does_not_exist = 1  # type: ignore[attr-defined]


# %% SaveAndLoad
class Test_SaveAndLoad(unittest.TestCase):
    r"""
    Tests the SaveAndLoad metaclass with the following cases:
        has methods (x4)
        save/load hdf5
    """

    def setUp(self) -> None:
        folder = dcs.get_tests_dir()
        self.results_cls = _Example_SaveAndLoad
        self.results = self.results_cls()
        self.save_path = folder / "results_test_save.hdf5"

    def test_save1(self) -> None:
        self.assertTrue(hasattr(self.results, "save"))
        self.assertTrue(hasattr(self.results, "load"))

    def test_save2(self) -> None:
        temp = _Example_No_Override()
        self.assertTrue(hasattr(temp, "save"))
        self.assertTrue(hasattr(temp, "load"))
        self.assertEqual(temp.save(), 1)
        self.assertEqual(temp.load(), 2)

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_saving_hdf5(self) -> None:
        self.results.save(self.save_path)
        results = self.results_cls.load(self.save_path)
        self.assertTrue(dcs.compare_two_classes(results, self.results, suppress_output=True, compare_recursively=True))

    def test_no_filename(self) -> None:
        self.results.save(None)
        with self.assertRaises(ValueError):
            self.results_cls.load(None)

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_classes_none(self) -> None:
        self.results.z = 5
        self.results.save(self.save_path)
        results = dcs.load_hdf5(None, self.save_path)
        np.testing.assert_array_equal(results.x, self.results.x)
        np.testing.assert_array_equal(results.y, self.results.y)
        self.assertEqual(results.z, 5)

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_classes_dict(self) -> None:
        self.results.z = 5
        self.results.save(self.save_path)
        results = dcs.load_hdf5({"y": None}, self.save_path)
        self.assertFalse(hasattr(results, "x"))
        np.testing.assert_array_equal(results.y, self.results.y)
        self.assertFalse(hasattr(results, "z"))

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_classless_list(self) -> None:
        self.results.z = 5
        self.results.save(self.save_path)
        results = dcs.load_hdf5(["x", "y"], self.save_path)
        np.testing.assert_array_equal(results.x, self.results.x)
        np.testing.assert_array_equal(results.y, self.results.y)
        self.assertFalse(hasattr(results, "z"))

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_classless_set(self) -> None:
        self.results.z = 5
        self.results.save(self.save_path)
        results = dcs.load_hdf5({"x", "z"}, self.save_path)
        np.testing.assert_array_equal(results.x, self.results.x)
        self.assertFalse(hasattr(results, "y"))
        self.assertEqual(results.z, 5)

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_classless_tuple(self) -> None:
        self.results.z = 5
        self.results.save(self.save_path)
        results = dcs.load_hdf5(("x", "y", "z"), self.save_path)
        np.testing.assert_array_equal(results.x, self.results.x)
        np.testing.assert_array_equal(results.y, self.results.y)
        self.assertEqual(results.z, 5)

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_bad_class_field(self) -> None:
        dcs.save_hdf5({"x": self.results.x, "y": self.results.y, "z": self.results.z, "new": 5}, self.save_path)
        with self.assertRaises(AttributeError):
            self.results_cls.load(self.save_path)
        results = dcs.load_hdf5(None, self.save_path)
        np.testing.assert_array_equal(results.x, self.results.x)
        np.testing.assert_array_equal(results.y, self.results.y)
        self.assertFalse(hasattr(results, "z"))
        self.assertEqual(results.new, 5)

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_meta(self) -> None:
        meta = {"num_pts": len(self.results.x)}
        self.results.save(self.save_path, meta=meta, compression=None, shuffle=False)  # type: ignore[call-arg]
        results = self.results_cls.load(self.save_path)
        self.assertTrue(dcs.compare_two_classes(results, self.results, suppress_output=True, compare_recursively=True))
        results2, meta2 = self.results_cls.load(self.save_path, return_meta=True)  # type: ignore[misc]
        self.assertTrue(dcs.compare_two_classes(results2, self.results, suppress_output=True, compare_recursively=True))  # type: ignore[has-type]
        self.assertEqual(meta2, meta)  # type: ignore[has-type]

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_compression_and_shuffle(self) -> None:
        self.results.save(self.save_path, compression=6, shuffle=True)  # type: ignore[call-arg]
        results = self.results_cls.load(self.save_path)
        self.assertTrue(dcs.compare_two_classes(results, self.results, suppress_output=True, compare_recursively=True))
        results2, meta2 = self.results_cls.load(self.save_path, return_meta=True)  # type: ignore[misc]
        self.assertTrue(dcs.compare_two_classes(results2, self.results, suppress_output=True, compare_recursively=True))  # type: ignore[has-type]
        self.assertEqual(meta2, {})  # type: ignore[has-type]

    @unittest.skipIf(not dcs.HAVE_H5PY, "Skipping due to missing h5py dependency.")
    def test_exclusions(self) -> None:
        orig = self.results.x.copy()
        self.results.save(self.save_path, exclusions={"x", "z"})
        self.results.x = "Not original"  # type: ignore[assignment]
        results = self.results_cls.load(self.save_path)
        np.testing.assert_array_equal(results.y, self.results.y)
        np.testing.assert_array_equal(results.x, orig)
        self.assertIsNone(results.z)

    def tearDown(self) -> None:
        self.save_path.unlink(missing_ok=True)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
