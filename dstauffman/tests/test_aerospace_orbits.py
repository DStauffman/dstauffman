r"""
Test file for the `orbits` module of the "dstauffman.aerospace" library.

Notes
-----
#.  Written by David C. Stauffer in July 2021.

"""

# %% Imports
from __future__ import annotations

import copy
from typing import TYPE_CHECKING
import unittest

from slog import capture_output, read_text_file

from dstauffman import get_data_dir, HAVE_NUMPY, HAVE_SCIPY, NP_DATETIME_FORM, NP_NAT
import dstauffman.aerospace as space

if HAVE_NUMPY:
    import numpy as np
if HAVE_SCIPY:
    from scipy.integrate import solve_ivp
if TYPE_CHECKING:
    from numpy.typing import NDArray


# %% aerospace.OrbitType
class Test_aerospace_OrbitType(unittest.TestCase):
    r"""
    Tests the aerospace.OrbitType class with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        orbit_types = space.OrbitType
        self.assertEqual(orbit_types.list_of_names(), ["uninitialized", "elliptic", "parabolic", "hyperbolic"])


# %% aerospace.Elements
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_Elements(unittest.TestCase):
    r"""
    Tests the aerospace.Elements class with the following cases:
        Initialization
        Equality
        Inequality
        Length
        Preallocated
        Indexing
        Combine (x4 - nominal, inplace, to empty, with empty)
        Printing (x2)
    """

    def setUp(self) -> None:
        self.floats = {"a", "e", "i", "W", "w", "vo", "p", "uo", "P", "lo", "T"}
        self.ints = {"type"}
        self.bools = {"equatorial", "circular"}
        self.dates = {"t"}
        self.all = self.floats | self.ints | self.bools | self.dates
        self.num = 10
        self.nans = np.full(self.num, np.nan)

    def test_init(self) -> None:
        elements = space.Elements()
        self.assertIsInstance(elements, space.Elements)
        for key in self.all:
            self.assertEqual(getattr(elements, key).size, 0)
        for key in self.floats:
            self.assertEqual(getattr(elements, key).dtype, float)
        for key in self.ints:
            self.assertEqual(getattr(elements, key).dtype, int)
        for key in self.bools:
            self.assertEqual(getattr(elements, key).dtype, bool)
        for key in self.dates:
            self.assertEqual(getattr(elements, key).dtype, NP_DATETIME_FORM)
        self.assertEqual(vars(elements).keys(), self.all)

    def test_equality(self) -> None:
        elements1 = space.Elements()
        elements2 = space.Elements()
        self.assertEqual(elements1, elements2)

    def test_length(self) -> None:
        elements1 = space.Elements()
        elements2 = space.Elements(1)
        elements3 = space.Elements(5)
        self.assertEqual(len(elements1), 0)
        self.assertEqual(len(elements2), 1)
        self.assertEqual(len(elements3), 5)

    def test_preallocated(self) -> None:
        elements = space.Elements(self.num)
        for key in self.floats:
            np.testing.assert_array_equal(getattr(elements, key), self.nans)
        for key in self.ints:
            np.testing.assert_array_equal(getattr(elements, key), np.zeros(self.num, dtype=int))
        for key in self.bools:
            np.testing.assert_array_equal(getattr(elements, key), np.zeros(self.num, dtype=bool))
        for key in self.dates:
            self.assertTrue(np.all(np.isnat(getattr(elements, key))))
            self.assertEqual(getattr(elements, key).shape, (self.num,))
        self.assertEqual(vars(elements).keys(), self.all)

    def test_indexing(self) -> None:
        elements = space.Elements(0)
        with self.assertRaises(IndexError) as err:
            elements[0]
        self.assertEqual(str(err.exception), "index 0 is out of bounds for axis 0 with size 0")
        elements_full = space.Elements(self.num)
        elements_full.a[:] = np.arange(self.num, dtype=float)  # type: ignore[index]
        exp = space.Elements(1)
        exp.a = 3.0
        elements3 = elements_full[3]
        self.assertEqual(elements3, exp)

    def test_inequality(self) -> None:
        self.assertNotEqual(space.Elements(1), 1.0)
        base = space.Elements(2)
        for key in self.all:
            with self.subTest(key=key):
                elements = space.Elements(2)
                if key in self.dates:
                    getattr(elements, key)[1] = np.datetime64("2023-06-01T00:00:00")
                else:
                    getattr(elements, key)[1] = 1
                self.assertNotEqual(base, elements)
                self.assertNotEqual(elements, base)

    def test_combine(self) -> None:
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                elements1 = space.Elements(2)
                elements1.a = np.array([1.0, 2.0])
                elements1.type = np.array([1, 2])
                elements2 = space.Elements(1)
                elements2.a = 3.0
                elements2.type = space.OrbitType.hyperbolic
                elements2.circular = True
                elements2.t = np.datetime64("2023-06-01T00:00:00")
                out = elements1.combine(elements2, inplace=inplace)
                self.assertEqual(out is elements1, inplace)
                self.assertEqual(len(out), 3)
                self.assertEqual(len(elements1), 3 if inplace else 2)
                np.testing.assert_array_equal(out.a, np.array([1.0, 2.0, 3.0]))
                np.testing.assert_array_equal(out.type, np.array([1, 2, 3]))
                np.testing.assert_array_equal(out.circular, np.array([False, False, True]))
                np.testing.assert_array_equal(np.isnat(out.t), np.array([True, True, False]))
                for key in self.all:
                    self.assertEqual(getattr(out, key).shape, (3,))

    def test_combine_to_empty(self) -> None:
        elements1 = space.Elements()
        elements2 = space.Elements(2)
        elements2.a = np.array([1.0, 2.0])
        self.assertEqual(elements1.combine(elements2), elements2)
        self.assertEqual(len(elements1), 0)
        elements1.combine(elements2, inplace=True)
        self.assertEqual(elements1, elements2)

    def test_combine_with_empty(self) -> None:
        elements1 = space.Elements(2)
        elements1.a = np.array([1.0, 2.0])
        out = elements1.combine(space.Elements())
        self.assertIsNot(out, elements1)
        self.assertEqual(out, elements1)
        self.assertIs(elements1.combine(space.Elements(), inplace=True), elements1)

    def _get_printed(self, elements: space.Elements, name: str, index: int | None = None) -> dict[str, float]:
        r"""Runs the given print command, and converts the results into a dictionary of names and values."""
        with capture_output() as ctx:
            getattr(elements, name)(index)
        lines = ctx.get_output().split("\n")
        ctx.close()
        return {line.split(" = ")[0]: float(line.split(" = ")[1].split(" ")[0]) for line in lines if line}

    def _get_elements(self) -> space.Elements:
        r"""Gets two orbits that have the angles in different quadrants."""
        elements = space.Elements(2)
        elements.a = np.array([1e6, 8e6])
        elements.e = np.array([0.0, 0.6])
        elements.i = np.array([0.0, np.pi / 2])
        elements.W = np.array([0.0, np.pi / 3])
        elements.w = np.array([0.0, 3 * np.pi / 2])
        elements.vo = np.array([0.0, np.pi / 2])
        return elements

    def test_print_keplerian(self) -> None:
        elements = self._get_elements()
        # cos(E) = e at a true anomaly of 90 degrees, thus M = arccos(e) - e*sqrt(1 - e**2)
        M = np.rad2deg(np.arccos(0.6) - 0.6 * 0.8)
        exp = {"a": 8000.0, "e": 0.6, "i": 90.0, "\u03a9": 60.0, "\u03c9": 270.0, "vo": 90.0, "M": M}
        for this, index in ((elements, 1), (elements[1], None)):
            with self.subTest(index=index):
                out = self._get_printed(this, "print_keplerian", index)
                self.assertEqual(out.keys(), exp.keys())
                for key, value in exp.items():
                    self.assertAlmostEqual(out[key], value, 10, key)

    def test_print_equinoctial(self) -> None:
        elements = self._get_elements()
        M = np.rad2deg(np.arccos(0.6) - 0.6 * 0.8)
        for this, index in ((elements, 1), (elements[1], None)):
            with self.subTest(index=index):
                out = self._get_printed(this, "print_equinoctial", index)
                self.assertEqual(out.keys(), {"a", "p", "f", "g", "h", "k", "L", "\u03bb"})
                self.assertAlmostEqual(out["a"], 8000.0, 10)
                self.assertAlmostEqual(out["p"], 8000.0 * 0.64, 10)
                # 60 + 270 + 90 = 420 degrees, which wraps to 60
                self.assertAlmostEqual(out["L"], 60.0, 10)
                self.assertAlmostEqual(out["\u03bb"], np.mod(330.0 + M, 360.0), 10)


# %% aerospace.orbits._zero_divide
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbits__zero_divide(unittest.TestCase):
    r"""
    Tests the aerospace.orbits._zero_divide function with the following cases:
        Non-zero denominator
        Zero denominator
        All zeros
        Vector of zeros
    """

    def test_division(self) -> None:
        x = np.array([10.0, 20.0, 30.0])
        y = np.array([2.0, 4.0, 6.0])
        out = space.orbits._zero_divide(x, y)
        exp = np.array([5.0, 5.0, 5.0])
        np.testing.assert_array_equal(out, exp)

    def test_zero_denominator(self) -> None:
        x = np.array([10.0, 20.0, 30.0])
        y = np.array([2.0, 0.0, 6.0])
        out = space.orbits._zero_divide(x, y)
        exp = np.array([5.0, 0.0, 5.0])
        np.testing.assert_array_equal(out, exp)

    def test_all_zeros(self) -> None:
        x = np.array([0.0, 0.0, 0.0])
        y = np.array([2.0, 4.0, 6.0])
        out = space.orbits._zero_divide(x, y)
        exp = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_equal(out, exp)

    def test_division_by_zero_vector(self) -> None:
        x = np.array([10.0, 20.0, 30.0])
        y = np.array([0.0, 0.0, 0.0])
        out = space.orbits._zero_divide(x, y)
        exp = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_equal(out, exp)


# %% aerospace.orbits._inf_divide
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbits__inf_divide(unittest.TestCase):
    r"""
    Tests the aerospace.orbits._inf_divide function with the following cases:
        Normal division
        Division by zero
        Division of zero by a number
        Division of two zeros
        Division with arrays
    """

    def test_division(self) -> None:
        out = space.orbits._inf_divide(10.0, 2.0)
        exp = 5.0
        self.assertEqual(out, exp)

    def test_divide_by_zero(self) -> None:
        out = space.orbits._inf_divide(10.0, 0.0)
        self.assertTrue(np.isinf(out))

    def test_zero_divide(self) -> None:
        out = space.orbits._inf_divide(0.0, 2.0)
        exp = 0.0
        self.assertEqual(out, exp)

    def test_zero_zero(self) -> None:
        out = space.orbits._inf_divide(0.0, 0.0)
        exp = np.inf
        self.assertEqual(out, exp)

    def test_arrays(self) -> None:
        x = np.array([10.0, 20.0, 30.0])
        y = np.array([2.0, 0.0, 3.0])
        exp = np.array([5.0, np.inf, 10.0])
        out = space.orbits._inf_divide(x, y)
        np.testing.assert_array_equal(out, exp)


# %% aerospace.orbits._inf_multiply
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbits__inf_multiply(unittest.TestCase):
    r"""
    Tests the aerospace.orbits._inf_multiply function with the following cases:
        Finite numbers
        Infinite numbers
        zero
        inf times zero
        NaNs
    """

    def test_finite_numbers(self) -> None:
        # Test multiplication of finite numbers
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        out = space.orbits._inf_multiply(x, y)
        exp = np.array([4.0, 10.0, 18.0])
        np.testing.assert_array_equal(out, exp)

    def test_infinite_numbers(self) -> None:
        # Test multiplication involving infinite numbers
        x = np.array([1.0, np.inf, 3.0])
        y = np.array([4.0, 5.0, np.inf])
        out = space.orbits._inf_multiply(x, y)
        exp = np.array([4.0, np.inf, np.inf])
        np.testing.assert_array_equal(out, exp)

    def test_zero(self) -> None:
        # Test multiplication involving zero
        x = np.array([0.0, 2.0, 0.0])
        y = np.array([4.0, 0.0, np.inf])
        out = space.orbits._inf_multiply(x, y)
        exp = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_equal(out, exp)

    def test_inf_times_zero(self) -> None:
        # Specifically test inf * 0
        x = np.array([np.inf, 2.0, np.inf])
        y = np.array([0.0, 0.0, 0.0])
        out = space.orbits._inf_multiply(x, y)
        exp = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_equal(out, exp)

    def test_nan(self) -> None:
        x = np.array([np.nan, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        out = space.orbits._inf_multiply(x, y)
        exp = np.array([np.nan, 10.0, 18.0])
        np.testing.assert_array_equal(out, exp)


# %% aerospace.orbits._fix_instab
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_orbits__fix_instab(unittest.TestCase):
    r"""
    Tests the aerospace.orbits._fix_instab function with the following cases:
        Near position one
        Near negative one
        Unchanged values
        Empty array
        Zero precision
    """

    def test_fix_instab_positive(self) -> None:
        """Test fixing instabilities near positive one."""
        x = np.array([0.5, 1.0, 1.00001, 2.0])
        precision = 0.001
        exp = np.array([0.5, 1.0, 1.0, 2.0])
        space.orbits._fix_instab(x, precision)
        np.testing.assert_array_equal(x, exp)

    def test_fix_instab_negative(self) -> None:
        """Test fixing instabilities near negative one."""
        x = np.array([-0.5, -1.0, -1.00001, -2.0])
        precision = 0.001
        exp = np.array([-0.5, -1.0, -1.0, -2.0])
        space.orbits._fix_instab(x, precision)
        np.testing.assert_array_equal(x, exp)

    def test_fix_instab_no_change(self) -> None:
        """Test that values outside the instability range are not changed."""
        x = np.array([0.5, 0.8, 0.9, 1.1])
        precision = 0.001
        exp = np.array([0.5, 0.8, 0.9, 1.1])
        space.orbits._fix_instab(x, precision)
        np.testing.assert_array_equal(x, exp)

    def test_fix_instab_empty_array(self) -> None:
        """Test that an empty array is not modified."""
        x = np.array([])
        precision = 0.001
        exp = np.array([])
        space.orbits._fix_instab(x, precision)
        np.testing.assert_array_equal(x, exp)

    def test_fix_instab_precision_zero(self) -> None:
        """Test that a precision of zero does not modify the array."""
        x = np.array([0.5, 1.0, 1.00001, 2.0])
        precision = 0.0
        exp = np.array([0.5, 1.0, 1.00001, 2.0])
        space.orbits._fix_instab(x, precision)
        np.testing.assert_array_equal(x, exp)


# %% aerospace.two_line_elements
@unittest.skipIf(not HAVE_NUMPY or not HAVE_SCIPY, "Skipping due to missing numpy/scipy dependency.")
class Test_aerospace_two_line_elements(unittest.TestCase):
    r"""
    Tests the aerospace.two_line_elements function with the following cases:
        Single
        File
        Years
        Bad lines
        Bad fields
    """

    def setUp(self) -> None:
        self.line1 = "1 25544U 98067A   06132.29375000  .00013633  00000-0  92740-4 0  9181"
        self.line2 = "2 25544  51.6383  12.2586 0009556 188.7367 320.5459 15.75215761427503"

    def test_years(self) -> None:
        # two digit years cover from 1957 to 2056
        for text, year in (("57", 1957), ("98", 1998), ("99", 1999), ("00", 2000), ("24", 2024), ("56", 2056)):
            with self.subTest(year=year):
                line1 = self.line1[:18] + text + "001.50000000" + self.line1[32:]
                elements = space.two_line_elements(line1, self.line2)
                diff = elements.t - np.datetime64(f"{year}-01-01T12:00:00")
                self.assertLess(np.abs(diff), np.timedelta64(1, "ms"))

    def test_bad_lines(self) -> None:
        with self.assertRaisesRegex(ValueError, 'line1 must start with "1"'):
            space.two_line_elements(self.line2, self.line2)
        with self.assertRaisesRegex(ValueError, 'line2 must start with "2"'):
            space.two_line_elements(self.line1, self.line1)
        with self.assertRaisesRegex(ValueError, "line1 must have length 69"):
            space.two_line_elements(self.line1 + " ", self.line2)
        with self.assertRaisesRegex(ValueError, "line2 must have length 69"):
            space.two_line_elements(self.line1, self.line2[:-1])

    def test_bad_fields(self) -> None:
        for num, start, name in (
            (1, 18, "year"),
            (1, 20, "day"),
            (2, 8, "inclination"),
            (2, 17, "longitude of ascending node"),
            (2, 26, "eccentricity"),
            (2, 34, "argument of perigee"),
            (2, 43, "mean anomaly"),
            (2, 52, "revolutions per day"),
        ):
            with self.subTest(name=name):
                lines = [self.line1, self.line2]
                bad = lines[num - 1][:start] + "x" + lines[num - 1][start + 1 :]
                lines[num - 1] = bad
                with self.assertRaises(ValueError) as context:
                    space.two_line_elements(lines[0], lines[1])
                message = str(context.exception)
                self.assertTrue(message.startswith(f"Error reading {name}"), message)
                self.assertTrue(message.endswith(f"from line{num}: {bad}"), message)

    def test_single(self) -> None:
        line1 = "1 25544U 98067A   06132.29375000  .00013633  00000-0  92740-4 0  9181"
        line2 = "2 25544  51.6383  12.2586 0009556 188.7367 320.5459 15.75215761427503"
        elements = space.two_line_elements(line1, line2)
        # fmt: off
        exp            = space.Elements(1)
        exp.a          = 6722154.278502964
        exp.e          = 0.0009556
        exp.i          = 0.9012583551325879
        exp.W          = 0.21395293168497687
        exp.w          = 3.294076834348782
        exp.vo         = 5.593365747043137
        exp.p          = 6722148.1400242
        exp.uo         = 8.88744258139192
        exp.P          = 3.5080297660337587
        exp.lo         = 9.101395513076895
        exp.T          = 5484.96289455295
        exp.type       = space.OrbitType.elliptic
        exp.equatorial = False
        exp.circular   = False
        exp.t          = space.jd_to_numpy(2453867.79375)
        # fmt: on
        self.assertEqual(elements, exp)

    def test_file(self) -> None:
        lines = read_text_file(get_data_dir() / "gps-ops_2021_07_28.txt").split("\n")
        for i in range(len(lines) // 3):  # TODO: vectorize this function so this loop can be eliminated
            this_name = lines[3 * i]
            line1 = lines[3 * i + 1]
            line2 = lines[3 * i + 2]
            elements = space.two_line_elements(line1, line2)
            self.assertTrue(this_name.startswith("GPS "))
            self.assertGreater(elements.e, 0.0)
            self.assertLess(elements.e, 1.0)


# %% aerospace.rv_2_oe
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_rv_2_oe(unittest.TestCase):
    r"""
    Tests the aerospace.rv_2_oe function with the following cases:
        Nominal
        Vectorized
        Zeros
        NaNs (x2)
        Orbit types
        Equatorial orbits
        Circular orbits
        Degrees
    """

    def setUp(self) -> None:
        self.r1 = np.array([1.0, 0.0, 0.0])
        self.v1 = np.array([0.0, 1.0, 0.0])
        self.a1 = 1.0

        self.r2 = np.array([space.EARTH["a"] + 1_000_000.0, 0.0, 0.0])
        self.v2 = np.array([0.0, 7777.0, 0.0])
        self.a2 = 8379707.279086602

        self.floats = {"a", "e", "i", "W", "w", "vo", "p", "uo", "P", "lo", "T"}
        self.enums = {"type"}
        self.bools = {"equatorial", "circular"}
        self.dates = {"t"}

    def test_nominal(self) -> None:
        elements1 = space.rv_2_oe(self.r1, self.v1)
        self.assertEqual(elements1.a, self.a1)
        for key in self.floats:
            self.assertIsInstance(getattr(elements1, key)[()], np.float64, f"Bad key: {key}")
        for key in self.enums:
            self.assertEqual(getattr(elements1, key), space.OrbitType.elliptic, f"Bad key: {key}")
        for key in self.bools:
            self.assertIsInstance(getattr(elements1, key)[()], np.bool_, f"Bad key: {key}")
        for key in self.dates:
            self.assertIsInstance(getattr(elements1, key), np.datetime64, f"Bad key: {key}")

        elements2 = space.rv_2_oe(self.r2, self.v2, mu=space.MU_EARTH)
        self.assertEqual(elements2.a, self.a2)

    def test_vectorized(self) -> None:
        r = np.column_stack((self.r1, self.r2))
        v = np.column_stack((self.v1, self.v2))
        mu = np.array([1.0, space.MU_EARTH])
        elements = space.rv_2_oe(r, v, mu=mu)
        exp_a = np.array([self.a1, self.a2])
        np.testing.assert_array_equal(elements.a, exp_a)

    def test_zeros(self) -> None:
        r0 = np.zeros(3)
        v0 = np.zeros(3)
        # fmt: off
        exp1            = space.Elements(1)
        exp1.a          = 0.0
        exp1.e          = 0.0
        exp1.i          = 0.0
        exp1.W          = 0.0
        exp1.w          = 0.0
        exp1.vo         = 0.0
        exp1.p          = 0.0
        exp1.uo         = 0.0
        exp1.P          = 0.0
        exp1.lo         = 0.0
        exp1.T          = 0.0
        exp1.type       = space.OrbitType.elliptic
        exp1.equatorial = True
        exp1.circular   = True
        exp1.t          = NP_NAT
        exp2            = space.Elements(1)
        exp2.a          = np.inf
        exp2.e          = 1.0
        exp2.i          = 0.0
        exp2.W          = 0.0
        exp2.w          = np.pi
        exp2.vo         = np.pi
        exp2.p          = 0.0
        exp2.uo         = 0.0
        exp2.P          = np.pi
        exp2.lo         = 0.0
        exp2.T          = np.inf
        exp2.type       = space.OrbitType.elliptic
        exp2.equatorial = True
        exp2.circular   = False
        exp2.t          = NP_NAT
        # fmt: on
        oe1 = space.rv_2_oe(r0, self.v1)
        self.assertEqual(oe1, exp1)
        oe2 = space.rv_2_oe(self.r1, v0)
        self.assertEqual(oe2, exp2)
        oe3 = space.rv_2_oe(r0, v0)
        self.assertEqual(oe3, exp1)
        exp4 = exp1.combine(exp2).combine(exp1)
        oe4 = space.rv_2_oe(np.column_stack((r0, self.r1, r0)), np.column_stack((self.v1, v0, v0)))
        self.assertEqual(oe4, exp4)

    def test_nans1(self) -> None:
        oe = space.rv_2_oe(np.full(3, np.nan), np.full(3, np.nan))
        self.assertTrue(np.isnan(oe.a))

    def test_nans2(self) -> None:
        r = np.column_stack((self.r1, self.r2, np.full(3, np.nan)))
        v = np.column_stack((self.v1, self.v2, np.full(3, np.nan)))
        mu = np.array([1.0, space.MU_EARTH, space.MU_EARTH])
        elements = space.rv_2_oe(r, v, mu=mu)
        exp_a = np.array([self.a1, self.a2, np.nan])
        np.testing.assert_array_equal(elements.a, exp_a)

    def test_orbit_types(self) -> None:
        # speeds of 1, 2 and 3 at periapsis with r = 2 and mu = 4, where escape velocity is exactly 2
        r = np.tile(np.array([[2.0], [0.0], [0.0]]), (1, 3))
        v = np.array([[0.0, 0.0, 0.0], [1.5, 2.0, 3.0], [0.0, 0.0, 0.0]])
        elements = space.rv_2_oe(r, v, mu=4.0)
        exp_type = [space.OrbitType.elliptic, space.OrbitType.parabolic, space.OrbitType.hyperbolic]
        np.testing.assert_array_equal(elements.type, exp_type)
        # e = r*v**2/mu - 1, and a = r/(1-e)
        np.testing.assert_allclose(elements.e, [0.125, 1.0, 3.5], rtol=1e-14)
        np.testing.assert_allclose(elements.a, [2.0 / 0.875, np.inf, -0.8], rtol=1e-14)
        np.testing.assert_allclose(elements.p, [2.25, 4.0, 9.0], rtol=1e-14)
        np.testing.assert_allclose(elements.T, [np.pi * (2.0 / 0.875) ** 1.5, np.nan, np.nan], rtol=1e-14)

    def test_equatorial(self) -> None:
        # without a node, the argument of periapsis is measured from the x axis in the direction of motion
        for direction, i in ((1.0, 0.0), (-1.0, np.pi)):
            for w in (0.0, 0.5, 2.0, np.pi, 4.0, 6.0):
                with self.subTest(i=i, w=w):
                    r = np.array([np.cos(w), direction * np.sin(w), 0.0])
                    v = 1.1 * np.array([-np.sin(w), direction * np.cos(w), 0.0])
                    elements = space.rv_2_oe(r, v)
                    self.assertTrue(elements.equatorial)
                    self.assertAlmostEqual(elements.i, i, 14)  # type: ignore[misc]
                    self.assertAlmostEqual(elements.e, 0.21, 14)  # type: ignore[misc]
                    self.assertAlmostEqual(elements.w, w, 7)  # type: ignore[misc]
                    r2, v2 = space.oe_2_rv(elements)
                    np.testing.assert_allclose(r2, r, rtol=0.0, atol=1e-7)
                    np.testing.assert_allclose(v2, v, rtol=0.0, atol=1e-7)

    def test_circular(self) -> None:
        # without a periapsis, the true anomaly is measured from the node (or the x axis if also equatorial)
        W = 1.0
        angles = np.array([0.0, 0.5, 2.0, np.pi, 4.0, 6.0])
        for i in (0.0, 0.7, np.pi / 2, 2.5, np.pi):
            with self.subTest(i=i):
                node = np.array([1.0, 0.0, 0.0]) if i in {0.0, np.pi} else np.array([np.cos(W), np.sin(W), 0.0])
                pole = np.array([np.sin(i) * np.sin(W), -np.sin(i) * np.cos(W), np.cos(i)])
                if i in {0.0, np.pi}:
                    pole = np.array([0.0, 0.0, np.cos(i)])
                side = np.cross(pole, node)
                r = 2.0 * (np.outer(node, np.cos(angles)) + np.outer(side, np.sin(angles)))
                v = np.sqrt(0.5) * (np.outer(side, np.cos(angles)) - np.outer(node, np.sin(angles)))
                elements = space.rv_2_oe(r, v)
                np.testing.assert_array_equal(elements.circular, True)
                np.testing.assert_array_equal(elements.w, 0.0)
                np.testing.assert_allclose(elements.vo, angles, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(elements.uo, angles, rtol=0.0, atol=1e-12)
                r2, v2 = space.oe_2_rv(elements)
                np.testing.assert_allclose(r2, r, rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(v2, v, rtol=0.0, atol=1e-12)
                # single orbit
                element = space.rv_2_oe(r[:, 4], v[:, 4])
                self.assertAlmostEqual(element.vo, 4.0, 12)  # type: ignore[misc]

    def test_degrees(self) -> None:
        r = np.array([-0.8, 0.6, 0.5])
        v = np.array([-0.4, -0.8, 0.6])
        elements1 = space.rv_2_oe(r, v)
        elements2 = space.rv_2_oe(r, v, unit=True)
        for key in self.floats:
            factor = 180.0 / np.pi if key in {"i", "W", "w", "vo", "uo", "P", "lo"} else 1.0
            np.testing.assert_allclose(getattr(elements2, key), factor * getattr(elements1, key), rtol=1e-14, err_msg=key)


# %% aerospace.oe_2_rv
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_aerospace_oe_2_rv(unittest.TestCase):
    r"""
    Tests the aerospace.oe_2_rv function with the following cases:
        Nominal
        Vectorized
        Perifocal frame
        Degrees
        Zeros
        Round-trip
    """

    def setUp(self) -> None:
        # fmt: off
        self.r             = np.array([-0.8, 0.6, 0.5])
        self.v             = np.array([-0.4, -0.8, 0.6])
        self.oe            = space.Elements(1)
        self.oe.a          = 1.590193260353663
        self.oe.e          = 0.3169963595807386
        self.oe.i          = 0.7439637316462275
        self.oe.W          = 1.923786714621807
        self.oe.w          = 0.229262256060102
        self.oe.vo         = 0.4920582123765659
        self.oe.p          = 1.4304000000000001
        self.oe.uo         = 0.7213204684366679
        self.oe.P          = 2.153048970681909
        self.oe.lo         = 2.645107183058475
        self.oe.T          = 12.599541202147304
        self.oe.type       = space.OrbitType.elliptic
        self.oe.equatorial = False
        self.oe.circular   = False
        self.oe.t          = NP_NAT
        # fmt: on

    def test_nominal(self) -> None:
        r, v = space.oe_2_rv(self.oe)
        np.testing.assert_array_almost_equal(r, self.r, 14)
        np.testing.assert_array_almost_equal(v, self.v, 14)

    def test_vectorized(self) -> None:
        # includes elliptic and hyperbolic orbits, with every angle in a different quadrant
        mu = 2.0
        oe = space.Elements(4)
        oe.a = np.array([1.0, 2.0, 5.0, -3.0])
        oe.e = np.array([0.0, 0.3, 0.8, 1.5])
        oe.i = np.array([0.1, 1.0, 2.0, 3.0])
        oe.W = np.array([0.5, 2.0, 4.0, 5.5])
        oe.w = np.array([5.5, 4.0, 2.0, 0.5])
        oe.vo = np.array([1.0, 2.0, 4.0, 1.5])
        r, v = space.oe_2_rv(oe, mu=mu)
        self.assertEqual(r.shape, (3, 4))
        self.assertEqual(v.shape, (3, 4))
        for i in range(4):
            r1, v1 = space.oe_2_rv(oe[i], mu=mu)
            np.testing.assert_allclose(r[:, i], r1, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(v[:, i], v1, rtol=0.0, atol=1e-14)
        # check independently using the orbit equation, the vis-viva equation and the angular momentum
        p = oe.a * (1.0 - oe.e**2)
        r_mag = np.sqrt(np.sum(r**2, axis=0))
        np.testing.assert_allclose(r_mag, p / (1.0 + oe.e * np.cos(oe.vo)), rtol=1e-14)
        np.testing.assert_allclose(np.sum(v**2, axis=0), mu * (2.0 / r_mag - 1.0 / oe.a), rtol=1e-13)
        np.testing.assert_allclose(np.sum(r * v, axis=0) / r_mag, np.sqrt(mu / p) * oe.e * np.sin(oe.vo), atol=1e-14)
        pole = np.vstack([np.sin(oe.i) * np.sin(oe.W), -np.sin(oe.i) * np.cos(oe.W), np.cos(oe.i)])
        np.testing.assert_allclose(np.cross(r.T, v.T).T, np.sqrt(mu * p) * pole, rtol=0.0, atol=1e-13)
        # height above the equator from the argument of latitude
        np.testing.assert_allclose(r[2, :] / r_mag, np.sin(oe.i) * np.sin(oe.w + oe.vo), rtol=0.0, atol=1e-14)

    def test_perifocal(self) -> None:
        r, v, r_PQW, v_PQW, quat = space.oe_2_rv(self.oe, return_PQW=True)
        np.testing.assert_allclose(r, self.r, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(v, self.v, rtol=0.0, atol=1e-14)
        r_mag = np.sqrt(np.sum(self.r**2))
        exp = r_mag * np.array([np.cos(self.oe.vo), np.sin(self.oe.vo), 0.0])
        np.testing.assert_allclose(r_PQW, exp, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(space.quat_times_vector(quat, r_PQW), self.r, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(space.quat_times_vector(quat, v_PQW), self.v, rtol=0.0, atol=1e-14)
        # vectorized
        out = space.oe_2_rv(self.oe.combine(self.oe), return_PQW=True)
        for value, exp in zip(out, (r, v, r_PQW, v_PQW, quat)):
            np.testing.assert_allclose(value, np.column_stack((exp, exp)), rtol=0.0, atol=1e-14)

    def test_degrees(self) -> None:
        for key in ("i", "W", "w", "vo"):
            setattr(self.oe, key, np.rad2deg(getattr(self.oe, key)))
        r, v = space.oe_2_rv(self.oe, unit=True)
        np.testing.assert_allclose(r, self.r, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(v, self.v, rtol=0.0, atol=1e-14)

    def test_zeros(self) -> None:
        # fmt: off
        r0             = np.zeros(3)
        v0             = np.zeros(3)
        r1             = np.array([1.0, 0.0, 0.0])
        v1             = np.array([0.0, np.sqrt(2), 0.0])
        oe1            = space.Elements(1)
        oe1.a          = 0.0
        oe1.e          = 0.0
        oe1.i          = 0.0
        oe1.W          = 0.0
        oe1.w          = 0.0
        oe1.vo         = 0.0
        oe1.p          = 0.0
        oe1.uo         = 0.0
        oe1.P          = 0.0
        oe1.lo         = 0.0
        oe1.T          = 0.0
        oe1.type       = space.OrbitType.elliptic
        oe1.equatorial = True
        oe1.circular   = True
        oe1.t          = NP_NAT
        oe2            = space.Elements(1)
        oe2.a          = np.inf
        oe2.e          = 1.0
        oe2.i          = 0.0
        oe2.W          = 0.0
        oe2.w          = 0.0  # np.pi
        oe2.vo         = 0.0  # np.pi
        oe2.p          = 2.0  # 0.0
        oe2.uo         = 0.0
        oe2.P          = 0.0  # np.pi
        oe2.lo         = 0.0
        oe2.T          = np.inf
        oe2.type       = space.OrbitType.parabolic
        oe2.equatorial = True
        oe2.circular   = False
        oe2.t          = NP_NAT
        # fmt: on
        r, v = space.oe_2_rv(oe1)
        np.testing.assert_array_equal(r, r0)
        np.testing.assert_array_equal(v, v0)
        r, v = space.oe_2_rv(oe2)
        np.testing.assert_array_equal(r, r1)
        np.testing.assert_array_equal(v, v1)

    def test_round_trip(self) -> None:
        angles = [0.0, np.pi / 4, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi - 0.01]
        incs = [0.001, 1 / 360, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
        grid = np.meshgrid([0.1, 0.9, 1.0, 2.0, 10.0], [0.01, 0.1, 0.5, 0.999], incs, angles, angles, angles)
        oe = space.Elements(grid[0].size)
        oe.a, oe.e, oe.i, oe.W, oe.w, oe.vo = (x.ravel() for x in grid)
        r, v = space.oe_2_rv(oe)
        oe2 = space.rv_2_oe(r, v)
        for key in ("a", "e", "i", "W", "w", "vo"):
            np.testing.assert_array_almost_equal(getattr(oe2, key), getattr(oe, key), err_msg=f"{key} is different")
        np.testing.assert_array_equal(oe2.type, space.OrbitType.elliptic)


# %% aerospace.advance_true_anomaly
@unittest.skipIf(not HAVE_NUMPY or not HAVE_SCIPY, "Skipping due to missing numpy/scipy dependency.")
class Test_aerospace_advance_true_anomaly(unittest.TestCase):
    r"""
    Tests the aerospace.advance_true_anomaly function with the following cases:
        Scalar
        Vector
        Broadcast
    """

    def test_scalar(self) -> None:
        a = 7e6
        e = 0.0
        vo = 0.0
        mu = 3.9863e14
        time = 600.0
        nu = space.advance_true_anomaly(a, e, vo, mu, time)
        exp = 0.6468285491624978  # TODO: get independent value for this
        self.assertAlmostEqual(nu, exp, places=12)  # type: ignore[misc]

    def test_vectors(self) -> None:
        a = np.array([7e6, 7e6])
        e = np.array([0.0, 0.0])
        vo = np.array([0.0, 0.0])
        mu = 3.9863e14
        time = np.array([600.0, 1200.0])
        nu = space.advance_true_anomaly(a, e, vo, mu, time)
        exp = np.array([0.6468285491624978, 1.2936570983249953])  # TODO: get independent value for this
        np.testing.assert_array_almost_equal(nu, exp, decimal=12)

    def test_broadcast(self) -> None:
        a = 7e6
        e = 0.05
        vo = 0.0
        mu = 3.9863e14
        time = np.array([600.0, 1200.0])
        nu = space.advance_true_anomaly(a, e, vo, mu, time)
        exp = np.array([0.7102081375602196, 1.391357530431637])  # TODO: get independent value for this
        np.testing.assert_array_almost_equal(nu, exp, decimal=12)

    def test_parabolic(self) -> None:
        a = 1.0
        e = 1.0
        vo = 0.5
        mu = 1.0
        time = np.array([0.5, 1.0])
        nu = space.advance_true_anomaly(a, e, vo, mu, time)
        exp = np.array([1.533214210431, 1.888603494568])
        np.testing.assert_array_almost_equal(nu, exp, decimal=12)

    def test_parabolic2(self) -> None:
        a = 2.0 * (6378e3 + 300e3)
        e = 1.0
        vo = -0.5235987755982988  # (-30.0 deg)
        mu = 3.986004418e14
        time = 200.0
        nu = space.advance_true_anomaly(a, e, vo, mu, time)
        exp = -0.219717424647
        np.testing.assert_array_almost_equal(nu, exp, decimal=12)

    def test_mixed_types(self) -> None:
        with self.assertRaises(ValueError) as context:
            space.advance_true_anomaly(1.0, np.array([0.5, 1.5]), 0.0, 1.0, 1.0)
        self.assertEqual(str(context.exception), "All of the orbits must be the same type, but got eccentricities: [0.5 1.5]")

    def test_hyperbolic(self) -> None:
        a = -7e6
        e = 1.5
        vo = 0.25
        mu = 3.9863e14
        time = np.array([600.0, 1200.0])
        nu = space.advance_true_anomaly(a, e, vo, mu, time)
        exp = np.array([1.5626931229791183, 1.8419748500022306])  # TODO: get independent value for this
        np.testing.assert_array_almost_equal(nu, exp, decimal=12)

    @unittest.skipIf(not HAVE_SCIPY, "Skipping due to missing scipy dependency.")
    def test_hyperbolic_integrated(self) -> None:
        # compare to numerically integrating the two-body motion, both before and long after periapsis
        a = -1e7
        mu = 3.986e14
        time = np.array([60.0, 600.0, 3600.0, 12000.0, 86400.0])

        def _two_body(_: float, y: NDArray[np.floating]) -> NDArray[np.floating]:
            return np.hstack([y[2:], -mu * y[:2] / np.hypot(y[0], y[1]) ** 3])

        for e in (1.2, 1.5, 3.0):
            for vo in (-1.0, 0.0, 0.5):
                with self.subTest(e=e, vo=vo):
                    p = a * (1.0 - e**2)
                    r = p / (1.0 + e * np.cos(vo))
                    v = np.sqrt(mu / p)
                    start = [r * np.cos(vo), r * np.sin(vo), -v * np.sin(vo), v * (e + np.cos(vo))]
                    out = solve_ivp(_two_body, (0.0, time[-1]), start, t_eval=time, rtol=1e-11, atol=1e-6)
                    exp = np.arctan2(out.y[1], out.y[0])
                    nu = space.advance_true_anomaly(a, e, vo, mu, time)
                    err = np.mod(nu - exp + np.pi, 2.0 * np.pi) - np.pi
                    np.testing.assert_allclose(err, 0.0, rtol=0.0, atol=1e-8)


# %% aerospace.advance_elements
@unittest.skipIf(not HAVE_NUMPY or not HAVE_SCIPY, "Skipping due to missing numpy/scipy dependency.")
class Test_aerospace_advance_elements(unittest.TestCase):
    r"""
    Tests the aerospace.advance_elements function with the following cases:
        Scalar
        Vectorized
        Broadcast
    """

    def test_scalar(self) -> None:
        elements = space.Elements(1)
        elements.a = 7e6
        elements.e = 0.0
        elements.i = space.PI / 4
        elements.W = 0.0
        elements.w = 0.0
        elements.vo = 0.0
        elements.t = np.datetime64("2023-06-01T00:00:00")
        elements.type = space.OrbitType.elliptic
        elements.equatorial = True
        elements.circular = True
        mu = 3.9863e14
        time = 600.0
        exp_elements = copy.copy(elements)
        exp_elements.vo = 0.6468285491624978
        exp_elements.t = np.datetime64("2023-06-01T00:10:00")
        new_elements = space.advance_elements(elements, mu, time)
        self.assertEqual(new_elements, exp_elements)

    def test_vectorized(self) -> None:
        r = np.column_stack(([1.0, 0.2, 0.3], [1.0, 0.0, 0.1]))
        v = np.column_stack(([0.1, 1.0, 0.4], [0.0, 1.05, 0.0]))
        elements = space.rv_2_oe(r, v)
        elements.t = np.full(2, np.datetime64("2023-06-01T00:00:00", "ns"))
        # after a full period, everything but the time should be the same
        new_elements = space.advance_elements(elements, 1.0, elements.T)
        for key in ("a", "e", "i", "W", "w"):
            np.testing.assert_array_equal(getattr(new_elements, key), getattr(elements, key))
        for key in ("vo", "uo", "lo"):
            err = np.mod(getattr(new_elements, key) - getattr(elements, key) + np.pi, 2 * np.pi) - np.pi
            np.testing.assert_allclose(err, 0.0, rtol=0.0, atol=1e-10, err_msg=key)
        np.testing.assert_allclose((new_elements.t - elements.t) / np.timedelta64(1, "s"), elements.T, rtol=1e-8)
        # compare against integrating the equations of motion with small steps
        time = 1.5
        new_elements = space.advance_elements(elements, 1.0, time)
        r2, v2 = space.oe_2_rv(new_elements)
        # the angles from the new position should agree with the advanced ones
        exp = space.rv_2_oe(r2, v2)
        for key in ("vo", "uo", "lo"):
            np.testing.assert_allclose(getattr(new_elements, key), getattr(exp, key), rtol=0.0, atol=1e-7, err_msg=key)
        for i in range(2):
            out = solve_ivp(
                lambda _, y: np.hstack([y[3:], -y[:3] / np.sum(y[:3] ** 2) ** 1.5]),
                (0.0, time),
                np.hstack((r[:, i], v[:, i])),
                rtol=1e-11,
                atol=1e-12,
            )
            np.testing.assert_allclose(np.hstack((r2[:, i], v2[:, i])), out.y[:, -1], rtol=0.0, atol=1e-8)

    def test_broadcast(self) -> None:
        # one orbit at multiple times
        elements = space.rv_2_oe(np.array([1.0, 0.2, 0.3]), np.array([0.1, 1.0, 0.4]))
        elements.t = np.datetime64("2023-06-01T00:00:00", "ns")
        time = np.array([0.0, 1.0, 2.0])
        new_elements = space.advance_elements(elements, 1.0, time)
        assert isinstance(new_elements.vo, np.ndarray)
        for i in range(3):
            exp = space.advance_true_anomaly(elements.a, elements.e, elements.vo, 1.0, time[i])
            self.assertAlmostEqual(new_elements.vo[i], exp, 12)
        np.testing.assert_array_equal(new_elements.a, np.full(3, elements.a))
        np.testing.assert_allclose((new_elements.t - elements.t) / np.timedelta64(1, "s"), time, atol=1e-8)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
