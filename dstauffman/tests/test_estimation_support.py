r"""
Test file for the `support` module of the "dstauffman.estimation" library.

Notes
-----
#.  Written by David C. Stauffer in May 2015.
#.  Incorporated into dstauffman by David C. Stauffer in July 2020.

"""

# %% Imports
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TYPE_CHECKING
import unittest

from dstauffman import Frozen, HAVE_NUMPY
import dstauffman.estimation as estm

if HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _I = NDArray[np.int_]
    _N = NDArray[np.floating]


# %% Classes - _Config
class _Config(Frozen):
    r"""
    High level model configuration parameters.

    Examples
    --------
    >>> from dstauffman.tests.test_estimation_support import _Config
    >>> config = _Config()

    """

    def __init__(self) -> None:
        # log level for how much information to display while running
        self.log_level: int = logging.INFO

        # output folder/files
        self.output_folder: Path | None = None
        self.output_results: Path | None = Path("results_model.hdf5")
        self.output_params: Path | None = Path("results_param.pkl")

        # Whether to save the final state information to disk
        self.save_final: bool = False

        # randomness
        self.repeatable_randomness: bool = False
        self.repeatable_seed: int = 1000
        self.repeatable_offset: int = 0

        # parallelization
        self.use_parfor: bool = False
        self.max_cores: int = 4

        # default colormap
        self.colormap: str = "Paired"  #'Dark2' # 'YlGn' # 'gnuplot2' # 'cubehelix'


class _Model(Frozen):
    r"""
    Example model parameters.

    Examples
    --------
    >>> from dstauffman.tests.test_estimation_support import _Model
    >>> model = _Model()

    """

    def __init__(self) -> None:
        self.field1: int = 1
        self.field2: _I | list[int] = np.array([1, 2, 3]) if HAVE_NUMPY else [1, 2, 3]
        self.field3: dict[str, int | float | _N | list[float]] = (
            {"a": 5, "b": np.array([1.5, 2.5, 10.0])} if HAVE_NUMPY else {"a": 5, "b": [1.5, 2.5, 10.0]}
        )
        self.field4: dict[str, Any] = {}
        self.field4["new"] = np.array([3, 4, 5]) if HAVE_NUMPY else [3, 4, 5]
        self.field4["old"] = "4 - 6"


# %% Classes - _Parameters
class _Parameters(Frozen):
    r"""
    Example wrapper parameters master class.

    Examples
    --------
    >>> from dstauffman.tests.test_estimation_support import _Parameters
    >>> param = _Parameters()

    """

    def __init__(self) -> None:
        self.config = _Config()
        self.model = _Model()
        self.models: list[_Model] = [_Model(), _Model()]
        self.models[0].field1 = 100
        self.models[1].field1 = 200
        self.models[1].field2[2] = 300
        self.models[1].field3["a"] = 500.0
        self.models[1].field4["new"][1] = 444


# %% estimation.support._split_indices
class Test_estimation_support__split_indices(unittest.TestCase):
    r"""
    Tests the estimation.support._split_indices function with the following cases:
        No indices
        Integers
        Dictionary keys
        Mixed
    """

    def test_no_indices(self) -> None:
        self.assertEqual(estm.support._split_indices("field"), ("field", []))

    def test_integers(self) -> None:
        self.assertEqual(estm.support._split_indices("field[0]"), ("field", [0]))
        self.assertEqual(estm.support._split_indices("field[-1][2][30]"), ("field", [-1, 2, 30]))

    def test_keys(self) -> None:
        for part in ("field['a']", 'field["a"]', "field[a]"):
            with self.subTest(part=part):
                self.assertEqual(estm.support._split_indices(part), ("field", ["a"]))

    def test_mixed(self) -> None:
        self.assertEqual(estm.support._split_indices("field['a'][1]['b'][2]"), ("field", ["a", 1, "b", 2]))


# %% estimation.support._get_sub_level
class Test_estimation_support__get_sub_level(unittest.TestCase):
    r"""
    Tests the estimation.support._get_sub_level function with the following cases:
        Attribute
        Element of list or vector
        Dictionary key
        Element of vector within a dictionary
        Any number of indices
        Bad names
    """

    def setUp(self) -> None:
        self.param = _Parameters()
        self.model = self.param.models[1]

    def test_attribute(self) -> None:
        self.assertIs(estm.support._get_sub_level(self.param, "config"), self.param.config)
        self.assertEqual(estm.support._get_sub_level(self.model, "field1"), 200)

    def test_element(self) -> None:
        self.assertIs(estm.support._get_sub_level(self.param, "models[1]"), self.model)
        self.assertIs(estm.support._get_sub_level(self.param, "models[-2]"), self.param.models[0])
        self.assertEqual(estm.support._get_sub_level(self.model, "field2[2]"), 300)

    def test_dictionary(self) -> None:
        for part in ("field3['a']", 'field3["a"]', "field3[a]"):
            with self.subTest(part=part):
                self.assertEqual(estm.support._get_sub_level(self.model, part), 500.0)

    def test_dictionary_element(self) -> None:
        self.assertEqual(estm.support._get_sub_level(self.model, "field3['b'][1]"), 2.5)
        self.assertEqual(estm.support._get_sub_level(self.model, "field4['new'][1]"), 444)

    def test_multiple_indices(self) -> None:
        self.model.field4["matrix"] = [[1, 2, 3], [4, 5, 6]]
        self.model.field4["nested"] = [{"a": [[7, 8], [9, 10]]}]
        self.assertEqual(estm.support._get_sub_level(self.model, "field4['matrix'][1]"), [4, 5, 6])
        self.assertEqual(estm.support._get_sub_level(self.model, "field4['matrix'][1][2]"), 6)
        self.assertEqual(estm.support._get_sub_level(self.model, "field4['nested'][0]['a'][1][0]"), 9)

    def test_bad_names(self) -> None:
        for part, error in (
            ("bad_name", AttributeError),
            ("bad_name[0]", AttributeError),
            ("field2[3]", IndexError),
            ("field3['c']", KeyError),
            ("field3['b'][3]", IndexError),
            ("field1[0]", TypeError),
        ):
            with self.subTest(part=part), self.assertRaises(error):
                estm.support._get_sub_level(self.model, part)


# %% estimation.support._check_valid_param_name
class Test_estimation_support__check_valid_param_name(unittest.TestCase):
    r"""
    Tests the estimation.support._check_valid_param_name function with the following cases:
        Nominal
        Dictionary parameter
        Bad param name
        Bad attribute name
        Element of vector
    """

    param: _Parameters

    @classmethod
    def setUpClass(cls) -> None:
        cls.param = _Parameters()

    def test_nominal(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.config.log_level")
        self.assertTrue(is_valid)

    def test_dictionary(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.model.field3['a']")
        self.assertTrue(is_valid)

    def test_bad_name1(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "not_param.config.log_level")
        self.assertFalse(is_valid)

    def test_bad_name2(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.config.logless_level")
        self.assertFalse(is_valid)

    def test_vector_element(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.model.field2[1]")
        self.assertTrue(is_valid)

    def test_array_in_dict_name(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.model.field3['b'][2]")
        self.assertTrue(is_valid)
        is_valid = estm.support._check_valid_param_name(self.param, "param.model.field4['new'][0]")
        self.assertTrue(is_valid)

    def test_list_vector_element(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.models[0].field2[1]")
        self.assertTrue(is_valid)

    def test_list_array_in_dict_name(self) -> None:
        is_valid = estm.support._check_valid_param_name(self.param, "param.models[0].field3['b'][2]")
        self.assertTrue(is_valid)
        is_valid = estm.support._check_valid_param_name(self.param, "param.models[1].field4['new'][0]")
        self.assertTrue(is_valid)


# %% estimation.get_parameter
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_estimation_get_parameter(unittest.TestCase):
    r"""
    Tests the estimation.get_parameter function with the following cases:
        Nominal (covers four cases in one)
        Bad name
    """

    def setUp(self) -> None:
        self.values = [-100, -2, -3, 44.0]
        self.names = [
            "param.config.log_level",
            "param.models[0].field1",
            "param.models[1].field2[2]",
            "param.models[1].field3['b'][1]",
        ]
        self.param = _Parameters()
        self.param.config.log_level = self.values[0]  # type: ignore[assignment]
        self.param.models[0].field1 = self.values[1]  # type: ignore[assignment]
        self.param.models[1].field2[2] = self.values[2]  # type: ignore[call-overload]
        self.param.models[1].field3["b"][1] = self.values[3]  # type: ignore[index]

    def test_nominal(self) -> None:
        values = estm.get_parameter(self.param, self.names)
        np.testing.assert_array_almost_equal(values, self.values)

    def test_bad_name(self) -> None:
        with self.assertRaises(ValueError) as context:
            estm.get_parameter(self.param, [*self.names, "param.config.bad_name"])
        self.assertEqual(str(context.exception), 'Bad name "param.config.bad_name"')


# %% estimation.set_parameter
@unittest.skipIf(not HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_estimation_set_parameter(unittest.TestCase):
    r"""
    Tests the estimation.set_parameter function with the following cases:
        Nominal (covers four cases in one)
        Whole dictionary value
        Any number of indices
        Bad name
    """

    def setUp(self) -> None:
        self.orig = [20, 100, 300, 2.5]
        self.values = [-100, -2, -3, 44.0]
        self.names = [
            "param.config.log_level",
            "param.models[0].field1",
            "param.models[1].field2[2]",
            "param.models[1].field3['b'][1]",
        ]
        self.param = _Parameters()
        self.param.config.log_level = self.orig[0]  # type: ignore[assignment]
        self.param.models[0].field1 = self.orig[1]  # type: ignore[assignment]
        self.param.models[1].field2[2] = self.orig[2]  # type: ignore[call-overload]
        self.param.models[1].field3["b"][1] = self.orig[3]  # type: ignore[index]

    def test_nominal(self) -> None:
        values = estm.get_parameter(self.param, self.names)
        np.testing.assert_array_almost_equal(values, self.orig)
        estm.set_parameter(self.param, self.names, self.values)
        values = estm.get_parameter(self.param, self.names)
        np.testing.assert_array_almost_equal(values, self.values)

    def test_dictionary(self) -> None:
        estm.set_parameter(self.param, ["param.models[0].field3['a']"], [-5])
        self.assertEqual(self.param.models[0].field3["a"], -5)
        self.assertEqual(self.param.models[1].field3["a"], 500.0)

    def test_multiple_indices(self) -> None:
        # only the one element should change, and not the rest of its row
        field = self.param.models[1].field4
        field["matrix"] = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        field["nested"] = [{"a": [[7, 8], [9, 10]]}]
        names = ["param.models[1].field4['matrix'][1][2]", "param.models[1].field4['nested'][0]['a'][1][0]"]
        self.assertEqual(estm.get_parameter(self.param, names), [6.0, 9])
        estm.set_parameter(self.param, names, [-6.0, -9])
        self.assertEqual(estm.get_parameter(self.param, names), [-6.0, -9])
        np.testing.assert_array_equal(field["matrix"], np.array([[1.0, 2.0, 3.0], [4.0, 5.0, -6.0]]))
        self.assertEqual(field["nested"], [{"a": [[7, 8], [-9, 10]]}])

    def test_bad_name(self) -> None:
        with self.assertRaises(ValueError) as context:
            estm.set_parameter(self.param, ["param.config.bad_name"], [5])
        self.assertEqual(str(context.exception), 'Bad name "param.config.bad_name"')
        self.assertFalse(hasattr(self.param.config, "bad_name"))


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
