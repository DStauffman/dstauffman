r"""
Test file for the `multipass` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in December 2018.

"""

# %% Imports
from __future__ import annotations

import importlib.util
from multiprocessing.pool import ThreadPool
import pickle
import traceback
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

from slog import LogLevel

import dstauffman as dcs

if dcs.HAVE_NUMPY:
    import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _N = NDArray[np.floating]


# %% Supporting functions
def _model_wrapper(x: _N | None, y: _N | None) -> _N:
    if x is None:
        raise ValueError("Bad value for x")
    if y is None:
        raise RuntimeError("Bad value for y")  # pragma: no cover
    return x + np.sin(x) + np.cos(y * 2)


def _raise_error(x: float) -> float:
    if x < 0:
        raise ValueError(f"Bad value of {x}")
    return 2 * x


def _wrapped_model(x: float) -> float | dcs.MultipassExceptionWrapper:
    try:
        return _raise_error(x)
    except ValueError as ee:
        return dcs.MultipassExceptionWrapper(ee)


# %% MultipassExceptionWrapper
class Test_MultipassExceptionWrapper(unittest.TestCase):
    r"""
    Tests the MultipassExceptionWrapper class with the following cases:
        Re-raise with the original traceback
        Not currently handling an exception
        Pickling
        Within parfor_wrapper (raised and ignored, with and without parallelization)
    """

    def _check_re_raise(self, wrapper: dcs.MultipassExceptionWrapper) -> None:
        # Note: can't use assertRaises, as it removes the traceback from the exception that it saves
        try:
            wrapper.re_raise()
        except ValueError as ee:
            message = str(ee)
            names = [frame.name for frame in traceback.extract_tb(ee.__traceback__)]
        else:
            self.fail("The exception was not raised.")
        self.assertEqual(message, "Bad value of -1")
        # the traceback should still show where the error originally happened
        self.assertEqual(names[-2:], ["_wrapped_model", "_raise_error"])

    def test_re_raise(self) -> None:
        wrapper = _wrapped_model(-1)
        assert isinstance(wrapper, dcs.MultipassExceptionWrapper)
        self.assertIsInstance(wrapper.ee, ValueError)
        self.assertIsNotNone(wrapper.tb)
        self._check_re_raise(wrapper)

    def test_no_active_exception(self) -> None:
        error = ValueError("Never raised")
        wrapper = dcs.MultipassExceptionWrapper(error)
        self.assertIsNone(wrapper.tb)
        with self.assertRaises(ValueError) as context:
            wrapper.re_raise()
        self.assertIs(context.exception, error)

    @unittest.skipIf(importlib.util.find_spec("tblib") is None, "Skipping due to missing tblib dependency.")
    def test_pickle(self) -> None:
        wrapper = pickle.loads(pickle.dumps(_wrapped_model(-1)))  # noqa: S301
        self._check_re_raise(wrapper)

    def test_parfor_raises(self) -> None:
        with self.assertRaises(ValueError) as context:
            dcs.parfor_wrapper(_wrapped_model, ((1,), (-1,), (2,)), use_parfor=False)
        self.assertEqual(str(context.exception), "Bad value of -1")

    def test_parfor_ignored(self) -> None:
        with self.assertLogs("dstauffman.multipass", level=LogLevel.L6) as logs:
            results = dcs.parfor_wrapper(_wrapped_model, ((1,), (-1,), (2,)), use_parfor=False, ignore_errors=True)
        self.assertEqual(results, [2, 4])
        self.assertEqual(logs.records[0].getMessage(), "There were 1 error(s) in the processing.")
        self.assertIn("Error 1: Bad value of -1", logs.records[1].getMessage())
        self.assertIn("_raise_error", logs.records[1].getMessage())

    def test_parallel_raises(self) -> None:
        # Note: use threads, as starting processes is slow, and test_parallel_ignored already does that
        with (
            patch("dstauffman.multipass.multiprocessing.cpu_count", return_value=2),
            patch("dstauffman.multipass.multiprocessing.get_context") as mock_context,
            self.assertRaises(ValueError) as context,
        ):
            mock_context.return_value.Pool = ThreadPool
            dcs.parfor_wrapper(_wrapped_model, ((1,), (-1,), (2,)), use_parfor=True, max_cores=2)
        self.assertEqual(str(context.exception), "Bad value of -1")

    @unittest.skipIf(importlib.util.find_spec("tblib") is None, "Skipping due to missing tblib dependency.")
    def test_parallel_ignored(self) -> None:
        with self.assertLogs("dstauffman.multipass", level=LogLevel.L6) as logs:
            results = dcs.parfor_wrapper(_wrapped_model, ((1,), (-1,), (2,)), use_parfor=True, max_cores=2, ignore_errors=True)
        self.assertEqual(results, [2, 4])
        self.assertIn("_raise_error", logs.records[1].getMessage())


# %% parfor_wrapper
@unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_parfor_wrapper(unittest.TestCase):
    r"""
    Tests the parfor_wrapper function with the following cases:
        Nominal
    """

    def setUp(self) -> None:
        self.temp = np.linspace(0, 2 * np.pi)
        self.args = (
            (self.temp.copy(), self.temp.copy()),
            (self.temp + 2 * np.pi, self.temp.copy()),
            (self.temp + 4 * np.pi, self.temp.copy()),
        )
        self.max_cores = 6

    def test_not_parallel(self) -> None:
        results = dcs.parfor_wrapper(_model_wrapper, self.args, use_parfor=False, max_cores=self.max_cores)
        np.testing.assert_array_equal(results[0], _model_wrapper(self.temp, self.temp))

    def test_parallel(self) -> None:
        results = dcs.parfor_wrapper(_model_wrapper, self.args, use_parfor=True, max_cores=self.max_cores)
        np.testing.assert_array_equal(results[0], _model_wrapper(self.temp, self.temp))

    def test_not_parallel_error(self) -> None:
        with self.assertRaises(ValueError) as context:
            dcs.parfor_wrapper(_model_wrapper, ((self.temp, self.temp), (None, None)), use_parfor=False)
        self.assertEqual(str(context.exception), "Bad value for x")

    def test_parallel_error(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            dcs.parfor_wrapper(_model_wrapper, ((self.temp, self.temp), (self.temp, None)), use_parfor=True, max_cores=2)
        self.assertEqual(str(context.exception), "Bad value for y")


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
