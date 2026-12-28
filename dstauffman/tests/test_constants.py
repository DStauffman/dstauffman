r"""
Test file for the `constants` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in March 2015.

"""

# %% Imports
import importlib.util
import os
import subprocess
import sys
import unittest

import dstauffman as dcs

if dcs.HAVE_NUMPY:
    import numpy as np


# %% Classes for testing
class Test_all_values(unittest.TestCase):
    r"""Tests all the constant values in the module."""

    def setUp(self) -> None:
        self.ints: list[str] = ["INT_TOKEN", "NP_INT64_PER_SEC"]
        self.strs: list[str] = ["NP_DATETIME_FORM", "NP_DATETIME_UNITS", "NP_TIMEDELTA_FORM"]
        self.bool: list[str] = [
            "HAVE_COVERAGE",
            "HAVE_DS",
            "HAVE_H5PY",
            "HAVE_KERAS",
            "HAVE_MPL",
            "HAVE_NUMPY",
            "HAVE_PANDAS",
            "HAVE_PYTEST",
            "HAVE_SCIPY",
            "IS_WINDOWS",
        ]
        self.xtra: list[str] = ["NP_ONE_DAY", "NP_ONE_HOUR", "NP_ONE_MINUTE", "NP_ONE_SECOND", "ZERO_NP_SECONDS"]
        self.nats: list[str] = ["NP_NAT", "NP_DATETIME_MIN", "NP_DATETIME_MAX"]
        self.master = set(self.ints) | set(self.strs) | set(self.bool) | set(self.xtra) | set(self.nats)

    def test_values(self) -> None:
        # confirm that all the expected values exist and have the correct type
        for key in self.ints:
            self.assertTrue(isinstance(getattr(dcs, key), int), f"Problem with {key}")
        for key in self.strs:
            self.assertTrue(isinstance(getattr(dcs, key), str), f"Problem with {key}")
        for key in self.bool:
            self.assertTrue(isinstance(getattr(dcs, key), bool), f"Problem with {key}")
        for key in self.xtra:
            if dcs.HAVE_NUMPY:
                self.assertTrue(isinstance(getattr(dcs, key), np.timedelta64), f"Problem with {key}")
            else:
                self.assertIsNone(getattr(dcs, key), f"Problem with {key}")
        for key in self.nats:
            if dcs.HAVE_NUMPY:
                self.assertTrue(isinstance(getattr(dcs, key), np.datetime64), f"Problem with {key}")
            else:
                self.assertIsNone(getattr(dcs, key), f"Problem with {key}")

    @unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
    def test_np_times(self) -> None:
        self.assertEqual(dcs.NP_ONE_SECOND.astype(np.int64), 10**9)
        self.assertEqual(dcs.NP_ONE_MINUTE.astype(np.int64), 60 * 10**9)
        self.assertEqual(dcs.NP_ONE_HOUR.astype(np.int64), 3600 * 10**9)
        self.assertEqual(dcs.NP_ONE_DAY.astype(np.int64), 86400 * 10**9)
        self.assertTrue(np.isnat(dcs.NP_NAT))

    def test_missing(self) -> None:
        for field in vars(dcs.constants):
            if field.isupper():
                self.assertTrue(field in self.master, f"Test is missing: {field}")


# %% JAX_LOGGING_LEVEL
class Test_jax_logging_level(unittest.TestCase):
    r"""
    Tests the JAX_LOGGING_LEVEL environment variable with the following cases:
        Not specified
        Already specified
        Importing jax
    """

    @staticmethod
    def _run(code: str, level: str | None = None) -> str:
        # Note: must use a new process, as this is only set when first importing the library
        env = {key: value for key, value in os.environ.items() if key != "JAX_LOGGING_LEVEL"}
        env["PYTHONPATH"] = os.pathsep.join(x for x in sys.path if x)
        if level is not None:
            env["JAX_LOGGING_LEVEL"] = level
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)  # noqa: S603
        return result.stdout.strip()

    def test_not_specified(self) -> None:
        self.assertEqual(self._run("import dstauffman, os; print(os.environ['JAX_LOGGING_LEVEL'])"), "INFO")

    def test_already_specified(self) -> None:
        self.assertEqual(self._run("import dstauffman, os; print(os.environ['JAX_LOGGING_LEVEL'])", "ERROR"), "ERROR")

    @unittest.skipIf(importlib.util.find_spec("jax") is None, "Skipping due to missing jax dependency.")
    def test_jax(self) -> None:
        self.assertEqual(self._run("import dstauffman, jax; print(jax.config.jax_logging_level)"), "INFO")


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
