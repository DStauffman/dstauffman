r"""
Test file for the `repos` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in July 2019.

"""

# %% Imports
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from slog import capture_output, ReturnCodes

import dstauffman as dcs


# %% run_docstrings
class Test_run_docstrings(unittest.TestCase):
    r"""
    Tests the run_docstrings function with the following cases:
        No Failures
        With Failures
    """

    def test_no_failures(self) -> None:
        files = [dcs.get_tests_dir() / x for x in ("test_matlab.py", "test_repos.py")]
        verbose = False
        with patch("dstauffman.repos.doctest.testfile", return_value=(0, 0)) as mock_tester:
            return_code = dcs.run_docstrings(files, verbose)
        self.assertEqual(return_code, ReturnCodes.clean)
        mock_tester.assert_any_call(str(files[0]), report=True, verbose=verbose, module_relative=False)
        mock_tester.assert_called_with(str(files[1]), report=True, verbose=verbose, module_relative=False)

    def test_with_failures(self) -> None:
        files = [dcs.get_tests_dir() / x for x in ("test_matlab.py", "test_repos.py")]
        verbose = True
        with patch("dstauffman.repos.doctest.testfile", return_value=(1, 0)) as mock_tester, capture_output() as ctx:
            return_code = dcs.run_docstrings(files, verbose)
        lines = ctx.get_output().split("\n")
        self.assertEqual(return_code, ReturnCodes.test_failures)
        exp = f'Testing "{dcs.get_tests_dir().joinpath("test_matlab.py")}":'
        self.assertIn(exp, lines)
        exp = f'Testing "{dcs.get_tests_dir().joinpath("test_repos.py")}":'
        self.assertIn(exp, lines)
        mock_tester.assert_any_call(str(files[0]), report=True, verbose=verbose, module_relative=False)
        mock_tester.assert_called_with(str(files[1]), report=True, verbose=verbose, module_relative=False)


# %% run_unittests
class Test_run_unittests(unittest.TestCase):
    r"""
    Tests the run_unittests function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% run_pytests
@unittest.skipIf(not dcs.HAVE_PYTEST, "Skipping due to missing pytest dependency.")
class Test_run_pytests(unittest.TestCase):
    r"""
    Tests the run_pytests function with the following cases:
        With a display
        Without a display
        Without a display, but platform already specified
        Application already exists
        With Failures
        Without Qt
    """

    def setUp(self) -> None:
        self.folder = dcs.get_tests_dir()
        self.platform: str | None = None
        self.qapp = MagicMock()
        self.qapp.instance.return_value = None
        self.qapp.side_effect = self._save_platform

    def _save_platform(self, *args: object) -> MagicMock:
        # Qt only uses the platform when the application is created, so it must be set by then
        self.platform = os.environ.get("QT_QPA_PLATFORM")
        return MagicMock()

    def _run(self, *, display: bool, platform: str | None = None, exit_code: int = 0, have_qt: bool = True) -> int:
        # Note: setting the module to None causes an ImportError
        widgets = SimpleNamespace(QApplication=self.qapp) if have_qt else None
        with (
            patch.dict(os.environ),
            patch.dict(sys.modules, {"qtpy": MagicMock(), "qtpy.QtWidgets": widgets}),
            patch("dstauffman.repos._have_display", return_value=display),
            patch("pytest.main", return_value=exit_code) as mock_main,
        ):
            os.environ.pop("QT_QPA_PLATFORM", None)
            if platform is not None:
                os.environ["QT_QPA_PLATFORM"] = platform
            return_code = dcs.run_pytests(self.folder)
        mock_main.assert_called_once_with([str(self.folder), "-rfEsP"])
        return return_code

    def test_display(self) -> None:
        self.assertEqual(self._run(display=True), ReturnCodes.clean)
        self.qapp.assert_called_once()
        self.assertIsNone(self.platform)

    def test_no_display(self) -> None:
        self.assertEqual(self._run(display=False), ReturnCodes.clean)
        self.qapp.assert_called_once()
        self.assertEqual(self.platform, "offscreen")

    def test_no_display_with_platform(self) -> None:
        self._run(display=False, platform="minimal")
        self.assertEqual(self.platform, "minimal")

    def test_existing_application(self) -> None:
        self.qapp.instance.return_value = MagicMock()
        self._run(display=False)
        self.qapp.assert_not_called()
        self.qapp.instance.return_value.closeAllWindows.assert_called_once_with()

    def test_failures(self) -> None:
        self.assertEqual(self._run(display=True, exit_code=1), ReturnCodes.test_failures)

    def test_no_qt(self) -> None:
        self.assertEqual(self._run(display=False, have_qt=False), ReturnCodes.clean)
        self.qapp.assert_not_called()


# %% run_coverage
class Test_run_coverage(unittest.TestCase):
    r"""
    Tests the run_coverage function with the following cases:
        TBD
    """

    pass  # TODO: write this


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
