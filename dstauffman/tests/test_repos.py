r"""
Test file for the `repos` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in July 2019.

"""

# %% Imports
from __future__ import annotations

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, MagicMock, patch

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
        No Failures
        With Failures
        With Errors
        Verbose
        Bad Folder
    """

    def _run(self, assertion: str, *, verbose: bool = False) -> tuple[int, str]:
        # run a real test file, but clean up what importing it does to this process
        name = "test_dstauffman_temporary_example"
        text = f"import unittest\n\nclass Test_example(unittest.TestCase):\n    def test_one(self):\n        {assertion}\n"
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(sys, "path", sys.path.copy()),
            patch.object(sys, "dont_write_bytecode", True),
            redirect_stderr(io.StringIO()) as output,
        ):
            Path(folder).joinpath(name + ".py").write_text(text, encoding="utf-8")
            try:
                return_code = dcs.run_unittests(folder, verbose=verbose)
            finally:
                sys.modules.pop(name, None)
        self.assertIn("Ran 1 test", output.getvalue())
        return return_code, output.getvalue()

    def test_no_failures(self) -> None:
        return_code, output = self._run("self.assertTrue(True)")
        self.assertEqual(return_code, ReturnCodes.clean)
        self.assertNotIn("test_one", output)

    def test_with_failures(self) -> None:
        return_code, output = self._run("self.assertTrue(False)")
        self.assertEqual(return_code, ReturnCodes.test_failures)
        self.assertIn("FAILED (failures=1)", output)

    def test_with_errors(self) -> None:
        return_code, output = self._run("raise ValueError('Bad test')")
        self.assertEqual(return_code, ReturnCodes.test_failures)
        self.assertIn("FAILED (errors=1)", output)

    def test_verbose(self) -> None:
        return_code, output = self._run("self.assertTrue(True)", verbose=True)
        self.assertEqual(return_code, ReturnCodes.clean)
        self.assertIn("test_one", output)

    def test_bad_folder(self) -> None:
        with patch.object(sys, "path", sys.path.copy()), self.assertRaises(ImportError):
            dcs.run_unittests(str(dcs.get_tests_dir() / "nonexistent_folder"))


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
        Additional options
        In parallel (x2 - given number, all cores)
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
            patch("dstauffman.repos.have_display", return_value=display),
            patch("dstauffman.repos.pytest.main", return_value=exit_code) as mock_main,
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

    @patch("dstauffman.repos.pytest.main", return_value=0)
    def test_options(self, mock_main: MagicMock) -> None:
        self.assertEqual(dcs.run_pytests(self.folder, "-k", "name", plugins=[]), ReturnCodes.clean)
        mock_main.assert_called_once_with([str(self.folder), "-rfEsP", "-k", "name"], plugins=[])

    def test_parallel(self) -> None:
        expected = [str(self.folder), "-rfEsP", "-x", "-n", "4", "--dist", "loadfile"]
        for platform in (None, "minimal"):
            with (
                self.subTest(platform=platform),
                patch.dict(os.environ),
                patch.dict(sys.modules, {"qtpy": MagicMock(), "qtpy.QtWidgets": SimpleNamespace(QApplication=self.qapp)}),
                patch("dstauffman.repos.pytest.main", return_value=0) as mock_main,
            ):
                os.environ.pop("QT_QPA_PLATFORM", None)
                if platform is not None:
                    os.environ["QT_QPA_PLATFORM"] = platform
                self.assertEqual(dcs.run_pytests(self.folder, "-x", num_workers=4), ReturnCodes.clean)
                mock_main.assert_called_once_with(expected)
                # the other processes get this from the environment
                self.assertEqual(os.environ["QT_QPA_PLATFORM"], platform or "offscreen")

    @patch("dstauffman.repos.pytest.main", return_value=0)
    def test_one_worker(self, mock_main: MagicMock) -> None:
        # the same as not specifying the number of workers
        with patch.object(os.environ, "setdefault") as mock_environ:
            self.assertEqual(dcs.run_pytests(self.folder, "-x", num_workers=1), ReturnCodes.clean)
        mock_main.assert_called_once_with([str(self.folder), "-rfEsP", "-x"])
        self.assertNotIn(call("QT_QPA_PLATFORM", "offscreen"), mock_environ.mock_calls)

    @patch.dict(os.environ)
    @patch("dstauffman.repos.pytest.main", return_value=0)
    def test_all_cores(self, mock_main: MagicMock) -> None:
        self.assertEqual(dcs.run_pytests(self.folder, num_workers=-1), ReturnCodes.clean)
        mock_main.assert_called_once_with([str(self.folder), "-rfEsP", "-n", "auto", "--dist", "loadfile"])


# %% run_coverage
class Test_run_coverage(unittest.TestCase):
    r"""
    Tests the run_coverage function with the following cases:
        Nominal
        No report
        Specified coverage file
        With Failures
        No coverage tool
    """

    def setUp(self) -> None:
        self.folder = dcs.get_tests_dir()
        # Note: always use a fake coverage tool, as a real one would interfere with measuring the coverage of these tests
        self.calls = MagicMock()
        self.calls.run_pytests.return_value = ReturnCodes.clean
        self.cov = self.calls.Coverage.return_value

    def _run(self, *, have_coverage: bool = True, report: bool = True, cov_file: Path | None = None) -> int:
        with (
            patch("dstauffman.repos.HAVE_COVERAGE", have_coverage),
            patch("dstauffman.repos.Coverage", self.calls.Coverage, create=True),
            patch("dstauffman.repos.run_pytests", self.calls.run_pytests),
        ):
            return dcs.run_coverage(self.folder, report=report, cov_file=cov_file)

    def test_nominal(self) -> None:
        self.assertEqual(self._run(), ReturnCodes.clean)
        # the order matters, as the tests must be run while the coverage is being tracked
        config_file = dcs.get_root_dir().parent / "pyproject.toml"
        expected = [
            call.Coverage(data_file=str(self.folder / ".coverage"), config_file=str(config_file)),
            call.Coverage().start(),
            call.run_pytests(self.folder),
            call.Coverage().stop(),
            call.Coverage().save(),
            call.Coverage().html_report(directory=str(self.folder / "coverage_html_report")),
        ]
        self.assertEqual(self.calls.mock_calls, expected)

    def test_no_report(self) -> None:
        self.assertEqual(self._run(report=False), ReturnCodes.clean)
        self.cov.save.assert_called_once_with()
        self.cov.html_report.assert_not_called()

    def test_cov_file(self) -> None:
        cov_file = Path("custom.coverage")
        self._run(cov_file=cov_file)
        self.assertEqual(self.calls.Coverage.call_args.kwargs["data_file"], str(cov_file.resolve()))

    def test_failures(self) -> None:
        self.calls.run_pytests.return_value = ReturnCodes.test_failures
        self.assertEqual(self._run(), ReturnCodes.test_failures)
        # results are still saved
        self.cov.save.assert_called_once_with()
        self.cov.html_report.assert_called_once()

    def test_no_coverage_tool(self) -> None:
        with capture_output() as ctx:
            return_code = self._run(have_coverage=False)
        self.assertEqual(return_code, ReturnCodes.no_coverage_tool)
        self.assertEqual(ctx.get_output(), "coverage tool is not available, no report was generated.")
        self.assertEqual(self.calls.mock_calls, [])


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
