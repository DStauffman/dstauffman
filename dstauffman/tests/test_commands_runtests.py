r"""
Test file for the `runtests` module of the "dstauffman.commands" library.

Notes
-----
#.  Written by David C. Stauffer in March 2020.

"""

# %% Imports
import argparse
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from slog import capture_output, ReturnCodes

import dstauffman as dcs
from dstauffman import commands


# %% commands.parse_tests
class Test_commands_parse_tests(unittest.TestCase):
    r"""
    Tests the commands.parse_tests function with the following cases:
        Nominal
        Docstrings
        Verbose
        Library
        Unittest
        Coverage
        Coverage file
        Number of workers (x2 - nominal and all cores, bad values)
        Long names, all together
        Bad option
    """

    def setUp(self) -> None:
        # fmt: off
        self.folder               = dcs.get_root_dir()
        self.expected             = argparse.Namespace()
        self.expected.docstrings  = False
        self.expected.unittest    = False
        self.expected.verbose     = False
        self.expected.library     = None
        self.expected.coverage    = False
        self.expected.cov_file    = None
        self.expected.num_workers = None
        # fmt: on

    def test_nominal(self) -> None:
        args = commands.parse_tests([])
        self.assertEqual(args, self.expected)

    def test_docstrings(self) -> None:
        self.expected.docstrings = True
        args = commands.parse_tests(["-d"])
        self.assertEqual(args, self.expected)

    def test_verbose(self) -> None:
        self.expected.verbose = True
        args = commands.parse_tests(["-v"])
        self.assertEqual(args, self.expected)

    def test_library(self) -> None:
        self.expected.library = "other"
        args = commands.parse_tests(["-l", "other"])
        self.assertEqual(args, self.expected)

    def test_unittest(self) -> None:
        self.expected.unittest = True
        args = commands.parse_tests(["-u"])
        self.assertEqual(args, self.expected)

    def test_coverage(self) -> None:
        self.expected.coverage = True
        args = commands.parse_tests(["-c"])
        self.assertEqual(args, self.expected)

    def test_cov_file(self) -> None:
        self.expected.cov_file = "custom.coverage"
        args = commands.parse_tests(["--cov_file", "custom.coverage"])
        self.assertEqual(args, self.expected)

    def test_num_workers(self) -> None:
        for option in ("-n", "--num_workers"):
            for num_workers in (4, 1, -1):
                with self.subTest(option=option, num_workers=num_workers):
                    self.expected.num_workers = num_workers
                    args = commands.parse_tests([option, str(num_workers)])
                    self.assertEqual(args, self.expected)

    def test_bad_num_workers(self) -> None:
        for num_workers in ("0", "-2"):
            with self.subTest(num_workers=num_workers):
                with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
                    commands.parse_tests(["-n", num_workers])
                self.assertIn("the number of workers must be at least 1, or -1", output.getvalue())

    def test_long_names(self) -> None:
        self.expected.docstrings = True
        self.expected.unittest = True
        self.expected.verbose = True
        self.expected.library = "other"
        self.expected.coverage = True
        args = commands.parse_tests(["--docstrings", "--unittest", "--verbose", "--library", "other", "--coverage"])
        self.assertEqual(args, self.expected)

    def test_bad_option(self) -> None:
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
            commands.parse_tests(["--bad_option"])
        self.assertIn("unrecognized arguments: --bad_option", output.getvalue())


# %% commands.execute_tests
class Test_commands_execute_tests(unittest.TestCase):
    r"""
    Tests the commands.execute_tests function with the following cases:
        Nominal
        Verbose
        Docstrings (with verbose, and with a library)
        Library
        Library is only added to the path once
        Coverage (with and without a specified file)
        Unittest (with verbose, and with a library)
        Unittest with coverage
        Number of workers (x4 - nominal, only one, bad options, missing library)
        Return codes
    """

    def setUp(self) -> None:
        # specifying a library modifies the path, so undo that after each test
        patcher = patch.object(sys, "path", sys.path.copy())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.folder = dcs.get_root_dir()
        self.args = argparse.Namespace(
            docstrings=False, unittest=False, verbose=False, library=None, coverage=False, cov_file=None, num_workers=None
        )
        self.patch_args = {
            "folder": self.folder,
            "extensions": frozenset({"m", "py"}),
            "list_all": False,
            "check_tabs": True,
            "trailing": False,
            "exclusions": None,
            "check_eol": None,
            "show_execute": False,
        }

    @patch("dstauffman.commands.runtests.run_pytests")
    def test_nominal(self, mocker: Mock) -> None:
        commands.execute_tests(self.args)
        mocker.assert_called_once_with(self.folder, num_workers=None)

    @patch("dstauffman.commands.runtests.run_pytests")
    def test_verbose(self, mocker: Mock) -> None:
        self.args.verbose = True
        commands.execute_tests(self.args)
        # Note: this doesn't add anything with pytest
        mocker.assert_called_once_with(self.folder, num_workers=None)

    @patch("dstauffman.commands.runtests.run_docstrings")
    def test_docstrings(self, mocker: Mock) -> None:
        self.args.docstrings = True
        commands.execute_tests(self.args)
        pos_args, kwargs = mocker.call_args
        self.assertFalse(kwargs["verbose"])
        self.assertTrue(len(pos_args) > 0)

    @patch("dstauffman.commands.runtests.run_docstrings")
    def test_docstrings_verbose(self, mocker: Mock) -> None:
        self.args.docstrings = True
        self.args.verbose = True
        commands.execute_tests(self.args)
        pos_args, kwargs = mocker.call_args
        self.assertTrue(kwargs["verbose"])
        self.assertTrue(len(pos_args) > 0)

    @patch("dstauffman.commands.runtests.run_pytests")
    def test_library(self, mocker: Mock) -> None:
        self.args.library = "other_folder"
        commands.execute_tests(self.args)
        pos_args, kwargs = mocker.call_args
        self.assertEqual(len(pos_args), 1)
        self.assertTrue(str(pos_args[0]).endswith("other_folder"))
        self.assertEqual(kwargs, {"num_workers": None})

    @patch("dstauffman.commands.runtests.run_coverage")
    def test_coverage(self, mocker: Mock) -> None:
        self.args.coverage = True
        commands.execute_tests(self.args)
        mocker.assert_called_once_with(self.folder, cov_file=None, report=False)

    @patch("dstauffman.commands.runtests.run_coverage")
    def test_cov_file(self, mocker: Mock) -> None:
        self.args.coverage = True
        self.args.cov_file = "custom.coverage"
        commands.execute_tests(self.args)
        mocker.assert_called_once_with(self.folder, cov_file=Path("custom.coverage"), report=False)

    @patch("dstauffman.commands.runtests.run_docstrings")
    def test_docstrings_library(self, mocker: Mock) -> None:
        self.args.docstrings = True
        with tempfile.TemporaryDirectory() as library:
            folder = Path(library).resolve()
            files = [folder / "module.py", folder / "nested" / "other.py"]
            files[1].parent.mkdir()
            for file in (*files, folder / "notes.txt"):
                file.touch()
            self.args.library = library
            commands.execute_tests(self.args)
        mocker.assert_called_once_with(files, verbose=False)

    @patch("dstauffman.commands.runtests.run_pytests")
    def test_library_path(self, mocker: Mock) -> None:
        self.args.library = "other_folder"
        commands.execute_tests(self.args)
        commands.execute_tests(self.args)
        self.assertEqual(mocker.call_count, 2)
        self.assertEqual(sys.path.count(str(Path("other_folder").resolve())), 1)

    @patch("dstauffman.commands.runtests.run_unittests")
    def test_unittest(self, mocker: Mock) -> None:
        self.args.unittest = True
        commands.execute_tests(self.args)
        mocker.assert_called_once_with("dstauffman.tests", verbose=False)

    @patch("dstauffman.commands.runtests.run_unittests")
    def test_unittest_verbose(self, mocker: Mock) -> None:
        self.args.unittest = True
        self.args.verbose = True
        commands.execute_tests(self.args)
        mocker.assert_called_once_with("dstauffman.tests", verbose=True)

    @patch("dstauffman.commands.runtests.run_unittests")
    def test_unittest_library(self, mocker: Mock) -> None:
        self.args.unittest = True
        self.args.library = "other_folder"
        commands.execute_tests(self.args)
        mocker.assert_called_once_with("other_folder", verbose=False)

    @patch("dstauffman.commands.runtests.run_coverage")
    @patch("dstauffman.commands.runtests.run_unittests")
    def test_unittest_coverage(self, mock_unittests: Mock, mock_coverage: Mock) -> None:
        self.args.unittest = True
        self.args.coverage = True
        with capture_output() as ctx:
            return_code = commands.execute_tests(self.args)
        self.assertEqual(return_code, ReturnCodes.no_coverage_tool)
        self.assertEqual(ctx.get_output(), "Unable to run coverage with the unittest tool, please try pytest instead.")
        mock_unittests.assert_not_called()
        mock_coverage.assert_not_called()

    @patch("dstauffman.commands.runtests.find_spec")
    @patch("dstauffman.commands.runtests.run_pytests")
    def test_num_workers(self, mock_pytests: Mock, mock_find: Mock) -> None:
        self.args.num_workers = 4
        return_code = commands.execute_tests(self.args)
        self.assertEqual(return_code, mock_pytests.return_value)
        mock_find.assert_called_once_with("xdist")
        mock_pytests.assert_called_once_with(self.folder, num_workers=4)

    @patch("dstauffman.commands.runtests.find_spec", return_value=None)
    @patch("dstauffman.commands.runtests.run_docstrings")
    @patch("dstauffman.commands.runtests.run_pytests")
    def test_one_worker(self, mock_pytests: Mock, mock_docstrings: Mock, mock_find: Mock) -> None:
        # not in parallel, so doesn't need the library and works with the other options
        self.args.num_workers = 1
        self.assertEqual(commands.execute_tests(self.args), mock_pytests.return_value)
        mock_pytests.assert_called_once_with(self.folder, num_workers=1)
        self.args.docstrings = True
        self.assertEqual(commands.execute_tests(self.args), mock_docstrings.return_value)
        mock_find.assert_not_called()

    @patch("dstauffman.commands.runtests.run_unittests")
    @patch("dstauffman.commands.runtests.run_docstrings")
    @patch("dstauffman.commands.runtests.run_coverage")
    def test_num_workers_bad_options(self, *mocks: Mock) -> None:
        self.args.num_workers = 4
        for option in ("coverage", "docstrings", "unittest"):
            args = argparse.Namespace(**vars(self.args))
            setattr(args, option, True)
            with self.subTest(option=option):
                with capture_output() as ctx:
                    return_code = commands.execute_tests(args)
                self.assertEqual(return_code, ReturnCodes.bad_command)
                self.assertTrue(ctx.get_output().startswith("Running in parallel only works with pytest"))
        for mocker in mocks:
            mocker.assert_not_called()

    @patch("dstauffman.commands.runtests.find_spec", return_value=None)
    @patch("dstauffman.commands.runtests.run_pytests")
    def test_num_workers_missing_library(self, mock_pytests: Mock, mock_find: Mock) -> None:
        self.args.num_workers = 4
        with capture_output() as ctx:
            return_code = commands.execute_tests(self.args)
        self.assertEqual(return_code, ReturnCodes.bad_command)
        self.assertEqual(ctx.get_output(), "Running in parallel needs the pytest-xdist library, please install it first.")
        mock_find.assert_called_once_with("xdist")
        mock_pytests.assert_not_called()

    def test_return_codes(self) -> None:
        for option, func in (
            (None, "run_pytests"),
            ("coverage", "run_coverage"),
            ("docstrings", "run_docstrings"),
            ("unittest", "run_unittests"),
        ):
            args = argparse.Namespace(**vars(self.args))
            if option is not None:
                setattr(args, option, True)
            for expected in (ReturnCodes.clean, ReturnCodes.test_failures):
                with (
                    self.subTest(func=func, expected=expected),
                    patch(f"dstauffman.commands.runtests.{func}", return_value=expected),
                ):
                    self.assertEqual(commands.execute_tests(args), expected)


# %% commands.parse_coverage
class Test_commands_parse_coverage(unittest.TestCase):
    r"""
    Tests the commands.parse_coverage function with the following cases:
        Nominal
        No report
        Coverage file
        Bad option
    """

    def setUp(self) -> None:
        self.expected = argparse.Namespace(no_report=False, cov_file=None)

    def test_nominal(self) -> None:
        args = commands.parse_coverage([])
        self.assertEqual(args, self.expected)

    def test_no_report(self) -> None:
        self.expected.no_report = True
        for option in ("-n", "--no-report"):
            with self.subTest(option=option):
                args = commands.parse_coverage([option])
                self.assertEqual(args, self.expected)

    def test_cov_file(self) -> None:
        self.expected.cov_file = "custom.coverage"
        args = commands.parse_coverage(["--cov_file", "custom.coverage"])
        self.assertEqual(args, self.expected)

    def test_bad_option(self) -> None:
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
            commands.parse_coverage(["--bad_option"])
        self.assertIn("unrecognized arguments: --bad_option", output.getvalue())


# %% commands.execute_coverage
class Test_commands_execute_coverage(unittest.TestCase):
    r"""
    Tests the commands.execute_coverage function with the following cases:
        No report
        Coverage file
        Open report on Windows, macOS and Linux
        With Failures
        Missing report
    """

    def setUp(self) -> None:
        self.args = argparse.Namespace(no_report=False, cov_file=None)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.report = Path(temp_dir.name) / "coverage_html_report" / "index.html"
        self.report.parent.mkdir()
        self.report.touch()
        # Note: never run the real tests or open a real report
        prefix = "dstauffman.commands.runtests."
        self.mocks: dict[str, Mock] = {}
        for name, patcher in {
            "coverage": patch(prefix + "run_coverage", return_value=ReturnCodes.clean),
            "tests_dir": patch(prefix + "get_tests_dir", return_value=Path(temp_dir.name)),
            "call": patch(prefix + "subprocess.call"),
            "startfile": patch(prefix + "os.startfile", create=True),  # only exists on Windows
        }.items():
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def _run(self, system: str = "Linux") -> int:
        sys_platform = {"Darwin": "darwin", "Linux": "linux", "Windows": "win32"}[system]
        with (
            patch("dstauffman.commands.runtests.platform.system", return_value=system),
            patch("dstauffman.commands.runtests.sys.platform", sys_platform),
        ):
            return commands.execute_coverage(self.args)

    def _check_not_opened(self) -> None:
        self.mocks["call"].assert_not_called()
        self.mocks["startfile"].assert_not_called()

    def test_no_report(self) -> None:
        self.args.no_report = True
        self.assertEqual(self._run(), ReturnCodes.clean)
        self.mocks["coverage"].assert_called_once_with(dcs.get_root_dir(), report=False, cov_file=None)
        self._check_not_opened()

    def test_cov_file(self) -> None:
        self.args.cov_file = "custom.coverage"
        self._run()
        self.mocks["coverage"].assert_called_once_with(dcs.get_root_dir(), report=True, cov_file=Path("custom.coverage"))

    def test_windows(self) -> None:
        self.assertEqual(self._run("Windows"), ReturnCodes.clean)
        self.mocks["startfile"].assert_called_once_with(self.report)
        self.mocks["call"].assert_not_called()

    def test_macos(self) -> None:
        self.assertEqual(self._run("Darwin"), ReturnCodes.clean)
        self.mocks["call"].assert_called_once_with(["open", str(self.report)])
        self.mocks["startfile"].assert_not_called()

    def test_linux(self) -> None:
        self.assertEqual(self._run("Linux"), ReturnCodes.clean)
        self.mocks["call"].assert_called_once_with(["xdg-open", str(self.report)])
        self.mocks["startfile"].assert_not_called()

    def test_failures(self) -> None:
        # the report is still opened, but the failure must be returned
        self.mocks["coverage"].return_value = ReturnCodes.test_failures
        self.assertEqual(self._run(), ReturnCodes.test_failures)
        self.mocks["call"].assert_called_once()

    def test_missing_report(self) -> None:
        self.report.unlink()
        with capture_output() as ctx:
            return_code = self._run()
        self.assertEqual(return_code, ReturnCodes.bad_command)
        self.assertEqual(ctx.get_output(), f'Coverage report not found at: "{self.report}".')
        self._check_not_opened()


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
