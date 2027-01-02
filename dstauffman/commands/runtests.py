r"""
Functions related to running all the included tests.

Notes
-----
#.  Written by David C. Stauffer in March 2020.

"""

# %% Imports
from __future__ import annotations

import argparse
import doctest
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import TYPE_CHECKING
import unittest

from slog import list_python_files, ReturnCodes

from dstauffman import get_root_dir, get_tests_dir, run_coverage, run_docstrings, run_pytests, run_unittests

if TYPE_CHECKING:
    from typing import Protocol

    class _ArgsRunTests(Protocol):
        docstrings: bool
        unittest: bool
        verbose: bool
        library: str | None
        coverage: bool
        cov_file: str | None
        num_workers: int | None

    class _ArgsCoverage(Protocol):
        no_report: bool
        cov_file: str | None


# %% Functions - parse_tests
def parse_tests(input_args: list[str]) -> argparse.Namespace:
    r"""
    Parser for the tests command.

    Parameters
    ----------
    input_args : list of str
        Input arguments as passed to sys.argv for this command

    Returns
    -------
    args : class Namespace
        Arguments as parsed by argparse.parse_args

    Notes
    -----
    #.  Written by David C. Stauffer in November 2019.

    Examples
    --------
    >>> from dstauffman.commands import parse_tests
    >>> input_args = []
    >>> args = parse_tests(input_args)
    >>> print(args)
    Namespace(docstrings=False, unittest=False, verbose=False, library=None, coverage=False, cov_file=None, num_workers=None)

    """
    parser = argparse.ArgumentParser(prog="dcs tests", description="Runs all the built-in unit tests.")

    parser.add_argument("-d", "--docstrings", help="Run the docstrings instead of the unittests.", action="store_true")

    parser.add_argument("-u", "--unittest", help="Use unittest instead of pytest for the test runner.", action="store_true")

    parser.add_argument("-v", "--verbose", help="Run tests in verbose mode.", action="store_true")

    parser.add_argument("-l", "--library", type=str, nargs="?", help="Library to run the unit tests from, default is yourself.")

    parser.add_argument("-c", "--coverage", help="Run code coverage tool.", action="store_true")

    parser.add_argument("--cov_file", type=str, nargs="?", help="File to output the coverage results to.")

    parser.add_argument(
        "-n",
        "--num_workers",
        type=int,
        help="Number of processes to run in parallel, or -1 for all cores, needs pytest-xdist unless it is 1, the default.",
    )

    args = parser.parse_args(input_args)
    if args.num_workers is not None and args.num_workers < 1 and args.num_workers != -1:
        parser.error("the number of workers must be at least 1, or -1 to use all of the cores")
    return args


# %% Functions - execute_tests
def execute_tests(args: _ArgsRunTests) -> int:
    r"""
    Executes the tests commands.

    Parameters
    ----------
    args : class argparse.Namespace, with fields:
        .docstrings : bool
        .unittest : bool
        .verbose : bool
        .library : str or None
        .coverage : bool
        .cov_file : str or None
        .num_workers : int or None

    Returns
    -------
    return_code : int
        Return code for whether the command executed cleanly

    Notes
    -----
    #.  Written by David C. Stauffer in November 2019.

    Examples
    --------
    >>> from dstauffman.commands import execute_tests
    >>> from argparse import Namespace
    >>> args = Namespace(
    ...     coverage=False, cov_file=None, docstrings=False, library=None, num_workers=None, unittest=False, verbose=False
    ... )
    >>> execute_tests(args)  # doctest: +SKIP

    """
    # alias options
    # fmt: off
    coverage    = args.coverage
    cov_file    = Path(args.cov_file) if args.cov_file is not None else args.cov_file
    docstrings  = args.docstrings
    library     = args.library
    num_workers = args.num_workers
    verbose     = args.verbose
    use_pytest  = not args.unittest
    # fmt: on

    # check that the tests can be run in parallel
    if num_workers is not None and num_workers != 1:
        if docstrings or coverage or not use_pytest:
            print("Running in parallel only works with pytest, and not with the coverage, docstrings or unittest options.")
            return ReturnCodes.bad_command
        if find_spec("xdist") is None:
            print("Running in parallel needs the pytest-xdist library, please install it first.")
            return ReturnCodes.bad_command

    # get test location information
    if library is None:
        folder = get_root_dir()
    else:
        folder = Path(library).resolve()
        if str(folder) not in sys.path:
            # Note: pytest seems to work without this step?
            sys.path.append(str(folder))

    if docstrings:
        # run the docstring tests
        files = list_python_files(folder, recursive=True)
        return_code = run_docstrings(files, verbose=verbose)
    elif use_pytest:
        # run the unittests using pytest, with or without coverage
        if coverage:
            return_code = run_coverage(folder, cov_file=cov_file, report=False)
        else:
            return_code = run_pytests(folder, num_workers=num_workers)
    else:
        if coverage:
            print("Unable to run coverage with the unittest tool, please try pytest instead.")
            return ReturnCodes.no_coverage_tool
        # run the unittests using unittest (which is core python)
        test_names = library if library is not None else "dstauffman.tests"
        return_code = run_unittests(test_names, verbose=verbose)
    return return_code


# %% Functions - parse_coverage
def parse_coverage(input_args: list[str]) -> argparse.Namespace:
    r"""
    Parser for the coverage command.

    Parameters
    ----------
    input_args : list of str
        Input arguments as passed to sys.argv for this command

    Returns
    -------
    args : class Namespace
        Arguments as parsed by argparse.parse_args

    Notes
    -----
    #.  Written by David C. Stauffer in March 2020.

    Examples
    --------
    >>> from dstauffman.commands import parse_coverage
    >>> input_args = []
    >>> args = parse_coverage(input_args)
    >>> print(args)
    Namespace(no_report=False, cov_file=None)

    """
    parser = argparse.ArgumentParser(
        prog="dcs coverage", description="Runs all the built-in unit tests and produces a coverage report."
    )

    parser.add_argument("-n", "--no-report", help="Suppresses the generation of the HTML report.", action="store_true")

    parser.add_argument("--cov_file", type=str, nargs="?", help="File to output the coverage results to.")

    args = parser.parse_args(input_args)
    return args


# %% Functions - execute_coverage
def execute_coverage(args: _ArgsCoverage) -> int:
    r"""
    Executes the coverage commands.

    Parameters
    ----------
    args : class argparse.Namespace, with fields:
        .no_report : bool

    Returns
    -------
    return_code : int
        Return code for whether the command executed cleanly

    Notes
    -----
    #.  Written by David C. Stauffer in March 2020.

    Examples
    --------
    >>> from dstauffman.commands import execute_coverage
    >>> from argparse import Namespace
    >>> args = Namespace(no_report=False)
    >>> execute_coverage(args)  # doctest: +SKIP

    """
    # alias options
    report = not args.no_report
    cov_file = Path(args.cov_file) if args.cov_file is not None else args.cov_file

    # get test location information
    folder = get_root_dir()

    # run coverage
    return_code = run_coverage(folder, report=report, cov_file=cov_file)

    # open the report
    if report:
        filename = get_tests_dir().joinpath("coverage_html_report", "index.html")
        if not filename.is_file():
            print(f'Coverage report not found at: "{filename}".')
            return ReturnCodes.bad_command
        if platform.system() == "Darwin":
            subprocess.call(["open", str(filename)])  # noqa: S603, S607
        # TODO: as of 2022-04, mypy v0.942 fails to recognize platform.system() == "Windows"
        # elif platform.system() == "Windows":
        elif sys.platform == "win32":
            assert platform.system() == "Windows"
            os.startfile(filename)  # noqa: S606
        else:
            subprocess.call(["xdg-open", str(filename)])  # noqa: S603, S607
    return return_code


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_commands_runtests", exit=False)
    doctest.testmod(verbose=False)
