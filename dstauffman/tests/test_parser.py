r"""
Test file for the `parser` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in March 2020.

"""

# %% Imports
import argparse
import dataclasses
import logging
import unittest
from unittest.mock import patch

from slog import capture_output, LogLevel, ReturnCodes

import dstauffman as dcs


# %% _VALID_COMMANDS
class Test__VALID_COMMANDS(unittest.TestCase):
    r"""Tests the _VALID_COMMANDS enumerator for expected values."""

    def test_nominal(self) -> None:
        self.assertIn("coverage", dcs.parser._VALID_COMMANDS)
        self.assertIn("help", dcs.parser._VALID_COMMANDS)
        self.assertIn("tests", dcs.parser._VALID_COMMANDS)
        self.assertIn("version", dcs.parser._VALID_COMMANDS)


# %% parser._Flags
class Test_parser__Flags(unittest.TestCase):
    r"""
    Tests the parser._Flags function with the following cases:
        Nominal and no further changes
    """

    def test_nominal(self) -> None:
        flags = dcs.parser._Flags(5, True, False)
        self.assertEqual(flags.log_level, 5)
        self.assertTrue(flags.use_display)
        self.assertFalse(flags.use_plotting)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            flags.log_level = 10  # type: ignore[misc]


# %% parser._print_bad_command
class Test_parser__print_bad_command(unittest.TestCase):
    r"""
    Tests the parser._print_bad_command function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        with capture_output() as ctx:
            dcs.parser._print_bad_command("garbage")
        output = ctx.get_output()
        ctx.close()
        self.assertEqual(output, 'Command "garbage" is not understood.')


# %% main
class Test_main(unittest.TestCase):
    r"""
    Tests the main function with the following cases:
        Good command
        Bad command
    """

    def test_valid_command(self) -> None:
        with capture_output() as ctx, patch("sys.argv", ["name.py", "-h"]), self.assertRaises(SystemExit) as exc:
            dcs.main()
        output = ctx.get_output()
        ctx.close()
        self.assertEqual(exc.exception.code, 0)
        self.assertTrue(output.startswith("##########\ndstauffman\n##########\n"))

    def test_invalid_command(self) -> None:
        with capture_output() as ctx, patch("sys.argv", ["name.py", "garbage"]), self.assertRaises(SystemExit) as exc:
            dcs.main()
        output = ctx.get_output()
        ctx.close()
        self.assertEqual(exc.exception.code, 1)
        self.assertEqual(output, 'Command "garbage" is not understood.')


# %% parse_wrapper
class Test_parse_wrapper(unittest.TestCase):
    r"""
    Tests the parse_wrapper function with the following cases:
        Nominal
        Help (x2)
    """

    def test_nominal(self) -> None:
        command, parsed_args = dcs.parse_wrapper(["tests", "-dv"])
        self.assertEqual(command, "tests")
        self.assertEqual(
            parsed_args,
            argparse.Namespace(
                docstrings=True, unittest=False, verbose=True, library=None, coverage=False, cov_file=None, num_workers=None
            ),
        )

    def test_help1(self) -> None:
        command, parsed_args = dcs.parse_wrapper([])
        self.assertEqual(command, "help")

    def test_help2(self) -> None:
        command, parsed_args = dcs.parse_wrapper(["-h"])
        self.assertEqual(command, "help")


# %% parse_commands
class Test_parse_commands(unittest.TestCase):
    r"""
    Tests the parse_commands function with the following cases:
        Valid command
        Bad command
    """

    def test_valid_command(self) -> None:
        parsed_args = dcs.parse_commands("tests", ["-dv"])
        self.assertEqual(
            parsed_args,
            argparse.Namespace(
                docstrings=True, unittest=False, verbose=True, library=None, coverage=False, cov_file=None, num_workers=None
            ),
        )

    def test_bad_command(self) -> None:
        with self.assertRaises(ValueError) as context:
            dcs.parse_commands("bad", [])
        self.assertEqual(str(context.exception), 'Unexpected command "bad".')


# %% execute_command
class Test_execute_command(unittest.TestCase):
    r"""
    Tests the execute_command function with the following cases:
        Good command
        Bad command
    """

    def test_good_command(self) -> None:
        with capture_output() as ctx:
            rc = dcs.execute_command("help", argparse.Namespace())
        output = ctx.get_output()
        ctx.close()
        self.assertEqual(rc, ReturnCodes.clean)
        self.assertTrue(output)

    def test_bad_command(self) -> None:
        with capture_output() as ctx:
            rc = dcs.execute_command("bad", argparse.Namespace())
        output = ctx.get_output()
        ctx.close()
        self.assertEqual(output, 'Command "bad" is not understood.')
        self.assertEqual(rc, ReturnCodes.bad_command)


# %% process_command_line_options
class Test_process_command_line_options(unittest.TestCase):
    r"""
    Tests the process_command_line_options function with the following cases:
        Nominal
        No display
        No plotting
        No HDF5
    """

    def test_nominal(self) -> None:
        flags = dcs.process_command_line_options()
        # check expected defaults
        self.assertTrue(flags.use_display)
        self.assertTrue(flags.use_plotting)
        self.assertIsNone(flags.log_level)
        # check that only the expected keys exist
        keys = {x for x in vars(flags) if not x.startswith("_")}
        self.assertEqual(keys, {"log_level", "use_display", "use_plotting"})

    def test_no_display(self) -> None:
        with capture_output() as ctx, patch("sys.argv", ["name.py", "-nodisp"]):
            flags = dcs.process_command_line_options()
        output = ctx.get_output()
        ctx.close()
        self.assertFalse(flags.use_display)
        self.assertTrue(flags.use_plotting)
        self.assertIsNone(flags.log_level)
        self.assertEqual(output, "Running without displaying any plots.")

    def test_no_plotting(self) -> None:
        with capture_output() as ctx, patch("sys.argv", ["name.py", "-noplot"]):
            flags = dcs.process_command_line_options()
        output = ctx.get_output()
        ctx.close()
        self.assertTrue(flags.use_display)
        self.assertFalse(flags.use_plotting)
        self.assertIsNone(flags.log_level)
        self.assertEqual(output, "Running without making any plots.")

    def test_log_level1(self) -> None:
        with patch("dstauffman.parser.logger") as mocker, patch("sys.argv", ["name.py", "-l8"]):
            flags = dcs.process_command_line_options()
        self.assertTrue(flags.use_display)
        self.assertTrue(flags.use_plotting)
        self.assertEqual(flags.log_level, LogLevel.L8)
        mocker.log.assert_called_once_with(dcs.parser.LogLevel.L8, "Configuring Log Level at: %s", LogLevel.L8)

    def test_log_level2(self) -> None:
        with patch("dstauffman.parser.logger") as mocker, patch("sys.argv", ["name.py", "-linfo"]):
            flags = dcs.process_command_line_options()
        self.assertTrue(flags.use_display)
        self.assertTrue(flags.use_plotting)
        self.assertEqual(flags.log_level, logging.INFO)
        mocker.log.assert_called_once_with(logging.INFO, "Configuring Log Level at: %s", 20)

    def test_everything(self) -> None:
        logger = logging.getLogger("dstauffman.parser")  # Note: alternative syntax for mocker
        with patch.object(logger, "log") as mocker, patch("sys.argv", ["name.py", "-l5", "-nodisp", "-noplot"]):
            flags = dcs.process_command_line_options()
        self.assertFalse(flags.use_display)
        self.assertFalse(flags.use_plotting)
        self.assertEqual(flags.log_level, LogLevel.L5)
        mocker.assert_called_once_with(dcs.parser.LogLevel.L5, "Configuring Log Level at: %s", LogLevel.L5)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
