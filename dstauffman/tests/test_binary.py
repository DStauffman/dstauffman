r"""
Test file for the `binary` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in March 2023.

"""

# %% Imports
import contextlib
import io
import struct
from typing import Any
import unittest

import dstauffman as dcs

if dcs.HAVE_NUMPY:
    import numpy as np


# %% binary._pad_string
class Test_binary__pad_string(unittest.TestCase):
    r"""
    Tests the binary._pad_string function with the following cases:
        Nominal
        Evenly divided
        Optional arguments
        Empty case
        Zero sep
        Negative sep (raises ValueError)
    """

    def test_nominal(self) -> None:
        text = dcs.binary._pad_string("11000011110000")
        self.assertEqual(text, "11 0000 1111 0000")

    def test_even(self) -> None:
        text = dcs.binary._pad_string("0123456789ab")
        self.assertEqual(text, "0123 4567 89ab")

    def test_options(self) -> None:
        text = dcs.binary._pad_string("00123456789abcdef", sep=2, sep_char="-")
        self.assertEqual(text, "0-01-23-45-67-89-ab-cd-ef")

    def test_empty(self) -> None:
        text = dcs.binary._pad_string("")
        self.assertEqual(text, "")

    def test_zero_pad(self) -> None:
        text = dcs.binary._pad_string("text", sep=0)
        self.assertEqual(text, "text")

    def test_negative(self) -> None:
        with self.assertRaises(ValueError):
            dcs.binary._pad_string("text", sep=-2)


# %% int2bin
class Test_int2bin(unittest.TestCase):
    r"""
    Tests the int2bin function with the following cases:
        Default
        Padded
        Separated
        Different pad character
        Different separation character
    """

    def test_default(self) -> None:
        bin_str = dcs.int2bin(0b0001_1010)
        self.assertEqual(bin_str, "0b11010")

    def test_pad(self) -> None:
        bin_str = dcs.int2bin(0b0101_0000, pad=12)
        self.assertEqual(bin_str, "0b000001010000")

    def test_sep(self) -> None:
        bin_str = dcs.int2bin(0b110011, sep=2)
        self.assertEqual(bin_str, "0b11_00_11")

    def test_pad_char(self) -> None:
        bin_str = dcs.int2bin(15, pad=6, pad_char=" ")
        self.assertEqual(bin_str, "0b  1111")

    def test_sep_char(self) -> None:
        bin_str = dcs.int2bin(128, sep=4, sep_char=" ")
        self.assertEqual(bin_str, "0b1000 0000")


# %% int2hex
class Test_int2hex(unittest.TestCase):
    r"""
    Tests the int2hex function with the following cases:
        Default
        Padded
        Separated
        Different pad character
        Different separation character
        Upper case letters
    """

    def test_default(self) -> None:
        hex_str = dcs.int2hex(0x0001_ABCD)
        self.assertEqual(hex_str, "0x1abcd")

    def test_pad(self) -> None:
        hex_str = dcs.int2hex(0x0123_4567, pad=12)
        self.assertEqual(hex_str, "0x000001234567")

    def test_sep(self) -> None:
        hex_str = dcs.int2hex(0x11AC11, sep=2)
        self.assertEqual(hex_str, "0x11_ac_11")

    def test_pad_char(self) -> None:
        hex_str = dcs.int2hex(254, pad=6, pad_char=" ")
        self.assertEqual(hex_str, "0x    fe")

    def test_sep_char(self) -> None:
        hex_str = dcs.int2hex(65535, sep=3, sep_char=" ")
        self.assertEqual(hex_str, "0xf fff")

    def test_upper(self) -> None:
        hex_str = dcs.int2hex(0xFEDCBA0, upper=True, sep=4)
        self.assertEqual(hex_str, "0xFED_CBA0")


# %% split_bits
@unittest.skipIf(not dcs.HAVE_NUMPY, "Skipping due to missing numpy dependency.")
class Test_split_bits(unittest.TestCase):
    r"""
    Tests the split_bits function with the following cases:
        TBD
    """

    def test_nominal(self) -> None:
        bits = dcs.split_bits(np.array([0, 1, 2**16, 2**32 - 1], dtype=np.uint32))
        exp = np.zeros((32, 4), dtype=bool)
        exp[0, 1] = True
        exp[16, 2] = True
        exp[:, 3] = True
        np.testing.assert_array_equal(bits, exp)


# %% read_bit_stream
class Test_read_bit_stream(unittest.TestCase):
    r"""
    Tests the read_bit_stream function with the following cases:
        Nominal
        Endianness (little, native, and bad)
        End of file
        Partial packet
        Reset (with all the lines, past the end of the file, and with a partial packet)
    """

    def setUp(self) -> None:
        self.header = b"\xff" * 8
        self.data = struct.pack(">IId", 3, 2**32 - 3, 1.5)

    def _read(self, file: io.BytesIO, **kwargs: Any) -> list[str]:
        with contextlib.redirect_stdout(io.StringIO()) as output:
            dcs.read_bit_stream(file, **kwargs)
        return output.getvalue().splitlines()

    def test_nominal(self) -> None:
        file = io.BytesIO(self.data)
        lines = self._read(file, num_lines=2, endian="big")
        self.assertEqual(len(lines), 10)
        self.assertEqual(lines[0], "0" * 30 + "11 " + "1" * 30 + "01")
        self.assertEqual(lines[1], "uint32 = [3, 4294967293]")
        self.assertEqual(lines[2], "int32  = [3, -3]")
        self.assertEqual(lines[9], "double = 1.5")
        self.assertEqual(file.tell(), 16)

    def test_little_endian(self) -> None:
        lines = self._read(io.BytesIO(struct.pack("<Ii", 3, -3)), num_lines=1, endian="little")
        self.assertEqual(lines[1], "uint32 = [3, 4294967293]")
        self.assertEqual(lines[2], "int32  = [3, -3]")

    def test_native_endian(self) -> None:
        lines = self._read(io.BytesIO(struct.pack("=d", 1.5)), num_lines=1, endian="native")
        self.assertEqual(lines[4], "double = 1.5")

    def test_bad_endian(self) -> None:
        with self.assertRaisesRegex(ValueError, 'Unexpected value for endian of "small".'):
            dcs.read_bit_stream(io.BytesIO(self.data), num_lines=1, endian="small")

    def test_end_of_file(self) -> None:
        file = io.BytesIO(self.data)
        lines = self._read(file, num_lines=5)
        self.assertEqual(len(lines), 11)
        self.assertEqual(lines[-1], "The end of the file was reached.")
        self.assertEqual(file.tell(), 16)

    def test_partial(self) -> None:
        lines = self._read(io.BytesIO(self.data[:12]), num_lines=5)
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[-1], "A final partial packet of 4 bytes was found.")

    def test_reset(self) -> None:
        # start partway through the file, and check that it always goes back to there
        for label, data, num_lines in [
            ("all lines", self.data, 2),
            ("past the end", self.data, 10),
            ("partial packet", self.data[:12], 10),
        ]:
            with self.subTest(label):
                file = io.BytesIO(self.header + data)
                file.seek(8)
                self._read(file, num_lines=num_lines, reset=True)
                self.assertEqual(file.tell(), 8)


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
