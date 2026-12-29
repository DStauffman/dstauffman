r"""
Test file for the `weather` module of the "dstauffman.aerospace" library.

Notes
-----
#.  Written by David C. Stauffer in November 2023.

"""

# %% Imports
import unittest

from dstauffman import get_data_dir, HAVE_NUMPY, HAVE_PANDAS
import dstauffman.aerospace as space  # pylint: disable=unused-import

if HAVE_NUMPY:
    import numpy as np


# %% aerospace.read_tci_data
@unittest.skipIf(not HAVE_PANDAS, "Skipping due to missing pandas dependency.")
class Test_aerospace_read_tci_data(unittest.TestCase):
    r"""
    Tests the aerospace.read_tci_data function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        filename = get_data_dir() / "tci_info.txt"
        tci_data = space.read_tci_data(filename)
        self.assertEqual(set(tci_data.keys()), {"Date", "TCI"})
        self.assertEqual(tci_data.Date.iloc[0], np.datetime64("1947-04-29"))
        self.assertEqual(tci_data.TCI.iloc[0], 4.0300472e11)
        self.assertEqual(tci_data.Date.iloc[-1], np.datetime64("2023-10-17"))
        self.assertEqual(tci_data.TCI.iloc[-1], 1.9066034e11)


# %% aerospace.read_kp_ap_etc_data
@unittest.skipIf(not HAVE_PANDAS, "Skipping due to missing pandas dependency.")
class Test_aerospace_read_kp_ap_etc_data(unittest.TestCase):
    r"""
    Tests the aerospace.read_kp_ap_etc_data function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        filename = get_data_dir() / "Kp_ap_Ap_SN_F107_since_1932.txt"
        kp_data = space.read_kp_ap_etc_data(filename)
        self.assertIn("GMT", set(kp_data.keys()))
        first = kp_data.iloc[0]
        self.assertEqual(first.GMT, np.datetime64("1932-01-01"))
        self.assertEqual(first.Kp1, 3.333)
        self.assertEqual(first.ap8, 18)
        self.assertEqual(first.Ap, 15)
        last = kp_data.iloc[-1]
        self.assertEqual(last.GMT, np.datetime64("2023-10-17"))
        self.assertEqual(last.Kp8, 1.0)
        self.assertEqual(last["F10.7obs"], 137.3)


# %% aerospace.read_kp_ap_nowcast
@unittest.skipIf(not HAVE_PANDAS, "Skipping due to missing pandas dependency.")
class Test_aerospace_read_kp_ap_nowcast(unittest.TestCase):
    r"""
    Tests the aerospace.read_kp_ap_nowcast function with the following cases:
        Nominal
    """

    def test_nominal(self) -> None:
        filename = get_data_dir() / "Kp_ap_nowcast.txt"
        kp_data = space.read_kp_ap_nowcast(filename)
        # there should be a point every three hours
        self.assertEqual(kp_data.GMT.iloc[0], np.datetime64("2024-04-14T00:00:00"))
        self.assertEqual(kp_data.GMT.iloc[1], np.datetime64("2024-04-14T03:00:00"))
        self.assertEqual(kp_data.GMT.iloc[-1], np.datetime64("2024-05-13T21:00:00"))
        self.assertTrue(np.all(np.diff(kp_data.GMT) == np.timedelta64(3, "h")))
        np.testing.assert_array_equal(kp_data.Kp.iloc[:3], [1.667, 0.0, 1.333])
        np.testing.assert_array_equal(kp_data.ap.iloc[:3], [6, 0, 5])
        # the conversion table should match the file, where missing data is reported as -1
        good = kp_data[kp_data.ap >= 0]
        self.assertGreater(len(good), 0)
        np.testing.assert_array_equal(good.Kp, [space.AP_TO_KP[ap] for ap in good.ap])


# %% aerospace.read_solar_cycles
@unittest.skipIf(not HAVE_PANDAS, "Skipping due to missing pandas dependency.")
class Test_aerospace_read_solar_cycles(unittest.TestCase):
    r"""
    Tests the aerospace.read_solar_cycles function with the following cases:
        Nominal
        Old cycle
        Ongoing cycle
    """

    def test_nominal(self) -> None:
        filename = get_data_dir() / "Solar_Cycles.txt"
        solar_data = space.read_solar_cycles(filename)
        cycle_24_max = solar_data.Maximum[solar_data.Solar_Cycle == 24].values[0]
        self.assertEqual(cycle_24_max, np.datetime64("2014-04-01"))

    def test_old_cycle(self) -> None:
        cycle = space.read_solar_cycles(get_data_dir() / "Solar_Cycles.txt").iloc[0]
        self.assertEqual(cycle.Solar_Cycle, 1)
        self.assertEqual(cycle.Start, np.datetime64("1755-02-01"))
        self.assertEqual(cycle.Smoothed_min_SSN, 14.0)
        self.assertEqual(cycle.Maximum, np.datetime64("1761-06-01"))
        self.assertEqual(cycle.Smoothed_max_SSN, 144)
        self.assertEqual(cycle.Average_spots_per_day, 70)
        self.assertEqual(cycle.Time_of_Rise_mons, 6 * 12 + 4)
        self.assertEqual(cycle.Duration_mons, 11 * 12 + 4)

    def test_ongoing_cycle(self) -> None:
        cycle = space.read_solar_cycles(get_data_dir() / "Solar_Cycles.txt").iloc[-1]
        self.assertEqual(cycle.Solar_Cycle, 25)
        self.assertEqual(cycle.Start, np.datetime64("2019-12-01"))
        # these are only predictions, so not filled in, except for the largest value so far
        self.assertTrue(np.isnat(cycle.Maximum.to_datetime64()))
        self.assertEqual(cycle.Smoothed_max_SSN, 129)
        self.assertTrue(np.isnan(cycle.Average_spots_per_day))
        self.assertTrue(np.isnan(cycle.Time_of_Rise_mons))
        self.assertTrue(np.isnan(cycle.Duration_mons))


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
