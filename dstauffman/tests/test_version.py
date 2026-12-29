r"""
Test file for the `version` module of the "dstauffman" library.

Notes
-----
#.  Written by David C. Stauffer in February 2019.

"""

# %% Imports
import tomllib
import unittest

import dstauffman as dcs


# %% version_info
class Test_version_info(unittest.TestCase):
    r"""
    Tests the version_info constant with the following cases:
        Minimum version
        Release history
        Matches pyproject.toml
    """

    def test_version_info(self) -> None:
        version_info = dcs.version_info
        self.assertTrue(version_info >= (3, 0, 0))

    def test_data(self) -> None:
        data = dcs.version.data
        lines = data.split("\n")[:-1]
        found = False
        for line in lines:
            self.assertIn("dstauffman", line)
            if "dstauffman 3.0" in line:
                found = True
        self.assertTrue(found)

    def test_matches_pyproject(self) -> None:
        file = dcs.get_root_dir().parent.joinpath("pyproject.toml")
        if not file.is_file():
            self.skipTest("The pyproject.toml file is only available in the repository.")
        project = tomllib.loads(file.read_text(encoding="utf-8"))["project"]
        self.assertEqual(project["name"], "dstauffman")
        self.assertEqual(dcs.__version__, project["version"])


# %% Unit test execution
if __name__ == "__main__":
    unittest.main(exit=False)
