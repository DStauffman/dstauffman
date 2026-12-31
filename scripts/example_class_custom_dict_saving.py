r"""
Example script for creating your own class to save to HDF5 files with datetimes, while excluding some of the fields.

Notes
-----
#.  Written by David C. Stauffer in July 2022.
#.  The datetimes and text are automatically converted when saving and loading, so only the exclusions are needed.

"""

# %% Imports
from __future__ import annotations

import datetime as dt
from typing import ClassVar, TYPE_CHECKING

import numpy as np

from dstauffman import compare_two_classes, convert_datetime_to_np, Frozen, get_tests_dir, NP_NAT, NP_ONE_SECOND, SaveAndLoad

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

    _N = NDArray[np.floating]
    _D = NDArray[np.datetime64]


# %% Classes
class Results(Frozen, metaclass=SaveAndLoad):
    """Custom class using datetime64's that can be saved and loaded from HDF5 files."""

    time: _N
    data: _N
    date: _D
    name: str
    meta: dict[str, str]

    # fmt: off
    load: ClassVar[Callable[[Path | None], Results]]
    save: Callable[[Path | None], None]
    # fmt: on

    def __init__(self, num: float = 0, date_zero: dt.datetime | None = None, name: str = "") -> None:
        self.time = np.arange(num)
        self.data = np.random.default_rng().random(self.time.shape)
        self.date = np.full(self.time.shape, NP_NAT)
        self.name = name
        self.meta = {"who": "cares"}
        if num > 0:
            assert date_zero is not None
            self.date[:] = convert_datetime_to_np(date_zero) + (NP_ONE_SECOND * self.time).astype(np.int64)

    @staticmethod
    def _exclude_fields() -> tuple[str, ...]:
        return ("meta",)


# %% Main function
if __name__ == "__main__":
    # inputs
    num_pts = 100.0
    origin = dt.datetime(2022, 7, 1)
    filename = get_tests_dir() / "temp_results.hdf5"

    # create original structure and save to disk
    results1 = Results(num_pts, origin, name="Text")
    results1.save(filename)

    # reload into a new instance from the saved results
    results2 = Results.load(filename)

    # make sure everything matches
    compare_two_classes(results1, results2, names=["results1", "results2"], ignore_callables=True)

    # delete the temporary file
    filename.unlink()
