r"""
Script for updating HDF5 files that were saved before the type of the dates was included in the file.

The older files have the dates as integers, so the class or user had to know which fields to convert when loading. This
script loads one of those files, converts the given fields to dates, and saves it again, where the type of each date is
stored in the file, and thus the dates are automatically converted when it is loaded.

Notes
-----
#.  Written by David C. Stauffer in December 2026.
#.  The original file is not changed, unless using the overwrite option.
#.  Fields within a group are given with a period, such as "innov.time".
#.  Everything is saved with the default compression options, no matter what the original file used.

Examples
--------
List the fields that might be dates:
    python convert_hdf5_dates.py results.hdf5

Convert two fields, and save to "results_converted.hdf5":
    python convert_hdf5_dates.py results.hdf5 time innov.time

"""

# %% Imports
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np

from slog import is_dunder

from dstauffman import load_hdf5, NP_DATETIME_FORM, save_hdf5

# %% Constants
# range to use when looking for possible dates
_MIN_DATE = np.datetime64("1950-01-01", "ns")
_MAX_DATE = np.datetime64("2150-01-01", "ns")
# ignore anything that is always this close to 1970, as those are most likely counters (about 11 days) [ns]
_MIN_TICKS = 10**15


# %% Functions - parse_args
def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    r"""Parses the command line arguments."""
    parser = argparse.ArgumentParser(description="Update an older HDF5 file to include the type of the dates.")
    parser.add_argument("filename", type=Path, help="HDF5 file to convert")
    parser.add_argument("fields", nargs="*", help='names of the date fields, like "time" or "innov.time", or none to list them')
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-o", "--output", type=Path, help='file to create, default adds "_converted" to the original name')
    group.add_argument("--overwrite", action="store_true", help="replace the original file")
    return parser.parse_args(args)


# %% Functions - find_possible_dates
def find_possible_dates(data: Any, prefix: str = "") -> list[str]:
    r"""Finds the integer fields where all the values are reasonable dates in nanoseconds."""
    names: list[str] = []
    for key, value in vars(data).items():
        if is_dunder(key):
            continue
        if isinstance(value, type):
            names.extend(find_possible_dates(value, prefix=f"{prefix}{key}."))
        elif getattr(value, "dtype", None) == np.int64:
            dates = np.atleast_1d(value).astype(NP_DATETIME_FORM)
            dates = dates[~np.isnat(dates)]
            in_range = np.all((dates > _MIN_DATE) & (dates < _MAX_DATE))
            if in_range and np.any(np.abs(dates.astype(np.int64)) > _MIN_TICKS):
                names.append(prefix + key)
    return names


# %% Functions - convert_field
def convert_field(data: Any, field: str) -> None:
    r"""Converts the given field from integers to dates, which were always nanoseconds in the older files."""
    *groups, name = field.split(".")
    for group in groups:
        data = getattr(data, group, None)
    value = getattr(data, name, None)
    if value is None or isinstance(value, type):
        raise ValueError(f'The field "{field}" is not in the file.')
    dtype = getattr(value, "dtype", None)
    if dtype is not None and dtype.kind == "M":
        raise ValueError(f'The field "{field}" is already saved as dates.')
    if dtype != np.int64:
        raise ValueError(f'The field "{field}" can\'t be dates, as it is not 64-bit integers.')
    setattr(data, name, value.astype(NP_DATETIME_FORM))


# %% Functions - to_dict
def to_dict(data: Any) -> dict[str, Any]:
    r"""Converts the loaded data to (nested) dictionaries, so that it can be saved again."""
    return {k: to_dict(v) if isinstance(v, type) else v for k, v in vars(data).items() if not is_dunder(k)}


# %% Functions - convert_file
def convert_file(filename: Path, fields: list[str], output: Path) -> None:
    r"""Converts the given fields to dates and saves everything to the output file, which can be the original one."""
    with h5py.File(filename, "r") as file:
        groups = list(file)
        if len(groups) != 1 or not isinstance(file[groups[0]], h5py.Group):
            raise ValueError(f'"{filename}" must have a single group at the top level, like from save_hdf5.')
    data, meta = load_hdf5(None, filename, return_meta=True)
    for field in fields:
        convert_field(data, field)
    # save to a temporary file first, so that a problem can't damage or partially write any files
    temp_file = output.with_name(output.name + ".tmp")
    try:
        save_hdf5(to_dict(data), temp_file, base_group=groups[0], meta=meta)
        temp_file.replace(output)
    finally:
        temp_file.unlink(missing_ok=True)


# %% Functions - main
def main(args: list[str] | None = None) -> int:
    r"""Runs the script and returns zero if successful."""
    inputs = parse_args(args)
    filename: Path = inputs.filename
    if not filename.is_file():
        print(f'The file "{filename}" does not exist.')
        return 1
    if not inputs.fields:
        names = find_possible_dates(load_hdf5(None, filename))
        print(f"Fields that might be dates: {' '.join(names) if names else 'none'}")
        print("Nothing was converted. Run again with the names of the fields to convert.")
        return 0
    if inputs.overwrite:
        output = filename
    else:
        output = inputs.output if inputs.output is not None else filename.with_stem(filename.stem + "_converted")
        if output.exists():
            print(f'The file "{output}" already exists.')
            return 1
    try:
        convert_file(filename, inputs.fields, output)
    except ValueError as exception:
        print(exception)
        return 1
    print(f'Converted {", ".join(inputs.fields)} and saved to "{output}".')
    return 0


# %% Script
if __name__ == "__main__":
    sys.exit(main())
