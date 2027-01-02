# Change Log

## January 2027 (by David C. Stauffer)

* Made the `have_display`, `nan_equal` and `sum_squares` functions public, and fixed `nan_equal` for NaNs when numpy isn't installed.
* Fixed the Kalman filter plots for groups with states that are missing or out of order, and for blank channel names, where the saved plots could overwrite each other.
* Changed `dcs tests -n 1` to run the same as without the option, instead of in parallel with one worker.

## December 2026 (by David C. Stauffer)

* Released v3.12, which incorporates AI support to start expanding the documentation and test cases, and fixes the bugs that they found.

### Changes that may need updates to your code

* Changed the HDF5 files to store the type of any dates. Older files with dates must be updated with the `convert_hdf5_dates.py` script. The format is described in the README.
* Removed `save_convert_hdf5`, `save_restore_hdf5`, the `convert_dates` option for `load`, and the `subclasses` option for `Kf.load`. Any `_datetime_fields` and `_string_fields` methods are now ignored.
* Changed the `enums` input to `load_matlab` to need python enumerations or lists of their members.
* Changed `find_earth_intersect` to return NaNs when the Earth is behind the given position, or the pointing vector is all zeros.
* Changed `bf_smoother` to also smooth the first point, and return the information vector and matrix for it.
* Changed `chop` for the `Kf` classes with `include_last=False` and `return_ends=True` to keep the final time in the last output.
* Changed unsupported options to raise errors: `inplace` and `return_stats` in `fix_rollover`, and truth in `plot_position` and `plot_velocity`.
* Changed the altitudes in `plot_map_3d` to use `earth_units`.
* Raised the minimum versions of the optional dependencies to ones that work with numpy v2.

### Corrections that change numerical results

* Corrected the Greenwich sidereal time, which was off by 0.49 degrees, and affects all conversions between the IJK (or RA/Dec) and SEZ (or Az/El) frames.
* Corrected the Earth rotation in `quat_eci_2_ecf`, which was off by up to about 16 arcseconds (500 meters at the Earth's surface).
* Corrected the velocities from `rv_ijk_2_sez`, `rv_sez_2_ijk` and `rv_sez_2_aer`, and the position from `rv_ijk_2_sez`.
* Corrected `rv_2_oe` for equatorial and circular orbits, `advance_elements` and `advance_true_anomaly` for hyperbolic orbits, and `two_line_elements` for years before 2000.
* Corrected the `milliarcsecond` and `microarcsecond` unit conversions, which were off by 1e6 and 1e12.
* Corrected the "sofair" algorithm in `ecf2geod` near the poles, and the trust radius and convergence checks in `run_bpe`.
* Corrected the rounding in `round_datetime` (issue 16), `round_np_datetime` and `round_time`.
* Corrected the percentages from `cdf_x` in `plot_histogram`, and the storm level colors in `plot_kp`.

### Other additions and fixes

* Added the `-n` option to `dcs tests` to run them in parallel using `pytest-xdist`.
* Added `Opts.match_date_form`, so that the plotting functions and their limits work with any type of date.
* Fixed `Kf`, `KfInnov` and `KfRecord` to save, load, chop and combine any type of dates and custom innovations. `Kf` files are now compressed.
* Fixed `get_parameter` and `set_parameter`, where setting one element of a matrix could overwrite the whole row.
* Fixed `convert_num_dt_to_np` for floats and arrays, and the quaternion functions to keep the array ordering of their inputs.
* Fixed `load_hdf5` and `save_hdf5` for nested data, `load_matlab` for empty arrays, and `read_bit_stream` at the end of the file.
* Fixed the map and Kalman filter plots for wrong units, labels and titles, maps that cross 180 degrees longitude, and skipped active states.
* Fixed many plotting functions for missing, empty or single inputs, and crashes when there is no usable display.
* Fixed `execute` to use the given `env` values, importing jax after `slog`, and the built package, which couldn't be imported.
* Corrected and filled in the missing parts of the docstrings.

## August 2025 (by David C. Stauffer)

* Large refactor of plotting routines.

## June 2025 (by David C. Stauffer)

* Moved setup_dir, read/write text files into slog module.

## February 2025 (by David C. Stauffer

* Drop explicit ClassVar typing for enums

## June 2024 (by David C. Stauffer)

* Drop support for Python v3.9, and use newer typing features like dict, list, tuple and | for Union

## November 2020 (by David C. Stauffer)

* Made to work with just core Python, although with very limited functionality

## July 2020 (by David C. Stauffer)

* Add logging and batch estimation capabilities
* Split the plotting portions into a separate submodule, which allows for delayed importing of matplotlib
* Put aerospace, estimation, and health into submodules

## December 2015 (by David C. Stauffer)

* Updated to no longer support Python v2.7.  Too many of the newer language features were appealing and couldn't be used if compatibility was a concern.

## March 2015 (by David C. Stauffer)

* Original release of dstauffman
