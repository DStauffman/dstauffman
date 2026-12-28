# Change Log

## December 2026 (by David C. Stauffer)

* Corrected the Greenwich sidereal time constant `JULIAN["tg0_2000"]`, which was off by 0.49 degrees. This changes the results of `long_2_sidereal`, `sidereal_2_long`, `geo_loc_2_ijk` and all the conversions between the IJK (or RA/Dec) and SEZ (or Az/El) frames.
* Corrected the velocities from `rv_ijk_2_sez`, `rv_sez_2_ijk` and `rv_sez_2_aer`, and the position from `rv_ijk_2_sez`.
* Allowed `ijk_2_sez`, `sez_2_ijk` and `eclipse_fraction` to mix single and multiple inputs.
* Wrapped the right ascension from `get_sun_radec_approx` to be from 0 to 2*pi, and protected `beta_from_oe` from round-off.
* Fixed `load_matlab` to decode MATLAB enumerations by name. It previously could return the wrong values without any error. The `enums` input must now contain python enumerations or lists of their members.
* Fixed the "sofair" algorithm in `ecf2geod` to be accurate at and near the poles, where it could return NaNs.
* Fixed `advance_true_anomaly` and `advance_elements` for hyperbolic orbits that are before or long past periapsis, and exposed `anomaly_mean_2_hyperbolic`, which no longer needs scipy.
* Fixed `bf_smoother` to also smooth the first point. The returned information vector and matrix are now for the first point instead of the second one.
* Fixed `load_matlab` to load empty arrays as empty, instead of as their size.
* Fixed `read_bit_stream` to reset to the correct location when it reaches the end of the file.
* Corrected the `milliarcsecond` and `microarcsecond` factors in `get_factors` and `get_unit_conversion`, which were too large by 1e6 and 1e12, with inverses that were too small by the same amounts.
* Fixed `run_pytests` (and thus `dcs tests`) and the custom plot toolbar from crashing python when there is no usable display.
* Fixed `figmenu` and `align_plots` to leave figures alone that don't use Qt windows, instead of raising errors.
* Displays on macOS and Wayland are now recognized.
* Fixed the built package, which didn't contain a `dstauffman` package that could be imported.
* Raised the minimum versions of the optional dependencies to ones that work with numpy v2, and added keras to the `aiml` option.
* Set the `JAX_LOGGING_LEVEL` environment variable to "INFO" when not already specified, as jax couldn't be imported after `slog`.
* Fixed `run_bpe` to set `num_iters` in the results, which was always zero.
* Changed `find_earth_intersect` and `find_earth_intersect_wrapper` to return NaNs when the Earth is behind the given position, instead of a location on the far side of it.
* Changed the "sofair" algorithm in `ecf2geod` to pass NaNs through to the output, instead of raising an error.
* Changed the quaternion functions to keep the array ordering (C or Fortran) of their inputs. Mixed orders return C.
* Fixed `execute` and `execute_wrapper` to use the given `env` values, which were being ignored.
* Fixed `dcs tests` to use the verbose option with the unittest runner, where it was being ignored.
* Fixed `get_parameter` and `set_parameter` to use any number of indices. Previously anything past the second one was ignored, so setting one element of a matrix could overwrite the whole row.
* Fixed `make_categories_plot` with `single_lines=True` to put each channel on its own row, to use the correct window titles, and to apply the time label, display limits, `plot_zero` and `ylims` to every category.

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
