# Change Log

## December 2026 (by David C. Stauffer)

* Released v3.12, which incorporates AI support to start expanding the documentation and test cases, and fixes the bugs that they found.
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
* Changed `find_earth_intersect` and `find_earth_intersect_wrapper` to return NaNs when the Earth is behind the given position, instead of a location on the far side of it. They also return NaNs when the pointing vector is all zeros, instead of the given position.
* Changed the "sofair" algorithm in `ecf2geod` to pass NaNs through to the output, instead of raising an error.
* Changed the quaternion functions to keep the array ordering (C or Fortran) of their inputs. Mixed orders return C.
* Fixed `execute` and `execute_wrapper` to use the given `env` values, which were being ignored.
* Fixed `dcs tests` to use the verbose option with the unittest runner, where it was being ignored.
* Fixed `get_parameter` and `set_parameter` to use any number of indices. Previously anything past the second one was ignored, so setting one element of a matrix could overwrite the whole row.
* Corrected the Earth rotation in `quat_eci_2_ecf`, where the equation of the equinoxes was 15 times too small. This changes the results by up to about 16 arcseconds (500 meters at the Earth's surface).
* Fixed `rv_2_oe` for equatorial orbits with an argument of periapsis between 180 and 360 degrees, where it returned the angle on the other side of the orbit.
* Fixed `rv_2_oe` for circular orbits, where the true anomaly, argument of latitude and true longitude ignored the position. The true anomaly is now measured from the ascending node, or from the X axis if the orbit is also equatorial.
* Fixed `advance_elements` to also update the argument of latitude and the true longitude.
* Fixed `two_line_elements` to use years from 1957 to 1999, which were being read as 2057 to 2099.
* Fixed `Kf`, `KfInnov` and `KfRecord` to chop dates when only given one time bound, to use `return_ends=True` with dates or without both time bounds, and to combine data with only one axis or state.
* Changed `chop` for `Kf`, `KfInnov` and `KfRecord` with `include_last=False` and `return_ends=True` to put the point at the final time in the last output, instead of dropping it.
* Fixed `Kf.load` so that the result can be chopped, combined and saved again.
* Fixed `make_categories_plot` with `single_lines=True` to put each channel on its own row, to use the correct window titles, and to apply the time label, display limits, `plot_zero` and `ylims` to every category.
* Fixed `correlate_prn` to allow the shift to be a single integer, instead of raising an error.
* Fixed `run_bpe` to expand the trust radius when the last step didn't go far enough, instead of when it went too far, and to multiply by `grow_radius` instead of adding it. This changes the number of iterations, and can slightly change the results.
* Changed `run_bpe` to use `tol_cosmax_grad` as a convergence check. Previously it had no effect.
* Fixed `plot_attitude` and `plot_los` to work when only one of the inputs has the field to plot, which `plot_los` always needed for a single input.
* Changed `fix_rollover` to raise an error for the `inplace` and `return_stats` options. Previously `inplace` turned off the acceleration checks and `return_stats` crashed. Also removed a recursive check that could never run.
* Fixed `round_datetime` to include the fractional seconds when rounding to an odd number of seconds, where 0.75 seconds was rounded down (issue 16). It also now works with time zones and fractional intervals.
* Fixed `round_np_datetime` when the time delta is an odd number, where it could round up too early, skip a step or raise an error, and to pass NaTs through to the output. This also fixes NaTs in `floor_np_datetime`.
* Fixed `round_time` to use the units of `t_round` for numeric times, instead of assuming it was in nanoseconds.
* Fixed `convert_num_dt_to_np` to work with floats and arrays, as documented. Previously it only worked with a single integer.
* Fixed `plot_innovations` to use the units from the second filter when it is the only one, and to only use sigma for the normalized innovations.
* Fixed `plot_covariance` and `plot_states` when the active states skip a number or are not given, instead of raising an error.
* Fixed `plot_innov_hist` to include the axis in the title, so that saving the plots doesn't overwrite any of them, and to work when there are no normalized innovations.
* Fixed `plot_position` to use the correct units for each field when plotting position and velocity together, and changed it and `plot_velocity` to raise an error if given truth, instead of ignoring it.
* Fixed `save_images_to_pdf` to work with a single figure, where it never created the file, and to save the title and author.
* Added the `Opts.match_date_form` method to convert the time units and limits to match the data being plotted, and used it in all of the plotting functions with time limits in `opts`. Now `plot_time_history`, `plot_time_difference` and `plot_bar_breakdown` work with dates without specifying the time units, and the limits can be any type of date.
* Fixed `plot_phases` (and `plot_tci`) to work with a vector or list of dates.
* Fixed `get_figure_title` to use the plot titles when there is no window manager, or when the window or overall title is empty.
* Fixed `make_bar_plot` so that NaNs in one channel don't create gaps in the channels stacked above it, and to raise a clear error if the channels have different time vectors.
* Allowed a tuple of plot types in `storefig`.
* Fixed `plot_map` with `units="rad"` to show the default land, and to use the correct sizes for the arrows and event circles. Arrows are now also correct when crossing 180 degrees longitude, and longitudes outside of +/- 180 degrees are shifted onto the map instead of being dropped.
* Fixed `plot_map_3d` to apply `earth_units` to everything instead of only the globe, to use `latlon_units`, to put the arrows along the orbit instead of at the center of the Earth, and to not swap the latitude and longitude of the map labels. The altitudes are now in `earth_units`, and the globe is an ellipsoid.
* Fixed `plot_map` and `plot_map_3d` with `land_colors="multi"` to work with custom land names without specifying `map_colors`.
* Fixed `get_map_data` to work with countries that have both holes and multiple pieces.
* Corrected docstrings that didn't match the code, such as wrong descriptions, array sizes, units, default values and options that didn't exist.
* Filled in the missing parameters, returns, raises, attributes and examples in the docstrings, and replaced the examples that didn't show any results.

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
