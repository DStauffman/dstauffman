# AGENTS.md for dstauffman

## Project Overview
- **Name:** `dstauffman`
- **Purpose:** Generic Python utilities for aerospace and scientific applications.
- **Language:** Python 3.12+ (the project metadata currently supports Python `<4.0`).
- **Primary tools:** `ruff`, `pytest`, `mypy`, `ty`, `black`, and `pylint`.
- **Related repositories:** `nubs` (Numba support utilities) and `slog` (logging and enumeration utilities) are independent sibling repositories, not directories in this repository.

## Repository Structure
- `dstauffman/` – Main package source code.
- `dstauffman/tests/` – Test suite for the main package.
- `dstauffman/commands/` – Command-line command implementations.
- `scripts/` – Example and utility scripts packaged with the project.
- `docs/` – Historical user-guide material; normally not relevant to implementation work.
- `images/` – PNG assets used by GUIs and documentation.
- `results/` – Reserved location for generated simulation output; do not commit generated results unless explicitly requested.
- `shell/` – Shell and batch wrappers for running project tools.
- `pyproject.toml` – Project metadata and tool configuration.

## Repository Boundaries and Dependencies
- Work in this repository only changes `dstauffman` unless the task explicitly requests changes to `nubs` or `slog`.
- The sibling repositories are expected at `../nubs` and `../slog` for local development. They are configured as local sources in `pyproject.toml`.
- Do not describe or treat `nubs/` and `slog/` as subdirectories, subpackages, or test suites of this repository.
- When changing an interface shared with either dependency, coordinate compatible changes in that repository separately and test the integration from this repository.

## Linting and Formatting
- Activate the static-analysis environment when available: `onst`.
- Format code: `black .` or `ruff format .`.
- Check Black formatting: `black --check .`.
- Lint: `ruff check .`.
- Apply safe Ruff fixes: `ruff check . --fix`.
- Type check: `mypy`.
- Run additional type checks: `ty check .`.
- Treat `pyproject.toml` as authoritative for current tool versions, target Python versions, included paths, and per-file exceptions.

## Running Tests
- Activate the testing environment when available: `onpy`.
- Run all tests through the project CLI: `dcs tests`.
- Run them in parallel with `dcs tests -n 8`, or `-n -1` for all cores, which needs `pytest-xdist`. When using pytest directly, include `--dist loadfile`, as tests within a file can share temporary files.
- Run doctests: `dcs tests --doctest` when supported; confirm CLI options with `dcs tests --help`.
- Run a single test file: `python -m pytest dstauffman/tests/test_specific_file.py`.
- Run a single test: `python -m pytest dstauffman/tests/test_specific_file.py::test_function_name`.
- Run tests with coverage: `dcs coverage` or use the project's documented coverage command options.
- Use `dcs --help` and `dcs <command> --help` to verify available CLI commands and flags rather than carrying forward commands from another repository.

## Command-Line Interface
- The installed console script is `dcs`, implemented by `dstauffman.__main__:main`.
- Commands currently include `coverage`, `help`, `tests`, and `version`.
- The `enforce` and `make_init` commands moved to the separate `drepo` repository.
- Place new command functionality in `dstauffman/commands/` and expose it through the existing command dispatch pattern when appropriate.

## Code Style Guidelines

### Imports
- Follow Ruff/isort ordering: future imports, standard library, third-party, `nubs`/`slog`, first-party `dstauffman`, then local relative imports.
- Use absolute imports for cross-module project imports, for example `from dstauffman.utils import magnitude`.
- Use relative imports only for intra-package references when they improve clarity.
- Avoid wildcard imports; import explicit symbols.

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import slog

from dstauffman.utils import magnitude

from .local_helper import helper_function
```

### Formatting
- Maximum line length is 128 characters.
- Always wrap `__init__.py` files at 100 characters. Fill each line before continuing it with a backslash, and align the continued names with the first one.
- Use four spaces for indentation and double quotes for strings.
- Let Black or Ruff format code; do not manually fight the formatter.
- Prefer trailing commas in multiline literals and calls to keep diffs small.
- Use two blank lines between top-level definitions and one blank line between class methods.

### Types
- Add type annotations to public functions and methods.
- Use built-in generic types where appropriate (for example, `list[str]` and `dict[str, int]`) and `typing` constructs such as `TypedDict` and `Protocol` for more complex interfaces.
- Use `numpy.typing` types for NumPy arrays when applicable.
- Keep type-checking changes compatible with the local sibling `nubs` and `slog` sources configured in `pyproject.toml`.

### Naming
- Modules and packages use `lowercase_with_underscores`.
- Classes use `CapWords`; functions, methods, variables, and arguments use `lowercase_with_underscores`.
- Constants use `UPPERCASE_WITH_UNDERSCORES`.
- Avoid single-letter names except in short loops or conventional mathematical contexts.
- Use one leading underscore for internal names. Use double underscores only when name mangling is genuinely intended.

### Order Within a Module
- Define classes before functions, and private before public within each: private classes, public classes, private functions, and then public functions.
- This applies to module-level definitions, including in scripts, but not to the methods within a class.
- In test files, put the helpers in this same order, and then the test classes.
- The only exception is when Python needs an item to exist first, such as a base class, decorator or default value.

### Errors and Logging
- Raise specific, informative exceptions rather than returning error codes.
- Catch specific exception types; avoid bare `except` clauses.
- Use `slog` for production logging where logging is appropriate; do not add `print` statements to library code.
- Use `try`/`except`/`else`/`finally` and context managers deliberately for resource handling and cleanup.

### Documentation
- Write and maintain docstrings for public modules, classes, functions, and methods.
- Follow the existing NumPy- or Google-style conventions in the surrounding module.
- Use triple-double-quoted docstrings, documenting parameters, return values, errors, and examples where useful.

### General Practices
- Define `__all__` when a module needs to control its intended public exports.
- Do not use mutable default arguments; use `None` and construct the mutable object inside the function.
- Prefer `pathlib.Path` for filesystem work.
- Prefer f-strings for formatting.
- Use `numpy.isclose` or related NumPy testing helpers for floating-point comparisons where exact equality is inappropriate.
- Write focused tests using Arrange-Act-Assert.

## Before Submitting Changes
- Run targeted tests for the changed code, then `dcs tests` when practical.
- Run formatting and lint checks relevant to changed files, at minimum `ruff check .` and `black --check .`.
- Run `mypy` and/or `ty check .` for type-sensitive changes when the environment supports them.
- Update `CHANGELOG.md` for significant user-facing changes, especially release-bound changes.
- Do not add application-specific, sensitive, or export-controlled data to this generic utilities repository.
- Ensure new files comply with the license in `LICENSE.txt` when a header is required by the project convention.
