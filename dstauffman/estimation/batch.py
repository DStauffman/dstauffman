r"""
Code necessary for doing batch parameter estimation analysis.

This module is designed to be arbitrary enough to be called with many different models.

Notes
-----
#.  Written by David C. Stauffer in May 2015 and continued in April 2016.  This work is based
    loosely on prior experience at Lockheed Martin using the GOLF/BPE code with GARSE, but all the
    numeric algorithms are re-coded from external sources to avoid any potential proprietary issues.

"""  # pylint: disable=too-many-lines

# ruff: noqa: N806

# %% Imports
from __future__ import annotations

from copy import deepcopy
import doctest
from itertools import repeat
import logging
from pathlib import Path
import time
from typing import Any, ClassVar, Literal, overload, TYPE_CHECKING
import unittest

from nubs import ncjit
from slog import LogLevel, make_dir

from dstauffman import (
    Frozen,
    HAVE_NUMPY,
    load_method,
    mat_divide,
    MultipassExceptionWrapper,
    parfor_wrapper,
    pprint_dict,
    SaveAndLoad,
)

if HAVE_NUMPY:
    import numpy as np
    from numpy.linalg import norm

    inf = np.inf
    isnan = np.isnan
    nan = np.nan
else:
    from math import inf, isnan, nan  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike, NDArray

    _I = NDArray[np.int_]
    _N = NDArray[np.floating]
    _M = NDArray[np.floating]  # 2D
    _Number = int | float | _I | _N

# %% Globals
logger = logging.getLogger(__name__)


# %% OptiOpts
class OptiOpts(Frozen):
    r"""
    Optimization options for the batch parameter estimator.

    Attributes
    ----------
    model_func : callable
        Model to run, called as `model_func(**model_args)`
    model_args : dict
        Arguments to the model
    cost_func : callable
        Function that calculates the innovations, called as `cost_func(results, **model_args, **cost_args)`
    cost_args : dict
        Additional arguments to the cost function
    get_param_func : callable
        Function that gets the current parameter values, called as `get_param_func(names=names, **model_args)`
    set_param_func : callable
        Function that updates the parameter values, called as `set_param_func(names=names, values=values, **model_args)`
    output_folder : class pathlib.Path
        Folder to save the results to, default is None, meaning that nothing is saved
    output_results : class pathlib.Path
        Name of the file to save the results to within the output folder
    params : list of class OptiParam
        Parameters to estimate
    start_func : callable
        Optional function to run before the first simulation, called as `start_func(**model_args)`, which returns a dictionary
    final_func : callable
        Optional function to run before the final simulation, which gets the model arguments, plus the output of `start_func`
    slope_method : str
        How to calculate the slopes, from {"one_sided", "two_sided"}
    is_max_like : bool
        Whether to do a maximum likelihood estimate instead of least squares
    search_method : str
        How to search for a better set of parameters, from {"trust_region", "levenberg_marquardt"}
    max_iters : int
        Maximum number of iterations to run
    tol_cosmax_grad : float
        Convergence tolerance for the gradient, as the largest cosine of the angle between the innovations and the change in
        them from any one parameter
    tol_delta_step : float
        Convergence tolerance for the length of the parameter step
    tol_delta_cost : float
        Convergence tolerance for the predicted change in the cost
    step_limit : int
        Maximum number of times to shrink the step within one iteration
    x_bias : float
        Shapes the trust region search between the Cauchy point and the Newton point, where zero is at the Newton point
    grow_radius : float
        Factor to use when increasing the trust radius
    shrink_radius : float
        Factor to use when decreasing the trust radius
    trust_radius : float
        Initial radius of the trusted parameter change region
    max_cores : int
        Maximum number of cores to use, with None to not run in parallel, and -1 to use them all

    Methods
    -------
    pprint : Displays a pretty print version of the class.

    See Also
    --------
    run_bpe : Runs the estimator, with an example that sets all the required options.

    Notes
    -----
    #.  The cost_args are additional arguments to the cost function, plus anything in model args.

    Examples
    --------
    >>> from dstauffman.estimation import OptiOpts, OptiParam
    >>> opti_opts = OptiOpts()
    >>> opti_opts.params = [OptiParam("slope", best=1.0), OptiParam("offset", best=0.0)]
    >>> opti_opts.slope_method = "two_sided"
    >>> print(opti_opts.search_method)
    trust_region

    """

    def __init__(self) -> None:
        # fmt: off
        # specifically required settings
        self.model_func: Callable | None       = None
        self.model_args: dict[str, Any] | None = None
        self.cost_func: Callable | None        = None
        self.cost_args: dict[str, Any] | None  = None
        self.get_param_func: Callable | None   = None
        self.set_param_func: Callable | None   = None
        self.output_folder: Path | None        = None
        self.output_results: Path | None       = Path("bpe_results.hdf5")
        self.params: list[OptiParam] | None    = None
        self.start_func: Callable | None       = None
        self.final_func: Callable | None       = None

        # less common optimization settings
        self.slope_method: str      = "one_sided"  # from {"one_sided", "two_sided"}
        self.is_max_like: bool      = False
        self.search_method: str     = "trust_region"  # from {"trust_region", "levenberg_marquardt"}
        self.max_iters: int         = 10
        self.tol_cosmax_grad: float = 1e-4
        self.tol_delta_step: float  = 1e-20
        self.tol_delta_cost: float  = 1e-20
        self.step_limit: int        = 5
        self.x_bias: float          = 0.8
        self.grow_radius: float     = 2.0
        self.shrink_radius: float   = 0.5
        self.trust_radius: float    = 1.0
        self.max_cores: int | None  = None  # set to a number to parallelize, use -1 for all
        # fmt: on

    def __eq__(self, other: object) -> bool:
        r"""Check for equality based on the values of the fields."""
        # if not of the same type, then they are not equal
        if not isinstance(other, type(self)):
            return False
        # loop through the fields, and if any are not equal, then it's not equal
        return all(getattr(self, key) == getattr(other, key) for key in vars(self))

    __hash__ = None  # type: ignore[assignment]


# %% OptiParam
class OptiParam(Frozen):
    r"""
    Optimization parameter to be estimated by the batch parameters estimator.

    Parameters
    ----------
    name : str
        Name of the parameter to be optimized
    best : float, optional, default is NaN
        Best initial guess of the value
    min_ : float, optional, default is -Inf
        Minimum parameter value allowed
    max_ : float, optional, default is Inf
        Maximum parameter value allowed
    minstep : float, optional, default is 0.0001
        Minimum parameter value step allow when calculating gradients
    typical : float, optional, default is 1.
        Typical value of the parameter, used when normalizing

    Methods
    -------
    get_array : (static) Returns the values from a list of OptiParams
    get_names : (static) Returns the names from a list of OptiParams
    pprint : Prints a pretty summary version of the class

    Examples
    --------
    >>> from dstauffman.estimation import OptiParam
    >>> params = []
    >>> params.append(OptiParam("magnitude", best=2.5, min_=-10, max_=10, typical=5, minstep=0.01))
    >>> params.append(OptiParam("frequency", best=20, min_=1, max_=1000, typical=60, minstep=0.01))
    >>> params.append(OptiParam("phase", best=180, min_=0, max_=360, typical=100, minstep=0.1))

    >>> print(OptiParam.get_array(params, "best"))  # doctest: +NORMALIZE_WHITESPACE
    [ 2.5 20. 180. ]

    >>> print(OptiParam.get_names(params))
    ['magnitude', 'frequency', 'phase']

    """

    def __init__(
        self,
        name: str,
        *,
        best: float = nan,
        min_: float = -inf,
        max_: float = inf,
        minstep: float = 1e-4,
        typical: float = 1.0,
    ) -> None:
        self.name = name
        self.best = best
        self.min_ = min_
        self.max_ = max_
        self.minstep = minstep
        self.typical = typical

    def __eq__(self, other: object) -> bool:
        r"""Check for equality between two OptiParam instances."""
        # if not of the same type, then they are not equal
        if not isinstance(other, type(self)):
            return False
        # loop through the fields, and if any are not equal (or both NaNs), then it's not equal
        for key in vars(self):
            v1 = getattr(self, key)
            v2 = getattr(other, key)
            if v1 != v2 and (not isnan(v1) or not isnan(v2)):
                return False
        # if it made it all the way through the fields, then things must be equal
        return True

    __hash__ = None  # type: ignore[assignment]

    @staticmethod
    def get_array(opti_param: list[OptiParam], type_: str = "best") -> _N:
        r"""
        Get a numpy vector of all the optimization parameters for the desired type.

        Parameters
        ----------
        opti_param : list of class OptiParam
            List of optimization parameters
        type_ : str, optional, from {"best", "min", "min_", "max", "max_", "minstep", "typical"}
            Array of values from the list of optimization parameters

        Returns
        -------
        (N, ) ndarray
            Value from each parameter

        Raises
        ------
        ValueError
            If type_ is not one of the allowed options

        Examples
        --------
        >>> from dstauffman.estimation import OptiParam
        >>> params = []
        >>> params.append(OptiParam("magnitude", best=2.5, min_=-10, max_=10, typical=5, minstep=0.01))
        >>> params.append(OptiParam("frequency", best=20, min_=1, max_=1000, typical=60, minstep=0.01))
        >>> params.append(OptiParam("phase", best=180, min_=0, max_=360, typical=100, minstep=0.1))

        >>> print(OptiParam.get_array(params, "best"))  # doctest: +NORMALIZE_WHITESPACE
        [ 2.5 20. 180. ]

        """
        # check for valid types
        if type_ in {"best", "min_", "max_", "minstep", "typical"}:
            key = type_
        elif type_ in {"min", "max"}:
            key = type_ + "_"
        else:
            raise ValueError(f'Unexpected type of "{type_}"')
        # pull out the data
        out = np.array([getattr(x, key) for x in opti_param])
        return out

    @staticmethod
    def get_names(opti_param: list[OptiParam]) -> list[str]:
        r"""
        Get the names of the optimization parameters as a list.

        Parameters
        ----------
        opti_param : list of class OptiParam
            List of optimization parameters

        Returns
        -------
        list of str
            Name of each parameter

        Examples
        --------
        >>> from dstauffman.estimation import OptiParam
        >>> params = []
        >>> params.append(OptiParam("magnitude", best=2.5, min_=-10, max_=10, typical=5, minstep=0.01))
        >>> params.append(OptiParam("frequency", best=20, min_=1, max_=1000, typical=60, minstep=0.01))
        >>> params.append(OptiParam("phase", best=180, min_=0, max_=360, typical=100, minstep=0.1))

        >>> print(OptiParam.get_names(params))
        ['magnitude', 'frequency', 'phase']

        """
        names = [x.name for x in opti_param]
        return names


# %% BpeResults
class BpeResults(Frozen, metaclass=SaveAndLoad):
    r"""
    Batch Parameter Estimator Results.

    Attributes
    ----------
    param_names : list of bytes
        Names of the estimated parameters, encoded as UTF-8
    begin_params : (N, ) ndarray
        Initial parameter values
    begin_innovs : (M, ) ndarray
        Innovations from the initial parameters
    begin_cost : float
        Cost from the initial parameters
    num_evals : int
        Number of times that the model was run
    num_iters : int
        Number of iterations that were run
    costs : list of float
        Cost at the start, after each iteration, and from the final simulation
    correlation : (N, N) ndarray
        Correlation matrix of the final parameters
    info_svd : (N, N) ndarray
        Right singular vectors of the Jacobian, with one vector per row
    covariance : (N, N) ndarray
        Covariance matrix of the final parameters
    final_params : (N, ) ndarray
        Final parameter values
    final_innovs : (M, ) ndarray
        Innovations from the final parameters
    final_cost : float
        Cost from the final parameters

    Examples
    --------
    >>> from dstauffman.estimation import BpeResults
    >>> bpe_results = BpeResults()
    >>> bpe_results.costs = [100.0, 10.0, 1.0]
    >>> print(bpe_results.costs[-1])
    1.0

    """

    save: Callable[[Path | None], None]

    def __init__(self) -> None:
        # fmt: off
        self.param_names: list[bytes] | None = None
        self.begin_params: _N | None         = None
        self.begin_innovs: _N | None         = None
        self.begin_cost: float | None        = None
        self.num_evals: int                  = 0
        self.num_iters: int                  = 0
        self.costs: list[float]              = []
        self.correlation: _M | None          = None
        self.info_svd: _M | None             = None
        self.covariance: _M | None           = None
        self.final_params: _N | None         = None
        self.final_innovs: _N | None         = None
        self.final_cost: float | None        = None
        # fmt: on

    def __str__(self) -> str:
        r"""
        Print all the fields of the Results.

        Examples
        --------
        >>> from dstauffman.estimation import BpeResults
        >>> bpe_results = BpeResults()
        >>> bpe_results.param_names  = ["a".encode("utf-8")]
        >>> bpe_results.begin_params = [1]
        >>> bpe_results.final_params = [2]
        >>> print(bpe_results)
         BpeResults
          begin_params = [1]
          begin_cost   = None
          num_evals    = 0
          num_iters    = 0
          final_params = [2]
          final_cost   = None
          correlation  = None
          info_svd     = None
          covariance   = None
          costs        = []

        """
        # fields to print
        keys = [
            "begin_params",
            "begin_cost",
            "num_evals",
            "num_iters",
            "final_params",
            "final_cost",
            "correlation",
            "info_svd",
            "covariance",
            "costs",
        ]
        # dictionary of key/values to print
        dct = {key: getattr(self, key) for key in keys}
        # name of class to print
        name = " BpeResults"
        text = pprint_dict(dct, name=name, indent=2, align=True, disp=False)
        return text

    def pprint(self) -> None:  # type: ignore[override]  # pylint: disable=arguments-differ  # ty: ignore[incompatible-method-override]
        r"""
        Print summary results.

        Examples
        --------
        >>> from dstauffman.estimation import BpeResults
        >>> bpe_results = BpeResults()
        >>> bpe_results.param_names  = ["a".encode("utf-8")]
        >>> bpe_results.begin_params = [1]
        >>> bpe_results.final_params = [2]
        >>> bpe_results.pprint()
        Initial cost: None
        Initial parameters:
                a = 1
        Final cost: None
        Final parameters:
                a = 2

        """
        if self.param_names is None or self.begin_params is None or self.final_params is None:
            return
        # get the names of the parameters
        names = [name.decode("utf-8") for name in self.param_names]
        dct1 = {name.replace("param.", "param.ix(c)."): self.begin_params[i] for (i, name) in enumerate(names)}
        dct2 = {name.replace("param.", "param.ix(c)."): self.final_params[i] for (i, name) in enumerate(names)}
        # print the initial cost/values
        print(f"Initial cost: {self.begin_cost}")
        pprint_dict(dct1, name="Initial parameters:", indent=8)
        # print the final cost/values
        print(f"Final cost: {self.final_cost}")
        pprint_dict(dct2, name="Final parameters:", indent=8)

    @classmethod
    def load(cls, filename: Path | None = None) -> BpeResults:
        r"""
        Load the object from disk.

        Parameters
        ----------
        filename : class pathlib.Path
            Name of the file to load

        Returns
        -------
        out : class BpeResults
            Results from the file

        Raises
        ------
        ValueError
            If no filename is given

        Examples
        --------
        >>> from dstauffman.estimation import BpeResults
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> bpe_results = BpeResults()
        >>> bpe_results.costs = [100.0, 10.0, 1.0]
        >>> with TemporaryDirectory() as folder:
        ...     filename = Path(folder) / "bpe_results.hdf5"
        ...     bpe_results.save(filename)
        ...     bpe_results2 = BpeResults.load(filename)
        >>> print(len(bpe_results2.costs))
        3

        """
        out: BpeResults = load_method(cls, filename=filename)
        out.num_evals = int(out.num_evals)
        out.num_iters = int(out.num_iters)
        out.costs = list(out.costs)
        return out


# %% CurrentResults
class CurrentResults(Frozen, metaclass=SaveAndLoad):
    r"""
    Current results used as temporary values through the analysis.

    Attributes
    ----------
    trust_rad : float
        Current radius of the trusted parameter change region
    params : (N, ) ndarray
        Best parameter values so far
    innovs : (M, ) ndarray
        Innovations from the best parameters
    cost : float
        Cost from the best parameters

    Examples
    --------
    >>> from dstauffman.estimation import CurrentResults
    >>> cur_results = CurrentResults()
    >>> print(cur_results)
     Current Results:
      Trust Radius: None
      Best Cost: None
      Best Params: None

    """

    load: ClassVar[Callable[[Path | None], CurrentResults]]
    save: Callable[[Path | None], None]

    def __init__(self) -> None:
        # fmt: off
        self.trust_rad: float | None = None
        self.params: _N | None       = None
        self.innovs: _N | None       = None
        self.cost: float | None      = None
        # fmt: on

    def __str__(self) -> str:
        r"""Print a useful summary of results."""
        text = [" Current Results:"]
        text.append(f"  Trust Radius: {self.trust_rad}")
        text.append(f"  Best Cost: {self.cost}")
        text.append(f"  Best Params: {self.params}")
        return "\n".join(text)


# %% _print_divider
def _print_divider(new_line: bool = True, level: int = LogLevel.L5) -> None:
    r"""
    Print some characters to the std out to break apart the different steps within the model.

    Parameters
    ----------
    new_line : bool, optional
        Whether to include a newline in the print statement
    level : int or LogLevel
        Level of logging

    Examples
    --------
    >>> from dstauffman.estimation.batch import _print_divider
    >>> _print_divider() # prints to logger

    """
    # log line separators
    if new_line:
        logger.log(level, " ")
    logger.log(level, "******************************")


# %% Functions - _calc_sum_squares
@overload
def _calc_sum_squares(data: ArrayLike, axis: None = ..., keepdims: bool = ..., ignore_nans: bool = ...) -> float | int: ...
@overload
def _calc_sum_squares(data: ArrayLike, axis: int, keepdims: Literal[False] = ..., ignore_nans: bool = ...) -> _Number: ...
@overload
def _calc_sum_squares(data: ArrayLike, axis: int, keepdims: Literal[True], ignore_nans: bool = ...) -> NDArray: ...
def _calc_sum_squares(data: ArrayLike, axis: int | None = None, keepdims: bool = False, ignore_nans: bool = False) -> _Number:
    r"""
    Calculate the sum of squares of a number series.

    Parameters
    ----------
    data : array_like
        input data
    axis : int, optional
        Axis along which RMS is computed. The default is to compute the RMS of the flattened array.
    keepdims : bool, optional
        If true, the axes which are reduced are left in the result as dimensions with size one.
        With this option, the result will broadcast correctly against the original `data`.
    ignore_nans : bool, optional, default is False
        Whether to ignore NaNs when doing the sum

    Returns
    -------
    out : ndarray
        RSS results

    See Also
    --------
    numpy.sum, numpy.nansum, numpy.conj

    Notes
    -----
    #.  Written by David C. Stauffer in April 2016.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _calc_sum_squares
    >>> out = _calc_sum_squares([0, 1, 0, -1])
    >>> print(out)
    2

    """
    # check for empty data
    if not np.isscalar(data) and len(data) == 0:  # type: ignore[arg-type]
        return np.nan
    # do the root-mean-square, but use x * conj(x) instead of square(x) to handle complex numbers correctly
    if not ignore_nans:
        out = np.sum(data * np.conj(data), axis=axis, keepdims=keepdims)  # type: ignore[call-overload]
    # check for all NaNs case
    elif np.all(np.isnan(data)):
        if axis is None:
            out = np.nan
        else:
            assert isinstance(data, np.ndarray)
            if keepdims:
                shape = (*data.shape[:axis], 1, *data.shape[axis + 1 :])
            else:
                shape = (*data.shape[:axis], *data.shape[axis + 1 :])
            out = np.full(shape, np.nan)
    else:
        out = np.nansum(data * np.conj(data), axis=axis, keepdims=keepdims)  # type: ignore[call-overload]
    # return the result
    return out  # type: ignore[no-any-return]


# %% _function_wrapper
@overload
def _function_wrapper(
    *,
    model_func: Callable,
    cost_func: Callable,
    model_args: dict[str, Any],
    cost_args: dict[str, Any],
    return_results: Literal[False] = ...,
) -> _N: ...
@overload
def _function_wrapper(
    *,
    model_func: Callable,
    cost_func: Callable,
    model_args: dict[str, Any],
    cost_args: dict[str, Any],
    return_results: Literal[True],
) -> tuple[_N, _N]: ...
def _function_wrapper(
    *,
    model_func: Callable,
    cost_func: Callable,
    model_args: dict[str, Any],
    cost_args: dict[str, Any],
    return_results: bool = False,
) -> _N | tuple[_N, _N]:
    r"""
    Wrap the call to the model function.

    Returns the results of the model, plus the innovations as defined by the given cost function.

    Parameters
    ----------
    model_func : callable
        Function to run the model
    cost_func : callable
        Function to evaluate the performance (i.e. cost) of the model
    model_args : dict, optional
        Arguments to pass to the model function, taken from opti_opts.model_args by default
    cost_args : dict, optional
        Cost arguments to pass to the cost function, taken from opti_opts.cost_args by default
    return_results : bool, optional
        Whether to return the full filter results in addition to just the innovations

    Returns
    -------
    innovs : arbitrary return from cost function, nominally ndarray
        Innovations from running the cost function on the model results with the given cost arguments
    results : arbitrary return from model function
        Results from running the model function with the given model arguments

    Examples
    --------
    >>> from dstauffman.estimation.batch import _function_wrapper
    >>> import numpy as np
    >>> model_func = lambda x: 2*x
    >>> cost_func = lambda y, x: y / 10
    >>> model_args = {"x": np.array([1.0, 2.0, 3.0])}
    >>> cost_args = dict()
    >>> (innovs, results) = _function_wrapper(model_func=model_func, cost_func=cost_func, \
    ...     model_args=model_args, cost_args=cost_args, return_results=True)
    >>> print(innovs)
    [0.2 0.4 0.6]

    >>> print(results)
    [2. 4. 6.]

    """
    # Run the model to get the results
    results = model_func(**model_args)

    # Run the cost function to get the innovations
    innovs = cost_func(results, **model_args, **cost_args)

    # Set any NaNs to zero so that they are ignored
    innovs[np.isnan(innovs)] = 0

    if return_results:
        return (innovs, results)
    return innovs  # type: ignore[no-any-return]


# %% _parfor_function_wrapper
def _parfor_function_wrapper(opti_opts: OptiOpts, msg: str, model_args: dict[str, Any]) -> _N | MultipassExceptionWrapper:
    r"""
    Wrapper to _function_wrapper specifically for the purposes of parallelizing the inner loop evaluations.

    Parameters
    ----------
    opti_opts : class OptiOpts
        Optimization parameters
    msg : str
        Message to log when executing the function wrapper
    model_args : dict[str, Any]
        Model arguments by name to pass into wrapped model function

    Returns
    -------
    innovs : arbitrary return from cost function, nominally ndarray
        Innovations from running the cost function on the model results with the given cost arguments

    Notes
    -----
    #.  Written by David C. Stauffer in July 2020.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _parfor_function_wrapper, OptiOpts
    >>> import numpy as np
    >>> opti_opts = OptiOpts()
    >>> opti_opts.model_func = lambda x: 2 * x
    >>> opti_opts.model_args = {"x": np.array([1.0, 2.0, 3.0])}
    >>> opti_opts.cost_func = lambda y, x, truth: y - truth
    >>> opti_opts.cost_args = {"truth": np.array([2.0, 5.0, 8.0])}
    >>> msg = "Running model"
    >>> innovs = _parfor_function_wrapper(opti_opts, msg, opti_opts.model_args)
    >>> print(innovs)
    [ 0. -1. -2.]

    """
    assert opti_opts.model_func is not None
    assert opti_opts.model_args is not None
    assert opti_opts.cost_func is not None
    assert opti_opts.cost_args is not None
    try:
        if msg:
            logger.log(LogLevel.L8, msg)
        innovs = _function_wrapper(
            model_func=opti_opts.model_func, cost_func=opti_opts.cost_func, cost_args=opti_opts.cost_args, model_args=model_args
        )
    except Exception as e:  # pylint: disable=broad-except  # noqa: BLE001
        return MultipassExceptionWrapper(e)
    return innovs


# %% _finite_differences
def _finite_differences(
    opti_opts: OptiOpts,
    model_args: dict[str, Any],
    bpe_results: BpeResults,
    cur_results: CurrentResults,
    *,
    two_sided: bool = False,
    normalized: bool = False,
) -> tuple[_M, _N, _M]:
    r"""
    Perturb the state by a little bit and calculate the numerical slope (Jacobian approximation).

    Has options for first or second order approximations.

    Parameters
    ----------
    opti_opts : class OptiOpts
        Optimization options
    model_args : dict, optional
        Arguments to pass to the model function, taken from opti_opts.model_args by default
    bpe_results : class BpeResults
        Batch Parameter Estimator results
    cur_results : class CurrentResults
        Current results from this iteration or step
    two_sided : bool, optional, default is False
        Whether to evaluate the differences using both sides (more accurate, but twice as slow)
    normalized : bool, optional, default is False
        Whether to normalize the change in the parameter values

    Returns
    -------
    jacobian : ndarray (A, N)
        change in each of the innovations with respect to a change in each of the parameters
    gradient : ndarray (N, )
        gradient (1st derivatives) of the cost function
    hessian : ndarray (N, N)
        hessian (2nd derivatives) of the cost function

    Notes
    -----
    #.  No input variables are modified by this function.

    References
    ----------
    #.  Conn, Andrew R., Gould, Nicholas, Toint, Philippe, "Trust-Region Methods", MPS-SIAM Series
        on Optimization, 2000.

    """
    # assertions for typing
    assert bpe_results.param_names is not None
    assert cur_results.innovs is not None
    assert cur_results.params is not None
    assert cur_results.trust_rad is not None
    assert opti_opts.params is not None
    assert opti_opts.set_param_func is not None

    # hard-coded values
    sqrt_eps = np.sqrt(np.finfo(float).eps)
    step_sf = 0.1

    # alias useful values
    # fmt: off
    names         = [name.decode("utf-8") for name in bpe_results.param_names]
    num_param     = len(cur_results.params)
    num_innov     = cur_results.innovs.size
    param_signs   = np.sign(cur_results.params)
    param_signs[param_signs == 0] = 1
    param_minstep = OptiParam.get_array(opti_opts.params, type_="minstep")
    params_min    = OptiParam.get_array(opti_opts.params, type_="min")
    params_max    = OptiParam.get_array(opti_opts.params, type_="max")
    if normalized:
        param_typical = OptiParam.get_array(opti_opts.params, type_="typical")
    # fmt: on

    # initialize output
    jacobian = np.zeros((num_innov, num_param))

    # initialize loop variables
    grad_log_det_B = 0  # TODO: calculate somewhere later
    # set parameter pertubation (Reference 1, section 8.4.3)
    if normalized:
        perturb_fact = 1  # TODO: how to get perturb_fact?
        param_perturb = perturb_fact * sqrt_eps * param_signs
    else:
        temp_step = np.abs(cur_results.params) * step_sf * 1.0 / cur_results.trust_rad
        param_perturb = param_signs * np.maximum(temp_step, param_minstep)

    # build parameters for each upcoming model execution
    loop_params = []
    for i_param in range(num_param):
        # first evaluation
        temp = cur_results.params.copy()
        temp[i_param] = np.minimum(cur_results.params[i_param] + param_perturb[i_param], params_max[i_param])
        if normalized:
            temp *= param_typical
        loop_params.append(temp)
    for i_param in range(num_param):
        if not two_sided:
            break
        # second evaluation (only done in two-sided mode)
        temp = cur_results.params.copy()
        temp[i_param] = np.maximum(cur_results.params[i_param] - param_perturb[i_param], params_min[i_param])
        if normalized:
            temp *= param_typical
        loop_params.append(temp)

    # setup model (for possible parallelization)
    messages = [f"  Running model with {names[ix % num_param]} = {values}" for (ix, values) in enumerate(loop_params)]
    num_evals = len(loop_params)
    each_model_args = []
    for values in loop_params:
        opti_opts.set_param_func(names=names, values=values, **model_args)
        each_model_args.append(deepcopy(model_args))
    # build arguments
    args = zip(repeat(opti_opts, num_evals), messages, each_model_args)
    # run model (possibly parallelized)
    innovs = parfor_wrapper(_parfor_function_wrapper, args, max_cores=opti_opts.max_cores)
    bpe_results.num_evals += num_evals

    # compute the jacobian
    for i_param in range(num_param):
        if two_sided:
            jacobian[:, i_param] = 0.5 * (innovs[i_param] - innovs[i_param + num_param]) / param_perturb[i_param]
            # grad_log_det_b[i_param] = 0.25 *
        else:
            jacobian[:, i_param] = (innovs[i_param] - cur_results.innovs) / param_perturb[i_param]

    # calculate the numerical gradient with respect to the estimated parameters
    gradient = jacobian.T @ cur_results.innovs
    if opti_opts.is_max_like:
        gradient += grad_log_det_B

    # calculate the hessian matrix
    hessian = jacobian.T @ jacobian

    return (jacobian, gradient, hessian)


# %% _levenberg_marquardt
@ncjit
def _levenberg_marquardt(jacobian: _M, innovs: _N, lambda_: float = 0.0) -> _N:
    r"""
    Classical Levenberg-Marquardt parameter search step.

    Parameters
    ----------
    jacobian : 2D numpy.ndarray
        Jacobian matrix
    innovs   : 1D numpy.ndarray
        Innovation history as a flattened array
    lambda_  : float
        Lambda parameters, conveying how much certainty is in the system

    Returns
    -------
    delta_param : ndarray
        Small step parameter vector

    Notes
    -----
    #.  Written by David C. Stauffer in September 2015 based on Matlab levenberg_marquardt.m function.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _levenberg_marquardt
    >>> import numpy as np
    >>> jacobian    = np.array([[1., 2.], [3., 4.], [5., 6.]])
    >>> innovs      = np.array([7., 8., 9.])
    >>> lambda_     = 5.
    >>> delta_param = _levenberg_marquardt(jacobian, innovs, lambda_)
    >>> with np.printoptions(precision=8):
    ...     print(delta_param)
    [-0.46825397 -1.3015873 ]

    """
    if lambda_ <= 0:
        # calculate this simplified version directly
        delta_param = -mat_divide(jacobian, innovs)
    else:
        # get the number of parameters
        num_params = jacobian.shape[1]
        # augment the jacobian
        jacobian_aug = np.vstack((jacobian, np.sqrt(lambda_) * np.eye(num_params)))
        # augment the innovations
        innovs_aug = np.hstack((innovs, np.zeros(num_params)))
        # calucalte based on augmented forms
        delta_param = -mat_divide(jacobian_aug, innovs_aug)
    return delta_param  # type: ignore[no-any-return]


# %% _predict_func_change
@ncjit
def _predict_func_change(delta_param: _N, gradient: _M, hessian: _M) -> float:
    r"""
    Predict change in sum of squared errors function.

    Parameters
    ----------
    delta_param : ndarray (N,)
        Change in parameters
    gradient : ndarray (N, )
        gradient (1st derivatives) of the cost function
    hessian : ndarray (N, N)
        hessian (2nd derivatives) of the cost function

    Returns
    -------
    delta_func : float
        Predicted change in the squared error function

    Notes
    -----
    #.  Written by David C. Stauffer in September 2015 based on Matlab predict_function_change.m function.

    References
    ----------
    If g is the gradient and H is the Hessian, and d_theta is a set of parameter changes, and the functions
    are linear in parameters theta, then the change in the function is just:

        delta_f = g*d_theta + d_theta'*H*d_theta/2

    However, this is an approximation because the actual functions are usually nonlinear.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _predict_func_change
    >>> import numpy as np
    >>> delta_param = np.array([1., 2.])
    >>> gradient = np.array([3., 4.])
    >>> hessian = np.array([[5., 2.], [2., 5.]])
    >>> delta_func = _predict_func_change(delta_param, gradient, hessian)
    >>> print(delta_func)
    27.5

    """
    # calculate and return the predicted change
    delta_func = gradient.T @ delta_param + 0.5 * delta_param.T @ hessian @ delta_param
    return delta_func  # type: ignore[return-value]


# %% _calc_cosmax
def _calc_cosmax(jacobian: _M, innovs: _N, gradient: _M) -> float:
    r"""
    Calculate the largest cosine of the angle between the innovations and any column of the Jacobian.

    Parameters
    ----------
    jacobian : ndarray (M, N)
        Jacobian, as the change in the innovations for each parameter
    innovs : ndarray (M, )
        Innovations
    gradient : ndarray (N, )
        gradient (1st derivatives) of the cost function

    Returns
    -------
    cosmax : float
        Largest cosine, from 0 when no parameter can improve the cost, to 1

    Notes
    -----
    #.  Unlike the gradient, this doesn't depend on the units of the parameters or the innovations.
    #.  Written by David C. Stauffer in December 2026.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _calc_cosmax
    >>> import numpy as np
    >>> jacobian = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    >>> innovs = np.array([0.0, 3.0, 4.0])
    >>> gradient = jacobian.T @ innovs
    >>> print(round(_calc_cosmax(jacobian, innovs, gradient), 6))
    0.6

    """
    # a length of zero means a perfect fit or a parameter with no effect, where the gradient is also zero
    lengths = norm(jacobian, axis=0) * norm(innovs)
    lengths[lengths == 0] = 1.0
    return np.max(np.abs(gradient) / lengths).item()  # type: ignore[no-any-return]


# %% _check_for_convergence
def _check_for_convergence(opti_opts: OptiOpts, cosmax: float, delta_step_len: float, pred_func_change: float) -> bool:
    r"""Check for convergence."""
    # initialize the output and assume not converged
    convergence = False

    # check for and optionally display the reasons for convergence
    if cosmax <= opti_opts.tol_cosmax_grad:
        convergence = True
        logger.log(
            LogLevel.L3,
            "Declare convergence because cosmax of %s <= options.tol_cosmax_grad of %s",
            cosmax,
            opti_opts.tol_cosmax_grad,
        )
    if delta_step_len <= opti_opts.tol_delta_step:
        convergence = True
        logger.log(
            LogLevel.L3,
            "Declare convergence because delta_step_len of %s <= options.tol_delta_step of %s",
            delta_step_len,
            opti_opts.tol_delta_step,
        )
    if abs(pred_func_change) <= opti_opts.tol_delta_cost:
        convergence = True
        logger.log(
            LogLevel.L3,
            "Declare convergence because abs(pred_func_change) of %s <= options.tol_delta_cost of %s",
            abs(pred_func_change),
            opti_opts.tol_delta_cost,
        )
    return convergence


# %% _double_dogleg
@ncjit
def _double_dogleg(
    delta_param: _N, gradient: _M, grad_hessian_grad: float, x_bias: _N, trust_radius: float
) -> tuple[_N, float, float, str]:
    r"""
    Compute a double dog-leg parameter search.

    Parameters
    ----------
    delta_param : (N, ) ndarray
        Small change in parameter values, i.e. the full Newton step
    gradient : (N, ) ndarray
        Gradient of cost function with respect to parameters
    grad_hessian_grad : float
        g'*Hess*g, units of (cost_func)**3/param**4
    x_bias : float
        shapes the parameter search between Cauchy point and Newton point
    trust_radius : float
        Radius of trusted parameter change region

    Returns
    -------
    new_delta_param : (N, ) ndarray
        Change in parameter values to use, which stays within the trust radius
    step_len : float
        Length of the new step
    step_scale : float
        Scale factor applied to the Newton or Cauchy step, or for a "Newton-Cauchy" step, the weighting between the
        two, where zero is the Cauchy point and one is the relaxed Newton point
    step_type : str
        Type of step taken, from {"Newton", "restrained Newton", "gradient", "Newton-Cauchy"}

    Notes
    -----
    #.  Written by David C. Stauffer in September 2015 based on Matlab dbldog.m function.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _double_dogleg
    >>> import numpy as np
    >>> delta_param = np.array([1., 2.])
    >>> gradient = np.array([3., 4.])
    >>> grad_hessian_grad = 75.
    >>> x_bias = 0.001
    >>> trust_radius = 2.
    >>> (new_delta_param, step_len, step_scale, step_type) = _double_dogleg(delta_param, \
    ...     gradient, grad_hessian_grad, x_bias, trust_radius)
    >>> print(step_type)
    Newton-Cauchy

    >>> print(f"{step_len:.4f}")
    2.0000

    """
    # Calculate some norms
    newton_len: float = norm(delta_param)  # type: ignore[assignment]
    gradient_len: float = norm(gradient)  # type: ignore[assignment]
    cauchy_len = gradient_len**3 / grad_hessian_grad
    # relaxed_Newton_point is between the initial point and the Newton point
    # If x_bias = 0, the relaxed point is at the Newton point
    relaxed_newton_len = 1 - x_bias * (1 + cauchy_len * gradient_len / (gradient.T @ delta_param))

    # Compute the minimizing point on the dogleg path
    # This point is inside the trust radius and minimizes the linearized least square function
    if newton_len <= trust_radius:
        # Newton step is inside the trust region so take it
        new_delta_param = delta_param.copy()
        step_type = "Newton"
        step_scale = 1.0
    # Compute a step somewhere on the dog leg
    elif trust_radius / newton_len >= relaxed_newton_len:
        # Step is along the Newton direction and has length equal to trust radius
        step_scale = trust_radius / newton_len
        step_type = "restrained Newton"
        new_delta_param = step_scale * delta_param
    elif cauchy_len > trust_radius:
        # Cauchy step is outside trust region so take gradient step
        step_scale = trust_radius / cauchy_len
        step_type = "gradient"
        new_delta_param = -(trust_radius / gradient_len) * gradient
    else:
        # Take a dogleg step between relaxed Newton and Cauchy steps
        # This will be on a line between the Cauchy point and the relaxed
        # Newton point such that the distance from the initial point
        # and the restrained point is equal to the trust radius.

        # Cauchy point is at the predicted minimum of the function along the
        # gradient search direction
        cauchy_pt = -cauchy_len / gradient_len * gradient
        new_minus_cau = relaxed_newton_len * delta_param - cauchy_pt
        cau_dot_new_minus_cau = cauchy_pt.T @ new_minus_cau
        cau_len_sq = cauchy_pt.T @ cauchy_pt
        new_minus_cau_len_sq = new_minus_cau.T @ new_minus_cau
        tr_sq_minus_cau_sq = trust_radius**2 - cau_len_sq
        discr = np.sqrt(cau_dot_new_minus_cau**2 + new_minus_cau_len_sq * tr_sq_minus_cau_sq)
        # Compute weighting between Newton and Cauchy steps
        # Weighting = 1 gives Newton step
        # Weighting = 0 gives Cauchy step
        if cau_dot_new_minus_cau < 0:
            # angle between Cauchy and Newton-Cauchy is greater than 90 deg
            new_cau_weighting = (discr - cau_dot_new_minus_cau) / new_minus_cau_len_sq
        else:
            # angle between Cauchy and Newton-Cauchy is less than 90 deg
            new_cau_weighting = tr_sq_minus_cau_sq / (cau_dot_new_minus_cau + discr)
        # save these results
        step_scale = float(new_cau_weighting)
        step_type = "Newton-Cauchy"
        new_delta_param = cauchy_pt + new_cau_weighting * new_minus_cau

    # calculate the new step length for output
    step_len: float = norm(new_delta_param)  # type: ignore[assignment]

    return (new_delta_param, step_len, step_scale, step_type)


# %% _dogleg_search
def _dogleg_search(  # pylint: disable=too-many-positional-arguments  # noqa: PLR0917
    opti_opts: OptiOpts,
    model_args: dict[str, Any],
    bpe_results: BpeResults,
    cur_results: CurrentResults,
    delta_param: _N,
    jacobian: _M,
    gradient: _M,
    hessian: _M,
    *,
    normalized: bool = False,
) -> bool:
    r"""
    Search for improved parameters for nonlinear least square or maximum likelihood function.

    Uses a trust radius search path.
    """
    # assertions for static typing
    assert bpe_results.param_names is not None
    assert cur_results.params is not None
    assert cur_results.trust_rad is not None
    assert opti_opts.model_func is not None
    assert opti_opts.cost_func is not None
    assert opti_opts.cost_args is not None
    assert opti_opts.params is not None
    assert opti_opts.set_param_func is not None

    # process inputs
    search_method = opti_opts.search_method.lower().replace(" ", "_")
    if normalized:
        param_typical = OptiParam.get_array(opti_opts.params, type_="typical")

    # alias the trust radius, parameters names and bounds
    trust_radius = cur_results.trust_rad
    names = [name.decode("utf-8") for name in bpe_results.param_names]
    params_min = OptiParam.get_array(opti_opts.params, type_="min")
    params_max = OptiParam.get_array(opti_opts.params, type_="max")

    # save a copy of the original param values
    orig_params = cur_results.params.copy()

    # do some calculations for things constant within the loop
    grad_hessian_grad = gradient.T @ hessian @ gradient
    log_det_B = 0.0  # TODO: get this elsewhere for max_likelihood mode

    # initialize status flags and counters
    # fmt: off
    try_again       = True
    tried_expanding = False
    tried_shrinking = False
    num_shrinks     = 0
    step_number     = 0
    failed          = False
    was_limited     = False
    # fmt: on

    # try a step
    while (num_shrinks < opti_opts.step_limit) and try_again and not was_limited:
        # increment step number
        step_number += 1

        # compute restrained trial parameter step
        if search_method == "trust_region":
            new_delta_param, step_len, step_scale, step_type = _double_dogleg(
                delta_param, gradient, grad_hessian_grad, opti_opts.x_bias, trust_radius
            )

        elif search_method == "levenberg_marquardt":
            # fmt: off
            new_delta_param = _levenberg_marquardt(jacobian, cur_results.innovs, lambda_=1/trust_radius)
            step_type       = "Levenberg-Marquardt"
            step_len        = norm(new_delta_param)
            step_scale      = step_len/norm(new_delta_param)
            # fmt: on

        else:
            raise ValueError(f'Unexpected value for search_method of "{search_method}".')

        # predict function change based on linearized model
        pred_func_change = _predict_func_change(  # noqa: F841  # pylint: disable=unused-variable
            new_delta_param, gradient, hessian
        )

        # set new parameter values
        params = orig_params + new_delta_param
        if normalized:
            params *= param_typical

        # enforce min/max bounds
        if np.any(params > params_max):
            was_limited = True
            params = np.minimum(params, params_max)
        if np.any(params < params_min):
            was_limited = True
            params = np.maximum(params, params_min)

        # Run model
        logger.log(LogLevel.L8, "  Running model with new trial parameters.")
        opti_opts.set_param_func(names=names, values=params, **model_args)
        innovs = _function_wrapper(
            model_func=opti_opts.model_func, cost_func=opti_opts.cost_func, model_args=model_args, cost_args=opti_opts.cost_args
        )
        bpe_results.num_evals += 1

        # evaluate the cost function at the new parameter values
        sum_sq_innov = _calc_sum_squares(innovs, ignore_nans=True)
        trial_cost = 0.5 * (sum_sq_innov + log_det_B) if opti_opts.is_max_like else 0.5 * sum_sq_innov

        # check if this step actually an improvement
        assert cur_results.cost is not None
        is_improvement = trial_cost < cur_results.cost

        # decide what to do with this step
        if is_improvement:
            # update the new best values
            cur_results.params = params.copy()
            cur_results.innovs = innovs.copy()
            cur_results.cost   = trial_cost  # fmt: skip
            # Determine what to do next
            if step_type == "Newton":
                # this was a Newton step.
                trust_radius = step_len
                # No point in trying anything more. This is probably the best we can do.
                try_again = False
                step_resolution = "Accept the Newton step."
            elif tried_shrinking:
                try_again = False
                step_resolution = "Improvement after shrinking, so accept this restrained step."
            else:
                # Constrained step yielded some improvement and there is a possibility that a still
                # larger step might do better.
                # fmt: off
                trust_radius    = opti_opts.grow_radius * step_len
                tried_expanding = True
                try_again       = True
                step_resolution = "Constrained step yielded some improvement, so try still longer step."
                # fmt: on

        # Candidate step yielded no improvement
        elif tried_expanding:
            # Give up the search
            try_again = False
            trust_radius /= opti_opts.grow_radius
            step_resolution = "Worse result after expanding, so accept previous restrained step."
        else:
            # There is still hope. Reduce step size.
            tried_shrinking = True
            if step_type == "Newton":
                # A Newton step failed.
                trust_radius = opti_opts.shrink_radius * step_len
            else:
                # Some other type of step failed.
                trust_radius *= opti_opts.shrink_radius
            step_resolution = "Bad step rejected, try still smaller step."
            num_shrinks += 1
            try_again = True

        logger.log(LogLevel.L8, " Tried a %s step of length: %s, (with scale: %s).", step_type, step_len, step_scale)
        logger.log(LogLevel.L8, " New trial cost: %s", trial_cost)
        logger.log(LogLevel.L8, " With result: %s", step_resolution)
        if was_limited:
            logger.log(LogLevel.L8, " Caution, the step length was limited by the given bounds.")

    # Display status message
    if num_shrinks >= opti_opts.step_limit:
        logger.log(LogLevel.L8, "Died on step cuts.")
        logger.log(LogLevel.L8, " Failed to find any step on the dogleg path that was actually an improvement")
        logger.log(LogLevel.L8, " before exceeding the step cut limit, which was %s  steps.", opti_opts.step_limit)
        failed = True
    logger.log(LogLevel.L5, " New parameters are: %s", cur_results.params)
    return failed


# %% _analyze_results
def _analyze_results(opti_opts: OptiOpts, bpe_results: BpeResults, jacobian: _M, normalized: bool = False) -> None:
    r"""
    Analyze the results.

    Parameters
    ----------
    opti_opts : class OptiOpts
        Optimization options
    bpe_results : class BpeResults
        Batch Parameter Estimator results
    jacobian : 2D numpy.ndarray
        Jacobian matrix
    normalized : bool, optional, default is False
        Whether to normalize the change in the parameter values

    Notes
    -----
    #.  Modifies `bpe_results` in-place.

    Examples
    --------
    >>> from dstauffman.estimation.batch import _analyze_results
    >>> from dstauffman.estimation import OptiOpts, BpeResults, OptiParam
    >>> import numpy as np
    >>> opti_opts = OptiOpts()
    >>> opti_opts.params = [OptiParam("a"), OptiParam("b")]
    >>> bpe_results = BpeResults()
    >>> bpe_results.param_names = [x.encode("utf-8") for x in ["a", "b"]]
    >>> jacobian = np.array([[1, 2], [3, 4], [5, 6]])
    >>> normalized = False
    >>> _analyze_results(opti_opts, bpe_results, jacobian, normalized)

    """
    # asserts for static typing
    assert bpe_results.param_names is not None
    assert opti_opts.params is not None

    # hard-coded values
    min_eig = 1e-14  # minimum allowed eigenvalue

    # get the names and number of parameters
    num_params = len(bpe_results.param_names)

    # update the status
    logger.log(LogLevel.L5, "Analyzing final results.")
    logger.log(LogLevel.L8, "There were a total of %s function model evaluations.", bpe_results.num_evals)

    # exit if nothing else to analyze
    if opti_opts.max_iters == 0:
        return

    # Compute values of un-normalized parameters.
    if normalized:
        param_typical = OptiParam.get_array(opti_opts.params, type_="typical")
        normalize_matrix = np.diag(1 / param_typical)
    else:
        normalize_matrix = np.eye(num_params)

    # Make information, covariance matrix, compute Singular Value Decomposition (SVD).
    try:
        # note, python has x = U*S*Vh instead of U*S*V', when V = Vh'
        _, S_jacobian, Vh_jacobian = np.linalg.svd(jacobian @ normalize_matrix, full_matrices=False)
        V_jacobian = Vh_jacobian.T
        temp = np.power(S_jacobian, -2, out=np.zeros(S_jacobian.shape), where=S_jacobian > min_eig)
        covariance = V_jacobian @ np.diag(temp) @ Vh_jacobian
    except MemoryError:  # pragma: no cover
        logger.log(LogLevel.L5, "Singular value decomposition of Jacobian failed.")
        V_jacobian = np.full((num_params, num_params), np.nan)
        covariance = np.linalg.inv(jacobian.T @ jacobian)

    param_one_sigmas = np.sqrt(np.diag(covariance))
    param_one_sigmas[param_one_sigmas < min_eig] = np.nan
    correlation = covariance / (param_one_sigmas[:, np.newaxis] @ param_one_sigmas[np.newaxis, :])
    covariance[np.isnan(correlation)] = np.nan

    # Update SVD and covariance for the normalized parameters (but correlation remains as calculated above)
    if normalized:
        try:
            _, S_jacobian, Vh_jacobian = np.linalg.svd(jacobian, full_matrices=False)  # type: ignore[assignment]
            V_jacobian = Vh_jacobian.T
            covariance = V_jacobian @ np.diag(S_jacobian**-2) @ Vh_jacobian
        except MemoryError:  # pragma: no cover
            pass  # caught in earlier exception (hopefully?)

    # update the results
    # fmt: off
    bpe_results.correlation = correlation
    bpe_results.info_svd    = V_jacobian.T
    bpe_results.covariance  = covariance
    # fmt: on


# %% validate_opti_opts
def validate_opti_opts(opti_opts: OptiOpts) -> bool:
    r"""
    Validate the optimization options.

    Parameters
    ----------
    opti_opts : class OptiOpts
        Optimization options

    Returns
    -------
    bool
        True if the options are valid, otherwise an error is raised

    Raises
    ------
    AssertionError
        If any required option is missing, or any option has the wrong type or an unknown value

    Notes
    -----
    #.  Explicitly raises AssertionError so that it is never disabled.

    Examples
    --------
    >>> from dstauffman.estimation import OptiOpts, validate_opti_opts
    >>> opti_opts = OptiOpts()
    >>> opti_opts.model_func     = str
    >>> opti_opts.model_args     = {"a": 1}
    >>> opti_opts.cost_func      = str
    >>> opti_opts.cost_args      = {"b": 2}
    >>> opti_opts.get_param_func = str
    >>> opti_opts.set_param_func = repr
    >>> opti_opts.output_folder  = None
    >>> opti_opts.output_results = None
    >>> opti_opts.params         = [1, 2]

    >>> is_valid = validate_opti_opts(opti_opts)
    >>> print(is_valid)
    True

    """
    # display some information
    _print_divider(new_line=False, level=LogLevel.L5)
    logger.log(LogLevel.L5, "Validating optimization options.")
    # Must have specified all parameters
    if not callable(opti_opts.model_func):
        raise AssertionError("Model function must be callable.")  # noqa: TRY004
    if not isinstance(opti_opts.model_args, dict):
        raise AssertionError("Model args must be a dictionary.")  # noqa: TRY004
    if not callable(opti_opts.cost_func):
        raise AssertionError("Cost function must be callable.")  # noqa: TRY004
    if not isinstance(opti_opts.cost_args, dict):
        raise AssertionError("Cost args must be a dictionary.")  # noqa: TRY004
    if not callable(opti_opts.get_param_func):
        raise AssertionError("Get parameters function must be callable.")  # noqa: TRY004
    if not callable(opti_opts.set_param_func):
        raise AssertionError("Set parameters function must be callable.")  # noqa: TRY004
    if opti_opts.output_folder is not None and not isinstance(opti_opts.output_folder, Path):
        raise AssertionError("Use None or pathlib.Path, not str for output_folder.")
    if opti_opts.output_results is not None and not isinstance(opti_opts.output_results, Path):
        raise AssertionError("Use None or pathlib.Path, not str for output_results.")
    # Must estimate at least one parameter (TODO: make work with zero?)
    if not isinstance(opti_opts.params, list) or len(opti_opts.params) < 1:
        raise AssertionError("Must Estimation at least one parameter.")
    # Must be one of these two slope methods
    if opti_opts.slope_method not in {"one_sided", "two_sided"}:
        raise AssertionError(f"Unknown slope_method of {opti_opts.slope_method}")
    # Must be one of these two seach methods
    if opti_opts.search_method not in {"trust_region", "levenberg_marquardt"}:
        raise AssertionError(f"Unknown search_method of {opti_opts.search_method}")
    # Return True to signify that everything validated correctly
    return True


# %% run_bpe
def run_bpe(opti_opts: OptiOpts) -> tuple[BpeResults, Any]:
    r"""
    Run the batch parameter estimator with the given model optimization options.

    Parameters
    ----------
    opti_opts : class OptiOpts
        estimation options

    Returns
    -------
    bpe_results : class BpeResults
        BPE results, including the initial and final parameters, innovations and costs, plus the covariance
        and correlation of the final parameters
    results : arbitrary return from model function
        Results of the model using the final set of parameters as determined by BPE

    Notes
    -----
    #.   Written by David C. Stauffer in September 2015.

    Examples
    --------
    >>> from dstauffman.estimation import OptiOpts, OptiParam, run_bpe
    >>> import numpy as np

    Define a line, and the functions to get and set its parameters
    >>> model = lambda x, coeffs: coeffs["slope"] * x + coeffs["offset"]
    >>> cost = lambda y, x, coeffs, truth: y - truth
    >>> get_param = lambda names, x, coeffs: np.array([coeffs[name] for name in names])
    >>> set_param = lambda names, values, x, coeffs: coeffs.update(zip(names, values))

    Estimate the slope and offset that best match the truth data, starting from an initial guess
    >>> x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    >>> opti_opts = OptiOpts()
    >>> opti_opts.model_func = model
    >>> opti_opts.model_args = {"x": x, "coeffs": {"slope": 1.0, "offset": 0.0}}
    >>> opti_opts.cost_func = cost
    >>> opti_opts.cost_args = {"truth": 3.0 * x + 2.0}
    >>> opti_opts.get_param_func = get_param
    >>> opti_opts.set_param_func = set_param
    >>> opti_opts.params = [OptiParam("slope", best=1.0), OptiParam("offset", best=0.0)]
    >>> bpe_results, results = run_bpe(opti_opts)
    >>> print(bpe_results.begin_params)
    [1. 0.]

    >>> print(np.round(bpe_results.final_params, 6))
    [3. 2.]

    >>> print(np.round(results, 6))
    [ 2.  5.  8. 11. 14.]

    """
    # check for valid parameters
    validate_opti_opts(opti_opts)
    # TODO: wish this info could be passed back to mypy from the validate_opti_opts function
    assert opti_opts.params is not None
    assert opti_opts.model_func is not None
    assert opti_opts.model_args is not None
    assert opti_opts.cost_func is not None
    assert opti_opts.cost_args is not None
    assert opti_opts.get_param_func is not None
    assert opti_opts.set_param_func is not None

    # start timer
    start_model = time.time()

    # alias some stuff
    names = OptiParam.get_names(opti_opts.params)
    two_sided = opti_opts.slope_method == "two_sided"

    # determine if saving data
    is_saving = opti_opts.output_folder is not None and opti_opts.output_results is not None
    if is_saving:
        filename = opti_opts.output_folder / opti_opts.output_results  # type: ignore[operator]

    # TODO: write ability to resume from previously saved iteration results
    # initialize the output and current results instances
    bpe_results = BpeResults()
    cur_results = CurrentResults()

    # save the parameter names
    bpe_results.param_names = [name.encode("utf-8") for name in names]

    # create a working copy of the model arguments that can be modified in place while running
    model_args = deepcopy(opti_opts.model_args)

    # run an optional initialization function
    init_saves = opti_opts.start_func(**model_args) if opti_opts.start_func is not None else {}

    # future calculations
    hessian_log_det_b = 0  # TODO: calculate somewhere later

    # run the initial model
    new_line = logger.level >= LogLevel.L5
    _print_divider(new_line, level=LogLevel.L3)
    logger.log(LogLevel.L3, "Running initial simulation.")
    cur_results.innovs = _function_wrapper(
        model_func=opti_opts.model_func, cost_func=opti_opts.cost_func, model_args=model_args, cost_args=opti_opts.cost_args
    )
    bpe_results.num_evals += 1

    # initialize loop variables
    iter_count = 1
    delta_param = np.zeros(len(names))

    # initialize current results
    # fmt: off
    cur_results.trust_rad = opti_opts.trust_radius
    cur_results.cost      = 0.5 * _calc_sum_squares(cur_results.innovs, ignore_nans=True)
    cur_results.params    = opti_opts.get_param_func(names=names, **model_args)
    assert cur_results.params is not None

    # set relevant results variables
    bpe_results.begin_params = cur_results.params.copy()
    bpe_results.begin_innovs = cur_results.innovs.copy()
    bpe_results.begin_cost   = cur_results.cost
    bpe_results.costs.append(cur_results.cost)

    # display initial status
    logger.log(LogLevel.L5, " Initial parameters: %s", cur_results.params)
    logger.log(LogLevel.L5, " Initial cost: %s", cur_results.cost)

    # Set-up saving: check that the folder exists
    if is_saving and opti_opts.output_folder is not None and not opti_opts.output_folder.is_dir():
        # if the folder doesn't exist, then create it
        make_dir(opti_opts.output_folder)  # pragma: no cover

    # Do some stuff
    convergence = False
    failed      = False
    jacobian    = np.array([[0.0]])
    # fmt: on
    while iter_count <= opti_opts.max_iters:
        # update status
        _print_divider(level=LogLevel.L3)
        logger.log(LogLevel.L3, "Running iteration %s.", iter_count)

        # run finite differences code to numerically approximate the Jacobian, gradient and Hessian
        jacobian, gradient, hessian = _finite_differences(opti_opts, model_args, bpe_results, cur_results, two_sided=two_sided)

        # Check direction of the last step and the gradient. If the old step and the negative new
        # gradient are in the same general direction, then increase the trust radius.
        grad_dot_step = gradient.T @ delta_param
        if grad_dot_step < 0 and iter_count > 1:
            cur_results.trust_rad *= opti_opts.grow_radius
            logger.log(
                LogLevel.L8, "Old step still in descent direction, so expand current trust_radius to %s.", cur_results.trust_rad
            )

        # calculate the delta parameter step to try on the next iteration
        if opti_opts.is_max_like:
            delta_param = -mat_divide(hessian + hessian_log_det_b, gradient)
        else:
            delta_param = _levenberg_marquardt(jacobian, cur_results.innovs, lambda_=0)

        # find the step length
        delta_step_len: float = norm(delta_param)
        pred_func_change = _predict_func_change(delta_param, gradient, hessian)

        # check for convergence conditions
        cosmax = _calc_cosmax(jacobian, cur_results.innovs, gradient)
        convergence = _check_for_convergence(opti_opts, cosmax, delta_step_len, pred_func_change)
        if convergence:
            break

        # search for parameter set that is better than the current set
        failed = _dogleg_search(opti_opts, model_args, bpe_results, cur_results, delta_param, jacobian, gradient, hessian)
        bpe_results.costs.append(cur_results.cost)
        bpe_results.num_iters += 1

        # save results from this iteration
        if is_saving:
            assert opti_opts.output_folder is not None
            bpe_results.save(opti_opts.output_folder / f"bpe_results_iter_{iter_count}.hdf5")
            cur_results.save(opti_opts.output_folder / f"cur_results_iter_{iter_count}.hdf5")

        # increment counter
        iter_count += 1

        if failed:
            break

    # display if this converged out timed out on iteration steps
    if not convergence and not failed:
        logger.log(LogLevel.L5, "Stopped iterating due to hitting the max number of iterations: %s.", opti_opts.max_iters)

    # run an optional final function before doing the final simulation
    if opti_opts.final_func is not None:
        opti_opts.final_func(**model_args, **init_saves)

    # Run for final time
    _print_divider(level=LogLevel.L3)
    logger.log(LogLevel.L3, "Running final simulation.")
    opti_opts.set_param_func(names=names, values=cur_results.params, **model_args)
    cur_results.innovs, results = _function_wrapper(
        model_func=opti_opts.model_func,
        cost_func=opti_opts.cost_func,
        model_args=model_args,
        cost_args=opti_opts.cost_args,
        return_results=True,
    )
    bpe_results.num_evals += 1
    cur_results.cost = 0.5 * _calc_sum_squares(cur_results.innovs, ignore_nans=True)
    bpe_results.final_innovs = cur_results.innovs.copy()
    bpe_results.final_params = cur_results.params.copy()
    bpe_results.final_cost   = cur_results.cost  # fmt: skip
    bpe_results.costs.append(cur_results.cost)

    # display final status
    logger.log(LogLevel.L5, " Final parameters: %s", bpe_results.final_params)
    logger.log(LogLevel.L5, " Final cost: %s", bpe_results.final_cost)

    # analyze BPE results
    _analyze_results(opti_opts, bpe_results, jacobian)

    # show status and save results
    if is_saving:
        logger.log(LogLevel.L2, 'Saving results to: "%s".', filename)
    if is_saving:
        bpe_results.save(filename)

    # display total elapsed time
    logger.log(LogLevel.L1, "BPE Model completed: %s", time.strftime("%H:%M:%S", time.gmtime(time.time() - start_model)))

    return (bpe_results, results)


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_estimation_batch", exit=False)
    doctest.testmod(verbose=False)
