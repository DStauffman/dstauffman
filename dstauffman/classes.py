r"""
Contains the high level classes used to subclass other classes.

Notes
-----
#.  Written by David C. Stauffer in March 2015.
#.  Added mutable integer Counter class in January 2016.
#.  Updated by David C. Stauffer in June 2020 to make MetaClass methods public for direct use if desired.

"""  # pylint: disable=protected-access

# %% Imports
from __future__ import annotations

import doctest
import sys
from typing import Any, Literal, NotRequired, overload, TYPE_CHECKING, TypedDict, Unpack
import unittest
import warnings

from slog import IntEnumPlus, is_dunder

from dstauffman.constants import HAVE_H5PY, HAVE_NUMPY, HAVE_PANDAS
from dstauffman.utils import find_in_range

__lazy_modules__ = ["h5py", "pandas"]
if HAVE_H5PY:
    import h5py
if HAVE_NUMPY:
    from numpy import all as np_all, asarray, inf, int64, ndarray, ndim, printoptions
else:
    from array import array as ndarray  # type: ignore[assignment]
    from math import inf

    from nubs import np_all  # type: ignore[no-redef]
if HAVE_PANDAS:
    from pandas import DataFrame

# %% Constants
# name of the HDF5 attribute that stores the original type for dates, as they are saved as integers
_DATE_ATTR = "numpy_dtype"

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    _B = NDArray[np.bool_]
    _Sets = set[str] | frozenset[str]
    _Time = float | np.datetime64

    class _PPrintKwArgs(TypedDict):
        name: NotRequired[str]
        indent: NotRequired[int]
        align: NotRequired[bool]
        disp: NotRequired[bool]
        offset: NotRequired[int]
        max_elements: NotRequired[int | None]


# %% Functions - _frozen
def _frozen(set_: Callable) -> Callable:
    r"""
    Support function for Frozen class.

    Raise an error when trying to set an undeclared name, or when calling
    from a method other than Frozen.__init__ or the __init__ method of
    a class derived from Frozen.

    """

    def set_attr(self: Any, name: str, value: Any) -> None:
        r"""Define a custom set_attr function (instead of default setattr)."""
        if hasattr(self, name):
            # If attribute already exists, simply set it
            set_(self, name, value)
            return
        if sys._getframe(1).f_code.co_name == "__init__":  # noqa: SLF001
            # Allow __setattr__ calls in __init__ calls of proper object types
            for key, val in sys._getframe(1).f_locals.items():  # pragma: no branch  # noqa: SLF001
                if key == "self" and isinstance(val, self.__class__):  # pragma: no branch
                    set_(self, name, value)
                    return
        # fmt: off
        raise AttributeError(f"You cannot add attribute of {name} to {self} in {sys._getframe(1).f_code.co_name}.")  # noqa: SLF001
        # fmt: on

    # return the custom defined function
    return set_attr


# %% Classes - Frozen
class Frozen:
    r"""
    Frozen class that doesn't allow new attributes.

    Subclasses of Frozen are frozen, i.e. it is impossible to add new attributes to them or their
    instances.

    Methods
    -------
    pprint : Displays a pretty print version of the class.

    Raises
    ------
    AttributeError
        If you try to add a new attribute outside of the initializer

    Examples
    --------
    >>> from dstauffman import Frozen
    >>> class Data(Frozen):
    ...     def __init__(self):
    ...         self.value = 1
    >>> data = Data()
    >>> data.value = 2
    >>> try:
    ...     data.valeu = 3  # misspelled
    ... except AttributeError:
    ...     print("Not allowed")
    Not allowed

    """

    # freeze the set attributes function based on the above `frozen` funcion
    __setattr__ = _frozen(object.__setattr__)

    class __metaclass__(type):  # noqa: N801
        __setattr__ = _frozen(type.__setattr__)

    @overload
    def pprint(self: Any, return_text: Literal[True], **kwargs: Unpack[_PPrintKwArgs]) -> str: ...
    @overload
    def pprint(self: Any, return_text: Literal[False], **kwargs: Unpack[_PPrintKwArgs]) -> None: ...
    @overload
    def pprint(  # ty: ignore[inconsistent-overload-implementation]
        self: Any, **kwargs: Unpack[_PPrintKwArgs]
    ) -> str | None: ...
    def pprint(self: Any, return_text: bool = False, **kwargs: Unpack[_PPrintKwArgs]) -> str | None:
        r"""
        Displays a pretty print version of the class.

        Parameters
        ----------
        return_text : bool, optional, default is False
            Whether to return the text
        **kwargs : dict
            Additional arguments to pass to `pprint_dict`, such as {"name", "indent", "align", "disp", "exclude"}

        Returns
        -------
        str
            Text that was displayed, only returned if return_text is True

        Examples
        --------
        >>> from dstauffman import Frozen
        >>> class Data(Frozen):
        ...     def __init__(self):
        ...         self.a = 1
        ...         self.bb = "two"
        >>> data = Data()
        >>> data.pprint(indent=2)
        Data
          a  = 1
          bb = two

        """
        name = kwargs.pop("name") if "name" in kwargs else self.__class__.__name__
        text = pprint_dict(self.__dict__, name=name, **kwargs)  # type: ignore[misc]
        return text if return_text else None


# %% MetaClasses - SaveAndLoad
class SaveAndLoad(type):
    r"""
    Metaclass to add "save" and "load" methods to the given class.

    Notes
    -----
    #.  See `save_method` and `load_method` for the options to the methods that are added.

    Examples
    --------
    >>> from dstauffman import SaveAndLoad
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> class Data(metaclass=SaveAndLoad):
    ...     def __init__(self):
    ...         self.x = np.array([1.0, 2.0, 3.0])
    ...         self.y = np.zeros(3)
    >>> data = Data()
    >>> data.y[:] = [4.0, 5.0, 6.0]
    >>> with TemporaryDirectory() as folder:
    ...     filename = Path(folder) / "data.hdf5"
    ...     data.save(filename)
    ...     data2 = Data.load(filename)
    >>> print(data2.y)
    [4. 5. 6.]

    """

    def __init__(cls, name: Any, bases: Any, dct: Any) -> None:
        r"""Add the "save" and "load" classes if they are not already present."""
        if not hasattr(cls, "save"):
            cls.save = save_method
        if not hasattr(cls, "load"):
            cls.load = classmethod(load_method)  # type: ignore[var-annotated]

        super().__init__(name, bases, dct)


# %% Methods - save_hdf5
def save_hdf5(
    self: Any,
    filename: Path | None = None,
    *,
    file: h5py.File | None = None,
    base_group: str = "self",
    meta: dict[str, Any] | None = None,
    exclusions: _Sets | None = None,
    **kwargs: Any,
) -> None:
    r"""
    Save the object to disk as an HDF5 file.

    Parameters
    ----------
    self : class instance or dict
        Instance that this method is added to, otherwise, use a dictionary
    filename : str
        Name of the file to save
    file : class h5py.File, optional
        An optional already existing file to save the contents to
    base_group : str, optional, default is "self"
        The base group to save the content in
    meta : dict, optional
        Meta information to write to the file attributes
    exclusions : set, optional
        Fieldnames to not write out to disk
    **kwargs : dict
        Extra arguments to pass to the HDF5 dataset creation

    Notes
    -----
    #.  Written by David C. Stauffer in May 2015.
    #.  Updated by David C. Stauffer to include meta information and expose compression options in
        October 2021.
    #.  Numpy dates are saved as integers, along with their type, so that `load_hdf5` can convert them back.

    Examples
    --------
    >>> from dstauffman import save_hdf5, get_tests_dir
    >>> data = {"time": [1, 2, 3, 4, 5], "data": [0, 0.5, 1.0, 1.5, 2], "ver": 1.0}
    >>> filename = get_tests_dir() / "test_file.hdf5"
    >>> meta = {"num_pts": 5}
    >>> exclusions = {"ver", }
    >>> save_hdf5(data, filename, meta=meta, exclusions=exclusions)  # doctest: +SKIP

    """

    def _save_data(
        self: Any,
        *,
        file: h5py.File,
        base_group: str,
        meta: dict[str, Any] | None,
        exclusions: _Sets | None,
        **kwargs: Any,
    ) -> None:
        # alias keyword options
        compression = kwargs.pop("compression", "gzip")
        shuffle = kwargs.pop("shuffle", True)
        # create group
        grp = file.create_group(base_group)
        # write meta data
        if meta is not None:
            for meta_key, value in meta.items():
                grp.attrs[meta_key] = value
        # figure out how to loop over self
        types = (dict, DataFrame) if HAVE_PANDAS else (dict,)
        temp = vars(self) if not isinstance(self, types) else self
        nested = {"meta": None, "exclusions": exclusions, "compression": compression, "shuffle": shuffle, **kwargs}
        # loop and write data by name and type criteria
        for key in temp:
            if is_dunder(key):  # type: ignore[arg-type]
                continue
            if exclusions is not None and key in exclusions:
                continue
            value = temp[key]
            if value is not None:
                if isinstance(value, dict):
                    _save_data(value, file=file, base_group=f"{base_group}/{key}", **nested)
                    continue
                if hasattr(value, "__metaclass__") and value.__metaclass__ is Frozen.__metaclass__:
                    # TODO: is their a more generic way other than just checking the metaclass?
                    _save_data(value, file=file, base_group=f"{base_group}/{key}", **nested)
                    continue
                # convert the numpy types that HDF5 doesn't support
                date_type: str | None = None
                kind = getattr(getattr(value, "dtype", None), "kind", "")
                if kind == "U":
                    value = str(value) if ndim(value) == 0 else asarray(value).astype(object)
                elif kind in {"M", "m"} and getattr(value.dtype, "tz", None) is None:
                    date_type = str(value.dtype)
                    value = asarray(value).astype(int64)[()]
                if isinstance(value, (str, bytes)):
                    force_no_compression = True
                else:
                    try:
                        iter(value)
                    except TypeError:
                        force_no_compression = True
                    else:
                        force_no_compression = False
                if force_no_compression:
                    dataset = grp.create_dataset(key, data=value, compression=None, shuffle=False, **kwargs)
                else:
                    try:
                        dataset = grp.create_dataset(key, data=value, compression=compression, shuffle=shuffle, **kwargs)
                    except TypeError as exception:
                        raise TypeError(f'Problem converting field: "{key}"') from exception
                if date_type is not None:
                    dataset.attrs[_DATE_ATTR] = date_type

    # check for nominal process of creating new file
    if file is None:
        # exit if no filename
        if filename is None:
            return
        # Save data
        with h5py.File(filename, "w") as new_file:
            _save_data(self, file=new_file, base_group=base_group, meta=meta, exclusions=exclusions, **kwargs)
        return
    # if file is given, then continue writing to the already open file
    _save_data(self, file=file, base_group=base_group, meta=meta, exclusions=exclusions, **kwargs)


# %% Methods - load_hdf5
@overload
def load_hdf5[T](cls: type[T], filename: Path | None, return_meta: Literal[False] = ...) -> T: ...
@overload
def load_hdf5[T](
    cls: dict[str, None] | list[str] | set[str] | tuple[str, ...],
    filename: Path | None,
    return_meta: Literal[False] = ...,
) -> type[Any]: ...
@overload
def load_hdf5[T](cls: None, filename: Path | None, return_meta: Literal[False] = ...) -> type[Any]: ...
@overload
def load_hdf5[T](cls: type[T], filename: Path | None, return_meta: Literal[True]) -> tuple[T, dict[str, Any]]: ...
@overload
def load_hdf5[T](
    cls: dict[str, None] | list[str] | set[str] | tuple[str, ...], filename: Path | None, return_meta: Literal[True]
) -> tuple[type[Any], dict[str, Any]]: ...
@overload
def load_hdf5[T](cls: None, filename: Path | None, return_meta: Literal[True]) -> tuple[type[Any], dict[str, Any]]: ...
def load_hdf5[T](
    cls: type[T] | dict[str, None] | list[str] | set[str] | tuple[str, ...] | None,
    filename: Path | None = None,
    return_meta: bool = False,
) -> T | type[Any] | tuple[T, dict[str, Any]] | tuple[type[Any], dict[str, Any]]:
    r"""
    Load the object from disk.

    Parameters
    ----------
    cls : Class, dict, list, set or tuple, optional
        Class that this method will be added to (typically via metaclass), or the names of the fields to load, where the
        others are ignored, and a nested dictionary only loads those fields from within that group, or None for everything
    filename : str
        Name of the file to load
    return_meta : bool, optional, defaults to False
        Return any meta information found in the file

    Returns
    -------
    out : class instance
        Data from the file, as an instance of the given class
    meta : dict
        Meta information from the file, only returned if return_meta is True

    Raises
    ------
    ValueError
        If no filename is given

    Notes
    -----
    #.  Written by David C. Stauffer in May 2015.
    #.  Updated by David C. Stauffer to include meta information in October 2021.
    #.  Text is returned the same way that it was saved, as either str or bytes.

    Examples
    --------
    >>> from dstauffman import load_hdf5, get_tests_dir
    >>> filename = get_tests_dir() / "test_file.hdf5"
    >>> (data, meta) = load_hdf5(None, filename, return_meta=True)  # doctest: +SKIP

    """

    def _read_value(dataset: h5py.Dataset) -> Any:
        if _DATE_ATTR in dataset.attrs:
            return dataset[()].astype(dataset.attrs[_DATE_ATTR])
        string_info = h5py.check_string_dtype(dataset.dtype)
        if string_info is not None and string_info.encoding == "utf-8":
            return dataset.asstr()[()]
        # Note dataset.value is now dataset[()] because of updated HDF5 API
        return dataset[()]

    def _load_dataset(out: Any, group: h5py.Group, limit_fields: bool) -> None:
        is_dict = isinstance(out, dict)
        for field in group:
            exists = field in out if is_dict else hasattr(out, field)
            if limit_fields and not exists:
                continue
                # raise AttributeError(f'type object "{out.__name__}" has not attribute "{field}"')
            value: Any
            if isinstance(group[field], h5py.Group):
                value = (out[field] if is_dict else getattr(out, field)) if exists else None
                if isinstance(value, dict):
                    # load into a copy, so that the inputs are not modified
                    value = dict(value)
                    _load_dataset(value, group[field], limit_fields=limit_fields)
                elif hasattr(value, "__dict__"):
                    _load_dataset(value, group[field], limit_fields=limit_fields)
                else:
                    # nothing to load it into, so get everything
                    value = type("Temp", (object,), {})  # TODO: be able to specify this?
                    _load_dataset(value, group[field], limit_fields=False)
            else:
                value = _read_value(group[field])
            if is_dict:
                out[field] = value
            else:
                setattr(out, field, value)

    if filename is None:
        raise ValueError("No file specified to load.")
    # Load data
    out: T | type[Any]
    if cls is None:
        out = type("Temp", (object,), {})
        limit_fields = False
    elif isinstance(cls, dict):
        out = type("Temp", (object,), cls)
        limit_fields = True
    elif isinstance(cls, (list, set, tuple)):
        out = type("Temp", (object,), {k: None for k in cls})  # noqa: C420
        limit_fields = True
    else:
        out = cls()
        limit_fields = False  # TODO: set to True or have option to raise or not raise error?
    with h5py.File(filename, "r") as file:
        for key in file:
            group = file[key]
            if return_meta:
                meta: dict[str, Any] = dict(group.attrs.items())
            _load_dataset(out, group=group, limit_fields=limit_fields)
    if return_meta:
        return (out, meta)  # type: ignore[return-value]
    return out


# %% Methods - save_method
def save_method(
    self: Any,
    filename: Path | None = None,
    *,
    meta: dict[str, Any] | None = None,
    exclusions: _Sets | None = None,
    **kwargs: Any,
) -> None:
    r"""
    Save the object to disk.

    Parameters
    ----------
    self : class instance or dict
        Instance that this method is added to, otherwise, use a dictionary
    filename : class pathlib.Path
        Name of the file to save
    meta : dict, optional
        Meta information to save to the file, keys are strings, values can be anything saveable to HDF5 datasets
    exclusions : set, optional
        Names of fields to exclude when saving to file
    **kwargs : dict
        Extra arguments to pass to the HDF5 dataset creation

    Examples
    --------
    >>> from dstauffman import SaveAndLoad
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> class Data(metaclass=SaveAndLoad):
    ...     def __init__(self):
    ...         self.x = np.array([1.0, 2.0, 3.0])
    ...         self.y = np.zeros(3)
    >>> data = Data()
    >>> data.y[:] = [4.0, 5.0, 6.0]
    >>> with TemporaryDirectory() as folder:
    ...     filename = Path(folder) / "data.hdf5"
    ...     data.save(filename, meta={"version": 1}, exclusions={"x"})  # this calls save_method
    ...     data2, meta = Data.load(filename, return_meta=True)
    >>> print(data2.y)
    [4. 5. 6.]

    >>> print(meta["version"])
    1

    """
    # exit if no filename is given
    if filename is None:
        return
    try:
        additional_exclusions = self._exclude_fields()
    except AttributeError:
        pass
    else:
        # make a new set, so that the input is not modified
        exclusions = set(additional_exclusions) if exclusions is None else exclusions | set(additional_exclusions)
    save_hdf5(self, filename, meta=meta, exclusions=exclusions, **kwargs)


# %% Methods - load_method
@overload
def load_method[T](cls: type[T], filename: Path | None, return_meta: Literal[False] = ...) -> T: ...
@overload
def load_method[T](cls: type[T], filename: Path | None, return_meta: Literal[True]) -> tuple[T, dict[str, Any]]: ...
def load_method[T](cls: type[T], filename: Path | None = None, return_meta: bool = False) -> T | tuple[T, dict[str, Any]]:
    r"""
    Load the object from disk.

    Parameters
    ----------
    cls : Class
        Class that this method will be added to (typically via metaclass)
    filename : class pathlib.Path
        Name of the file to load
    return_meta : bool, optional, defaults to False
        Return any meta information found in the file

    Returns
    -------
    out : class instance
        Data from the file
    meta : dict
        Meta information from the file, only returned if return_meta is True

    Raises
    ------
    ValueError
        If no filename is given

    Examples
    --------
    >>> from dstauffman import SaveAndLoad
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> class Data(metaclass=SaveAndLoad):
    ...     def __init__(self):
    ...         self.x = np.array([1.0, 2.0, 3.0])
    ...         self.y = np.zeros(3)
    >>> data = Data()
    >>> data.y[:] = [4.0, 5.0, 6.0]
    >>> with TemporaryDirectory() as folder:
    ...     filename = Path(folder) / "data.hdf5"
    ...     data.save(filename)
    ...     data2 = Data.load(filename)  # this calls load_method
    >>> print(data2.y)
    [4. 5. 6.]

    """
    if filename is None:
        raise ValueError("No file specified to load.")
    return load_hdf5(cls, filename, return_meta=return_meta)  # type: ignore[call-overload, no-any-return]


# %% pprint
def pprint(self: Any, return_text: bool = False, **kwargs: Any) -> str | None:
    r"""
    Displays a pretty print version of the class.

    Parameters
    ----------
    self : class instance
        Instance that this method is added to
    return_text : bool, optional, default is False
        Whether to return the text
    **kwargs : dict
        Additional arguments to pass to `pprint_dict`, such as {"name", "indent", "align", "disp", "exclude"}

    Returns
    -------
    str
        Text that was displayed, only returned if return_text is True

    Examples
    --------
    >>> from dstauffman import pprint
    >>> class Data:
    ...     def __init__(self):
    ...         self.a = 1
    ...         self.bb = "two"
    >>> pprint(Data())
    Data
     a  = 1
     bb = two

    """
    name = kwargs.pop("name") if "name" in kwargs else self.__class__.__name__
    text = pprint_dict(self.__dict__, name=name, **kwargs)
    return text if return_text else None


# %% pprint_dict
def pprint_dict(
    dct: dict[Any, Any],
    *,
    name: str = "",
    indent: int = 1,
    align: bool = True,
    disp: bool = True,
    offset: int = 0,
    max_elements: int | None = None,
    exclude: set[str] | None = None,
) -> str:
    r"""
    Print all the fields and their values.

    Parameters
    ----------
    dct : dict
        Dictionary to print
    name : str, optional, default is empty string
        Name title to print first
    indent : int, optional, default is 1
        Number of characters to indent before all the fields
    align : bool, optional, default is True
        Whether to align all the equal signs
    disp : bool, optional, default is True
        Whether to display the text to the screen
    offset : int, optional, default is 0
        Additional offset for recursive calls
    max_elements : int, optional, default is None meaning don't change
        Maximum number of elements to show in array, if zero, then only show shape of array
    exclude : set[str], optional
        Names to exclude when printing

    Returns
    -------
    str
        Text that was displayed

    Notes
    -----
    #.  Written by David C. Stauffer in February 2017.
    #.  Updated by David C. Stauffer in June 2020 for better recursive support.

    Examples
    --------
    >>> from dstauffman import pprint_dict
    >>> dct = {"a": 1, "bb": 2, "ccc": 3}
    >>> name = "Demonstration"
    >>> text = pprint_dict(dct, name=name)
    Demonstration
     a   = 1
     bb  = 2
     ccc = 3

    """
    # print the name of the class/dictionary
    lines: list[str] = []
    if name:
        lines.append(" " * offset + name)
    # build indentation padding
    this_indent = " " * (indent + offset)
    # find the length of the longest field name
    pad_len = max(len(x) for x in dct)
    # loop through fields
    for this_key, this_value in dct.items():
        if exclude is not None and this_key in exclude:
            continue
        if hasattr(this_value, "pprint"):
            this_name = f"{this_key} (class {this_value.__class__.__name__})"
            try:
                this_line = this_value.pprint(
                    name=this_name,
                    indent=indent,
                    align=align,
                    disp=False,
                    return_text=True,
                    offset=offset + indent,
                    max_elements=max_elements,
                )
            except Exception:  # pylint: disable=broad-exception-caught  # noqa: BLE001
                # TODO: do I need this check or just let it fail?
                warnings.warn("pprint recursive call failed, reverting to default.")
                this_pad = " " * (pad_len - len(this_key)) if align else ""
                this_line = f"{this_indent}{this_key}{this_pad} = {this_value}"
        else:
            this_pad = " " * (pad_len - len(this_key)) if align else ""
            if max_elements is None or not HAVE_NUMPY:
                this_line = f"{this_indent}{this_key}{this_pad} = {this_value}"
            elif max_elements == 0:
                if isinstance(this_value, ndarray):
                    this_line = f"{this_indent}{this_key}{this_pad} = <ndarray {this_value.dtype} {this_value.shape}>"
                elif isinstance(this_value, IntEnumPlus):  # TODO: may not be necessary on newer versions of Python?
                    this_line = f"{this_indent}{this_key}{this_pad} = {this_value.__class__.__name__}"
                else:
                    this_line = f"{this_indent}{this_key}{this_pad} = {type(this_value)}"
            else:
                with printoptions(threshold=max_elements):
                    this_line = f"{this_indent}{this_key}{this_pad} = {this_value}"
        lines.append(this_line)
    text = "\n".join(lines)
    if disp:
        print(text)
    return text


# %% Functions - chop_time
def chop_time(
    self: Any,
    time_field: str,
    *,
    exclude: _Sets | None = None,
    ti: _Time = -inf,
    tf: _Time = inf,
    inclusive: bool = False,
    mask: bool | _B | None = None,
    precision: float | np.timedelta64 = 0,
    left: bool = True,
    right: bool = True,
) -> None:
    r"""
    Chops the class to only include values within the given time span.

    Parameters
    ----------
    self : class Any
        Instance of the class that this method is operating on
    time_field : str
        The name of the time field to use for reference
    exclude : list[str]
        Names of any fields to exclude from chopping
    ti : float, optional
        Time to start from, inclusive
    tf : float, optional
        Time to end at, inclusive
    inclusive : bool, optional, default is False
        Whether to inclusively count both endpoints (overrules left and right)
    mask : (N,) ndarray of bool, optional
        A mask to pre-apply to the results
    precision : int or float, optional, default is zero
        A precision to apply to the comparisons
    left : bool, optional, default is True
        Whether to include the left endpoint in the range
    right : bool, optional, default is True
        Whether to include the right endpoint in the range

    Notes
    -----
    #.  Written by David C. Stauffer in October 2020.
    #.  Updated by David C. Stauffer in June 2021 to better wrap the find_in_range function.

    Examples
    --------
    >>> from dstauffman import chop_time
    >>> import numpy as np
    >>> self = type("Temp", (object, ), {"time": np.array([1, 3, 4, 8]), "data": np.array([7, 8, 9, 1])})
    >>> time_field = "time"
    >>> ti = 2
    >>> tf = 5
    >>> print(self.time)
    [1 3 4 8]

    >>> print(self.data)
    [7 8 9 1]

    >>> chop_time(self, time_field=time_field, ti=ti, tf=tf)
    >>> print(self.time)
    [3 4]

    >>> print(self.data)
    [8 9]

    """
    # build the new index
    ix = find_in_range(
        getattr(self, time_field), min_=ti, max_=tf, inclusive=inclusive, mask=mask, precision=precision, left=left, right=right
    )
    # exit early if no data is getting dropped
    if np_all(ix):
        return
    # drop data
    for key in vars(self):
        if key.startswith("_"):
            continue
        if exclude is not None and key in exclude:
            continue
        if (old := getattr(self, key)) is not None:
            setattr(self, key, old[..., ix])


# %% Functions - subsample_class
def subsample_class(self: Any, skip: int = 30, start: int = 0, skip_fields: frozenset[str] | set[str] | None = None) -> None:
    r"""
    Subsamples the class instance to every `skip` data point.

    Parameters
    ----------
    self : class Any
        Instance of the class that this method is operating on
    skip : int, optional
        The number of points between data to ignore
    start : int, optional
        The point to start skipping from
    skip_fields : set[str], optional
        The name of any fields to ignore

    Notes
    -----
    #.  Written by David C. Stauffer in October 2020.

    Examples
    --------
    >>> from dstauffman import subsample_class
    >>> import numpy as np
    >>> self = type("Temp", (object, ), {"time": np.array([1, 3, 4, 8]), \
    ...     "data": np.array([7, 8, 9, 1]), "name": "name"})
    >>> skip = 2
    >>> start = 1
    >>> skip_fields = {"name", }
    >>> print(self.time)
    [1 3 4 8]

    >>> print(self.data)
    [7 8 9 1]

    >>> subsample_class(self, skip=skip, start=start, skip_fields=skip_fields)
    >>> print(self.time)
    [3 8]

    >>> print(self.data)
    [8 1]

    >>> print(self.name)
    name

    """
    for key in vars(self):
        if key.startswith("_"):
            continue
        if skip_fields is not None and key in skip_fields:
            continue
        if (old := getattr(self, key)) is not None:
            setattr(self, key, old[..., start::skip])


# %% Unit test
if __name__ == "__main__":
    unittest.main(module="dstauffman.tests.test_classes", exit=False)
    doctest.testmod(verbose=False)
