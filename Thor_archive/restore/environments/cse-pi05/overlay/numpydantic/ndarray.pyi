from numpydantic.interface.hdf5 import H5ArrayPath
from numpydantic.interface.hdf5 import H5Proxy
from numpy import ndarray as Numpyndarray
import typing
import pathlib

# Add mypy-style generic params to a static type
# https://mypy.readthedocs.io/en/stable/generics.html#generic-type-aliases
TShape = typing.TypeVar('TShape')
TDtype = typing.TypeVar('TDtype')


NDArray = TShape | TDtype | H5ArrayPath | H5Proxy | Numpyndarray