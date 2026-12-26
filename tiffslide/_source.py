"""tiffslide._source

provides helpers for reopening slides in other processes

"""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from typing import Any

from fsspec import AbstractFileSystem
from fsspec.core import OpenFile

from tiffslide._types import OpenFileLike
from tiffslide._types import TiffFileIO

__all__ = [
    "SlideSource",
    "reopen_filesystem",
]


def reopen_filesystem(fs: Any) -> Any:
    """return an equivalent filesystem that is usable in the current process

    Async filesystem instances can't be used after a fork.
    """
    if isinstance(fs, AbstractFileSystem):
        return type(fs)(*fs.storage_args, **fs.storage_options)
    return fs


class _FileRef:
    """picklable reference to a file that was passed as an open file"""

    def __init__(self, fs: Any, path: str, *, is_open_file: bool = False) -> None:
        self.fs = fs
        self.path = path
        self.is_open_file = is_open_file

    def open(self) -> Any:
        if self.fs is None:
            return open(self.path, "rb")
        fs = reopen_filesystem(self.fs)
        if self.is_open_file:
            return OpenFile(fs, self.path)
        return fs.open(self.path)


def _get_file_ref(obj: Any) -> Any:
    """return a representation of obj that can be reopened in another process"""
    if isinstance(obj, (str, os.PathLike, dict, _FileRef)):
        return obj
    if isinstance(obj, io.BytesIO):
        # processes don't share the memory of the buffer
        return obj

    fs, path = getattr(obj, "fs", None), getattr(obj, "path", None)
    if fs is not None and isinstance(path, str):
        is_open_file = not isinstance(obj, TiffFileIO) and isinstance(obj, OpenFileLike)
        return _FileRef(fs, path, is_open_file=is_open_file)

    name = getattr(obj, "name", None)
    if isinstance(obj, (io.BufferedReader, io.FileIO)) and isinstance(name, str):
        return _FileRef(None, os.path.abspath(name))

    raise TypeError(
        f"can't use a slide opened from a {type(obj).__name__!r} object in another"
        " process. Open the slide in the worker process, or open it from a path,"
        " an fsspec urlpath or an fsspec file."
    )


class SlideSource:
    """remembers how a slide was opened to be able to open it again

    Parameters
    ----------
    opener:
        module level function that returns the object backing the slide
    fileobj:
        path, urlpath, fsspec OpenFile, file object or kerchunk specification
    kwargs:
        keyword arguments for opener
    """

    def __init__(self, opener: Callable[..., Any], fileobj: Any, **kwargs: Any) -> None:
        self._opener = opener
        self._fileobj = fileobj
        self._kwargs = kwargs
        # tifffile interprets the current position as the start of the file
        self._offset = fileobj.tell() if isinstance(fileobj, TiffFileIO) else 0

    def open(self) -> Any:
        """open the slide"""
        return self._opener(self._fileobj, **self._kwargs)

    def reopen(self) -> Any:
        """open the slide without sharing open files with other processes"""
        fileobj = _get_file_ref(self._fileobj)
        if isinstance(fileobj, _FileRef):
            fileobj = fileobj.open()
        if isinstance(fileobj, TiffFileIO):
            fileobj.seek(self._offset)
        return self._opener(fileobj, **self._kwargs)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fileobj"] = _get_file_ref(self._fileobj)
        return state
