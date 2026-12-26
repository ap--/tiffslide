"""tiffslide._virtual

base classes for slides that aren't stored in a single tiff file

The classes provide the parts of the tifffile.TiffFile interface that are required by
TiffSlide.

"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType
from types import TracebackType
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import numpy as np
import zarr
from fsspec import AbstractFileSystem
from imagecodecs import bmp_decode
from imagecodecs import jpeg_decode
from imagecodecs import png_decode

from tiffslide._tilestore import TileStore

if TYPE_CHECKING:
    from numpy.typing import DTypeLike
    from numpy.typing import NDArray

__all__ = [
    "EncodedImageSeries",
    "KeyFile",
    "VirtualFile",
    "VirtualPage",
    "VirtualSeries",
    "decode_rgb",
]

_DECODERS: dict[str, Callable[[bytes], Any]] = {
    "JPEG": jpeg_decode,
    "PNG": png_decode,
    "BMP24": bmp_decode,
}


def decode_rgb(data: bytes, image_format: str) -> NDArray[np.uint8]:
    """decode an image and return it as an array of shape height, width, 3"""
    arr: NDArray[np.uint8] = _DECODERS[image_format](data)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.shape[-1] < 3:
        arr = np.repeat(arr[..., :1], 3, axis=-1)
    return arr[..., :3]


class KeyFile(dict[str, dict[str, str]]):
    """sections of a file in ini format"""

    def __init__(self, data: bytes, name: str) -> None:
        super().__init__()
        self._name = name
        section: dict[str, str] = {}
        for line in data.decode("utf-8-sig", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("[") and "]" in line:
                section = self.setdefault(line[1 : line.index("]")], {})
            elif "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                if key.strip():
                    section[key.strip()] = value.lstrip()

    def value(self, section: str, key: str) -> str:
        try:
            return self[section][key]
        except KeyError:
            raise ValueError(f"missing {key} of {section} in {self._name}") from None

    def integer(self, section: str, key: str, *, minimum: int = 0) -> int:
        value = int(self.value(section, key))
        if value < minimum:
            raise ValueError(f"invalid {key} of {section} in {self._name}: {value}")
        return value


class VirtualPage:
    """provides the metadata that's available as tags in tiff files"""

    description = ""
    tags: Mapping[Any, Any] = MappingProxyType({})

    def __init__(self, series: VirtualSeries) -> None:
        self.shape = series.shape
        self.tilelength, self.tilewidth = series.chunks


class VirtualSeries:
    """an image with one or more levels

    Parameters
    ----------
    name:
        name of the image
    shape:
        height, width, samples
    open_store:
        returns the zarr store for the image. The argument is False if no threads
        should be used
    levels:
        lower resolution levels
    """

    axes = "YXS"
    ndim = 3

    def __init__(
        self,
        name: str,
        *,
        shape: tuple[int, int, int],
        chunks: tuple[int, int],
        open_store: Callable[[bool], TileStore],
        dtype: DTypeLike = np.uint8,
        levels: list[VirtualSeries] | None = None,
    ) -> None:
        self.name = name
        self.shape = shape
        self.chunks = chunks
        self.dtype = np.dtype(dtype)
        self._open_store = open_store
        self.levels = [self, *(levels or [])]

    def __getitem__(self, item: int) -> VirtualPage:
        return [VirtualPage(self)][item]

    def __len__(self) -> int:
        return 1

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} {self.shape}>"

    def open_level(self, *, threaded: bool = True) -> TileStore:
        """return a zarr store that only contains this level"""
        return self._open_store(threaded)

    def asarray(self) -> NDArray[Any]:
        return zarr.open_array(self.open_level(), mode="r")[:]  # type: ignore


class EncodedImageSeries(VirtualSeries):
    """a small image that's decoded when it's first accessed"""

    def __init__(self, name: str, read: Callable[[], NDArray[np.uint8]]) -> None:
        self.name = name
        self.dtype = np.dtype(np.uint8)
        self.levels = [self]
        self._read = read

    @cached_property
    def _array(self) -> NDArray[np.uint8]:
        return self._read()

    @property
    def shape(self) -> tuple[int, int, int]:  # type: ignore[override]
        return self._array.shape  # type: ignore[return-value]

    @property
    def chunks(self) -> tuple[int, int]:  # type: ignore[override]
        return self.shape[:2]

    def open_level(self, *, threaded: bool = True) -> TileStore:
        return TileStore(
            shape=self.shape,
            chunks=self.chunks,
            dtype=self.dtype,
            read_chunk=lambda row, column: self._array,
            threaded=False,
        )

    def asarray(self) -> NDArray[Any]:
        return self._array


class VirtualFile:
    """base class for slides that consist of multiple files

    Subclasses set `series`, where the first item is the slide and the others are the
    associated images.
    """

    vendor: ClassVar[str]
    series: list[VirtualSeries]

    def __init__(self, fs: AbstractFileSystem, path: str) -> None:
        self.fs = fs
        self.path = path
        self.filename = path.rsplit("/", 1)[-1]

    @classmethod
    def detect(cls, fs: AbstractFileSystem, path: str) -> bool:
        """return if the file can be opened with this class"""
        raise NotImplementedError

    def get_properties(self) -> dict[str, Any]:
        """return the properties of the slide except for the level information"""
        raise NotImplementedError

    @property
    def icc_profile(self) -> bytes | None:
        """color profile of the slide"""
        return None

    def read(self, path: str, offset: int = 0, size: int | None = None) -> bytes:
        """read a part of a file. This can be used from multiple threads."""
        end = None if size is None else offset + size
        data: bytes = self.fs.cat_file(path, start=offset, end=end)
        if size is not None and len(data) != size:
            raise ValueError(f"unexpected end of file: {path!r}")
        return data

    @property
    def pages(self) -> list[VirtualPage]:
        return [self.series[0][0]]

    def close(self) -> None:
        # files are only open while reading
        pass

    def __enter__(self) -> VirtualFile:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.filename!r}>"

    def __getattr__(self, item: str) -> Any:
        # these files don't support any of the tifffile format checks
        if item.startswith("is_"):
            return False
        raise AttributeError(item)
