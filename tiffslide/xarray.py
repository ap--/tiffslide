"""tiffslide.xarray

provides access to slides as an xarray.DataTree

"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np

try:
    import xarray as xr
    from xarray.backends import BackendArray
    from xarray.core import indexing
except ImportError:
    raise ImportError(
        "xarray is not installed, install it with: pip install tiffslide[xarray]"
    ) from None

from tiffslide._zarr import get_zarr_selection

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tiffslide.tiffslide import TiffSlide

__all__ = [
    "to_xarray",
]


def to_xarray(slide: TiffSlide) -> xr.DataTree:
    """return the slide as a tree with one node per level

    Each node (`level0`, `level1`, ...) contains the variable `image` with the
    dimensions `y`, `x` and `c`. Pixels are only read when they are accessed, and the
    slide has to stay open until then.

    The coordinates `x` and `y` are the centers of the pixels in level 0. That way
    `node.sel(x=slice(x0, x1), y=slice(y0, y1))` selects the same area in all levels.

    Use `image.chunk(image.encoding["preferred_chunks"])` to get a dask array with
    chunks that are aligned with the tiles in the file.

    The properties of the slide are available as `tree.attrs`.
    """
    dims = tuple(_DIMS[axis] for axis in slide.properties["tiffslide.series-axes"])
    nodes: dict[str, xr.Dataset] = {
        "/": xr.Dataset(
            attrs={k: v for k, v in slide.properties.items() if v is not None}
        )
    }
    for level, downsample in enumerate(slide.level_downsamples):
        array = _LevelArray(slide, level)
        coords = {}
        for dim, size in zip("xy", slide.level_dimensions[level]):
            coords[dim] = xr.Variable(
                dim,
                (np.arange(size) + 0.5) * downsample,
                attrs={"units": "px", "long_name": f"{dim} position in level 0"},
            )
        image = xr.Variable(
            dims,
            indexing.LazilyIndexedArray(array),
            encoding={"preferred_chunks": _get_preferred_chunks(dims, array.chunks)},
        )
        nodes[f"level{level}"] = xr.Dataset(
            {"image": image}, coords=coords, attrs={"downsample": downsample}
        )
    return xr.DataTree.from_dict(nodes)


_DIMS = {"Y": "y", "X": "x", "S": "c", "C": "c"}


MIN_CHUNK_SIZE = 512


def _get_preferred_chunks(dims: tuple[str, ...], chunks: Any) -> dict[str, int]:
    """combine small chunks, since the tiles of some formats are only a few pixels high"""
    return {
        dim: size if dim == "c" else size * -(-MIN_CHUNK_SIZE // size)
        for dim, size in zip(dims, chunks)
    }


class _LevelArray(BackendArray):  # type: ignore[misc]
    """array that reads the pixels of a level on access"""

    def __init__(self, slide: TiffSlide, level: int) -> None:
        self._slide = slide
        self._level = level

        width, height = slide.level_dimensions[level]
        axes = slide.properties["tiffslide.series-axes"]
        group = slide.zarr_group
        composition: Any = group.attrs.get("tiffslide.series-composition")
        if composition is None:
            array: Any = group[str(level)]
        else:
            array = group[f"{next(iter(composition['located_series']))}/{level}"]
        sizes = dict(zip(axes, array.shape)) | {"X": width, "Y": height}
        self.shape = tuple(sizes[axis] for axis in axes)
        self.dtype = array.dtype
        self.chunks = array.chunks

    def __getitem__(self, key: indexing.ExplicitIndexer) -> NDArray[Any]:
        arr: NDArray[Any] = indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._read
        )
        return arr

    def _read(self, key: tuple[int | slice, ...]) -> NDArray[Any]:
        """read the smallest region that contains all requested pixels"""
        region = []
        index: list[int | slice] = []
        for item, size in zip(key, self.shape):
            if isinstance(item, slice):
                numbers = range(size)[item]
                start = min(numbers, default=0)
                stop = max(numbers, default=-1) + 1
                index.append(slice(None, None, numbers.step))
            else:
                start, stop = int(item), int(item) + 1
                index.append(0)
            region.append(slice(start, stop))
        arr: Any = get_zarr_selection(
            self._slide.zarr_group, self._level, tuple(region)  # type: ignore[arg-type]
        )
        return np.asarray(arr[tuple(index)])
