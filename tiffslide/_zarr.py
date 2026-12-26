"""
provides helpers for handling and compositing arrays and zarr-like groups
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import zarr
from fsspec.implementations.reference import ReferenceFileSystem
from tifffile import TiffFile
from tifffile.zarr import ZarrTiffStore
from zarr.abc.store import Store
from zarr.core.buffer import Buffer
from zarr.core.buffer import BufferPrototype
from zarr.core.buffer import default_buffer_prototype
from zarr.core.buffer.cpu import Buffer as CpuBuffer
from zarr.core.sync import sync as _sync
from zarr.storage import FsspecStore
from zarr.storage import MemoryStore

from tiffslide._bif import open_bif_levels
from tiffslide._compat import NotTiffFile
from tiffslide._ndpi import open_scaled_level
from tiffslide._tilestore import ReadOnlyStore
from tiffslide._tilestore import slice_buffer
from tiffslide._types import Point3D
from tiffslide._types import SeriesCompositionInfo
from tiffslide._types import Size3D
from tiffslide._types import Slice3D
from tiffslide._virtual import VirtualFile

if TYPE_CHECKING:
    from numpy.typing import DTypeLike
    from numpy.typing import NDArray
    from zarr.abc.store import ByteRequest


__all__ = [
    "get_zarr_store",
    "get_zarr_depth_and_dtype",
    "get_zarr_selection",
]


# --- zarr storage classes --------------------------------------------


def _store_get_sync(
    store: Store,
    key: str,
    prototype: BufferPrototype | None = None,
    byte_range: ByteRequest | None = None,
) -> Buffer | None:
    """synchronous wrapper for store.get()"""
    if prototype is None:
        prototype = default_buffer_prototype()
    return _sync(store.get(key, prototype, byte_range=byte_range))


def _store_list_sync(store: Store) -> list[str]:
    """synchronous wrapper for store.list()"""

    async def _collect() -> list[str]:
        return [key async for key in store.list()]

    return list(_sync(_collect()))


def _store_list_prefix_sync(store: Store, prefix: str) -> list[str]:
    """synchronous wrapper for store.list_prefix()"""

    async def _collect() -> list[str]:
        return [key async for key in store.list_prefix(prefix)]

    return list(_sync(_collect()))


class _TiffStore(ZarrTiffStore):
    """ZarrTiffStore with support for byte range requests

    ZarrTiffStore exposes decoded chunks as uncompressed zarr chunks, and
    zarr>=3.5 reads only the required bytes of uncompressed chunks.
    """

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        buffer: Buffer | None = await super().get(key, prototype)
        if buffer is None:
            return None
        return slice_buffer(buffer, byte_range)


class _CompositedStore(ReadOnlyStore):
    """prefix-routing zarr v3 Store that mounts child stores under prefixes"""

    _stores: dict[str, Store]
    _base: MemoryStore

    def __init__(
        self,
        prefixed_stores: Mapping[str, Store],
        *,
        zattrs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(read_only=True)

        self._base = MemoryStore()
        # create a zarr v3 group in the memory store with optional attributes
        attributes: dict[str, Any] = {}
        if zattrs:
            attributes["tiffslide.series-composition"] = zattrs
        _zgroup = json.dumps(
            {"zarr_format": 3, "node_type": "group", "attributes": attributes}
        ).encode()
        _sync(self._base.set("zarr.json", CpuBuffer.from_bytes(_zgroup)))

        self._stores = {}
        for prefix, store in prefixed_stores.items():
            assert not prefix.endswith("/")
            self._stores[prefix] = store

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        prefix, _, subkey = key.partition("/")
        if subkey:
            try:
                store = self._stores[prefix]
            except KeyError:
                pass
            else:
                return await store.get(subkey, prototype, byte_range=byte_range)
        return await self._base.get(key, prototype, byte_range=byte_range)

    async def exists(self, key: str) -> bool:
        prefix, _, subkey = key.partition("/")
        if subkey:
            try:
                store = self._stores[prefix]
            except KeyError:
                pass
            else:
                return bool(await store.exists(subkey))
        # also return True for bare prefix (it's a "directory")
        if not subkey and prefix in self._stores:
            return True
        return bool(await self._base.exists(key))

    async def list(self) -> AsyncIterator[str]:
        for prefix, store in self._stores.items():
            async for key in store.list():
                yield f"{prefix}/{key}"
        async for key in self._base.list():
            yield key

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        if prefix:
            store_prefix = prefix.rstrip("/")
            if store_prefix in self._stores:
                store = self._stores[store_prefix]
                async for key in store.list():
                    yield f"{store_prefix}/{key}"
                return
            # check if prefix is a sub-path within a child store
            top, _, rest = store_prefix.partition("/")
            if top in self._stores:
                store = self._stores[top]
                async for key in store.list_dir(rest):
                    yield f"{top}/{key}"
                return
        # fall back to base store
        async for key in self._base.list_dir(prefix):
            yield key
        # also list child store prefixes as "directories"
        if not prefix:
            for p in self._stores:
                yield p

    def __eq__(self, value: object) -> bool:
        return (
            isinstance(value, _CompositedStore)
            and self._stores == value._stores
            and self._base == value._base
        )


def _get_series_zarr(
    obj: TiffFile | ReferenceFileSystem,
    series_idx: int,
    *,
    num_decode_threads: int | None = None,
) -> Store:
    """return a zarr store from the object"""
    zstore: Store
    if isinstance(obj, TiffFile):
        zstore = _TiffStore(obj.series[series_idx], maxworkers=num_decode_threads)
    elif isinstance(obj, VirtualFile):
        zstore = _CompositedStore(
            {
                str(lvl): level.open_level(threaded=num_decode_threads != 1)
                for lvl, level in enumerate(obj.series[series_idx].levels)
            }
        )
    elif isinstance(obj, NotTiffFile):
        zstore = obj.series[series_idx].aszarr()
    elif isinstance(obj, ReferenceFileSystem):
        zstore = FsspecStore(fs=obj, path=f"s{series_idx}", read_only=True)
    else:
        raise NotImplementedError(f"{type(obj).__name__} unsupported")
    return zstore


def _is_single_array_store(store: Store) -> bool:
    """check if the store represents a single zarr array (not a group)"""
    buf = _store_get_sync(store, "zarr.json")
    if buf is None:
        return False
    try:
        meta = json.loads(buf.to_bytes().decode())
    except (ValueError, UnicodeDecodeError):
        return False
    return bool(meta.get("node_type") == "array")


def get_zarr_store(
    properties: Mapping[str, Any],
    tf: TiffFile | ReferenceFileSystem | None,
    *,
    num_decode_threads: int | None = None,
) -> Store:
    """return a zarr store

    Parameters
    ----------
    properties:
        the TiffSlide().properties mapping
    tf:
        the corresponding TiffFile instance
    num_decode_threads:
        number of threads used for decoding (default num_cpu / 2)

    Returns
    -------
    store:
        a zarr v3 Store of the tiff
    """
    if tf is None:
        raise NotImplementedError("support in future versions")

    # levels that are created from the stored levels
    scaled_levels = properties.get("tiffslide.series-scaled-levels")
    if scaled_levels and isinstance(tf, TiffFile):
        series = tf.series[properties["tiffslide.series-index"]]
        return _CompositedStore(
            {
                str(lvl): (
                    _TiffStore(series, level=idx, maxworkers=num_decode_threads)
                    if scale == 1
                    else open_scaled_level(
                        series, idx, scale, threaded=num_decode_threads != 1
                    )
                )
                for lvl, (idx, scale) in enumerate(scaled_levels)
            }
        )

    # overlapping tiles of ventana files
    if properties.get("tiffslide.series-stitched") and isinstance(tf, TiffFile):
        levels = open_bif_levels(tf, threaded=num_decode_threads != 1)
        return _CompositedStore({str(lvl): s for lvl, s in enumerate(levels)})

    # the tiff might contain multiple series that require composition
    composition: SeriesCompositionInfo | None = properties.get(
        "tiffslide.series-composition"
    )
    store: Store
    if composition:
        prefixed_stores: dict[str, Store] = {}
        for series_idx in composition["located_series"].keys():
            _store = _get_series_zarr(
                tf, series_idx, num_decode_threads=num_decode_threads
            )
            # encapsulate store as group if tifffile returns a zarr array
            if _is_single_array_store(_store):
                _store = _CompositedStore({"0": _store})
            prefixed_stores[str(series_idx)] = _store

        store = _CompositedStore(prefixed_stores, zattrs=composition)

    else:
        series_idx = properties.get("tiffslide.series-index", 0)
        _store = _get_series_zarr(tf, series_idx, num_decode_threads=num_decode_threads)

        # encapsulate store as group if tifffile returns a zarr array
        if _is_single_array_store(_store):
            store = _CompositedStore({"0": _store})
        else:
            store = _store

    return store


def get_zarr_selection(
    grp: zarr.Group,
    level: int,
    selection: Slice3D,
) -> NDArray[np.int_]:
    """retrieve the selection of the zarr Group"""
    composition: SeriesCompositionInfo | None = grp.attrs.get("tiffslide.series-composition")  # type: ignore[assignment]

    if composition is None:
        # no composition required, simply retrieve the array
        return grp[str(level)][selection]  # type: ignore[no-any-return,return-value,index]

    else:
        # we need to composite the array
        # todo: getting these overlaps should be done via an RTree...
        overlaps = {}
        dtype = None
        fill_value = None
        level_shape = composition["level_shapes"][level]
        located_series = composition["located_series"]

        for series_idx, level_offsets in located_series.items():
            arr: zarr.Array[Any] = grp[f"{series_idx}/{level}"]  # type: ignore[assignment]
            offset = level_offsets[level]

            if dtype is None:
                dtype = arr.dtype
            if fill_value is None:
                fill_value = arr.fill_value

            overlap = get_overlap(selection, level_shape, offset, arr.shape)  # type: ignore[arg-type]
            if overlap is None:
                continue

            # todo: could take a shortcut here...
            # target, source = overlap
            # if target == item:  # < this check is incorrect [:, :] != [0:10, 0:10]
            #     return arr[source]

            overlaps[series_idx] = overlap

        shape = tuple(
            len(range(*_as_slice(slc).indices(size)))
            for size, slc in zip(level_shape, selection)
        )
        # todo: optimize! In the most common case this should be filled entirely
        out = np.full(shape, fill_value=fill_value, dtype=dtype)

        for series_idx, (target, source) in overlaps.items():
            arr = grp[f"{series_idx}/{level}"]  # type: ignore[assignment,index]
            out[target] = arr[source]

    return out


def _unwrap_to_zarrtiffstore(store: Store, level: int) -> tuple[ZarrTiffStore, int]:
    """return the underlying ZarrTiffStore and the level in this store"""
    if isinstance(store, ZarrTiffStore):
        return store, level

    if isinstance(store, _CompositedStore):
        inner: Store | None
        if {"0"} == set(store._stores):
            inner = store._stores["0"]
        else:
            inner = store._stores.get(str(level))
            level = 0
        if isinstance(inner, ZarrTiffStore) and not inner.is_multiscales:
            return inner, level

    raise NotImplementedError(f"store type: {type(store).__name__!r}")


def get_zarr_chunk_sizes(
    grp: zarr.Group,
    *,
    level: int = 0,
    sum_axis: int | None = None,
) -> NDArray[np.int64]:
    """return an array of the raw chunk byte sizes

    EXPERIMENTAL --- do not rely on this

    """
    store = grp.store
    tiff_store, level = _unwrap_to_zarrtiffstore(store, level)

    # determine the level prefix and read metadata via zarr v3 zarr.json keys
    if tiff_store.is_multiscales:
        levelstr = f"{level}/"
        zarray_key = f"{level}/zarr.json"
    else:
        if level != 0:
            raise ValueError(f"no matching level: {level}")
        levelstr = ""
        zarray_key = "zarr.json"

    buf = _store_get_sync(tiff_store, zarray_key)
    if buf is None:
        raise ValueError(f"no matching level: {level}")

    meta = json.loads(buf.to_bytes().decode())
    shape = meta["shape"]
    chunks = meta["chunk_grid"]["configuration"]["chunk_shape"]

    assert len(shape) == len(chunks)
    if len(shape) not in (2, 3):
        raise NotImplementedError("chunk dimensions not in (2, 3)")

    chunked = tuple(i // j + (1 if i % j else 0) for i, j in zip(shape, chunks))

    # fixme:
    #  relies on private functionality of ZarrTiffStore, might break at any time
    try:
        # noinspection PyProtectedMember
        parse_key = tiff_store._parse_key
    except AttributeError:
        raise RuntimeError("probably not supported with your tifffile version")

    chunk_sizes: NDArray[np.int64] = np.full(chunked, dtype=np.int64, fill_value=-1)

    for indices in np.ndindex(*chunked):
        chunkindex = ".".join(str(index) for index in indices)
        key = levelstr + chunkindex
        keyframe, page, _, offset, bytecount = parse_key(key)
        if page and offset is None:
            bytecount = keyframe.nbytes
        if offset and bytecount:
            chunk_sizes[indices] = bytecount

    if chunk_sizes.ndim not in (2, 3):
        raise NotImplementedError("chunk dimensions not in (2, 3)")

    if sum_axis is None:
        return chunk_sizes  # type: ignore
    else:
        return chunk_sizes.sum(axis=sum_axis)  # type: ignore


# --- helper functions ------------------------------------------------


def _as_slice(item: Any) -> slice:
    return slice(None) if item is ... else item  # type: ignore[no-any-return]


def get_overlap(
    selection: Slice3D,
    cshape: tuple[int, ...],
    offset: tuple[int, ...],
    ashape: tuple[int, ...],
) -> tuple[tuple[slice, ...], tuple[slice, ...]] | None:
    """return correct slices for overlapping arrays

    CompositedArray
    +------------------------+
    | x------------x         |
    | | Slice o----|---o     |
    | |       |    |   |     |
    | x------------x   |     |
    |         | Array  |     |
    |         o--------o     |
    +------------------------+

    Notes
    -----
    if selection is a slice out of the CompositedArray with shape=cshape,
    this function returns either None, if the slice and the Array share
    no overlap, or two slices (target and source), so that:

    `new_arr[target] = array[source]`

    can be used to assign the overlap correctly to the output array.

    """
    target = []
    source = []
    for slc, size, start, length in zip(selection, cshape, offset, ashape):
        x0, x1, _ = _as_slice(slc).indices(size)
        ix0 = max(x0, start)
        ix1 = min(x1, start + length)
        if ix0 >= ix1:
            return None
        target.append(slice(ix0 - x0, ix1 - x0, 1))
        source.append(slice(ix0 - start, ix1 - start, 1))
    return tuple(target), tuple(source)


def verify_located_arrays(
    shape: Size3D, located_arrays: dict[Point3D, zarr.Array[Any]]
) -> tuple[DTypeLike, Any]:
    """verify located arrays

    ensures that dtypes and fill_values agree and that
    arrays are within the composited boundaries.
    """
    dt_fv = set()
    for loc, arr in located_arrays.items():
        dt_fv.add((arr.dtype, arr.fill_value))

        x0, x1, x2 = loc
        d0, d1, d2 = arr.shape
        out_of_bounds = (
            (x0 + d0 < 0 or x0 >= shape[0])
            or (x1 + d1 < 0 or x1 >= shape[1])
            or (x2 + d2 < 0 or x2 >= shape[2])
        )
        if out_of_bounds:
            raise ValueError(f"array at location {loc!r} is out of bounds")

    if not len(dt_fv) == 1:
        raise ValueError(
            f"arrays don't share the same dtype and fill_value, got: {dt_fv!r}"
        )
    ((dtype, fill_value),) = dt_fv
    return dtype, fill_value


def get_zarr_depth_and_dtype(grp: zarr.Group, axes: str) -> tuple[int, DTypeLike]:
    """return the image depth from the zarr group"""
    if "tiffslide.series-composition" in grp.attrs:
        srs = next(iter(grp.attrs["tiffslide.series-composition"]["located_series"]))  # type: ignore[index,call-overload,arg-type]
        key = f"{srs}/0"
    else:
        key = "0"  # -> level

    zarray: zarr.Array[Any] = grp[key]  # type: ignore[assignment]

    if axes == "YXS":
        depth = zarray.shape[2]
    elif axes == "CYX":
        depth = zarray.shape[0]
    elif axes == "YX":
        depth = 1
    else:
        raise NotImplementedError(f"axes={axes!r}")

    return depth, zarray.dtype
