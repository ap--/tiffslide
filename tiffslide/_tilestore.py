"""tiffslide._tilestore

read-only zarr stores for images that tifffile can't provide as a zarr store

"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import Optional

import numpy as np
from zarr.abc.store import OffsetByteRequest
from zarr.abc.store import RangeByteRequest
from zarr.abc.store import Store
from zarr.abc.store import SuffixByteRequest
from zarr.core.buffer import Buffer
from zarr.core.buffer import BufferPrototype

if TYPE_CHECKING:
    import builtins

    from numpy.typing import DTypeLike
    from numpy.typing import NDArray
    from zarr.abc.store import ByteRequest

__all__ = [
    "Mosaic",
    "ReadOnlyError",
    "ReadOnlyStore",
    "TileCache",
    "TileStore",
    "slice_buffer",
]

ReadChunk = Callable[[int, int], Optional["NDArray[Any]"]]


def slice_buffer(buffer: Buffer, byte_range: ByteRequest | None) -> Buffer:
    """return the part of the buffer requested by byte_range"""
    if byte_range is None:
        return buffer
    elif isinstance(byte_range, RangeByteRequest):
        return buffer[byte_range.start : byte_range.end]
    elif isinstance(byte_range, OffsetByteRequest):
        return buffer[byte_range.offset :]
    elif isinstance(byte_range, SuffixByteRequest):
        return buffer[max(0, len(buffer) - byte_range.suffix) :]
    else:
        raise ValueError(f"unexpected byte_range: {byte_range!r}")


class ReadOnlyError(Exception):
    """raised when write operations are attempted on a read-only store"""


class ReadOnlyStore(Store):
    """base class for read-only stores"""

    async def set(self, key: str, value: Buffer) -> None:
        raise ReadOnlyError()

    async def set_partial_values(
        self,
        key_start_values: Iterable[tuple[str, int, bytes | bytearray | memoryview]],
    ) -> None:
        raise ReadOnlyError()

    async def delete(self, key: str) -> None:
        raise ReadOnlyError()

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        async for key in self.list():
            if key.startswith(prefix):
                yield key

    @property
    def supports_writes(self) -> bool:
        return False

    @property
    def supports_deletes(self) -> bool:
        return False

    @property
    def supports_partial_writes(self) -> Literal[False]:
        return False

    @property
    def supports_listing(self) -> bool:
        return True

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> builtins.list[Buffer | None]:
        return [
            await self.get(key, prototype, byte_range=byte_range)
            for key, byte_range in key_ranges
        ]


class TileStore(ReadOnlyStore):
    """zarr array whose chunks are created on demand

    Parameters
    ----------
    shape:
        height, width, samples of the image
    chunks:
        height, width of the chunks. Chunks contain all samples.
    dtype:
        dtype of the image
    read_chunk:
        called with the row and column of a chunk. Returns an array, which can be
        smaller than the chunk, or None if the chunk is empty. It's called from
        multiple threads.
    fill_value:
        value of empty pixels
    threaded:
        if False, don't use threads to read chunks
    """

    def __init__(
        self,
        *,
        shape: tuple[int, int, int],
        chunks: tuple[int, int],
        dtype: DTypeLike,
        read_chunk: ReadChunk,
        fill_value: int = 0,
        threaded: bool = True,
    ) -> None:
        super().__init__(read_only=True)
        self._shape = shape
        self._chunks = (*chunks, shape[2])
        self._dtype = np.dtype(dtype)
        self._read_chunk = read_chunk
        self._fill_value = fill_value
        self._threaded = threaded
        self._grid = tuple(-(-s // c) for s, c in zip(shape, self._chunks))
        endian = "big" if self._dtype.byteorder == ">" else "little"
        self._metadata = json.dumps(
            {
                "zarr_format": 3,
                "node_type": "array",
                "shape": self._shape,
                "data_type": self._dtype.name,
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": self._chunks},
                },
                "chunk_key_encoding": {
                    "name": "default",
                    "configuration": {"separator": "/"},
                },
                "fill_value": fill_value,
                "codecs": [{"name": "bytes", "configuration": {"endian": endian}}],
                "attributes": {},
            }
        ).encode()

    def _parse_key(self, key: str) -> tuple[int, int] | None:
        """return row and column of a chunk"""
        prefix, *index = key.split("/")
        if prefix != "c" or len(index) != 3 or not all(map(str.isdecimal, index)):
            return None
        row, col, sample = map(int, index)
        if sample != 0 or row >= self._grid[0] or col >= self._grid[1]:
            return None
        return row, col

    def _get_chunk(self, row: int, col: int) -> NDArray[Any] | None:
        arr = self._read_chunk(row, col)
        if arr is None:
            return None
        if arr.shape != self._chunks:
            chunk = np.full(self._chunks, self._fill_value, dtype=self._dtype)
            height, width, _ = self._chunks
            arr = arr[:height, :width]
            chunk[: arr.shape[0], : arr.shape[1]] = arr
            arr = chunk
        return np.ascontiguousarray(arr)

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        if key == "zarr.json":
            buffer = prototype.buffer.from_bytes(self._metadata)
            return slice_buffer(buffer, byte_range)
        index = self._parse_key(key)
        if index is None:
            return None
        if self._threaded:
            arr = await asyncio.to_thread(self._get_chunk, *index)
        else:
            arr = self._get_chunk(*index)
        if arr is None:
            return None
        buffer = prototype.buffer.from_array_like(arr.reshape(-1).view("B"))
        return slice_buffer(buffer, byte_range)

    async def exists(self, key: str) -> bool:
        return key == "zarr.json" or self._parse_key(key) is not None

    async def list(self) -> AsyncIterator[str]:
        yield "zarr.json"
        for row, col in np.ndindex(*self._grid[:2]):
            yield f"c/{row}/{col}/0"

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        parts = prefix.strip("/").split("/") if prefix.strip("/") else []
        if not parts:
            yield "zarr.json"
            yield "c"
        elif parts[0] == "c" and len(parts) <= 3:
            for idx in range(self._grid[len(parts) - 1]):
                yield str(idx)

    def __eq__(self, value: object) -> bool:
        return (
            isinstance(value, TileStore)
            and self._metadata == value._metadata
            and self._read_chunk == value._read_chunk
        )


class TileCache:
    """cache for decoded tiles that can be shared between threads

    Tiles that are requested by multiple threads at the same time are only decoded
    once.
    """

    def __init__(self, max_bytes: int = 64 * 2**20) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._lock = threading.Lock()
        self._tiles: OrderedDict[Hashable, Future[NDArray[Any] | None]] = OrderedDict()

    def get(
        self, key: Hashable, read: Callable[[], NDArray[Any] | None]
    ) -> NDArray[Any] | None:
        with self._lock:
            future = self._tiles.get(key)
            if future is not None:
                self._tiles.move_to_end(key)
            else:
                pending = self._tiles[key] = Future()
        if future is not None:
            return future.result()

        try:
            tile = read()
        except BaseException as err:
            with self._lock:
                self._tiles.pop(key, None)
            pending.set_exception(err)
            raise
        pending.set_result(tile)

        with self._lock:
            self._bytes += 0 if tile is None else tile.nbytes
            # keep the tile that has just been read, even if it's too large
            for old_key in list(self._tiles)[:-1]:
                if self._bytes <= self._max_bytes:
                    break
                old = self._tiles[old_key]
                if old.done():
                    del self._tiles[old_key]
                    old_tile = old.result()
                    self._bytes -= 0 if old_tile is None else old_tile.nbytes
        return tile


@dataclass
class Mosaic:
    """an image that's composed of tiles at arbitrary positions

    Tiles are parts of (larger) source images. All attributes are 1D arrays with
    one item per tile. Tiles are painted in order, so the last one is on top.
    """

    x: NDArray[np.int64]
    y: NDArray[np.int64]
    source: NDArray[np.int64]  # identifies the source image
    source_x: NDArray[np.int64]
    source_y: NDArray[np.int64]
    width: int  # of all tiles
    height: int

    def _chunk_index(
        self, shape: tuple[int, ...], chunks: tuple[int, int]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """return sorted chunk ids and the corresponding tile indices"""
        columns = -(-shape[1] // chunks[1])
        x0, y0 = np.maximum(self.x, 0), np.maximum(self.y, 0)
        x1 = np.minimum(self.x + self.width, shape[1])
        y1 = np.minimum(self.y + self.height, shape[0])
        visible = (x0 < x1) & (y0 < y1)
        first_row, last_row = y0 // chunks[0], (y1 - 1) // chunks[0]
        first_column, last_column = x0 // chunks[1], (x1 - 1) // chunks[1]

        ids = [np.empty(0, dtype=np.int64)]
        tiles = [np.empty(0, dtype=np.int64)]
        for i in range(self.height // chunks[0] + 2):
            for j in range(self.width // chunks[1] + 2):
                row, column = first_row + i, first_column + j
                mask = visible & (row <= last_row) & (column <= last_column)
                (selected,) = np.nonzero(mask)
                ids.append(row[selected] * columns + column[selected])
                tiles.append(selected)
        all_ids, all_tiles = np.concatenate(ids), np.concatenate(tiles)
        order = np.lexsort((all_tiles, all_ids))
        return all_ids[order], all_tiles[order]

    def open(
        self,
        read_source: Callable[[int], NDArray[Any] | None],
        *,
        shape: tuple[int, int, int],
        chunks: tuple[int, int] = (512, 512),
        dtype: DTypeLike = np.uint8,
        fill_value: int | tuple[int, ...] = 0,
        threaded: bool = True,
    ) -> TileStore:
        """return a zarr store for the image

        Parameters
        ----------
        fill_value:
            value or color of pixels that aren't covered by tiles
        read_source:
            returns the decoded source image. This should be cached, since multiple
            tiles and chunks use the same source image.
        """
        ids, tiles = self._chunk_index(shape, chunks)
        columns = -(-shape[1] // chunks[1])
        fill_color = np.broadcast_to(fill_value, shape[2:])
        # zarr only supports a single value for missing chunks
        has_scalar_fill_value = bool((fill_color == fill_color[0]).all())

        def read_chunk(row: int, column: int) -> NDArray[Any] | None:
            chunk_id = row * columns + column
            start, stop = np.searchsorted(ids, [chunk_id, chunk_id + 1])
            if start == stop and has_scalar_fill_value:
                return None
            chunk = np.empty((*chunks, shape[2]), dtype=dtype)
            chunk[:] = fill_color
            y, x = row * chunks[0], column * chunks[1]
            for tile in tiles[start:stop]:
                source = read_source(int(self.source[tile]))
                if source is None:
                    continue
                # position of the tile in the chunk
                tx, ty = int(self.x[tile]) - x, int(self.y[tile]) - y
                sx, sy = int(self.source_x[tile]), int(self.source_y[tile])
                x0, y0 = max(tx, 0), max(ty, 0)
                x1 = min(tx + min(self.width, source.shape[1] - sx), chunks[1])
                y1 = min(ty + min(self.height, source.shape[0] - sy), chunks[0])
                if x0 < x1 and y0 < y1:
                    dx, dy = sx - tx, sy - ty
                    chunk[y0:y1, x0:x1] = source[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            return chunk

        return TileStore(
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            read_chunk=read_chunk,
            fill_value=int(fill_color[0]),
            threaded=threaded,
        )
