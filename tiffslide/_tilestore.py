"""tiffslide._tilestore

read-only zarr stores for images that tifffile can't provide as a zarr store

"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Iterable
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
    "ReadOnlyError",
    "ReadOnlyStore",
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
