"""tiffslide._ndpi

additional levels for Hamamatsu NDPI files

NDPI files usually only store every fourth level. openslide provides the levels in
between, since jpeg tiles can be decoded at a lower resolution. That's faster than
downscaling the next higher resolution, and doesn't require decoding all of it.

"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from imagecodecs import jpeg_decode
from tifffile import COMPRESSION
from tifffile import PHOTOMETRIC
from tifffile import TiffPage
from tifffile import TiffPageSeries

from tiffslide._tilestore import TileStore

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "get_ndpi_levels",
    "get_scaled_level_size",
    "open_restart_tiles",
    "open_scaled_level",
]

MIN_CHUNK_SIZE = 128


def get_scaled_level_size(page: TiffPage, scale: int) -> tuple[int, int, int, int]:
    """return width, height, tile-width and tile-height of a level"""
    tile_height, tile_width = page.chunks[:2]
    return (
        page.imagewidth // scale,
        page.imagelength // scale,
        tile_width // scale,
        tile_height // scale,
    )


def get_ndpi_levels(series: TiffPageSeries) -> list[tuple[int, int]]:
    """return the index of the stored level and its scale for all levels

    These are the same levels as in openslide.
    """
    levels: dict[int, tuple[int, int]] = {}
    for idx, level in enumerate(series.levels):
        page: Any = level[0]
        levels[page.imagewidth] = idx, 1
        if (
            page.compression != COMPRESSION.JPEG
            or page.photometric != PHOTOMETRIC.YCBCR
        ):
            continue
        tile_height, tile_width = page.chunks[:2]
        for scale in (2, 4, 8):
            if tile_width % scale == 0 and tile_height % scale == 0:
                levels[page.imagewidth // scale] = idx, scale
    # levels with the same width are replaced by the ones from lower resolutions
    return [levels[width] for width in sorted(levels, reverse=True)]


def open_scaled_level(
    series: TiffPageSeries, level: int, scale: int, *, threaded: bool = True
) -> TileStore:
    """return a zarr store for a level that's not stored in the file"""
    page: Any = series.levels[level][0]
    filehandle = page.parent.filehandle
    filehandle.set_lock(True)
    width, height, tile_width, tile_height = get_scaled_level_size(page, scale)
    columns = -(-page.imagewidth // page.chunks[1])
    rows = -(-page.imagelength // page.chunks[0])

    def read_row(row: int, first: int, last: int) -> list[bytes]:
        """return the encoded tiles, which are adjacent in the file"""
        offsets = page.dataoffsets[row * columns + first : row * columns + last]
        sizes = page.databytecounts[row * columns + first : row * columns + last]
        with filehandle.lock:
            filehandle.seek(offsets[0])
            data = filehandle.read(offsets[-1] + sizes[-1] - offsets[0])
        return [data[o - offsets[0] :][:size] for o, size in zip(offsets, sizes)]

    def read_tiles(
        tile_rows: range, tile_columns: range
    ) -> Iterator[tuple[int, int, NDArray[np.uint8]]]:
        for row in tile_rows:
            data = read_row(row, tile_columns.start, tile_columns.stop)
            for column, tile in zip(tile_columns, data):
                if tile:
                    yield row, column, jpeg_decode(
                        tile,
                        tables=page.jpegtables,
                        header=page.jpegheader,
                        scale=scale,
                    )

    return open_restart_tiles(
        read_tiles,
        shape=(height, width, 3),
        tile_size=(tile_width, tile_height),
        grid_size=(columns, rows),
        fill_value=page.nodata,
        threaded=threaded,
    )


def open_restart_tiles(
    read_tiles: Callable[[range, range], Iterable[tuple[int, int, NDArray[np.uint8]]]],
    *,
    shape: tuple[int, int, int],
    tile_size: tuple[int, int],
    grid_size: tuple[int, int],
    fill_value: int = 0,
    threaded: bool = True,
) -> TileStore:
    """return a zarr store for an image with very small tiles

    Tiles between the restart markers of a jpeg image are only a few pixels high, so
    they're combined to larger chunks.

    Parameters
    ----------
    read_tiles:
        returns the row, column and data of the tiles in a range of rows and columns
    tile_size:
        width and height
    grid_size:
        number of columns and rows
    """
    tile_width, tile_height = tile_size
    columns, rows = grid_size
    chunk_columns = max(1, MIN_CHUNK_SIZE // tile_width)
    chunk_rows = max(1, MIN_CHUNK_SIZE // tile_height)
    chunks = tile_height * chunk_rows, tile_width * chunk_columns

    def read_chunk(chunk_row: int, chunk_column: int) -> NDArray[Any]:
        chunk = np.full((*chunks, 3), fill_value, dtype=np.uint8)
        tile_rows = range(chunk_row * chunk_rows, rows)[:chunk_rows]
        tile_columns = range(chunk_column * chunk_columns, columns)[:chunk_columns]
        for row, column, tile in read_tiles(tile_rows, tile_columns):
            y = (row - tile_rows.start) * tile_height
            x = (column - tile_columns.start) * tile_width
            chunk[y : y + tile_height, x : x + tile_width] = tile
        return chunk

    return TileStore(
        shape=shape,
        chunks=chunks,
        dtype=np.uint8,
        read_chunk=read_chunk,
        fill_value=fill_value,
        threaded=threaded,
    )
