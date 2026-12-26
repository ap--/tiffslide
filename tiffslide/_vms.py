"""tiffslide._vms

read Hamamatsu VMS slides

The `.vms` file is a key file that refers to a grid of jpeg images, which together are
the highest resolution, and a single jpeg image of the whole slide at a low resolution
(the map file). Images can't be decoded partially, unless they are split at their
restart markers into tiles. Tiles are usually wide, but only a few pixels high.

"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from functools import partial
from itertools import accumulate
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from fsspec import AbstractFileSystem
from imagecodecs import jpeg_decode

from tiffslide._ndpi import open_restart_tiles
from tiffslide._tilestore import TileCache
from tiffslide._tilestore import TileStore
from tiffslide._virtual import EncodedImageSeries
from tiffslide._virtual import KeyFile
from tiffslide._virtual import VirtualFile
from tiffslide._virtual import VirtualSeries
from tiffslide._virtual import decode_rgb

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "VmsFile",
]

GROUP = "Virtual Microscope Specimen"
SCALES = (1, 2, 4, 8)
READ_SIZE = 16 * 2**20
# the optimisation file has a 64-bit offset every 40 bytes
OPTIMISATION_DTYPE = np.dtype(
    {"names": ["offset"], "formats": ["<i8"], "offsets": [0], "itemsize": 40}
)


@dataclass
class JpegHeader:
    """information from the header of a jpeg image"""

    width: int
    height: int
    tile_width: int
    tile_height: int
    comment: str | None
    data: bytes  # header for a single tile

    @classmethod
    def from_bytes(cls, data: bytes) -> JpegHeader:
        """parse the header

        Raises an IndexError or struct.error if the header is longer than data
        """
        if data[:2] != b"\xff\xd8":
            raise ValueError("not a jpeg file")
        size: tuple[int, int] | None = None
        mcu_size = 8, 8
        size_position = restart_interval = 0
        comment = None

        position = 2
        while True:
            if data[position] != 0xFF:
                raise ValueError("invalid marker in jpeg header")
            marker = data[position + 1]
            if marker == 0xFF:  # fill byte
                position += 1
                continue
            (length,) = struct.unpack_from(">H", data, position + 2)
            start, position = position + 4, position + 2 + length
            if marker in (0xC0, 0xC1):
                height, width, components = struct.unpack_from(">HHB", data, start + 1)
                if components != 3:
                    raise ValueError("only jpeg images with 3 components are supported")
                size, size_position = (width, height), start + 1
                sampling = data[start + 7 : start + 6 + 3 * components : 3]
                mcu_size = (
                    8 * max(value >> 4 for value in sampling),
                    8 * max(value & 0xF for value in sampling),
                )
            elif marker in (0xC2, 0xC3, *range(0xC5, 0xC8), *range(0xC9, 0xD0)):
                raise ValueError("unsupported type of jpeg image")
            elif marker == 0xDD:
                (restart_interval,) = struct.unpack_from(">H", data, start)
            elif marker == 0xFE and comment is None:
                comment = data[start:position].split(b"\0")[0].decode("latin1")
            elif marker == 0xDA:
                break
        if len(data) < position:
            raise IndexError("incomplete jpeg header")

        if size is None or not restart_interval:
            raise ValueError("only jpeg images with restart markers are supported")
        if -(-size[0] // mcu_size[0]) % restart_interval:
            raise ValueError("rows of jpeg image don't start with a restart marker")
        tile_width, tile_height = mcu_size[0] * restart_interval, mcu_size[1]
        header = bytearray(data[:position])
        struct.pack_into(">HH", header, size_position, tile_height, tile_width)
        return cls(*size, tile_width, tile_height, comment, bytes(header))


class RestartTiles:
    """a jpeg image that's split into tiles at its restart markers

    Parameters
    ----------
    row_offsets:
        presumed offsets of the first tile of each row. The array can be shorter than
        the number of rows.
    """

    def __init__(
        self, file: VirtualFile, path: str, row_offsets: NDArray[np.int64] | None = None
    ) -> None:
        self._file = file
        self._path = path
        self._row_offsets = row_offsets
        self._cache = TileCache()
        self.header = self._read_header()
        self.columns = -(-self.header.width // self.header.tile_width)
        self.rows = -(-self.header.height // self.header.tile_height)

    def _read_header(self) -> JpegHeader:
        file_size = self._file.fs.size(self._path)
        size = 2**12
        while True:
            size = min(size, file_size)
            try:
                return JpegHeader.from_bytes(self._file.read(self._path, 0, size))
            except (IndexError, struct.error):
                if size == file_size:
                    raise ValueError(f"incomplete jpeg file: {self._path!r}") from None
            size *= 8

    @cached_property
    def _file_size(self) -> int:
        return int(self._file.fs.size(self._path))

    def _find_tiles(self, start: int, stop: int) -> NDArray[np.int64]:
        """return the offsets of all tiles in a part of the file"""
        offsets = [np.array([start])]
        for position in range(start, stop, READ_SIZE):
            # include the next byte, since markers have two bytes
            size = min(READ_SIZE + 1, stop - position)
            data = np.frombuffer(self._file.read(self._path, position, size), np.uint8)
            is_marker = (data[:-1] == 0xFF) & (data[1:] >= 0xD0) & (data[1:] <= 0xD7)
            offsets.append(np.flatnonzero(is_marker) + position + 2)
        return np.concatenate(offsets)

    def _read_all_offsets(self) -> NDArray[np.int64]:
        """return the offsets of all tiles and the end of the last one"""
        offsets = self._find_tiles(len(self.header.data), self._file_size)
        if len(offsets) < self.rows * self.columns:
            raise ValueError(f"missing restart markers in {self._path!r}")
        return np.append(offsets[: self.rows * self.columns], self._file_size)

    def _read_row_offsets(self, row: int) -> NDArray[np.int64] | None:
        """return the offsets of the tiles of a row if its position is known"""
        header_size = len(self.header.data)
        if self._row_offsets is None or row + 1 >= len(self._row_offsets):
            return None
        start = int(self._row_offsets[row]) if row else header_size
        stop = int(self._row_offsets[row + 1])
        if not header_size <= start < stop <= self._file_size:
            return None

        # verify that the row is enclosed by the expected markers
        first = row * self.columns
        for tile, offset in ((first, start), (first + self.columns, stop)):
            if tile:
                marker = bytes([0xFF, 0xD0 + (tile - 1) % 8])
                if self._file.read(self._path, offset - 2, 2) != marker:
                    return None
        offsets = self._find_tiles(start, stop)
        return offsets if len(offsets) == self.columns + 1 else None

    def _get_row_offsets(self, row: int) -> NDArray[np.int64]:
        """return the offsets of the tiles of a row and the end of the last one"""
        offsets = self._cache.get(("row", row), lambda: self._read_row_offsets(row))
        if offsets is None:
            offsets = self._cache.get("all", self._read_all_offsets)
            assert offsets is not None
            offsets = offsets[row * self.columns :][: self.columns + 1]
        return offsets

    def read_tiles(
        self, rows: range, columns: range, scale: int
    ) -> Iterator[tuple[int, int, NDArray[np.uint8]]]:
        """return decoded tiles with their row and column"""
        # the tiles of a row are adjacent in the file
        offsets = [
            self._get_row_offsets(row)[columns.start : columns.stop + 1].tolist()
            for row in rows
        ]
        row_data = self._file.fs.cat_ranges(
            [self._path] * len(rows),
            [row_offsets[0] for row_offsets in offsets],
            [row_offsets[-1] for row_offsets in offsets],
            on_error="raise",
        )
        for row, row_offsets, data in zip(rows, offsets, row_data):
            for i, column in enumerate(columns):
                start, stop = (
                    offset - row_offsets[0] for offset in row_offsets[i:][:2]
                )
                tile = jpeg_decode(
                    data[start:stop], header=self.header.data, scale=scale
                )
                yield row, column, tile


class VmsFile(VirtualFile):
    """a Hamamatsu VMS slide"""

    vendor = "hamamatsu"

    def __init__(self, fs: AbstractFileSystem, path: str) -> None:
        super().__init__(fs, path)
        self._directory = path[: -len(self.filename)]
        self._key_data = self.read(path)
        keys = self._keys = KeyFile(self._key_data, self.filename)

        columns = keys.integer(GROUP, "NoJpegColumns", minimum=1)
        rows = keys.integer(GROUP, "NoJpegRows", minimum=1)
        paths = self._get_image_paths(rows, columns)
        row_offsets = self._read_optimisation_file()
        images: list[list[RestartTiles]] = []
        for row_paths in paths:
            images.append([])
            for image_path in row_paths:
                image = RestartTiles(self, image_path, row_offsets)
                images[-1].append(image)
                if row_offsets is not None:
                    row_offsets = row_offsets[image.rows :]
        self._images = images
        self._map_path = self._directory + keys.value(GROUP, "MapFile")

        levels = {}
        for grid in (images, [[RestartTiles(self, self._map_path)]]):
            for level in _get_levels(grid):
                # levels with the same width are replaced by the ones of the map
                levels[level.shape[1]] = level
        baseline, *others = [levels[width] for width in sorted(levels, reverse=True)]
        baseline.levels.extend(others)
        self.series = [baseline]

        macro = keys[GROUP].get("MacroImage")
        if macro:
            self.series.append(
                EncodedImageSeries("Macro", partial(self._read_image, macro))
            )

    @classmethod
    def detect(cls, fs: AbstractFileSystem, path: str) -> bool:
        return path.lower().endswith(".vms")

    def get_properties(self) -> dict[str, Any]:
        keys = self._keys[GROUP]
        md: dict[str, Any] = {f"hamamatsu.{key}": val for key, val in keys.items()}
        height, width, _ = self.series[0].shape
        for name, key, size in (
            ("tiffslide.mpp-x", "PhysicalWidth", width),
            ("tiffslide.mpp-y", "PhysicalHeight", height),
        ):
            nanometers = int(keys.get(key) or 0)
            if nanometers > 0:
                md[name] = nanometers / (1000 * size)
        if keys.get("SourceLens"):
            md["tiffslide.objective-power"] = float(keys["SourceLens"])
        comment = self._images[0][0].header.comment
        if comment is not None:
            md["tiffslide.comment"] = comment
        md["tiffslide.quickhash-1"] = self._quickhash
        return md

    @cached_property
    def _quickhash(self) -> str:
        """hash of the key file and the image with the lowest resolution"""
        return hashlib.sha256(self._key_data + self.read(self._map_path)).hexdigest()

    def _get_image_paths(self, rows: int, columns: int) -> list[list[str]]:
        """return the paths of the images of the highest resolution

        Their keys are ImageFile, ImageFile(z), ImageFile(x,y) or ImageFile(z,x,y)
        """
        paths: dict[tuple[int, int], str] = {}
        for key, value in self._keys[GROUP].items():
            if not key.startswith("ImageFile"):
                continue
            index = key.removeprefix("ImageFile").strip("()")
            numbers = [int(number) for number in index.split(",")] if index else []
            if len(numbers) > 3:
                raise ValueError(f"unexpected key in VMS file: {key!r}")
            z = numbers.pop(0) if len(numbers) in (1, 3) else 0
            x, y = numbers or (0, 0)
            if z == 0:  # other focal planes aren't supported
                paths[y, x] = self._directory + value
        grid = [(y, x) for y in range(rows) for x in range(columns)]
        if sorted(paths) != grid:
            raise ValueError("unexpected number of image files in VMS file")
        return [[paths[y, x] for x in range(columns)] for y in range(rows)]

    def _read_optimisation_file(self) -> NDArray[np.int64] | None:
        """return the offsets of the rows of all images, except for the last ones"""
        name = self._keys[GROUP].get("OptimisationFile")
        if not name:
            return None
        try:
            data = self.read(self._directory + name)
        except FileNotFoundError:
            return None
        count = len(data) // OPTIMISATION_DTYPE.itemsize
        return np.frombuffer(data, OPTIMISATION_DTYPE, count)["offset"]

    def _read_image(self, name: str) -> NDArray[np.uint8]:
        return decode_rgb(self.read(self._directory + name), "JPEG")


def _get_levels(images: list[list[RestartTiles]]) -> list[VirtualSeries]:
    """return the levels that can be decoded from a grid of images"""
    first = images[0][0]
    tile_size = first.header.tile_width, first.header.tile_height
    for y, row in enumerate(images):
        for x, image in enumerate(row):
            header = image.header
            is_valid = (header.tile_width, header.tile_height) == tile_size
            is_valid &= header.width == images[0][x].header.width
            is_valid &= header.height == row[0].header.height
            # only the last images can be smaller
            if x < len(row) - 1:
                is_valid &= header.width == first.columns * tile_size[0]
            if y < len(images) - 1:
                is_valid &= header.height == first.rows * tile_size[1]
            if not is_valid:
                raise ValueError("size of images in VMS file is inconsistent")

    width = sum(image.header.width for image in images[0])
    height = sum(row[0].header.height for row in images)
    # first row and column of the images
    row_starts = list(accumulate((row[0].rows for row in images), initial=0))
    column_starts = list(accumulate((im.columns for im in images[0]), initial=0))

    def read_tiles(
        scale: int, rows: range, columns: range
    ) -> Iterator[tuple[int, int, NDArray[np.uint8]]]:
        for y, y0 in enumerate(row_starts[:-1]):
            for x, x0 in enumerate(column_starts[:-1]):
                image_rows = _intersect(rows, y0, row_starts[y + 1])
                image_columns = _intersect(columns, x0, column_starts[x + 1])
                if not image_rows or not image_columns:
                    continue
                tiles = images[y][x].read_tiles(image_rows, image_columns, scale)
                for row, column, tile in tiles:
                    yield y0 + row, x0 + column, tile

    def open_store(scale: int, threaded: bool) -> TileStore:
        return open_restart_tiles(
            partial(read_tiles, scale),
            shape=(height // scale, width // scale, 3),
            tile_size=(tile_size[0] // scale, tile_size[1] // scale),
            grid_size=(column_starts[-1], row_starts[-1]),
            threaded=threaded,
        )

    return [
        VirtualSeries(
            "Baseline",
            shape=(height // scale, width // scale, 3),
            chunks=(tile_size[1] // scale, tile_size[0] // scale),
            open_store=partial(open_store, scale),
        )
        for scale in SCALES
        if tile_size[0] % scale == 0 and tile_size[1] % scale == 0
    ]


def _intersect(numbers: range, start: int, stop: int) -> range:
    """return the numbers between start and stop, relative to start"""
    return range(max(numbers.start, start) - start, min(numbers.stop, stop) - start)
