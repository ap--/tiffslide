"""tiffslide._mirax

read 3DHISTECH Mirax slides

A slide consists of a `.mrxs` file and a directory with the same name, which contains
`Slidedat.ini`, an index file and multiple data files.

The camera takes overlapping photos of the slide. Each photo is divided into
`divisions` x `divisions` images, which don't overlap. For lower resolutions, images are
downsampled and concatenated. As soon as images contain multiple photos, they have to
be split into tiles again, because each photo has its own position.

"""

from __future__ import annotations

import hashlib
import math
import zlib
from dataclasses import dataclass
from functools import cached_property
from functools import partial
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from fsspec import AbstractFileSystem

from tiffslide._tilestore import Mosaic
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
    "MiraxFile",
]

INDEX_VERSION = b"01.02"
HIERARCHICAL = "HIERARCHICAL"
IMAGE_FORMATS = ("JPEG", "PNG", "BMP24")
CHUNKS = 512, 512

INDEX_DTYPE = np.dtype(
    [("index", "<i4"), ("offset", "<i4"), ("size", "<i4"), ("file", "<i4")]
)
POSITION_DTYPE = np.dtype([("flag", "u1"), ("x", "<i4"), ("y", "<i4")])


@dataclass
class Record:
    """location of data in one of the data files"""

    path: str
    offset: int
    size: int


@dataclass
class ZoomLevel:
    """a resolution level"""

    image_format: str
    image_size: tuple[int, int]  # width, height
    concat: int  # number of level 0 images in an image in one dimension
    images: NDArray[Any]  # INDEX_DTYPE
    mosaic: Mosaic

    # exact positions of tiles
    x: NDArray[np.floating[Any]]
    y: NDArray[np.floating[Any]]
    tile_size: tuple[float, float]


class MiraxFile(VirtualFile):
    """a Mirax slide"""

    vendor = "mirax"

    def __init__(self, fs: AbstractFileSystem, path: str) -> None:
        super().__init__(fs, path)
        self._directory = _get_directory(path)
        self._ini_data = self.read(f"{self._directory}/Slidedat.ini")
        ini = self._ini = KeyFile(self._ini_data, "Slidedat.ini")

        index_name = ini.value(HIERARCHICAL, "INDEXFILE")
        self._index = self.read(f"{self._directory}/{index_name}")
        slide_id = ini.value("GENERAL", "SLIDE_ID").encode()
        if not self._index.startswith(INDEX_VERSION + slide_id):
            raise ValueError("index file doesn't belong to this Mirax slide")
        self._root = len(INDEX_VERSION) + len(slide_id)

        self._paths = [
            f"{self._directory}/{ini.value('DATAFILE', f'FILE_{i}')}"
            for i in range(ini.integer("DATAFILE", "FILE_COUNT", minimum=1))
        ]
        self._images_x = ini.integer("GENERAL", "IMAGENUMBER_X", minimum=1)
        self._images_y = ini.integer("GENERAL", "IMAGENUMBER_Y", minimum=1)
        self._divisions = int(ini["GENERAL"].get("CameraImageDivisionsPerSide", "1"))
        if self._divisions < 1:
            raise ValueError("invalid CameraImageDivisionsPerSide in Slidedat.ini")

        self._cache = TileCache()
        self._sections = self._get_level_sections()
        self._levels = self._read_levels()
        self.series = [self._get_baseline(), *self._get_associated_images()]

    @classmethod
    def detect(cls, fs: AbstractFileSystem, path: str) -> bool:
        return path.lower().endswith(".mrxs") and bool(
            fs.exists(f"{_get_directory(path)}/Slidedat.ini")
        )

    # --- metadata --------------------------------------------------------------

    def get_properties(self) -> dict[str, Any]:
        section0 = self._ini[self._sections[0]]
        fill_color = "".join(f"{value:02X}" for value in self._background)
        md: dict[str, Any] = {
            f"mirax.{section}.{key}": value
            for section, values in self._ini.items()
            for key, value in values.items()
        }
        md.update(
            {
                "tiffslide.background-color": fill_color,
                "tiffslide.mpp-x": float(section0["MICROMETER_PER_PIXEL_X"]),
                "tiffslide.mpp-y": float(section0["MICROMETER_PER_PIXEL_Y"]),
                "tiffslide.quickhash-1": self._quickhash,
            }
        )
        magnification = self._ini["GENERAL"].get("OBJECTIVE_MAGNIFICATION")
        if magnification:
            md["tiffslide.objective-power"] = float(magnification)

        level0 = self._levels[0]
        if level0.x.size:
            x, y = math.floor(level0.x.min()), math.floor(level0.y.min())
            width = math.ceil(level0.x.max() + level0.tile_size[0]) - x
            height = math.ceil(level0.y.max() + level0.tile_size[1]) - y
            md["tiffslide.bounds-x"] = x
            md["tiffslide.bounds-y"] = y
            md["tiffslide.bounds-width"] = width
            md["tiffslide.bounds-height"] = height

        for lvl, level in enumerate(self._levels):
            downsample = level.concat / level0.concat
            md[f"tiffslide.level[{lvl}].downsample"] = downsample
        return md

    @cached_property
    def _quickhash(self) -> str:
        """hash of the metadata and all images of the lowest resolution"""
        quickhash = hashlib.sha256(self._ini_data)
        images = self._levels[-1].images
        starts = images["offset"].tolist()
        ends = (images["offset"].astype(np.int64) + images["size"]).tolist()
        paths = [self._paths[i] for i in images["file"].tolist()]
        for data in self.fs.cat_ranges(paths, starts, ends, on_error="raise"):
            quickhash.update(data)
        return quickhash.hexdigest()

    @cached_property
    def _background(self) -> tuple[int, int, int]:
        bgr = self._ini.integer(self._sections[0], "IMAGE_FILL_COLOR_BGR")
        return bgr & 0xFF, (bgr >> 8) & 0xFF, (bgr >> 16) & 0xFF

    def _get_level_sections(self) -> list[str]:
        """return the names of the sections of all levels"""
        ini = self._ini
        if ini.value(HIERARCHICAL, "HIER_0_NAME") != "Slide zoom level":
            raise ValueError("can't find the zoom levels in Slidedat.ini")
        level_count = ini.integer(HIERARCHICAL, "HIER_0_COUNT", minimum=1)
        return [
            ini.value(HIERARCHICAL, f"HIER_0_VAL_{i}_SECTION")
            for i in range(level_count)
        ]

    def _find_record(self, name: str, value: str | None = None) -> int | None:
        """return the number of a non-hierarchical record"""
        ini, number = self._ini, 0
        for i in range(ini.integer(HIERARCHICAL, "NONHIER_COUNT")):
            count = ini.integer(HIERARCHICAL, f"NONHIER_{i}_COUNT")
            if ini.value(HIERARCHICAL, f"NONHIER_{i}_NAME") == name:
                if value is None:
                    return number
                for j in range(count):
                    if ini.value(HIERARCHICAL, f"NONHIER_{i}_VAL_{j}") == value:
                        return number + j
            number += count
        return None

    # --- index file --------------------------------------------------------------

    def _read_int(self, offset: int) -> int:
        if not 0 <= offset <= len(self._index) - 4:
            raise ValueError("invalid offset in index file of Mirax slide")
        return int.from_bytes(self._index[offset : offset + 4], "little", signed=True)

    def _read_pages(self, offset: int) -> NDArray[Any]:
        """return the entries of a linked list of data pages"""
        if self._read_int(offset) != 0:
            raise ValueError("expected 0 at the beginning of a data page")
        pages = []
        visited = set()
        page = self._read_int(offset + 4)
        while page:
            if page in visited:
                raise ValueError("circular data pages in index file of Mirax slide")
            visited.add(page)
            count, next_page = self._read_int(page), self._read_int(page + 4)
            pages.append(np.frombuffer(self._index, INDEX_DTYPE, count, page + 8))
            page = next_page
        entries = np.concatenate(pages) if pages else np.empty(0, INDEX_DTYPE)
        if entries.size and (
            min(entries[name].min() for name in INDEX_DTYPE.names or ()) < 0
            or entries["file"].max() >= len(self._paths)
        ):
            raise ValueError("invalid entry in index file of Mirax slide")
        return entries

    def _read_record(self, number: int) -> Record:
        """return the location of a non-hierarchical record"""
        pointers = self._read_int(self._root + 4)
        offset = self._read_int(pointers + 4 * number)
        if self._read_int(offset) != 0:
            raise ValueError("expected 0 at the beginning of a data page")
        page = self._read_int(offset + 4)
        if self._read_int(page) < 1:
            raise ValueError("empty data page in index file of Mirax slide")
        # the page starts with its length, the next page and two zeros
        position, size, file = (self._read_int(page + i) for i in (16, 20, 24))
        if min(position, size, file) < 0 or file >= len(self._paths):
            raise ValueError("invalid entry in index file of Mirax slide")
        return Record(self._paths[file], position, size)

    # --- levels ------------------------------------------------------------------

    def _read_positions(self, concat0: int) -> NDArray[np.int64] | None:
        """return the x and y position of all photos if they are available"""
        columns = self._images_x // self._divisions
        rows = self._images_y // self._divisions

        number = self._find_record("VIMSLIDE_POSITION_BUFFER")
        is_compressed = number is None
        if number is None:
            number = self._find_record("StitchingIntensityLayer")
        if number is None:
            return None
        record = self._read_record(number)
        data = self.read(record.path, record.offset, record.size)
        if is_compressed:
            data = zlib.decompress(data)
        if len(data) != columns * rows * POSITION_DTYPE.itemsize:
            raise ValueError("unexpected size of the position buffer")
        positions = np.frombuffer(data, POSITION_DTYPE)
        if (positions["flag"] & 0xFE).any():
            raise ValueError("unexpected flag in the position buffer")
        xy = np.stack([positions["x"], positions["y"]], axis=1).astype(np.int64)
        return xy * concat0

    def _read_levels(self) -> list[ZoomLevel]:
        ini, divisions = self._ini, self._divisions
        section0 = self._sections[0]
        overlap = (
            float(ini.value(section0, "OVERLAP_X")),
            float(ini.value(section0, "OVERLAP_Y")),
        )
        exponents = [
            ini.integer(section, "IMAGE_CONCAT_FACTOR", minimum=min(i, 1))
            for i, section in enumerate(self._sections)
        ]
        if sum(exponents) > 30:
            raise ValueError("invalid IMAGE_CONCAT_FACTOR in Slidedat.ini")
        concats = [2 ** sum(exponents[: i + 1]) for i in range(len(exponents))]
        size0 = self._get_image_size(section0)

        positions = self._read_positions(concats[0])
        # images can only be used as a whole if the photos form a regular grid
        split_photos = positions is not None or any(overlap)
        if positions is None:
            columns = self._images_x // divisions
            rows = self._images_y // divisions
            row, column = np.divmod(np.arange(columns * rows), columns)
            x = column * (size0[0] * divisions - overlap[0])
            y = row * (size0[1] * divisions - overlap[1])
            positions = np.stack([x, y], axis=1).astype(np.int64)

        active = np.zeros(len(positions), dtype=bool)
        levels: list[ZoomLevel] = []
        for lvl, (section, concat) in enumerate(zip(self._sections, concats)):
            image_format = ini.value(section, "IMAGE_FORMAT")
            if image_format not in IMAGE_FORMATS:
                raise ValueError(f"unsupported image format: {image_format!r}")
            pointer = self._read_int(self._read_int(self._root) + 4 * lvl)
            images = self._read_pages(pointer)
            tiles = _get_tiles(
                images,
                positions,
                active,
                images_x=self._images_x,
                images_y=self._images_y,
                divisions=divisions,
                concat=concat,
                size0=size0,
                split_photos=split_photos,
                is_level0=lvl == 0,
            )
            image_size = self._get_image_size(section)
            split = tiles["split"]
            width, height = image_size[0] / split, image_size[1] / split
            levels.append(
                ZoomLevel(
                    image_format=image_format,
                    image_size=image_size,
                    concat=concat,
                    images=images,
                    x=tiles["x"],
                    y=tiles["y"],
                    tile_size=(width, height),
                    mosaic=Mosaic(
                        x=np.rint(tiles["x"]).astype(np.int64),
                        y=np.rint(tiles["y"]).astype(np.int64),
                        source=tiles["image"],
                        source_x=np.rint(tiles["image_x"] * width).astype(np.int64),
                        source_y=np.rint(tiles["image_y"] * height).astype(np.int64),
                        width=math.ceil(width),
                        height=math.ceil(height),
                    ),
                )
            )
        return levels

    def _get_image_size(self, section: str) -> tuple[int, int]:
        return (
            self._ini.integer(section, "DIGITIZER_WIDTH", minimum=1),
            self._ini.integer(section, "DIGITIZER_HEIGHT", minimum=1),
        )

    def _get_slide_size(self) -> tuple[int, int]:
        """return width and height of the slide before concatenation"""
        section = self._sections[0]
        size = []
        for axis, image_size, count in zip(
            "XY", self._get_image_size(section), (self._images_x, self._images_y)
        ):
            overlap = float(self._ini.value(section, f"OVERLAP_{axis}"))
            # the last image of each photo overlaps with the next photo
            overlaps = (count - 1) // self._divisions
            without_overlap = (count - overlaps) * image_size
            size.append(without_overlap + overlaps * int(image_size - overlap))
        return size[0], size[1]

    def _get_baseline(self) -> VirtualSeries:
        width, height = self._get_slide_size()
        series = [
            VirtualSeries(
                "Baseline",
                shape=(height // level.concat, width // level.concat, 3),
                chunks=CHUNKS,
                open_store=partial(self._open_level, lvl),
            )
            for lvl, level in enumerate(self._levels)
        ]
        series[0].levels.extend(series[1:])
        return series[0]

    def _open_level(self, lvl: int, threaded: bool) -> TileStore:
        level = self._levels[lvl]

        def read_source(index: int) -> NDArray[Any] | None:
            return self._cache.get((lvl, index), lambda: self._read_image(lvl, index))

        return level.mosaic.open(
            read_source,
            shape=self.series[0].levels[lvl].shape,
            chunks=CHUNKS,
            fill_value=self._background,
            threaded=threaded,
        )

    def _read_image(self, lvl: int, index: int) -> NDArray[np.uint8]:
        level = self._levels[lvl]
        _, offset, size, file = level.images[index].tolist()
        return decode_rgb(
            self.read(self._paths[file], offset, size), level.image_format
        )

    # --- associated images -------------------------------------------------------

    def _get_associated_images(self) -> list[VirtualSeries]:
        names = {
            "Macro": "ScanDataLayer_SlideThumbnail",
            "Label": "ScanDataLayer_SlideBarcode",
            "Thumbnail": "ScanDataLayer_SlidePreview",
        }
        images: list[VirtualSeries] = []
        for name, value in names.items():
            number = self._find_record("Scan data layer", value)
            if number is None:
                continue
            record = self._read_record(number)
            images.append(EncodedImageSeries(name, partial(self._read_jpeg, record)))
        return images

    def _read_jpeg(self, record: Record) -> NDArray[np.uint8]:
        return decode_rgb(self.read(record.path, record.offset, record.size), "JPEG")


def _get_directory(path: str) -> str:
    return path[: -len(".mrxs")]


def _get_tiles(
    images: NDArray[Any],
    positions: NDArray[np.int64],
    active: NDArray[np.bool_],
    *,
    images_x: int,
    images_y: int,
    divisions: int,
    concat: int,
    size0: tuple[int, int],
    split_photos: bool,
    is_level0: bool,
) -> dict[str, Any]:
    """split the images of a level into tiles with a known position

    Parameters
    ----------
    images:
        entries of the index file
    positions:
        level 0 position of all photos
    active:
        photos that contain data. It's set by level 0 and used by all other levels,
        since the images of lower resolutions also contain empty photos.
    split_photos:
        if False, photos form a regular grid and images don't have to be split

    Returns
    -------
    tiles:
        dictionary with the position of the tiles in the level (x, y), the index of the
        image, the position of the tile in the image (image_x, image_y), and into how
        many tiles an image is split in each dimension (split)
    """
    index = images["index"].astype(np.int64)
    row, column = np.divmod(index, images_x)
    if (row >= images_y).any() or (row % concat).any() or (column % concat).any():
        raise ValueError("invalid image position in index file of Mirax slide")

    photos_per_image = max(1, concat // divisions)
    split = photos_per_image if split_photos else 1

    # all combinations of images and tiles in an image
    image, image_y, image_x = np.indices((len(images), split, split)).reshape(3, -1)
    # position in the grid of level 0 images
    x = column[image] + image_x * divisions
    y = row[image] + image_y * divisions
    keep = (x < images_x) & (y < images_y)

    photo_x, photo_y = x // divisions, y // divisions
    photos_across = images_x // divisions
    photo = photo_y * photos_across + photo_x
    keep &= photo < len(positions)
    photo = np.where(keep, photo, 0)

    if is_level0:
        # photos without data can be part of an image if images contain multiple photos.
        # Only the first photo can be at (0, 0)
        keep &= (positions[photo] != 0).any(axis=1) | ((photo_x == 0) & (photo_y == 0))
        active[photo[keep]] = True
    elif split_photos:
        keep &= active[photo]
    else:
        any_active = np.zeros(len(photo), dtype=bool)
        for dy, dx in np.ndindex(photos_per_image, photos_per_image):
            other = photo + dy * photos_across + dx
            valid = other < len(active)
            any_active[valid] |= active[other[valid]]
        keep &= any_active

    level0_x = positions[photo, 0] + size0[0] * (x % divisions)
    level0_y = positions[photo, 1] + size0[1] * (y % divisions)

    # tiles at the bottom right are on top
    divisor = min(concat, divisions) if split_photos else concat
    grid_x = column[image] // divisor + image_x
    grid_y = row[image] // divisor + image_y
    (selected,) = np.nonzero(keep)
    selected = selected[np.lexsort((grid_x[selected], grid_y[selected]))]
    return {
        "x": level0_x[selected] / concat,
        "y": level0_y[selected] / concat,
        "image": image[selected],
        "image_x": image_x[selected],
        "image_y": image_y[selected],
        "split": split,
    }
