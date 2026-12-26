"""tiffslide._bif

Ventana BIF files consist of overlapping tiles

The scanner captures the slide in overlapping camera frames, and each frame is a tile
of the highest resolution level. In lower resolution levels multiple frames are part
of the same tile. The overlap of neighboring frames is stored in the xml metadata.

Like in openslide, all frames are placed with the average overlap. This isn't possible
for files of the DP 200 scanner, which openslide doesn't support. In these files only
some of the columns and rows overlap, so the overlap of each one is used.

"""

from __future__ import annotations

import math
import threading
import weakref
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from xml.etree import ElementTree

import numpy as np
from tifffile import TiffFile
from tifffile import TiffPage

from tiffslide._tilestore import Mosaic
from tiffslide._tilestore import TileCache

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tiffslide._tilestore import TileStore

__all__ = [
    "BifArea",
    "BifLayout",
    "get_bif_level_downsamples",
    "get_bif_series_name",
    "open_bif_levels",
    "parse_bif_layout",
    "parse_bif_metadata",
]


@dataclass
class BifArea:
    """a scanned region"""

    x: int
    y: int
    start_column: int
    start_row: int
    column_x: NDArray[np.floating[Any]]  # position of all columns relative to x
    row_y: NDArray[np.floating[Any]]

    @property
    def columns(self) -> int:
        return len(self.column_x)

    @property
    def rows(self) -> int:
        return len(self.row_y)


@dataclass
class BifLayout:
    """position of the frames in level 0"""

    areas: list[BifArea]
    frame_size: tuple[int, int]  # width, height
    advance: tuple[float, float]  # average distance of neighboring frames in x, y

    def region(self, area: BifArea) -> tuple[int, int, int, int]:
        """return x, y, width, height of an area as reported by openslide"""
        (width, height), (dx, dy) = self.frame_size, self.advance
        return (
            int(dx * area.start_column),
            int(dy * area.start_row),
            math.ceil(area.column_x[-1] + width),
            math.ceil(area.row_y[-1] + height),
        )

    def level_size(self, downsample: float) -> tuple[int, int]:
        """return width and height of a level"""
        width, height = self.frame_size
        right = max(area.x + area.column_x[-1] + width for area in self.areas)
        bottom = max(area.y + area.row_y[-1] + height for area in self.areas)
        return math.ceil(right / downsample), math.ceil(bottom / downsample)

    def is_regular(self, columns: int, rows: int) -> bool:
        """check if the image is the same as without stitching"""
        area = self.areas[0]
        return (
            len(self.areas) == 1
            and self.advance == self.frame_size
            and (area.x, area.y, area.start_column, area.start_row) == (0, 0, 0, 0)
            and (area.columns, area.rows) == (columns, rows)
        )

    def mosaic(self, downsample: float, tile_columns: int) -> Mosaic:
        """return the position of all frames in a level"""
        width, height = self.frame_size
        frames_per_tile = max(1, int(downsample))

        x, y, column, row = [], [], [], []
        for area in self.areas:
            rows, columns = np.mgrid[: area.rows, : area.columns]
            x.append((area.x + area.column_x[columns.ravel()]) / downsample)
            y.append((area.y + area.row_y[rows.ravel()]) / downsample)
            column.append(area.start_column + columns.ravel())
            row.append(area.start_row + rows.ravel())
        all_columns, all_rows = np.concatenate(column), np.concatenate(row)
        # the frames at the bottom right are on top
        order = np.lexsort((all_columns, all_rows))
        all_columns, all_rows = all_columns[order], all_rows[order]

        tile_column, frame_x = np.divmod(all_columns, frames_per_tile)
        tile_row, frame_y = np.divmod(all_rows, frames_per_tile)
        return Mosaic(
            x=np.rint(np.concatenate(x)[order]).astype(np.int64),
            y=np.rint(np.concatenate(y)[order]).astype(np.int64),
            source=tile_row * tile_columns + tile_column,
            source_x=np.rint(frame_x * width / frames_per_tile).astype(np.int64),
            source_y=np.rint(frame_y * height / frames_per_tile).astype(np.int64),
            width=math.ceil(width / downsample),
            height=math.ceil(height / downsample),
        )


def _get_xml(page: Any) -> str | None:
    value = page.tags.valueof(700)
    if isinstance(value, bytes):
        value = value.rstrip(b"\0").decode(errors="replace")
    return value or None


def parse_bif_metadata(page: Any) -> dict[str, str]:
    """return the attributes of the iScan element of the first page"""
    xml = _get_xml(page)
    if xml is None:
        return {}
    root = ElementTree.fromstring(xml)  # nosec B314
    iscan = root if root.tag == "iScan" else root.find("iScan")
    if iscan is None:
        return {}
    return {name: value for name, value in iscan.attrib.items() if value}


def parse_bif_layout(page: TiffPage) -> BifLayout | None:
    """return the frame positions or None if the file doesn't have overlaps

    Parameters
    ----------
    page:
        page of the highest resolution level
    """
    xml = _get_xml(page)
    if xml is None or "EncodeInfo" not in xml:
        return None
    root = ElementTree.fromstring(xml)  # nosec B314
    infos = root.findall("SlideStitchInfo/ImageInfo")
    origins = root.findall("AoiOrigin/*")
    if not infos or len(infos) != len(origins):
        raise ValueError("missing or inconsistent region metadata in BIF file")

    width, height = page.tilewidth, page.tilelength
    areas: list[BifArea] = []
    # area, column or row, confidence and overlap for each axis
    joints: dict[str, list[tuple[int, int, int, float]]] = {"x": [], "y": []}
    is_dp200 = False
    for info, origin in zip(infos, origins):
        if not int(info.attrib["AOIScanned"]):
            continue
        if (int(info.attrib["Width"]), int(info.attrib["Height"])) != (width, height):
            raise ValueError("tile size doesn't match the metadata in BIF file")
        columns, rows = int(info.attrib["NumCols"]), int(info.attrib["NumRows"])
        if columns < 1 or rows < 1:
            raise ValueError("invalid number of tiles in BIF file")
        area = BifArea(
            x=int(float(info.attrib["Pos-X"])),
            y=int(float(info.attrib["Pos-Y"])),
            start_column=int(origin.attrib["OriginX"]) // width,
            start_row=int(origin.attrib["OriginY"]) // height,
            column_x=np.zeros(columns),
            row_y=np.zeros(rows),
        )
        for joint in info.iterfind("TileJointInfo"):
            direction = joint.attrib["Direction"]
            if direction not in ("RIGHT", "LEFT", "UP"):
                raise ValueError(f"unknown direction {direction!r} in BIF file")
            is_dp200 |= direction == "LEFT"
            axis = "y" if direction == "UP" else "x"
            tiles = [
                _get_tile_position(int(joint.attrib[name]), columns, rows)
                for name in ("Tile1", "Tile2")
            ]
            # column of the right tile or row of the bottom tile
            index = max(tile[axis == "y"] for tile in tiles)
            confidence = int(joint.attrib["Confidence"])
            overlap = float(joint.attrib[f"Overlap{axis.upper()}"])
            joints[axis].append((len(areas), index, confidence, overlap))
        areas.append(area)
    if not areas:
        raise ValueError("no scanned regions in BIF file")

    advance = (
        width - _average_overlap(joints["x"]),
        height - _average_overlap(joints["y"]),
    )
    if min(advance) <= 0:
        raise ValueError("invalid overlap in BIF file")
    for i, area in enumerate(areas):
        if is_dp200:
            columns_i = [j for j in joints["x"] if j[0] == i]
            rows_i = [j for j in joints["y"] if j[0] == i]
            area.column_x = _accumulate_overlaps(columns_i, area.columns, width)
            area.row_y = _accumulate_overlaps(rows_i, area.rows, height)
        else:
            area.column_x = np.arange(area.columns) * advance[0]
            area.row_y = np.arange(area.rows) * advance[1]

    # y positions are the distance from the bottom of the area to the bottom of the
    # slide, convert them to the distance from the top
    heights = [int(area.row_y[-1] + height) for area in areas]
    top = max(area.y + h for area, h in zip(areas, heights))
    for area, h in zip(areas, heights):
        area.y = top - area.y - h
    if is_dp200:
        # these positions are relative to the glass slide, so remove the empty margin
        left = min(area.x for area in areas)
        for area in areas:
            area.x -= left

    return BifLayout(areas=areas, frame_size=(width, height), advance=advance)


def _get_tile_position(number: int, columns: int, rows: int) -> tuple[int, int]:
    """return column and row of a tile

    Tiles are numbered from bottom to top, starting at 1 on the left. The direction
    alternates between rows.
    """
    if not 1 <= number <= columns * rows:
        raise ValueError(f"invalid tile number {number} in BIF file")
    row, column = divmod(number - 1, columns)
    if row % 2:
        column = columns - column - 1
    return column, rows - row - 1


def _average_overlap(joints: list[tuple[int, int, int, float]]) -> float:
    """return the average overlap weighted by confidence"""
    weights = sum(confidence for _, _, confidence, _ in joints)
    if not weights:
        # there's only one row or column
        return 0.0
    return sum(conf * overlap for _, _, conf, overlap in joints) / weights


def _accumulate_overlaps(
    joints: list[tuple[int, int, int, float]], count: int, size: int
) -> NDArray[np.floating[Any]]:
    """return the positions of columns or rows with different overlaps"""
    joints_by_index = defaultdict(list)
    for joint in joints:
        joints_by_index[joint[1]].append(joint)
    positions = np.zeros(count)
    for i in range(1, count):
        overlap = _average_overlap(joints_by_index[i])
        positions[i] = positions[i - 1] + size - overlap
    return positions


def get_bif_level_downsamples(series: Any) -> list[float]:
    """return the downsamples of all levels based on their magnification"""
    magnifications = []
    for level in series.levels:
        description = level[0].description
        fields = dict(f.split("=", 1) for f in description.split() if "=" in f)
        magnifications.append(float(fields["mag"]))
    return [magnifications[0] / mag for mag in magnifications]


def get_bif_series_name(series: Any) -> str:
    """return the name of the associated image in openslide"""
    names = {
        "Label Image": "macro",
        "Label_Image": "macro",
        "Thumbnail": "thumbnail",
    }
    return names.get(series[0].description, series.name.lower())


# decoded tiles are shared between threads, which use separate zarr stores
_caches: weakref.WeakKeyDictionary[TiffFile, TileCache] = weakref.WeakKeyDictionary()
_caches_lock = threading.Lock()


def open_bif_levels(tf: TiffFile, *, threaded: bool = True) -> list[TileStore]:
    """return zarr stores for all levels with stitched tiles"""
    levels = tf.series[0].levels
    layout = parse_bif_layout(levels[0][0])  # type: ignore[arg-type]
    if layout is None:
        raise ValueError("BIF file doesn't require stitching")
    with _caches_lock:
        cache = _caches.setdefault(tf, TileCache())
    return [
        _open_bif_level(tf, layout, page, downsample, cache=cache, threaded=threaded)
        for page, downsample in zip(
            [level[0] for level in levels], get_bif_level_downsamples(tf.series[0])
        )
    ]


def _open_bif_level(
    tf: TiffFile,
    layout: BifLayout,
    page: Any,
    downsample: float,
    *,
    cache: TileCache,
    threaded: bool,
) -> TileStore:
    if (page.tilewidth, page.tilelength) != layout.frame_size:
        raise ValueError("BIF file has levels with different tile sizes")
    filehandle = tf.filehandle
    filehandle.set_lock(True)
    page.init_decode()

    def decode(index: int) -> NDArray[Any] | None:
        size = page.databytecounts[index]
        if size == 0:
            return None
        with filehandle.lock:
            filehandle.seek(page.dataoffsets[index])
            data = filehandle.read(size)
        arr = page.decode(data, index, jpegtables=page.jpegtables)[0]
        return None if arr is None else arr[0]  # type: ignore[no-any-return]

    def read_source(index: int) -> NDArray[Any] | None:
        if index >= len(page.dataoffsets):
            return None
        return cache.get((page.index, index), lambda: decode(index))

    width, height = layout.level_size(downsample)
    return layout.mosaic(downsample, -(-page.imagewidth // page.tilewidth)).open(
        read_source,
        shape=(height, width, page.samplesperpixel),
        dtype=page.dtype,
        threaded=threaded,
    )
