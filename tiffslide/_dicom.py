"""tiffslide._dicom

read DICOM whole slide images

Each level and associated image is stored in its own file, or in multiple files if it
was split (a concatenation). All files of a slide are in the same directory and have the
same SeriesInstanceUID. Each file contains the tiles of an image as frames.

"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterator
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from fsspec import AbstractFileSystem
from imagecodecs import jpeg2k_decode
from imagecodecs import jpeg_decode

from tiffslide._tilestore import TileCache
from tiffslide._tilestore import TileStore
from tiffslide._virtual import VirtualFile
from tiffslide._virtual import VirtualSeries

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "DicomFile",
]

WSI_CLASS_UID = "1.2.840.10008.5.1.4.1.1.77.1.6"
IMAGE_NAMES = {
    "VOLUME": "Baseline",
    "LABEL": "Label",
    "OVERVIEW": "Macro",
    "THUMBNAIL": "Thumbnail",
}
TRANSFER_SYNTAXES = {
    "1.2.840.10008.1.2": "raw",
    "1.2.840.10008.1.2.1": "raw",
    "1.2.840.10008.1.2.4.50": "jpeg",
    "1.2.840.10008.1.2.4.90": "jpeg2000",
    "1.2.840.10008.1.2.4.91": "jpeg2000",
    # high-throughput jpeg 2000
    "1.2.840.10008.1.2.4.201": "jpeg2000",
    "1.2.840.10008.1.2.4.202": "jpeg2000",
    "1.2.840.10008.1.2.4.203": "jpeg2000",
}
PHOTOMETRICS = {
    "raw": ("RGB",),
    "jpeg": ("RGB", "YBR_FULL_422", "YBR_FULL"),
    "jpeg2000": ("RGB", "YBR_ICT", "YBR_RCT", "YBR_FULL_422", "YBR_FULL"),
}

# other tags aren't read when searching for the files of a slide
FILE_TAGS = [
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "ImageType",
    "ConcatenationUID",
    "ConcatenationFrameOffsetNumber",
    "DimensionOrganizationType",
    "NumberOfFrames",
    "NumberOfOpticalPaths",
    "TotalPixelMatrixFocalPlanes",
    "TotalPixelMatrixColumns",
    "TotalPixelMatrixRows",
    "Columns",
    "Rows",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "PlanarConfiguration",
    "BitsAllocated",
    "BitsStored",
    "PixelRepresentation",
]
PER_FRAME_GROUPS_TAG = 0x52009230
EXTENDED_OFFSET_LENGTHS_TAG = 0x7FE00002
PIXEL_DATA_TAG = 0x7FE00010
ITEM_TAG = b"\xfe\xff\x00\xe0"
UNDEFINED_LENGTH = 0xFFFFFFFF


def _import_pydicom() -> Any:
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "DICOM files require pydicom, install it with: pip install tiffslide[dicom]"
        ) from None
    return pydicom


def _read_until(f: Any, last_tag: int, keywords: list[str] | None = None) -> Any:
    """read all tags, or only the specified ones, up to and including last_tag"""
    pydicom = _import_pydicom()
    return pydicom.filereader.read_partial(
        f,
        stop_when=lambda tag, vr, length: tag > last_tag,
        specific_tags=[pydicom.tag.Tag(k) for k in keywords] if keywords else None,
    )


class DicomImage:
    """a level or an associated image

    Parameters
    ----------
    parts:
        path and metadata of the files that contain the image
    """

    def __init__(self, file: DicomFile, parts: list[tuple[str, Any]]) -> None:
        self._file = file
        self._parts = sorted(
            parts,
            key=lambda part: int(part[1].get("ConcatenationFrameOffsetNumber") or 0),
        )
        self.path, self._dataset = path, ds = self._parts[0]
        self.name = IMAGE_NAMES[ds.ImageType[2]]
        self.focal_planes = int(ds.get("TotalPixelMatrixFocalPlanes") or 1)
        self.width = int(ds.TotalPixelMatrixColumns)
        self.height = int(ds.TotalPixelMatrixRows)
        self.tile_width, self.tile_height = int(ds.Columns), int(ds.Rows)
        if min(self.width, self.height, self.tile_width, self.tile_height) < 1:
            raise ValueError(f"invalid image size in {path!r}")
        self._columns = -(-self.width // self.tile_width)
        self._rows = -(-self.height // self.tile_height)
        self._index_cache = TileCache()

        if (
            ds.SamplesPerPixel != 3
            or ds.BitsAllocated != 8
            or ds.BitsStored != 8
            or ds.PixelRepresentation != 0
        ):
            raise NotImplementedError("only 8-bit RGB images are supported in DICOM")
        if int(ds.get("NumberOfOpticalPaths") or 1) != 1:
            raise NotImplementedError("only one optical path is supported in DICOM")
        syntax = ds.file_meta.TransferSyntaxUID
        if syntax not in TRANSFER_SYNTAXES:
            raise NotImplementedError(f"unsupported DICOM transfer syntax: {syntax}")
        self._encoding = TRANSFER_SYNTAXES[syntax]
        self._photometric = str(ds.PhotometricInterpretation)
        if self._photometric not in PHOTOMETRICS[self._encoding]:
            raise NotImplementedError(
                f"unsupported DICOM photometric interpretation: {self._photometric}"
            )

    def get_series(self) -> VirtualSeries:
        return VirtualSeries(
            self.name,
            shape=(self.height, self.width, 3),
            chunks=(self.tile_height, self.tile_width),
            open_store=self._open_store,
        )

    def _open_store(self, threaded: bool) -> TileStore:
        return TileStore(
            shape=(self.height, self.width, 3),
            chunks=(self.tile_height, self.tile_width),
            dtype=np.uint8,
            read_chunk=self._read_tile,
            fill_value=255,
            threaded=threaded,
        )

    def _read_tile(self, row: int, column: int) -> NDArray[np.uint8] | None:
        index = self._index_cache.get("tiles", self._read_index)
        assert index is not None
        part, offset, size = index[row, column].tolist()
        if size < 0:
            return None
        data = self._file.read(self._parts[part][0], offset, size)
        if self._encoding != "raw":
            data = b"".join(_iter_fragments(data))
        return self._decode(data)

    def _decode(self, data: bytes) -> NDArray[np.uint8]:
        arr: NDArray[np.uint8]
        if self._encoding == "jpeg":
            arr = jpeg_decode(data)
        elif self._encoding == "jpeg2000":
            arr = jpeg2k_decode(data)
            # subsampled images are converted by the decoder
            if self._photometric.startswith("YBR_FULL") and not _is_subsampled(data):
                arr = _ycbcr_to_rgb(arr)
        else:
            arr = np.frombuffer(data, np.uint8)
            if self._dataset.get("PlanarConfiguration"):
                arr = arr.reshape(3, self.tile_height, self.tile_width)
                arr = np.moveaxis(arr, 0, -1)
            else:
                arr = arr.reshape(self.tile_height, self.tile_width, 3)
        if arr.shape != (self.tile_height, self.tile_width, 3):
            raise ValueError(f"unexpected tile size in {self.path!r}: {arr.shape}")
        return arr

    # --- location of the tiles ---------------------------------------------------

    def _read_index(self) -> NDArray[np.int64]:
        """return an array with the part, offset and size of all tiles

        The size of missing tiles is -1.
        """
        ranges = []
        for part, (path, ds) in enumerate(self._parts):
            count = int(ds.get("NumberOfFrames") or 1)
            ranges.append(np.insert(self._read_ranges(path, count), 0, part, axis=1))
        frames = np.concatenate(ranges)

        grid = self._rows, self._columns
        if self._dataset.get("DimensionOrganizationType") == "TILED_FULL":
            count = self.focal_planes * self._rows * self._columns
            if len(frames) != count:
                raise ValueError(
                    f"expected {count} frames in {self.path!r}, got {len(frames)}"
                )
            # use the plane in the middle
            planes = np.split(frames, self.focal_planes)
            return planes[self.focal_planes // 2].reshape(*grid, 3)

        index = np.full((*grid, 3), -1, dtype=np.int64)
        if len(frames) == 1 and grid == (1, 1):
            index[0, 0] = frames[0]
            return index
        rows, columns = np.concatenate(
            [self._read_positions(path) for path, _ in self._parts]
        ).T
        if len(rows) != len(frames):
            raise ValueError(f"missing positions of frames in {self.path!r}")
        if (rows % self.tile_height).any() or (columns % self.tile_width).any():
            raise NotImplementedError("DICOM tiles aren't on a regular grid")
        rows, columns = rows // self.tile_height, columns // self.tile_width
        if (
            (rows < 0) | (rows >= grid[0]) | (columns < 0) | (columns >= grid[1])
        ).any():
            raise ValueError(f"invalid positions of frames in {self.path!r}")
        if len(np.unique(rows * grid[1] + columns)) != len(rows):
            raise NotImplementedError("multiple DICOM tiles have the same position")
        index[rows, columns] = frames
        return index

    def _read_positions(self, path: str) -> NDArray[np.int64]:
        """return row and column of the first pixel of all tiles"""
        ds = self._file.read_dataset(path, ["PerFrameFunctionalGroupsSequence"])
        positions = []
        for frame in ds.get("PerFrameFunctionalGroupsSequence") or ():
            position = frame.PlanePositionSlideSequence[0]
            row = position.RowPositionInTotalImagePixelMatrix
            column = position.ColumnPositionInTotalImagePixelMatrix
            positions.append((int(row) - 1, int(column) - 1))
        return np.array(positions, dtype=np.int64).reshape(-1, 2)

    def _read_ranges(self, path: str, count: int) -> NDArray[np.int64]:
        """return offset and size of all frames in the file

        Compressed frames consist of one or more fragments. Their headers are included.
        """
        with self._file.fs.open(path, "rb") as f:
            keywords = ["ExtendedOffsetTable", "ExtendedOffsetTableLengths"]
            ds = _read_until(f, EXTENDED_OFFSET_LENGTHS_TAG, keywords)
            # the file is positioned at the pixel data
            is_implicit = ds.file_meta.TransferSyntaxUID.is_implicit_VR
            header = f.read(8 if is_implicit else 12)
            if len(header) < 8:
                raise ValueError(f"no pixel data in {path!r}")
            group, element = struct.unpack_from("<HH", header)
            if (group << 16 | element) != PIXEL_DATA_TAG:
                raise ValueError(f"no pixel data in {path!r}")
            (length,) = struct.unpack_from("<I", header, len(header) - 4)
            start = f.tell()

            if self._encoding == "raw":
                size = self.tile_width * self.tile_height * 3
                if length < count * size:
                    raise ValueError(f"missing pixel data in {path!r}")
                offsets = start + size * np.arange(count, dtype=np.int64)
                return np.stack([offsets, np.full(count, size)], axis=1)

            table_size = _read_item_size(f)
            if length != UNDEFINED_LENGTH or table_size is None:
                raise ValueError(f"unexpected pixel data in {path!r}")
            basic_offsets = np.frombuffer(f.read(table_size), "<u4").astype(np.int64)
            start = f.tell()

            if ds.get("ExtendedOffsetTable") and ds.get("ExtendedOffsetTableLengths"):
                offsets = np.frombuffer(ds.ExtendedOffsetTable, "<u8").astype(np.int64)
                sizes = np.frombuffer(ds.ExtendedOffsetTableLengths, "<u8")
                # there's only one fragment per frame, and its size is padded
                sizes = 8 + sizes.astype(np.int64)
                ranges = np.stack([start + offsets, sizes + sizes % 2], axis=1)
            elif basic_offsets.size:
                offsets = start + basic_offsets
                end = _find_fragments(f, int(offsets[-1]))[-1].sum()
                sizes = np.diff(offsets, append=end)
                ranges = np.stack([offsets, sizes], axis=1)
            else:
                ranges = _find_fragments(f, start)
                if count == 1:
                    ranges = np.array([[start, ranges[-1].sum() - start]])
        if len(ranges) != count or (ranges[:, 1] < 8).any():
            raise ValueError(f"can't find all frames in {path!r}")
        return ranges


class DicomFile(VirtualFile):
    """a DICOM slide"""

    vendor = "dicom"

    def __init__(self, fs: AbstractFileSystem, path: str) -> None:
        super().__init__(fs, path)
        first = self.read_dataset(path, FILE_TAGS)
        if first.file_meta.get("MediaStorageSOPClassUID") != WSI_CLASS_UID:
            raise ValueError(f"not a DICOM whole slide image: {self.filename!r}")
        self._series_uid = str(first.SeriesInstanceUID)

        images = _select_images(
            [DicomImage(self, parts) for parts in self._find_parts(first)]
        )
        levels = [image for image in images if image.name == "Baseline"]
        if not levels:
            raise ValueError(f"no levels found for DICOM slide: {self.filename!r}")
        levels.sort(key=lambda image: image.width, reverse=True)
        self._level0 = levels[0]
        baseline, *others = [level.get_series() for level in levels]
        baseline.levels.extend(others)
        self.series = [baseline] + [
            image.get_series() for image in images if image.name != "Baseline"
        ]

    @classmethod
    def detect(cls, fs: AbstractFileSystem, path: str) -> bool:
        name = path.rsplit("/", 1)[-1].lower()
        # the name is often a UID without a suffix
        is_candidate = name.endswith((".dcm", ".dicom")) or (
            "." not in name or name.replace(".", "").isdigit()
        )
        if not is_candidate:
            return False
        try:
            return bool(fs.cat_file(path, start=128, end=132) == b"DICM")
        except (OSError, ValueError):
            # let tifffile raise the error
            return False

    def read_dataset(self, path: str, keywords: list[str] | None = None) -> Any:
        """read the metadata of a file

        The per frame metadata is only read if it's requested, because that's slow.
        """
        last_tag = PER_FRAME_GROUPS_TAG
        if not keywords or "PerFrameFunctionalGroupsSequence" not in keywords:
            last_tag -= 1
        with self.fs.open(path, "rb") as f:
            return _read_until(f, last_tag, keywords)

    def _find_parts(self, first: Any) -> list[list[tuple[str, Any]]]:
        """return the files of all images"""
        errors = _import_pydicom().errors.InvalidDicomError, OSError, EOFError
        directory = self.path[: -len(self.filename)] or "."
        parts: dict[str, dict[str, tuple[str, Any]]] = {}
        for info in sorted(self.fs.ls(directory, detail=True), key=lambda i: i["name"]):
            if info["type"] != "file":
                continue
            path = info["name"]
            if path.rsplit("/", 1)[-1] == self.filename:
                ds = first
            else:
                try:
                    ds = self.read_dataset(path, FILE_TAGS)
                except errors:
                    continue
                if (
                    ds.file_meta.get("MediaStorageSOPClassUID") != WSI_CLASS_UID
                    or ds.get("SeriesInstanceUID") != self._series_uid
                ):
                    continue
            image_type = ds.get("ImageType") or []
            if len(image_type) < 3 or image_type[2] not in IMAGE_NAMES:
                continue
            # files with the same uid are copies
            uid = ds.get("ConcatenationUID") or ds.SOPInstanceUID
            parts.setdefault(uid, {}).setdefault(ds.SOPInstanceUID, (path, ds))
        return [list(image_parts.values()) for image_parts in parts.values()]

    @cached_property
    def _metadata(self) -> Any:
        """all metadata of the highest resolution"""
        return self.read_dataset(self._level0.path)

    @property
    def icc_profile(self) -> bytes | None:
        optical_paths = self._metadata.get("OpticalPathSequence")
        return optical_paths[0].get("ICCProfile") if optical_paths else None

    def get_properties(self) -> dict[str, Any]:
        ds = self._metadata
        md: dict[str, Any] = {}
        for dataset in (ds.file_meta, ds):
            md.update(_iter_properties(dataset, "dicom"))

        groups = ds.get("SharedFunctionalGroupsSequence")
        measures = groups[0].get("PixelMeasuresSequence") if groups else None
        spacing = measures[0].get("PixelSpacing") if measures else None
        if spacing:
            # distance between rows and columns in mm
            md["tiffslide.mpp-y"] = 1000 * float(spacing[0])
            md["tiffslide.mpp-x"] = 1000 * float(spacing[1])
        optical_paths = ds.get("OpticalPathSequence")
        if optical_paths and optical_paths[0].get("ObjectiveLensPower"):
            power = float(optical_paths[0].ObjectiveLensPower)
            md["tiffslide.objective-power"] = power
        if ds.get("BarcodeValue"):
            md["tiffslide.barcode"] = str(ds.BarcodeValue)
        # openslide includes the terminating zero
        quickhash = hashlib.sha256(self._series_uid.encode() + b"\0")
        md["tiffslide.quickhash-1"] = quickhash.hexdigest()
        return md


def _select_images(images: list[DicomImage]) -> list[DicomImage]:
    """return one image per level and type of associated image"""
    selected: dict[Any, DicomImage] = {}
    for image in images:
        is_level = image.name == "Baseline"
        key = (image.width, image.height) if is_level else image.name
        other = selected.setdefault(key, image)
        if other is image:
            continue
        # z-stacks can have an additional image with a single focal plane
        if image.focal_planes == 1 < other.focal_planes:
            selected[key] = image
        elif not other.focal_planes == 1 < image.focal_planes:
            raise ValueError(
                f"DICOM slide has multiple images for the same purpose: {other.path!r}"
                f" and {image.path!r}"
            )
    return list(selected.values())


def _iter_properties(dataset: Any, prefix: str) -> Iterator[tuple[str, str]]:
    """return all values that can be represented as a string, like in openslide"""
    for element in dataset:
        if not element.keyword or element.VR.startswith("O") or element.VR == "UN":
            continue
        name = f"{prefix}.{element.keyword}"
        if element.VR == "SQ":
            for i, item in enumerate(element.value):
                yield from _iter_properties(item, f"{name}[{i}]")
        elif element.VM > 1:
            for i, value in enumerate(element.value):
                yield f"{name}[{i}]", _to_string(value, element.VR)
        else:
            yield name, _to_string(element.value, element.VR)


def _to_string(value: Any, vr: str) -> str:
    if value is None:
        return ""
    if vr in ("DS", "IS"):
        # numbers that are stored as text
        value = getattr(value, "original_string", value)
    return str(value)


# --- pixel data --------------------------------------------------------------


def _read_item_size(f: Any) -> int | None:
    """return the size of the next item or None at the end of the sequence"""
    header = f.read(8)
    if len(header) < 8 or header[:4] != ITEM_TAG:
        return None
    return int.from_bytes(header[4:], "little")


def _find_fragments(f: Any, position: int) -> NDArray[np.int64]:
    """return offset and size of all remaining items, including their header"""
    fragments = []
    f.seek(position)
    while (size := _read_item_size(f)) is not None:
        fragments.append((position, size + 8))
        position += size + 8
        f.seek(position)
    if not fragments:
        raise ValueError("unexpected end of DICOM pixel data")
    return np.array(fragments, dtype=np.int64)


def _iter_fragments(data: bytes) -> Iterator[bytes]:
    """return the content of the items of a single frame"""
    position = 0
    while data[position : position + 4] == ITEM_TAG:
        size = int.from_bytes(data[position + 4 : position + 8], "little")
        position += 8
        yield data[position : position + size]
        position += size


def _is_subsampled(data: bytes) -> bool:
    """return if colors of a jpeg 2000 codestream have a lower resolution"""
    # the image size is always the first marker segment
    (components,) = struct.unpack_from(">H", data, 40)
    sampling = [data[43 + 3 * i : 45 + 3 * i] for i in range(components)]
    return any(value != b"\1\1" for value in sampling)


def _ycbcr_to_rgb(arr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    y, cb, cr = np.moveaxis(arr.astype(np.float32), -1, 0)
    cb, cr = cb - 128, cr - 128
    rgb = np.stack(
        [y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=-1
    )
    return np.rint(rgb).clip(0, 255).astype(np.uint8)
