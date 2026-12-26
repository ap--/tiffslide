"""tiffslide._quickhash

provides an implementation of openslide's quickhash-1

"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from typing import Any

from tifffile import DATATYPE

if TYPE_CHECKING:
    from tifffile import TiffPage

__all__ = [
    "quickhash1_tiff",
]

# openslide doesn't calculate a quickhash if the smallest level is bigger
MAX_LEVEL_BYTES = 5 << 20

# order matters
_HASHED_TAGS = {
    "tiff.ImageDescription": 270,
    "tiff.Make": 271,
    "tiff.Model": 272,
    "tiff.Software": 305,
    "tiff.DateTime": 306,
    "tiff.Artist": 315,
    "tiff.HostComputer": 316,
    "tiff.Copyright": 33432,
    "tiff.DocumentName": 269,
}


def _tag_values(page: TiffPage, tile_tag: int, strip_tag: int) -> tuple[int, ...]:
    """return the tag as stored, tifffile splits NDPI strips into tiles"""
    value: Any = page.tags.valueof(tile_tag)
    if value is None:
        value = page.tags.valueof(strip_tag, default=())
    return (value,) if isinstance(value, int) else tuple(value)


def _read_ranges(fh: Any, offsets: tuple[int, ...], sizes: tuple[int, ...]) -> Any:
    """yield the bytes of all ranges, using a single read if they are adjacent"""
    start = min(offsets)
    length = max(o + s for o, s in zip(offsets, sizes)) - start
    if length <= 2 * sum(sizes):
        fh.seek(start)
        data = memoryview(fh.read(length))
        for offset, size in zip(offsets, sizes):
            yield data[offset - start : offset - start + size]
    else:
        for offset, size in zip(offsets, sizes):
            fh.seek(offset)
            yield fh.read(size)


def _read_string(fh: Any, page: TiffPage, code: int) -> bytes:
    """return the bytes of the first string stored in a tag"""
    tag = page.tags.get(code)
    if tag is None or tag.dtype not in {DATATYPE.ASCII, DATATYPE.UNDEFINED}:
        return b""
    fh.seek(tag.valueoffset)
    value: bytes = fh.read(tag.valuebytecount)
    return value.partition(b"\0")[0]


def quickhash1_tiff(level_page: TiffPage, property_page: TiffPage) -> str | None:
    """return the quickhash-1 of a tiff file

    Parameters
    ----------
    level_page:
        the page of the smallest level, its encoded tiles are hashed
    property_page:
        the page whose string tags are hashed

    Returns
    -------
    quickhash:
        the same hexdigest as openslide or None if the level is too big
    """
    offsets = _tag_values(level_page, 324, 273)
    sizes = _tag_values(level_page, 325, 279)
    if not offsets or len(offsets) != len(sizes) or sum(sizes) > MAX_LEVEL_BYTES:
        return None

    checksum = hashlib.sha256()
    fh = level_page.parent.filehandle
    with fh.lock:
        for data in _read_ranges(fh, offsets, sizes):
            checksum.update(data)
        for name, code in _HASHED_TAGS.items():
            checksum.update(name.encode() + b"\0")
            checksum.update(_read_string(fh, property_page, code) + b"\0")
    return checksum.hexdigest()
