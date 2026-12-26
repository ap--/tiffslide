from __future__ import annotations

import enum
import hashlib
import http.client
import io
import os
import pathlib
import re
import shutil
import struct
import sys
import urllib.request
import zlib
from itertools import cycle
from itertools import groupby
from itertools import islice
from operator import attrgetter

import fsspec
import numpy as np
import pytest
import tifffile
from imagecodecs import imwrite
from imagecodecs import jpeg2k_encode
from imagecodecs import png_encode
from PIL import Image

# openslide aperio test images (CC0-1.0), tried in order
IMAGES_BASE_URLS = (
    "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/",
    # mirrors in case openslide.cs.cmu.edu is unreachable
    "https://huggingface.co/datasets/TIACentre/TIAToolBox_Remote_Samples/resolve/main/sample_wsis/",
    "https://tiatoolbox.dcs.warwick.ac.uk/sample_wsis/",
)

try:
    APERIO_JP2000_RGB = tifffile.COMPRESSION.APERIO_JP2000_RGB
except AttributeError:
    # python3.7
    APERIO_JP2000_RGB = tifffile.TIFF.COMPRESSION.APERIO_JP2000_RGB


def md5(fn):
    m = hashlib.md5(usedforsecurity=False)
    with open(fn, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            m.update(chunk)
    return m.hexdigest()


def _download_test_image(filename, md5_hex, target):
    """download a test image from the first reachable mirror"""
    tmp = target.with_name(target.name + ".part")
    errors = []
    for base_url in IMAGES_BASE_URLS:
        url = base_url + filename
        try:
            with (
                urllib.request.urlopen(url, timeout=20) as response,  # nosec B310
                open(tmp, "wb") as out_file,
            ):
                shutil.copyfileobj(response, out_file)
        except (OSError, http.client.HTTPException) as err:
            errors.append(f"{url}: {err!r}")
            continue
        if md5(tmp) != md5_hex:
            errors.append(f"{url}: incorrect md5")
            continue
        tmp.replace(target)
        return
    tmp.unlink(missing_ok=True)
    pytest.fail("could not download test image:\n" + "\n".join(errors))


class TestImageType(enum.Enum):
    DOWNLOAD_SMALLEST_CMU = enum.auto()
    GENERATE_PYRAMIDAL_IMG = enum.auto()
    GENERATE_PYRAMIDAL_1CH_16B_SVS = enum.auto()


def _wsi_files():
    """gather images"""

    local_test_images = os.environ.get("TIFFSLIDE_TEST_IMAGES", None)
    if local_test_images:
        _paths = []
        for img in pathlib.Path(local_test_images).glob("**/*"):
            # todo:
            #  - .zip files need to be tested
            #  - .zvi files need to be handled
            if img.suffix in {".svs", ".ndpi", ".scn", ".bif", ".tiff"}:
                _paths.append(img.absolute())

        def roundrobin(iterables):
            """roundrobin('ABC', 'D', 'EF') --> A D E B F C"""
            num_active = len(iterables)
            nexts = cycle(iter(it).__next__ for it in iterables)
            while num_active:
                try:
                    for next in nexts:
                        yield next()
                except StopIteration:
                    # Remove the iterator we just exhausted from the cycle.
                    num_active -= 1
                    nexts = cycle(islice(nexts, num_active))

        get_suffix = attrgetter("suffix")
        paths = [
            pytest.param(img, id=img.name)
            for img in roundrobin(
                [
                    sorted(list(group), key=lambda x: int(x.stat().st_size))
                    for key, group in groupby(
                        sorted(_paths, key=get_suffix), key=get_suffix
                    )
                ]
            )
        ]

    else:
        paths = [
            pytest.param(
                TestImageType.DOWNLOAD_SMALLEST_CMU, id="CMU-1-Small-Region.svs"
            ),
            pytest.param(
                TestImageType.GENERATE_PYRAMIDAL_IMG, id="generated-pyramidal"
            ),
            pytest.param(
                TestImageType.GENERATE_PYRAMIDAL_1CH_16B_SVS,
                id="generated-pyramidal-1ch-16b-svs",
            ),
        ]
    return paths


def _write_test_tiff(
    pth: os.PathLike[str],
    size: tuple[int, int],
    tile_size: int = 128,
    mpp: float = 0.5,
) -> None:
    def _num_pyramids(ldim: int, tsize: int) -> int:
        assert ldim > 0 and tsize > 0
        n = 0
        while ldim > tsize:
            ldim //= 2
            n += 1
        return n

    data = np.random.randint(0, 255, (size[0], size[1], 3), dtype=np.uint8)

    with tifffile.TiffWriter(pth, bigtiff=True, ome=True) as tif:
        im_height, im_width, _ = data.shape
        options0 = {}
        metadata = {}
        if mpp:
            metadata = {
                "PhysicalSizeX": mpp,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": mpp,
                "PhysicalSizeYUnit": "µm",
            }
            options0["resolution"] = (1.0 / mpp, 1.0 / mpp)
            options0["resolutionunit"] = "MICROMETER"
        options = dict(
            tile=(tile_size, tile_size),
            photometric="rgb",
            compression="jpeg",
            metadata=metadata,
        )
        num_pyramids = _num_pyramids(max(im_height, im_width), tile_size)
        tif.write(
            data,
            subifds=num_pyramids,
            **options0,
            **options,
        )
        lvl_data = data
        for _ in range(num_pyramids):
            lvl_data = lvl_data[::2, ::2, :]
            tif.write(
                lvl_data,
                subfiletype=1,
                **options,
            )


def _write_test_svs_with_axes_YX_dtype_uint16(pth):
    """write a special tiff in svs format with single channel levels and dtype uint16

    author: One-Sixth https://github.com/One-sixth
    reported: https://github.com/bayer-science-for-a-better-life/tiffslide/issues/46
    """

    # fake data
    def gen_im(size_hw):
        while True:
            im = np.full(size_hw, 255, np.uint16)
            yield im

    thumbnail_im = np.zeros([762, 762], dtype=np.uint16)
    label_im = np.zeros([762, 762], dtype=np.uint16)
    macro_im = np.zeros([762, 762], dtype=np.uint16)

    # fake descriptions
    svs_desc = "Aperio Image Library Fake\nABC |AppMag = {mag}|Filename = {filename}|MPP = {mpp}"
    label_desc = "Aperio Image Library Fake\nlabel {W}x{H}"
    macro_desc = "Aperio Image Library Fake\nmacro {W}x{H}"

    tile_hw = (512, 512)
    # multi resolution
    multi_hw = [(10240, 10240), (5120, 5120), (2560, 2560)]
    mpp = 0.25
    mag = 40
    filename = "ASD"
    resolution_kw = {
        "resolution": (10000 / mpp, 10000 / mpp),
        "resolutionunit": "CENTIMETER",
    }

    # write to svs format
    with tifffile.TiffWriter(pth, bigtiff=True) as tif:
        kwargs = {
            "subifds": 0,
            "photometric": "MINISBLACK",
            "compression": APERIO_JP2000_RGB,
            "dtype": np.uint16,
            "metadata": None,
        }

        # write level 0
        tif.write(
            data=gen_im(tile_hw),
            shape=multi_hw[0],
            tile=tile_hw[::-1],
            description=svs_desc.format(mag=mag, filename=filename, mpp=mpp),
            **resolution_kw,
            **kwargs,
        )
        # write thumbnail image
        tif.write(data=thumbnail_im, description="", **kwargs)

        # write level 1 to N
        for hw in multi_hw[1:]:
            tif.write(
                data=gen_im(tile_hw),
                shape=hw,
                tile=tile_hw[::-1],
                description="",
                **resolution_kw,
                **kwargs,
            )

        # write label
        tif.write(
            data=label_im,
            subfiletype=1,
            description=label_desc.format(W=label_im.shape[1], H=label_im.shape[0]),
            **kwargs,
        )
        # write marco
        tif.write(
            data=macro_im,
            subfiletype=9,
            description=macro_desc.format(W=macro_im.shape[1], H=macro_im.shape[0]),
            **kwargs,
        )


def _smooth_image(size_hw, seed=0):
    """return a non-repetitive rgb image without sharp edges"""
    h, w = size_hw
    y, x = np.mgrid[:h, :w]
    channels = [
        127 + 100 * np.sin(x / (17 + 3 * c) + seed) * np.cos(y / (23 - 2 * c) + c)
        for c in range(3)
    ]
    return np.stack(channels, axis=-1).astype(np.uint8)


SCN_NM_PER_PX = 500
SCN_SIZE = (1024, 1280)  # width, height
# x, y, width, height of the scanned regions
SCN_REGIONS = [(96, 160, 256, 384), (512, 640, 320, 256)]

_SCN_IMAGE = """
<image name="image_{idx}" uuid="{idx}">
  <creationDate>2022-01-02T03:04:05.67Z</creationDate>
  <device model="Leica SCN400;Leica SCN" version="1.4.0.9691"/>
  <pixels sizeX="{px_w}" sizeY="{px_h}">{dimensions}</pixels>
  <view sizeX="{w}" sizeY="{h}" offsetX="{x}" offsetY="{y}"/>
  <scanSettings>
    <objectiveSettings><objective>{objective}</objective></objectiveSettings>
    <illuminationSettings>
      <numericalAperture>0.4</numericalAperture>
      <illuminationSource>{illumination}</illuminationSource>
    </illuminationSettings>
  </scanSettings>
</image>"""


def _write_test_scn(
    pth, *, regions=SCN_REGIONS, illumination=(), macro=True, channels=None
):
    """write a leica scn file with a macro image and multiple scanned regions

    Images are brightfield, unless a different `illumination` is provided for
    the first regions. They are RGB, unless `channels` is provided, which stores
    every channel as a separate page.
    """
    images = [((0, 0, *SCN_SIZE), [16, 32], 1, "brightfield")] if macro else []
    images += [
        (
            region,
            [1, 4],
            20,
            illumination[i] if i < len(illumination) else "brightfield",
        )
        for i, region in enumerate(regions)
    ]

    pages = []
    xml_images = []
    for idx, ((x, y, w, h), downsamples, objective, source) in enumerate(images):
        data = _smooth_image((h, w), seed=idx)
        dimensions = []
        for c in range(channels or 1):
            for r, ds in enumerate(downsamples):
                level = data[::ds, ::ds]
                dimensions.append(
                    f'<dimension sizeX="{level.shape[1]}" sizeY="{level.shape[0]}"'
                    f' r="{r}" c="{c}" ifd="{len(pages)}"/>'
                )
                pages.append(level[..., c] if channels else level)
        nm = SCN_NM_PER_PX
        xml_images.append(
            _SCN_IMAGE.format(
                idx=idx,
                px_w=w // downsamples[0],
                px_h=h // downsamples[0],
                dimensions="".join(dimensions),
                x=x * nm,
                y=y * nm,
                w=w * nm,
                h=h * nm,
                objective=objective,
                illumination=source,
            )
        )
    description = (
        '<?xml version="1.0"?>'
        '<scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01">'
        '<collection name="slide" uuid="0"'
        f' sizeX="{SCN_SIZE[0] * SCN_NM_PER_PX}"'
        f' sizeY="{SCN_SIZE[1] * SCN_NM_PER_PX}">'
        f"<barcode>MTIzNA==</barcode>{''.join(xml_images)}"
        "</collection></scn>"
    )
    with tifffile.TiffWriter(pth, bigtiff=True) as tif:
        for idx, page in enumerate(pages):
            tif.write(
                page,
                tile=(64, 64),
                photometric="minisblack" if channels else "rgb",
                compression="deflate",
                resolution=(20_000, 20_000),
                resolutionunit="CENTIMETER",
                description=description if idx == 0 else None,
                metadata=None,
            )


@pytest.fixture(scope="session")
def scn_file(tmp_path_factory):
    pth = tmp_path_factory.mktemp("test_scn").joinpath("test.scn")
    _write_test_scn(pth)
    yield pth


NDPI_SIZE = (1024, 640)  # width, height
NDPI_TILE = (128, 8)


def _write_test_ndpi(pth):
    """write a ndpi file with two levels

    The first level consists of tiles that are separated by restart markers. The
    file is written manually, because ndpi files are tiffs with 64-bit offsets.
    """
    data = _smooth_image(NDPI_SIZE[::-1])
    out = io.BytesIO()
    out.write(b"II*\0" + bytes(8))
    offset_position = 4  # of the offset to the next directory

    for downsample in (1, 4):
        level = data[::downsample, ::downsample]
        kwargs = {}
        if downsample == 1:
            kwargs["restart_marker_blocks"] = NDPI_TILE[0] // 8
        with io.BytesIO() as f:
            Image.fromarray(level).save(
                f, "JPEG", quality=95, subsampling="4:4:4", **kwargs
            )
            jpeg = f.getvalue()

        jpeg_offset = out.tell()
        out.write(jpeg)
        resolution = struct.pack("<II", 20_000, downsample)
        # tag, type, count, value
        tags = [
            (256, "I", 1, level.shape[1]),
            (257, "I", 1, level.shape[0]),
            (258, "H", 3, struct.pack("<HHH", 8, 8, 8)),
            (259, "H", 1, 7),
            (262, "H", 1, 6),
            (271, "s", 10, b"Hamamatsu\0"),
            (272, "s", 11, b"NanoZoomer\0"),
            (273, "I", 1, jpeg_offset),
            (277, "H", 1, 3),
            (278, "I", 1, level.shape[0]),
            (279, "I", 1, len(jpeg)),
            (282, "R", 1, resolution),
            (283, "R", 1, resolution),
            (296, "H", 1, 3),
            (530, "H", 2, (1 << 16) + 1),
            (65420, "I", 1, 1),
            (65421, "f", 1, struct.unpack("<I", struct.pack("<f", 20 / downsample))[0]),
            (65422, "i", 1, 0),
            (65423, "i", 1, 0),
            (65424, "i", 1, 0),
        ]
        if downsample == 1:
            if b"\xff\xdd" not in jpeg:
                pytest.skip("restart markers require a newer version of pillow")
            scan = jpeg.index(b"\xff\xda") + 2
            start = scan + int.from_bytes(jpeg[scan : scan + 2], "big")
            markers = re.finditer(rb"\xff[\xd0-\xd7]", jpeg[start:])
            starts = [start] + [start + m.end() for m in markers]
            starts_bytes = struct.pack(f"<{len(starts)}I", *starts)
            tags.append((65426, "I", len(starts), starts_bytes))

        dtypes = {"s": 2, "H": 3, "I": 4, "R": 5, "i": 9, "f": 11}
        entries = []
        for tag, dtype, count, value in tags:
            if isinstance(value, bytes):
                out.write(bytes(out.tell() % 2))
                offset = out.tell()
                out.write(value)
                value = offset
            entries.append(struct.pack("<HHII", tag, dtypes[dtype], count, value))

        out.write(bytes(out.tell() % 2))
        directory = out.tell()
        out.seek(offset_position)
        out.write(struct.pack("<Q", directory))
        out.seek(directory)
        out.write(struct.pack("<H", len(entries)) + b"".join(entries))
        offset_position = out.tell()
        # next directory, and the upper 32 bits of all values
        out.write(bytes(8 + 4 * len(entries)))

    pathlib.Path(pth).write_bytes(out.getvalue())


@pytest.fixture(scope="session")
def ndpi_file(tmp_path_factory):
    pth = tmp_path_factory.mktemp("test_ndpi").joinpath("test.ndpi")
    _write_test_ndpi(pth)
    yield pth


BIF_FRAME = (128, 96)  # width, height
# rows, columns, start row, start column, x, y (from the bottom of the slide)
BIF_AREAS = [(4, 5, 0, 0, 0, 150), (2, 3, 4, 2, 260, 0)]


def _write_test_bif(
    pth, *, overlap=(16, 8), areas=BIF_AREAS, direction="RIGHT", tile_info=True
):
    """write a ventana bif file with overlapping tiles and return level 0

    In contrast to real files, overlapping parts of the frames are identical. Unless
    direction is "LEFT", which is only used by the DP 200 scanner, every second
    overlap differs from `overlap` but has no confidence.
    """
    width, height = BIF_FRAME
    dx, dy = width - overlap[0], height - overlap[1]

    # calculate the position of the areas from the top of the slide
    tops = [y + (rows - 1) * dy + height for rows, _, _, _, _, y in areas]
    grid_rows = max(rows + row for rows, _, row, _, _, _ in areas)
    grid_columns = max(columns + column for _, columns, _, column, _, _ in areas)
    slide_width = max(
        x + (columns - 1) * dx + width for _, columns, _, _, x, _ in areas
    )
    slide = _smooth_image((max(tops), slide_width))
    scanned = np.zeros(slide.shape[:2], dtype=bool)
    tiles = np.full((grid_rows * height, grid_columns * width, 3), 200, dtype="uint8")

    infos, origins = [], []
    for idx, (rows, columns, start_row, start_column, x, _) in enumerate(areas):
        y = max(tops) - tops[idx]
        for row, column in np.ndindex(rows, columns):
            y0, x0 = y + row * dy, x + column * dx
            frame = np.s_[y0 : y0 + height, x0 : x0 + width]
            ty, tx = (start_row + row) * height, (start_column + column) * width
            tiles[ty : ty + height, tx : tx + width] = slide[frame]
            scanned[frame] = True

        def tile_number(row, column, rows=rows, columns=columns):
            """tiles are numbered from the bottom left in alternating directions"""
            row = rows - 1 - row
            return row * columns + (columns - 1 - column if row % 2 else column) + 1

        joints = []
        for row, column in np.ndindex(rows, columns):
            if column:
                tile = tile_number(row, column - 1), tile_number(row, column)
                joints.append((direction, *tile, overlap[0], 0))
            if row:
                tile = tile_number(row, column), tile_number(row - 1, column)
                joints.append(("UP", *tile, 0, overlap[1]))
        infos.append(
            f'<ImageInfo AOIScanned="1" AOIIndex="{idx}" NumRows="{rows}"'
            f' NumCols="{columns}" Width="{width}" Height="{height}"'
            f' Pos-X="{x}" Pos-Y="{areas[idx][5]}">'
        )
        for i, (name, tile1, tile2, overlap_x, overlap_y) in enumerate(joints):
            ignored = 3 * (i % 2) if direction == "RIGHT" else 0
            infos.append(
                f'<TileJointInfo Confidence="{0 if ignored else 98}"'
                f' Direction="{name}" Tile1="{tile1}" Tile2="{tile2}"'
                f' OverlapX="{overlap_x + ignored}" OverlapY="{overlap_y + ignored}"/>'
            )
        infos.append("</ImageInfo>")
        origins.append(
            f'<AOI{idx} OriginX="{start_column * width}" OriginY="{start_row * height}"/>'
        )
    iscan = '<iScan Magnification="40" ScanRes="0.25" ScannerModel="iScan" Empty=""/>'
    encode_info = (
        f"<EncodeInfo><SlideStitchInfo>{''.join(infos)}</SlideStitchInfo>"
        f"<AoiOrigin>{''.join(origins)}</AoiOrigin></EncodeInfo>"
    )

    with tifffile.TiffWriter(pth, bigtiff=True) as tif:
        kwargs = dict(photometric="rgb", metadata=None)
        tif.write(
            _smooth_image((60, 20)),
            description="Label_Image",
            extratags=[(700, "B", len(iscan), iscan.encode(), True)],
            **kwargs,
        )
        for level in range(4):
            ds = 2**level
            h, w, c = tiles.shape
            data = tiles.reshape(h // ds, ds, w // ds, ds, c).mean(axis=(1, 3))
            extratags = [(700, "B", len(encode_info), encode_info.encode(), True)]
            tif.write(
                np.rint(data).astype("uint8"),
                tile=(height, width),
                description=f"level={level} mag={40 / ds:g} quality=95",
                extratags=extratags if level == 0 and tile_info else [],
                **kwargs,
            )
    slide[~scanned] = 0
    return slide


MRXS_IMAGE = 64, 48  # width, height
MRXS_SLIDE_ID = "0123456789ABCDEF"
MRXS_BACKGROUND = 240, 230, 220
MRXS_LEVELS = 4


def _write_test_mrxs(
    pth, *, positions="compressed", overlap=8, image_format="PNG", first_concat=0
):
    """write a mirax slide with 4x4 photos, and return the arrays of all levels

    Photos are divided into 2x2 images. If `positions` is None, they are on a regular
    grid. One photo in the middle is missing. Neighboring photos have a different
    brightness.
    """
    width, height = MRXS_IMAGE
    photos, divisions = 4, 2
    images = photos * divisions
    photo_w, photo_h = width * divisions, height * divisions

    # all positions can be divided by 8 to be at a full pixel in all levels
    rng = np.random.default_rng(0)
    xy = np.stack(np.meshgrid(np.arange(photos), np.arange(photos)), axis=-1)
    xy = xy.reshape(-1, 2) * [photo_w - overlap, photo_h - overlap]
    if positions is not None:
        xy[1:] += rng.choice([0, 8], size=(len(xy) - 1, 2)) * (xy[1:] == 0)
        xy[1:] -= rng.choice([0, 8], size=(len(xy) - 1, 2)) * (xy[1:] > 8)
    missing = 6
    # number of the smallest possible images in an image of level 0
    concat0 = 2**first_concat

    slide_w = photos * photo_w - (photos - 1) * overlap
    slide_h = photos * photo_h - (photos - 1) * overlap
    slide = _smooth_image((slide_h, slide_w))
    # images are stored next to each other without overlaps
    camera = np.zeros((photos * photo_h, photos * photo_w, 3), dtype="uint8")
    camera[:] = MRXS_BACKGROUND
    levels = [
        np.full((slide_h // 2**lvl, slide_w // 2**lvl, 3), MRXS_BACKGROUND, "uint8")
        for lvl in range(MRXS_LEVELS)
    ]

    def downsample(arr, lvl):
        ds = 2**lvl
        h, w, c = arr.shape
        arr = arr.reshape(h // ds, ds, w // ds, ds, c).mean(axis=(1, 3))
        return np.rint(arr).astype("uint8")

    for i, (x, y) in enumerate(xy):
        if i == missing:
            continue
        photo = slide[y : y + photo_h, x : x + photo_w] + np.uint8(i % 3 * 10)
        row, column = divmod(i, photos)
        cy, cx = row * photo_h, column * photo_w
        camera[cy : cy + photo_h, cx : cx + photo_w] = photo
        for lvl, level in enumerate(levels[1:], start=1):
            tile = downsample(photo, lvl)
            y0, x0 = y // 2**lvl, x // 2**lvl
            level[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]] = tile
    # images at the bottom right are on top
    for row, column in np.ndindex(images, images):
        i = (row // divisions) * photos + column // divisions
        if i != missing:
            x0, y0 = xy[i] + [column % divisions * width, row % divisions * height]
            image = camera[row * height :, column * width :][:height, :width]
            levels[0][y0 : y0 + height, x0 : x0 + width] = image

    # --- data files ---
    data_files = [bytearray(b"header"), bytearray(b"other header")]

    def add_data(data):
        file = len(data_files[0]) > len(data_files[1])
        offset = len(data_files[file])
        data_files[file] += data
        return offset, len(data), int(file)

    def encode(arr, codec=image_format):
        if codec == "PNG":
            return png_encode(arr)
        buffer = io.BytesIO()
        Image.fromarray(arr).save(buffer, format=codec[:4].rstrip("2"), quality=95)
        return buffer.getvalue()

    level_entries = []
    for lvl in range(MRXS_LEVELS):
        entries = []
        arr = downsample(camera, lvl)
        for row, column in np.ndindex(images >> lvl, images >> lvl):
            photo = (row // divisions) * photos + column // divisions
            if lvl <= 1 and (photo if lvl == 0 else row * photos + column) == missing:
                continue
            tile = arr[row * height :, column * width :][:height, :width]
            index = (row * images * concat0 + column) * 2**lvl * concat0
            entries.append((index, *add_data(encode(tile))))
        level_entries.append(entries)

    records = {
        "ScanDataLayer_SlideThumbnail": encode(_smooth_image((50, 30), 1), "JPEG"),
        "ScanDataLayer_Unused": b"unused",
        "ScanDataLayer_SlideBarcode": encode(_smooth_image((20, 30), 2), "JPEG"),
        "ScanDataLayer_SlidePreview": encode(_smooth_image((40, 30), 3), "JPEG"),
    }
    names = [("Scan data layer", list(records))]
    if positions is not None:
        dtype = [("flag", "u1"), ("x", "<i4"), ("y", "<i4")]
        buffer = np.zeros(len(xy), dtype=dtype)
        buffer["x"], buffer["y"] = xy.T
        buffer[missing] = 0
        if positions == "compressed":
            names.append(("StitchingIntensityLayer", ["Level"]))
            records["positions"] = zlib.compress(buffer.tobytes())
        else:
            names.append(("VIMSLIDE_POSITION_BUFFER", ["default"]))
            records["positions"] = buffer.tobytes()

    # --- index file ---
    index = bytearray(b"01.02" + MRXS_SLIDE_ID.encode())
    root = len(index)

    def add_ints(*values):
        offset = len(index)
        index.extend(struct.pack(f"<{len(values)}i", *values))
        return offset

    add_ints(0, 0)
    level_pointers = []
    for entries in level_entries:
        # distribute the entries to two pages
        half = (len(entries) + 1) // 2
        next_page = len(index) + 4 * (2 + 4 * half)
        page1 = add_ints(half, next_page, *sum(entries[:half], ()))
        add_ints(len(entries) - half, 0, *sum(entries[half:], ()))
        level_pointers.append(add_ints(0, page1))
    record_pointers = []
    for data in records.values():
        page = add_ints(1, 0, 0, 0, *add_data(data))
        record_pointers.append(add_ints(0, page))
    struct.pack_into(
        "<2i", index, root, add_ints(*level_pointers), add_ints(*record_pointers)
    )

    # --- Slidedat.ini ---
    ini = [
        "[GENERAL]",
        f"SLIDE_ID = {MRXS_SLIDE_ID}",
        f"IMAGENUMBER_X = {images * concat0}",
        f"IMAGENUMBER_Y = {images * concat0}",
        "OBJECTIVE_MAGNIFICATION = 20",
        f"CameraImageDivisionsPerSide = {divisions * concat0}",
        "[HIERARCHICAL]",
        "INDEXFILE = Index.dat",
        "HIER_COUNT = 1",
        f"NONHIER_COUNT = {len(names)}",
        "HIER_0_NAME = Slide zoom level",
        f"HIER_0_COUNT = {MRXS_LEVELS}",
    ]
    for lvl in range(MRXS_LEVELS):
        ini.append(f"HIER_0_VAL_{lvl}_SECTION = LAYER_0_LEVEL_{lvl}_SECTION")
    for i, (name, values) in enumerate(names):
        ini += [f"NONHIER_{i}_NAME = {name}", f"NONHIER_{i}_COUNT = {len(values)}"]
        for j, value in enumerate(values):
            ini.append(f"NONHIER_{i}_VAL_{j} = {value}")
            ini.append(f"NONHIER_{i}_VAL_{j}_SECTION = NONHIER_{i}_LEVEL_{j}_SECTION")
    r, g, b = MRXS_BACKGROUND
    for lvl in range(MRXS_LEVELS):
        ini += [
            f"[LAYER_0_LEVEL_{lvl}_SECTION]",
            f"IMAGE_FILL_COLOR_BGR = {b << 16 | g << 8 | r}",
            f"MICROMETER_PER_PIXEL_X = {0.5 * 2**lvl}",
            f"MICROMETER_PER_PIXEL_Y = {0.25 * 2**lvl}",
            f"DIGITIZER_WIDTH = {width}",
            f"DIGITIZER_HEIGHT = {height}",
            f"OVERLAP_X = {overlap / 2**lvl:g}",
            f"OVERLAP_Y = {overlap / 2**lvl:g}",
            f"IMAGE_CONCAT_FACTOR = {1 if lvl else first_concat}",
            f"IMAGE_FORMAT = {image_format}",
        ]
    for j, key in enumerate(["THUMBNAIL", None, "BARCODE", "PREVIEW"]):
        if key:
            ini.append(f"[NONHIER_0_LEVEL_{j}_SECTION]")
            ini.append(f"{key}_IMAGE_TYPE = JPEG")
    ini += ["[DATAFILE]", f"FILE_COUNT = {len(data_files)}"]
    ini += [f"FILE_{i} = Data{i:04d}.dat" for i in range(len(data_files))]

    directory = pth.with_suffix("")
    directory.mkdir()
    for i, data in enumerate(data_files):
        directory.joinpath(f"Data{i:04d}.dat").write_bytes(data)
    directory.joinpath("Index.dat").write_bytes(index)
    directory.joinpath("Slidedat.ini").write_bytes(
        b"\xef\xbb\xbf" + "\r\n".join(ini).encode()
    )
    # the main file is a small image of the slide
    pth.write_bytes(encode(levels[-1], "JPEG"))
    return levels


VMS_COLUMNS = 256, 128  # width of the images
VMS_ROWS = 160, 128
VMS_TILE_WIDTH = 64


def _write_test_vms(pth, *, subsampling="4:4:4", optimisation_file=True):
    """write a hamamatsu vms slide with 2x2 images, and return level 0"""
    mcu_width = 8 if subsampling == "4:4:4" else 16

    def encode(arr, tile_width=VMS_TILE_WIDTH):
        buffer = io.BytesIO()
        Image.fromarray(arr).save(
            buffer,
            "JPEG",
            quality=95,
            subsampling=subsampling,
            restart_marker_blocks=tile_width // mcu_width,
            comment=b"a comment\0ignored",
        )
        if b"\xff\xdd" not in buffer.getvalue():
            pytest.skip("restart markers require a newer version of pillow")
        return buffer.getvalue()

    slide = _smooth_image((sum(VMS_ROWS), sum(VMS_COLUMNS)))
    keys = {
        "NoLayers": "1",
        "NoJpegColumns": str(len(VMS_COLUMNS)),
        "NoJpegRows": str(len(VMS_ROWS)),
    }
    row_offsets = []
    for row, height in enumerate(VMS_ROWS):
        for column, width in enumerate(VMS_COLUMNS):
            y, x = sum(VMS_ROWS[:row]), sum(VMS_COLUMNS[:column])
            jpeg = encode(slide[y : y + height, x : x + width])
            name = f"{pth.stem}({column},{row}).jpg"
            pth.with_name(name).write_bytes(jpeg)
            suffix = f"({column},{row})" if row or column else ""
            keys[f"ImageFile{suffix}"] = name

            scan = jpeg.index(b"\xff\xda") + 2
            start = scan + int.from_bytes(jpeg[scan : scan + 2], "big")
            markers = re.finditer(rb"\xff[\xd0-\xd7]", jpeg[start:])
            starts = [start] + [start + m.end() for m in markers]
            row_offsets.extend(starts[:: width // VMS_TILE_WIDTH])

    keys["MapFile"] = f"{pth.stem}_map.jpg"
    pth.with_name(keys["MapFile"]).write_bytes(encode(slide[::4, ::4], 32))
    keys["MacroImage"] = f"{pth.stem}_macro.jpg"
    pth.with_name(keys["MacroImage"]).write_bytes(
        encode(_smooth_image((40, 80), 1), 80)
    )
    if optimisation_file:
        keys["OptimisationFile"] = f"{pth.stem}.opt"
        data = b"".join(struct.pack("<5q", o, 0, 0, 0, 0) for o in row_offsets[:-1])
        pth.with_name(keys["OptimisationFile"]).write_bytes(data)
    keys |= {
        "PhysicalWidth": str(500 * slide.shape[1]),
        "PhysicalHeight": str(250 * slide.shape[0]),
        "SourceLens": "40",
    }
    lines = ["[Virtual Microscope Specimen]", *(f"{k}={v}" for k, v in keys.items())]
    pth.write_bytes("\r\n".join(lines).encode())
    return slide


DICOM_TILE = 64, 48  # width, height
DICOM_SERIES_UID = "1.2.826.0.1.3680043.8.498.1"
DICOM_SPARSE_TILE = 1, 2  # row and column of the missing tile


def _write_test_dicom(
    directory,
    *,
    encoding="jpeg",
    offset_table="basic",
    fragments=1,
    parts=1,
    sparse=False,
    focal_planes=1,
):
    """write the files of a dicom slide, and return level 0"""
    import pydicom
    from pydicom.encaps import encapsulate
    from pydicom.encaps import encapsulate_extended

    syntax, photometric = {
        "raw": (pydicom.uid.ExplicitVRLittleEndian, "RGB"),
        "raw-implicit": (pydicom.uid.ImplicitVRLittleEndian, "RGB"),
        "raw-planar": (pydicom.uid.ExplicitVRLittleEndian, "RGB"),
        "jpeg": (pydicom.uid.JPEGBaseline8Bit, "YBR_FULL_422"),
        "jpeg2000": (pydicom.uid.JPEG2000Lossless, "YBR_RCT"),
        "jpeg2000-ycbcr": (pydicom.uid.JPEG2000Lossless, "YBR_FULL"),
    }[encoding]
    tile_width, tile_height = DICOM_TILE
    slide = _smooth_image((300, 200))

    def encode(tile):
        if encoding == "raw-planar":
            return np.moveaxis(tile, -1, 0).tobytes()
        if encoding.startswith("raw"):
            return tile.tobytes()
        if encoding == "jpeg":
            buffer = io.BytesIO()
            Image.fromarray(tile).save(buffer, "JPEG", quality=95, subsampling="4:4:4")
            return buffer.getvalue()
        if encoding == "jpeg2000-ycbcr":
            tile = np.array(Image.fromarray(tile).convert("YCbCr"))
        return jpeg2k_encode(
            tile, level=0, codecformat="J2K", mct=encoding == "jpeg2000"
        )

    def write(name, arr, image_type, spacing=1, is_level=True):
        height, width, _ = arr.shape
        size_w, size_h = DICOM_TILE if is_level else (width, height)
        rows, columns = -(-height // size_h), -(-width // size_w)
        padded = np.zeros((rows * size_h, columns * size_w, 3), dtype="uint8")
        padded[:height, :width] = arr
        frames, positions = [], []
        for plane, row, column in np.ndindex(focal_planes, rows, columns):
            if sparse and is_level and (row, column) == DICOM_SPARSE_TILE:
                continue
            y, x = row * size_h, column * size_w
            tile = padded[y : y + size_h, x : x + size_w]
            if plane != focal_planes // 2:
                tile = 255 - tile
            frames.append(encode(tile))
            positions.append((y + 1, x + 1))

        ds = pydicom.Dataset()
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = syntax
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.77.1.6"
        ds.StudyInstanceUID = pydicom.uid.generate_uid()
        ds.SeriesInstanceUID = DICOM_SERIES_UID
        ds.PatientName = "Test^Patient"
        ds.Modality = "SM"
        ds.BarcodeValue = "1234"
        ds.ImageType = image_type
        ds.TotalPixelMatrixColumns, ds.TotalPixelMatrixRows = width, height
        ds.Columns, ds.Rows = size_w, size_h
        ds.TotalPixelMatrixFocalPlanes = focal_planes
        ds.NumberOfOpticalPaths = 1
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = photometric
        ds.PlanarConfiguration = int(encoding == "raw-planar")
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 8, 8, 7
        ds.PixelRepresentation = 0
        ds.DimensionOrganizationType = "TILED_SPARSE" if sparse else "TILED_FULL"

        measures = pydicom.Dataset()
        measures.PixelSpacing = [0.00025 * spacing, 0.0005 * spacing]
        groups = pydicom.Dataset()
        groups.PixelMeasuresSequence = [measures]
        ds.SharedFunctionalGroupsSequence = [groups]
        optical_path = pydicom.Dataset()
        optical_path.ObjectiveLensPower = 20
        optical_path.ICCProfile = b"not a real profile"
        ds.OpticalPathSequence = [optical_path]

        parts_ = min(parts, len(frames))
        if parts_ > 1:
            ds.ConcatenationUID = pydicom.uid.generate_uid()
            ds.SOPInstanceUIDOfConcatenationSource = pydicom.uid.generate_uid()
            ds.InConcatenationTotalNumber = parts_
        for part, indices in enumerate(np.array_split(np.arange(len(frames)), parts_)):
            part_frames = [frames[i] for i in indices]
            uid = pydicom.uid.generate_uid()
            ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = uid
            ds.NumberOfFrames = len(part_frames)
            if parts_ > 1:
                ds.InConcatenationNumber = part + 1
                ds.ConcatenationFrameOffsetNumber = int(indices[0])
            if sparse:
                ds.PerFrameFunctionalGroupsSequence = []
                for i in indices:
                    position = pydicom.Dataset()
                    position.RowPositionInTotalImagePixelMatrix = positions[i][0]
                    position.ColumnPositionInTotalImagePixelMatrix = positions[i][1]
                    groups = pydicom.Dataset()
                    groups.PlanePositionSlideSequence = [position]
                    ds.PerFrameFunctionalGroupsSequence.append(groups)
            if encoding.startswith("raw"):
                ds.PixelData = b"".join(part_frames)
            elif offset_table == "extended":
                (
                    ds.PixelData,
                    ds.ExtendedOffsetTable,
                    ds.ExtendedOffsetTableLengths,
                ) = encapsulate_extended(part_frames)
            else:
                ds.PixelData = encapsulate(
                    part_frames,
                    fragments_per_frame=fragments,
                    has_bot=offset_table == "basic",
                )
            ds["PixelData"].VR = "OW" if encoding == "raw-implicit" else "OB"
            # the last part is found first
            pth = directory / f"{name}_{parts_ - part}.dcm"
            ds.save_as(pth, enforce_file_format=True)

    level1 = slide.reshape(150, 2, 100, 2, 3).mean(axis=(1, 3)).astype("uint8")
    write("level0", slide, ["ORIGINAL", "PRIMARY", "VOLUME", "NONE"])
    resampled = ["DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"]
    write("a_level1", level1, resampled, spacing=2)
    for i, name in enumerate(["LABEL", "OVERVIEW"], start=1):
        image_type = ["ORIGINAL", "PRIMARY", name, "NONE"]
        arr = _smooth_image((40, 30 * i), i)
        write(name.lower(), arr, image_type, is_level=False)
    directory.joinpath("other.txt").write_text("not a dicom file")
    return slide


def _write_test_jpg(
    pth: os.PathLike[str],
    size: tuple[int, int],
):
    arr = np.random.randint(0, 255, size=(size[0], size[1], 3), dtype=np.uint8)
    imwrite(pth, arr)


@pytest.fixture(scope="session")
def jpg_file(tmp_path_factory):
    jpg_pth = tmp_path_factory.mktemp("test_images").joinpath("test.jpg")
    _write_test_jpg(jpg_pth, (1024, 1024))
    yield jpg_pth


@pytest.fixture(scope="session", params=_wsi_files())
def wsi_file(request, tmp_path_factory):
    """download the smallest aperio test image svs or use local"""
    if request.param == TestImageType.DOWNLOAD_SMALLEST_CMU:
        small_image = "CMU-1-Small-Region.svs"
        small_image_md5 = "1ad6e35c9d17e4d85fb7e3143b328efe"
        data_dir = pathlib.Path(__file__).parent / "data"

        data_dir.mkdir(parents=True, exist_ok=True)
        img_fn = data_dir / small_image

        if not img_fn.is_file():
            _download_test_image(small_image, small_image_md5, img_fn)

        if md5(img_fn) != small_image_md5:  # pragma: no cover
            img_fn.unlink()
            pytest.fail("incorrect md5")

    elif request.param == TestImageType.GENERATE_PYRAMIDAL_IMG:
        img_fn = tmp_path_factory.mktemp("_generated_test_tiffs").joinpath(
            "_small_pyramid.tiff"
        )
        _write_test_tiff(img_fn, (4096, 4096))

    elif request.param == TestImageType.GENERATE_PYRAMIDAL_1CH_16B_SVS:
        img_fn = tmp_path_factory.mktemp("_generated_test_tiffs").joinpath(
            "_small_pyramid_2.svs"
        )
        _write_test_svs_with_axes_YX_dtype_uint16(img_fn)

    else:
        img_fn = request.param

    yield img_fn.absolute()


@pytest.fixture()
def small_multilevel_img(tmp_path):
    # small_multilevel_img is a 3 level 48x48 tile-size image
    # with a size that causes the smaller level sizes to have
    # slightly different downsamples when calculated from sizes
    # alone.
    import tifffile

    pth = tmp_path.joinpath("small_multilevel.tiff")

    size = (480, 370, 3)
    tile_size = 48
    data = np.ones(size, dtype="uint8")

    for iy, y in enumerate(range(0, size[0], tile_size)):
        for ix, x in enumerate(range(0, size[1], tile_size)):
            val = (iy + ix) % 2
            data[y : y + tile_size, x : x + tile_size] = 100 * (val + 1)

    # (46000, 32914), (11500, 8228)

    with tifffile.TiffWriter(pth, bigtiff=False, ome=True) as tif:
        im_height, im_width, _ = size
        options0 = {}
        metadata = {
            "PhysicalSizeX": 0.5,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": 0.5,
            "PhysicalSizeYUnit": "µm",
        }
        options0["resolution"] = (2.0, 2.0)
        options0["resolutionunit"] = "MICROMETER"
        options = dict(
            tile=(tile_size, tile_size),
            photometric="rgb",
            metadata=metadata,
        )
        if tuple(map(int, tifffile.__version__.split("."))) > (2022, 5, 4):
            options["compression"] = "jpeg"
            options["compressionargs"] = {"level": 100}
        else:
            options["compression"] = "jpeg", 100

        tif.write(
            data,
            subifds=2,
            **options0,
            **options,
        )
        lvl_data = data
        for _ in range(2):
            lvl_data = lvl_data[::4, ::4, :]
            tif.write(
                lvl_data,
                subfiletype=1,
                **options,
            )

    yield pth


@pytest.fixture
def wsi_file_urlpath(wsi_file):
    if wsi_file.stat().st_size > 100 * 1024 * 1024:
        pytest.skip("reduce ram usage of tests")
    urlpath = f"memory://{wsi_file.name}"
    fs: fsspec.AbstractFileSystem = fsspec.get_filesystem_class("memory")()
    of = fsspec.open(urlpath, mode="wb")
    with of as f:
        f.write(wsi_file.read_bytes())
    try:
        yield urlpath
    finally:
        fs.rm(wsi_file.name)


@pytest.fixture(scope="session")
def svs_small_props():
    yield {
        'aperio.AppMag': 20,
        'aperio.Date': '12/29/09',
        'aperio.Filename': 'CMU-1',
        'aperio.Filtered': 5,
        'aperio.Focus Offset': 0.0,
        'aperio.Header': 'Aperio Image Library v11.2.1 \r\n'
                         '46000x32914 [42673,5576 2220x2967] (240x240) JPEG/RGB Q=30'
                         ';Aperio Image Library v10.0.51\r\n'
                         '46920x33014 [0,100 46000x32914] (256x256) JPEG/RGB Q=30',
        'aperio.ImageID': 1004486,
        'aperio.Left': 25.691574,
        'aperio.LineAreaXOffset': 0.019265,
        'aperio.LineAreaYOffset': -0.000313,
        'aperio.LineCameraSkew': -0.000424,
        'aperio.MPP': 0.499,
        'aperio.OriginalHeight': 32914,
        'aperio.OriginalWidth': 46000,
        'aperio.Originalheight': 33014,
        'aperio.Parmset': 'USM Filter',
        'aperio.ScanScope ID': 'CPAPERIOCS',
        'aperio.StripeWidth': 2040,
        'aperio.Time': '09:59:15',
        'aperio.Top': 23.449873,
        'aperio.User': 'b414003d-95c6-48b0-9369-8010ed517ba7',
        'tiff.ResolutionUnit': 'inch',
        'tiff.ImageDescription': 'Aperio Image Library v11.2.1 \r\n'
                                 '46000x32914 [42673,5576 2220x2967] (240x240) '
                                 'JPEG/RGB Q=30;Aperio Image Library v10.0.51\r\n'
                                 '46920x33014 [0,100 46000x32914] (256x256) JPEG/RGB '
                                 'Q=30|AppMag = 20|StripeWidth = '
                                 '2040|ScanScope ID = CPAPERIOCS|Filename = '
                                 'CMU-1|Date = 12/29/09|Time = 09:59:15|User = '
                                 'b414003d-95c6-48b0-9369-8010ed517ba7|Parmset = USM '
                                 'Filter|MPP = 0.4990|Left = 25.691574|Top = '
                                 '23.449873|LineCameraSkew = '
                                 '-0.000424|LineAreaXOffset = '
                                 '0.019265|LineAreaYOffset = -0.000313|Focus Offset = '
                                 '0.000000|ImageID = 1004486|OriginalWidth = '
                                 '46920|Originalheight = 33014|Filtered = '
                                 '5|OriginalWidth = 46000|OriginalHeight = 32914',
        'tiffslide.series-index': 0,
        'tiffslide.series-axes': 'YXS',
        'tiffslide.background-color': None,
        'tiffslide.bounds-height': None,
        'tiffslide.bounds-width': None,
        'tiffslide.bounds-x': None,
        'tiffslide.bounds-y': None,
        'tiffslide.comment': 'Aperio Image Library v11.2.1 \r\n'
                             '46000x32914 [42673,5576 2220x2967] (240x240) JPEG/RGB '
                             'Q=30;Aperio Image Library v10.0.51\r\n'
                             '46920x33014 [0,100 46000x32914] (256x256) JPEG/RGB '
                             'Q=30|AppMag = 20|StripeWidth = 2040|ScanScope ID = '
                             'CPAPERIOCS|Filename = CMU-1|Date = 12/29/09|Time = '
                             '09:59:15|User = '
                             'b414003d-95c6-48b0-9369-8010ed517ba7|Parmset = USM '
                             'Filter|MPP = 0.4990|Left = 25.691574|Top = '
                             '23.449873|LineCameraSkew = -0.000424|LineAreaXOffset = '
                             '0.019265|LineAreaYOffset = -0.000313|Focus Offset = '
                             '0.000000|ImageID = 1004486|OriginalWidth = '
                             '46920|Originalheight = 33014|Filtered = 5|OriginalWidth '
                             '= 46000|OriginalHeight = 32914',
        'tiffslide.level[0].downsample': 1.0,
        'tiffslide.level[0].height': 2967,
        'tiffslide.level[0].tile-height': 240,
        'tiffslide.level[0].tile-width': 240,
        'tiffslide.level[0].width': 2220,
        'tiffslide.mpp-x': 0.499,
        'tiffslide.mpp-y': 0.499,
        'tiffslide.objective-power': 20,
        'tiffslide.quickhash-1': '6335ea0e6cc54c2cba64bb265d3c713a50cd84484924e3a9c109558c13521d5c',
        'tiffslide.vendor': 'aperio',
    }  # fmt: skip
