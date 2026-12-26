import numpy as np
import pytest
import zarr

from tiffslide import TiffSlide
from tiffslide._kerchunk import from_kerchunk
from tiffslide._kerchunk import to_kerchunk
from tiffslide._tilestore import Mosaic
from tiffslide._tilestore import TileCache
from tiffslide.tests.conftest import BIF_AREAS
from tiffslide.tests.conftest import BIF_FRAME
from tiffslide.tests.conftest import _write_test_bif


@pytest.fixture(scope="module")
def bif(tmp_path_factory):
    pth = tmp_path_factory.mktemp("bif") / "test.bif"
    level0 = _write_test_bif(pth)
    return pth, level0


def test_properties(bif):
    pth, level0 = bif
    slide = TiffSlide(pth)
    assert slide.dimensions == level0.shape[1::-1]
    assert slide.level_downsamples == (1.0, 2.0, 4.0, 8.0)
    assert list(slide.associated_images) == ["macro"]

    props = slide.properties
    assert props["tiffslide.vendor"] == "ventana"
    assert props["tiffslide.mpp-x"] == props["tiffslide.mpp-y"] == 0.25
    assert props["tiffslide.objective-power"] == 40
    assert {k: v for k, v in props.items() if k.startswith("ventana.")} == {
        "ventana.Magnification": "40",
        "ventana.ScanRes": "0.25",
        "ventana.ScannerModel": "iScan",
    }
    # like in openslide, this doesn't include the offset of the area
    region1 = [props[f"tiffslide.region[1].{n}"] for n in ("x", "y", "width", "height")]
    assert region1 == [2 * 112, 4 * 88, 2 * 112 + 128, 88 + 96]


def test_read_stitched(bif):
    pth, level0 = bif
    slide = TiffSlide(pth)
    np.testing.assert_array_equal(
        slide.read_region((0, 0), 0, slide.dimensions, as_array=True), level0
    )
    np.testing.assert_array_equal(
        slide.read_region((101, 203), 0, (150, 130), as_array=True),
        level0[203:333, 101:251],
    )

    # positions of the frames are not rounded in this level
    h, w, c = level0.shape
    expected = level0.reshape(h // 2, 2, w // 2, 2, c).mean(axis=(1, 3))
    level1 = slide.read_region((0, 0), 1, slide.level_dimensions[1], as_array=True)
    assert np.abs(level1 - expected).max() <= 1


def test_read_without_stitching(bif):
    pth, _ = bif
    slide = TiffSlide(pth, series=0)
    baseline = slide.ts_tifffile.series[0]
    assert slide.dimensions == baseline.shape[1::-1]
    np.testing.assert_array_equal(
        slide.read_region((0, 0), 0, slide.dimensions, as_array=True),
        baseline.asarray(),
    )
    # stitched slides can't be kerchunked
    kc = to_kerchunk(slide, urlpath=pth)
    assert from_kerchunk(kc).dimensions == slide.dimensions
    with pytest.raises(NotImplementedError, match="series=0"):
        to_kerchunk(TiffSlide(pth), urlpath=pth)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"tile_info": False}, id="no-metadata"),
        pytest.param({"overlap": (0, 0), "areas": [(4, 5, 0, 0, 0, 0)]}, id="regular"),
    ],
)
def test_stitching_not_required(tmp_path, kwargs):
    pth = tmp_path / "test.bif"
    _write_test_bif(pth, **kwargs)
    slide = TiffSlide(pth)
    assert "tiffslide.series-stitched" not in slide.properties
    assert slide.dimensions == slide.ts_tifffile.series[0].shape[1::-1]


def test_dp200(tmp_path):
    """only some columns overlap, and positions are relative to the glass slide"""
    pth = tmp_path / "test.bif"
    width, height = BIF_FRAME
    # one area with the same overlap for all columns and rows
    level0 = _write_test_bif(
        pth, areas=[(2, 3, 0, 0, 0, 0)], overlap=(16, 10), direction="LEFT"
    )
    data = pth.read_bytes()
    pth.write_bytes(data.replace(b'Pos-X="0"', b'Pos-X="9"'))
    slide = TiffSlide(pth)
    np.testing.assert_array_equal(
        slide.read_region((0, 0), 0, slide.dimensions, as_array=True), level0
    )

    # remove the overlap of the second column
    for tiles in (b'Tile1="1" Tile2="2"', b'Tile1="6" Tile2="5"'):
        data = data.replace(tiles + b' OverlapX="16', tiles + b' OverlapX="00')
    pth.write_bytes(data)
    slide = TiffSlide(pth)
    assert slide.dimensions == (3 * width - 16, 2 * height - 10)


def test_bottom_right_frames_are_on_top(tmp_path):
    pth = tmp_path / "test.bif"
    _write_test_bif(pth, areas=BIF_AREAS[:1], overlap=(16, 16))
    data = pth.read_bytes()
    # the frames are different in the additional overlap
    pth.write_bytes(data.replace(b'OverlapX="16"', b'OverlapX="32"'))

    tiles = TiffSlide(pth, series=0).read_region((0, 0), 0, (256, 40), as_array=True)
    arr = TiffSlide(pth).read_region((0, 0), 0, (224, 40), as_array=True)
    np.testing.assert_array_equal(arr[:, :96], tiles[:, :96])
    np.testing.assert_array_equal(arr[:, 96:192], tiles[:, 128:224])


def test_mosaic_chunks():
    """tiles that are larger than chunks, out of bounds, or missing"""
    source = np.arange(20 * 30, dtype="uint16").reshape(20, 30, 1)
    mosaic = Mosaic(
        x=np.array([-5, 25, 25]),
        y=np.array([3, 3, 3]),
        source=np.array([0, 1, 0]),
        source_x=np.array([0, 0, 0]),
        source_y=np.array([0, 0, 0]),
        width=30,
        height=20,
    )
    store = mosaic.open(
        lambda idx: None if idx else source,
        shape=(40, 45, 1),
        chunks=(7, 11),
        dtype="uint16",
    )
    expected = np.zeros((40, 45, 1), dtype="uint16")
    expected[3:23, :25] = source[:, 5:]
    expected[3:23, 25:45] = source[:, :20]

    arr = zarr.open_array(store, mode="r")
    np.testing.assert_array_equal(arr[:], expected)
    np.testing.assert_array_equal(arr[5:30, 3:40], expected[5:30, 3:40])


def test_tile_cache():
    calls = []

    def read(key, size=10):
        calls.append(key)
        return np.zeros(size, dtype="uint8")

    cache = TileCache(max_bytes=25)
    for key in "aabac":  # adding c removes b
        cache.get(key, lambda key=key: read(key))
    assert calls == ["a", "b", "c"]
    cache.get("a", lambda: read("a"))
    cache.get("b", lambda: read("b"))
    assert calls == ["a", "b", "c", "b"]

    def fail():
        raise RuntimeError("fail")

    # errors are not cached
    with pytest.raises(RuntimeError):
        cache.get("d", fail)
    assert cache.get("d", lambda: read("d")) is not None
