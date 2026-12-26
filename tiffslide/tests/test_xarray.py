import pickle

import numpy as np
import pytest
import tifffile

from tiffslide import TiffSlide
from tiffslide import open_slide
from tiffslide.tests.conftest import _smooth_image
from tiffslide.tests.conftest import _write_test_bif
from tiffslide.tests.conftest import _write_test_mrxs

xr = pytest.importorskip("xarray")

from tiffslide.xarray import to_xarray  # noqa: E402


@pytest.fixture(scope="module")
def slide(tmp_path_factory):
    pth = tmp_path_factory.mktemp("xarray") / "test.mrxs"
    _write_test_mrxs(pth)
    with TiffSlide(pth) as slide:
        yield slide


def test_tree(slide):
    tree = to_xarray(slide)
    assert list(tree.children) == ["level0", "level1", "level2", "level3"]
    assert tree.attrs["tiffslide.mpp-x"] == 0.5
    assert None not in tree.attrs.values()
    for level, node in enumerate(tree.children.values()):
        width, height = slide.level_dimensions[level]
        assert node.image.dims == ("y", "x", "c")
        assert dict(node.sizes) == {"y": height, "x": width, "c": 3}
        assert node.attrs == {"downsample": 2.0**level}


def test_select_same_area_in_all_levels(slide):
    tree = to_xarray(slide)
    for level, node in enumerate(tree.children.values()):
        area = node.image.sel(x=slice(64, 256), y=slice(128, 192))
        size = 192 // 2**level, 64 // 2**level
        expected = slide.read_region((64, 128), level, size, as_array=True)
        np.testing.assert_array_equal(area.values, expected)


@pytest.mark.parametrize(
    "key",
    [
        np.s_[5, 7],
        np.s_[10:50, 100],
        np.s_[..., 0],
        np.s_[50:10:-3, 3:200:7, ::-1],
        np.s_[:0],
        np.s_[-20:, -1],
        np.s_[[4, 100, 3], 10:20],
    ],
)
def test_indexing(slide, key):
    image = to_xarray(slide).level0.image
    expected = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
    np.testing.assert_array_equal(image[key].values, expected[key])


def test_pixels_are_read_lazily(slide, monkeypatch):
    regions = []

    def get_zarr_selection(grp, level, selection):
        regions.append((level, selection))
        return np.zeros([s.stop - s.start for s in selection], dtype="uint8")

    monkeypatch.setattr("tiffslide.xarray.get_zarr_selection", get_zarr_selection)
    area = to_xarray(slide).level1.image[20:30, 40:60].transpose("c", "x", "y")
    assert regions == []
    assert area.values.shape == (3, 20, 10)
    assert regions == [(1, (slice(20, 30), slice(40, 60), slice(0, 3)))]


@pytest.mark.parametrize("fixture", ["ndpi_file", "scn_file"])
def test_preferred_chunks(request, fixture):
    with TiffSlide(request.getfixturevalue(fixture)) as slide:
        for node in to_xarray(slide).children.values():
            chunks = node.image.encoding["preferred_chunks"]
            assert chunks["y"] >= 512
            assert chunks["x"] >= 512
            assert chunks["c"] == 3


def test_pickle(slide):
    image = to_xarray(slide).level1.image
    restored = pickle.loads(pickle.dumps(image[10:20]))
    np.testing.assert_array_equal(restored.values, image[10:20].values)


def test_composited_slides(scn_file, tmp_path):
    bif = tmp_path / "test.bif"
    _write_test_bif(bif)
    for pth in (scn_file, bif):
        with TiffSlide(pth) as slide:
            for level, node in enumerate(to_xarray(slide).children.values()):
                size = slide.level_dimensions[level]
                expected = slide.read_region((0, 0), level, size, as_array=True)
                np.testing.assert_array_equal(node.image.values, expected)


@pytest.mark.parametrize(
    "axes, dims", [("YX", ("y", "x")), ("CYX", ("c", "y", "x"))], ids=["YX", "CYX"]
)
def test_other_axes(tmp_path, axes, dims):
    pth = tmp_path / "test.tif"
    data = np.moveaxis(_smooth_image((128, 256)), -1, 0)
    if axes == "YX":
        data = data[0]
    options = {"photometric": "minisblack", "metadata": {"axes": axes}}
    tifffile.imwrite(pth, data, tile=(64, 64), ome=True, **options)
    with TiffSlide(pth) as slide:
        image = to_xarray(slide).level0.image
        assert image.dims == dims
        expected = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
        arr = image if "c" in dims else image.expand_dims("c", axis=-1)
        np.testing.assert_array_equal(arr.transpose("y", "x", "c").values, expected)


def test_non_tiff(jpg_file):
    slide = open_slide(jpg_file)
    image = to_xarray(slide).level0.image
    expected = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
    np.testing.assert_array_equal(image.values, expected)
