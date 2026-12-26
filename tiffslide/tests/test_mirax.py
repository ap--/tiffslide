import pickle
import shutil

import fsspec
import numpy as np
import pytest

from tiffslide import TiffSlide
from tiffslide import open_slide
from tiffslide._kerchunk import to_kerchunk
from tiffslide.tests.conftest import MRXS_SLIDE_ID
from tiffslide.tests.conftest import _smooth_image
from tiffslide.tests.conftest import _write_test_mrxs


@pytest.fixture(scope="module")
def mrxs(tmp_path_factory):
    pth = tmp_path_factory.mktemp("mrxs") / "test.mrxs"
    levels = _write_test_mrxs(pth)
    return pth, levels


def _read_level(slide, level, size=None):
    size = size or slide.level_dimensions[level]
    return slide.read_region((0, 0), level, size, as_array=True)


def test_properties(mrxs):
    pth, levels = mrxs
    slide = TiffSlide(pth)
    assert slide.level_dimensions == tuple(arr.shape[1::-1] for arr in levels)
    assert slide.level_downsamples == (1.0, 2.0, 4.0, 8.0)
    assert TiffSlide.detect_format(pth) == "mirax"

    props = slide.properties
    assert props["tiffslide.vendor"] == "mirax"
    assert props["tiffslide.mpp-x"] == 0.5
    assert props["tiffslide.mpp-y"] == 0.25
    assert props["tiffslide.objective-power"] == 20
    assert props["tiffslide.background-color"] == "F0E6DC"
    assert props["mirax.GENERAL.SLIDE_ID"] == MRXS_SLIDE_ID
    # calculated with openslide 4.0.1
    assert (
        props["tiffslide.quickhash-1"]
        == "69a4a845a7ecc1d5ebcfe7c49e7e935328db95218537e28824f50a35c821e27a"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="compressed-positions"),
        pytest.param({"positions": "raw"}, id="raw-positions"),
        pytest.param({"positions": None}, id="constant-overlap"),
        pytest.param({"positions": None, "overlap": 0}, id="no-overlap"),
        pytest.param({"image_format": "BMP24"}, id="bmp"),
        pytest.param({"first_concat": 1}, id="concatenated-level0"),
    ],
)
def test_read_levels(tmp_path, kwargs):
    pth = tmp_path / "test.mrxs"
    levels = _write_test_mrxs(pth, **kwargs)
    slide = TiffSlide(pth)
    assert slide.level_count == len(levels)
    for lvl, expected in enumerate(levels):
        arr = _read_level(slide, lvl, expected.shape[1::-1])
        np.testing.assert_array_equal(arr, expected)

    arr = slide.read_region((101, 53), 0, (150, 130), as_array=True)
    np.testing.assert_array_equal(arr, levels[0][53:183, 101:251])


def test_associated_images(mrxs):
    pth, _ = mrxs
    images = TiffSlide(pth).associated_images
    assert {name: image.size for name, image in images.items()} == {
        "macro": (30, 50),
        "label": (30, 20),
        "thumbnail": (30, 40),
    }
    label = np.asarray(images["label"]).astype(int)
    assert np.abs(label - _smooth_image((20, 30), 2)).max() < 20


def test_pickle(mrxs):
    pth, levels = mrxs
    slide = pickle.loads(pickle.dumps(TiffSlide(pth)))
    np.testing.assert_array_equal(_read_level(slide, 0), levels[0])


@pytest.mark.parametrize("as_openfile", [True, False])
def test_open_with_fsspec(mrxs, as_openfile):
    pth, levels = mrxs
    fs = fsspec.filesystem("memory")
    fs.put(str(pth), "/mrxs/test.mrxs")
    fs.put(str(pth.with_suffix("")), "/mrxs/test", recursive=True)
    try:
        urlpath = "memory://mrxs/test.mrxs"
        slide = TiffSlide(fsspec.open(urlpath) if as_openfile else urlpath)
        np.testing.assert_array_equal(_read_level(slide, 0), levels[0])
    finally:
        fs.rm("/mrxs", recursive=True)


def test_without_directory(mrxs, tmp_path):
    """the .mrxs file is a jpeg image of the slide"""
    pth, levels = mrxs
    shutil.copy(pth, tmp_path / "test.mrxs")
    slide = open_slide(tmp_path / "test.mrxs")
    assert slide.dimensions == levels[-1].shape[1::-1]


def test_kerchunk_is_not_supported(mrxs):
    pth, _ = mrxs
    with pytest.raises(NotImplementedError, match="tiff files"):
        to_kerchunk(TiffSlide(pth), urlpath=pth)


@pytest.mark.parametrize(
    "name, old, new, match",
    [
        ("Slidedat.ini", MRXS_SLIDE_ID, "F" * 16, "doesn't belong"),
        ("Slidedat.ini", "IMAGENUMBER_X", "UNKNOWN", "missing IMAGENUMBER_X"),
        ("Slidedat.ini", "FORMAT = PNG", "FORMAT = JPX", "unsupported image format"),
        ("Slidedat.ini", "FILE_COUNT = 2", "FILE_COUNT = 1", "invalid entry"),
    ],
)
def test_invalid_slides(tmp_path, name, old, new, match):
    pth = tmp_path / "test.mrxs"
    _write_test_mrxs(pth)
    file = pth.with_suffix("") / name
    file.write_bytes(file.read_bytes().replace(old.encode(), new.encode()))
    with pytest.raises(ValueError, match=match):
        TiffSlide(pth).properties
