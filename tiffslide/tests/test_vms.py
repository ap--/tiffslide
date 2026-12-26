import pickle

import fsspec
import numpy as np
import pytest

from tiffslide import TiffSlide
from tiffslide import _vms
from tiffslide.tests.conftest import _smooth_image
from tiffslide.tests.conftest import _write_test_vms


@pytest.fixture(scope="module")
def vms(tmp_path_factory):
    pth = tmp_path_factory.mktemp("vms") / "test.vms"
    level0 = _write_test_vms(pth)
    return pth, level0


def _assert_similar(arr, expected, max_difference=10):
    assert arr.shape == expected.shape
    assert np.abs(arr.astype(int) - expected).max() <= max_difference


def test_properties(vms):
    pth, level0 = vms
    slide = TiffSlide(pth)
    assert slide.dimensions == level0.shape[1::-1]
    assert slide.level_downsamples == (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

    props = slide.properties
    assert props["tiffslide.vendor"] == "hamamatsu"
    assert props["tiffslide.mpp-x"] == 0.5
    assert props["tiffslide.mpp-y"] == 0.25
    assert props["tiffslide.objective-power"] == 40
    assert props["tiffslide.comment"] == "a comment"
    assert props["hamamatsu.NoJpegRows"] == "2"
    assert len(props["tiffslide.quickhash-1"]) == 64


@pytest.mark.parametrize("subsampling", ["4:4:4", "4:2:2", "4:2:0"])
@pytest.mark.parametrize("optimisation_file", [True, False])
def test_read_levels(tmp_path, subsampling, optimisation_file):
    pth = tmp_path / "test.vms"
    level0 = _write_test_vms(
        pth, subsampling=subsampling, optimisation_file=optimisation_file
    )
    # colors are less accurate with subsampling
    max_difference = 10 if subsampling == "4:4:4" else 20
    slide = TiffSlide(pth)
    for lvl, (width, height) in enumerate(slide.level_dimensions):
        # levels are either decoded from the images or from the map file
        source = level0 if lvl < 2 else level0[::4, ::4]
        ds = source.shape[0] // height
        expected = source.reshape(height, ds, width, ds, 3).mean(axis=(1, 3))
        arr = slide.read_region((0, 0), lvl, (width, height), as_array=True)
        if subsampling == "4:2:2" and lvl > 2:
            # libjpeg is inaccurate if it downscales colors with this subsampling
            assert arr.shape == expected.shape
        else:
            _assert_similar(arr, expected, max_difference)

    # overlaps with all images
    arr = slide.read_region((201, 103), 0, (150, 130), as_array=True)
    _assert_similar(arr, level0[103:233, 201:351], max_difference)


@pytest.mark.parametrize("problem", ["missing", "truncated", "wrong"])
def test_unreliable_optimisation_file(tmp_path, problem, monkeypatch):
    monkeypatch.setattr(_vms, "READ_SIZE", 1000)
    pth = tmp_path / "test.vms"
    level0 = _write_test_vms(pth)
    opt = pth.with_suffix(".opt")
    if problem == "missing":
        opt.unlink()
    elif problem == "truncated":
        opt.write_bytes(opt.read_bytes()[:220])
    else:
        offsets = np.frombuffer(opt.read_bytes(), "<i8").copy()
        offsets[5::15] += 1
        opt.write_bytes(offsets.tobytes())
    slide = TiffSlide(pth)
    arr = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
    _assert_similar(arr, level0)


def test_optimisation_file_avoids_reading_complete_images(vms, monkeypatch):
    pth, level0 = vms
    slide = TiffSlide(pth)

    def fail(self):
        raise AssertionError("shouldn't read all offsets")

    monkeypatch.setattr(_vms.RestartTiles, "_read_all_offsets", fail)
    arr = slide.read_region((0, 0), 0, (384, 128), as_array=True)
    _assert_similar(arr, level0[:128])


def test_macro(vms):
    pth, _ = vms
    images = TiffSlide(pth).associated_images
    assert list(images) == ["macro"]
    _assert_similar(np.asarray(images["macro"]), _smooth_image((40, 80), 1))


def test_other_focal_planes_are_ignored(tmp_path):
    pth = tmp_path / "test.vms"
    level0 = _write_test_vms(pth)
    with pth.open("ab") as f:
        f.write(b"\r\nImageFile(1)=other.jpg\r\nImageFile(1,1,0)=other.jpg")
    assert TiffSlide(pth).dimensions == level0.shape[1::-1]


def test_open_with_fsspec_and_pickle(vms):
    pth, level0 = vms
    fs = fsspec.filesystem("memory")
    fs.put(str(pth.parent), "/vms", recursive=True)
    try:
        slide = TiffSlide("memory://vms/test.vms")
        slide = pickle.loads(pickle.dumps(slide))
        arr = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
        _assert_similar(arr, level0)
    finally:
        fs.rm("/vms", recursive=True)


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("NoJpegRows=2", "NoJpegRows=3", "number of image files"),
        ("ImageFile(1,0)", "ImageFile(0,0,1,0)", "unexpected key"),
        ("test(1,0).jpg", "test(1,1).jpg", "inconsistent"),
        ("Virtual Microscope Specimen", "Something else", "missing NoJpegColumns"),
        ("MapFile=test_map.jpg", "MapFile=test.vms", "not a jpeg"),
    ],
)
def test_invalid_slides(tmp_path, old, new, match):
    pth = tmp_path / "test.vms"
    _write_test_vms(pth)
    pth.write_bytes(pth.read_bytes().replace(old.encode(), new.encode()))
    with pytest.raises(ValueError, match=match):
        TiffSlide(pth)
