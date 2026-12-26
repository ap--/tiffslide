import os
import platform

import numpy as np
import pytest
import tifffile
from PIL import ImageCms

from tiffslide import TiffSlide
from tiffslide._kerchunk import from_kerchunk
from tiffslide._kerchunk import to_kerchunk


@pytest.fixture
def slide(wsi_file):
    yield TiffSlide(wsi_file)


def test_to_kerchunk(slide, wsi_file):
    kc = to_kerchunk(slide, urlpath=wsi_file)
    assert kc["version"] == 1
    assert kc["gen"] == []
    if platform.system() != "Windows":
        assert os.fspath(wsi_file) in set(kc["templates"].values())
    assert kc["refs"]


def test_from_kerchunk(slide, wsi_file):
    kc = to_kerchunk(slide, urlpath=wsi_file)

    ts = from_kerchunk(kc)
    assert ts.properties
    assert ts.read_region((0, 0), 0, (100, 100), as_array=True).size > 0


def test_kerchunked_images(slide, wsi_file):
    ts = from_kerchunk(to_kerchunk(slide, urlpath=wsi_file))
    args = (10, 20), 0, (100, 90)
    np.testing.assert_array_equal(ts.read_region(*args), slide.read_region(*args))
    np.testing.assert_array_equal(
        ts.get_thumbnail((100, 100)), slide.get_thumbnail((100, 100))
    )
    ts.close()


def test_kerchunked_composited(scn_file):
    slide = TiffSlide(scn_file)
    ts = from_kerchunk(to_kerchunk(slide, urlpath=scn_file))
    args = (0, 0), 1, slide.level_dimensions[1]
    np.testing.assert_array_equal(ts.read_region(*args), slide.read_region(*args))


def test_kerchunked_color_profile(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    path = tmp_path / "icc.tiff"
    tifffile.imwrite(
        path,
        np.zeros((64, 64, 3), dtype="uint8"),
        tile=(32, 32),
        photometric="rgb",
        iccprofile=profile,
    )
    ts = from_kerchunk(to_kerchunk(TiffSlide(path), urlpath=path))
    assert ts.read_region((0, 0), 0, (10, 10)).info["icc_profile"] == profile
    assert ts.color_profile is not None


def test_kerchunked_repr(slide, wsi_file):
    kc = to_kerchunk(slide, urlpath=wsi_file)

    ts = from_kerchunk(kc)
    assert repr(ts)


def test_to_kerchunk_unsupported_series(wsi_file):
    with TiffSlide(wsi_file) as slide:
        names = [s.name for s in slide.ts_tifffile.series]
        if "Label" not in names:
            pytest.skip("only one series")
        to_kerchunk(slide, urlpath=wsi_file)

    # the strips of the label can't be mapped to chunks of the same size
    with TiffSlide(wsi_file, series=names.index("Label")) as slide:
        with pytest.raises(ValueError, match="incomplete chunks"):
            to_kerchunk(slide, urlpath=wsi_file)
