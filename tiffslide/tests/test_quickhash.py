import io

import numpy as np
import pytest
import tifffile

from tiffslide import PROPERTY_NAME_QUICKHASH1
from tiffslide import TiffSlide
from tiffslide._quickhash import _read_ranges


@pytest.fixture
def write_tiff(tmp_path):
    def _write(name, size=128, **kwargs):
        path = tmp_path / name
        rng = np.random.default_rng(0)
        data = rng.integers(0, 255, (size, size, 3), dtype="uint8")
        tifffile.imwrite(path, data, photometric="rgb", tile=(64, 64), **kwargs)
        return TiffSlide(path).properties[PROPERTY_NAME_QUICKHASH1]

    return _write


def test_quickhash_value(write_tiff):
    # calculated with openslide 4.0.1
    quickhash = write_tiff("a.tiff", description="abc", software="def", metadata=None)
    assert (
        quickhash == "70b4d2705f380bf64a98d5e6542a544a2922dc60a8afc128a282ee4d4b4a70a5"
    )


def test_quickhash_depends_on_tags(write_tiff):
    assert write_tiff("a.tiff", software="a") != write_tiff("b.tiff", software="b")


def test_quickhash_not_available_for_big_levels(write_tiff):
    assert write_tiff("big.tiff", size=1408) is None


def test_quickhash_ignores_subifds(tmp_path):
    data = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype="uint8")
    kwargs = dict(photometric="rgb", tile=(64, 64), metadata=None)
    tifffile.imwrite(tmp_path / "single.tiff", data, **kwargs)
    with tifffile.TiffWriter(tmp_path / "pyramid.tiff") as tif:
        tif.write(data, subifds=1, **kwargs)
        tif.write(data[::2, ::2], subfiletype=1, **kwargs)

    slide = TiffSlide(tmp_path / "pyramid.tiff")
    assert slide.level_count == 2
    assert (
        slide.properties[PROPERTY_NAME_QUICKHASH1]
        == TiffSlide(tmp_path / "single.tiff").properties[PROPERTY_NAME_QUICKHASH1]
    )


@pytest.mark.parametrize("gap", [0, 1000])
def test_read_ranges_keeps_order(gap):
    data = np.random.default_rng(0).integers(0, 255, 4000, dtype="uint8").tobytes()
    offsets = (300 + gap, 100, 200)
    sizes = (50, 100, 100)
    ranges = [bytes(x) for x in _read_ranges(io.BytesIO(data), offsets, sizes)]
    assert ranges == [data[o : o + s] for o, s in zip(offsets, sizes)]
