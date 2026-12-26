import numpy as np
import pytest

from tiffslide import TiffSlide
from tiffslide._kerchunk import from_kerchunk
from tiffslide._kerchunk import to_kerchunk
from tiffslide._zarr import get_zarr_chunk_sizes
from tiffslide.tests.conftest import NDPI_SIZE
from tiffslide.tests.conftest import NDPI_TILE


@pytest.fixture
def slide(ndpi_file):
    with TiffSlide(ndpi_file) as slide:
        yield slide


def _downscale(arr, factor):
    h, w, c = arr.shape
    arr = arr.reshape(h // factor, factor, w // factor, factor, c)
    return arr.mean(axis=(1, 3))


def test_levels(slide):
    width, height = NDPI_SIZE
    downsamples = (1, 2, 4, 8, 16, 32)
    assert slide.level_downsamples == downsamples
    assert slide.level_dimensions == tuple(
        (width // ds, height // ds) for ds in downsamples
    )
    # stored levels are preferred
    assert slide.properties["tiffslide.series-scaled-levels"] == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 8),
    ]
    tiles = [
        (
            slide.properties[f"tiffslide.level[{lvl}].tile-width"],
            slide.properties[f"tiffslide.level[{lvl}].tile-height"],
        )
        for lvl in range(4)
    ]
    assert tiles == [NDPI_TILE, (64, 4), (256, 160), (128, 80)]


def test_read_scaled_levels(slide):
    level0 = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
    for level, size in enumerate(slide.level_dimensions[:-1]):
        arr = slide.read_region((0, 0), level, size, as_array=True)
        expected = _downscale(level0.astype(float), 2**level)
        if level == 2:
            continue  # the stored level is not an average
        assert np.abs(arr - expected).mean() < 8

        # unaligned region
        x, y, w, h = size[0] // 3, size[1] // 3, size[0] // 2, size[1] // 2
        region = slide.read_region(
            (x * 2**level, y * 2**level), level, (w, h), as_array=True
        )
        np.testing.assert_array_equal(region, arr[y : y + h, x : x + w])


def test_scaled_levels_are_removed_from_kerchunk(slide, ndpi_file):
    new = from_kerchunk(to_kerchunk(slide, urlpath=ndpi_file))
    assert new.level_downsamples == (1.0, 4.0)
    np.testing.assert_array_equal(
        new.read_region((64, 128), 1, (50, 60)),
        slide.read_region((64, 128), 2, (50, 60)),
    )


def test_chunk_sizes(slide):
    assert get_zarr_chunk_sizes(slide.zarr_group, level=0).shape == (80, 8, 1)
    assert get_zarr_chunk_sizes(slide.zarr_group, level=2).shape == (1, 1, 1)
    with pytest.raises(NotImplementedError):
        get_zarr_chunk_sizes(slide.zarr_group, level=1)
