import numpy as np
import pytest

from tiffslide import TiffSlide
from tiffslide._quickhash import quickhash1_tiff
from tiffslide.tests.conftest import SCN_REGIONS
from tiffslide.tests.conftest import SCN_SIZE
from tiffslide.tests.conftest import _write_test_scn

X, Y, WIDTH, HEIGHT = SCN_REGIONS[0]


def test_properties(scn_file):
    slide = TiffSlide(scn_file)
    assert slide.dimensions == SCN_SIZE
    assert slide.level_downsamples == (1.0, 4.0)
    assert slide.properties["tiffslide.level[1].tile-width"] == 64

    props = {k: v for k, v in slide.properties.items() if k.startswith("leica.")}
    assert props == {
        "leica.aperture": 0.4,
        "leica.barcode": "1234",
        "leica.creation-date": "2022-01-02T03:04:05.67Z",
        "leica.device-model": "Leica SCN400;Leica SCN",
        "leica.device-version": "1.4.0.9691",
        "leica.illumination-source": "brightfield",
        "leica.objective": 20.0,
    }

    for idx, region in enumerate(SCN_REGIONS):
        prefix = f"tiffslide.region[{idx}]"
        names = ("x", "y", "width", "height")
        assert region == tuple(slide.properties[f"{prefix}.{n}"] for n in names)
    names = ("x", "y", "width", "height")
    bounds = tuple(slide.properties[f"tiffslide.bounds-{n}"] for n in names)
    assert bounds == (96, 160, 736, 736)


def test_macro_image(scn_file):
    slide = TiffSlide(scn_file)
    assert list(slide.associated_images) == ["macro"]
    assert slide.associated_images["macro"].size == (
        SCN_SIZE[0] // 16,
        SCN_SIZE[1] // 16,
    )


@pytest.mark.parametrize(
    "kwargs, hashed_page, property_page",
    [
        # smallest level of the main image
        pytest.param({"regions": SCN_REGIONS[:1]}, 3, 2, id="one-region"),
        # smallest level of the macro image
        pytest.param({}, 1, 2, id="multiple-regions"),
        pytest.param({"illumination": ["fluorescence"]}, 1, 4, id="mixed"),
    ],
)
def test_quickhash(tmp_path, kwargs, hashed_page, property_page):
    pth = tmp_path / "test.scn"
    _write_test_scn(pth, **kwargs)
    slide = TiffSlide(pth)
    pages = slide.ts_tifffile.pages
    expected = quickhash1_tiff(pages[hashed_page], pages[property_page])
    assert expected is not None
    assert slide.properties["tiffslide.quickhash-1"] == expected


def test_ignore_other_illumination(tmp_path):
    pth = tmp_path / "test.scn"
    _write_test_scn(pth, illumination=["fluorescence"])
    slide = TiffSlide(pth)
    assert slide.properties["tiffslide.series-index"] == 2
    x, y, width, height = SCN_REGIONS[0]
    assert not slide.read_region((x, y), 0, (width, height), as_array=True).any()
    x, y, width, height = SCN_REGIONS[1]
    assert slide.read_region((x, y), 0, (width, height), as_array=True).any()


@pytest.mark.parametrize("channels", [None, 1, 3])
def test_read_fluorescence(tmp_path, channels):
    pth = tmp_path / "test.scn"
    _write_test_scn(pth, illumination=["fluorescence"] * 2, channels=channels)
    slide = TiffSlide(pth)
    assert slide.level_downsamples == (1.0, 4.0)
    assert slide.properties["tiffslide.quickhash-1"] is None

    margin = 10
    for level, ds in enumerate([1, 4]):
        series = slide.ts_tifffile.series[1].levels[level]
        expected = series.asarray()
        if series.axes == "CYX":
            expected = np.moveaxis(expected, 0, -1)
        expected = np.atleast_3d(expected)
        arr = slide.read_region(
            (X - margin * ds, Y - margin * ds),
            level,
            (WIDTH // ds + 2 * margin, HEIGHT // ds + 2 * margin),
            as_array=True,
        )
        np.testing.assert_array_equal(arr[margin:-margin, margin:-margin], expected)
        assert not arr[:margin].any()
        assert not arr[:, -margin:].any()
