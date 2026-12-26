import importlib
import os
import pickle
import re
import subprocess
import sys
import warnings
from textwrap import dedent

import fsspec
import numpy
import numpy as np
import pytest
import tifffile

import tiffslide
from tiffslide import TiffFileError
from tiffslide import TiffSlide
from tiffslide.tests.conftest import SCN_REGIONS
from tiffslide.tiffslide import _round_downsamples


@pytest.fixture
def slide(wsi_file):
    yield TiffSlide(wsi_file)


def test_image_detect_format(wsi_file):
    fmt = TiffSlide.detect_format(wsi_file)
    assert fmt is not None
    assert isinstance(fmt, str)


def test_image_open_incorrect_path():
    with pytest.raises(FileNotFoundError):
        TiffSlide("i-do-not-exist")


def test_image_open_unsupported_image(tmp_path):
    f = tmp_path.joinpath("test_file.svs")
    f.write_text("123")
    with pytest.raises(TiffFileError):
        TiffSlide(f)


def test_image_open(wsi_file):
    TiffSlide(wsi_file)


def test_image_context_manager(slide):
    with slide as t:
        # trigger full context
        _ = t.ts_zarr_grp


def test_image_repr(wsi_file, slide):
    assert os.path.basename(os.fspath(wsi_file)) in repr(slide)


def test_image_dimensions(slide):
    assert isinstance(slide.dimensions, tuple)
    assert len(slide.dimensions) == 2
    assert slide.dimensions[0] > 0 and slide.dimensions[1] > 0


def test_image_level_count(slide):
    assert slide.level_count >= 1


def test_image_level_dimensions(slide):
    assert isinstance(slide.level_dimensions, tuple)
    assert len(slide.level_dimensions) >= 1
    assert slide.dimensions == slide.level_dimensions[0]
    x0, y0 = slide.dimensions
    for x1, y1 in slide.level_dimensions[1:]:
        assert x1 < x0 and y1 < y0
        x0, y0 = x1, y1


def test_image_level_downsamples(slide):
    assert isinstance(slide.level_downsamples, tuple)
    assert len(slide.level_downsamples) >= 1
    for ds in slide.level_downsamples:
        assert isinstance(ds, float)
        assert ds >= 1.0


def test_image_properties(slide, svs_small_props):
    if slide.ts_tifffile.filename == "CMU-1-Small-Region.svs":
        assert slide.properties == svs_small_props
    else:
        pytest.skip("needs examples")


def test_tiff_tag_properties(tmp_path):
    path = tmp_path / "tags.tiff"
    strings = {
        "Make": 271,
        "Model": 272,
        "Artist": 315,
        "HostComputer": 316,
        "Copyright": 33432,
        "DocumentName": 269,
    }
    tifffile.imwrite(
        path,
        np.zeros((64, 64, 3), dtype="uint8"),
        photometric="rgb",
        description="some description",
        software="some software",
        datetime="2022:01:02 03:04:05",
        resolution=(20_000, 40_000),
        resolutionunit="CENTIMETER",
        metadata=None,
        extratags=[
            *((code, 2, None, f"some {name}", True) for name, code in strings.items()),
            (286, 5, 1, (5, 2), True),
            (287, 5, 1, (7, 2), True),
        ],
    )
    props = TiffSlide(path).properties
    assert {k: v for k, v in props.items() if k.startswith("tiff.")} == {
        "tiff.ImageDescription": "some description",
        "tiff.Software": "some software",
        "tiff.DateTime": "2022:01:02 03:04:05",
        "tiff.ResolutionUnit": "centimeter",
        "tiff.XResolution": 20_000.0,
        "tiff.YResolution": 40_000.0,
        "tiff.XPosition": 2.5,
        "tiff.YPosition": 3.5,
        **{f"tiff.{name}": f"some {name}" for name in strings},
    }
    assert props["tiffslide.comment"] == "some description"
    assert props["tiffslide.mpp-x"] == 0.5
    assert props["tiffslide.mpp-y"] == 0.25


def test_select_series(wsi_file, slide):
    if "label" not in slide.associated_images:
        pytest.skip("only one series")
    label = slide.associated_images["label"]
    names = [s.name.lower() for s in slide.ts_tifffile.series]

    label_slide = TiffSlide(wsi_file, series=names.index("label"))
    assert label_slide.dimensions == label.size
    np.testing.assert_array_equal(
        label_slide.read_region((0, 0), 0, label.size), np.asarray(label)
    )
    assert label_slide.properties["tiffslide.vendor"] == "aperio"
    assert "aperio.MPP" not in label_slide.properties
    assert set(label_slide.associated_images) == set(names) - {"label"}

    new = pickle.loads(pickle.dumps(label_slide))
    assert new.dimensions == label.size


def test_select_default_series(wsi_file, slide):
    assert TiffSlide(wsi_file, series=0).properties == slide.properties


def test_select_leica_series(scn_file):
    composited = TiffSlide(scn_file)
    for series, (x, y, width, height) in enumerate(SCN_REGIONS, start=1):
        slide = TiffSlide(scn_file, series=series)
        assert slide.dimensions == (width, height)
        np.testing.assert_array_equal(
            slide.read_region((0, 0), 0, (width, height)),
            composited.read_region((x, y), 0, (width, height)),
        )


@pytest.mark.parametrize("series", [-1, 100])
def test_select_series_out_of_range(wsi_file, series):
    with pytest.raises(IndexError, match="out of range"):
        TiffSlide(wsi_file, series=series)


def test_image_get_best_level_for_downsample(slide):
    assert slide.get_best_level_for_downsample(1.0) == 0

    for lvl, ds in enumerate(slide.level_downsamples):
        # query exact downsample
        lvl_new = slide.get_best_level_for_downsample(ds)
        assert lvl == lvl_new

        # query smaller
        ds_smaller = numpy.nextafter(ds, 0)
        lvl_new = slide.get_best_level_for_downsample(ds_smaller)
        assert max(lvl - 1, 0) == lvl_new

        # query bigger
        ds_bigger = numpy.nextafter(ds, float("inf"))
        lvl_new = slide.get_best_level_for_downsample(ds_bigger)
        assert lvl == lvl_new


def test_image_read_region(slide):
    assert slide.read_region((0, 0), 0, (2220, 2967)).size == (2220, 2967)


def test_image_read_region_as_array(slide):
    assert slide.read_region((0, 0), 0, (2220, 2967), as_array=True).shape[:2] == (
        2967,
        2220,
    )


@pytest.mark.parametrize("use_embedded", [True, False])
def test_image_get_thumbnail(slide, use_embedded):
    thumb = slide.get_thumbnail((200, 200), use_embedded=use_embedded)
    assert max(thumb.size) == 200


def test_embedded_thumbnail_needs_to_be_large_enough(slide):
    if "thumbnail" not in slide.associated_images:
        pytest.skip("no embedded thumbnail")
    width, height = slide.associated_images["thumbnail"].size
    # the size is limited by the height
    size = (width - 1, 2 * height)
    thumb = slide.get_thumbnail(size, use_embedded=True)
    np.testing.assert_array_equal(thumb, slide.get_thumbnail(size))


def test_image_associated_images(slide):
    assoc = slide.associated_images
    assert repr(assoc)
    assert len(assoc) >= 0
    if slide.ts_tifffile.filename.endswith(".svs"):
        assert "thumbnail" in assoc
        assert "label" in assoc
        assert "macro" in assoc
        for key in assoc:
            img = assoc[key]
            assert img.size


def test_tiffslide_from_fsspec_buffer(wsi_file_urlpath):
    with fsspec.open(wsi_file_urlpath) as f:
        slide = TiffSlide(f)
        _ = slide.get_thumbnail((200, 200))


def test_tiffslide_from_fsspec_openfile(wsi_file_urlpath):
    of = fsspec.open(wsi_file_urlpath)
    slide = TiffSlide(of)
    _ = slide.get_thumbnail((200, 200))


def test_tiffslide_from_fsspec_urlpath(wsi_file_urlpath):
    slide = TiffSlide(wsi_file_urlpath)
    _ = slide.get_thumbnail((200, 200))


def test_tiffslide_reject_unsupported_file():
    with pytest.raises(ValueError):
        TiffSlide(dict())  # type: ignore


# === test aliases and fallbacks ========================================


def test_compat_open_slide(wsi_file):
    assert isinstance(tiffslide.open_slide(wsi_file), TiffSlide)


@pytest.mark.parametrize(
    "exc_name",
    [
        "OpenSlideUnsupportedFormatError",
        "OpenSlideError",
    ],
)
def test_compat_alias_exception(exc_name):
    with pytest.warns(UserWarning):
        cls = getattr(importlib.import_module("tiffslide"), exc_name)
    assert cls is TiffFileError


@pytest.mark.parametrize(
    "cls_name",
    [
        "OpenSlide",
        "ImageSlide",
    ],
)
def test_compat_alias_tiffslide(cls_name):
    with pytest.warns(UserWarning):
        cls = getattr(importlib.import_module("tiffslide"), cls_name)
    assert issubclass(cls, TiffSlide)


def test_compat_unsupported_abstractslide():
    with pytest.warns(UserWarning):
        with pytest.raises(ImportError):
            from tiffslide import AbstractSlide

            _ = AbstractSlide


def test_thread_safety(wsi_file, tmp_path):
    """reproduce threading issue reported in:

    https://github.com/bayer-science-for-a-better-life/tiffslide/issues/14

    """
    bug_py = tmp_path.joinpath("threading_bug.py")
    bug_py.write_text(
        dedent(
            f"""\
            import tiffslide
            import random
            from multiprocessing.pool import ThreadPool

            # number of threads
            num_threads = 8

            ts = tiffslide.TiffSlide({os.fspath(wsi_file)!r})
            w, h = ts.dimensions

            def read_region(slide):
                x = random.randint(0, max(0, w - 10))
                y = random.randint(0, max(0, h - 10))
                _ = slide.read_region((x, y), 0, (10, 10))

            with ThreadPool(num_threads) as pool:
                pool.starmap(read_region, [(ts, ) for _ in range(num_threads*2)])
            """
        )
    )
    for _ in range(10):
        out = subprocess.run([sys.executable, bug_py], capture_output=True)
        assert out.returncode == 0, out.stderr.decode()


def test_non_tiff_fallback(jpg_file):
    # noinspection PyProtectedMember
    from tiffslide import open_slide

    ts = open_slide(jpg_file)
    assert ts.properties
    assert re.search(
        r'"codec":"jpeg\d*_decode"', ts.properties["tiff.ImageDescription"]
    )
    assert ts.get_thumbnail((10, 10))
    assert ts.associated_images == {}
    assert ts.read_region((0, 0), 0, (10, 10))


@pytest.mark.parametrize(
    "loc,lvl",
    [
        pytest.param((-100, -100), 0, id="TL-level0"),
        pytest.param((0, -100), 0, id="TC-level0"),
        pytest.param((None, -100), 0, id="TR-level0"),
        pytest.param((None, 0), 0, id="MR-level0"),
        pytest.param((None, None), 0, id="BR-level0"),
        pytest.param((0, None), 0, id="BC-level0"),
        pytest.param((-100, None), 0, id="BL-level0"),
        pytest.param((-100, 0), 0, id="ML-level0"),
        pytest.param((0, 0), -1, id="negative-level"),
        pytest.param((0, 0), None, id="too-big-level"),
    ],
)
def test_read_region_padding_fully_oob(slide, loc, lvl):
    if loc[0] is None:
        loc = slide.dimensions[0], loc[1]
    if loc[1] is None:
        loc = loc[0], slide.dimensions[1]
    if lvl is None:
        lvl = slide.level_count

    size = (50, 50)

    def _all_padding(x):
        return np.all(x == 0)

    with pytest.warns(UserWarning, match="out-of-bounds"):
        r = slide.read_region(loc, lvl, size, as_array=True, padding=True)
    assert _all_padding(r), f"{loc!r}, {lvl}"


@pytest.mark.parametrize(
    "loc",
    [
        pytest.param((-100, -100), id="TL"),
        pytest.param((0, -100), id="TC"),
        pytest.param((None, -100), id="TR"),
        pytest.param((None, 0), id="MR"),
        pytest.param((None, None), id="BR"),
        pytest.param((0, None), id="BC"),
        pytest.param((-100, None), id="BL"),
        pytest.param((-100, 0), id="ML"),
    ],
)
def test_read_region_padding_partially_oob(slide, loc):
    size = (150, 150)

    if loc[0] is None:
        loc = slide.dimensions[0] - 50, loc[1]
    if loc[1] is None:
        loc = loc[0], slide.dimensions[1] - 50

    def _all_padding(x):
        return np.all(x == 0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = slide.read_region(loc, 0, size, as_array=True, padding=True)

    assert not _all_padding(r), f"{loc!r}"


@pytest.mark.parametrize("lvl", [-1, 100])
def test_read_region_oob_level_returns_image(slide, lvl):
    with pytest.warns(UserWarning, match="out-of-bounds"):
        img = slide.read_region((0, 0), lvl, (50, 40))
    assert img.size == (50, 40)
    assert img.mode == slide.read_region((0, 0), 0, (1, 1)).mode


def test_read_region_oob_level_composited(scn_file):
    with pytest.warns(UserWarning, match="out-of-bounds"):
        arr = TiffSlide(scn_file).read_region((0, 0), 100, (50, 40), as_array=True)
    assert arr.shape == (40, 50, 3)


def test_read_region_nopadding_oob(slide):
    r = slide.read_region((-50, -50), 0, (100, 100), as_array=True, padding=False)
    assert r.shape[:2] == (50, 50)
    assert np.any(r != 0)

    locationbr = slide.dimensions[0] - 50, slide.dimensions[1] - 50
    r = slide.read_region(locationbr, 0, (100, 100), as_array=True, padding=False)
    assert r.shape[:2] == (50, 50)
    assert np.any(r != 0)

    r = slide.read_region((-100, -100), 0, (10, 10), as_array=True, padding=False)
    assert r.size == 0


def test_padding_no_padding(slide):
    lvl = slide.level_count - 1
    isize = width, height = slide.level_dimensions[lvl]
    rsize = width + 20, height + 40

    assert rsize == slide.read_region((-10, -10), lvl, rsize, padding=True).size
    assert isize == slide.read_region((-10, -10), lvl, rsize, padding=False).size


def test_padding_br_on_nonzero_level(slide):
    if slide.level_count == 1:
        pytest.skip("only one level")

    size = slide.level_dimensions[0]
    ds_lvl1 = slide.level_downsamples[1]
    loc = size[0] - int(10 * ds_lvl1), size[1] - int(10 * ds_lvl1)
    arr = slide.read_region(loc, 1, (20, 20), as_array=True)

    assert arr.ndim == 3
    assert arr.shape[0] == 20
    assert arr.shape[1] == 20
    assert arr.shape[2] in (1, 3)
    padding_bottom = arr[10:, :]
    padding_right = arr[:, 10:]
    assert np.all(padding_bottom == 0)
    assert np.all(padding_right == 0)


def test_no_numpy_scalar_overflow(slide):
    loc = np.array([255, 255], dtype=np.uint8)
    size = np.array([255, 255], dtype=np.uint8)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        slide.read_region(loc, 0, size, as_array=True)


@pytest.mark.parametrize(
    "loc,lvl,size",
    [
        ((219, 219), 0, (48, 48)),
        ((219, 219), 1, (12, 12)),
        ((219, 219), 2, (3, 3)),
    ],
    ids=["lvl0", "lvl1", "lvl2"],
)
def test_read_region_intermediate_level_non_zero_loc(
    small_multilevel_img, loc, lvl, size
):
    # this test will fail, because of the way small_multilevel_img was constructed
    # the sizes of the base level were chosen so that the 4x lower zoom intermediate
    # levels will cause errors when reading from the intermediate levels, where
    # the location translated to the base level could be scaled asymmetrically.
    # see: https://github.com/bayer-science-for-a-better-life/tiffslide/issues/51
    slide = TiffSlide(small_multilevel_img)

    # return a sample of the checkerboard slide (we only need one channel)
    tile = slide.read_region(loc, lvl, size, as_array=True)[:, :, 0]

    # ensure we select an area that tests the checkerboard (in case refactoring breaks the test assumptions)
    assert not np.all(tile == tile[0, 0]), "test tile does not sample the checkerboard"

    # if the resulting tile is not symmetric it means we downsampled asymmetrically to the target level
    assert np.all(tile == tile.T), "tile does not sample the checkerboard symmetrically"


def test_integer_downsamples(tmp_path):
    path = tmp_path / "pyramid.tiff"
    data = np.random.default_rng(0).integers(0, 255, (479, 611, 3), dtype="uint8")
    kwargs = dict(photometric="rgb", tile=(64, 64))
    with tifffile.TiffWriter(path) as tif:
        tif.write(data, subifds=1, **kwargs)
        tif.write(data[: 4 * 119 : 4, : 4 * 152 : 4], subfiletype=1, **kwargs)

    assert TiffSlide(path).level_downsamples[1] != 4.0

    slide = TiffSlide(path, integer_downsamples=True)
    assert slide.level_downsamples == (1.0, 4.0)
    assert slide.properties["tiffslide.level[1].downsample"] == 4.0
    np.testing.assert_array_equal(
        slide.read_region((600, 472), 1, (2, 1), as_array=True),
        data[472:473, 600:608:4],
    )
    assert pickle.loads(pickle.dumps(slide)).level_downsamples == (1.0, 4.0)


@pytest.mark.parametrize(
    "size, is_integer",
    [((250, 125), True), ((251, 126), True), ((249, 124), False), ((400, 200), False)],
)
def test_round_downsamples(size, is_integer):
    md = {
        "tiffslide.level[0].width": 1001,
        "tiffslide.level[0].height": 501,
        "tiffslide.level[0].downsample": 1.0,
        "tiffslide.level[1].width": size[0],
        "tiffslide.level[1].height": size[1],
        "tiffslide.level[1].downsample": (1001 / size[0] + 501 / size[1]) / 2,
    }
    original = md["tiffslide.level[1].downsample"]
    _round_downsamples(md)
    assert md["tiffslide.level[1].downsample"] == (4.0 if is_integer else original)
