import copy
import io
import multiprocessing
import pickle
import sys

import fsspec
import numpy as np
import pytest

from tiffslide import TiffSlide
from tiffslide import open_slide
from tiffslide._kerchunk import from_kerchunk
from tiffslide._kerchunk import to_kerchunk

requires_fork = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="fork is unavailable on windows and unreliable on macos",
)


def _read(slide, loc=(0, 0)):
    return slide.read_region(loc, 0, (64, 64), as_array=True)


def _open_path(path):
    return TiffSlide(path)


def _open_url(path):
    return TiffSlide(f"file://{path}")


def _open_openfile(path):
    return TiffSlide(fsspec.open(f"file://{path}"))


def _open_fsspec_file(path):
    return TiffSlide(fsspec.open(f"file://{path}").open())


def _open_file(path):
    return TiffSlide(open(path, "rb"))


def _open_bytesio(path):
    return TiffSlide(io.BytesIO(path.read_bytes()))


def _open_kerchunk(path):
    return from_kerchunk(to_kerchunk(TiffSlide(path), urlpath=str(path)))


@pytest.fixture(
    params=[
        _open_path,
        _open_url,
        _open_openfile,
        _open_fsspec_file,
        _open_file,
        _open_bytesio,
        _open_kerchunk,
    ],
    ids=lambda f: f.__name__,
)
def slide(request, small_multilevel_img):
    yield request.param(small_multilevel_img)


@pytest.mark.parametrize("access_first", [True, False])
def test_pickle_roundtrip(slide, access_first):
    if access_first:
        _read(slide)
    new = pickle.loads(pickle.dumps(slide))
    assert new.properties == slide.properties
    np.testing.assert_array_equal(_read(new), _read(slide))


def test_pickle_non_tiff(jpg_file):
    slide = open_slide(jpg_file)
    new = pickle.loads(pickle.dumps(slide))
    np.testing.assert_array_equal(_read(new), _read(slide))


def test_copy_is_independent(small_multilevel_img):
    slide = TiffSlide(small_multilevel_img)
    new = copy.copy(slide)
    slide.close()
    assert _read(new).any()


def test_pickle_closed_slide(small_multilevel_img):
    slide = TiffSlide(small_multilevel_img)
    slide.close()
    with pytest.raises(ValueError, match="closed"):
        pickle.dumps(slide)


def test_close_unpickled_slide(small_multilevel_img):
    slide = pickle.loads(pickle.dumps(TiffSlide(small_multilevel_img)))
    slide.close()
    with pytest.raises(ValueError, match="closed"):
        slide.read_region((0, 0), 0, (10, 10))


class _UnnamedFile(io.RawIOBase):
    def __init__(self, path):
        self._f = open(path, "rb")

    def seek(self, offset, whence=0):
        return self._f.seek(offset, whence)

    def tell(self):
        return self._f.tell()

    def readinto(self, buffer):
        return self._f.readinto(buffer)


def test_pickle_unsupported_file_object(small_multilevel_img):
    slide = TiffSlide(_UnnamedFile(small_multilevel_img))
    with pytest.raises(TypeError, match="_UnnamedFile"):
        pickle.dumps(slide)


def _count_wrong_tiles(args):
    seed, expected = args
    order = np.random.default_rng(seed).permutation(len(expected))
    return sum(
        not np.array_equal(_read(_SLIDE, loc), tile)
        for loc, tile in (expected[i] for i in order)
    )


@requires_fork
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_read_in_forked_processes(slide, monkeypatch):
    """https://github.com/ap--/tiffslide/issues/3"""
    expected = [
        ((x, y), _read(slide, (x, y)))
        for x in range(0, 300, 30)
        for y in range(0, 400, 40)
    ]
    # the forked workers inherit the slide that's already been read from
    monkeypatch.setitem(globals(), "_SLIDE", slide)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        wrong = pool.map_async(
            _count_wrong_tiles, [(i, expected) for i in range(8)], chunksize=1
        ).get(timeout=60)
    assert wrong == [0] * 8


@requires_fork
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_associated_images_in_forked_process(wsi_file, monkeypatch):
    slide = TiffSlide(wsi_file)
    if not slide.associated_images:
        pytest.skip("no associated images")
    stale = slide.associated_images
    monkeypatch.setitem(globals(), "_SLIDE", slide)
    monkeypatch.setitem(globals(), "_STALE", stale)
    with multiprocessing.get_context("fork").Pool(1) as pool:
        assert pool.apply_async(_uses_fresh_associated_images).get(timeout=60)


def _uses_fresh_associated_images():
    assert _SLIDE.associated_images is not _STALE  # noqa: F821
    return all(img.size for img in _SLIDE.associated_images.values())  # noqa: F821
