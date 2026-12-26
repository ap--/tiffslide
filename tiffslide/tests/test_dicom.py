import pickle
import shutil
import sys

import fsspec
import numpy as np
import pytest

from tiffslide import TiffSlide
from tiffslide.tests.conftest import DICOM_SPARSE_TILE
from tiffslide.tests.conftest import DICOM_TILE
from tiffslide.tests.conftest import _smooth_image
from tiffslide.tests.conftest import _write_test_dicom

pydicom = pytest.importorskip("pydicom")


@pytest.fixture(scope="module")
def dicom(tmp_path_factory):
    pth = tmp_path_factory.mktemp("dicom")
    level0 = _write_test_dicom(pth)
    return pth, level0


def _assert_similar(arr, expected, max_difference=10):
    assert arr.shape == expected.shape
    assert np.abs(arr.astype(int) - expected).max() <= max_difference


def _change(path, **values):
    ds = pydicom.dcmread(path)
    for key, value in values.items():
        setattr(ds, key, value)
    ds.save_as(path)


@pytest.mark.parametrize("name", ["level0_1.dcm", "a_level1_1.dcm", "label_1.dcm"])
def test_properties(dicom, name):
    pth, level0 = dicom
    slide = TiffSlide(pth / name)
    assert slide.dimensions == level0.shape[1::-1]
    assert slide.level_downsamples == (1.0, 2.0)
    assert TiffSlide.detect_format(pth / name) == "dicom"

    props = slide.properties
    assert props["tiffslide.vendor"] == "dicom"
    # the first value of PixelSpacing is the distance between rows
    assert props["tiffslide.mpp-x"] == 0.5
    assert props["tiffslide.mpp-y"] == 0.25
    assert props["tiffslide.objective-power"] == 20
    assert props["tiffslide.barcode"] == "1234"
    assert props["dicom.PatientName"] == "Test^Patient"
    assert props["dicom.ImageType[2]"] == "VOLUME"
    spacing = "dicom.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]"
    assert props[f"{spacing}.PixelSpacing[1]"] == "0.0005"
    # calculated with openslide 4.0.1
    quickhash = "ae9896129f363569278f13c4aee18f793088d6413518710a86763ceaaff57057"
    assert props["tiffslide.quickhash-1"] == quickhash

    region = slide.read_region((0, 0), 0, (10, 10))
    assert region.info["icc_profile"] == b"not a real profile"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"encoding": "raw"},
        {"encoding": "raw-implicit"},
        {"encoding": "raw-planar"},
        {"encoding": "jpeg2000"},
        {"encoding": "jpeg2000-ycbcr"},
        {"offset_table": "basic"},
        {"offset_table": "basic", "fragments": 3},
        {"offset_table": "empty"},
        {"offset_table": "extended"},
        {"parts": 3},
        {"focal_planes": 3},
    ],
    ids=lambda kwargs: "-".join(map(str, kwargs.values())),
)
def test_read_levels(tmp_path, kwargs):
    level0 = _write_test_dicom(tmp_path, **kwargs)
    slide = TiffSlide(tmp_path / "level0_1.dcm")
    height, width, _ = level0.shape
    level1 = level0.reshape(height // 2, 2, width // 2, 2, 3).mean(axis=(1, 3))
    for lvl, expected in enumerate([level0, level1]):
        size = slide.level_dimensions[lvl]
        arr = slide.read_region((0, 0), lvl, size, as_array=True)
        _assert_similar(arr, expected)
    arr = slide.read_region((31, 53), 0, (150, 130), as_array=True)
    _assert_similar(arr, level0[53:183, 31:181])


@pytest.mark.parametrize("parts", [1, 3])
def test_sparse_tiles(tmp_path, parts):
    level0 = _write_test_dicom(tmp_path, sparse=True, parts=parts)
    slide = TiffSlide(tmp_path / "level0_1.dcm")
    (row, column), (width, height) = DICOM_SPARSE_TILE, DICOM_TILE
    y, x = row * height, column * width
    level0[y : y + height, x : x + width] = 255
    arr = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
    _assert_similar(arr, level0)


def test_associated_images(dicom):
    pth, _ = dicom
    images = TiffSlide(pth / "level0_1.dcm").associated_images
    assert sorted(images) == ["label", "macro"]
    _assert_similar(np.asarray(images["label"]), _smooth_image((40, 30), 1))
    _assert_similar(np.asarray(images["macro"]), _smooth_image((40, 60), 2))


def test_other_files_in_directory(tmp_path):
    level0 = _write_test_dicom(tmp_path)
    # a copy, another slide, and an incomplete file
    shutil.copy(tmp_path / "level0_1.dcm", tmp_path / "copy.dcm")
    shutil.copy(tmp_path / "level0_1.dcm", tmp_path / "other.dcm")
    _change(tmp_path / "other.dcm", SeriesInstanceUID="1.2.3")
    data = tmp_path.joinpath("level0_1.dcm").read_bytes()
    tmp_path.joinpath("incomplete.dcm").write_bytes(data[:140])

    slide = TiffSlide(tmp_path / "level0_1.dcm")
    assert slide.level_dimensions == ((200, 300), (100, 150))
    # files are often named after their uid
    pth = tmp_path / "1.2.840.10008"
    shutil.copy(tmp_path / "level0_1.dcm", pth)
    assert TiffSlide(pth).dimensions == level0.shape[1::-1]


def test_single_focal_plane_is_preferred(tmp_path):
    _write_test_dicom(tmp_path)
    stack = tmp_path / "stack"
    stack.mkdir()
    _write_test_dicom(stack, focal_planes=3)
    shutil.move(stack / "level0_1.dcm", tmp_path / "a_stack.dcm")
    slide = TiffSlide(tmp_path / "a_stack.dcm")
    assert slide.level_count == 2
    assert slide.properties["dicom.TotalPixelMatrixFocalPlanes"] == "1"


def test_open_with_fsspec_and_pickle(dicom):
    pth, level0 = dicom
    fs = fsspec.filesystem("memory")
    fs.put(str(pth), "/dicom", recursive=True)
    try:
        slide = TiffSlide("memory://dicom/level0_1.dcm")
        slide = pickle.loads(pickle.dumps(slide))
        arr = slide.read_region((0, 0), 0, slide.dimensions, as_array=True)
        _assert_similar(arr, level0)
    finally:
        fs.rm("/dicom", recursive=True)


@pytest.mark.parametrize(
    "values, error, match",
    [
        ({"SOPClassUID": "1.2.3"}, ValueError, "not a DICOM whole slide"),
        ({"SamplesPerPixel": 1}, NotImplementedError, "8-bit RGB"),
        ({"NumberOfOpticalPaths": 2}, NotImplementedError, "optical path"),
        ({"PhotometricInterpretation": "HSV"}, NotImplementedError, "photometric"),
        ({"SOPInstanceUID": "1.2.3"}, ValueError, "multiple images"),
    ],
)
def test_unsupported_slides(tmp_path, values, error, match):
    _write_test_dicom(tmp_path)
    pth = tmp_path / "level0_1.dcm"
    shutil.copy(pth, tmp_path / "level0_copy.dcm")
    ds = pydicom.dcmread(pth)
    for key, value in values.items():
        setattr(ds, key, value)
    if "SOPClassUID" in values:
        ds.file_meta.MediaStorageSOPClassUID = values["SOPClassUID"]
    ds.save_as(pth)
    with pytest.raises(error, match=match):
        TiffSlide(pth)


def test_missing_frames(tmp_path):
    _write_test_dicom(tmp_path)
    pth = tmp_path / "level0_1.dcm"
    _change(pth, TotalPixelMatrixRows=1000)
    slide = TiffSlide(pth)
    with pytest.raises(ValueError, match="expected 84 frames"):
        slide.read_region((0, 0), 0, (10, 10))


def test_pydicom_is_optional(dicom, monkeypatch):
    pth, _ = dicom
    monkeypatch.setitem(sys.modules, "pydicom", None)
    with pytest.raises(ImportError, match=r"tiffslide\[dicom\]"):
        TiffSlide(pth / "level0_1.dcm")
