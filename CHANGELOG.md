# tiffslide changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - ...
### Fixed
- `tiffslide`: support `zarr>=3.5`, which reads parts of uncompressed chunks and
  caused `NotImplementedError: byte_range=... not supported` when reading regions
- `tiffslide`: slides opened before a fork no longer return wrong pixels or raise
  decoder errors in the forked processes, for example in pytorch dataloaders with
  `num_workers>1`
- `tiffslide`: `read_region()` returns an image instead of an array for
  out-of-range levels, and doesn't raise a `KeyError` for Leica SCN files
- `tiffslide`: `get_thumbnail(..., use_embedded=True)` only uses the embedded
  thumbnail if both its width and height are large enough
- `tiffslide`: support reading images and thumbnails from kerchunk-backed slides
- `tiffslide`: channels and z-planes of Leica SCN files are no longer interpreted as
  additional levels
- `tiffslide`: images of Leica SCN files that aren't brightfield are ignored if there
  are brightfield images, like in openslide
- `tiffslide`: overlapping tiles of Ventana BIF files are stitched. Before, the
  overlaps were duplicated and everything was shifted. Use `TiffSlide(..., series=0)`
  to read the tiles without stitching

### Added
- `tiffslide`: `TiffSlide` instances can be pickled
- `tiffslide`: add the same `tiff.*` properties as openslide, and set
  `tiffslide.comment` for generic tiff and Hamamatsu files
- `tiffslide`: provide the `tiffslide.quickhash-1` property with the same value
  as openslide
- `tiffslide`: add `TiffSlide(..., series=...)` to select a different image of the
  file
- `tiffslide`: add `TiffSlide(..., integer_downsamples=True)` to get exact downsamples
  like `4.0` instead of `4.0001`
- `tiffslide`: add the `macro` associated image, `leica.barcode`, `leica.objective`
  and `tiffslide.region[i].*` properties for Leica SCN files
- `tiffslide`: add `ventana.*`, `tiffslide.region[i].*`, mpp and objective power
  properties for Ventana BIF files
- `tiffslide`: support 3DHISTECH Mirax slides (`.mrxs`)
- `tiffslide`: support Hamamatsu VMS slides (`.vms`)
- `tiffslide`: support DICOM slides. This requires the optional dependency `pydicom`,
  which is installed with `pip install tiffslide[dicom]`
- `tiffslide.xarray`: add `to_xarray(slide)`, which provides all levels as an
  `xarray.DataTree`. Requires `pip install tiffslide[xarray]`
- `tiffslide`: add the `tiffslide.barcode` property for DICOM and Leica SCN files

### Changed
- `tiffslide`: the associated image of Ventana BIF files is called `macro` instead of
  `overview` like in openslide
- `tiffslide`: Hamamatsu NDPI files have the same levels as in openslide. The levels
  between the stored ones are decoded from the stored tiles. This changes the index
  of the stored levels, for example level 1 has a downsample of 2 instead of 4
- `tiffslide`: associated images of Leica SCN files no longer contain the scanned
  regions that are already part of the slide
- `tiffslide`: the `tiff.ResolutionUnit` property is lowercase like in openslide,
  for example `centimeter` instead of `CENTIMETER`
- `tiffslide`: require `imagecodecs>=2026.11.11`, `fsspec>=2024.12.0`,
  `numpy>=2.1` and `pillow>=10.1.0`. Older `imagecodecs` and `fsspec` versions
  could be installed but broke reading kerchunk-backed slides
- `docs`: add documentation in `docs/source`, including examples for color
  profiles, custom metadata and AWS Lambda
- `ci`: test with the lowest supported versions of the dependencies
- `ci`: publish to PyPI via trusted publishing only when a GitHub release is
  published (no longer on tag pushes), and stop uploading to TestPyPI

## [4.0.1] - 2026-12-22
### Fixed
- `tiffslide`: support `imagecodecs>=2026.11.11` in the non-tiff fallback,
  which replaced `imread(..., return_codec=True)` with `imread(..., info=True)`
- `tests`: download the openslide test slide from mirrors if
  `openslide.cs.cmu.edu` is unreachable

### Changed
- `tiffslide`: development moved to [ap--/tiffslide](https://github.com/ap--/tiffslide),
  since `Bayer-Group/tiffslide` was seemingly taken private or removed
- `ci`: publish to PyPI via trusted publishing
- `ci`: update GitHub Actions to their latest major versions

## [4.0.0] - 2026-07-03
### Fixed
- `tiffslide`: support `tifffile>=2026.5.2` which emits zarr v3 metadata
  (`zarr.json`) from `ZarrTiffStore`, fixing `GroupNotFoundError` when reading
  slides (#100)

### Changed
- `tiffslide`: drop Python 3.11, require `>=3.12` (follows `tifffile>=2026.5.2`
  which requires Python `>=3.12`)
- `tiffslide`: require `tifffile>=2026.5.2` (drops the `tifffile<2026.5.2` pin
  introduced in 3.0.1)
- `tiffslide`: require `zarr>=3.2,<4.0`

## [3.0.1] - 2026-07-03
### Fixed
- `tiffslide`: pin `tifffile<2026.5.2` and `zarr<3.2` to avoid `GroupNotFoundError`
  when reading slides; `tifffile>=2026.5.2` switched `ZarrTiffStore` to zarr v3
  metadata (`zarr.json` / NGFF 0.5) which is incompatible with tiffslide 3.0.0 (#100)
- `environment.devenv.yml`: update outdated `python`, `tifffile`, and `zarr` pins
  to match `pyproject.toml`

## [3.0.0] - 2026-03-12
### Changed
- `tiffslide`: migrate to zarr v3
- `tiffslide`: drop Python 3.9 and 3.10, require `>=3.11`
- `tiffslide`: require `tifffile>=2025.5.21`
- `tiffslide`: require `zarr>=3.0,<4.0`
- `tiffslide`: require `fsspec>=2024.10.0`

## [2.5.1] - 2025-05-30
### Fixed
- `tiffslide`: add upper bound to tifffile

## [2.5.0] - 2024-03-07
### Changed
- `tiffslide`: pin zarr to `<3`
- `tiffslide`: drop Python=3.8
- `ci`: test against Python=3.13

### Fixed
- `tiffslide`: fix use of deprecated enums in tifffile

## [2.4.0] - 2024-02-14
### Added
- `tiffslide`: support for getting the icc profile if available

## [2.3.1] - 2023-11-30
### Fixed
- `tiffslide`: fix philips tiff mpp_x, mpp_y

## [2.3.0] - 2023-11-30
### Added
- `tiffslide`: added support for philips tiff metadata parsing

## [2.2.0] - 2023-06-10
### Changed
- `tiffslide`: drop support for Python 3.7

### Fixed
- `tiffslide._zarr`: speedup tile access by preventing double decode #72

## [2.1.2] - 2023-04-04
### Fixed
- `tiffslide`: add bounds when parsing leica metadata #68

## [2.1.1] - 2023-03-13
### Fixed
- `tiffslide`: Provide fallback support for broken images with non-ascii ImageDescription tags

## [2.1.0] - 2023-02-13
### Fixed
- `tiffslide`: fix possible inconsistency in downsampled scaling between axis

## [2.0.1] - 2023-02-09
### Fixed
- `tiffslide`: fixed missing occurrences of downsamples change

## [2.0.0] - 2023-02-09
### Changed
- `tiffslide`: the downsamples are now calculated identical to openslide (breaking)

### Fixed
- `tiffslide`: fix repr when backed by ReferenceFileSystem
- `tiffslide`: prevent deprecation warning with non-rgb images
- prevent incompatibility issues with fsspec on py3.7
- support newer pillow

## [1.10.1] - 2022-11-09
### Fixed
- `tiffslide`: support `.getitems()` fetching via ReferenceFileSystem

## [1.10.0] - 2022-10-07
### Added
- `tiffslide`: parse additional hamamatsu specific tags

### Fixed
- `tiffslide`: fix bug in `TiffSlide.get_best_level_for_downsample`

## [1.9.0] - 2022-09-18
### Added
- `tiffslide`: support single-channel 16bit svs/tiff files

## [1.8.1] - 2022-09-13
### Fixed
- `tiffslide._zarr`: unwrap the compatibility shim correctly on py37

## [1.8.0] - 2022-08-31
### Added
- `tiffslide`: allow limiting worker threads via env `TIFFSLIDE_NUM_DECODE_THREADS`

## [1.7.0] - 2022-08-23
### Added
- `tiffslide._zarr`: added experimental support for getting chunk sizes

## [1.6.0] - 2022-08-15
### Changed
- `tiffslide`: remove old svs metadata parsing compatibility patch

## [1.5.0] - 2022-07-25
### Fixed
- `tiffslide`: prevent deprecation warning with `ANTIALIAS` for `pillow>=9.1.0`

### Changed
- `tiffslide`: don't require `backports.cached_property` on python3.7 anymore

## [1.4.0] - 2022-07-15
### Added
- `tiffslide._kerchunk`: added experimental support for kerchunk serialization

## [1.3.0] - 2022-06-30
### Fixed
- compatibility: fixed scn compositing (#36)

### Added
- `TiffSlide().zarr_group` property to replace `.ts_zarr_grp` in a future version

## [1.2.1] - 2022-06-16
### Fixed
- correct padding on nonzero levels (#38)

## [1.2.0] - 2022-04-03
### Added
- compatibility: add fallback support for non-tiff images via `tiffslide.open_slide` (#19)
- make region padding configurable

### Fixed
- compatibility: support padding regions if out-of-bounds region requested (#27)
- prevent numpy scalar overflows when using np.int32 coords in `read_region` (#29)

## [1.1.1] - 2022-03-31
### Changes
- change conda environment back to have conda devenv features in a compatibility way

### Fixed
- fixes py37 zarr/tifffile version compatibility issue for installs via pypi

## [1.1.0] - 2022-03-22
### Added
- support Leica SCN format
- support using local images for tests via TIFFSLIDE_TEST_IMAGES env var

### Changes
- tiffslide: refactor .properties to simplify adding new formats
- tiffslide.deepzoom: allow JPEG2000 LOSSY

## [1.0.1] - 2022-02-24
### Fixed
- tiffslide.deepzoom: support ycbc and rgb svs with and without jpeg tables

## [1.0.0] - 2022-01-31
### Added
- docs: add stable version installation instructions

### Changed
- tiffslide: remove deprecated private method (breaking)
- tiffslide: remove obsolete internal state after using `cached_property`
- docs: update and improve the README

### Fixed
- tiffslide: complete typing overload for `read_region`
- tiffslide: change order of checks in _prepare_tifffile

## [0.3.0] - 2022-01-31
### Added
- support opening fsspec urlpaths and openfiles directly

### Fixed
- fix multithreaded access of uninitialized TiffSlide instance
- `tiffslide.deepzoom` only use rgb colorfix if needed

## [0.2.2] - 2021-11-17
### Fixed
- fix black bar artifacts on computed intermediate levels in tiffslide.deepzoom
- warnings regarding aliasing now report at the correct stack level

## [0.2.1] - 2021-09-28
### Fixed
- fix [XY]Resolution are rational numbers

## [0.2.0] - 2021-08-29
### Added
- add `use_embedded` kwarg to `TiffSlide.get_thumbnail`
- add `as_array` kwarg to `TiffSlide.get_region`

### Change
- deprecate internal `_read_region_as_array`

## [0.1.1] - 2021-08-25
### Fixed
- fixed typing with newer versions of numpy
- fixed missing mpp for generic tiffs that provide `[XY]Resolution` and `ResolutionUnit`
- allow providing OpenFile objects to `tiffslide.deepzoom`

## [0.1.0] - 2021-07-06
### Fixed
- allow passing file objects
- fix svs metadata handling (fixed upstream in tifffile)
- fix single-level svs handling

### Added
- tests via pytest
- type annotations and mypy type checking
- `TiffSlide.read_region_array` method for reading `np.ndarray`

### Changed
- removed `TiffSlide.ts_filename` attribute

## [0.0.1] - 2021-03-18
### Added
- initial release of tiffslide and

[Unreleased]: https://github.com/ap--/tiffslide/compare/v4.0.1...HEAD
[4.0.1]: https://github.com/ap--/tiffslide/compare/v4.0.0...v4.0.1
[4.0.0]: https://github.com/ap--/tiffslide/compare/v3.0.1...v4.0.0
[3.0.1]: https://github.com/ap--/tiffslide/compare/v3.0.0...v3.0.1
[3.0.0]: https://github.com/ap--/tiffslide/compare/v2.5.1...v3.0.0
[2.5.1]: https://github.com/ap--/tiffslide/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/ap--/tiffslide/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/ap--/tiffslide/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/ap--/tiffslide/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/ap--/tiffslide/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/ap--/tiffslide/compare/v2.1.2...v2.2.0
[2.1.2]: https://github.com/ap--/tiffslide/compare/v2.1.1...v2.1.2
[2.1.1]: https://github.com/ap--/tiffslide/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/ap--/tiffslide/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/ap--/tiffslide/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/ap--/tiffslide/compare/v1.10.1...v2.0.0
[1.10.1]: https://github.com/ap--/tiffslide/compare/v1.10.0...v1.10.1
[1.10.0]: https://github.com/ap--/tiffslide/compare/v1.9.0...v1.10.0
[1.9.0]: https://github.com/ap--/tiffslide/compare/v1.8.1...v1.9.0
[1.8.1]: https://github.com/ap--/tiffslide/compare/v1.8.0...v1.8.1
[1.8.0]: https://github.com/ap--/tiffslide/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/ap--/tiffslide/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/ap--/tiffslide/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/ap--/tiffslide/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/ap--/tiffslide/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/ap--/tiffslide/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/ap--/tiffslide/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/ap--/tiffslide/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/ap--/tiffslide/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/ap--/tiffslide/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/ap--/tiffslide/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/ap--/tiffslide/compare/v0.3.0...v1.0.0
[0.3.0]: https://github.com/ap--/tiffslide/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/ap--/tiffslide/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ap--/tiffslide/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ap--/tiffslide/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ap--/tiffslide/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ap--/tiffslide/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/ap--/tiffslide/tree/v0.0.1
