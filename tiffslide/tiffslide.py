from __future__ import annotations

import io
import itertools
import math
import os.path
import threading
import weakref
from collections.abc import Iterator
from collections.abc import Mapping
from fractions import Fraction
from functools import cached_property
from itertools import count
from types import TracebackType
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import TypeVar
from typing import overload
from warnings import warn
from xml.etree import ElementTree

import numpy as np
import tifffile
import zarr
from fsspec import AbstractFileSystem
from fsspec.core import url_to_fs
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.reference import ReferenceFileSystem
from PIL import Image
from PIL import ImageCms
from tifffile import TiffFile
from tifffile import TiffFileError as TiffFileError
from tifffile import TiffPage
from tifffile import TiffPageSeries
from tifffile.tifffile import svs_description_metadata

from tiffslide._bif import get_bif_level_downsamples
from tiffslide._bif import get_bif_series_name
from tiffslide._bif import parse_bif_layout
from tiffslide._bif import parse_bif_metadata
from tiffslide._compat import NotTiffFile
from tiffslide._dicom import DicomFile
from tiffslide._leica import parse_leica_scn
from tiffslide._mirax import MiraxFile
from tiffslide._ndpi import get_ndpi_levels
from tiffslide._ndpi import get_scaled_level_size
from tiffslide._quickhash import quickhash1_tiff
from tiffslide._source import SlideSource
from tiffslide._types import OpenFileLike
from tiffslide._types import PathOrFileOrBufferLike
from tiffslide._types import SeriesCompositionInfo
from tiffslide._types import Slice3D
from tiffslide._types import TiffFileIO
from tiffslide._virtual import VirtualFile
from tiffslide._vms import VmsFile
from tiffslide._zarr import get_zarr_depth_and_dtype
from tiffslide._zarr import get_zarr_selection
from tiffslide._zarr import get_zarr_store

if TYPE_CHECKING:
    import numpy.typing as npt


__all__ = [
    "PROPERTY_NAME_COMMENT",
    "PROPERTY_NAME_VENDOR",
    "PROPERTY_NAME_QUICKHASH1",
    "PROPERTY_NAME_BACKGROUND_COLOR",
    "PROPERTY_NAME_OBJECTIVE_POWER",
    "PROPERTY_NAME_MPP_X",
    "PROPERTY_NAME_MPP_Y",
    "PROPERTY_NAME_BOUNDS_X",
    "PROPERTY_NAME_BOUNDS_Y",
    "PROPERTY_NAME_BOUNDS_WIDTH",
    "PROPERTY_NAME_BOUNDS_HEIGHT",
    "TiffSlide",
    "TiffFileError",
    "NotTiffSlide",
]

# all relevant tifffile version numbers work with this.
_TIFFFILE_VERSION = tuple(
    int(x) if x.isdigit() else x for x in tifffile.__version__.split(".")
)

# === Constants to support drop-in ===
PROPERTY_NAME_COMMENT = "tiffslide.comment"
PROPERTY_NAME_VENDOR = "tiffslide.vendor"
PROPERTY_NAME_QUICKHASH1 = "tiffslide.quickhash-1"
PROPERTY_NAME_BACKGROUND_COLOR = "tiffslide.background-color"
PROPERTY_NAME_OBJECTIVE_POWER = "tiffslide.objective-power"
PROPERTY_NAME_MPP_X = "tiffslide.mpp-x"
PROPERTY_NAME_MPP_Y = "tiffslide.mpp-y"
PROPERTY_NAME_BOUNDS_X = "tiffslide.bounds-x"
PROPERTY_NAME_BOUNDS_Y = "tiffslide.bounds-y"
PROPERTY_NAME_BOUNDS_WIDTH = "tiffslide.bounds-width"
PROPERTY_NAME_BOUNDS_HEIGHT = "tiffslide.bounds-height"


# instances that need to reopen their files after a fork
_forkable_slides: weakref.WeakSet[TiffSlide] = weakref.WeakSet()


def _reset_slides_after_fork() -> None:
    for slide in list(_forkable_slides):
        slide._after_fork_in_child()


# only available on platforms that support fork
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_slides_after_fork)


class TiffSlide:
    """
    tifffile backed whole slide image container emulating openslide.OpenSlide

    Notes
    -----
    Instances can be pickled and can be used in forked processes. The slide is
    then opened again in the other process when it's first accessed.
    """

    _tifffile_cls: type[Any] = TiffFile
    _closed = False
    _series: int | None = None
    _integer_downsamples: bool = False

    def __init__(
        self,
        filename: PathOrFileOrBufferLike,
        *,
        series: int | None = None,
        integer_downsamples: bool = False,
        tifffile_options: dict[str, Any] | None = None,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        """TiffSlide constructor

        Parameters
        ----------
        filename:
            a local filename or a fsspec urlpath or a file object
        series:
            index of the image series to use as the slide. By default, the main
            image is selected like in openslide. The available series are listed
            in `TiffSlide(...).ts_tifffile.series`. The properties of a manually
            selected series only contain its own metadata, and series of Leica SCN
            files are not composited.
        integer_downsamples:
            Report downsamples as integers. Downsamples are calculated from the
            size of the levels like in openslide, which returns for example 4.0001
            instead of 4.0 if the size of level 0 isn't divisible by 4. This also
            changes which pixels `read_region` returns for lower resolution levels.
            Downsamples that aren't explained by rounding the size are unchanged.
        tifffile_options:
            a dictionary with keyword arguments passed to the TiffFile constructor
        storage_options:
            a dictionary with keyword arguments passed to fsspec
        """
        source = SlideSource(
            _prepare_tifffile,
            filename,
            storage_options=storage_options,
            tifffile_options=tifffile_options,
            _cls=self._tifffile_cls,
        )
        # can raise TiffFileError
        self._init_from_source(source, open_file=source.open())

        if series is not None:
            series_count = len(self._tifffile.series)
            if not 0 <= series < series_count:
                self.close()
                raise IndexError(
                    f"series={series!r} is out of range, the file has {series_count} series"
                )
            self._series = series
        self._integer_downsamples = integer_downsamples

    def _init_from_source(self, source: SlideSource, *, open_file: Any) -> None:
        self._source = source
        self._open_file = open_file
        self._init_locks()
        _forkable_slides.add(self)

    def _init_locks(self) -> None:
        # per-thread zarr_group cache
        self._zarr_local: threading.local = threading.local()
        self._zarr_lock: threading.Lock = threading.Lock()
        self._open_lock: threading.Lock = threading.Lock()

    def _after_fork_in_child(self) -> None:
        """stop using resources that are shared with the parent process

        Forked processes share the position of open files, so reading from them
        in multiple processes returns wrong data.
        """
        self._init_locks()
        self.__dict__.pop("associated_images", None)
        if not self._closed:
            self._open_file = None

    @property
    def _tifffile(self) -> Any:
        """the object backing the slide, reopened if used in a new process"""
        if self._open_file is None:
            with self._open_lock:
                if self._closed:
                    raise ValueError("slide is closed")
                if self._open_file is None:
                    self._open_file = self._source.reopen()
        return self._open_file

    def __getstate__(self) -> dict[str, Any]:
        if self._closed:
            raise ValueError("can't pickle a closed slide")
        state: dict[str, Any] = {
            "_source": self._source,
            "_series": self._series,
            "_integer_downsamples": self._integer_downsamples,
        }
        for name in ("properties", "_profile"):
            if name in self.__dict__:
                # prevents parsing the metadata again
                state[name] = self.__dict__[name]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._open_file = None
        self._init_locks()
        _forkable_slides.add(self)

    @property
    def ts_tifffile(self) -> TiffFile:
        """get the underlying tifffile instance"""
        # backwards compatibility
        if isinstance(self._tifffile, ReferenceFileSystem):
            raise RuntimeError(
                "instance is backed by kerchunk: no ts_tifffile available"
            )
        elif not isinstance(self._tifffile, (TiffFile, NotTiffFile, VirtualFile)):
            raise NotImplementedError(
                f"instance backed by {type(self._tifffile).__name__}"
            )
        return self._tifffile  # type: ignore[return-value]

    def __enter__(self) -> TiffSlide:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """close the slide"""
        try:
            grp = self._zarr_local.zarr_group
        except AttributeError:
            pass
        else:
            try:
                grp.store.close()
            except AttributeError:
                pass
            del grp
        if hasattr(self._open_file, "close"):
            # filesystems of kerchunk-backed slides don't need to be closed
            self._open_file.close()
        self._closed = True

    def __repr__(self) -> str:
        fn = _get_filename(self._tifffile)
        r = repr(fn) if fn else "<unknown filename ...>"
        return f"{type(self).__name__}({r})"

    @classmethod
    def detect_format(
        cls,
        filename: PathOrFileOrBufferLike,
        *,
        tifffile_options: dict[str, Any] | None = None,
        storage_options: dict[str, Any] | None = None,
    ) -> str | None:
        """return the detected format as a str or None if unknown/unimplemented"""
        try:
            tf = _prepare_tifffile(
                filename,
                tifffile_options=tifffile_options,
                storage_options=storage_options,
                _cls=TiffFile,
            )
        except TiffFileError:
            return None
        with tf as t:
            return _PropertyParser.detect_format(t)

    @cached_property
    def dimensions(self) -> tuple[int, int]:
        """return the width and height of level 0"""
        prop = self.properties
        return (
            prop["tiffslide.level[0].width"],
            prop["tiffslide.level[0].height"],
        )

    @cached_property
    def level_count(self) -> int:
        """return the number of levels"""
        prop = self.properties
        lvl = 1
        while f"tiffslide.level[{lvl}].width" in prop:
            lvl += 1
        return lvl

    @cached_property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]:
        """return the dimensions of levels as a list"""
        prop = self.properties
        lvl_dims = [self.dimensions]
        for lvl in count(1):
            try:
                lvl_dim = (
                    prop[f"tiffslide.level[{lvl}].width"],
                    prop[f"tiffslide.level[{lvl}].height"],
                )
            except KeyError:
                break
            else:
                lvl_dims.append(lvl_dim)
        return tuple(lvl_dims)

    @cached_property
    def level_downsamples(self) -> tuple[float, ...]:
        """return the downsampling factors of levels as a list"""
        prop = self.properties
        return tuple(
            prop[f"tiffslide.level[{lvl}].downsample"]
            for lvl in range(self.level_count)
        )

    @cached_property
    def properties(self) -> dict[str, Any]:
        """image properties / metadata as a dict"""
        md = _PropertyParser(self._tifffile, series=self._series).parse()
        if self._integer_downsamples:
            _round_downsamples(md)
        return md

    @cached_property
    def associated_images(self) -> _LazyAssociatedImagesDict:
        """return associated images as a mapping of names to PIL images"""
        tf = self.ts_tifffile
        if self._series is None and getattr(tf, "is_scn", False):
            macro = parse_leica_scn(tf.scn_metadata or "").macro_image
            if macro is None:
                return _LazyAssociatedImagesDict([])
            return _LazyAssociatedImagesDict(
                [tf.series[macro.series_index]], names=["macro"]
            )

        idx = self.properties["tiffslide.series-index"]
        series = tf.series[idx + 1 :]
        if self._series is not None:
            series = tf.series[:idx] + series
        if getattr(tf, "is_bif", False):
            names = [get_bif_series_name(s) for s in series]
            return _LazyAssociatedImagesDict(series, names=names)
        return _LazyAssociatedImagesDict(series)

    @cached_property
    def color_profile(self) -> ImageCms.ImageCmsProfile | None:
        """return the color profile of the image if present"""
        if self._profile is None:
            return None
        return ImageCms.getOpenProfile(io.BytesIO(self._profile))

    def get_best_level_for_downsample(self, downsample: float) -> int:
        """return the best level for a given downsampling factor"""
        if downsample <= 1.0:
            return 0
        for lvl, ds in enumerate(self.level_downsamples):
            if ds > downsample:
                return lvl - 1
        return self.level_count - 1

    @property
    def zarr_group(self) -> zarr.Group:
        """return the tiff image as a zarr-like group

        NOTE: this is extra functionality and not part of the drop-in behaviour
        """
        try:
            return self._zarr_local.zarr_group  # type: ignore[no-any-return]
        except AttributeError:
            pass

        try:
            _num_decode = os.environ["TIFFSLIDE_NUM_DECODE_THREADS"]
        except KeyError:
            num_decode_threads = None  # half of num CPU
        else:
            if _num_decode:
                num_decode_threads = int(_num_decode)
            else:
                num_decode_threads = None

        with self._zarr_lock:
            store = get_zarr_store(
                self.properties,
                self._tifffile,
                num_decode_threads=num_decode_threads,
            )
            grp = zarr.open_group(store, mode="r", zarr_format=3)
            self._zarr_local.zarr_group = grp
        return grp

    @property
    def ts_zarr_grp(self) -> zarr.Group:
        """use .zarr_group instead"""
        # backwards compatibility
        return self.zarr_group

    @overload
    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
    ) -> Image.Image: ...

    @overload
    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
        *,
        as_array: Literal[False] = ...,
        padding: bool = ...,
    ) -> Image.Image: ...

    @overload
    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
        *,
        as_array: Literal[True] = ...,
        padding: bool = ...,
    ) -> npt.NDArray[np.int_]: ...

    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
        *,
        as_array: bool = False,
        padding: bool = True,
    ) -> Image.Image | npt.NDArray[np.int_]:
        """return the requested region as a PIL.Image

        Parameters
        ----------
        location :
            pixel location (x, y) in level 0 of the image
        level :
            target level used to read the image
        size :
            size (width, height) of the requested region
        as_array :
            if True, return the region as numpy array
        padding :
            if True, will ensure that the size of the returned image is deterministic.
        """
        base_x, base_y = map(int, location)
        _rw, _rh = map(int, size)
        axes = self.properties["tiffslide.series-axes"]

        try:
            if level < 0:
                raise IndexError
            level_w, level_h = self.level_dimensions[level]
        except IndexError:
            if not padding:
                raise IndexError(f"level={level} out of range")
            warn(
                f"level={level} is out-of-bounds, but padding is requested",
                stacklevel=2,
            )

            depth, dtype = get_zarr_depth_and_dtype(self.zarr_group, axes)
            empty = np.zeros((_rh, _rw, depth), dtype=dtype)
            return empty if as_array else self._to_image(empty)

        rx0, ry0 = self._read_region_loc_transform((base_x, base_y), level)
        rx1 = rx0 + _rw
        ry1 = ry0 + _rh

        in_bound = 0 <= rx0 and rx1 <= level_w and 0 <= ry0 and ry1 <= level_h
        requires_padding = padding and not in_bound

        if requires_padding:
            # compute padding
            pad_x0 = _clip(-rx0, 0, _rw)
            pad_x1 = _clip(rx1 - level_w, 0, _rw)
            pad_y0 = _clip(-ry0, 0, _rh)
            pad_y1 = _clip(ry1 - level_h, 0, _rh)

        if not in_bound:
            # crop coord to valid zone
            rx0 = _clip(rx0, 0, level_w)
            rx1 = _clip(rx1, 0, level_w)
            ry0 = _clip(ry0, 0, level_h)
            ry1 = _clip(ry1, 0, level_h)

        selection: Slice3D
        if axes == "YXS":
            selection = slice(ry0, ry1), slice(rx0, rx1), slice(None)
        elif axes == "CYX":
            selection = slice(None), slice(ry0, ry1), slice(rx0, rx1)
        elif axes == "YX":
            selection = slice(ry0, ry1), slice(rx0, rx1), ...
        else:
            raise NotImplementedError(f"axes={axes!r}")

        arr: npt.NDArray[np.int_] = get_zarr_selection(
            self.zarr_group,
            selection=selection,
            level=level,
        )

        if axes == "CYX":
            arr = arr.transpose((1, 2, 0))
        elif axes == "YX":
            arr = arr[..., np.newaxis]

        if requires_padding:
            if arr.shape[0] == 0 or arr.shape[1] == 0:
                warn(
                    f"location={location!r}, level={level}, size={size!r} is out-of-bounds, but padding is requested",
                    stacklevel=2,
                )

            # noinspection PyUnboundLocalVariable
            arr = np.pad(
                arr,
                ((pad_y0, pad_y1), (pad_x0, pad_x1), (0, 0)),
                mode="constant",
                constant_values=0,
            )

        return arr if as_array else self._to_image(arr)

    def _to_image(self, arr: npt.NDArray[np.int_]) -> Image.Image:
        """convert an array with axes YXS to a PIL.Image"""
        image = Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr)
        if self._profile is not None:
            image.info["icc_profile"] = self._profile
        return image

    def _read_region_loc_transform(
        self, location: tuple[int, int], level: int
    ) -> tuple[int, int]:
        """return the location at the provided level

        Notes
        -----
        Overwrite in subclasses in case you want to change the default
        interpretation of the `loc` argument in `read_region()`.

        """
        base_x, base_y = location
        level_ds = self.level_downsamples[level]
        rx0 = int(base_x / level_ds)
        ry0 = int(base_y / level_ds)
        return rx0, ry0

    def get_thumbnail(
        self, size: tuple[int, int], *, use_embedded: bool = False
    ) -> Image.Image:
        """return the thumbnail of the slide as a PIL.Image with a maximum size

        Parameters
        ----------
        size:
            width,height tuple defining maximum size of the thumbnail in each direction.
            the thumbnail itself keeps the image aspect ratio
        use_embedded:
            if True uses the embedded thumbnail in the image (if available and smaller
            than the highest level) to generate the thumbnail image

        """
        slide_w, slide_h = self.dimensions
        thumb_w, thumb_h = size
        downsample = max(slide_w / thumb_w, slide_h / thumb_h)
        level = self.get_best_level_for_downsample(downsample)

        level_w, level_h = self.level_dimensions[level]

        embedded_w = embedded_h = 0
        if use_embedded and "thumbnail" in self.associated_images:
            series = self.associated_images.series_map["thumbnail"]
            embedded_w, embedded_h = series.shape[1::-1]

        if (
            thumb_w <= embedded_w
            and thumb_h <= embedded_h
            and embedded_w * embedded_h < level_w * level_h
        ):
            # read the embedded thumbnail if it has fewer pixels
            img = self.associated_images["thumbnail"]
        else:
            # read the best suited level
            img = self.read_region((0, 0), level, (level_w, level_h))

        # now composite the thumbnail
        thumb = Image.new(
            mode=img.mode,
            size=img.size,
            color=f"#{self.properties[PROPERTY_NAME_BACKGROUND_COLOR] or 'ffffff'}",
        )
        thumb.paste(img, box=None, mask=None)
        try:
            thumb.thumbnail(size, Image.Resampling.LANCZOS)
        except ValueError:
            # see: https://github.com/python-pillow/Pillow/blob/95cff6e959/src/libImaging/Resample.c#L559-L588
            thumb.thumbnail(size, Image.Resampling.NEAREST)
        if self._profile is not None:
            thumb.info["icc_profile"] = self._profile
        return thumb

    @cached_property
    def _profile(self) -> bytes | None:
        """return the color profile of the image if present"""
        parser = _IccParser(self._tifffile, series=self._series)
        return parser.parse()


class NotTiffSlide(TiffSlide):
    """fallback for images that are not tiff files"""

    _tifffile_cls = NotTiffFile

    def _after_fork_in_child(self) -> None:
        # the decoded image is in memory, no need to open it again
        self._init_locks()

    @classmethod
    def detect_format(
        cls,
        filename: PathOrFileOrBufferLike,
        *,
        tifffile_options: dict[str, Any] | None = None,
        storage_options: dict[str, Any] | None = None,
    ) -> str | None:
        """return the detected format as a str or None if unknown/unimplemented"""
        try:
            tf = _prepare_tifffile(
                filename,
                tifffile_options=tifffile_options,
                storage_options=storage_options,
                _cls=NotTiffFile,
            )
        except ValueError:
            return None
        with tf as t:
            # noinspection PyProtectedMember
            return t.pages[0]._codec


class _LazyAssociatedImagesDict(Mapping[str, Image.Image]):
    """lazily load associated images"""

    def __init__(self, series: list[TiffPageSeries], names: list[str] | None = None):
        if names is None:
            names = [s.name.lower() for s in series]
        self.series_map: dict[str, TiffPageSeries] = dict(zip(names, series))
        self._m: dict[str, Image.Image] = {}

    def __repr__(self) -> str:
        args = ", ".join(
            f"{name!r}: <lazy-loaded PIL.Image.Image size={s.shape[1]}x{s.shape[0]} ...>"
            for name, s in self.series_map.items()
        )
        # pretend to be a normal dictionary
        return f"{{{args}}}"

    def __getitem__(self, k: str) -> Image.Image:
        if k in self._m:
            return self._m[k]
        else:
            s = self.series_map[k]
            self._m[k] = img = Image.fromarray(s.asarray())
            return img

    def __len__(self) -> int:
        return len(self.series_map)

    def __iter__(self) -> Iterator[str]:
        yield from self.series_map


TF = TypeVar("TF", TiffFile, NotTiffFile)


def _open_virtual_file(fs: AbstractFileSystem, path: str) -> VirtualFile | None:
    """open slides that don't consist of a single tiff file"""
    for file_cls in (MiraxFile, VmsFile, DicomFile):
        if file_cls.detect(fs, path):
            return file_cls(fs, path)
    return None


def _prepare_tifffile(
    fb: PathOrFileOrBufferLike,
    *,
    tifffile_options: dict[str, Any] | None = None,
    storage_options: dict[str, Any] | None = None,
    _cls: type[TF] = TiffFile,  # type: ignore[assignment]
) -> TF:
    """prepare a TiffFile instance

    Allows providing fsspec urlpaths as well as fsspec OpenFile instances directly.

    Parameters
    ----------
    fb:
        an urlpath like string, a fsspec OpenFile like instance or a buffer like instance
    tifffile_options:
        keyword arguments passed to tifffile.TiffFile
    storage_options:
        keyword arguments passed to fsspec AbstractFileSystem.open()
    """
    tf_kw: dict[str, Any] = dict(tifffile_options or {})
    st_kw: dict[str, Any] = dict(storage_options or {})

    def _warn_unused_storage_options(kw: Any) -> None:
        if kw:
            warn(
                "storage_options ignored when providing file or buffer like object",
                stacklevel=3,
            )

    _monkey_patch()

    if isinstance(fb, TiffFileIO):
        # provided an IO stream like instance
        _warn_unused_storage_options(st_kw)

        return _cls(fb, **tf_kw)  # type: ignore[arg-type]

    elif isinstance(fb, OpenFileLike):
        # provided a fsspec compatible OpenFile instance
        _warn_unused_storage_options(st_kw)

        fs, path = fb.fs, fb.path

        if _cls is TiffFile:
            virtual_file = _open_virtual_file(fs, path)
            if virtual_file is not None:
                return virtual_file  # type: ignore[return-value]

        # set name for tifffile.FileHandle
        if "name" not in tf_kw:
            if hasattr(fb, "full_name"):
                name = os.path.basename(fb.full_name)  # type: ignore
            else:
                name = os.path.basename(path)
            tf_kw["name"] = name

        return _cls(fs.open(path), **tf_kw)

    elif isinstance(fb, (str, os.PathLike)):
        # provided a string like url
        urlpath = os.fspath(fb)
        fs, path = url_to_fs(urlpath, **st_kw)

        if _cls is TiffFile:
            virtual_file = _open_virtual_file(fs, path)
            if virtual_file is not None:
                return virtual_file  # type: ignore[return-value]

        if isinstance(fs, LocalFileSystem):
            return _cls(path, **tf_kw)
        else:
            # set name for tifffile.FileHandle
            if "name" not in tf_kw:
                tf_kw["name"] = os.path.basename(path)

            return _cls(fs.open(path), **tf_kw)

    else:
        # let's try anyways ...
        _warn_unused_storage_options(st_kw)

        return _cls(fb, **tf_kw)


# --- property / metadata related functionality -------------------------------


def _round_downsamples(md: dict[str, Any]) -> None:
    """replace downsamples with integers if they only differ due to rounded sizes"""
    size0 = md["tiffslide.level[0].width"], md["tiffslide.level[0].height"]
    for lvl in itertools.count():
        prefix = f"tiffslide.level[{lvl}]"
        if f"{prefix}.downsample" not in md:
            break
        size = md[f"{prefix}.width"], md[f"{prefix}.height"]
        downsample = round(md[f"{prefix}.downsample"])
        if all(abs(s0 - s * downsample) < downsample for s0, s in zip(size0, size)):
            md[f"{prefix}.downsample"] = float(downsample)


class _PropertyParser:
    """parse tiffslide properties for different slide types"""

    vendor_map = dict(
        svs="aperio",
        scn="leica",
        bif="ventana",
        ndpi="hamamatsu",
        philips="philips_tiff",
        # add more when needed
    )

    def __init__(self, tf: TiffFile, *, series: int | None = None) -> None:
        self._tf = tf
        self._series = series

    @staticmethod
    def new_metadata() -> dict[str, Any]:
        return dict.fromkeys(
            [
                PROPERTY_NAME_COMMENT,
                PROPERTY_NAME_VENDOR,
                PROPERTY_NAME_QUICKHASH1,
                PROPERTY_NAME_BACKGROUND_COLOR,
                PROPERTY_NAME_OBJECTIVE_POWER,
                PROPERTY_NAME_MPP_X,
                PROPERTY_NAME_MPP_Y,
                PROPERTY_NAME_BOUNDS_X,
                PROPERTY_NAME_BOUNDS_Y,
                PROPERTY_NAME_BOUNDS_WIDTH,
                PROPERTY_NAME_BOUNDS_HEIGHT,
            ]
        )

    @classmethod
    def detect_format(cls, tf: TiffFile | VirtualFile) -> str:
        if isinstance(tf, VirtualFile):
            return tf.vendor
        for prop, vendor in cls.vendor_map.items():
            if getattr(tf, f"is_{prop}"):
                return vendor
        return "generic-tiff"

    @classmethod
    def collect_level_info(cls, series: TiffPageSeries) -> dict[str, Any]:
        # calculate level info
        md: dict[str, Any] = {}
        if series.ndim not in (2, 3):
            raise NotImplementedError(
                "currently no support for series.ndim not in (2, 3)"
            )

        axes = md["tiffslide.series-axes"] = series.axes

        if axes == "YXS":
            h0, w0, _ = map(int, series.shape)
            level_dimensions = ((lvl.shape[1], lvl.shape[0]) for lvl in series.levels)
        elif axes == "CYX":
            _, h0, w0 = map(int, series.shape)
            level_dimensions = ((lvl.shape[2], lvl.shape[1]) for lvl in series.levels)
        elif axes == "YX":
            h0, w0 = map(int, series.shape)
            level_dimensions = ((lvl.shape[1], lvl.shape[0]) for lvl in series.levels)
        else:
            raise NotImplementedError(f"series with axes={axes!r} not supported yet")

        for lvl, (width, height) in enumerate(level_dimensions):
            downsample = ((w0 / width) + (h0 / height)) / 2.0
            page: TiffPage = series.levels[lvl][0]  # type: ignore[assignment]
            md[f"tiffslide.level[{lvl}].downsample"] = downsample
            md[f"tiffslide.level[{lvl}].height"] = int(height)
            md[f"tiffslide.level[{lvl}].width"] = int(width)
            md[f"tiffslide.level[{lvl}].tile-height"] = page.tilelength
            md[f"tiffslide.level[{lvl}].tile-width"] = page.tilewidth
        return md

    @classmethod
    def parse_tiff_tags(cls, series: TiffPageSeries) -> dict[str, Any]:
        """return the tiff tags that openslide exposes as properties"""
        tags = series[0].tags  # type: ignore[union-attr]
        md: dict[str, Any] = {}
        if not tags:
            # not a tiff file
            return md

        for name in (
            "Make",
            "Model",
            "Software",
            "DateTime",
            "Artist",
            "HostComputer",
            "Copyright",
            "DocumentName",
        ):
            value = tags.valueof(name)
            if isinstance(value, str) and value:
                md[f"tiff.{name}"] = value

        for name in ("XResolution", "YResolution", "XPosition", "YPosition"):
            try:
                md[f"tiff.{name}"] = float(Fraction(*tags[name].value))
            except (KeyError, TypeError, ArithmeticError):
                pass

        unit = tags.valueof("ResolutionUnit", default=tifffile.RESUNIT.INCH)
        try:
            md["tiff.ResolutionUnit"] = tifffile.RESUNIT(unit).name.lower()
        except ValueError:
            md["tiff.ResolutionUnit"] = "unknown"
        return md

    def quickhash(
        self, series: TiffPageSeries, property_page: TiffPage | None = None
    ) -> str | None:
        """return the quickhash-1 of the smallest level that's stored in the file"""
        level_page: Any = series.levels[-1][0]
        if not isinstance(level_page, TiffPage):
            # not a tiff file
            return None
        if len(level_page.treeindex) > 1:
            # openslide ignores levels stored in SubIFDs
            level_page = series[0]
        if property_page is None:
            property_page = self._tf.pages[0]  # type: ignore[assignment]
        return quickhash1_tiff(level_page, property_page)  # type: ignore[arg-type]

    @classmethod
    def recover_mpp(cls, md: dict[str, Any]) -> dict[str, Any]:
        """recover mpp from tiff tag properties"""
        scale = {
            "inch": 25400.0,
            "centimeter": 10000.0,
            "millimeter": 1000.0,
            "micrometer": 1.0,
        }.get(md.get("tiff.ResolutionUnit", ""))
        x_resolution = md.get("tiff.XResolution")
        y_resolution = md.get("tiff.YResolution")
        if not (scale and x_resolution and y_resolution):
            return {}
        return {
            PROPERTY_NAME_MPP_X: scale / x_resolution,
            PROPERTY_NAME_MPP_Y: scale / y_resolution,
        }

    def parse(self) -> dict[str, Any]:
        fmt = self.detect_format(self._tf)
        # leica files consist of multiple main images
        # and series=0 returns the tiles of ventana files without stitching
        is_default_series = self._series == 0 and fmt not in ("leica", "ventana")
        if self._series is not None and not is_default_series:
            return self.parse_series(self._series, vendor=fmt)
        if isinstance(self._tf, VirtualFile):
            return self.parse_virtual_file(self._tf)
        fmt = fmt.replace("-", "_")  # generic-tiff
        return getattr(self, f"parse_{fmt}")()  # type: ignore

    def parse_virtual_file(self, file: VirtualFile) -> dict[str, Any]:
        """parse properties of slides that don't consist of a single tiff file"""
        md = self.new_metadata()
        md[PROPERTY_NAME_VENDOR] = file.vendor
        md["tiffslide.series-index"] = 0
        md.update(self.collect_level_info(self._tf.series[0]))
        md.update(file.get_properties())
        return md

    def parse_series(self, idx: int, *, vendor: str) -> dict[str, Any]:
        """parse properties of a specific series, ignoring metadata of the main image"""
        series = self._tf.series[idx]
        page: TiffPage = series[0]  # type: ignore[assignment]

        md = self.new_metadata()
        if vendor != "generic-tiff":
            md[PROPERTY_NAME_VENDOR] = vendor
        desc = _check_page_description_encoding(page)
        md["tiff.ImageDescription"] = desc
        md[PROPERTY_NAME_COMMENT] = desc or None
        md["tiffslide.series-index"] = idx
        md.update(self.parse_tiff_tags(series))
        md.update(self.recover_mpp(md))
        md.update(self.collect_level_info(series))
        md[PROPERTY_NAME_QUICKHASH1] = self.quickhash(series, page)
        return md

    def parse_aperio(self) -> dict[str, Any]:
        """parse Aperio SVS properties"""
        md = self.new_metadata()

        # parse metadata from description
        page: TiffPage = self._tf.pages[0]  # type: ignore[assignment]
        desc = _check_page_description_encoding(page)
        md.update(_parse_metadata_aperio(desc))
        md["tiff.ImageDescription"] = desc

        # get series 0
        series0 = self._tf.series[0]
        md["tiffslide.series-index"] = 0  # svs standard

        md.update(self.parse_tiff_tags(series0))

        # in case mpp wasn't available recover from tags
        if not _has_mpp(md):
            md.update(self.recover_mpp(md))

        # collect level info
        md.update(self.collect_level_info(series0))
        md[PROPERTY_NAME_QUICKHASH1] = self.quickhash(series0)

        return md

    def parse_leica(self) -> dict[str, Any]:
        """parse leica SCN properties"""
        md = self.new_metadata()

        # parse metadata from scn xml
        desc = self._tf.scn_metadata
        md["tiff.ImageDescription"] = desc
        md[PROPERTY_NAME_COMMENT] = desc
        md[PROPERTY_NAME_VENDOR] = "leica"

        collection = parse_leica_scn(desc or "")
        main_images = collection.main_images
        if not main_images:
            raise ValueError("no non-macro images in file")
        image0 = main_images[0]
        series0 = self._tf.series[image0.series_index]

        md.update(self.parse_tiff_tags(series0))

        leica_md = {
            "leica.aperture": image0.aperture and float(image0.aperture),
            "leica.barcode": collection.barcode,
            "tiffslide.barcode": collection.barcode,
            "leica.creation-date": image0.creation_date,
            "leica.device-model": image0.device_model,
            "leica.device-version": image0.device_version,
            "leica.illumination-source": image0.illumination_source,
            "leica.objective": image0.objective and float(image0.objective),
        }
        md.update({k: v for k, v in leica_md.items() if v is not None})
        md[PROPERTY_NAME_OBJECTIVE_POWER] = md.get("leica.objective")

        level_count = min(len(image.dimensions) for image in main_images)
        # use the highest resolution of the images for each level
        nm_per_px = [
            min(image.nm_per_px(lvl) for image in main_images)
            for lvl in range(level_count)
        ]
        for image in main_images:
            # allow some tolerance for rounded sizes
            if abs(image.nm_per_px(0) / image0.nm_per_px(0) - 1) > 0.02:
                raise ValueError(
                    "the main images have different resolutions and can't be combined."
                    " Select a single image via TiffSlide(..., series=...)"
                )

        md[PROPERTY_NAME_MPP_X] = nm_per_px[0] / 1000.0
        md[PROPERTY_NAME_MPP_Y] = nm_per_px[0] / 1000.0

        # position of the images in level 0
        x0, y0, x1, y1 = [], [], [], []
        for idx, image in enumerate(main_images):
            x = int(image.offset_x_nm / nm_per_px[0])
            y = int(image.offset_y_nm / nm_per_px[0])
            width, height = image.dimensions[0].width, image.dimensions[0].height
            md[f"tiffslide.region[{idx}].x"] = x
            md[f"tiffslide.region[{idx}].y"] = y
            md[f"tiffslide.region[{idx}].width"] = width
            md[f"tiffslide.region[{idx}].height"] = height
            x0.append(x)
            y0.append(y)
            x1.append(x + width)
            y1.append(y + height)
        md[PROPERTY_NAME_BOUNDS_X] = min(x0)
        md[PROPERTY_NAME_BOUNDS_Y] = min(y0)
        md[PROPERTY_NAME_BOUNDS_WIDTH] = max(x1) - min(x0)
        md[PROPERTY_NAME_BOUNDS_HEIGHT] = max(y1) - min(y0)

        axes = series0.axes
        if axes not in ("YXS", "CYX", "YX"):
            raise NotImplementedError(f"series with axes={axes!r} not supported yet")

        def insert_yx(shape: tuple[int, ...], y: int, x: int) -> tuple[int, ...]:
            return tuple({"Y": y, "X": x}.get(ax, n) for ax, n in zip(axes, shape))

        # collect level info
        level_sizes = [
            (math.ceil(collection.width_nm / nm), math.ceil(collection.height_nm / nm))
            for nm in nm_per_px
        ]
        width0, height0 = level_sizes[0]
        for lvl, (width, height) in enumerate(level_sizes):
            page: Any = series0.levels[lvl][0]
            downsample = (width0 / width + height0 / height) / 2.0
            md[f"tiffslide.level[{lvl}].downsample"] = downsample
            md[f"tiffslide.level[{lvl}].height"] = height
            md[f"tiffslide.level[{lvl}].width"] = width
            md[f"tiffslide.level[{lvl}].tile-height"] = page.tilelength
            md[f"tiffslide.level[{lvl}].tile-width"] = page.tilewidth

        md["tiffslide.series-index"] = image0.series_index
        md["tiffslide.series-axes"] = axes
        md["tiffslide.series-composition"] = SeriesCompositionInfo(
            level_shapes=[
                insert_yx(series0.shape, height, width) for width, height in level_sizes
            ],
            located_series={
                image.series_index: [
                    insert_yx(
                        (0,) * len(axes),
                        int(image.offset_y_nm / nm),
                        int(image.offset_x_nm / nm),
                    )
                    for nm in nm_per_px
                ]
                for image in main_images
            },
        )

        if collection.quickhash_ifd is not None:
            md[PROPERTY_NAME_QUICKHASH1] = quickhash1_tiff(
                self._tf.pages[collection.quickhash_ifd],  # type: ignore[arg-type]
                series0[0],  # type: ignore[arg-type]
            )
        return md

    def parse_ventana(self) -> dict[str, Any]:
        """parse Ventana BIF properties"""
        md = self.new_metadata()
        series0 = self._tf.series[0]
        page: TiffPage = series0[0]  # type: ignore[assignment]

        desc = _check_page_description_encoding(page)
        md["tiff.ImageDescription"] = desc
        md[PROPERTY_NAME_COMMENT] = desc or None
        md[PROPERTY_NAME_VENDOR] = "ventana"
        md["tiffslide.series-index"] = 0

        iscan = parse_bif_metadata(self._tf.pages[0])
        md.update({f"ventana.{name}": value for name, value in iscan.items()})
        if "Magnification" in iscan:
            md[PROPERTY_NAME_OBJECTIVE_POWER] = float(iscan["Magnification"])
        if "ScanRes" in iscan:
            md[PROPERTY_NAME_MPP_X] = md[PROPERTY_NAME_MPP_Y] = float(iscan["ScanRes"])

        md.update(self.parse_tiff_tags(series0))
        if not _has_mpp(md):
            md.update(self.recover_mpp(md))
        md.update(self.collect_level_info(series0))
        md[PROPERTY_NAME_QUICKHASH1] = self.quickhash(series0, page)

        layout = parse_bif_layout(page)
        if layout is None:
            # tiles don't overlap
            return md
        for idx, area in enumerate(layout.areas):
            for name, value in zip(("x", "y", "width", "height"), layout.region(area)):
                md[f"tiffslide.region[{idx}].{name}"] = value

        columns = -(-page.imagewidth // page.tilewidth)
        rows = -(-page.imagelength // page.tilelength)
        if not layout.is_regular(columns, rows):
            for lvl, downsample in enumerate(get_bif_level_downsamples(series0)):
                width, height = layout.level_size(downsample)
                md[f"tiffslide.level[{lvl}].downsample"] = downsample
                md[f"tiffslide.level[{lvl}].width"] = width
                md[f"tiffslide.level[{lvl}].height"] = height
            md["tiffslide.series-stitched"] = True
        return md

    def parse_hamamatsu(self) -> dict[str, Any]:
        warn(
            "hamamatsu-format metadata parsing only partially implemented!",
            stacklevel=2,
        )
        md = self.parse_generic_tiff()

        # collect hamamatsu tags
        tags = self._tf.series[0][0].tags  # type: ignore[union-attr]
        tag_map = {
            "65421": "hamamatsu.SourceLens",
            "65422": "hamamatsu.XOffsetFromSlideCentre",
            "65423": "hamamatsu.YOffsetFromSlideCentre",
            "Model": "hamamatsu.Model",
        }
        for tf_t, ts_t in tag_map.items():
            tag = tags.get(tf_t)
            if tag:
                md[ts_t] = tag.value

        # add levels that can be decoded from the stored ones
        series0 = self._tf.series[0]
        levels = get_ndpi_levels(series0)
        width0, height0 = series0.shape[1::-1]
        for lvl, (idx, scale) in enumerate(levels):
            page: Any = series0.levels[idx][0]
            width, height, tile_width, tile_height = get_scaled_level_size(page, scale)
            downsample = (width0 / width + height0 / height) / 2.0
            md[f"tiffslide.level[{lvl}].downsample"] = downsample
            md[f"tiffslide.level[{lvl}].height"] = height
            md[f"tiffslide.level[{lvl}].width"] = width
            md[f"tiffslide.level[{lvl}].tile-height"] = tile_height
            md[f"tiffslide.level[{lvl}].tile-width"] = tile_width
        md["tiffslide.series-scaled-levels"] = levels

        md[PROPERTY_NAME_VENDOR] = "hamamatsu"
        if "hamamatsu.SourceLens" in md:
            md[PROPERTY_NAME_OBJECTIVE_POWER] = md["hamamatsu.SourceLens"]

        return md

    def parse_generic_tiff(self) -> dict[str, Any]:
        # todo: need to handle more supported formats in the future
        md = self.new_metadata()

        # store the description
        page: TiffPage = self._tf.pages[0]  # type: ignore[assignment]
        desc = _check_page_description_encoding(page)
        md["tiff.ImageDescription"] = desc
        md[PROPERTY_NAME_COMMENT] = desc or None

        md["tiffslide.series-index"] = 0  # use series 0
        series0 = self._tf.series[0]

        md.update(self.parse_tiff_tags(series0))

        # in case mpp wasn't available recover from tags
        if not _has_mpp(md):
            md.update(self.recover_mpp(md))

        # collect level info
        md.update(self.collect_level_info(series0))
        md[PROPERTY_NAME_QUICKHASH1] = self.quickhash(series0)
        return md

    def parse_philips_tiff(self) -> dict[str, Any]:
        """parse Philips tiff properties"""
        md = self.parse_generic_tiff()
        md[PROPERTY_NAME_COMMENT] = None  # contains the xml metadata
        if self._tf.philips_metadata is None:
            return md
        philips_metadata = ElementTree.fromstring(self._tf.philips_metadata)

        def get_first_attribute_with_name(
            root: ElementTree.Element, name: str
        ) -> str | None:
            return next(root.iterfind(f".//Attribute[@Name='{name}']")).text

        md[PROPERTY_NAME_VENDOR] = get_first_attribute_with_name(
            philips_metadata, "DICOM_MANUFACTURER"
        )
        pixel_spacing_attribute = get_first_attribute_with_name(
            philips_metadata, "DICOM_PIXEL_SPACING"
        )
        if pixel_spacing_attribute is not None:
            pixel_spacings = [
                float(element.strip('"')) * 1000
                for element in pixel_spacing_attribute.split(" ")
            ]
            mpp_y, mpp_x = pixel_spacings[0], pixel_spacings[1]
            md[PROPERTY_NAME_MPP_X] = mpp_x
            md[PROPERTY_NAME_MPP_Y] = mpp_y
        return md


def _parse_metadata_aperio(desc: str) -> dict[str, Any]:
    """Aperio SVS metadata"""
    aperio_meta = svs_description_metadata(desc)
    assert "Header" in aperio_meta

    md = {
        PROPERTY_NAME_COMMENT: desc,
        PROPERTY_NAME_VENDOR: "aperio",
        PROPERTY_NAME_QUICKHASH1: None,
        PROPERTY_NAME_BACKGROUND_COLOR: None,
        PROPERTY_NAME_OBJECTIVE_POWER: aperio_meta.get("AppMag", None),
        PROPERTY_NAME_MPP_X: aperio_meta.get("MPP", None),
        PROPERTY_NAME_MPP_Y: aperio_meta.get("MPP", None),
        PROPERTY_NAME_BOUNDS_X: None,
        PROPERTY_NAME_BOUNDS_Y: None,
        PROPERTY_NAME_BOUNDS_WIDTH: None,
        PROPERTY_NAME_BOUNDS_HEIGHT: None,
    }
    md.update({f"aperio.{k}": v for k, v in sorted(aperio_meta.items())})
    return md


class _IccParser:
    """parse ICC profile from tiff tags"""

    def __init__(
        self, tf: TiffFile | VirtualFile, *, series: int | None = None
    ) -> None:
        self._tf = tf
        self._series = series

    def parse(self) -> bytes | None:
        """return the ICC profile if present"""
        if isinstance(self._tf, VirtualFile):
            return self._tf.icc_profile if self._series is None else None
        page: Any
        if self._series is None and self._tf.is_bif:
            page = self._tf.series[0][0]
        elif self._series is None:
            page = self._tf.pages[0]
        else:
            page = self._tf.series[self._series][0]
        if isinstance(page, TiffPage) and "InterColorProfile" in page.tags:
            icc_profile = page.tags["InterColorProfile"].value
            if isinstance(icc_profile, bytes):
                return icc_profile
        return None


# --- helper functions --------------------------------------------------------


def _has_mpp(md: dict[str, Any]) -> bool:
    """check if metadata has MPP defined"""
    return md[PROPERTY_NAME_MPP_X] is not None and md[PROPERTY_NAME_MPP_Y] is not None


def _clip(x: int, min_: int, max_: int) -> int:
    """clip a value to a range"""
    return min(max(x, min_), max_)


def _get_filename(obj: Any) -> str:
    """return a filename or a placeholder"""
    if isinstance(obj, ReferenceFileSystem):
        for name in obj.templates.values():
            return name or ""
        else:
            return ""
    else:
        try:
            return obj.filename or ""
        except AttributeError:
            return ""


def _check_page_description_encoding(page: TiffPage) -> str:
    """try to return the description tag of a tiffpage"""
    value = page.description
    if isinstance(value, str) and value:
        return value

    # value was empty, try to recover
    value = page.tags.valueof(270, default="")

    if isinstance(value, str):
        return value

    elif isinstance(value, bytes) and value:
        raise TiffFileError(
            "ImageDescription tag has incompatible encoding.\n"
            "# Try setting the environment variable TIFFSLIDE_MONKEY_PATCH_NON_ASCII_DESCRIPTIONS=1\n"
            "# Or better fix your original file by running:\n"
            "$ python -m tiffslide.repair description-tag-encoding <WSI_FILENAME>",
        )

    else:
        raise ValueError(f"unsupported description type: {type(value)!r}")


# === monkey patching =================================================


def _env2bool(value: str) -> bool:
    """convert an environment variable to bool"""
    if not isinstance(value, str):
        raise TypeError(f"value must be of type str, got: {type(value).__name__}")
    value = value.lower()
    if value in {"yes", "true", "t", "y", "1"}:
        return True
    elif value in {"no", "false", "f", "n", "0", ""}:
        return False
    else:
        raise ValueError(f"could not parse value: {value!r}")


def _monkey_patch() -> None:
    """applying monkey tiffslide patches if requested"""
    if _env2bool(os.getenv("TIFFSLIDE_MONKEY_PATCH_NON_ASCII_DESCRIPTIONS", "")):
        from tiffslide.repair import monkey_patch_description_tag_encoding

        warn(
            "TIFFSLIDE_MONKEY_PATCH_NON_ASCII_DESCRIPTIONS is active!",
            RuntimeWarning,
            stacklevel=4,
        )
        monkey_patch_description_tag_encoding()
