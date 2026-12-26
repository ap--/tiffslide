"""tiffslide._kerchunk

Test implementation of serialization and deserialization code to and from kerchunk
Don't rely on this API until it's public.

"""

from __future__ import annotations

import json
import os
import sys
from base64 import b64decode
from base64 import b64encode
from collections import ChainMap
from io import StringIO
from typing import TYPE_CHECKING
from typing import Any
from typing import TypedDict

import fsspec
from fsspec.asyn import get_loop
from fsspec.asyn import sync as _fsspec_sync
from imagecodecs.zarr import register_codecs

from tiffslide._source import SlideSource
from tiffslide._virtual import VirtualFile
from tiffslide.tiffslide import TiffSlide

if TYPE_CHECKING:
    from fsspec.implementations.reference import ReferenceFileSystem


__all__ = [
    "to_kerchunk",
    "from_kerchunk",
]


TIFFSLIDE_SPEC_VERSION = 1
KERCHUNK_SPEC_VERSION = 1


class KerchunkSpec(TypedDict):
    """simple kerchunk version 1 spec"""

    version: int
    templates: dict[str, str]
    gen: list[Any]
    refs: dict[str, Any]


def _get_stored_properties(slide: TiffSlide) -> dict[str, Any]:
    """return properties without the levels that aren't stored in the file"""
    properties = dict(slide.properties)
    scaled_levels = properties.pop("tiffslide.series-scaled-levels", None)
    if scaled_levels is None:
        return properties
    names = ("downsample", "height", "width", "tile-height", "tile-width")
    for lvl, (idx, scale) in enumerate(scaled_levels):
        for name in names:
            value = properties.pop(f"tiffslide.level[{lvl}].{name}")
            if scale == 1:
                # levels are sorted, so this never overwrites a remaining level
                properties[f"tiffslide.level[{idx}].{name}"] = value
    return properties


def to_kerchunk(
    slide: TiffSlide,
    *,
    urlpath: str,
    templatename: str | None = None,
) -> KerchunkSpec:
    """take a tiffslide instance and extract a kerchunk representation"""
    if isinstance(slide.ts_tifffile, VirtualFile):
        raise NotImplementedError("only slides stored in tiff files can be kerchunked")
    if slide.ts_tifffile.filename is None:
        raise ValueError("can't kerchunk a slide that's not backed by a named file")

    if slide.properties.get("tiffslide.series-stitched"):
        raise NotImplementedError(
            "overlapping tiles can't be kerchunked, use TiffSlide(..., series=0) to"
            " kerchunk the slide without stitching"
        )

    kw = {}
    if templatename is not None:
        kw["templatename"] = templatename

    if not isinstance(urlpath, str):
        urlpath = os.fspath(urlpath)
    if urlpath.endswith(slide.ts_tifffile.filename):
        urlpath = urlpath[: -len(slide.ts_tifffile.filename)]

    combined = KerchunkSpec(
        version=KERCHUNK_SPEC_VERSION,
        templates={},
        gen=[],
        refs={},
    )
    for idx, series in enumerate(slide.ts_tifffile.series):
        with StringIO() as f, series.aszarr() as store:
            try:
                store.write_fsspec(
                    f,
                    urlpath,
                    groupname=f"s{idx}",
                    version=KERCHUNK_SPEC_VERSION,
                    zarr_format=3,
                    **kw,  # type: ignore[arg-type]
                )
            except ValueError as err:
                is_main_image = idx == slide.properties["tiffslide.series-index"]
                if "incomplete chunks" in str(err) and not is_main_image:
                    continue
                raise
            kc = json.loads(f.getvalue())

        # combine individual series
        combined["templates"].update(kc["templates"])
        combined["gen"].extend(kc["gen"])

        combined_refs = combined["refs"]
        refs = kc["refs"]

        # insert the top-level group metadata (zarr.json) and embed the
        # tiffslide properties into its attributes (zarr v3)
        _zgroup = refs.pop("zarr.json")
        if "zarr.json" not in combined_refs:
            group_meta = json.loads(_zgroup)
            attributes = group_meta.setdefault("attributes", {})
            attributes["tiffslide.spec_version"] = TIFFSLIDE_SPEC_VERSION
            attributes["tiffslide.properties"] = _get_stored_properties(slide)
            if slide._profile is not None:
                attributes["tiffslide.icc-profile"] = b64encode(slide._profile).decode()
            combined_refs["zarr.json"] = json.dumps(group_meta)

        # insert refs
        combined_refs.update(refs)

    return combined


def _open_kerchunk(
    kc: KerchunkSpec, *, storage_options: dict[str, Any]
) -> ReferenceFileSystem:
    """return the filesystem for a kerchunk specification"""
    # register codecs in every process that decodes chunks
    register_codecs(verbose=False)
    return fsspec.filesystem(
        "reference",
        fo=kc,
        asynchronous=True,
        **storage_options,
    )


def from_kerchunk(
    kc: KerchunkSpec,
    *,
    urlpath: str | None = None,
    storage_options: dict[str, Any] | None = None,
) -> TiffSlide:
    """deserialize a TiffSlide from a kerchunk specification"""
    if urlpath:
        # replace urlpath in kerchunk spec
        templates = kc.get("templates", {}).copy()
        if len(set(templates.values())) != 1:
            raise NotImplementedError(
                "urlpath replacement support only for length 1 templates"
            )
        templates = {key: urlpath for key in templates}
        kc = ChainMap({"templates": templates}, kc)  # type: ignore

    if storage_options is None:
        storage_options = {}

    source = SlideSource(_open_kerchunk, dict(kc), storage_options=storage_options)
    fs: ReferenceFileSystem = source.open()
    group_meta = json.loads(_fsspec_sync(get_loop(), fs._cat_file, "zarr.json"))
    zattrs = group_meta.get("attributes", {})

    if "tiffslide.spec_version" not in zattrs or "tiffslide.properties" not in zattrs:
        raise ValueError("")

    if zattrs["tiffslide.spec_version"] != 1:
        raise NotImplementedError("TiffSlide spec version unsupported")
    properties = zattrs["tiffslide.properties"]
    profile = zattrs.get("tiffslide.icc-profile")

    # prepare the TiffSlide instance
    inst = object.__new__(TiffSlide)
    inst.__dict__["properties"] = properties
    inst.__dict__["_profile"] = None if profile is None else b64decode(profile)
    inst._init_from_source(source, open_file=fs)
    return inst


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("tiffslide._kerchunk")
    parser.add_argument("urlpath", help="fsspec compatible urlpath to image")
    parser.add_argument(
        "--storage-options",
        type=json.loads,
        help="json encoded storage options",
        default=None,
    )
    args = parser.parse_args()

    # open slide, serialize and reopen
    _slide = TiffSlide(args.urlpath, storage_options=args.storage_options)
    k = to_kerchunk(_slide, urlpath=args.urlpath)
    # kc_slide = from_kerchunk(k)
    print(json.dumps(k, separators=(",", ":")))
