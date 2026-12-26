"""tiffslide._leica

parse the xml metadata of Leica SCN files

"""

from __future__ import annotations

import binascii
from base64 import b64decode
from dataclasses import dataclass
from dataclasses import field
from xml.etree import ElementTree

__all__ = [
    "LeicaCollection",
    "LeicaDimension",
    "LeicaImage",
    "parse_leica_scn",
]

BRIGHTFIELD = "brightfield"


@dataclass(frozen=True)
class LeicaDimension:
    """a resolution level of an image"""

    ifd: int
    width: int
    height: int


@dataclass
class LeicaImage:
    """a scanned region or macro image"""

    series_index: int  # of the corresponding tifffile series
    width_nm: int
    height_nm: int
    offset_x_nm: int
    offset_y_nm: int
    is_macro: bool
    creation_date: str | None
    device_model: str | None
    device_version: str | None
    illumination_source: str | None
    objective: str | None
    aperture: str | None
    dimensions: list[LeicaDimension] = field(default_factory=list)

    @property
    def is_brightfield(self) -> bool:
        return self.illumination_source == BRIGHTFIELD

    def nm_per_px(self, level: int) -> float:
        # openslide only uses the width too
        return self.width_nm / self.dimensions[level].width


@dataclass
class LeicaCollection:
    """all images of a slide"""

    width_nm: int
    height_nm: int
    barcode: str | None
    images: list[LeicaImage]

    @property
    def main_images(self) -> list[LeicaImage]:
        """images that are composited to the slide

        Brightfield images are preferred, because they're what openslide supports.
        """
        images = [image for image in self.images if not image.is_macro]
        brightfield = [image for image in images if image.is_brightfield]
        if brightfield:
            return brightfield
        source = images[0].illumination_source if images else None
        return [image for image in images if image.illumination_source == source]

    @property
    def macro_image(self) -> LeicaImage | None:
        macros = [image for image in self.images if image.is_macro]
        return next((image for image in macros if image.is_brightfield), None)

    @property
    def quickhash_ifd(self) -> int | None:
        """index of the page that openslide uses for the quickhash"""
        images = [image for image in self.images if not image.is_macro]
        image: LeicaImage | None
        if (
            len(images) == 1
            and images[0].is_brightfield
            and len(self.images) - len(images) <= 1
        ):
            image = images[0]
        elif any(image.is_brightfield for image in images):
            image = self.macro_image
        else:
            image = None  # not supported by openslide
        return image.dimensions[-1].ifd if image else None


def parse_leica_scn(xml: str) -> LeicaCollection:
    """parse the image description of a Leica SCN file"""
    root = ElementTree.fromstring(xml)  # nosec B314
    collection = root.find("{*}collection")
    if collection is None:
        raise ValueError("can't find collection in the Leica metadata")

    width_nm = int(collection.attrib["sizeX"])
    height_nm = int(collection.attrib["sizeY"])

    images: list[LeicaImage] = []
    for element in collection.iterfind("{*}image"):
        levels: dict[int, LeicaDimension] = {}
        for dimension in element.iterfind("{*}pixels/{*}dimension"):
            attrib = dimension.attrib
            # other channels and z-planes are part of the same level
            if int(attrib.get("c", 0)) == 0 and int(attrib.get("z", 0)) == 0:
                levels[int(attrib.get("r", 0))] = LeicaDimension(
                    ifd=int(attrib["ifd"]),
                    width=int(attrib["sizeX"]),
                    height=int(attrib["sizeY"]),
                )
        if not levels:
            # tifffile doesn't create a series for these
            continue

        view = element.find("{*}view")
        if view is None:
            raise ValueError("can't find the image position in the Leica metadata")
        device = element.find("{*}device")
        settings = "{*}scanSettings/{*}illuminationSettings"
        position = tuple(
            int(view.attrib[key]) for key in ("offsetX", "offsetY", "sizeX", "sizeY")
        )
        images.append(
            LeicaImage(
                series_index=len(images),
                offset_x_nm=position[0],
                offset_y_nm=position[1],
                width_nm=position[2],
                height_nm=position[3],
                is_macro=position == (0, 0, width_nm, height_nm),
                creation_date=element.findtext("{*}creationDate"),
                device_model=None if device is None else device.get("model"),
                device_version=None if device is None else device.get("version"),
                illumination_source=element.findtext(
                    f"{settings}/{{*}}illuminationSource"
                ),
                objective=element.findtext(
                    "{*}scanSettings/{*}objectiveSettings/{*}objective"
                ),
                aperture=element.findtext(f"{settings}/{{*}}numericalAperture"),
                dimensions=[levels[r] for r in sorted(levels)],
            )
        )

    return LeicaCollection(
        width_nm=width_nm,
        height_nm=height_nm,
        barcode=_parse_barcode(collection),
        images=images,
    )


def _parse_barcode(collection: ElementTree.Element) -> str | None:
    barcode = collection.findtext("{*}barcode")
    if barcode is None:
        # older files store it as an attribute that's not known to be encoded
        return collection.get("barcode")
    try:
        return b64decode(barcode).decode(errors="replace")
    except binascii.Error:
        return barcode
