# Formats

| Format                       | Files          | Supported                    |
|------------------------------|----------------|------------------------------|
| Aperio                       | `.svs`, `.tif` | yes                          |
| Generic tiled TIFF           | `.tif`         | yes                          |
| [DICOM](#dicom)              | `.dcm`         | yes, except for fluorescence |
| [Hamamatsu NDPI](#hamamatsu) | `.ndpi`        | yes                          |
| [Hamamatsu VMS](#hamamatsu)  | `.vms`         | yes                          |
| [Leica SCN](#leica)          | `.scn`         | yes                          |
| [Mirax](#mirax)              | `.mrxs`        | yes                          |
| Philips TIFF                 | `.tiff`        | yes                          |
| [Ventana BIF](#ventana)      | `.bif`, `.tif` | yes                          |
| Hamamatsu VMU                | `.vmu`         | no                           |
| Zeiss CZI and ZVI            | `.czi`, `.zvi` | no                           |

`tiffslide.open_slide()` also opens other images like JPEG or PNG files.

The sizes of the levels and `tiffslide.quickhash-1` are the same as in openslide.

## DICOM

Open any file of the slide. The other levels and the associated images are found in the
same directory by their `SeriesInstanceUID`. This requires
`pip install tiffslide[dicom]`.

- Tiles can be uncompressed, JPEG, JPEG 2000 or HTJ2K.
- If there are multiple focal planes, the one in the middle is used, unless the slide also
  has an image with a single plane.
- The metadata of level 0 is available as `dicom.*` properties. This can include
  information about the patient.
- Fluorescence slides are not supported.

## Hamamatsu

These slides usually store only every fourth level. The other levels are decoded from the
same tiles, like in openslide. That's fast, because JPEG images can be decoded at a lower
resolution.

For VMS slides, open the `.vms` file. All files it refers to have to be in the same
directory. Other focal planes than the first are ignored. VMS support was only tested with
generated files so far, so please open an issue if a slide doesn't work.

## Leica

If a slide has multiple scanned regions, they're combined to one image. Their positions are
available as `tiffslide.region[i].*` properties.

## Mirax

Open the `.mrxs` file. The directory with the same name has to be next to it. The overlapping
photos of the camera are stitched.

## Ventana

The overlapping frames of the camera are stitched. That's also the case for slides of the
DP 200 scanner, which openslide can't open. Use `TiffSlide(path, series=0)` to read the
tiles without stitching.

## Kerchunk

The experimental kerchunk export in `tiffslide._kerchunk` only works for slides whose levels
are all stored as tiles in a TIFF file. It doesn't support Mirax, VMS, DICOM and stitched
Ventana slides. For NDPI slides, only the stored levels are exported.
