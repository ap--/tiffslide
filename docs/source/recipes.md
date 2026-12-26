# Recipes

## Convert colors to sRGB

If a slide has an ICC profile, images returned by `read_region()` and `get_thumbnail()`
include it, but their pixels are unchanged. To get comparable colors for slides of different
scanners, convert them with
[Pillow](https://pillow.readthedocs.io/en/stable/reference/ImageCms.html):

```python
from PIL import ImageCms
from tiffslide import TiffSlide

slide = TiffSlide("file.svs")
region = slide.read_region((9000, 5000), 0, (256, 256))

if slide.color_profile is not None:
    # create this only once if you're reading many tiles
    transform = ImageCms.buildTransform(
        slide.color_profile, ImageCms.createProfile("sRGB"), "RGB", "RGB"
    )
    region = ImageCms.applyTransform(region, transform)
```

## Add your own metadata to a slide

The description of a generic TIFF file can contain any text. It's available as
`tiffslide.comment`, and as `openslide.comment` in openslide:

```python
import json

import tifffile
from tiffslide import TiffSlide

tifffile.imwrite(
    "slide.tif",
    image,
    tile=(256, 256),
    photometric="rgb",
    description=json.dumps({"stain": "HE"}),
    metadata=None,
)
metadata = json.loads(TiffSlide("slide.tif").properties["tiffslide.comment"])
```

Use `tifffile.tiffcomment()` to change the description of an existing file. The description
of Aperio slides has to keep its format, but you can add new entries. They're available as
`aperio.*` properties in tiffslide and openslide:

```python
comment = tifffile.tiffcomment("slide.svs")
tifffile.tiffcomment("slide.svs", comment + "|Stain = HE")
TiffSlide("slide.svs").properties["aperio.Stain"]  # HE
```

This modifies the file, so try it with a copy first. It also changes
`tiffslide.quickhash-1`. Don't do this with other formats, since their description can
contain metadata that is needed to read them.

## Use tiffslide in AWS Lambda

tiffslide and its dependencies need about 170 MB on Linux, or 210 MB with `s3fs`
(December 2026, Python 3.12). As a zip file, that's more than the 50 MB you can upload
directly, but unzipped it's less than the limit of 250 MB. So upload it to S3 first:

```shell
pip install --target package tiffslide s3fs
cd package && zip -r ../package.zip .
aws s3 cp ../package.zip s3://my-bucket/package.zip
aws lambda update-function-code \
    --function-name my-function --s3-bucket my-bucket --s3-key package.zip
```

If you need more dependencies, use a
[container image](https://docs.aws.amazon.com/lambda/latest/dg/images-create.html), which
can be up to 10 GB.

## Anonymize slides

tiffslide only reads files, so it can't anonymize them. Labels, macro images, file names and
properties can all contain information about a patient, and it's different for every format.
Please use a tool that's made for this.
