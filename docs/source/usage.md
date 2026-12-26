# Usage

## Replace openslide

`TiffSlide` has the same interface as `openslide.OpenSlide`. Often it's enough to change
the import:

```python
import tiffslide as openslide

slide = openslide.OpenSlide("path/to/my/file.svs")
```

Differences you might notice:

- `read_region()` returns RGB instead of RGBA images. Areas outside of the slide are
  black. Areas inside of the slide without data are black too, except for Mirax slides,
  where they have the background color of the slide, and DICOM slides, where they're white.
- The names of common properties start with `tiffslide.` instead of `openslide.`, for
  example `tiffslide.mpp-x`. Numbers aren't converted to strings.
- `tiffslide.vendor` is `None` for generic TIFF files and `PHILIPS` for Philips files.
- If tiles are at fractional positions, which can happen in lower resolution levels of
  Mirax and BIF files, openslide interpolates while tiffslide rounds to the nearest pixel.

## Read numpy arrays

This is faster than converting an image to an array:

```python
arr = slide.read_region((100, 200), 0, (256, 256), as_array=True)
```

## Read slides from the cloud

tiffslide uses [fsspec](https://filesystem-spec.readthedocs.io) to open files, and only
reads the parts it needs:

```python
import fsspec
from tiffslide import TiffSlide

# with a url
slide = TiffSlide("s3://my-bucket/file.svs", storage_options={"profile": "aws"})

# with an open file
with fsspec.open("s3://my-bucket/file.svs") as f:
    slide = TiffSlide(f)
    thumbnail = slide.get_thumbnail((200, 200))

# with a local cache of the complete file
slide = TiffSlide("simplecache::gcs://my-bucket/file.svs")
```

Slides that consist of multiple files (Mirax, VMS and DICOM) have to be opened with a path
or url instead of an open file, because tiffslide has to find the other files.

## Use multiple processes

Slides can be used in forked processes and can be pickled. In both cases, the file is
opened again in the other process. This also works for the workers of a pytorch
dataloader:

```python
class TileDataset(torch.utils.data.Dataset):
    def __init__(self, path, locations):
        self.slide = TiffSlide(path)
        self.locations = locations

    def __len__(self):
        return len(self.locations)

    def __getitem__(self, i):
        return self.slide.read_region(self.locations[i], 0, (256, 256), as_array=True)
```

This requires that the slide was opened with a path or url instead of an open file.

## Get exact downsamples

Downsamples are calculated from the sizes of the levels, like in openslide. If the size of
level 0 isn't divisible by 4, you'll get a value like `4.0001` for level 1. Use this to
get integers instead:

```python
slide = TiffSlide("file.svs", integer_downsamples=True)
```

## Select another image

Files can contain more images than the slide, for example a second scan. Use `series` to
select one of them:

```python
print(TiffSlide("file.tif").ts_tifffile.series)
slide = TiffSlide("file.tif", series=1)
```

## xarray

`to_xarray()` returns all levels as an
[`xarray.DataTree`](https://docs.xarray.dev/en/stable/user-guide/hierarchical-data.html).
It requires `pip install tiffslide[xarray]`.

```python
from tiffslide import TiffSlide
from tiffslide.xarray import to_xarray

slide = TiffSlide("file.svs")
tree = to_xarray(slide)

# only this area is read
area = tree.level1.image.sel(x=slice(1000, 3000), y=slice(2000, 4000)).values
```

The coordinates `x` and `y` are level 0 pixels in every level, so the same `sel()`
returns the same area. The properties of the slide are in `tree.attrs`.

To process a whole level with [dask](https://www.dask.org), use the chunks that fit to the
tiles in the file:

```python
image = tree.level1.image
mean = image.chunk(image.encoding["preferred_chunks"]).mean(("x", "y")).compute()
```
