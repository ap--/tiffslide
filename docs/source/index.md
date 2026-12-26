# tiffslide

A drop-in replacement for [openslide-python](https://github.com/openslide/openslide-python)
that's based on [tifffile](https://github.com/cgohlke/tifffile/) and doesn't need the
openslide library.

```python
from tiffslide import TiffSlide

slide = TiffSlide("path/to/my/file.svs")
thumbnail = slide.get_thumbnail((500, 500))
region = slide.read_region((1000, 2000), 0, (512, 512))
```

tiffslide also reads slides [from the cloud](usage.md#read-slides-from-the-cloud) and
returns [numpy arrays](usage.md#read-numpy-arrays) or [xarray](usage.md#xarray) objects.

```{toctree}
:maxdepth: 2

installation
usage
formats
recipes
api
changelog
```
