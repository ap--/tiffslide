# API

```{eval-rst}
.. autofunction:: tiffslide.open_slide

.. autoclass:: tiffslide.TiffSlide
   :members: read_region, get_thumbnail, get_best_level_for_downsample, detect_format,
      dimensions, level_count, level_dimensions, level_downsamples, properties,
      associated_images, color_profile, zarr_group, ts_tifffile, close
   :special-members: __init__

.. autofunction:: tiffslide.xarray.to_xarray

.. autoexception:: tiffslide.TiffFileError
```
