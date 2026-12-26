# Installation

```shell
pip install tiffslide
```

or with conda:

```shell
conda install -c conda-forge tiffslide
```

tiffslide requires Python 3.12 or newer.

## Optional dependencies

| Install                         | Needed for                                        |
|---------------------------------|---------------------------------------------------|
| `pip install tiffslide[dicom]`  | [DICOM slides](formats.md#dicom)                  |
| `pip install tiffslide[xarray]` | [`tiffslide.xarray.to_xarray()`](usage.md#xarray) |

To read from cloud storage, install the
[fsspec implementation](https://filesystem-spec.readthedocs.io/en/latest/api.html#other-known-implementations)
of your provider, for example `s3fs`, `gcsfs` or `adlfs`.
