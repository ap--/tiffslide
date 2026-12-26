"""sphinx configuration"""

from tiffslide import __version__

project = "tiffslide"
author = "Andreas Poehlmann"
copyright = "2020 Bayer AG, 2026 Andreas Poehlmann"
release = __version__.split("+")[0]

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
html_theme = "furo"
html_title = "tiffslide"

autodoc_typehints = "none"
autodoc_member_order = "bysource"
myst_heading_anchors = 3
