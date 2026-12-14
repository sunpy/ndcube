"""
=========================
Creating and Using NDMeta
=========================

This example shows how to create, modify, slice, and rebin axis-aware metadata
using `~ndcube.NDMeta`, both on its own and attached to an `~ndcube.NDCube`.
"""

import numpy as np

import astropy.wcs

from ndcube import NDCube, NDMeta

##############################################################################
# Creating an NDMeta object
# -------------------------
# Standard Python dictionaries do not track which data axis a metadata entry
# belongs to. `~ndcube.NDMeta` extends a dictionary by linking metadata keys to
# specific axes of an array.
#
# Build an `~ndcube.NDMeta` object, as an example, for a 3D VIIRS observation
# with shape ``(7, 3, 5)`` representing 7 scans across a 3x5 spatial grid. Here:
#
# * ``"satellite"`` is global metadata (not tied to any axis).
# * ``"sensor_temp"`` is 1D grid-aligned metadata along axis ``0``.
# * ``"pixels"`` is 2D grid-aligned metadata across axes ``(1, 2)``.

raw_data = {
    "satellite": "VIIRS",
    "sensor_temp": [304.82, 296.15, 303.04, 301.95, 294.60, 296.48, 296.48],
    "pixels": np.arange(15).reshape(3, 5),
}
axes = {
    "sensor_temp": 0,
    "pixels": (1, 2),
}
comments = {
    "satellite": "Satellite name",
    "sensor_temp": "Sensor temperature in Kelvin for each scan",
    "pixels": "A 2D grid of pixel identifiers",
}
meta = NDMeta(raw_data, axes=axes, key_comments=comments, data_shape=(7, 3, 5))

print(meta)
print("Axes:", meta.axes)
print("Comments:", meta.key_comments)
print("Shape:", meta.data_shape)

##############################################################################
# Adding, updating, and deleting metadata
# ---------------------------------------
# Insert new entries after creation with :meth:`~ndcube.NDMeta.add`.
# First, add an axis-aligned key (``"axis_types"``) that stores one label
# for each of the three axes ``(0, 1, 2)``.

meta.add(
    "axis_types",
    ["scans", "latitude", "longitude"],
    key_comment="What each axis represents",
    axes=(0, 1, 2),
)

##############################################################################
# Add a temporary key along axis ``0``, update it using
# ``overwrite=True`` (without this flag, overwriting an existing key raises a
# ``KeyError``), and remove it with ``del``. Deleting a key automatically
# removes it from the values, ``axes``, and ``key_comments``.

meta.add(
    "cloud_cover",
    [10, 30, 20, 15, 19, 74, 80],
    key_comment="Cloud coverage percentage per scan",
    axes=0,
)
print("Before update:", meta["cloud_cover"])

meta.add(
    "cloud_cover",
    [20, 30, 20, 17, 21, 75, 80],
    key_comment="Updated cloud coverage percentage per scan",
    axes=0,
    overwrite=True,
)
print("After update:", meta["cloud_cover"])

del meta["cloud_cover"]

print("Final meta:", meta)
print("Final axes:", meta.axes)
print("Final comments:", meta.key_comments)

##############################################################################
# Slicing NDMeta directly
# -----------------------
# An `~ndcube.NDMeta` object can be sliced directly using ``meta.slice[...]``.
# A range slice shrinks grid-aligned entries and ``data_shape``, while global
# and axis-aligned entries remain intact because all three axes are kept.

ranged_slice = meta.slice[1:5, :, 2:4]

print("Meta:", ranged_slice)
print("Axes:", ranged_slice.axes)
print("Shape:", ranged_slice.data_shape)

##############################################################################
# Using an integer index drops that axis completely. Here, selecting scan ``3``
# collapses ``"sensor_temp"`` to a single scalar (removing it from ``axes``),
# drops ``"scans"`` from ``"axis_types"``, and shifts the remaining axis numbers
# from ``(1, 2)`` to ``(0, 1)``. The original ``meta`` object is left unchanged.

single_scan = meta.slice[3]

print("Meta:", single_scan)
print("Axes:", single_scan.axes)
print("Shape:", single_scan.data_shape)
print("Original shape still intact:", meta.data_shape)

##############################################################################
# Attaching NDMeta to an NDCube
# -----------------------------
# When an `~ndcube.NDMeta` object is passed into an `~ndcube.NDCube`, slicing
# the cube automatically slices the attached metadata to stay in sync.
# Remember that `~astropy.wcs.WCS` axis order is reversed relative to NumPy
# array axis order.

data = np.arange(7 * 3 * 5).reshape(7, 3, 5)

wcs = astropy.wcs.WCS(naxis=3)
wcs.wcs.ctype = "HPLN-TAN", "HPLT-TAN", "TIME"
wcs.wcs.cunit = "deg", "deg", "min"
wcs.wcs.cdelt = 1, 1, 1
wcs.wcs.crpix = 1, 1, 1
wcs.wcs.crval = 0, 0, 0

cube = NDCube(data, wcs=wcs, meta=meta)

print("Full cube shape:", cube.shape)
print("Attached meta shape:", cube.meta.data_shape)

##############################################################################
# Range-slicing the cube updates both ``cube.shape`` and ``cube.meta`` together.

sub_cube = cube[1:3, :, 1:4]

print("Cube shape:", sub_cube.shape)
print("Cube meta:", sub_cube.meta)
print("Cube meta axes:", sub_cube.meta.axes)

##############################################################################
# Integer-slicing the cube drops axis ``0`` from both the data and metadata,
# automatically re-indexing the remaining metadata axes to ``(0, 1)``.

single_pass_cube = cube[2]

print("Cube shape:", single_pass_cube.shape)
print("Cube meta:", single_pass_cube.meta)
print("Cube meta axes:", single_pass_cube.meta.axes)

##############################################################################
# Rebinning an NDCube with NDMeta
# -------------------------------
# Calling :meth:`~ndcube.NDCube.rebin` combines adjacent pixels along chosen
# axes. Rebinning never deletes metadata values, but any grid-aligned key tied
# to a rebinned axis loses its axis association because its old pixel grid no
# longer matches the new cube shape.
#
# Here we rebin the spatial axes ``(1, 2)`` while leaving axis ``0`` untouched
# (bin size ``1``). Notice that ``"pixels"`` is removed from ``axes`` while
# keeping its stored value, whereas ``"sensor_temp"`` (untouched axis ``0``)
# and ``"axis_types"`` (axis labels) remain axis-aware.

bin_shape = (1, 3, 5)
rebinned_cube = cube.rebin(bin_shape)

print("Rebinned cube shape:", rebinned_cube.shape)
print("Rebinned meta shape:", rebinned_cube.meta.data_shape)
print("Keys still present:", list(rebinned_cube.meta.keys()))
print("Remaining axis-aware keys:", rebinned_cube.meta.axes)
