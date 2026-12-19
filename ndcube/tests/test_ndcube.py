from copy import deepcopy
from inspect import signature

import numpy as np
import pytest

import astropy.nddata
import astropy.units as u
import astropy.wcs
from astropy.wcs.wcsapi import BaseHighLevelWCS
from astropy.wcs.wcsapi.wrappers import SlicedLowLevelWCS

from ndcube import ExtraCoords, GlobalCoords, NDCube
from ndcube.tests import helpers
from ndcube.visualization import BasePlotter


class _DummyPlotter(BasePlotter):
    """A concrete plotter for testing ``BasePlotter`` without a matplotlib dependency."""

    def plot(self, *args, **kwargs):
        pass


def test_array_axis_physical_types(ndcube_3d_ln_lt_l):
    expected = [
        ('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat', 'custom:PIXEL'),
        ('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat', 'custom:PIXEL'),
        ('em.wl', 'custom:PIXEL')]
    output = ndcube_3d_ln_lt_l.array_axis_physical_types
    for i in range(len(expected)):
        assert all(physical_type in expected[i] for physical_type in output[i])


def test_initialize_from_ndcube(ndcube_3d_l_ln_lt_ectime):
    cube = ndcube_3d_l_ln_lt_ectime
    cube.global_coords.add('distance', 'pos.distance', 1 * u.m)
    cube2 = NDCube(cube)

    assert cube.global_coords is cube2.global_coords
    assert cube.extra_coords is cube2.extra_coords

    cube3 = NDCube(cube, copy=True)
    ec = cube.extra_coords
    ec3 = cube3.extra_coords

    assert cube.global_coords == cube3.global_coords
    assert cube.global_coords is not cube3.global_coords
    assert ec.keys() == ec3.keys()
    assert ec.mapping == ec3.mapping
    assert np.allclose(ec.wcs.pixel_to_world_values(1), ec3.wcs.pixel_to_world_values(1))
    assert ec is not ec3


def test_initialize_with_extra_global_coords(ndcube_3d_ln_lt_l_ec_all_axes):
    ndc = ndcube_3d_ln_lt_l_ec_all_axes[:, :, 0]
    data = ndc.data
    wcs = ndc.wcs
    ec = ndc.extra_coords
    gc = ndc.global_coords

    new_cube = NDCube(data, wcs=wcs, extra_coords=ec, global_coords=gc)
    assert new_cube.extra_coords is ec
    assert new_cube.global_coords is gc

    new_cube_copy = NDCube(data, wcs=wcs, extra_coords=ec, global_coords=gc, copy=True)
    assert new_cube_copy.extra_coords is not ec
    assert new_cube_copy.global_coords is not gc
    helpers.assert_extra_coords_equal(new_cube_copy.extra_coords, ec)
    helpers.assert_global_coords_equal(new_cube_copy.global_coords, gc)


def test_initialize_with_invalid_extra_global_coords(ndcube_2d_ln_lt):
    data = ndcube_2d_ln_lt.data
    wcs = ndcube_2d_ln_lt.wcs

    with pytest.raises(ValueError, match="Unable to set value for _extra_coords"):
        NDCube(data, wcs=wcs, extra_coords="invalid")

    with pytest.raises(ValueError, match="Unable to set value for _global_coords"):
        NDCube(data, wcs=wcs, global_coords="invalid")

    bad_axis_ec = ExtraCoords.from_lookup_tables(["wave"], (5,), [np.arange(data.shape[0]) * u.nm])
    with pytest.raises(ValueError, match="out of bounds"):
        NDCube(data, wcs=wcs, extra_coords=bad_axis_ec)

    bad_shape_ec = ExtraCoords.from_lookup_tables(["wave"], (0,), [np.arange(data.shape[0] + 1) * u.nm])
    with pytest.raises(ValueError, match="does not match cube shape"):
        NDCube(data, wcs=wcs, extra_coords=bad_shape_ec)

    bad_wcs_ec = ExtraCoords()
    bad_wcs_ec.wcs = astropy.wcs.WCS(naxis=3)
    bad_wcs_ec.mapping = (0, 1, 2)
    with pytest.raises(ValueError, match="WCS mapping axis 2 is out of bounds"):
        NDCube(data, wcs=wcs, extra_coords=bad_wcs_ec)


@pytest.mark.parametrize("coords_name", ["extra_coords", "global_coords"])
def test_deepcopy_coords_does_not_copy_parent(ndcube_3d_l_ln_lt_ectime, coords_name, forbid_cube_deepcopy):
    cube = ndcube_3d_l_ln_lt_ectime
    cube.global_coords.add("distance", "pos.distance", 1 * u.m)
    coords = getattr(cube, coords_name)

    copied = deepcopy(coords)

    assert copied is not coords
    assert copied._ndcube is cube
    if coords_name == "extra_coords":
        helpers.assert_extra_coords_equal(copied, coords)
        copied.add("exposure", 1, np.arange(5) * u.s)
        assert list(coords.keys()) == ["time"]
    if coords_name == "global_coords":
        helpers.assert_global_coords_equal(copied, coords)
        copied["distance"][...] = 2 * u.m
        assert coords["distance"] == 1 * u.m


@pytest.mark.parametrize("coords_type", [ExtraCoords, GlobalCoords])
def test_deepcopy_coords_cycles(coords_type):
    coords = coords_type()
    coords.cycle = [coords]
    coords.alias = coords.cycle

    copied = deepcopy(coords)

    assert copied.cycle is not coords.cycle
    assert copied.cycle[0] is copied
    assert copied.alias is copied.cycle


def test_deepcopy_cube_keeps_coords_linked(ndcube_3d_l_ln_lt_ectime):
    cube = ndcube_3d_l_ln_lt_ectime
    cube.global_coords.add("distance", "pos.distance", 1 * u.m)

    copied = deepcopy(cube)

    helpers.assert_cubes_equal(copied, cube, check_uncertainty_values=True)
    helpers.assert_global_coords_equal(copied.global_coords, cube.global_coords)
    assert copied.extra_coords._ndcube is copied
    assert copied.global_coords._ndcube is copied
    assert cube.extra_coords._ndcube is cube
    assert cube.global_coords._ndcube is cube


def test_deepcopy_plotter_does_not_copy_parent(ndcube_3d_l_ln_lt_ectime, forbid_cube_deepcopy):
    cube = ndcube_3d_l_ln_lt_ectime
    plotter = _DummyPlotter(cube)
    plotter.canvas = [1, 2, 3]

    copied = deepcopy(plotter)

    assert copied is not plotter
    assert copied._ndcube is cube
    assert copied.canvas == [1, 2, 3]
    copied.canvas.append(4)
    assert plotter.canvas == [1, 2, 3]


def test_deepcopy_plotter_cycles():
    plotter = _DummyPlotter()
    plotter.cycle = [plotter]
    plotter.alias = plotter.cycle

    copied = deepcopy(plotter)

    assert copied.cycle is not plotter.cycle
    assert copied.cycle[0] is copied
    assert copied.alias is copied.cycle


def test_deepcopy_plotter_without_base_init():
    class NoInitPlotter(_DummyPlotter):
        def __init__(self):
            pass

    copied = deepcopy(NoInitPlotter())

    assert not hasattr(copied, "_ndcube")


def test_deepcopy_cube_keeps_plotter_linked(ndcube_3d_l_ln_lt_ectime):
    cube = ndcube_3d_l_ln_lt_ectime
    cube._plotter = _DummyPlotter(cube)

    copied = deepcopy(cube)

    helpers.assert_cubes_equal(copied, cube, check_uncertainty_values=True)
    assert copied.plotter is not cube.plotter
    assert copied.plotter._ndcube is copied
    assert cube.plotter._ndcube is cube


def test_wcs_type_after_init(ndcube_3d_ln_lt_l, wcs_3d_l_lt_ln):
    # Generate a low level WCS
    slices = np.s_[:, :, 0]
    low_level_wcs = SlicedLowLevelWCS(wcs_3d_l_lt_ln, slices)
    # Generate an NDCube using the low level WCS
    cube = NDCube(ndcube_3d_ln_lt_l.data[slices], low_level_wcs)
    # Check the WCS has been converted to high level but NDCube init.
    assert isinstance(cube.wcs, BaseHighLevelWCS)


def test_plot_docstring():
    cube = NDCube([], astropy.wcs.WCS())

    assert cube.plot.__doc__ == cube.plotter.plot.__doc__
    assert signature(cube.plot) == signature(cube.plotter.plot)
# This function is used in the arithmetic tests below


@pytest.mark.parametrize('new_unit', [u.mJ, 'mJ'])
def test_to(ndcube_1d_l, new_unit):
    cube = ndcube_1d_l
    expected_factor = 1000
    output = cube.to(new_unit)
    assert np.allclose(output.data, cube.data * expected_factor)
    assert np.allclose(output.uncertainty.array, cube.uncertainty.array * expected_factor)
    assert output.unit == u.Unit(new_unit)


def test_to_dask(ndcube_2d_dask):
    da = pytest.importorskip("dask.array")
    output = ndcube_2d_dask.to(u.mJ)
    dask_type = da.core.Array
    assert isinstance(output.data, dask_type)
    assert isinstance(output.uncertainty.array, dask_type)
    assert isinstance(output.mask, dask_type)


def test_squeeze(ndcube_4d_ln_l_t_lt):
    assert np.array_equal(ndcube_4d_ln_l_t_lt.squeeze().shape, ndcube_4d_ln_l_t_lt.shape)
    assert np.array_equal(ndcube_4d_ln_l_t_lt[:,:,0,:].shape, ndcube_4d_ln_l_t_lt[:,:,0:1,:].squeeze().shape)
    assert np.array_equal(ndcube_4d_ln_l_t_lt[:,:,0,:].shape, ndcube_4d_ln_l_t_lt[:,:,0:1,:].squeeze(2).shape)
    assert np.array_equal(ndcube_4d_ln_l_t_lt[:,0,0,:].shape, ndcube_4d_ln_l_t_lt[:,0:1,0:1,:].squeeze([1,2]).shape)
    assert np.array_equal(ndcube_4d_ln_l_t_lt[:,0:1,0,:].shape, ndcube_4d_ln_l_t_lt[:,0:1,0:1,:].squeeze(2).shape)


def test_squeeze_error(ndcube_4d_ln_l_t_lt):
    same = ndcube_4d_ln_l_t_lt.squeeze()[0:1,:,:,:]
    with pytest.raises(ValueError, match=r"Cannot select any axis to squeeze out, as none of them has size equal to one."):
        same.squeeze([0,1])
    with pytest.raises(ValueError, match=r"All axes are of length 1, therefore we will not squeeze NDCube to become a scalar. Use `axis=` keyword to specify a subset of axes to squeeze."):
        same[0:1,0:1,0:1,0:1].squeeze()


def test_ndcube_quantity(ndcube_2d_ln_lt_units):
    cube = ndcube_2d_ln_lt_units
    expected = u.Quantity(cube.data, cube.unit)
    np.testing.assert_array_equal(cube.quantity, expected)


def test_data_setter(ndcube_4d_ln_l_t_lt):
    da = pytest.importorskip("dask.array")
    cube = ndcube_4d_ln_l_t_lt
    assert isinstance(cube.data, np.ndarray)

    new_data = np.zeros_like(cube.data)
    cube.data = new_data
    assert cube.data is new_data

    dask_array = da.zeros_like(cube.data)
    cube.data = dask_array
    assert cube.data is dask_array


def test_invalid_data_setter(ndcube_4d_ln_l_t_lt):
    cube = ndcube_4d_ln_l_t_lt

    with pytest.raises(TypeError, match="set data with an array-like"):
        cube.data = None

    with pytest.raises(TypeError, match="set data with an array-like"):
        cube.data = np.zeros((100,100))

    with pytest.raises(TypeError, match="set data with an array-like"):
        cube.data = 10


def test_quantity_data_setter(ndcube_2d_ln_lt_units):
    cube = ndcube_2d_ln_lt_units
    assert cube.unit

    new_data = np.zeros_like(cube.data) * cube.unit
    cube.data = new_data

    assert isinstance(cube.data, np.ndarray)
    np.testing.assert_allclose(cube.data, new_data.value)

    new_data = np.zeros_like(cube.data) * u.Jy
    with pytest.raises(u.UnitsError, match=f"Unable to set data with unit {u.Jy}"):
        cube.data = new_data


def test_quantity_no_unit_data_setter(ndcube_4d_ln_l_t_lt):
    cube = ndcube_4d_ln_l_t_lt

    new_data = np.zeros_like(cube.data) * u.Jy
    with pytest.raises(u.UnitsError, match=f"Unable to set data with unit {u.Jy}.* current unit of None"):
        cube.data = new_data


def test_set_data_mask(ndcube_4d_mask):
    cube = ndcube_4d_mask

    assert isinstance(cube.mask, np.ndarray)

    new_data = np.ones_like(cube.data)
    new_mask = np.zeros_like(cube.mask)
    masked_array = np.ma.MaskedArray(new_data, new_mask)

    with pytest.raises(TypeError, match=r"Can not set the .data .* with a numpy masked array"):
        cube.data = masked_array


@pytest.mark.parametrize(
    ("ndc", "fill_value", "uncertainty_fill_value", "unmask", "expected_cube"),
    [
        ("ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true", 1.0, 0.1, False, "ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true_expected_unmask_false"),  # when it changes the cube in place: its data, uncertainty; it does not unmask the mask.
        ("ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true", 1.0, 0.1, True, "ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true_expected_unmask_true"),
        ("ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true", 1.0 * u.ct, 0.1 * u.ct, False, "ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true_expected_unmask_false"), # fill_value has a unit

        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_true", 1.0, 0.1, False, "ndcube_2d_ln_lt_mask_uncert_unit_mask_true_expected_unmask_false"),  # when it changes the cube in place: its data, uncertainty; it does not unmask the mask.
        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_true", 1.0, 0.1, True, "ndcube_2d_ln_lt_mask_uncert_unit_mask_true_expected_unmask_true"),
        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_true", 1.0 * u.ct, 0.1* u.ct, False, "ndcube_2d_ln_lt_mask_uncert_unit_mask_true_expected_unmask_false"), # fill_value has a unit
        # TODO: test unit not aligned??

        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_false", 1.0, 0.1 * u.ct, False, "ndcube_2d_ln_lt_mask_uncert_unit_mask_false") # no change.

        # TODO: are there more test cases needed?
    ],
    indirect=("ndc", "expected_cube")
)
def test_fill_masked_fill_in_place_true(ndc, fill_value, uncertainty_fill_value, unmask, expected_cube):
    # when the fill_masked method is applied on the fixture argument, it should
    # give me the correct data value and type, uncertainty, mask, unit.

    # original cube: [[0,1,2],[3,4,5]],
    # original mask: scenario 1, [[T,F,F],[F,F,F]]; scenario 2, T; scenario 3, None.
    # expected cube: [[1,1,2],[3,4,5]]; [[1,1,1], [1,1,1]]; [[0,1,2],[3,4,5]]
    # expected mask: when unmask is T, becomes all false, when unmask is F, stays the same.

    # perform the fill_masked method on the fixture, using parametrized as parameters.
    ndc.fill_masked(fill_value, unmask=unmask, uncertainty_fill_value=uncertainty_fill_value, fill_in_place=True)
    helpers.assert_cubes_equal(ndc, expected_cube, check_uncertainty_values=True)


@pytest.mark.parametrize(
    ("ndc", "fill_value", "uncertainty_fill_value", "unmask", "expected_cube"),
    [
        ("ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true", 1.0, 0.1, False, "ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true_expected_unmask_false"),  # when it changes the cube in place: its data, uncertainty; it does not unmask the mask.
        ("ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true", 1.0, 0.1, True, "ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true_expected_unmask_true"),
        ("ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true", 1.0 * u.ct, 0.1* u.ct, False, "ndcube_2d_ln_lt_mask_uncert_unit_one_maskele_true_expected_unmask_false"), # fill_value has a unit

        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_true", 1.0, 0.1, False, "ndcube_2d_ln_lt_mask_uncert_unit_mask_true_expected_unmask_false"),  # when it changes the cube in place: its data, uncertainty; it does not unmask the mask.
        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_true", 1.0, 0.1, True, "ndcube_2d_ln_lt_mask_uncert_unit_mask_true_expected_unmask_true"),
        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_true", 1.0 * u.ct, 0.1* u.ct, False, "ndcube_2d_ln_lt_mask_uncert_unit_mask_true_expected_unmask_false"), # fill_value has a unit
        #TODO: test unit not aligned??

        ("ndcube_2d_ln_lt_mask_uncert_unit_mask_false", 1.0, 0.1 * u.ct, False, "ndcube_2d_ln_lt_mask_uncert_unit_mask_false") # no change.

        # TODO: are there more test cases needed? yes: when uncertainty fill is not None but ndc's uncertainty is None.
    ],
    indirect=("ndc", "expected_cube")
)
def test_fill_masked_fill_in_place_false(ndc, fill_value, uncertainty_fill_value, unmask, expected_cube, forbid_cube_deepcopy):
    # compare the expected cube with the cube saved in the new place

    # perform the fill_masked method on the fixture, using parametrized as parameters.
    filled_cube = ndc.fill_masked(fill_value, uncertainty_fill_value, unmask, fill_in_place=False)
    helpers.assert_cubes_equal(filled_cube, expected_cube, check_uncertainty_values=True)
    assert filled_cube.uncertainty.parent_nddata is filled_cube
    assert ndc.uncertainty.parent_nddata is ndc

@pytest.mark.parametrize(
    ("ndc", "fill_value", "uncertainty_fill_value", "unmask"),
    [
        # cube has no uncertainty but uncertainty_fill_value has an uncertainty
        ("ndcube_2d_ln_lt_mask", 1.0, 0.1, False),
        ("ndcube_2d_ln_lt_mask", 1.0, 0.1 * u.ct, True),
    ],
    indirect=("ndc",)
)
def test_fill_masked_ndc_uncertainty_none(ndc, fill_value, uncertainty_fill_value, unmask):
    assert ndc.uncertainty is None
    with pytest.raises(TypeError, match=r"Cannot fill uncertainty as uncertainty is None."):
        ndc.fill_masked(
            fill_value,
            unmask=unmask,
            uncertainty_fill_value=uncertainty_fill_value,
            fill_in_place=True
        )


def test_to_nddata(ndcube_2d_ln_lt):
    ndc = ndcube_2d_ln_lt
    new_data = ndc.data * 2
    output = ndc.to_nddata(data=new_data, wcs=None)
    assert type(output) is astropy.nddata.NDData
    assert output.wcs is None
    assert (output.data == new_data).all()


def test_to_nddata_type_ndcube(ndcube_2d_ln_lt_uncert_ec):
    ndc = ndcube_2d_ln_lt_uncert_ec
    ndc.global_coords.add("wavelength", "em.wl", 100*u.nm)
    new_data = ndc.data * 2
    output = ndc.to_nddata(data=new_data, extra_coords="copy", global_coords="copy", nddata_type=NDCube)
    assert type(output) is NDCube
    assert (output.data == new_data).all()
    helpers.assert_extra_coords_equal(output.extra_coords, ndc.extra_coords)
    helpers.assert_global_coords_equal(output.global_coords, ndc.global_coords)


def test_custom_tonddata_type(ndcube_2d_ln_lt):
    ndc = ndcube_2d_ln_lt
    ndc.spam = "Eggs"

    class MyNDData(astropy.nddata.NDData):
        def __init__(self, data, *, spam=None, **kwargs):
            super().__init__(data, **kwargs)
            self.spam = spam

    new_ndd = ndc.to_nddata(spam="copy", nddata_type=MyNDData)
    assert new_ndd.spam == "Eggs"
    assert new_ndd.data is ndc.data
    assert new_ndd.wcs is ndc.wcs
