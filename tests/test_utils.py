# -*- coding: utf-8 -*-
"""Tests for pybaselines.utils.

@author: Donald Erb
Created on March 20, 2021

"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.interpolate import BSpline
from scipy.ndimage import convolve, convolve1d, grey_dilation, grey_erosion, grey_opening
from scipy.sparse.linalg import spsolve
from scipy.stats import median_abs_deviation

from pybaselines import _banded_utils, _spline_utils, utils
from pybaselines._compat import dia_object, diags, identity

from .base_tests import gaussian, get_data, get_data2d


@pytest.fixture(scope='module')
def _x_data():
    """x-values for testing."""
    return np.linspace(-20, 20, 50)


@pytest.fixture(scope='module')
def _z_data():
    """z-values for testing."""
    return np.linspace(-10, 10, 30)


@pytest.mark.parametrize('sigma', [0.1, 1, 10])
@pytest.mark.parametrize('center', [-10, 0, 10])
@pytest.mark.parametrize('height', [0.1, 1, 10])
def test_gaussian(_x_data, height, center, sigma):
    """Ensures that gaussian function in pybaselines.utils is correct."""
    assert_allclose(
        utils.gaussian(_x_data, height, center, sigma),
        gaussian(_x_data, height, center, sigma), 1e-12, 1e-12
    )


@pytest.mark.parametrize('sigma', (0, -1))
def test_gaussian_non_positive_sigma(_x_data, sigma):
    """Ensures a sigma value not greater than 0 raises an exception."""
    with pytest.raises(ValueError):
        utils.gaussian(_x_data, sigma=sigma)


@pytest.mark.parametrize('window_size', (1, 20, 100))
@pytest.mark.parametrize('sigma', (1, 2, 5))
def test_gaussian_kernel(window_size, sigma):
    """
    Tests gaussian_kernel for various window_sizes and sigma values.

    Ensures area is always 1, so that kernel is normalized.
    """
    kernel = utils.gaussian_kernel(window_size, sigma)

    assert kernel.size == window_size
    assert kernel.shape == (window_size,)
    assert_allclose(np.sum(kernel), 1)


def test_gaussian_kernel_0_windowsize(data_fixture):
    """
    Ensures the gaussian kernel with 0 window size gives an array of [1].

    Also ensures the convolution with the kernel gives the unchanged input.
    """
    kernel = utils.gaussian_kernel(0, 3)

    assert kernel.size == 1
    assert kernel.shape == (1,)
    assert_array_equal(kernel, 1)
    assert_allclose(np.sum(kernel), 1)

    x, y = data_fixture
    out = utils.padded_convolve(y, kernel)
    assert_array_equal(y, out)


@pytest.mark.parametrize('sigma_x', [0.1, 1, 10])
@pytest.mark.parametrize('center_x', [-10, 0, 10])
@pytest.mark.parametrize('sigma_z', [0.1, 1, 10])
@pytest.mark.parametrize('center_z', [-10, 0, 10])
@pytest.mark.parametrize('height', [0.1, 1, 10])
def test_gaussian2d(_x_data, _z_data, height, center_x, center_z, sigma_x, sigma_z):
    """Ensures that gaussian2d function in pybaselines.utils is correct."""
    X, Z = np.meshgrid(_x_data, _z_data)

    expected = height * gaussian(X, 1, center_x, sigma_x) * gaussian(Z, 1, center_z, sigma_z)
    assert_allclose(
        utils.gaussian2d(X, Z, height, center_x, center_z, sigma_x, sigma_z),
        expected, 1e-12, 1e-12
    )


def test_gaussian2d_1d_raises(_x_data, _z_data):
    """Ensures that gaussian2d function raises an error if the input is one dimensional."""
    X, Z = np.meshgrid(_x_data, _z_data)
    with pytest.raises(ValueError):
        utils.gaussian2d(_x_data, _z_data)
    with pytest.raises(ValueError):
        utils.gaussian2d(X, _z_data)
    with pytest.raises(ValueError):
        utils.gaussian2d(_x_data, Z)


@pytest.mark.parametrize('sign', (1, -1))
def test_relative_difference_scalar(sign):
    """Tests relative_difference to ensure it uses abs for scalars."""
    old = 3.0 * sign
    new = 4
    assert_allclose(utils.relative_difference(old, new), abs((old - new) / old))


def test_relative_difference_array():
    """Tests relative_difference to ensure it uses l2 norm for arrays."""
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    norm_ab = np.sqrt(((a - b)**2).sum())
    norm_a = np.sqrt(((a)**2).sum())

    assert_allclose(utils.relative_difference(a, b), norm_ab / norm_a)


def test_relative_difference_array_l1():
    """Tests `norm_order` keyword for relative_difference."""
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    norm_ab = np.abs(a - b).sum()
    norm_a = np.abs(a).sum()

    assert_allclose(utils.relative_difference(a, b, 1), norm_ab / norm_a)


def test_relative_difference_zero():
    """Ensures relative difference works when 0 is the denominator."""
    a = np.array([0, 0, 0])
    b = np.array([4, 5, 6])
    norm_ab = np.sqrt(((a - b)**2).sum())

    assert_allclose(utils.relative_difference(a, b), norm_ab / np.finfo(float).eps)


def test_interp_inplace():
    """Tests that _interp_inplace modified the input array inplace."""
    x = np.arange(10)
    y_actual = 2 + 5 * x

    y_calc = np.empty_like(y_actual)
    y_calc[0] = y_actual[0]
    y_calc[-1] = y_actual[-1]

    output = utils._interp_inplace(x, y_calc, y_calc[0], y_calc[-1])

    # output should be the same object as the input y array
    assert output is y_calc

    assert_allclose(y_calc, y_actual, rtol=1e-12)


@pytest.mark.parametrize('scale', (1., 10., 0.557))
@pytest.mark.parametrize('num_coeffs', (1, 2, 5))
def test_poly_transform_matrix(scale, num_coeffs):
    """
    Tests the matrix that transforms polynomial coefficients from one domain to another.

    Only tests the simple cases where the offset is 0 since more complicated cases are
    handled by the _convert_coef and _convert_coef2d tests.
    """
    transform_matrix = np.eye(num_coeffs)
    for i in range(num_coeffs):
        transform_matrix[i, i] /= scale**i

    domain = np.array([-1, 1]) * scale
    calc_matrix = utils._poly_transform_matrix(num_coeffs, domain)

    assert_allclose(calc_matrix, transform_matrix, atol=1e-12, rtol=1e-14)


@pytest.mark.parametrize('x', (np.array([-5, -2, 0, 1, 8]), np.array([1, 2, 3, 4, 5])))
@pytest.mark.parametrize(
    'coefs', (
        np.array([1, 2]), np.array([-1, 10, 0.2]), np.array([0, 1, 0]),
        np.array([0, 0, 0]), np.array([2, 1e-19])
    )
)
def test_convert_coef(x, coefs):
    """Checks that polynomial coefficients are correctly converted to the original domain."""
    original_domain = np.array([x.min(), x.max()])
    y = np.zeros_like(x)
    for i, coef in enumerate(coefs):
        y = y + coef * x**i

    fit_polynomial = np.polynomial.Polynomial.fit(x, y, coefs.size - 1)
    # fit_coefs correspond to the domain [-1, 1] rather than the original
    # domain of x
    fit_coefs = fit_polynomial.coef

    converted_coefs = utils._convert_coef(fit_coefs, original_domain)

    assert_allclose(converted_coefs, coefs, atol=1e-10)


@pytest.mark.parametrize('x', (np.linspace(-1, 1, 50), np.linspace(-13.5, 11.6, 51)))
@pytest.mark.parametrize('z', (np.linspace(-1, 1, 50), np.linspace(-13.5, 11.6, 51)))
@pytest.mark.parametrize(
    'coef', (
        np.array([
            [1, 0],
            [1, 0]
        ]),
        np.array([
            [1, 1],
            [0, 0]
        ]),
        np.array([
            [1, 0.1, 0.3, -0.5],
            [1, 0.1, 0, 1],
            [0.2, 0, 1.5, -0.3]
        ]),
    )
)
def test_convert_coef2d(x, z, coef):
    """
    Checks that polynomial coefficients are correctly converted to the original domain.

    Notes on the tested x and z values: Data from [-1, 1] has an offset of 0 and a scale
    of 1, so the coefficients are unaffected, while the second set of values has an offset
    not equal to 0 and a scale not equal to 1 so should be a good test of whether the
    conversion is successful.

    """
    x_domain = np.polynomial.polyutils.getdomain(x)
    mapped_x = np.polynomial.polyutils.mapdomain(
        x, x_domain, np.array([-1., 1.])
    )
    z_domain = np.polynomial.polyutils.getdomain(z)
    mapped_z = np.polynomial.polyutils.mapdomain(
        z, z_domain, np.array([-1., 1.])
    )
    X, Z = np.meshgrid(x, z)
    y = np.zeros_like(x)
    for i in range(coef.shape[0]):
        for j in range(coef.shape[1]):
            y = y + coef[i, j] * X**i * Z**j
    y_flat = y.ravel()

    vandermonde = np.polynomial.polynomial.polyvander2d(
        *np.meshgrid(mapped_x, mapped_z),
        (coef.shape[0] - 1, coef.shape[1] - 1)
    ).reshape((-1, (coef.shape[0]) * (coef.shape[1])))

    calc_coef = np.linalg.pinv(vandermonde) @ (y_flat)
    calc_y = vandermonde @ calc_coef  # corresponds to mapped domain

    # sanity check; use slightly higher atol than other checks since
    # the fit can potentially be off by a bit
    assert_allclose(calc_y, y_flat, rtol=1e-10, atol=1e-6)

    converted_coef = utils._convert_coef2d(
        calc_coef, coef.shape[0] - 1, coef.shape[1] - 1, x_domain, z_domain
    )

    mapped_X, mapped_Z = np.meshgrid(mapped_x, mapped_z)
    mapped_polynomial = np.polynomial.polynomial.polyval2d(
        mapped_X, mapped_Z, calc_coef.reshape(coef.shape)
    )

    original_polynomial = np.polynomial.polynomial.polyval2d(X, Z, converted_coef)

    # sanity check that polyval2d recreates with the mapped coefficients
    assert_allclose(mapped_polynomial, calc_y.reshape(y.shape), rtol=1e-10, atol=1e-14)

    assert_allclose(original_polynomial, mapped_polynomial, rtol=1e-10, atol=1e-14)
    assert_allclose(converted_coef, coef, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('diff_order', (0, 1, 2, 3, 4, 5))
def test_difference_matrix(diff_order):
    """Tests common differential matrices."""
    diff_matrix = utils.difference_matrix(10, diff_order).toarray()
    numpy_diff = np.diff(np.eye(10), diff_order, axis=0)

    assert_array_equal(diff_matrix, numpy_diff)


def test_difference_matrix_order_2():
    """
    Tests the 2nd order differential matrix against the actual representation.

    The 2nd order differential matrix is most commonly used,
    so double-check that it is correct.
    """
    diff_matrix = utils.difference_matrix(8, 2).toarray()
    actual_matrix = np.array([
        [1, -2, 1, 0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0, 0, 0, 0],
        [0, 0, 1, -2, 1, 0, 0, 0],
        [0, 0, 0, 1, -2, 1, 0, 0],
        [0, 0, 0, 0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0, 1, -2, 1]
    ])

    assert_array_equal(diff_matrix, actual_matrix)


def test_difference_matrix_order_0():
    """
    Tests the 0th order differential matrix against the actual representation.

    The 0th order differential matrix should be the same as the identity matrix,
    so double-check that it is correct.
    """
    diff_matrix = utils.difference_matrix(10, 0).toarray()
    actual_matrix = identity(10).toarray()

    assert_array_equal(diff_matrix, actual_matrix)


def test_difference_matrix_order_neg():
    """Ensures differential matrix fails for negative order."""
    with pytest.raises(ValueError):
        utils.difference_matrix(10, diff_order=-2)


def test_difference_matrix_order_over():
    """
    Tests the (n + 1)th order differential matrix against the actual representation.

    If n is the number of data points and the difference order is greater than n,
    then differential matrix should have a shape of (0, n) with 0 stored elements,
    following a similar logic as np.diff.

    """
    diff_matrix = utils.difference_matrix(10, 11).toarray()
    actual_matrix = np.empty(shape=(0, 10))

    assert_array_equal(diff_matrix, actual_matrix)


def test_difference_matrix_size_neg():
    """Ensures differential matrix fails for negative data size."""
    with pytest.raises(ValueError):
        utils.difference_matrix(-1)


@pytest.mark.parametrize('form', ('dia', 'csc', 'csr'))
def test_difference_matrix_formats(form):
    """
    Ensures that the sparse format is correctly passed to the constructor.

    Tests both 0-order and 2-order, since 0-order uses a different constructor.
    """
    assert utils.difference_matrix(10, 2, form).format == form
    assert utils.difference_matrix(10, 0, form).format == form


def pad_func(array, pad_width, axis, kwargs):
    """A custom padding function for use with numpy.pad."""
    pad_val = kwargs.get('pad_val', 0)
    array[:pad_width[0]] = pad_val
    if pad_width[1] != 0:
        array[-pad_width[1]:] = pad_val


@pytest.mark.parametrize('kernel_size', (1, 10, 31, 1000, 4000))
@pytest.mark.parametrize('pad_mode', ('reflect', 'extrapolate', pad_func))
@pytest.mark.parametrize('list_input', (False, True))
def test_padded_convolve(kernel_size, pad_mode, list_input, data_fixture):
    """
    Ensures the output of the padded convolution is the same size as the input data.

    Notes
    -----
    `data_fixture` has 1000 data points, so test kernels with size less than, equal to,
    and greater than that size.

    """
    # make a simple uniform window kernel
    kernel = np.ones(kernel_size) / kernel_size
    _, data = data_fixture
    if list_input:
        input_data = data.tolist()
    else:
        input_data = data
    conv_output = utils.padded_convolve(input_data, kernel, pad_mode)

    assert isinstance(conv_output, np.ndarray)
    assert data.shape == conv_output.shape


def test_padded_convolve_empty_kernel():
    """Ensures convolving with an empty kernel fails."""
    with pytest.raises(ValueError):
        utils.padded_convolve(np.arange(10), np.array([]))


@pytest.mark.parametrize(
    'pad_mode', ('reflect', 'REFLECT', 'extrapolate', 'edge', 'constant', pad_func)
)
@pytest.mark.parametrize('pad_length', (0, 1, 2, 20, 500, 1000, 4000))
@pytest.mark.parametrize('list_input', (False, True))
def test_pad_edges(pad_mode, pad_length, list_input, data_fixture):
    """Tests various inputs for utils.pad_edges."""
    _, data = data_fixture
    if list_input:
        data = data.tolist()

    if not callable(pad_mode):
        np_pad_mode = pad_mode.lower()
    else:
        np_pad_mode = pad_mode
    if np_pad_mode != 'extrapolate':
        expected_output = np.pad(data, pad_length, np_pad_mode)
    else:
        expected_output = None

    output = utils.pad_edges(data, pad_length, pad_mode)
    assert isinstance(output, np.ndarray)
    assert len(output) == len(data) + 2 * pad_length

    if expected_output is not None:
        assert_allclose(output, expected_output)


@pytest.mark.parametrize('pad_length', (0, 1, 2, 20, 500, 1000, 4000))
@pytest.mark.parametrize('extrapolate_window', (None, 1, 2, 10, 1001, (10, 20), (1, 1)))
@pytest.mark.parametrize('list_input', (False, True))
def test_pad_edges_extrapolate(pad_length, list_input, extrapolate_window, data_fixture):
    """Ensures extrapolation works for utils.pad_edges."""
    _, data = data_fixture
    if list_input:
        data = data.tolist()

    output = utils.pad_edges(data, pad_length, 'extrapolate', extrapolate_window)
    assert isinstance(output, np.ndarray)
    assert len(output) == len(data) + 2 * pad_length


def test_pad_edges_extrapolate_windows():
    """Ensures the separate extrapolate windows are correctly interpreted."""
    input_array = np.zeros(50)
    input_array[-10:] = 1.
    extrapolate_windows = [40, 10]
    pad_len = 20
    output = utils.pad_edges(
        input_array, pad_len, mode='extrapolate', extrapolate_window=extrapolate_windows
    )

    assert_allclose(output[:pad_len], np.full(pad_len, 0.), 1e-14)
    assert_allclose(output[-pad_len:], np.full(pad_len, 1.), 1e-14)


@pytest.mark.parametrize('extrapolate_window', (0, -2, (0, 0), (5, 0), (5, -1)))
def test_pad_edges_extrapolate_zero_window(extrapolate_window):
    """Ensures an extrapolate_window <= 0 raises an exception."""
    with pytest.raises(ValueError):
        utils.pad_edges(
            np.arange(10), 10, mode='extrapolate', extrapolate_window=extrapolate_window
        )


@pytest.mark.parametrize('pad_mode', ('reflect', 'extrapolate'))
def test_pad_edges_negative_pad_length(pad_mode, data_fixture):
    """Ensures a negative pad length raises an exception."""
    with pytest.raises(ValueError):
        utils.pad_edges(data_fixture[1], -5, pad_mode)


@pytest.mark.parametrize('pad_mode', ('reflect', 'extrapolate'))
def test_get_edges_negative_pad_length(pad_mode, data_fixture):
    """Ensures a negative pad length raises an exception."""
    with pytest.raises(ValueError):
        utils._get_edges(data_fixture[1], -5, pad_mode)


def test_pad_edges_custom_pad_func():
    """Ensures pad_edges works with a callable padding function, same as numpy.pad."""
    input_array = np.arange(20)
    pad_val = 20
    pad_length = 10

    edge_array = np.full(pad_length, pad_val)
    expected_output = np.concatenate((edge_array, input_array, edge_array))

    actual_output = utils.pad_edges(input_array, pad_length, pad_func, pad_val=pad_val)

    assert_allclose(actual_output, expected_output, rtol=1e-12, atol=0)


def test_get_edges_custom_pad_func():
    """Ensures _get_edges works with a callable padding function, same as numpy.pad."""
    input_array = np.arange(20)
    pad_val = 20
    pad_length = 10

    expected_output = np.full(pad_length, pad_val)

    left, right = utils._get_edges(input_array, pad_length, pad_func, pad_val=pad_val)

    assert_array_equal(left, expected_output)
    assert_array_equal(right, expected_output)


@pytest.mark.parametrize(
    'pad_mode', ('reflect', 'REFLECT', 'extrapolate', 'edge', 'constant', pad_func)
)
@pytest.mark.parametrize('pad_length', (0, 1, 2, 20, 500, 1000, 4000))
@pytest.mark.parametrize('list_input', (False, True))
def test_get_edges(pad_mode, pad_length, list_input, data_fixture):
    """Tests various inputs for utils._get_edges."""
    _, data = data_fixture
    if list_input:
        data = data.tolist()

    if not callable(pad_mode):
        np_pad_mode = pad_mode.lower()
    else:
        np_pad_mode = pad_mode

    if pad_length == 0:
        check_output = True
        expected_left = np.array([])
        expected_right = np.array([])
    elif np_pad_mode != 'extrapolate':
        check_output = True
        expected_left, _, expected_right = np.array_split(
            np.pad(data, pad_length, np_pad_mode), [pad_length, -pad_length]
        )
    else:
        check_output = False

    left, right = utils._get_edges(data, pad_length, pad_mode)
    assert isinstance(left, np.ndarray)
    assert len(left) == pad_length
    assert isinstance(right, np.ndarray)
    assert len(right) == pad_length

    if check_output:
        assert_allclose(left, expected_left)
        assert_allclose(right, expected_right)


@pytest.mark.parametrize(
    'pad_mode', ('reflect', 'REFLECT', 'extrapolate', 'edge', 'constant', pad_func)
)
@pytest.mark.parametrize('pad_length', (1, 2, 20, 53))
@pytest.mark.parametrize('list_input', (False, True))
def test_pad_edges2d(pad_mode, pad_length, list_input, data_fixture2d):
    """Tests various inputs for utils.pad_edges2d."""
    *_, data = data_fixture2d
    data_shape = data.shape
    if list_input:
        data = data.tolist()

    if not callable(pad_mode):
        np_pad_mode = pad_mode.lower()
    else:
        np_pad_mode = pad_mode
    if np_pad_mode != 'extrapolate':
        expected_output = np.pad(data, pad_length, np_pad_mode)
    else:
        expected_output = None

    output = utils.pad_edges2d(data, pad_length, pad_mode)
    assert isinstance(output, np.ndarray)
    assert output.ndim == 2
    assert output.shape[0] == data_shape[0] + 2 * pad_length
    assert output.shape[1] == data_shape[1] + 2 * pad_length

    if expected_output is not None:
        assert_allclose(output, expected_output)


@pytest.mark.parametrize('pad_length', (0, 1, 2, 20, 53))
@pytest.mark.parametrize('extrapolate_window', (None, 1, 2, 10, 1001, (10, 20), (1, 1)))
@pytest.mark.parametrize('list_input', (False, True))
def test_pad_edges2d_extrapolate(pad_length, list_input, extrapolate_window, data_fixture2d):
    """Ensures extrapolation works for utils.pad_edges."""
    *_, data = data_fixture2d
    data_shape = data.shape
    if list_input:
        data = data.tolist()

    if np.less_equal(pad_length, 0).any():
        with pytest.raises(NotImplementedError):
            utils.pad_edges2d(data, pad_length, 'extrapolate', extrapolate_window)
    else:
        output = utils.pad_edges2d(data, pad_length, 'extrapolate', extrapolate_window)
        assert isinstance(output, np.ndarray)
        assert output.shape[0] == data_shape[0] + 2 * pad_length
        assert output.shape[1] == data_shape[1] + 2 * pad_length


def test_pad_edges2d_extrapolate_windows():
    """Ensures the separate extrapolate windows are correctly interpreted."""
    input_array = np.zeros(400).reshape(20, 20)
    input_array[-10:] = 1.
    extrapolate_windows = [5, 10]
    pad_len = 5
    output = utils.pad_edges2d(
        input_array, pad_len, mode='extrapolate', extrapolate_window=extrapolate_windows
    )

    assert_allclose(
        output[:pad_len, pad_len:-pad_len], np.full((pad_len, input_array.shape[1]), 0.), 1e-14
    )
    assert_allclose(
        output[-pad_len:, pad_len:-pad_len], np.full((pad_len, input_array.shape[1]), 1.), 1e-14
    )


@pytest.mark.parametrize('extrapolate_window', (0, -2, (0, 0), (5, 0), (5, -1)))
def test_pad_edges2d_extrapolate_zero_window(small_data2d, extrapolate_window):
    """Ensures an extrapolate_window <= 0 raises an exception."""
    with pytest.raises(ValueError):
        utils.pad_edges2d(
            small_data2d, 10, mode='extrapolate', extrapolate_window=extrapolate_window
        )


@pytest.mark.parametrize('pad_mode', ('reflect', 'extrapolate'))
def test_pad_edges2d_negative_pad_length(pad_mode, data_fixture2d):
    """Ensures a negative pad length raises an exception."""
    with pytest.raises(ValueError):
        utils.pad_edges2d(data_fixture2d[-1], -5, pad_mode)


def test_pad_edges2d_custom_pad_func():
    """Ensures pad_edges works with a callable padding function, same as numpy.pad."""
    input_array = np.arange(2000).reshape(50, 40)
    pad_val = 20
    pad_length = 10

    expected_output = np.empty(
        (input_array.shape[0] + 2 * pad_length, input_array.shape[1] + 2 * pad_length)
    )
    expected_output[:pad_length] = pad_val
    expected_output[-pad_length:] = pad_val
    expected_output[:, :pad_length] = pad_val
    expected_output[:, -pad_length:] = pad_val
    expected_output[pad_length:-pad_length, pad_length:-pad_length] = input_array

    actual_output = utils.pad_edges(input_array, pad_length, pad_func, pad_val=pad_val)

    assert_allclose(actual_output, expected_output, rtol=1e-12, atol=0)


@pytest.mark.parametrize('seed', (123, 98765))
def test_invert_sort(seed):
    """Ensures the inverted sort works."""
    values = np.random.default_rng(seed).normal(0, 10, 1000)
    sort_order = values.argsort(kind='mergesort')

    expected_inverted_sort = sort_order.argsort(kind='mergesort')
    inverted_order = utils._inverted_sort(sort_order)

    assert_array_equal(expected_inverted_sort, inverted_order)
    assert_array_equal(values, values[sort_order][inverted_order])


@pytest.mark.parametrize('needs_sorting', (True, False))
def test_determine_sorts(needs_sorting):
    """Ensures the sort and inverted sort determinations work."""
    data = np.linspace(-1, 1, 20)
    original_data = data.copy()
    if needs_sorting:
        data[5:10] = data[5:10][::-1]

    sort_order, inverted_order = utils._determine_sorts(data)
    if not needs_sorting:
        assert sort_order is None
        assert inverted_order is None
    else:
        assert_array_equal(data[sort_order], original_data)
        assert_array_equal(sort_order, data.argsort(kind='mergesort'))
        assert_array_equal(data[sort_order][inverted_order], data)


@pytest.mark.parametrize('two_d', (True, False))
def test_sort_array_none(two_d):
    """Tests the case where the sorting array is None, which should skip sorting."""
    data = np.linspace(-1, 1, 20)
    if two_d:
        data = data[None, :]

    assert_allclose(data, utils._sort_array(data, sort_order=None), atol=0, rtol=1e-14)


@pytest.mark.parametrize('two_d', (True, False))
def test_sort_array(two_d):
    """Ensures array sorting works with 1d arrays."""
    data = np.linspace(-1, 1, 20)
    reversed_data = data[::-1]
    sort_order = np.arange(len(data))[::-1]
    if two_d:
        data = np.array([data, data])
        reversed_data = np.array([reversed_data, reversed_data])

    assert_allclose(data, utils._sort_array(reversed_data, sort_order), atol=0, rtol=1e-14)


@pytest.mark.parametrize('three_d', (True, False))
def test_sort_array2d_none(three_d):
    """Tests the case where the sorting array is None, which should skip sorting."""
    data = np.linspace(-1, 1, 20).reshape(5, 4)
    if three_d:
        data = data[None, :]

    assert_allclose(data, utils._sort_array2d(data, sort_order=None), atol=0, rtol=1e-14)


@pytest.mark.parametrize('sort_x', (True, False, None))
@pytest.mark.parametrize('three_d', (True, False))
def test_sort_array2d(three_d, sort_x):
    """
    Ensures sorting for 2d data works.

    Each of the three `sort_x` cases corresponds to how _Algorithm2D will make its _sort_order
    attribute if given only x, only z, and both x and z, respectively.
    """
    x = np.linspace(-1, 1, 20)
    z = np.linspace(-2, 2, 30)
    x_sort_order = np.arange(len(x))
    z_sort_order = np.arange(len(z))

    X, Z = np.meshgrid(x, z)
    data = X + 2 * Z

    if sort_x is None:  # sort both x and z, so reverse both x and z
        x2 = x[::-1]
        x_sort_order = x_sort_order[::-1]
        z2 = z[::-1]
        z_sort_order = z_sort_order[::-1]
        sort_order = (z_sort_order[:, None], x_sort_order[None, :])
    elif sort_x:  # sort just x, so reverse just x
        x2 = x[::-1]
        x_sort_order = x_sort_order[::-1]
        z2 = z
        sort_order = (..., x_sort_order)
    else:  # sort just z, so reverse just z
        x2 = x
        z2 = z[::-1]
        z_sort_order = z_sort_order[::-1]
        sort_order = z_sort_order

    X2, Z2 = np.meshgrid(x2, z2)
    reversed_data = X2 + 2 * Z2
    if three_d:
        data = np.array([data, data])
        reversed_data = np.array([reversed_data, reversed_data])

    assert_allclose(data, utils._sort_array2d(reversed_data, sort_order), atol=0, rtol=1e-14)


@pytest.mark.parametrize('diff_order', (1, 2, 3))
def test_whittaker_smooth(data_fixture, diff_order):
    """Ensures the Whittaker smoothing function performs correctly."""
    x, y = data_fixture
    lam = 1
    output = utils.whittaker_smooth(y, lam, diff_order)

    assert isinstance(output, np.ndarray)

    # construct the sparse solution and compare
    len_y = len(y)
    diff_matrix = utils.difference_matrix(len_y, diff_order, 'csc')
    penalty = lam * (diff_matrix.T @ diff_matrix)

    # solve the simple case for all weights are 1
    expected_output = spsolve(identity(len_y) + penalty, y)

    assert_allclose(output, expected_output, 1e-6)


@pytest.mark.parametrize('diff_order', (1, 2, 3))
@pytest.mark.parametrize('num_knots', (10, 100, 200))
@pytest.mark.parametrize('spline_degree', (1, 2, 3))
def test_pspline_smooth(data_fixture, diff_order, num_knots, spline_degree):
    """Ensures the Penalized Spline smoothing function performs correctly."""
    x, y = data_fixture
    lam = 1
    output, tck = utils.pspline_smooth(
        y, x, lam=lam, diff_order=diff_order, num_knots=num_knots, spline_degree=spline_degree
    )

    assert isinstance(output, np.ndarray)

    # construct the sparse solution and compare
    len_y = len(y)
    knots = _spline_utils._spline_knots(x, num_knots, spline_degree, True)
    basis = BSpline.design_matrix(x, knots, spline_degree)
    num_bases = basis.shape[1]
    penalty_matrix = dia_object(
        (_banded_utils.diff_penalty_diagonals(num_bases, diff_order, lower_only=False),
        np.arange(diff_order, -(diff_order + 1), -1)), shape=(num_bases, num_bases)
    ).tocsr()
    weights = diags(np.ones(len_y), format='csr')

    # solve the simple case for all weights are 1
    coeffs = spsolve(basis.T @ weights @ basis + lam * penalty_matrix, basis.T @ weights @ y)

    assert_allclose(basis @ coeffs, output, 1e-6)

    # ensure tck is the knots, coefficients, and spline degree
    assert len(tck) == 3

    # now recreate the spline with scipy's BSpline and ensure it is the same
    recreated_spline = BSpline(*tck)(x)

    assert_allclose(recreated_spline, output, rtol=1e-10)


@pytest.mark.parametrize('two_d', (True, False))
def test_estimate_window(small_data2d, two_d):
    """Ensures estimate_window has the correct outputs for the dimensions of the input."""
    data = small_data2d
    if not two_d:
        data = data.flatten()

    output = utils.estimate_window(data)
    if two_d:
        assert output.shape == (2,)
        assert isinstance(output, np.ndarray)
        assert output.dtype == int
    else:
        assert isinstance(output, int)

    # also ensure that the old optimize_window also works the same
    output_opt = utils.optimize_window(data)
    if two_d:
        assert output.shape == (2,)
        assert isinstance(output, np.ndarray)
    else:
        assert isinstance(output, int)
    assert_allclose(output_opt, output, rtol=1e-12, atol=0)


@pytest.mark.parametrize('min_val', (1.1, 2.2))
@pytest.mark.parametrize('max_val', (9.1, 11.2, 13))
@pytest.mark.parametrize('step', (1.1, 2))
@pytest.mark.parametrize('two_d', (True, False))
def test_estimate_window_nonint_fails(small_data2d, two_d, min_val, max_val, step):
    """Ensures estimate_window fails if given non-integer window values."""
    data = small_data2d
    if not two_d:
        data = data.flatten()

    with pytest.raises(TypeError, match='all window sizes must be integers'):
        utils.estimate_window(
            data, min_half_window=min_val, max_half_window=max_val, increment=step
        )


@pytest.mark.parametrize('two_d', (True, False))
def test_make_window(small_data2d, two_d):
    """Ensures _make_window has the correct outputs for the dimensions of the input."""
    data = small_data2d
    if not two_d:
        data = data.flatten()

    # _make_window is always called after _setup_morphological, so
    # the half-window will always be set correctly as an int in 1D and
    # np.array([int, int]) for 2D
    half_window = 5
    if two_d:
        half_window = np.array([half_window, half_window])
        expected_window = 2 * half_window + 1
    else:
        expected_window = [2 * half_window + 1]

    output = utils._make_window(data, half_window)

    assert len(output) == data.ndim
    assert isinstance(output, np.ndarray if two_d else list)
    assert_array_equal(output, expected_window)

    # can also check that ints are correctly converted to 2d, even though it
    # shouldn't be used this way internally
    if two_d:
        half_window_int = 5
        expected_window_int = [2 * half_window_int + 1] * 2
        output = utils._make_window(data, half_window_int)
        assert isinstance(output, list)
        assert len(output) == 2
        assert_array_equal(output, expected_window_int)


@pytest.mark.parametrize('two_d', (True, False))
@pytest.mark.parametrize('input_opening', (True, False))
def test_average_opening(small_data2d, two_d, input_opening):
    """Ensures _average_opening has the correct outputs for the dimensions of the input."""
    data = small_data2d
    if not two_d:
        data = data.flatten()

    # _average_opening is always called after _setup_morphological, so
    # the half-window will always be set correctly as an int in 1D and
    # np.array([int, int]) for 2D
    half_window = 5
    if two_d:
        half_window = np.array([half_window, half_window])
        window = 2 * half_window + 1
    else:
        window = [2 * half_window + 1]
    opening_ = grey_opening(data, window)

    expected_output = 0.5 * (grey_dilation(opening_, window) + grey_erosion(opening_, window))

    output = utils._avg_opening(data, half_window, opening=opening_ if input_opening else None)

    assert output.shape == data.shape
    assert isinstance(output, np.ndarray)
    assert_allclose(output, expected_output, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('data_size', (500, 1000, 1001))
@pytest.mark.parametrize(
    'baseline_type', ('exponential', 'gaussian', 'linear', 'sine', 'gaussian_small')
)
@pytest.mark.parametrize('signal_type', (1, 2))
@pytest.mark.parametrize('return_baseline', (True, False))
def test_make_data(data_size, baseline_type, signal_type, return_baseline):
    """Ensures basic functionality of the make_data function."""
    output = utils.make_data(
        data_size, bkg_type=baseline_type, signal_type=signal_type, return_baseline=return_baseline,
        noise_std=0.2
    )
    if return_baseline:
        assert len(output) == 3
        x, y, baseline = output
    else:
        assert len(output) == 2
        x, y = output
        baseline = None

    assert isinstance(x, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert x.shape == (data_size,)
    assert y.shape == (data_size,)

    if baseline is not None:
        assert isinstance(baseline, np.ndarray)
        assert baseline.shape == (data_size,)


def test_make_data_invalid_baseline():
    """Ensures an error is raised when an invalid baseline type is specified."""
    with pytest.raises(ValueError):
        utils.make_data(100, bkg_type='aaaaa')


def test_make_data_invalid_signal():
    """Ensures an error is raised when an invalid signal type is specified."""
    with pytest.raises(ValueError):
        utils.make_data(100, signal_type=3)


@pytest.mark.parametrize('half_window', (1, 2, 22))
def test_mollifier_kernel(half_window):
    """Ensures the mollification kernel is correctly calculated."""
    window_size = 2 * half_window + 1
    x = (np.arange(0, window_size) - half_window) / half_window
    expected_kernel = np.zeros_like(x)
    mask = abs(x) < 1
    expected_kernel[mask] = np.exp(-1 / (1 - (x[mask])**2))
    expected_kernel /= expected_kernel.sum()

    kernel = utils._mollifier_kernel(half_window)

    assert isinstance(kernel, np.ndarray)
    assert_allclose(kernel, expected_kernel, rtol=1e-14, atol=1e-14)
    assert kernel.size == window_size
    assert kernel.shape == (window_size,)
    assert_allclose(np.sum(kernel), 1)
    assert np.all(kernel >= 0)


@pytest.mark.parametrize('half_window', (0, 1))
def test_mollifier_kernel_zero_window(data_fixture, half_window):
    """
    Ensures a half-window of 0 or 1 is handled properly by _mollifier_kernel.

    Based on the kernel definition, a half-window of 0 or 1 should both be produce a kernel with
    only a single non-zero value and should not modify the data when used in convolution.
    """
    window_size = 2 * half_window + 1
    kernel = utils._mollifier_kernel(half_window)

    assert isinstance(kernel, np.ndarray)
    assert kernel.size == window_size
    assert kernel.shape == (window_size,)
    if half_window == 0:
        assert_array_equal(kernel, 1)
    else:
        assert_array_equal(kernel, np.array([0, 1, 0]))
    assert_allclose(np.sum(kernel), 1)

    x, y = data_fixture
    out = utils.padded_convolve(y, kernel)
    assert_array_equal(y, out)


@pytest.mark.parametrize('list_input', (True, False))
@pytest.mark.parametrize('input_x', (True, False))
def test_estimate_polyorder(list_input, input_x):
    """Ensures basic functionality of estimate_polyorder."""
    x, y = utils.make_data(bkg_type='gaussian_small')
    if list_input:
        x = list(x)
        y = list(y)
    if input_x:
        estimated_order = utils.estimate_polyorder(y, x)
    else:
        estimated_order = utils.estimate_polyorder(y)

    assert isinstance(estimated_order, int)
    assert estimated_order == 3  # integration test; need to change if y changes for this test


def test_estimate_polyorder_failures(data_fixture):
    """Ensures expected exceptions are raised within estimate_polyorder."""
    x, y = data_fixture
    with pytest.raises(ValueError, match='min_value must be greater than or equal to 0'):
        utils.estimate_polyorder(y, x, min_value=-1)
    with pytest.raises(TypeError, match='min_value must be an integer'):
        utils.estimate_polyorder(y, x, min_value=1.0)
    with pytest.raises(ValueError, match='max_value must be greater than 0'):
        utils.estimate_polyorder(y, x, max_value=-1)
    with pytest.raises(TypeError, match='max_value must be an integer'):
        utils.estimate_polyorder(y, x, max_value=1.0)
    with pytest.raises(ValueError, match='max_value must be greater than min_value'):
        utils.estimate_polyorder(y, x, min_value=5, max_value=5)
    with pytest.raises(ValueError, match='max_value must be greater than min_value'):
        utils.estimate_polyorder(y, x, min_value=5, max_value=4)


def test_get_rng():
    """Ensures _get_rng works with integers or existing generators."""
    seed = 123

    assert_allclose(
        utils._get_rng(seed).normal(0.5, 0.5, 5),
        np.random.default_rng(seed).normal(0.5, 0.5, 5), rtol=1e-16, atol=1e-16
    )

    expected_rng = np.random.default_rng(seed)
    output_rng = utils._get_rng(expected_rng)
    assert output_rng is expected_rng
    # call order matters, so create new generator within accuracy test
    assert_allclose(
        output_rng.normal(0.5, 0.5, 5),
        np.random.default_rng(seed).normal(0.5, 0.5, 5), rtol=1e-16, atol=1e-16
    )

    expected_rng2 = np.random.RandomState(seed)
    output_rng2 = utils._get_rng(expected_rng2)
    assert output_rng2 is expected_rng2
    assert_allclose(
        output_rng2.normal(0.5, 0.5, 5),
        np.random.RandomState(seed).normal(0.5, 0.5, 5), rtol=1e-16, atol=1e-16
    )


@pytest.mark.parametrize('one_d', (True, False))
def test_masked_convolve(one_d):
    """Compares _masked_convolve against Astropy's implementation.

    The library Astropy has a well-tested masked convolution implementation, so
    can compare the pybaselines implementation to Astropy to ensure correctness.

    The Astropy data was generated using::

        from astropy.convolution import convolve
        astropy_output = convolve(y, kernel, mask=mask, boundary='extend')

    using Astropy version 7.2.0.

    """
    window_size = 7
    sigma = 1
    if one_d:
        y = get_data(num_points=200)[-1]
        kernel = utils.gaussian_kernel(window_size, sigma)
    else:
        y = get_data2d(num_points=(20, 31))[-1]
        x_win = np.arange(window_size) - (window_size - 1) / 2
        kernel = utils.gaussian2d(
            *np.meshgrid(x_win, x_win, indexing='ij'), 1, 0, 0, sigma, sigma
        )
        kernel /= kernel.sum()

    mask = np.random.default_rng(0).choice((True, False), y.shape, p=(0.3, 0.7))

    output = utils._masked_convolve(y, kernel, mask=mask, fill_nan=False)
    astropy_output = np.loadtxt(
        Path(__file__).parent.joinpath(f'data/masked_convolve_{"1d" if one_d else "2d"}.csv'),
        delimiter=','
    )
    assert_allclose(output, astropy_output, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('one_d', (True, False))
def test_masked_convolve_zeros_mask(one_d):
    """Ensures an all False mask produces a regular convolution."""
    if one_d:
        y = get_data()[-1]
    else:
        y = get_data2d()[-1]

    kernel = np.ones((11,) * y.ndim)
    kernel /= kernel.sum()

    output = utils._masked_convolve(y, kernel, mask=np.zeros(y.shape, dtype=bool))

    convolve_func = convolve1d if y.ndim == 1 else convolve
    expected = convolve_func(y, kernel, mode='nearest')

    assert_allclose(output, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('one_d', (True, False))
def test_masked_convolve_kernel_dim_mismatch_fails(one_d):
    """Ensures dimension mismatch between the data and kernel raises an error."""
    if one_d:
        y = get_data()[-1]
        kernel_shape = (5, 5)
    else:
        y = get_data2d()[-1]
        kernel_shape = 5

    mask = np.random.default_rng(0).choice((True, False), y.shape, p=(0.3, 0.7))
    kernel = np.ones(kernel_shape)
    with pytest.raises(
        ValueError, match='data and kernel must have the same number of dimensions'
    ):
        utils._masked_convolve(y, kernel, mask=mask)


@pytest.mark.parametrize('one_d', (True, False))
def test_masked_convolve_mask_mismatch_fails(one_d):
    """Ensures shape mismatch between the data and mask raises an error."""
    if one_d:
        y = get_data()[-1]
    else:
        y = get_data2d()[-1]

    mask = np.random.default_rng(0).choice((True, False), np.array(y.shape) + 1, p=(0.3, 0.7))
    kernel = np.ones((1,) * y.ndim)
    with pytest.raises(ValueError, match='y and mask much have the same shape'):
        utils._masked_convolve(y, kernel, mask=mask)


@pytest.mark.parametrize('kernel_shape', (8, (7, 8), (10, 10)))
def test_masked_convolve_even_kernel_fails(kernel_shape):
    """Ensures an even sized kernel fails."""
    sigma = 1
    if isinstance(kernel_shape, int):
        y = get_data(num_points=200)[-1]
        kernel = utils.gaussian_kernel(kernel_shape, sigma)
    else:
        y = get_data2d(num_points=(20, 31))[-1]
        x_window = np.arange(kernel_shape[0]) - (kernel_shape[0] - 1) / 2
        z_window = np.arange(kernel_shape[1]) - (kernel_shape[1] - 1) / 2
        kernel = utils.gaussian2d(
            *np.meshgrid(x_window, z_window, indexing='ij'), 1, 0, 0, sigma, sigma
        )

    mask = np.random.default_rng(0).choice((True, False), y.shape, p=(0.3, 0.7))
    with pytest.raises(ValueError, match='kernel must have odd length in all dimensions'):
        utils._masked_convolve(y, kernel, mask=mask)


@pytest.mark.parametrize('fill_nan', (True, False))
def test_masked_convolve_fill_nan(fill_nan):
    """Ensures `fill_nan` behaves as expected."""
    y = np.random.default_rng(0).uniform(0, 0.5, 20)
    mask = np.zeros_like(y, dtype=bool)
    mask[5:15] = True
    kernel = utils.gaussian_kernel(3)

    if fill_nan:
        context = pytest.warns(utils.ParameterWarning, match='kernel is too small for the mask')
    else:
        context = pytest.raises(ValueError, match='kernel is too small for the mask')

    with context:
        utils._masked_convolve(y, kernel, mask, fill_nan=fill_nan)


@pytest.mark.parametrize('use_weights', (True, False))
@pytest.mark.parametrize('one_d', (True, False))
def test_wrss(one_d, use_weights):
    """Ensures weighted residual sum of squares calculation is correct."""
    if one_d:
        y = get_data()[-1]
    else:
        y = get_data2d()[-1]

    if use_weights:
        weights = np.random.default_rng(0).uniform(1e-6, 1., y.shape)
        expected = (weights * y**2).sum()
    else:
        weights = None
        expected = (y**2).sum()

    output = utils._wrss(y, weights)

    assert_allclose(output, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('use_default', (True, False))
def test_deprecate_kwarg(use_default):
    """
    Ensures _deprecate_kwarg decorator works as expected.

    Test both default and non-default inputs to ensure they're both picked up as issues when
    expected.

    """
    default = 2
    input_val = default if use_default else default + 1
    expected_output = input_val + 5

    @utils._deprecate_kwarg('b', 'a', '1.0')
    def f(b=default, c=1):
        return b + 5

    # using non-deprecated kwarg works fine
    assert f(input_val) == expected_output
    assert f(b=input_val) == expected_output
    assert f(b=input_val, c=2) == expected_output

    with pytest.warns(
        DeprecationWarning,
        match='`a` is deprecated and will be removed in version 1.0; use `b` instead'
    ):
        assert f(a=input_val) == expected_output

    with pytest.raises(
        ValueError, match='both `b` and `a` cannot be specified; use `b`'
    ):
        f(a=input_val, b=input_val)

    with pytest.raises(
        ValueError, match='both `b` and `a` cannot be specified; use `b`'
    ):
        f(input_val, a=input_val)


@pytest.mark.parametrize(
    'values', (np.arange(10), np.linspace(-10, 10), np.full(10, 1))
)
def test_median_absolute_value(values):
    """Tests the median absolute values function."""
    mav_calc = utils._median_absolute_value(values)
    mav_actual = np.median(np.abs(values)) / 0.6744897501960817

    assert_allclose(mav_calc, mav_actual, rtol=1e-14, atol=1e-14)

    # also compare against scipy, set center to 0 to make the MAD into MAV
    mav_scipy = median_abs_deviation(
        values, scale='normal', center=lambda *args, **kwargs: 0
    )
    assert_allclose(mav_calc, mav_scipy, rtol=1e-14, atol=1e-14)
