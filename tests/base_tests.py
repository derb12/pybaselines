# -*- coding: utf-8 -*-
"""Base functions and classes for testing pybaselines.

@author: Donald Erb
Created on March 30, 2025

"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial, wraps
import inspect

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import interpolate

import pybaselines
from pybaselines import Baseline, Baseline2D, _nd, results, utils
from pybaselines.two_d._algorithm_setup import _Algorithm2D


def ensure_deprecation(deprecation_major, deprecation_minor):
    """Decorator to ensure deprecations are performed as scheduled.

    Parameters
    ----------
    deprecation_major : int
        The major version of the deprecation.
    deprecation_minor : int
        The minor version of the deprecation.

    Examples
    --------
    If the deprecation for a function was scheduled for version 1.2, usage would look like:

        @ensure_deprecation(1, 2)
        def func(...)

    """
    def wrapper(func):
        version = [int(val) for val in pybaselines.__version__.lstrip('v').split('.')[:2]]
        current_major, current_minor = version
        if current_major > deprecation_major:
            needs_addressed = True
        elif current_major == deprecation_major and current_minor >= deprecation_minor:
            needs_addressed = True
        else:
            needs_addressed = False

        @wraps(func)
        def inner(*args, **kwargs):
            if needs_addressed:
                raise AssertionError(
                    ('Need to address this deprecation before releasing '
                    f'version {deprecation_major}.{deprecation_minor}')
                )
            return func(*args, **kwargs)
        return inner

    return wrapper


def gaussian(x, height=1.0, center=0.0, sigma=1.0):
    """
    Generates a Gaussian distribution based on height, center, and sigma.

    Parameters
    ----------
    x : numpy.ndarray
        The x-values at which to evaluate the distribution.
    height : float, optional
        The maximum height of the distribution. Default is 1.0.
    center : float, optional
        The center of the distribution. Default is 0.0.
    sigma : float, optional
        The standard deviation of the distribution. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        The Gaussian distribution evaluated with x.

    Notes
    -----
    This is the same code as in pybaselines.utils.gaussian, but
    this removes the dependence on pybaselines so that if an error
    with pybaselines occurs, this will be unaffected.

    """
    return height * np.exp(-0.5 * ((x - center)**2) / sigma**2)


def gaussian_alt(x, height=1.0, center=0.0, sigma_alt=1.0):
    """
    An alternate Gaussian as used by some papers.

    Some papers use a single denominator such that the alternate Gaussian is
    ``G_alt = height * exp(-(x - center)**2 / sigma_alt)``, where compared
    to a typical Gaussian defined with `sigma`, ``sigma = sqrt(sigma_alt / 2)``.

    Parameters
    ----------
    x : numpy.ndarray
        The x-values at which to evaluate the distribution.
    height : float, optional
        The maximum height of the distribution. Default is 1.0.
    center : float, optional
        The center of the distribution. Default is 0.0.
    sigma_alt : float, optional
        The alternate sigma of the distribution. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        The Gaussian distribution evaluated with x.

    """
    return gaussian(x, height, center, np.sqrt(sigma_alt / 2))


def gaussian2d(x, z, height=1.0, center_x=0.0, center_z=0.0, sigma_x=1.0, sigma_z=1.0):
    """
    Generates a Gaussian distribution based on height, center, and sigma.

    Parameters
    ----------
    x : numpy.ndarray, shape (M, N)
        The x-values at which to evaluate the distribution.
    z : numpy.ndarray, shape (M, N)
        The z-values at which to evaluate the distribution.
    height : float, optional
        The maximum height of the distribution. Default is 1.0.
    center_x : float, optional
        The center of the distribution in the x-axis. Default is 0.0.
    sigma_x : float, optional
        The standard deviation of the distribution in the x-axis. Default is 1.0.
    center_z : float, optional
        The center of the distribution in the z-axis. Default is 0.0.
    sigma_z : float, optional
        The standard deviation of the distribution in the z-axis. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        The Gaussian distribution evaluated with x.

    Notes
    -----
    This is the same code as in pybaselines.utils.gaussian2d, but
    this removes the dependence on pybaselines so that if an error
    with pybaselines occurs, this will be unaffected.

    """
    return height * gaussian(x, 1, center_x, sigma_x) * gaussian(z, 1, center_z, sigma_z)


class _Poly2D(_Algorithm2D):
    """A class that provides a 2D polynomial method for testing purposes."""

    @_Algorithm2D._handle_io
    def poly(self, data, poly_order=2, weights=None, max_cross=None):
        """
        Computes a polynomial fit to the data.

        The `poly` method was deprecated in pybaselines version 1.3.0, but this method is
        retained for testing purposes since NumPy doesn't provide a straightforward 2D
        analogue of `np.polynomial.Polynomial.fit`.

        Parameters
        ----------
        data : array-like, shape (M, N)
            The y-values of the measured data.
        poly_order : int or Sequence[int, int], optional
            The polynomial orders for the rows and columns. If a single value is given, will use
            that for both rows and columns. Default is 2.
        weights : array-like, shape (M, N), optional
            The weighting array. If None (default), then will be an array with
            shape equal to (M, N) and all values set to 1.
        max_cross : int, optional
            The maximum degree for the cross terms. For example, if `max_cross` is 1, then
            ``x * z**2``, ``x**2 * z``, and ``x**2 * z**2`` would all be set to 0. Default is
            None, which does not limit the cross terms.

        Returns
        -------
        baseline : numpy.ndarray, shape (M, N)
            The calculated baseline.
        dict
            An empty dictionary so that `_Algorithm2D._handle_io` does not throw an error. No
            parameters are of concern for this testing class.

        """
        y, weight_array, pseudo_inverse = self._setup_polynomial(
            data, weights, poly_order, calc_vander=True, calc_pinv=True, max_cross=max_cross
        )
        sqrt_w = np.sqrt(weight_array)

        coef = pseudo_inverse @ (sqrt_w * y)
        baseline = self._polynomial.vandermonde @ coef

        return baseline, {}


def get_data(include_noise=True, num_points=1000, two_d=False):
    """Creates x- and y-data for testing.

    Parameters
    ----------
    include_noise : bool, optional
        If True (default), will include noise with the y-data.
    num_points : int, optional
        The number of data points to use. Default is 1000.
    two_d : bool, optional
        If True, will stack the output `y_data` for algorithms that require 2D data.
        Otherwise, `y_data` will be one dimensional.

    Returns
    -------
    x_data : numpy.ndarray
        The x-values.
    y_data : numpy.ndarray
        The y-values.

    """
    x_data = np.linspace(1, 100, num_points)
    y_data = (
        500  # constant baseline
        + 0.1 * x_data  # linear baseline
        + gaussian(x_data, 10, 25)
        + gaussian(x_data, 20, 50)
        + gaussian(x_data, 10, 75)
    )
    if include_noise:
        y_data += np.random.default_rng(0).normal(0, 0.5, x_data.size)

    if two_d:
        y_data = np.vstack((y_data, y_data))

    return x_data, y_data


def get_data2d(include_noise=True, num_points=(30, 41), three_d=False):
    """Creates x-, z-, and y-data for testing.

    Parameters
    ----------
    include_noise : bool, optional
        If True (default), will include noise with the y-data.
    num_points : Container[int, int], optional
        The number of data points to use for x, and z, respectively. Default
        is (30, 41), which uses different numbers so that any issues caused
        by not having a square matrix will be seen.
    three_d : bool, optional
        If True, will stack the output `y_data` for algorithms that require 3D data.
        Otherwise, `y_data` will be two dimensional.

    Returns
    -------
    x_data : numpy.ndarray
        The x-values.
    z_data : numpy.ndarray
        The z-values
    y_data : numpy.ndarray
        The y-values.

    """
    x_num_points, z_num_points = num_points
    x_data = np.linspace(1, 100, x_num_points)
    z_data = np.linspace(1, 120, z_num_points)
    X, Z = np.meshgrid(x_data, z_data, indexing='ij')
    y_data = (
        500  # constant baseline
        + 0.02 * X + 0.05 * Z  # linear baseline
        + gaussian2d(X, Z, 10, 25, 25)
        + gaussian2d(X, Z, 20, 50, 50)
        + gaussian2d(X, Z, 10, 75, 75)
    )
    if include_noise:
        y_data += np.random.default_rng(0).normal(0, 0.5, y_data.shape)

    if three_d:
        y_data = np.array((y_data, y_data))

    return x_data, z_data, y_data


def get_2dspline_inputs(num_knots=5, spline_degree=3, lam=1, diff_order=2):
    """Helper function to handle array-like values for simple cases in testing."""
    if isinstance(num_knots, int):
        num_knots_x = num_knots
        num_knots_z = num_knots
    else:
        num_knots_x, num_knots_z = num_knots
    if isinstance(spline_degree, int):
        spline_degree_x = spline_degree
        spline_degree_z = spline_degree
    else:
        spline_degree_x, spline_degree_z = spline_degree
    if isinstance(lam, (int, float)):
        lam_x = lam
        lam_z = lam
    else:
        lam_x, lam_z = lam
    if isinstance(diff_order, int):
        diff_order_x = diff_order
        diff_order_z = diff_order
    else:
        diff_order_x, diff_order_z = diff_order

    return (
        num_knots_x, num_knots_z, spline_degree_x, spline_degree_z,
        lam_x, lam_z, diff_order_x, diff_order_z
    )


def changing_dataset(data_size=1000, dataset_size=100, two_d=False):
    """
    Creates a dataset containing data with different baselines.

    Useful for comparing results where issues repeatedly fitting a baseline are possible.

    Parameters
    ----------
    data_size : int, optional
        The number of points for the data. Default is 1000.
    dataset_size : int, optional
        The number of data within the dataset. Default is 100.

    Returns
    -------
    x : numpy.ndarray, shape (`data_size`,)
        The x-values for the data.
    dataset : numpy.ndarray, shape (`dataset_size`, `data_size`)
        The dataset for testing.

    """
    x = np.linspace(0, 1000, data_size)
    signal = gaussian(x, 6, 550, 6)
    baseline = 5 + 15 * np.exp(-x / 1000) + gaussian(x, 5, 700, 300)
    # change baseline shapes so that differences are more pronounced between each fit
    baselines = np.linspace(-1, 1, dataset_size).reshape(-1, 1) * baseline
    noise = np.random.default_rng(0).normal(
        0, 0.2, (dataset_size * x.size)
    ).reshape(dataset_size, -1)

    dataset = signal + noise + baselines
    if two_d:
        dataset = np.array([np.vstack((data, data)) for data in dataset])

    return x, dataset


def changing_dataset2d(data_size=(40, 33), dataset_size=20, three_d=False):
    """
    Creates a dataset containing data with different baselines.

    Useful for comparing results where issues repeatedly fitting a baseline are possible.

    Parameters
    ----------
    data_size : Container[int, int], optional
        The number of data points to use for x, and z, respectively. Default
        is (50, 40), which uses different numbers so that any issues caused
        by not having a square matrix will be seen.
    dataset_size : int, optional
        The number of data within the dataset. Default is 20.

    Returns
    -------
    x : numpy.ndarray, shape (`data_size[0]`,)
        The x-values for the data.
    z : numpy.ndarray, shape (`data_size[1]`,)
        The z-values for the data.
    dataset : numpy.ndarray, shape (`dataset_size`, `data_size`)
        The dataset for testing.

    """
    x_num_points, z_num_points = data_size
    x = np.linspace(1, 100, x_num_points)
    z = np.linspace(1, 120, z_num_points)
    X, Z = np.meshgrid(x, z, indexing='ij')
    signal = gaussian2d(X, Z, 50, 50, 60)

    baseline = 5 + 0.5 * X + 0.005 * Z**2
    # change baseline shapes so that differences are more pronounced between each fit
    baselines = np.array([baseline * val for val in np.linspace(-1, 1, dataset_size)])
    noise = np.random.default_rng(0).normal(
        0, 1, (dataset_size * X.size)
    ).reshape(dataset_size, *data_size)

    dataset = signal + noise + baselines

    if three_d:
        dataset = np.array([np.array((data, data)) for data in dataset])

    return x, z, dataset


def snr_to_sigma(snr, signal):
    """
    Gives the Gaussian sigma from a given signal-to-noise ratio.

    https://en.wikipedia.org/wiki/Signal-to-noise_ratio

    Parameters
    ----------
    snr : float
        The signal-to-noise ratio, in decibels.
    signal : numpy.ndarray
        The signal.

    Returns
    -------
    float
        The sigma of the zero-centered Gaussian noise that matches the given
        `snr` and `signal`.

    """
    signal_power = np.mean(signal**2)
    return np.sqrt(signal_power / (10.**(snr / 10)))


def get_public_methods(klass):
    """
    Gets all public methods from a class.

    Parameters
    ----------
    klass : class
        The class to use.

    Returns
    -------
    methods : list[str, ...]
        The list of all public methods of the input class.

    """
    methods = []
    for (method_name, method) in inspect.getmembers(klass):
        if inspect.isfunction(method) and not method_name.startswith('_'):
            methods.append(method_name)
    return methods


class DummyModule:
    """A dummy object to serve as a fake module."""

    @staticmethod
    def func(*args, data=None, x_data=None, **kwargs):
        """Dummy function."""
        raise NotImplementedError('need to set func')


def check_param_keys(expected_keys, output_keys):
    """
    Ensures the output keys within the parameter dictionary matched the expected keys.

    Parameters
    ----------
    expected_keys : Iterable[str, ...]
        An iterable of the expected keys within the parameter dictionary.
    output_keys : Iterable[str, ...]
        An iterable of the actual keys within the parameter dictionary.

    Raises
    ------
    AssertionError
        Raised if `expected_keys` and `output_keys` are not the same.

    """
    expected = set(expected_keys)
    output = set(output_keys)

    missed_keys = expected.difference(output)
    if missed_keys:
        raise AssertionError(f'key(s) missing from param dictionary: {missed_keys}')
    unchecked_keys = output.difference(expected)
    if unchecked_keys:
        raise AssertionError(f'unchecked key(s) in param dictionary output: {unchecked_keys}')


class BaseTester:
    """
    A base class for testing all algorithms.

    Ensure the functional and class-based algorithms are the same and that both do not
    modify the inputs. After that, only the class-based call is used to potentially save
    time from the setup.

    Attributes
    ----------
    kwargs : dict
        The keyword arguments that will be used as inputs for all default test cases.

    """

    module = DummyModule
    algorithm_base = Baseline
    func_name = 'func'
    checked_keys = None
    required_kwargs = None
    required_repeated_kwargs = None
    two_d = False
    requires_unique_x = False
    supports_mask = False

    @classmethod
    def setup_class(cls):
        """Sets up the class for testing."""
        cls.x, cls.y = get_data(two_d=cls.two_d)
        func = getattr(cls.module, cls.func_name)
        cls.func = lambda self, *args, **kws: func(*args, **kws)
        cls.algorithm = cls.algorithm_base(cls.x, check_finite=False, assume_sorted=True)
        cls.class_func = getattr(cls.algorithm, cls.func_name)
        # kwargs are for fitting the data generated by get_data
        cls.kwargs = cls.required_kwargs if cls.required_kwargs is not None else {}
        # repeated_kwargs are for fitting the data generated by changing_dataset
        cls.repeated_kwargs = (
            cls.required_repeated_kwargs if cls.required_repeated_kwargs is not None else {}
        )
        cls.param_keys = cls.checked_keys if cls.checked_keys is not None else []

    @classmethod
    def teardown_class(cls):
        """
        Resets class attributes after testing.

        Probably not needed, but done anyway to catch changes in how pytest works.

        """
        cls.x = None
        cls.y = None
        cls.func = None
        cls.algorithm = None
        cls.class_func = None
        cls.kwargs = None
        cls.repeated_kwargs = None
        cls.param_keys = None

    def test_ensure_wrapped(self):
        """Ensures the class method was wrapped using _Algorithm._handle_io to control inputs."""
        mod_name = self.module.__name__.split('.')[-1]
        pls_module = mod_name in ('whittaker', 'spline')
        if hasattr(_nd, mod_name) or pls_module:
            nd_module = 'pls' if pls_module else mod_name
            cls_name = '_PLSNDMixin' if pls_module else f'_{mod_name.capitalize()}NDMixin'
            if hasattr(getattr(_nd, nd_module), cls_name):
                nd_mixin = getattr(getattr(_nd, nd_module), cls_name)
                if mod_name == 'spline':
                    method_name = f'_{self.func_name.removeprefix("pspline_")}'
                elif pls_module:
                    method_name = f'_{self.func_name}'
                else:
                    method_name = self.func_name
                if hasattr(nd_mixin, method_name):
                    # method should not be wrapped, only the ND method
                    assert not hasattr(self.class_func, '__wrapped__')
                    assert hasattr(getattr(nd_mixin, method_name), '__wrapped__')
                    return

        assert hasattr(self.class_func, '__wrapped__')

    @pytest.mark.parametrize('use_class', (True, False))
    def test_unchanged_data(self, use_class, **kwargs):
        """Ensures that input data is unchanged by the function."""
        x, y = get_data(two_d=self.two_d)
        x2, y2 = get_data(two_d=self.two_d)
        x.setflags(write=False)
        y.setflags(write=False)

        try:
            if use_class:
                getattr(self.algorithm_base(x_data=x), self.func_name)(
                    data=y, **self.kwargs, **kwargs
                )
            else:
                self.func(data=y, x_data=x, **self.kwargs, **kwargs)
        except ValueError as e:
            # from trying to assign value to read-only array
            if 'assignment destination is read-only' in str(e):
                raise AssertionError('method modified the input x- or y-data.') from e
            else:  # raise on other non-related exceptions
                raise

        assert_array_equal(y2, y, err_msg='the y-data was changed by the algorithm')
        assert_array_equal(x2, x, err_msg='the x-data was changed by the algorithm')

    def test_repeated_fits(self):
        """Ensures the setup is properly reset when using class api."""
        first_output = self.class_func(data=self.y, **self.kwargs)
        second_output = self.class_func(data=self.y, **self.kwargs)

        assert_allclose(first_output[0], second_output[0], 1e-14)

    def test_functional_vs_class_output(self, **assertion_kwargs):
        """
        Ensures the functional and class-based functions perform the same.

        The functional api is tested by reinitializing the fitting object each call since that
        is what internally is done when using the functional interface.
        """
        x, dataset = changing_dataset(dataset_size=10, two_d=self.two_d)

        class_method = getattr(
            self.algorithm_base(x, check_finite=False, assume_sorted=True), self.func_name
        )
        for data in dataset:
            class_output, class_params = class_method(data=data, **self.repeated_kwargs)
            func_output, func_params = getattr(
                self.algorithm_base(x, check_finite=False, assume_sorted=True), self.func_name
            )(data=data, **self.repeated_kwargs)

            assert_allclose(class_output, func_output, **assertion_kwargs)
            # TODO should later add back in the check for equivalence for the values within the
            # two parameter dictionaries
            check_param_keys(class_params.keys(), func_params.keys())

    def test_functional_vs_class_parameters(self):
        """
        Ensures the args and kwargs for functional and class-based functions are the same.

        Also ensures that both api have a `data` argument. The only difference between
        the two signatures should be that the functional api has an `x_data` keyword.

        """
        class_parameters = inspect.signature(self.class_func).parameters
        functional_parameters = inspect.signature(
            getattr(self.module, self.func_name)
        ).parameters

        # should be the same except that functional signature has x_data
        assert len(class_parameters) == len(functional_parameters) - 1
        assert 'data' in class_parameters
        assert 'x_data' in functional_parameters
        # also ensure 'data' is first argument for class api
        assert list(class_parameters.keys())[0] == 'data'
        # ensure key and values for all parameters match for both signatures
        for key in class_parameters:
            assert key in functional_parameters
            class_value = class_parameters[key].default
            functional_value = functional_parameters[key].default
            if isinstance(class_value, float) or isinstance(functional_value, float):
                assert_allclose(
                    class_value, functional_value, rtol=1e-14, atol=1e-14,
                    err_msg=f'Parameter mismatch for key "{key}"'
                )
            else:
                assert class_value == functional_value, f'Parameter mismatch for key "{key}"'

    def test_list_input(self, **assertion_kwargs):
        """Ensures that function works the same for both array and list inputs."""
        output_array = self.class_func(data=self.y, **self.kwargs)
        output_list = self.class_func(data=self.y.tolist(), **self.kwargs)

        assert_allclose(
            output_array[0], output_list[0],
            err_msg='algorithm output is different for arrays vs lists', **assertion_kwargs
        )
        for key in output_array[1]:
            assert key in output_list[1]

    def test_no_x(self, **assertion_kwargs):
        """
        Ensures that function output is the same when no x is input.

        Usually only valid for evenly spaced data, such as used for testing.

        """
        output_with = self.class_func(data=self.y, **self.kwargs)
        output_without = getattr(self.algorithm_base(), self.func_name)(
            data=self.y, **self.kwargs
        )

        assert_allclose(
            output_with[0], output_without[0],
            err_msg='algorithm output is different with no x-values',
            **assertion_kwargs
        )

    def test_output(self, additional_keys=None, optimizer_keys=None, **kwargs):
        """
        Ensures that the output has the desired format.

        Ensures that output has two elements, a numpy array and a param dictionary,
        and that the output baseline is the same shape as the input y-data.

        Parameters
        ----------
        additional_keys : Iterable(str, ...), optional
            Additional keys to check for in the output parameter dictionary. Default is None.
        optimizer_keys : Iterable(str, ...), optional
            Keys to check within the 'method_params' key for optimizer algorithms.
        **kwargs
            Additional keyword arguments to pass to the function.

        """
        output = self.class_func(data=self.y, **self.kwargs, **kwargs)

        assert len(output) == 2, 'algorithm output should have two items'
        assert isinstance(output[0], np.ndarray), 'output[0] should be a numpy ndarray'
        assert isinstance(output[1], dict), 'output[1] should be a dictionary'
        assert self.y.shape == output[0].shape, 'output[0] must have same shape as y-data'

        if additional_keys is not None:
            total_keys = list(self.param_keys) + list(additional_keys)
        else:
            total_keys = self.param_keys

        # ensure input keys are correct before checking output
        total_key_set = set(total_keys)
        assert len(total_key_set) == len(total_keys), 'repeated keys within param_keys'

        check_param_keys(total_key_set, output[1].keys())

        if optimizer_keys is not None:
            check_param_keys(optimizer_keys, output[1]['method_params'].keys())

    def test_x_ordering(self, assertion_kwargs=None, **kwargs):
        """Ensures arrays are correctly sorted within the function."""
        reverse_fitter = self.algorithm_base(self.x[::-1], assume_sorted=False)

        regular_inputs_result = self.class_func(data=self.y, **self.kwargs, **kwargs)[0]
        reverse_inputs_result = getattr(reverse_fitter, self.func_name)(
            data=self.reverse_array(self.y), **self.kwargs, **kwargs
        )[0]

        if assertion_kwargs is None:
            assertion_kwargs = {}
        if 'rtol' not in assertion_kwargs:
            assertion_kwargs['rtol'] = 1e-10

        assert_allclose(
            regular_inputs_result, self.reverse_array(reverse_inputs_result), **assertion_kwargs
        )

    def reverse_array(self, array):
        """Reverses the input along the last dimension."""
        return np.asarray(array)[..., ::-1]

    @pytest.mark.threaded_test
    def test_threading(self, **kwargs):
        """
        Ensures the method produces the same output when using the same object within threading.

        While thread-safety cannot be guaranteed if the non-data arguments change between each
        call, ensuring thread-safety with all non-data arguments the same is about as good as can
        be done, and is a much more likely use-case.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments to pass to the function.

        """
        x, dataset = changing_dataset(two_d=self.two_d)

        fitter = self.algorithm_base(x, check_finite=False, assume_sorted=True)
        fitter_func = getattr(fitter, self.func_name)
        output_serial = np.empty_like(dataset)
        serial_params = []
        for i, data in enumerate(dataset):
            output_serial[i], method_params = fitter_func(data, **self.repeated_kwargs, **kwargs)
            serial_params.append(method_params)

        # create a new fitter to reinitialize for the threaded calculations
        fitter = self.algorithm_base(x, check_finite=False, assume_sorted=True)
        fitter_func = partial(getattr(fitter, self.func_name), **self.repeated_kwargs, **kwargs)
        output_threaded = np.empty_like(dataset)
        threaded_params = []
        try:
            with ThreadPoolExecutor() as pool:
                for i, (baseline, param) in enumerate(pool.map(fitter_func, dataset)):
                    output_threaded[i] = baseline
                    threaded_params.append(param)
        except np.linalg.LinAlgError as exc:
            # LinAlgError was raised by Whittaker methods when penalty matrix was overridden
            # between threads
            raise AssertionError('threading produced numerical errors') from exc
        else:
            assert_allclose(
                output_threaded, output_serial, rtol=1e-12, atol=1e-12,
                err_msg='Threaded results not equal to serial results'
            )
            for i, param_dict in enumerate(serial_params):
                # TODO should later compare parameter values as well
                check_param_keys(param_dict.keys(), threaded_params[i].keys())

    def test_non_unique_x(self):
        """
        Ensures that methods that require unique x values raise an exception.

        Those that do not require unique x-values should not raise errors and return
        finite values.

        """
        x, y = get_data(num_points=1000, two_d=self.two_d)
        x[7:320] = x[6]
        x[700:900] = x[699]
        fitter = self.algorithm_base(x, check_finite=False, assume_sorted=True)
        if self.requires_unique_x:
            with pytest.raises(ValueError):
                output, params = getattr(fitter, self.func_name)(y, **self.kwargs)
        else:
            # ensure division by 0 raises an exception
            with np.errstate(divide='raise', invalid='raise'):
                output, params = getattr(fitter, self.func_name)(y, **self.kwargs)
            assert np.isfinite(output).all()

    @pytest.mark.parametrize('use_nan', (True, False))
    def test_masking(self, use_nan, **kwargs):
        """Ensures fitting with a mask produces better results than without the mask.

        Tests both NaN and non-NaN fills to ensure values are handled correctly.

        """
        # for the current x,y test values, the below indices are a mixture of peak and non-peak
        # regions; leave endpoints without problem regions for methods that need padding
        bad_indices = np.random.default_rng(1).choice(
            np.arange(20, len(self.x) - 20, dtype=np.intp), 30, replace=False
        )
        mask = np.zeros(len(self.x), dtype=bool)
        mask[bad_indices] = True
        y_bad = self.y.copy()
        # make the problematic region negative so that it would otherwise have strong
        # effects for most methods since they're designed to work with positive outliers (peaks)
        if use_nan:
            y_bad[..., mask] = np.nan
        else:
            y_bad[..., mask] -= 500

        fitter = self.algorithm_base(self.x, mask=mask)
        method = getattr(fitter, self.func_name)
        if not self.supports_mask:
            with pytest.warns(
                utils.MaskInterpolationWarning, match='masking is not supported for this method'
            ):
                method(y_bad, **self.kwargs, **kwargs)
            # the rest of the test is about correctness of the fit compared to a non-masked
            # fit, so just exit early for those that don't support masking
            return

        masked_fit, _ = method(y_bad, **self.kwargs, **kwargs)

        fitter.mask = None
        normal_fit, _ = method(self.y, **self.kwargs, **kwargs)

        rtol = 5e-4
        atol = 8e-1 if self.func_name in ('aspls', 'irsqr') else 1e-3
        assert_allclose(masked_fit, normal_fit, rtol=rtol, atol=atol)
        if not use_nan:
            nonmasked_fit, _ = method(y_bad, **self.kwargs, **kwargs)

            # sanity check that fitting the bad data without a mask should produce severally
            # incorrect results; some methods are also fairly robust when containing
            # only a few negative outliers
            atol_2 = 1e-2 if self.func_name in ('quant_reg', 'adaptive_minmax') else 5
            nonmasked_close = np.allclose(nonmasked_fit, normal_fit, rtol=rtol, atol=atol_2)
            if nonmasked_close:
                abs_err = abs(nonmasked_fit - normal_fit)
                with np.errstate(invalid='ignore', divide='ignore'):
                    rel_err = abs_err / abs(normal_fit)
                max_rel_err = rel_err[np.isfinite(rel_err)].max()
                max_abs_err = abs_err.max()
                raise AssertionError((
                    f'data does not cause incorrect fit; max atol: {max_abs_err}'
                    f' & max rtol: {max_rel_err}'
                ))

    def test_masking_fit_all(self, **kwargs):
        """Ensures a mask with all False values is the same as no mask."""
        mask = np.zeros((self.x.size, ), dtype=bool)

        fitter = self.algorithm_base(self.x, mask=mask)
        method = getattr(fitter, self.func_name)

        if self.supports_mask:
            context = nullcontext()
        else:
            context = pytest.warns(
                utils.MaskInterpolationWarning, match='masking is not supported for this method'
            )

        with context:
            masked_fit, _ = method(self.y, **self.kwargs, **kwargs)
        fitter.mask = None
        normal_fit, _ = method(self.y, **self.kwargs, **kwargs)

        # TODO the higher rtol for derpsalsa is a temporary shim since the masked convolution
        # does not do padding; will change once it's decided how to handle
        rtol = 2e-6 if 'derpsalsa' in self.func_name else 5e-13
        assert_allclose(masked_fit, normal_fit, rtol=rtol, atol=1e-14)


class BasePolyTester(BaseTester):
    """
    A base class for testing polynomial algorithms.

    Checks that the polynomial coefficients are correctly returned and that they correspond
    to the polynomial used to create the baseline.

    """

    @pytest.mark.parametrize('return_coef', (True, False))
    def test_output(self, return_coef):
        """Ensures the polynomial coefficients are output if `return_coef` is True."""
        if return_coef:
            additional_keys = ['coef']
        else:
            additional_keys = None
        super().test_output(additional_keys=additional_keys, return_coef=return_coef)

    def test_output_coefs(self):
        """Ensures the output coefficients can correctly reproduce the baseline."""
        baseline, params = self.class_func(data=self.y, **self.kwargs, return_coef=True)

        assert 'coef' in params

        recreated_poly = np.polynomial.Polynomial(params['coef'])(self.x)
        assert_allclose(baseline, recreated_poly)


class InputWeightsMixin:
    """A mixin for BaseTester and BaseTester2D for ensuring input weights are correctly sorted."""

    weight_keys = ('weights',)

    def test_input_weights(self, assertion_kwargs=None, **kwargs):
        """Ensures input weights are correctly sorted within the function."""
        weights = np.random.default_rng(0).normal(0.8, 0.05, self.y.size)
        weights = np.clip(weights, 0, 1).astype(float, copy=False)

        if hasattr(self, 'two_d'):  # BaseTester
            reverse_fitter = self.algorithm_base(self.x[::-1], assume_sorted=False)
        else:  # BaseTester2D
            reverse_fitter = self.algorithm_base(self.x[::-1], self.z[::-1], assume_sorted=False)
            weights = weights.reshape(self.y.shape)

        regular_output, regular_output_params = self.class_func(
            data=self.y, weights=weights, **self.kwargs, **kwargs
        )
        reverse_output, reverse_output_params = getattr(reverse_fitter, self.func_name)(
            data=self.reverse_array(self.y), weights=self.reverse_array(weights),
            **self.kwargs, **kwargs
        )

        if assertion_kwargs is None:
            assertion_kwargs = {}
        if 'rtol' not in assertion_kwargs:
            assertion_kwargs['rtol'] = 1e-10
        if 'atol' not in assertion_kwargs:
            assertion_kwargs['atol'] = 1e-14

        for key in self.weight_keys:
            assert key in regular_output_params
            assert key in reverse_output_params

            assert_allclose(
                regular_output_params[key], self.reverse_array(reverse_output_params[key]),
                **assertion_kwargs
            )
        assert_allclose(
            regular_output, self.reverse_array(reverse_output), **assertion_kwargs
        )


class BaseTester2D:
    """
    A base class for testing all 2D algorithms.

    Attributes
    ----------
    kwargs : dict
        The keyword arguments that will be used as inputs for all default test cases.

    """

    module = DummyModule
    algorithm_base = Baseline2D
    func_name = 'func'
    checked_keys = None
    required_kwargs = None
    required_repeated_kwargs = None
    three_d = False
    requires_unique_xz = False
    supports_mask = False

    @classmethod
    def setup_class(cls):
        """Sets up the class for testing."""
        cls.x, cls.z, cls.y = get_data2d(three_d=cls.three_d)
        cls.algorithm = cls.algorithm_base(cls.x, cls.z, check_finite=False, assume_sorted=True)
        cls.class_func = getattr(cls.algorithm, cls.func_name)
        # kwargs are for fitting the data generated by get_data
        cls.kwargs = cls.required_kwargs if cls.required_kwargs is not None else {}
        # repeated_kwargs are for fitting the data generated by changing_dataset
        cls.repeated_kwargs = (
            cls.required_repeated_kwargs if cls.required_repeated_kwargs is not None else {}
        )
        cls.param_keys = cls.checked_keys if cls.checked_keys is not None else []

    @classmethod
    def teardown_class(cls):
        """
        Resets class attributes after testing.

        Probably not needed, but done anyway to catch changes in how pytest works.

        """
        cls.x = None
        cls.z = None
        cls.y = None
        cls.algorithm = None
        cls.class_func = None
        cls.kwargs = None
        cls.repeated_kwargs = None
        cls.param_keys = None

    def test_ensure_wrapped(self):
        """Ensures the class method was wrapped using _Algorithm2D._handle_io to control inputs."""
        mod_name = self.module.__name__.split('.')[-1]
        pls_module = mod_name in ('whittaker', 'spline')
        if hasattr(_nd, mod_name) or pls_module:
            nd_module = 'pls' if pls_module else mod_name
            cls_name_nd = '_PLSNDMixin' if pls_module else f'_{mod_name.capitalize()}NDMixin'
            if hasattr(getattr(_nd, nd_module), cls_name_nd):
                nd_mixin = getattr(getattr(_nd, nd_module), cls_name_nd)
                if mod_name == 'spline':
                    method_name = f'_{self.func_name.removeprefix("pspline_")}'
                elif pls_module:
                    method_name = f'_{self.func_name}'
                else:
                    method_name = self.func_name
                if hasattr(nd_mixin, method_name):
                    assert hasattr(getattr(nd_mixin, method_name), '__wrapped__')
                    # some 2D methods are directly inherited without subclassing
                    cls_name_2d = f'_{mod_name.capitalize()}'
                    class_2d = getattr(self.module, cls_name_2d)
                    if (
                        hasattr(class_2d, method_name)
                        and inspect.getmodule(getattr(class_2d, method_name)) is self.module
                    ):
                        # method should not be wrapped, only the ND method
                        assert not hasattr(self.class_func, '__wrapped__')
                    return

        assert hasattr(self.class_func, '__wrapped__')

    @pytest.mark.parametrize('new_instance', (True, False))
    def test_unchanged_data(self, new_instance, **kwargs):
        """Ensures that input data is unchanged by the function."""
        x, z, y = get_data2d(three_d=self.three_d)
        x2, z2, y2 = get_data2d(three_d=self.three_d)
        y.setflags(write=False)
        try:
            if new_instance:
                x.setflags(write=False)
                z.setflags(write=False)
                getattr(self.algorithm_base(x_data=x, z_data=z), self.func_name)(
                    data=y, **self.kwargs, **kwargs
                )
                compared_x = x
                compared_z = z
            else:
                self.x.setflags(write=False)
                self.z.setflags(write=False)
                self.class_func(data=y, **self.kwargs, **kwargs)
                compared_x = self.x
                compared_z = self.z
        except ValueError as e:
            # from trying to assign value to read-only array
            if 'assignment destination is read-only' in str(e):
                raise AssertionError('method modified the input x-, z-, or y-data.') from e
            else:  # raise on other non-related exceptions
                raise
        finally:
            if not new_instance:
                self.x.setflags(write=True)
                self.z.setflags(write=True)

        assert_array_equal(y2, y, err_msg='the y-data was changed by the algorithm')
        assert_array_equal(x2, compared_x, err_msg='the x-data was changed by the algorithm')
        assert_array_equal(z2, compared_z, err_msg='the z-data was changed by the algorithm')

    def test_repeated_fits(self):
        """Ensures the setup is properly reset when using class api."""
        first_output = self.class_func(data=self.y, **self.kwargs)
        second_output = self.class_func(data=self.y, **self.kwargs)

        assert_allclose(first_output[0], second_output[0], 1e-14)

    def test_list_input(self, **assertion_kwargs):
        """Ensures that function works the same for both array and list inputs."""
        output_array = self.class_func(data=self.y, **self.kwargs)
        output_list = self.class_func(data=self.y.tolist(), **self.kwargs)

        assert_allclose(
            output_array[0], output_list[0],
            err_msg='algorithm output is different for arrays vs lists', **assertion_kwargs
        )
        for key in output_array[1]:
            assert key in output_list[1]

    @pytest.mark.parametrize('has_x', (True, False))
    @pytest.mark.parametrize('has_z', (True, False))
    def test_no_xz(self, has_x, has_z, **assertion_kwargs):
        """
        Ensures that function output is the same when no x and/or z is input.

        Usually only valid for evenly spaced data, such as used for testing.

        """
        if has_x and has_z:
            return  # the one test case that would not produce any difference so skip to save time
        output_with = self.class_func(data=self.y, **self.kwargs)

        input_x = self.x if has_x else None
        input_z = self.z if has_z else None
        output_without = getattr(
            self.algorithm_base(x_data=input_x, z_data=input_z), self.func_name
        )(data=self.y, **self.kwargs)

        assert_allclose(
            output_with[0], output_without[0],
            err_msg='algorithm output is different with no x-values and/or z-values',
            **assertion_kwargs
        )

    def test_output(self, additional_keys=None, optimizer_keys=None, **kwargs):
        """
        Ensures that the output has the desired format.

        Ensures that output has two elements, a numpy array and a param dictionary,
        and that the output baseline is the same shape as the input y-data.

        Parameters
        ----------
        additional_keys : Iterable(str, ...), optional
            Additional keys to check for in the output parameter dictionary. Default is None.
        optimizer_keys : Iterable(str, ...), optional
            Keys to check within the 'method_params' key for optimizer algorithms.
        **kwargs
            Additional keyword arguments to pass to the function.

        """
        output = self.class_func(data=self.y, **self.kwargs, **kwargs)

        assert len(output) == 2, 'algorithm output should have two items'
        assert isinstance(output[0], np.ndarray), 'output[0] should be a numpy ndarray'
        assert isinstance(output[1], dict), 'output[1] should be a dictionary'
        assert self.y.shape == output[0].shape, 'output[0] must have same shape as y-data'

        if additional_keys is not None:
            total_keys = list(self.param_keys) + list(additional_keys)
        else:
            total_keys = self.param_keys

        # ensure input keys are correct before checking output
        total_key_set = set(total_keys)
        assert len(total_key_set) == len(total_keys), 'repeated keys within param_keys'

        check_param_keys(total_key_set, output[1].keys())

        if optimizer_keys is not None:
            check_param_keys(optimizer_keys, output[1]['method_params'].keys())

    def test_xz_ordering(self, assertion_kwargs=None, **kwargs):
        """Ensures arrays are correctly sorted within the function."""
        reverse_fitter = self.algorithm_base(self.x[::-1], self.z[::-1], assume_sorted=False)

        regular_inputs_result = self.class_func(data=self.y, **self.kwargs, **kwargs)[0]
        reverse_inputs_result = getattr(reverse_fitter, self.func_name)(
            data=self.reverse_array(self.y), **self.kwargs, **kwargs
        )[0]

        if assertion_kwargs is None:
            assertion_kwargs = {}
        if 'rtol' not in assertion_kwargs:
            assertion_kwargs['rtol'] = 1e-10

        assert_allclose(
            regular_inputs_result, self.reverse_array(reverse_inputs_result), **assertion_kwargs
        )

    def reverse_array(self, array):
        """Reverses the input along the last two dimensions."""
        return np.asarray(array)[..., ::-1, ::-1]

    @pytest.mark.threaded_test
    def test_threading(self, **kwargs):
        """
        Ensures the method produces the same output when using the same object within threading.

        While thread-safety cannot be guaranteed if the non-data arguments change between each
        call, ensuring thread-safety with all non-data arguments the same is about as good as can
        be done, and is a much more likely use-case.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments to pass to the function.

        """
        # if dataset size is too small, won't catch some threading issues; however, using
        # dataset_size=50 catches the slowest performers of a family of algorithms (eg. those
        # that use Whittaker smoothing), which allows fixing the underlying problem without
        # causing the entire test suite to take a very long time to run
        x, z, dataset = changing_dataset2d((40, 33), dataset_size=50, three_d=self.three_d)

        fitter = self.algorithm_base(x, z, check_finite=False, assume_sorted=True)
        fitter_func = getattr(fitter, self.func_name)
        output_serial = np.empty_like(dataset)
        serial_params = []
        for i, data in enumerate(dataset):
            output_serial[i], method_params = fitter_func(data, **self.repeated_kwargs, **kwargs)
            serial_params.append(method_params)

        # create a new fitter to reinitialize for the threaded calculations
        fitter = self.algorithm_base(x, z, check_finite=False, assume_sorted=True)
        fitter_func = partial(getattr(fitter, self.func_name), **self.repeated_kwargs, **kwargs)
        output_threaded = np.empty_like(dataset)
        threaded_params = []
        try:
            with ThreadPoolExecutor() as pool:
                for i, (baseline, param) in enumerate(pool.map(fitter_func, dataset)):
                    output_threaded[i] = baseline
                    threaded_params.append(param)
        except np.linalg.LinAlgError as exc:
            # LinAlgError was raised by Whittaker methods when penalty matrix was overridden
            # between threads
            raise AssertionError('threading produced numerical errors') from exc
        else:
            assert_allclose(
                output_threaded, output_serial, rtol=1e-12, atol=1e-12,
                err_msg='Threaded results not equal to serial results'
            )
            for i, param_dict in enumerate(serial_params):
                # TODO should later compare parameter values as well
                check_param_keys(param_dict.keys(), threaded_params[i].keys())

    @pytest.mark.parametrize('non_unique_xz', ((True, False), (False, True), (True, True)))
    def test_non_unique_xz(self, non_unique_xz):
        """
        Ensures that methods that require unique x and z values raise an exception.

        Those that do not require unique values should not raise errors and return
        finite values.

        """
        x, z, y = get_data2d(num_points=(30, 41), three_d=self.three_d)
        non_unique_x, non_unique_z = non_unique_xz
        if non_unique_x:
            x[3:14] = x[2]
            x[20:28] = x[19]
        if non_unique_z:
            z[4:23] = z[3]
            z[30:35] = z[29]
        fitter = self.algorithm_base(x, z, check_finite=False, assume_sorted=True)
        if self.requires_unique_xz:
            with pytest.raises(ValueError):
                output, params = getattr(fitter, self.func_name)(y, **self.kwargs)
        else:
            # ensure division by 0 raises an exception
            with np.errstate(divide='raise', invalid='raise'):
                output, params = getattr(fitter, self.func_name)(y, **self.kwargs)
            assert np.isfinite(output).all()

    @pytest.mark.parametrize('use_nan', (True, False))
    def test_masking(self, use_nan, **kwargs):
        """Ensures fitting with a mask produces better results than without the mask.

        Tests both NaN and non-NaN fills to ensure values are handled correctly.

        """
        # for the current x,z,y test values, the below indices are a mixture of peak and non-peak
        # regions; leave endpoints without problem regions for methods that need padding
        x_ind = np.arange(5, self.x.size - 5)
        z_ind = np.arange(5, self.z.size - 5)
        possible_indices = np.array(
            np.meshgrid(x_ind, z_ind, indexing='ij'), dtype=np.intp
        ).reshape(2, -1)
        bad_indices = np.random.default_rng(1).choice(possible_indices, 70, replace=False, axis=1)
        mask = np.zeros((self.x.size, self.z.size), dtype=bool)
        mask[bad_indices[0], bad_indices[1]] = True
        y_bad = self.y.copy()
        # make the problematic region negative so that it would otherwise have strong
        # effects for most methods since they're designed to work with positive outliers (peaks)
        if use_nan:
            y_bad[..., mask] = np.nan
        else:
            y_bad[..., mask] -= 500
        fitter = self.algorithm_base(self.x, self.z, mask=mask)
        method = getattr(fitter, self.func_name)
        if not self.supports_mask:
            with pytest.warns(
                utils.MaskInterpolationWarning, match='masking is not supported for this method'
            ):
                method(y_bad)
            return

        masked_fit, _ = method(y_bad, **self.kwargs, **kwargs)

        fitter.mask = None
        normal_fit, _ = method(self.y, **self.kwargs, **kwargs)

        rtol = 5e-4
        atol = 1e-2 if self.func_name in ('quant_reg', 'irsqr') else 1e-3
        assert_allclose(masked_fit, normal_fit, rtol=rtol, atol=atol)
        if not use_nan:
            nonmasked_fit, _ = method(y_bad, **self.kwargs, **kwargs)

            # sanity check that fitting the bad data without a mask should produce severally
            # incorrect results
            atol_2 = 5
            nonmasked_close = np.allclose(nonmasked_fit, normal_fit, rtol=rtol, atol=atol_2)
            if nonmasked_close:
                abs_err = abs(nonmasked_fit - normal_fit)
                with np.errstate(invalid='ignore', divide='ignore'):
                    rel_err = abs_err / abs(normal_fit)
                max_rel_err = rel_err[np.isfinite(rel_err)].max()
                max_abs_err = abs_err.max()
                raise AssertionError((
                    f'data does not cause incorrect fit; max atol: {max_abs_err}'
                    f' & max rtol: {max_rel_err}'
                ))

    def test_masking_fit_all(self, **kwargs):
        """Ensures a mask with all False values is the same as no mask."""
        mask = np.zeros((self.x.size, self.z.size), dtype=bool)

        fitter = self.algorithm_base(self.x, self.z, mask=mask)
        method = getattr(fitter, self.func_name)

        if self.supports_mask:
            context = nullcontext()
        else:
            context = pytest.warns(
                utils.MaskInterpolationWarning, match='masking is not supported for this method'
            )

        with context:
            masked_fit, _ = method(self.y, **self.kwargs, **kwargs)
        fitter.mask = None
        normal_fit, _ = method(self.y, **self.kwargs, **kwargs)

        assert_allclose(masked_fit, normal_fit, rtol=5e-13, atol=1e-14)


class BasePolyTester2D(BaseTester2D):
    """
    A base class for testing 2D polynomial algorithms.

    Checks that the polynomial coefficients are correctly returned and that they correspond
    to the polynomial used to create the baseline.

    """

    @pytest.mark.parametrize('return_coef', (True, False))
    def test_output(self, return_coef):
        """Ensures the polynomial coefficients are output if `return_coef` is True."""
        if return_coef:
            additional_keys = ['coef']
        else:
            additional_keys = None
        super().test_output(additional_keys=additional_keys, return_coef=return_coef)

    @pytest.mark.parametrize('poly_order', (1, 2, [2, 3]))
    @pytest.mark.parametrize('max_cross', [None, 1])
    def test_output_coefs(self, poly_order, max_cross):
        """
        Ensures the output coefficients can correctly reproduce the baseline.

        Checks both the manual way using the Vandermonde and directly using numpy's polyval2d.
        """
        # don't reuse the same _Algorithm2D object since changing the polynomial order
        # and max_cross are unsafe under threaded testing with pytest-run-parallel
        fitter = self.algorithm_base(self.x, self.z, check_finite=False, assume_sorted=True)
        baseline, params = getattr(fitter, self.func_name)(
            data=self.y, poly_order=poly_order, max_cross=max_cross, **self.kwargs, return_coef=True
        )

        assert 'coef' in params

        if isinstance(poly_order, int):
            x_order = poly_order
            z_order = poly_order
        else:
            x_order, z_order = poly_order

        X, Z = np.meshgrid(self.x, self.z, indexing='ij')
        vander = np.polynomial.polynomial.polyvander2d(
            X, Z, (x_order, z_order)
        ).reshape((-1, (x_order + 1) * (z_order + 1)))

        assert params['coef'].shape == ((x_order + 1), (z_order + 1))
        recreated_poly = (vander @ params['coef'].flatten()).reshape(self.y.shape)
        assert_allclose(recreated_poly, baseline, rtol=1e-10, atol=1e-12)

        numpy_poly = np.polynomial.polynomial.polyval2d(X, Z, params['coef'])
        assert_allclose(numpy_poly, baseline, rtol=1e-10, atol=1e-12)


class ConvergenceMixin:
    """A mixin for ensuring iterative methods report their convergence."""

    def test_convergence_pass(self):
        """Ensures method reports successful convergence."""
        class_parameters = inspect.signature(self.class_func).parameters
        kwargs = {'tol': np.inf}
        for additional_term in range(2, 5):
            key = f'tol_{additional_term}'
            if key in class_parameters:
                kwargs[key] = np.inf

        _, params = self.class_func(self.y, **kwargs)
        assert params['success']

    def test_convergence_fail(self):
        """Ensures method reports lack of convergence."""
        class_parameters = inspect.signature(self.class_func).parameters
        kwargs = {'tol': -1, 'max_iter': 3}
        for additional_term in range(2, 5):
            tol_key = f'tol_{additional_term}'
            iter_key = f'max_iter_{additional_term}'
            if tol_key in class_parameters:
                kwargs[tol_key] = -1
            if iter_key in class_parameters:
                kwargs[iter_key] = 3

        _, params = self.class_func(self.y, **kwargs)
        assert not params['success']


class RecreationMixin:
    """A mixin for BaseTester and BaseTester2D for recreating output from input weights."""

    def test_recreation(self):
        """
        Ensures inputting weights can recreate the same baseline.

        Optimizers such as `collab_pls` require this functionality, so ensure
        it works.

        Note that if `max_iter` is set such that the function does not converge,
        then this will fail; that behavior is fine since exiting before convergence
        should not be a typical usage.
        """
        first_baseline, params = self.class_func(self.y, **self.kwargs)

        kwargs = {'weights': params['weights'], **self.kwargs}
        class_parameters = inspect.signature(self.class_func).parameters
        if 'tol' in class_parameters:
            kwargs['tol'] = np.inf
        if 'tol_2' in class_parameters:
            kwargs['tol_2'] = np.inf
        if self.func_name in ('aspls', 'pspline_aspls'):
            kwargs['alpha'] = params['alpha']
        second_baseline, params_2 = self.class_func(self.y, **kwargs)

        if 'tol_history' in params_2:
            if params_2['tol_history'].ndim == 1:
                assert len(params_2['tol_history']) == 1
            else:
                assert params_2['tol_history'].shape == (2, 1)
                assert params_2['tol_history'].size == 2
        assert_allclose(second_baseline, first_baseline, rtol=1e-12, atol=1e-12)


class WeightMaskingMixin:
    """A mixin for BaseTester and BaseTester2D to ensure weighted masking works when expected.

    Some methods should theoretically allow masking by simply inputting the mask as weights,
    so this mixin is for ensuring that behavior.

    """

    def test_weight_masking(self, **kwargs):
        """Ensures weights can be correctly used as a mask, when expected."""
        if hasattr(self, 'two_d'):  # BaseTester
            bad_region = (self.x > 30) & (self.x < 40)
        else:  # BaseTester2D
            X, Z = np.meshgrid(self.x, self.z, indexing='ij')
            bad_region = (Z > 40) & (Z < 50) & (X > 30) & (X < 40)

        y_bad = self.y.copy()
        # make the problematic region negative so that it would otherwise have strong
        # effects on the fit
        y_bad[bad_region] = self.y[bad_region] - 50
        weights = ~bad_region

        # input weights in both cases so that the fits should theoretically be the same
        normal_fit, _ = self.class_func(self.y, weights=weights, **self.kwargs, **kwargs)
        masked_fit, _ = self.class_func(y_bad, weights=weights, **self.kwargs, **kwargs)

        assert_allclose(masked_fit, normal_fit, rtol=1e-10, atol=1e-4)


class ResultMixin:
    """Mixin for checking result object for various methods."""

    result_obj_cls = None

    def test_result_obj_type(self):
        """Ensures the `result` item in the output params is a the correct result object."""
        _, params = self.class_func(self.y, **self.kwargs)
        # don't use isinstance since don't want to allow subclasses
        assert type(params['result']) is self.result_obj_cls


class WhittakerResultMixin(ResultMixin):
    """Mixin for checking result object for methods that perform 1D Whittaker smoothing."""

    result_obj_cls = results.WhittakerResult

    def test_result_obj_fit(self):
        """Ensures the lhs and rhs of the result object correctly recreate the fit.

        The hat/projection matrix of the result object should be defined such that
        doing ``solve(lhs, rhs @ y)`` should be the exact same as the calculated baseline.

        """
        baseline, params = self.class_func(self.y, **self.kwargs)
        result_obj = params['result']

        result_fit = result_obj._penalized_object.direct_solve(
            result_obj._lhs, result_obj._rhs @ self.y
        )
        assert_allclose(result_fit, baseline, rtol=1e-13, atol=1e-14)


class WhittakerResult2DMixin(WhittakerResultMixin):
    """Mixin for checking result object for methods that perform 2D Whittaker smoothing."""

    result_obj_cls = results.WhittakerResult2D

    def test_result_obj_fit(self):
        """Ensures the lhs and rhs of the result object correctly recreate the fit.

        The hat/projection matrix of the result object should be defined such that
        doing ``solve(lhs, rhs @ y)`` should be the exact same as the calculated baseline.

        """
        kwargs = {k: v for k, v in self.kwargs.items() if k != 'num_eigens'}
        # when using eigendecomposition, the system is set up like splines such that
        # the hat is defined with lhs=(B.T @ W @ B + P) and rhs=(B.T @ W @ B), so cannot
        # recreate the fit with solve(lhs, rhs @ y)
        if 'num_eigens' in inspect.signature(self.class_func).parameters:
            kwargs['num_eigens'] = None

        baseline, params = self.class_func(self.y, **kwargs)
        result_obj = params['result']

        result_fit = result_obj._penalized_object.direct_solve(
            result_obj._lhs, result_obj._rhs @ self.y.ravel()
        ).reshape(self.y.shape)
        # asls and iasls require higher rtol compared to ~1e-10 for all others; not sure why...
        assert_allclose(result_fit, baseline, rtol=1e-7, atol=1e-10)


class PSplineResultMixin(ResultMixin):
    """Mixin for checking result object for methods that perform 1D penalized spline smoothing."""

    result_obj_cls = results.PSplineResult

    def test_tck_recreation(self):
        """Ensures the output knots, coefficients, and degree can recreate the fit."""
        baseline, params = self.class_func(self.y, **self.kwargs)
        spline_recreation = interpolate.BSpline(*params['result'].tck, extrapolate=False)(self.x)

        assert_allclose(spline_recreation, baseline, rtol=1e-10, atol=1e-10)


class PSplineResult2DMixin(ResultMixin):
    """Mixin for checking result object for methods that perform 2D penalized spline smoothing."""

    result_obj_cls = results.PSplineResult2D

    @pytest.mark.skipif(
        not hasattr(interpolate, 'NdBSpline'),
        reason='scipy.interpolate.NdBSpline is only available for SciPy version 1.12 or later'
    )
    def test_tck_recreation(self):
        """Ensures the output knots, coefficients, and degree can recreate the fit."""
        baseline, params = self.class_func(self.y, **self.kwargs)
        spline_recreation = interpolate.NdBSpline(
            *params['result'].tck, extrapolate=False
        )(np.array(np.meshgrid(self.x, self.z)).T)

        assert_allclose(spline_recreation, baseline, rtol=1e-10, atol=1e-10)
