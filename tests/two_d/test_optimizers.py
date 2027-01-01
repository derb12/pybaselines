# -*- coding: utf-8 -*-
"""Tests for pybaselines.optimizers.

@author: Donald Erb
Created on January 14, 2024

"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from pybaselines import utils, Baseline, Baseline2D
from pybaselines.two_d import optimizers, polynomial

from ..base_tests import BaseTester2D, InputWeightsMixin, ensure_deprecation


class CustomBaseline2D(Baseline2D):
    """Custom class for testing that optimizers work for Baseline2D subclasses."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._called = False

    def custom_pls_func(self, data, lam=1, diff_order=2, weights=None, **kwargs):
        """
        Method to emulated weighted penalized least squares methods.

        Should work with the following optimizers:

            * collab_pls
            * optimize_extended_range
            * custom_bc
            * optimize_pls
            * individual_axes

        """
        self._called = True
        assert isinstance(data, np.ndarray)

        # define a result object with an 'edf' method to work with optimize_pls with GCV
        class Res:
            def edf(self, n_samples=0):
                return 5

        return np.ones_like(data), {'weights': np.ones_like(data), 'result': Res()}

    def custom_poly_func(self, data, poly_order=1, weights=None, *args, **kwargs):
        """
        Method to emulated weighted polynomial methods.

        Should work with the following optimizers:

            * collab_pls
            * optimize_extended_range
            * adaptive_minmax
            * custom_bc
            * individual_axes

        """
        self._called = True
        assert isinstance(data, np.ndarray)
        return np.ones_like(data), {'weights': np.ones_like(data)}



class OptimizerInputWeightsMixin(InputWeightsMixin):
    """Passes weights within the `method_kwargs` dictionary."""

    def test_input_weights(self, assertion_kwargs=None, **kwargs):
        """Ensures arrays are correctly sorted within the function."""
        weights = np.random.default_rng(0).normal(0.8, 0.05, self.y.shape[-2:])
        weights = np.clip(weights, 0, 1, dtype=float)

        reverse_fitter = self.algorithm_base(self.x[::-1], self.z[::-1], assume_sorted=False)

        regular_output, regular_output_params = self.class_func(
            data=self.y, method_kwargs={'weights': weights}, **self.kwargs, **kwargs
        )
        reverse_output, reverse_output_params = getattr(reverse_fitter, self.func_name)(
            data=self.reverse_array(self.y), method_kwargs={'weights': self.reverse_array(weights)},
            **self.kwargs, **kwargs
        )

        if assertion_kwargs is None:
            assertion_kwargs = {}
        if 'rtol' not in assertion_kwargs:
            assertion_kwargs['rtol'] = 1e-10
        if 'atol' not in assertion_kwargs:
            assertion_kwargs['atol'] = 1e-14

        for key in self.weight_keys:
            if key in regular_output_params:
                assert_allclose(
                    regular_output_params[key],
                    self.reverse_array(reverse_output_params[key]),
                    **assertion_kwargs
                )
            else:
                assert_allclose(
                    regular_output_params['method_params'][key],
                    self.reverse_array(reverse_output_params['method_params'][key]),
                    **assertion_kwargs
                )
        assert_allclose(
            regular_output, self.reverse_array(reverse_output), **assertion_kwargs
        )


class OptimizersTester(BaseTester2D):
    """Base testing class for optimizer functions."""

    module = optimizers
    checked_method_keys = None

    def test_output(self, additional_keys=None, additional_method_keys=None,
                    check_method_params=True, **kwargs):
        """Ensures the keys within the method_params dictionary are also checked."""
        if check_method_params:
            if additional_keys is None:
                added_keys = ['method_params']
            else:
                added_keys = list(additional_keys) + ['method_params']
        else:
            added_keys = additional_keys
        if additional_method_keys is None:
            optimizer_keys = self.checked_method_keys
        elif self.checked_method_keys is None:
            optimizer_keys = additional_method_keys
        else:
            optimizer_keys = list(self.checked_method_keys) + list(additional_method_keys)
        super().test_output(
            additional_keys=added_keys, optimizer_keys=optimizer_keys, **kwargs
        )


class TestCollabPLS(OptimizersTester, OptimizerInputWeightsMixin):
    """Class for testing collab_pls baseline."""

    func_name = "collab_pls"
    checked_keys = ('average_weights',)
    # will need to change checked_keys if default method is changed
    checked_method_keys = ('weights', 'tol_history', 'result', 'success')
    three_d = True
    weight_keys = ('average_weights', 'weights')
    supports_mask = True

    @ensure_deprecation(1, 5)  # remove the warnings filters after version 1.5
    @pytest.mark.filterwarnings('ignore:"penalized_poly" is deprecated')
    @pytest.mark.parametrize(
        'method',
        (
            'asls', 'iasls', 'airpls', 'arpls', 'drpls', 'iarpls', 'aspls', 'psalsa',
            'mixture_model', 'irsqr', 'pspline_asls',
            'pspline_airpls', 'pspline_arpls',
            'pspline_iarpls', 'pspline_psalsa', 'brpls', 'pspline_brpls',
            'lsrpls', 'pspline_lsrpls', 'modpoly', 'imodpoly', 'robust_poly', 'penalized_poly',

        )
    )
    def test_all_methods(self, method):
        """Ensures all available methods work."""
        self.class_func(self.y, method=method)

    def test_unknown_method_fails(self):
        """Ensures function fails when an unknown function is given."""
        with pytest.raises(AttributeError):
            self.class_func(self.y, method='unknown function')

    @pytest.mark.parametrize('method', ('mor', 'rolling_ball', 'noise_median'))
    def test_disallowed_method_fails(self, method):
        """Ensures function fails when a method that does not work is given."""
        with pytest.raises(ValueError, match=f'{method} is not a supported method'):
            self.class_func(self.y, method=method)

    def test_single_dataset_fails(self):
        """Ensures an error is raised if the input has the shape (M, N)."""
        with pytest.raises(ValueError, match='the input data must'):
            self.class_func(np.arange(self.y[0].size).reshape(self.y.shape[-2:]))

    @pytest.mark.parametrize('average_dataset', (True, False))
    @pytest.mark.parametrize('use_mask', (True, False))
    def test_replicate_data(self, average_dataset, use_mask):
        """Ensures logic within collab_pls by fitting several of the same data.

        Whether average_dataset is True or False, fitting repeats of the same data should
        result in collab_pls producing the same fit as simply calling the underlying method.

        Note that TestCollabPLS technically already uses repeated y-datasets for self.y, but set
        the repeated y in this test in case the setup ever changes.

        """
        repeats = 5
        multi_y = np.repeat(self.y[0][None, :], repeats, axis=0)
        if use_mask:
            mask = np.zeros_like(self.y[0], dtype=bool)
            mask[5:10, 3:8] = True
        else:
            mask = None
        fitter = self.algorithm_base(mask=mask)

        fit, params = fitter.collab_pls(
            multi_y, average_dataset=average_dataset, method='asls'
        )
        fit_single, params_single = fitter.asls(self.y[0])

        assert_allclose(
            fit, np.repeat(fit_single[None, :], repeats, axis=0), atol=1e-15, rtol=1e-15
        )
        assert_allclose(
            params['average_weights'], params_single['weights'], atol=1e-15, rtol=1e-15
        )
        assert_allclose(
            params['method_params']['weights'],
            np.repeat(params_single['weights'][None, :], repeats, axis=0),
            atol=1e-15, rtol=1e-15
        )

    @pytest.mark.parametrize('average_dataset', (True, False))
    @pytest.mark.parametrize('method', ('custom_pls_func', 'custom_poly_func'))
    def test_subclassing(self, method, average_dataset):
        """Ensures this method works with methods defined in Baseline2D subclasses."""
        fitter = CustomBaseline2D(self.x, self.z)
        assert not fitter._called
        fit, params = getattr(fitter, self.func_name)(
            self.y, method=method, average_dataset=average_dataset
        )
        assert fitter._called

        for key in list(self.checked_keys) + ['method_params']:
            assert key in params
        assert 'weights' in params['method_params']
        # both methods just output ones for both fits and weights
        assert_array_equal(fit, np.ones(self.y.shape))
        assert_array_equal(params['average_weights'], np.ones(self.y.shape[1:]))
        assert_array_equal(params['method_params']['weights'], np.ones(self.y.shape))


@pytest.mark.parametrize(
    'baseline_ptp', (0.01, 0.1, 0.3, 0.5, 1, 5, 10, 40, 100, 200, 300, 500, 600, 1000)
)
def test_determine_polyorders(baseline_ptp):
    """Ensures the correct polynomials are selected based on the signal to baseline ratio."""
    x = np.linspace(0, 100, 500)
    z = np.linspace(0, 100, 400)
    X, Z = np.meshgrid(x, z, indexing='ij')
    # set y such that max(y) - min(y) is ~ 1 so that
    # ptp(baseline) / ptp(y) ~= ptp(baseline)
    y = (
        utils.gaussian2d(X, Z, 1, 25, 25, 2, 2)
        + utils.gaussian2d(X, Z, 0.5, 50, 50, 2, 2)
        + utils.gaussian2d(X, Z, 1, 75, 75, 2, 2)
    )
    # use a linear baseline so that it's easy to set the peak-to-peak of the baseline
    true_baseline = X * baseline_ptp / (x.max() - x.min())

    # double check to make sure the system is setup as expected
    assert_allclose(np.ptp(true_baseline), baseline_ptp, 0, 1e-3)
    assert_allclose(np.ptp(y), 1, 0, 1e-3)

    fitter = polynomial._Polynomial(x, z, check_finite=False, assume_sorted=True)

    fit_baseline = fitter.modpoly(y + true_baseline, poly_order=1)[0]
    # sanity check to make sure internal baseline fit was correct
    assert_allclose(np.ptp(fit_baseline), baseline_ptp, 0, 5e-3)

    if baseline_ptp < 0.2:
        expected_orders = (1, 2)
    elif baseline_ptp < 0.75:
        expected_orders = (2, 3)
    elif baseline_ptp < 8.5:
        expected_orders = (3, 4)
    elif baseline_ptp < 55:
        expected_orders = (4, 5)
    elif baseline_ptp < 240:
        expected_orders = (5, 6)
    elif baseline_ptp < 517:
        expected_orders = (6, 7)
    else:
        expected_orders = (6, 8)

    output_orders = optimizers._determine_polyorders(
        y + true_baseline, poly_order=1, weights=None, fit_function=fitter.modpoly, fitter=fitter
    )

    assert_array_equal(output_orders, expected_orders)


class TestAdaptiveMinMax(OptimizersTester, InputWeightsMixin):
    """Class for testing adaptive_minmax baseline."""

    func_name = 'adaptive_minmax'
    checked_keys = ('poly_order',)
    checked_method_keys = ('weights', 'tol_history', 'success')
    weight_keys = ()
    supports_mask = True

    @ensure_deprecation(1, 5)  # remove the warnings filters after version 1.5
    @pytest.mark.filterwarnings('ignore:"penalized_poly" is deprecated')
    @pytest.mark.parametrize(
        'method', (
            'modpoly', 'imodpoly', 'robust_poly', 'quant_reg',
            'penalized_poly'
        )
    )
    def test_methods(self, method):
        """Ensures all available methods work."""
        self.class_func(self.y, method=method)

    @pytest.mark.parametrize('method', ('modpoly', 'imodpoly'))
    @pytest.mark.parametrize('ordering', ('original', 'reversed', 'shuffled'))
    def test_default_weights_ordering(self, method, ordering):
        """Default weights preserve endpoint constraints under coordinate reordering."""
        rng = np.random.default_rng(0)
        row_order = np.arange(len(self.x))
        col_order = np.arange(len(self.z))
        if ordering == 'reversed':
            row_order = row_order[::-1]
            col_order = col_order[::-1]
        elif ordering == 'shuffled':
            row_order = rng.permutation(row_order)
            col_order = rng.permutation(col_order)
        index = tuple(np.meshgrid(row_order, col_order, indexing='ij', sparse=True))
        fitter = self.algorithm_base(self.x[row_order], self.z[col_order])
        kwargs = {'constrained_fraction': (0.01, 0.02, 0.03, 0.04),
                  'constrained_weight': (1e2, 1e3, 1e4, 1e5)}
        expected, expected_params = self.class_func(self.y, method=method, **kwargs)
        actual, params = fitter.adaptive_minmax(self.y[index], method=method, **kwargs)
        explicit, explicit_params = fitter.adaptive_minmax(
            self.y[index], method=method, weights=np.ones_like(self.y), **kwargs
        )

        assert_allclose(actual, expected[index], rtol=1e-10, atol=1e-12)
        assert_allclose(actual, explicit, rtol=1e-10, atol=1e-12)
        for weights, expected_weights, explicit_weights in zip(
            params['method_params']['weights'],
            expected_params['method_params']['weights'],
            explicit_params['method_params']['weights']
        ):
            assert_array_equal(weights, expected_weights[index])
            assert_array_equal(weights, explicit_weights)

    def test_unknown_method_fails(self):
        """Ensures function fails when an unknown function is given."""
        with pytest.raises(AttributeError):
            self.class_func(self.y, method='unknown')

    @pytest.mark.parametrize('method', ('mor', 'rolling_ball', 'noise_median'))
    def test_disallowed_method_fails(self, method):
        """Ensures function fails when a method that does not work is given."""
        with pytest.raises(ValueError, match=f'{method} is not a supported method'):
            self.class_func(self.y, method=method)

    @pytest.mark.parametrize('poly_order', (None, 0, [0], (0, 1)))
    def test_polyorder_inputs(self, poly_order):
        """Tests valid inputs for poly_order."""
        self.class_func(self.y, poly_order)

    @pytest.mark.parametrize('poly_order', (0, [0], (0, 1)))
    def test_polyorder_outputs(self, poly_order):
        """Ensures that the correct polynomial orders were used."""
        _, params = self.class_func(self.y, poly_order)
        assert_array_equal(params['poly_order'], np.array([0, 1]))

    @pytest.mark.parametrize('poly_order', ([0, 1, 2], (0, 1, 2, 3)))
    def test_too_many_polyorders_fails(self, poly_order):
        """Ensures an error is raised if poly_order has more than two items."""
        with pytest.raises(ValueError):
            self.class_func(self.y, poly_order)

    @pytest.mark.parametrize(
        'constrained_fraction', (0.01, [0.01], (0, 0.01), [0.01, 1], [0.01, 0.01, 0.01, 0.01])
    )
    def test_constrained_fraction_inputs(self, constrained_fraction):
        """Tests valid inputs for constrained_fraction."""
        self.class_func(self.y, constrained_fraction=constrained_fraction)

    @pytest.mark.parametrize(
        'constrained_fraction', ([0.01, 0.02, 0.02], (0.01, 0.01, 0.01, 0.01, 0.01))
    )
    def test_too_many_constrained_fraction(self, constrained_fraction):
        """Ensures an error is raised if constrained_fraction has more than two items."""
        with pytest.raises(ValueError):
            self.class_func(self.y, constrained_fraction=constrained_fraction)

    @pytest.mark.parametrize('constrained_fraction', (-0.5, [-0.01, 0.02], 1.1, [0.05, 1.1]))
    def test_invalid_constrained_fraction(self, constrained_fraction):
        """Ensures an error is raised if constrained_fraction is outside of [0, 1]."""
        with pytest.raises(ValueError):
            self.class_func(self.y, constrained_fraction=constrained_fraction)

    @pytest.mark.parametrize('constrained_weight', (1e5, [1e5], (1e3, 1e5), [1e3, 1e3, 1e3, 1e3]))
    def test_constrained_weight_inputs(self, constrained_weight):
        """Tests valid inputs for constrained_weight."""
        self.class_func(self.y, constrained_weight=constrained_weight)

    @pytest.mark.parametrize('constrained_weight', ([1e4, 1e2, 1e5], (1e3, 1e3, 1e3, 1e3, 1e3)))
    def test_too_many_constrained_weight(self, constrained_weight):
        """Ensures an error is raised if constrained_weight has more than two items."""
        with pytest.raises(ValueError):
            self.class_func(self.y, constrained_weight=constrained_weight)

    def test_input_weights(self):
        """Ensures the input weights are sorted correctly."""
        # use different weightings and constrained fractions for left and right
        # sides that that if weights are reversed, there is a clear difference
        weightings = np.array([1e4, 1e5, 1e4, 1e5])
        constrained_fractions = np.array([0.01, 0.02, 0.01, 0.02])
        super().test_input_weights(
            constrained_weight=weightings, constrained_fraction=constrained_fractions
        )

    @pytest.mark.parametrize('return_coef', (True, False))
    def test_output(self, return_coef):
        """Ensures the polynomial coefficients are output if `return_coef` is True."""
        if return_coef:
            additional_method_keys = ['coef']
        else:
            additional_method_keys = None
        super().test_output(
            additional_method_keys=additional_method_keys,
            method_kwargs={'return_coef': return_coef}
        )

    @pytest.mark.parametrize('method', ('custom_poly_func',))
    def test_subclassing(self, method):
        """Ensures this method works with methods defined in Baseline2D subclasses."""
        fitter = CustomBaseline2D(self.x, self.z)
        assert not fitter._called
        fit, params = getattr(fitter, self.func_name)(self.y, method=method)
        assert not fitter._called  # should spawn a new fitter since it varies poly_order

        for key in list(self.checked_keys) + ['method_params']:
            assert key in params
        assert 'weights' in params['method_params']
        # both methods just output ones for both fits and weights
        assert_array_equal(fit, np.ones(self.y.shape))
        assert_array_equal(params['method_params']['weights'], np.ones((4, *self.y.shape)))


class TestIndividualAxes(OptimizersTester, OptimizerInputWeightsMixin):
    """Class for testing individual_axes baseline."""

    func_name = 'individual_axes'
    checked_keys = ()
    supports_mask = True

    @pytest.mark.parametrize('axes', (0, 1, (0, 1), (1, 0)))
    @pytest.mark.parametrize('permute', ('rows', 'columns', 'both'))
    @pytest.mark.parametrize('use_mask', (True, False))
    @pytest.mark.parametrize('method', ('modpoly', 'asls', 'pspline_asls'))
    def test_match_sort_order(self, axes, permute, use_mask, method):
        """Ensures x, z, and mask are un-sorted before the individual 1D fits.

        The data being fit is not sorted before passing to the underlying 1D method, so need
        to ensure the x, z, and mask given to the 1D Baseline fitter likewise correspond to the
        unsorted indices. See PR #100 for additional context.

        """
        rng = np.random.default_rng(17)
        x = np.linspace(0, 3, 11)
        z = np.linspace(0, 2, 9)
        data = x[:, None]**2 + z[None, :]**2 + x[:, None] * z[None, :]
        if use_mask:
            mask = np.zeros_like(data, dtype=bool)
            mask[3:5, 4:6] = True
        else:
            mask = None

        x_orig = x.copy()
        z_orig = z.copy()
        y_orig = data.copy()
        mask_orig = mask.copy() if use_mask else None
        if permute in ('rows', 'both'):
            order = rng.permutation(x.size)
            x, data = x[order], data[order]
            if use_mask:
                mask = mask[order]
        if permute in ('columns', 'both'):
            order = rng.permutation(z.size)
            z, data = z[order], data[:, order]
            if use_mask:
                mask = mask[:, order]

        sorting_fitter = self.algorithm_base(x, z, mask=mask)
        baseline, params = sorting_fitter.individual_axes(data, axes=axes, method=method)
        # should be same as fitting un-sorted data and then applying the same permutations
        baseline_no_sort, params_no_sort = self.algorithm_base(
            x_orig, z_orig, mask=mask_orig
        ).individual_axes(y_orig, axes=axes, method=method)

        assert_allclose(
            baseline, utils._sort_array2d(baseline_no_sort, sorting_fitter._inverted_order),
            rtol=1e-14, atol=1e-14
        )
        first_axis = axes if isinstance(axes, int) else axes[0]
        first_key = 'baseline_rows' if first_axis == 0 else 'baseline_columns'
        assert_allclose(
            params[first_key],
            utils._sort_array2d(params_no_sort[first_key], sorting_fitter._inverted_order),
            rtol=1e-14, atol=1e-14
        )

    @pytest.mark.parametrize('axes', (0, 1, [0], [1], (0, 1), [1, 0]))
    def test_output(self, axes):
        """
        Tests the output fitting the rows and/or columns.

        individual_axes has individual names for each of the parameters for the rows
        and columns, so skip the check for method_params.

        """
        if isinstance(axes, int):
            input_axes = [axes]
        else:
            input_axes = axes

        additional_keys = []
        if 0 in input_axes:
            additional_keys.extend(['params_rows', 'baseline_rows'])
        if 1 in input_axes:
            additional_keys.extend(['params_columns', 'baseline_columns'])

        super().test_output(additional_keys=additional_keys, axes=axes, check_method_params=False)

    @pytest.mark.parametrize('axes', ((0, 1), (1, 0), 0, 1))
    @pytest.mark.parametrize('method', ('asls', 'aspls'))
    def test_output_params_shape(self, axes, method):
        """Checks the shape of the output parameters.

        Somewhat goofy, but for a given data of shape (M, N), the output parameters like
        weights will be shape (M, N) for fits along the columns ('params_columns') and
        shape (N, M) for fits along the rows ('params_rows'). Justifiable since
        ``params['params_rows']['weights'] should have `N` entries, each with shape (M,).

        The very goofy part is the output 'baseline_columns' and 'baseline_rows' parameters
        are both shape (M, N), but changing would be a breaking change... so just test to
        ensure the goofiness is maintained.

        """
        fit, params = self.class_func(self.y, method=method, axes=axes)

        param_keys = ['weights']
        if method == 'aspls':
            param_keys.append('alpha')
        for key in ('params_rows', 'params_columns'):
            if key in params:
                expected_shape = self.y.T.shape if 'rows' in key else self.y.shape
                for param_key in param_keys:
                    assert np.array(params[key][param_key]).shape == expected_shape

        for key in ('baseline_columns', 'baseline_rows'):
            if key in params:
                assert isinstance(params[key], np.ndarray)
                assert params[key].shape == self.y.shape

    @pytest.mark.parametrize('axes', (0, 1, [0], [1], (0, 1), [1, 0]))
    def test_input_weights(self, axes):
        """Ensures arrays are correctly sorted within the function."""
        if isinstance(axes, int) or len(axes) == 1:
            input_axes = [axes]
            scalar_axes = True
        else:
            input_axes = axes
            scalar_axes = False

        if scalar_axes:
            method_kwargs = {}
            reverse_method_kwargs = {}
        else:
            method_kwargs = [{}, {}]
            reverse_method_kwargs = [{}, {}]

        check_rows = False
        check_columns = False
        if 0 in input_axes:
            check_rows = True
            weights_rows = np.random.default_rng(0).normal(0.8, 0.05, self.x.size)
            weights_rows = np.clip(weights_rows, 0, 1, dtype=float)
            if scalar_axes:
                method_kwargs['weights'] = weights_rows
                reverse_method_kwargs['weights'] = weights_rows[::-1]
            else:
                method_kwargs[input_axes.index(0)]['weights'] = weights_rows
                reverse_method_kwargs[input_axes.index(0)]['weights'] = weights_rows[::-1]
        if 1 in input_axes:
            check_columns = True
            weights_cols = np.random.default_rng(0).normal(0.8, 0.05, self.z.size)
            weights_cols = np.clip(weights_cols, 0, 1, dtype=float)
            if scalar_axes:
                method_kwargs['weights'] = weights_cols
                reverse_method_kwargs['weights'] = weights_cols[::-1]
            else:
                method_kwargs[input_axes.index(1)]['weights'] = weights_cols
                reverse_method_kwargs[input_axes.index(1)]['weights'] = weights_cols[::-1]

        reverse_fitter = self.algorithm_base(self.x[::-1], self.z[::-1], assume_sorted=False)

        regular_output, regular_output_params = self.class_func(
            data=self.y, axes=axes, method_kwargs=method_kwargs, **self.kwargs
        )
        reverse_output, reverse_output_params = getattr(reverse_fitter, self.func_name)(
            data=self.reverse_array(self.y), axes=axes, method_kwargs=reverse_method_kwargs,
            **self.kwargs
        )

        for key in self.weight_keys:
            if check_rows:
                assert_allclose(
                    regular_output_params['params_rows'][key],
                    self.reverse_array(reverse_output_params['params_rows'][key]),
                    rtol=1e-16, atol=1e-16
                )
            if check_columns:
                assert_allclose(
                    regular_output_params['params_columns'][key],
                    self.reverse_array(reverse_output_params['params_columns'][key]),
                    rtol=1e-16, atol=1e-16
                )

        assert_allclose(
            regular_output, self.reverse_array(reverse_output), rtol=1e-16, atol=1e-16
        )

    def test_method_kwargs_too_large_fails(self):
        """Ensures an error is raised if method_kwargs has a size large than the number of axes."""
        # ensure it works correctly with length 1 method_kwargs
        self.class_func(data=self.y, axes=0, method_kwargs=[{}])
        with pytest.raises(ValueError, match='Method kwargs must have the same length'):
            self.class_func(data=self.y, axes=0, method_kwargs=[{}, {}])
        with pytest.raises(ValueError, match='Method kwargs must have the same length'):
            self.class_func(data=self.y, axes=[0], method_kwargs=[{}, {}])
        with pytest.raises(ValueError, match='Method kwargs must have the same length'):
            self.class_func(data=self.y, axes=[0, 1], method_kwargs=[{}, {}, {}])

    def test_repeated_axis_fails(self):
        """Ensures an error is raised if axes are repreated."""
        with pytest.raises(ValueError, match='Fitting the same axis twice'):
            self.class_func(data=self.y, axes=[0, 0])
        with pytest.raises(ValueError, match='Fitting the same axis twice'):
            self.class_func(data=self.y, axes=[1, 1])

    def test_too_many_axis_fails(self):
        """Ensures an error is raised if input axes is more than length 2."""
        with pytest.raises(ValueError, match='desired length was 2 but instead got 3'):
            self.class_func(data=self.y, axes=[0, 1, 2])

    @pytest.mark.parametrize('axes', (0, 1, (0, 1)))
    @pytest.mark.parametrize('use_mask', (True, False))
    def test_logic(self, axes, use_mask):
        """Ensures logic within individual_axes by fitting each row and column.

        Also ensures masks are correctly used.

        """
        x = np.linspace(0, 100, 30)
        z = np.linspace(0, 50, 20)
        X, Z = np.meshgrid(x, z, indexing='ij')
        y = (
            0.01 * X + 0.05 * Z
            + utils.gaussian(X, center=20) + utils.gaussian(Z, center=30)
            + np.random.default_rng(0).normal(0, 0.05, X.shape)
        )
        if use_mask:
            mask = np.zeros_like(y, dtype=bool)
            mask[5:10, 3:8] = True
        else:
            mask = None

        # use modpoly so that fits depend on x and z values
        fit, params = self.algorithm_base(x, z, mask=mask).individual_axes(
            y, axes=axes, method='modpoly'
        )

        if isinstance(axes, int):
            fit_rows = axes == 1
            fit_cols = axes == 0
        else:
            fit_cols = 0 in axes
            fit_rows = 1 in axes

        # fit order matters; test case uses (0, 1), meaning fit along rows first (i.e. each column),
        # then columns
        individual_fits = np.zeros_like(y)
        if fit_cols:
            fitter = Baseline(x)
            for i, col in enumerate(y.T):
                if use_mask:
                    fitter.mask = mask[:, i]
                individual_fits[:, i] += fitter.modpoly(col)[0]

        if fit_rows:
            fitter = Baseline(z)
            for i, row in enumerate(y - individual_fits):
                if use_mask:
                    fitter.mask = mask[i]
                individual_fits[i] += fitter.modpoly(row)[0]

        assert_allclose(fit, individual_fits, atol=1e-15, rtol=1e-15)

    @pytest.mark.parametrize('method', ('asls', 'modpoly'))
    def test_subclassing(self, method):
        """Ensures this method works with Baseline2D subclasses."""
        fitter = CustomBaseline2D(self.x, self.z)
        assert not fitter._called
        fit, params = getattr(fitter, self.func_name)(self.y, method=method)
        assert not fitter._called  # only calls the given 1D class

        # should be the same as just using Baseline2D
        expected_fit, expected_params = self.class_func(self.y, method=method)
        assert_allclose(fit, expected_fit, rtol=1e-16, atol=1e-16)
        for key, val in expected_params.items():
            assert key in params
            if 'params' not in key:
                assert_allclose(
                    np.asarray(params[key]), np.asarray(val), rtol=1e-16, atol=1e-16
                )
            else:
                for k, v in val.items():
                    assert k in params[key]
                    if k not in ('tol_history', 'result'):
                        assert_allclose(
                            np.asarray(params[key][k]), np.asarray(v), rtol=1e-16, atol=1e-16
                        )

    @pytest.mark.parametrize('baseline_subclass', (True, False))
    def test_subclassing_1D(self, baseline_subclass):
        """Ensures this method works with a given Baseline subclass."""

        class CustomBaseline(Baseline if baseline_subclass else object):
            """Custom class for testing that individual_axes works for Baseline subclasses."""

            calls = 0

            def func(self, data, **kwargs):  # noqa: D102
                assert isinstance(data, np.ndarray)
                self.__class__.calls += 1
                assert data.ndim == 1
                return np.ones_like(data), {'weights': np.ones_like(data)}

        assert issubclass(CustomBaseline, Baseline) == baseline_subclass
        assert CustomBaseline.calls == 0
        fitter = CustomBaseline2D(self.x, self.z)
        assert not fitter._called  # only calls the given 1D class

        if not baseline_subclass:
            with pytest.raises(
                ValueError, match='class_1d must be Baseline or a subclass of Baseline'
            ):
                fit, params = self.class_func(
                    self.y, method='func', class_1d=CustomBaseline
                )
            return

        fit, params = self.class_func(self.y, method='func', class_1d=CustomBaseline)
        assert not fitter._called  # calls go to 1D class
        assert CustomBaseline.calls == sum(self.y.shape)

        for key in (
            list(self.checked_keys)
            + ['params_rows', 'params_columns', 'baseline_rows', 'baseline_columns']
        ):
            assert key in params
        assert 'weights' in params['params_rows']
        assert 'weights' in params['params_columns']
        # both methods just output ones for both fits and weights
        # each baseline is 1, so adding both rows and columns makes the baseline 2
        assert_array_equal(fit, np.full(self.y.shape, 2))
        for key in ('baseline_rows', 'baseline_columns'):
            assert_array_equal(params[key], np.ones(self.y.shape))
        for key in ('params_rows', 'params_columns'):
            expected_shape = self.y.T.shape if 'rows' in key else self.y.shape
            assert_array_equal(params[key]['weights'], np.ones(expected_shape))

    @pytest.mark.parametrize('custom_class', (False, True))
    def test_unknown_method_fails(self, custom_class):
        """Ensures method fails when an unknown baseline method is given."""
        kwargs = {}
        if custom_class:
            class B(Baseline):
                pass

            kwargs['class_1d'] = B
            name = 'B'
        else:
            name = 'Baseline'
        with pytest.raises(AttributeError, match=f"'{name}' object has no attribute 'aaaaa'"):
            self.class_func(self.y, method='aaaaa', **kwargs)


class TestOptimizePLS(OptimizersTester, OptimizerInputWeightsMixin):
    """Class for testing optimize_pls baseline."""

    func_name = "optimize_pls"
    checked_keys = ('optimal_parameter', 'metric')
    # will need to change checked_keys if default method is changed
    checked_method_keys = ('weights', 'tol_history', 'result', 'success')
    # by default only run a few optimization steps
    required_kwargs = {'min_value': 2, 'max_value': 3.1}

    @pytest.mark.parametrize('opt_method', ('V-curve', 'L-curve', 'U-curve', 'GCV'))
    def test_output(self, opt_method):
        """Ensures correct output parameters for different optimization methods."""
        if opt_method in ('GCV',):
            additional_keys = ['edf', 'wrss']
        else:
            additional_keys = ['penalty_rows', 'penalty_columns', 'fidelity']
        super().test_output(
            additional_keys=additional_keys, opt_method=opt_method
        )

    @pytest.mark.parametrize(
        'method',
        (
            'asls', 'iasls', 'drpls', 'aspls', 'pspline_asls', 'pspline_iasls',
        )
    )
    @pytest.mark.parametrize('opt_method', ('U-Curve', 'GCV'))
    def test_all_methods(self, method, opt_method):
        """Tests some methods that should work with optimize_pls."""
        output = self.class_func(
            self.y, method=method, opt_method=opt_method, **self.kwargs, method_kwargs={'tol': 1e-1}
        )
        if 'weights' in output[1]['method_params']:
            assert self.y.shape == output[1]['method_params']['weights'].shape
        elif 'alpha' in output[1]['method_params']:
            assert self.y.shape == output[1]['method_params']['alpha'].shape

        if opt_method == 'GCV':
            keys = ('wrss', 'edf')
        else:
            keys = ('fidelity', 'penalty_rows', 'penalty_columns')
        for key in keys + ('metric',):
            assert isinstance(output[1][key], np.ndarray)
            assert output[1][key].ndim == 2

        assert isinstance(output[1]['optimal_parameter'], tuple)
        assert len(output[1]['optimal_parameter']) == 2

    def test_unknown_method_fails(self):
        """Ensures method fails when an unknown baseline method is given."""
        with pytest.raises(AttributeError):
            self.class_func(self.y, method='aaaaa')

    @pytest.mark.parametrize('method', ('mor', 'rolling_ball', 'modpoly'))
    def test_disallowed_method_fails(self, method):
        """Ensures function fails when a method that does not work is given."""
        with pytest.raises(ValueError, match=f'{method} is not a supported method'):
            self.class_func(self.y, method=method)

    def test_unknown_opt_method_fails(self):
        """Ensures method fails when an unknown opt_method is given."""
        with pytest.raises(ValueError):
            self.class_func(self.y, opt_method='aaaaa')

    def test_param_in_kwargs_fails(self):
        """Ensures `lam` in `method_kwargs` raises."""
        with pytest.raises(ValueError, match='lam must not be specified'):
            self.class_func(self.y, method='arpls', method_kwargs={'lam': 1})

    def test_eigen_fit(self):
        """Ensures penalties are calculated correctly when solving using eigendecomposition."""
        eigen_fit, eigen_params = self.class_func(
            self.y, method='asls', opt_method='U-Curve', **self.kwargs,
            method_kwargs={'num_eigens': 15}
        )
        analytic_fit, analytic_params = self.class_func(
            self.y, method='asls', opt_method='U-Curve', **self.kwargs
        )

        assert_allclose(eigen_fit, analytic_fit, rtol=5e-6, atol=1e-6)
        assert_allclose(
            eigen_params['optimal_parameter'], analytic_params['optimal_parameter'],
            rtol=1e-10, atol=1e-10
        )
        for key in ('metric', 'fidelity', 'penalty_rows', 'penalty_columns'):
            assert_allclose(
                eigen_params[key], analytic_params[key], rtol=5e-3, atol=5e-3,
                err_msg=f'failed with key={key}'
            )

    @pytest.mark.parametrize('opt_method', ('V-Curve', 'L-Curve', 'U-Curve', 'GCV'))
    @pytest.mark.parametrize('dimension', ('rows', 'cols', 'both'))
    def test_single_value(self, opt_method, dimension):
        """Ensures the behavior for all optimization methods if only a single value is fit.

        GCV should work without issue, while all L-curve-based methods should raise.

        """
        min_val = 2.
        max_val = 5.
        step = [1., 1.]
        expected_shape = [3, 3]  # np.arange(2, 5, 1).size == 3
        if dimension in ('rows', 'both'):
            step[0] = 0
            expected_shape[0] = 1
        if dimension in ('cols', 'both'):
            step[1] = 0
            expected_shape[1] = 1

        if opt_method != 'GCV':
            with pytest.raises(
                    ValueError, match='the selected optimization method requires at least 3 values'
                ):
                self.class_func(
                    self.y, method='asls', opt_method=opt_method, min_value=min_val,
                    max_value=max_val, step=step
                )
            return
        else:
            fit, params = self.class_func(
                self.y, method='asls', opt_method=opt_method, min_value=min_val,
                max_value=max_val, step=step
            )

        for key in ('metric', 'edf', 'wrss'):
            assert key in params
            value = params[key]
            assert isinstance(value, np.ndarray)
            assert value.shape == tuple(expected_shape)
        assert isinstance(params['optimal_parameter'], tuple)
        for index in range(2):
            assert isinstance(params['optimal_parameter'][index], float)

        # should be same as just fitting the minimum value
        single_fit, _ = self.algorithm_base().asls(self.y, lam=10.**min_val)
        assert_allclose(fit, single_fit, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize('pspline', (True, False))
    @pytest.mark.parametrize('weight_enum', (0, 1))
    def test_gcv(self, weight_enum, pspline):
        """
        Compares against the 'WH' R package for ensuring GCV calculation is correct.

        Uses the same R code as "tests/two_d/test_whittaker_utils.py::test_WH_comparison"
        except always sets ``lambda=NULL`` and
        ``wts[5:15, 5:20] = if(weight_enum == 0){0} else{1}`` using WH version 2.0.0 and
        R version 4.2.3.

        See the comments in "tests/test_optimizers.py::TestOptimizePLS::test_gcv" regarding
        why P-Splines just use Whittaker smoothing setup rather than a separate test.

        The comparison tolerances have to be fairly large since pybaselines uses
        a grid-search rather than the scalar minimization used by 'WH'.

        """
        x = np.linspace(-np.pi, np.pi, 20)
        z = np.linspace(-np.pi, np.pi, 30)
        X, Z = np.meshgrid(x, z, indexing='ij')
        # NOTE: y was made such that it's gradient is fairly steep in all directions
        # so that scalar minimization doesn't get caught in a shallow region
        y = (
            np.sin(X * 2) + 2 * np.sin(Z * 1.5) + Z
            + np.random.default_rng(0).normal(0, 1.8, X.shape)
        )
        wts = np.ones_like(y)
        if weight_enum == 0:
            fill_value = 1
            ref_lam = (1.2332564864854, 13.3316622498553)
            ref_metric = 3.4877265473215
            ref_edf = 62.1372613567285
            ref_wrss = 1681.6441248506219
        else:
            fill_value = 0
            ref_lam = (0.80786890014324, 7.50207598382595)
            ref_metric = 3.44287054178588
            ref_edf = 61.69595832034477
            ref_wrss = 1065.86252704819435
        wts[4:15, 4:20] = fill_value

        kwargs = {'tol': np.inf, 'weights': wts}
        if pspline:
            method = 'pspline_asls'
            kwargs.update({'num_knots': y.shape, 'spline_degree': 1})
        else:
            method = 'asls'
            kwargs['num_eigens'] = None

        # use a small grid so that step can be relatively small; otherwise it's quite slow...
        fit, params = self.algorithm_base().optimize_pls(
            y, method=method, opt_method='GCV', min_value=(-0.5, 0.5), max_value=(0.5, 1.5),
            step=0.2, method_kwargs=kwargs, gcv_scale=1
        )

        best_idx = np.unravel_index(np.argmin(params['metric']), params['metric'].shape)
        assert_allclose(params['optimal_parameter'][0], ref_lam[0], rtol=1e-4, atol=0.1)
        assert_allclose(params['optimal_parameter'][1], ref_lam[1], rtol=1e-4, atol=0.8)
        assert_allclose(params['metric'][best_idx], ref_metric, rtol=1e-4, atol=1e-3)
        assert_allclose(params['edf'][best_idx], ref_edf, rtol=1e-2, atol=1e-1)
        assert_allclose(params['wrss'][best_idx], ref_wrss, rtol=5e-3, atol=1e-3)

        file_name = 'WH_2d_diff0_lam1' if weight_enum == 0 else 'WH_2d_wt0'
        expected_output = np.loadtxt(
            Path(__file__).parent.parent.joinpath(f'data/{file_name}.csv'), delimiter=','
        )
        assert_allclose(fit, expected_output, rtol=5e-3, atol=0.08)


@pytest.mark.parametrize('case', (0, 1))
def test_gaussian_curvature(case):
    """Tests _gaussian_curvature against shapes with known curvature.

    From [1]_, the Gaussian curvature of a plane is 0 and that of a sphere is ``1 / r**2``.

    References
    ----------
    .. [1] Weisstein, Eric W. "Gaussian Curvature." From MathWorld--A Wolfram Resource.
        https://mathworld.wolfram.com/GaussianCurvature.html

    """
    theta = np.linspace(0, 2 * np.pi, 40)
    # avoid the north and south poles since the denominator of the Gaussian curvature calc
    # is 0 there for a sphere
    phi = np.linspace(0.1, np.pi - 0.1, 30)
    row_step = theta[1] - theta[0]
    col_step = phi[1] - phi[0]
    THETA, PHI = np.meshgrid(theta, phi, indexing='ij')

    if case == 0:  # plane
        X = 2 * PHI
        Y = 5 * THETA
        Z = 0.5 * PHI + 0.5 * THETA
        expected_curvature = 0
    else:  # sphere
        radius = 2.
        X = radius * np.sin(PHI) * np.cos(THETA)
        Y = radius * np.sin(PHI) * np.sin(THETA)
        Z = radius * np.cos(PHI)
        expected_curvature = 1 / radius**2

    output = optimizers._gaussian_curvature(X, Y, Z, row_step, col_step)

    assert output.shape == THETA.shape
    # ignore the edges since the gradients are junk there
    assert_allclose(output[2:-2, 2:-2], expected_curvature, rtol=1e-13, atol=1e-13)
