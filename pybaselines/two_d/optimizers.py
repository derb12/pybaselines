# -*- coding: utf-8 -*-
"""High level functions for making better use of baseline algorithms.

Functions in this module make use of other baseline algorithms in
pybaselines to provide better results or optimize parameters.

Created on January 14, 2024
@author: Donald Erb

"""

from collections import defaultdict
import itertools
from math import ceil

import numpy as np

from .._nd.optimizers import _OptimizersNDMixin
from .._validation import _check_optional_array, _check_scalar, _get_row_col_values
from ..api import Baseline
from ..optimizers import _determine_polyorders, _optimize_gcv, _param_grid
from ..utils import _sort_array2d, _wrss
from ._algorithm_setup import _Algorithm2D


class _Optimizers(_Algorithm2D, _OptimizersNDMixin):
    """A base class for all optimizer algorithms."""

    @_Algorithm2D._handle_io(skip_sorting=True, mask_support=0)
    def adaptive_minmax(self, data, poly_order=None, method='modpoly', weights=None,
                        constrained_fraction=0.01, constrained_weight=1e5,
                        estimation_poly_order=2, method_kwargs=None):
        """
        Fits polynomials of different orders and uses the maximum values as the baseline.

        Each polynomial order fit is done both unconstrained and constrained at the
        endpoints. Endpoint constraints follow the sorted coordinates, regardless of
        the input ordering.

        Parameters
        ----------
        data : array-like, shape (M, N)
            The y-values of the measured data.
        poly_order : int or Sequence[int, int] or None, optional
            The two polynomial orders to use for fitting. If a single integer is given,
            then will use the input value and one plus the input value. Default is None,
            which will do a preliminary fit using a polynomial of order `estimation_poly_order`
            and then select the appropriate polynomial orders according to [1]_.
        method : {'modpoly', 'imodpoly'}, optional
            The method to use for fitting each polynomial. Default is 'modpoly'.
        weights : array-like, shape (M, N), optional
            The weighting array. If None (default), then will be an array with
            shape equal to (M, N) and all values set to 1.
        constrained_fraction : float or Sequence[float, float], optional
            The fraction of points at the left and right edges to use for the
            constrained fit. Default is 0.01. If `constrained_fraction` is a sequence,
            the first item is the fraction for the left edge and the second is the
            fraction for the right edge.
        constrained_weight : float or Sequence[float, float], optional
            The weighting to give to the endpoints. Higher values ensure that the
            end points are fit, but can cause large fluctuations in the other sections
            of the polynomial. Default is 1e5. If `constrained_weight` is a sequence,
            the first item is the weight for the left edge and the second is the
            weight for the right edge.
        estimation_poly_order : int, optional
            The polynomial order used for estimating the baseline-to-signal ratio
            to select the appropriate polynomial orders if `poly_order` is None.
            Default is 2.
        method_kwargs : dict, optional
            Additional keyword arguments to pass to
            :meth:`~.Baseline2D.modpoly` or :meth:`~.Baseline2D.imodpoly`. These include
            `tol`, `max_iter`, `use_original`, `mask_initial_peaks`, and `num_std`.

        Returns
        -------
        numpy.ndarray, shape (M, N)
            The calculated baseline.
        params : dict
            A dictionary with the following items:

            * 'poly_order': numpy.ndarray, shape (2,)
                An array of the two polynomial orders used for the fitting.
            * 'method_params': dict[str, list]
                A dictionary containing the output parameters for each individual fit.
                Keys will depend on the selected method and will have a list of values,
                with each item corresponding to a fit.

        Raises
        ------
        ValueError
            Raised if ``constrained_fraction`` is outside of the range [0, 1].

        References
        ----------
        .. [1] Cao, A., et al. A robust method for automated background subtraction
            of tissue fluorescence. Journal of Raman Spectroscopy, 2007, 38,
            1199-1205.

        """
        y, optimizer_obj, method_kws = self._setup_optimizer(
            data, method, method_param={None: 'poly_order'}, method_kwargs=method_kwargs,
            copy_kwargs=False, ensure_new=True, needed_params=('weights',)
        )
        sort_weights = weights is not None
        weight_array = _check_optional_array(
            self._shape, weights, check_finite=self._check_finite, ensure_1d=False, axis=slice(None)
        )
        if poly_order is None:
            poly_orders = _determine_polyorders(
                y, estimation_poly_order, weight_array, optimizer_obj.method_call,
                optimizer_obj.fitter, **method_kws
            )
        else:
            poly_orders, scalar_poly_order = _check_scalar(poly_order, 2, True, dtype=int)
            if scalar_poly_order:
                poly_orders[1] += 1  # add 1 since they are initially equal if scalar input

        # use high weighting rather than Lagrange multipliers to constrain the points
        # to better work with noisy data
        weightings = _get_row_col_values(constrained_weight)
        constrained_fractions = _get_row_col_values(constrained_fraction)
        if np.any(constrained_fractions < 0) or np.any(constrained_fractions > 1):
            raise ValueError('constrained_fraction must be between 0 and 1')

        # have to temporarily sort weights to match x- and y-ordering so that left and right edges
        # are correct
        if sort_weights:
            weight_array = _sort_array2d(weight_array, self._sort_order)

        constrained_weights = weight_array.copy()
        constrained_weights[:ceil(self._shape[0] * constrained_fractions[0])] = weightings[0]
        constrained_weights[:, :ceil(self._shape[1] * constrained_fractions[2])] = weightings[2]
        constrained_weights[
            self._shape[0] - ceil(self._shape[0] * constrained_fractions[1]):
        ] = weightings[1]
        constrained_weights[
            :, self._shape[1] - ceil(self._shape[1] * constrained_fractions[3]):
        ] = weightings[3]
        # and now change back to original ordering
        if sort_weights:
            weight_array = _sort_array2d(weight_array, self._inverted_order)
        constrained_weights = _sort_array2d(constrained_weights, self._inverted_order)

        params = {
            'poly_order': poly_orders, 'method_params': defaultdict(list)
        }
        # order of inputs is (poly_orders[0], weight_array), (poly_orders[0], constrained_weights),
        # (poly_orders[1], weight_array), (poly_orders[1], constrained_weights)
        baselines = np.empty((4, *self._shape))
        for i, (p_order, weight) in enumerate(
            itertools.product(poly_orders, (weight_array, constrained_weights))
        ):
            baselines[i], method_params = optimizer_obj.method_call(
                data=y, poly_order=p_order, weights=weight, **method_kws
            )
            for key, value in method_params.items():
                params['method_params'][key].append(value)

        return np.maximum.reduce(baselines), params

    @_Algorithm2D._handle_io(skip_sorting=True, mask_support=0)
    def individual_axes(self, data, axes=(0, 1), method='asls', method_kwargs=None,
                        class_1d=Baseline):
        """
        Applies a one dimensional baseline correction method along each row and/or column.

        Parameters
        ----------
        data : array-like, shape (M, N)
            The y-values of the measured data.
        axes : (0, 1) or (1, 0) or 0 or 1, optional
            The axes along which to apply baseline correction. The order dictates along which
            axis baseline correction is first applied. Default is (0, 1), which applies baseline
            correction along the rows first and then the columns.
        method : str, optional
            A string indicating the algorithm to use for fitting the baseline of each row and/or
            column; can be any one dimensional algorithm in pybaselines. Default is 'asls'.
        method_kwargs : Sequence[dict] or dict, optional
            A sequence of dictionaries of keyword arguments to pass to the selected `method`
            function for each axis in `axes`. A single dictionary designates that the same
            keyword arguments will be used for each axis. Default is None, which will use an
            empty dictionary.
        class_1d : Baseline, optional
            The class for performing the one dimensional fits along each row and/or column.
            Must be :class:`~.Baseline` or a subclass of ``Baseline``.

        Returns
        -------
        numpy.ndarray, shape (M, N)
            The calculated baseline.
        params : dict
            A dictionary with the following items:

            * 'params_rows': dict[str, list]
                Only if 0 is in `axes`. A dictionary of the parameters for each fit along
                the rows. The items within the dictionary will depend on the selected method.
            * 'params_columns': dict[str, list]
                Only if 1 is in `axes`. A dictionary of the parameters for each fit along
                the columns. The items within the dictionary will depend on the selected method.
            * 'baseline_rows': numpy.ndarray, shape (M, N)
                Only if 0 is in `axes`. The fit baseline along the rows.
            * 'baseline_columns': numpy.ndarray, shape (M, N)
                Only if 1 is in `axes`. The fit baseline along the columns.

        Raises
        ------
        ValueError
            Raised if `method_kwargs` is a sequence with length greater than `axes` or if
            the values in `axes` are duplicates. Also raised if `class_1d` is not a subclass
            of ``Baseline``.

        Notes
        -----
        If using array-like inputs within `method_kwargs`, they must correspond to their
        one-dimensional counterparts. For example, `weights` must be one-dimensional and
        have a length of `M` or `N` when used for fitting the rows or columns, respectively.
        Correctness of this is NOT verified within this method.

        """
        axes, scalar_axes = _check_scalar(axes, 2, fill_scalar=False, dtype=int)
        if scalar_axes:
            axes = [axes]
            num_axes = 1
        else:
            if axes[0] == axes[1]:
                raise ValueError('Fitting the same axis twice is not allowed')
            num_axes = 2
        if (
            method_kwargs is None
            or (not isinstance(method_kwargs, dict) and len(method_kwargs) == 0)
        ):
            method_kwargs = [{}] * num_axes
        elif isinstance(method_kwargs, dict):
            method_kwargs = [method_kwargs] * num_axes
        elif len(method_kwargs) == 1:
            method_kwargs = [method_kwargs[0]] * num_axes
        elif len(method_kwargs) != num_axes:
            raise ValueError('Method kwargs must have the same length as the input axes')
        if not issubclass(class_1d, Baseline):
            raise ValueError('class_1d must be Baseline or a subclass of Baseline')

        keys = ('rows', 'columns')
        baseline = np.zeros(self._shape)
        fit_data = data
        params = {}
        # have to undo x, z, and mask sorting so 1D fits all get correct sorting; have to handle
        # internally so individual parameters all get sorted correctly
        has_mask = self.mask is not None
        if has_mask:
            unsorted_mask = _sort_array2d(self.mask, self._inverted_order)
        for i, axis in enumerate(axes):
            axis_data = (self.x, self.z)[axis]
            if self._sort_order is not None:
                if isinstance(self._sort_order, tuple):
                    inverted_order = self._inverted_order[axis]
                    if inverted_order is not Ellipsis:
                        axis_data = axis_data[inverted_order.ravel()]
                elif axis == 0:
                    axis_data = axis_data[self._inverted_order]
            fitter = class_1d(
                axis_data, check_finite=self._check_finite,
                assume_sorted=self._sort_order is None,
                output_dtype=self._dtype
            )
            fitter.banded_solver = self.banded_solver
            baseline_func = getattr(fitter, method.lower())
            params[f'params_{keys[axis]}'] = defaultdict(list)
            if axis == 0:
                indices = ((..., idx) for idx in range(self._shape[1]))
            else:
                indices = range(self._shape[0])

            partial_baseline = np.zeros(self._shape)
            for index in indices:
                if has_mask:
                    fitter.mask = unsorted_mask[index]
                partial_baseline[index], method_params = baseline_func(
                    fit_data[index], **method_kwargs[i]
                )
                for key, val in method_params.items():
                    params[f'params_{keys[axis]}'][key].append(val)

            baseline += partial_baseline
            fit_data = data - partial_baseline
            # TODO should the individual baselines be deprecated from the params? If they were
            # wanted, could just call this twice with each axis
            params[f'baseline_{keys[axis]}'] = partial_baseline

        return baseline, params

    @_Algorithm2D._handle_io(skip_sorting=True)
    def optimize_pls(self, data, method='arpls', opt_method='V-Curve', min_value=4., max_value=7.,
                     step=0.5, method_kwargs=None, euclidean=False, gcv_scale=1., n_samples=0):
        """
        Optimizes the regularization parameters for penalized least squares methods.

        Uses various optimization metrics to select the optimal `lam` values
        for all Whittaker smoothing or penalized spline methods in pybaselines.

        Parameters
        ----------
        data : array-like, shape (M, N)
            The y-values of the measured data, with N data points.
        method : str, optional
            A string indicating the Whittaker-smoothing or spline method
            to use for fitting the baseline. Default is 'arpls'.
        opt_method : {'V-Curve', 'U-Curve', 'GCV'}, optional
            The optimization method used to optimize the regularization parameter. Supported
            values, and their associated references, are:

            * 'V-Curve' [1]_, [2]_
            * 'L-Curve' [1]_, [2]_, [3]_, [4]_
            * 'U-Curve' [5]_, [6]_
            * 'GCV' [7]_, [8]_

            Details on each optimization method are in the Notes section below.
        min_value : float or tuple[float, float], optional
            The minimum value(s) for the regularization parameters to use with the indicated
            method. Should be the exponent to raise to the power of 10 (eg. a `min_value`
            of 2 designates a value of 10**2). Default is 4.
        max_value : float or tuple[float, float], optional
            The maximum value(s) for the regularization parameters to use with the indicated
            method. Should be the exponent to raise to the power of 10 (eg. a `max_value`
            of 3 designates a value of 10**3). Default is 7.
        step : float or tuple[float, float], optional
            The step size(s) for iterating the parameter values from `min_value` to `max_value`.
            Should be the exponent to raise to the power of 10 (eg. a `step` of 1
            designates a value of 10**1). Default is 0.5.
        method_kwargs : dict, optional
            A dictionary of keyword arguments to pass to the selected `method` function.
            Default is None, which will use an empty dictionary.
        euclidean : bool, optional
            Only used if `opt_method` is 'U-curve'. If False (default), the optimization metric
            is the minimum of the sum of the normalized fidelity and penalty values [5]_, which is
            equivalent to the minimum city block (Manhattan) distance [9]_ from the origin of a
            normalized L-Curve [10]_. If True, the metric is the Euclidean distance from the
            origin of the normalized L-Curve, similar to [4]_ and [6]_.
        gcv_scale : float, optional
            Only used if `opt_method` is 'GCV'. The multiplier on the effective degrees of freedom
            (edf) for the modified generalized cross validation (mGCV) criteria. A value of
            1 (default) defines normal GCV, while higher values of `gcv_scale` stabilize the
            scores to make a single, global minimum value more likely. For smoothing, [11]_
            suggests using a value of 1.3 if ``len(data)`` is less than 100, otherwise 2; for
            baseline correction, larger values up to 5 or 10 empirically provide suitable results.
        n_samples : int, optional
            Only used if `opt_method` is 'GCV'. If 0 (default), will calculate the edf using
            the analytical trace. Otherwise, will use stochastic trace estimation with a matrix
            of (`N`, `n_samples`) Rademacher random variables. Using stochastic trace estimation
            will significantly decrease calculation time for most methods. Typical values should
            be between 100-200.

        Returns
        -------
        baseline : numpy.ndarray, shape (M, N)
            The baseline calculated with the optimum parameter.
        params : dict
            A dictionary with the following items:

            * 'optimal_parameter': tuple[float, float]
                The regularization parameter values that minimized the computed metric.
            * 'metric': numpy.ndarray, shape (P, Q)
                The computed metric for each pair of regularization values tested.
            * 'method_params': dict
                A dictionary containing the output parameters for the optimal fit.
                Items will depend on the selected `method`.
            * 'fidelity': numpy.ndarray, shape (P, Q)
                Only returned if `opt_method` is 'V-curve', 'L-curve', or 'U-curve'. The computed
                non-normalized fidelity term for each pair of regularization values tested. For
                most algorithms within pybaselines, this is equivalent to the weighted residual
                sum of squares (eg. ``sum(weights * (data - baseline)**2)``)
            * 'penalty': numpy.ndarray, shape (P, Q)
                Only returned if `opt_method` is 'V-curve', 'L-curve', or 'U-curve'. The computed
                non-normalized penalty values for each pair of regularization values tested.
            * 'wrss': numpy.ndarray, shape (P, Q)
                Only returned if `opt_method` is 'GCV'. The weighted residual sum of
                squares (eg. ``sum(weights * (data - baseline)**2)``) for each pair of
                regularization values tested.
            * 'edf': numpy.ndarray, shape (P, Q)
                Only returned if `opt_method` is 'GCV'. The effective degrees of freedom
                for the linear system for pair of regularization values tested.

        Raises
        ------
        ValueError
            Raised if `opt_method` is 'GCV' and the input `gcv_scale` is less than 1, if
            the keyword for the regularization parameter being varied is included in
            `method_kwargs`, or if the specified `opt_method` is not one of the supported methods.

        Notes
        -----
        `opt_method` values of 'V-Curve', 'L-Curve', and 'U-Curve' are all related to L-Curve
        optimization [10]_, which constructs a plot of fidelity versus the penalty at each value
        tested and selects the corner of the L-Curve as the optimal point. Note that, due to the
        iterative reweighting used in baseline correction, most
        methods do not result in an actual L-Curve. 'L-Curve' is the traditional method, which
        selects the point corresponding to the maximum curvature of the L-Curve, although the
        returned 'metric' parameter values represent the negative curvature so that all methods
        minimize their metric; further, this method defines the L-Curve directly using the
        fidelity and penalty terms following [1]_ and [2]_, rather than their square roots as often
        done [3]_, which simply omits a factor of 2 from the calculated curvature.

        `opt_method` 'V-Curve' minimizes the spacing between points on the L-Curve, which was
        found to typically correspond to the corner of the L-Curve [1]_. As noted above, most
        baseline correction methods do not actually create a ideal L-Curve, so 'V-Curve' is
        typically the most well-performing optimization method because it is an indirect measure
        of the stability of the reweighted solution. The exception to this is `method='beads'`,
        which often performs better with `opt_method='L-Curve'` since the V-Curve metric will
        sometimes select the point on the L-Curve with minimum curvature rather than maximum
        curvature.

        `opt_method` 'U-Curve' minimizes the sum of the normalized penalty and fidelity values
        (not to be confused with other uses of "U-Curve" in literature which minimize the sum
        of the reciprocal penalty and fidelity values), which can be seen as minimizing the
        distance from the origin on the normalized L-Curve. It is most sensitive to the selected
        `min_value` and `max_value` since it requires that the sum of the normalized penalty and
        fidelity values is roughly "U" shaped (see Figure 5 in [5]_), such that penalty
        continually decreases and fidelity continually increases as the regularization parameter
        increases (i.e. the L-Curve only contains the "L" portion). While not
        implemented, the points on the L-Curve could be pruned following the methods of [3]_ or
        [4]_ so that only the "L" portion of the L-Curve is used for better performance, although,
        as noted above, often the selected `method` will not produce an actual "L".

        'opt_method' 'GCV' minimizes the generalized cross validation score as suggested by [7]_.
        It should be noted that the method implemented here should be considered "GCV-like" since
        the effective degrees of freedom (edf) used in the GCV score is only the linear portion
        calculated from the trace of the hat matrix [11]_ used for the final baseline calculation;
        since most baseline correction methods uses iterative reweighting such that the weighting
        depends on the regularization parameter, there is a (typically minor) non-linear
        contribution of the edf that is not accounted for.

        For `opt_method` 'V-curve', 'L-curve', or 'U-curve', the multipliers on `lam` used in
        methods `drpls` or `aspls`, ``(1 - eta * weights)`` and ``alpha``, respectively, are
        omitted from the penalty term.
        Otherwise, the penalty term shows little change with varying `lam` and gives bad results.
        Likewise, for method='iasls', the penalty term from `lam_1` is omitted since its gradient
        with respect to `lam` is assumed to be 0. More advanced optimization varying both `lam`
        and `lam_1` is possible, but not supported within this method.

        Uses a grid search for optimization since the objective functions for all supported
        `opt_method` inputs are highly non-smooth (ie. many local minima) when performing
        baseline correction, due to the reliance of calculated weights on the input `lam`.
        Scalar minimization using :func:`scipy.optimize.minimize_scalar` was found to
        perform okay in most cases, but it would also not allow some methods like 'U-Curve'
        which requires calculating with all regularization parameter values before computing
        the objective.

        The range of values to test is generated using
        ``numpy.arange(min_value, max_value, step)``, so `max_value` is likely not included in
        the range of tested values.

        References
        ----------
        .. [1] Frasso, G., et al. L- and V-curves for optimal smoothing. Statistical Modelling,
            2015, 15(1), 91-111.
        .. [2] Frasso, G., et al. L-surface and V-valley for multi-dimensional smoothing parameter
            selection. Proceedings of the 28th International Workshop on Statistical Modelling,
            2013, 151-156.
        .. [3] Hansen, P.C., et al. An adaptive pruning algorithm for the discrete L-curve
            criterion. Journal of Computational and Applied Mathematics, 2007, 198, 483-492.
        .. [4] Belge, M., et al. Efficient determination of multiple regularization parameters in
            a generalized L-curve framework. Inverse Problems, 2002, 18, 1161-1183.
        .. [5] Park, A., et al. Automatic Selection of Optimal Parameter for Baseline Correction
            using Asymmetrically Reweighted Penalized Least Squares. Journal of the Institute of
            Electronics and Information Engineers, 2016, 53(3), 124-131.
        .. [6] Andriyana, Y., et al. P-splines quantile regression estimation in varying
            coefficient models. TEST, 2014, 23(1), 153-194.
        .. [7] Wei, J., et al. Two-stage iteratively reweighted smoothing splines for baseline
            correction. Chemometrics and Intelligent Laboratory Systems, 2022, 227, 104606.
        .. [8] Eilers, P. A Perfect Smoother. Analytical Chemistry, 2003, 75(14), 3631-3636.
        .. [9] https://en.wikipedia.org/wiki/Taxicab_geometry.
        .. [10] https://en.wikipedia.org/wiki/L-curve.
        .. [11] Lukas, M., et al. Practical use of robust GCV and modified GCV for spline
            smoothing. Computational Statistics, 2016, 31, 269-289.
        .. [12] https://en.wikipedia.org/wiki/Projection_matrix.

        """
        y, optimizer_obj, method_kws = self._setup_optimizer(
            data, method, method_param={'beads': 'alpha', None: 'lam'},
            method_kwargs=method_kwargs, copy_kwargs=False
        )
        if optimizer_obj.method_param in method_kws:
            # TODO maybe just warn and pop out instead? Would need to copy input kwargs in that
            # case so that the original input is not modified
            raise ValueError(
                f'{optimizer_obj.method_param} must not be specified within method_kwargs'
            )
        min_rows, min_cols = _check_scalar(min_value, desired_length=2, fill_scalar=True)[0]
        max_rows, max_cols = _check_scalar(max_value, desired_length=2, fill_scalar=True)[0]
        step_rows, step_cols = _check_scalar(step, desired_length=2, fill_scalar=True)[0]
        selected_method = opt_method.lower().replace('-', '_').replace('_', '')
        l_curve_method = selected_method in ('vcurve', 'lcurve', 'ucurve')
        lam_range_r = _param_grid(
            min_rows, max_rows, step_rows, polynomial_fit=False,
            min_size=3 if l_curve_method else 1
        )
        lam_range_c = _param_grid(
            min_cols, max_cols, step_cols, polynomial_fit=False,
            min_size=3 if l_curve_method else 1
        )
        if l_curve_method:
            baseline, params = _optimize_lcurve2d(
                y, selected_method, optimizer_obj, method_kws, lam_range_r, lam_range_c, euclidean
            )
        elif selected_method == 'gcv':
            lam_range = np.stack(
                np.meshgrid(lam_range_r, lam_range_c, indexing='ij'), axis=-1
            ).reshape(-1, 2)
            baseline, params = _optimize_gcv(
                y, optimizer_obj, method_kws, lam_range, gcv_scale, n_samples
            )
            params['optimal_parameter'] = tuple(params['optimal_parameter'])
            for key in ('wrss', 'edf', 'metric'):
                params[key] = params[key].reshape((lam_range_r.size, lam_range_c.size))
        else:
            raise ValueError(f'{opt_method} is not a supported opt_method input')

        return baseline, params


def _optimize_lcurve2d(y, opt_method, optimizer_obj, method_kws, lam_range_r, lam_range_c,
                       euclidean):
    """
    Performs L-curve optimization based on the fit fidelity and penalty.

    Parameters
    ----------
    y : numpy.ndarray, shape (M, N)
        The data to fit.
    opt_method : str
        A string denoting the L-curve-based method to use. Should already be normalized.
        Supported values, and their associated references, are:

            * 'vcurve' [1]_, [2]_
            * 'lcurve' [1]_, [2]_, [3]_, [4]_
            * 'ucurve' [5]_, [6]_

    optimizer_obj : _OptimizerHelper
        The object containing the fitting object to use and all relevant fields
        for calling the baseline method.
    method_kws : dict
        A dictionary of keyword arguments to pass to the baseline method.
    lam_range_r : numpy.ndarray, shape (P,)
        The array of `lam` values to sample along the rows.
    lam_range_c : numpy.ndarray, shape (Q,)
        The array of `lam` values to sample along the columns.
    euclidean : bool, optional
        Only used if `opt_method` is 'ucurve'. If False (default), the optimization metric
        is the minimum of the sum of the normalized fidelity and penalty values [5]_, which is
        equivalent to the minimum graph distance from the origin. If True, the metric is the
        Euclidean distance from the origin, similar to [4]_ and [5]_.

    Returns
    -------
    baseline : numpy.ndarray, shape (M, N)
        The baseline calculated with the optimum parameter.
    params : dict
        A dictionary with the following items:

        * 'optimal_parameter': tuple[float, float]
            The `lam` values that minimized the computed metric.
        * 'metric': numpy.ndarray, shape (P, Q)
            The computed metric for each pair of `lam` values tested.
        * 'method_params': dict
            A dictionary containing the output parameters for the optimal fit.
            Items will depend on the selected `method`.
        * 'fidelity': numpy.ndarray, shape (P, Q)
            Only returned if `opt_method` is 'V-curve', 'L-curve', or 'U-curve'. The computed
            non-normalized fidelity term for each `lam` value tested. For
            most algorithms within pybaselines, this is equivalent to the weighted residual
            sum of squares (eg. ``sum(weights * (data - baseline)**2)``)
        * 'penalty': numpy.ndarray, shape (P, Q)
            Only returned if `opt_method` is 'V-curve', 'L-curve', or 'U-curve'. The computed
            non-normalized penalty values for each `lam` value tested.

    References
    ----------
    .. [1] Frasso, G., et al. L- and V-curves for optimal smoothing. Statistical Modelling,
        2015, 15(1), 91-111.
    .. [2] Frasso, G., et al. L-surface and V-valley for multi-dimensional smoothing parameter
        selection. Proceedings of the 28th International Workshop on Statistical Modelling,
        2013, 151-156.
    .. [3] Hansen, P.C., et al. An adaptive pruning algorithm for the discrete L-curve
        criterion. Journal of Computational and Applied Mathematics, 2007, 198, 483-492.
    .. [4] Belge, M., et al. Efficient determination of multiple regularization parameters in
        a generalized L-curve framework. Inverse Problems, 2002, 18, 1161-1183.
    .. [5] Park, A., et al. Automatic Selection of Optimal Parameter for Baseline Correction
        using Asymmetrically Reweighted Penalized Least Squares. Journal of the Institute of
        Electronics and Information Engineers, 2016, 53(3), 124-131.
    .. [6] Andriyana, Y., et al. P-splines quantile regression estimation in varying
        coefficient models. TEST, 2014, 23(1), 153-194.

    """
    method_signature = optimizer_obj.method_signature.parameters
    spline_fit = 'spline_degree' in method_signature
    if (
        'num_eigens' in method_signature
        and None not in _check_scalar(
                method_kws.get('num_eigens', method_signature['num_eigens'].default),
                2, fill_scalar=True
            )[0]
    ):
        eigen_fit = True
    else:
        eigen_fit = False
    using_drpls = 'drpls' in optimizer_obj.method
    diff_order = _check_scalar(
        method_kws.get('diff_order', method_signature['diff_order'].default), 2, fill_scalar=True
    )[0]

    n_lams = (lam_range_r.size, lam_range_c.size)
    penalty_rows = np.empty(n_lams)
    penalty_cols = np.empty(n_lams)
    fidelity = np.empty(n_lams)
    for i, lam_r in enumerate(lam_range_r):
        for j, lam_c in enumerate(lam_range_c):
            fit_baseline, fit_params = optimizer_obj.method_call(
                y, **{optimizer_obj.method_param: (lam_r, lam_c)}, **method_kws
            )
            if eigen_fit:
                # approximately the same as taking the finite difference in each dimension, but
                # use the eigenvalues just for completeness; since eigenvalue penalty is a
                # diagonal matrix and coef is 1D, then:
                # coef.T @ diags(eigenvalues) @ coef == sum(eigenvalues * coef**2)
                system = fit_params['result']._penalized_object
                coef_sq = system.coef**2
                fit_penalty_r = (system.penalty_rows / system.lam[0]) @ coef_sq
                fit_penalty_c = (system.penalty_columns / system.lam[1]) @ coef_sq
            else:
                if spline_fit:
                    penalized_object = fit_params['result'].tck[1]  # the spline coefficients
                else:
                    # have to ensure sort order of the fit baseline since
                    # diff(y_ordered) != diff(y_disordered); spline coefficients are always
                    # sorted since they correspond to sorted x-values
                    penalized_object = _sort_array2d(fit_baseline, optimizer_obj.fitter._sort_order)

                fit_penalty_r = _wrss(np.diff(penalized_object, diff_order[0], axis=0))
                fit_penalty_c = _wrss(np.diff(penalized_object, diff_order[1], axis=1))

            fit_fidelity = _wrss(y - fit_baseline, fit_params['weights'])
            if using_drpls:
                if spline_fit:  # still need to sort the baseline
                    sorted_baseline = _sort_array2d(fit_baseline, optimizer_obj.fitter._sort_order)
                else:
                    sorted_baseline = penalized_object
                fit_fidelity += (
                    _wrss(np.diff(sorted_baseline, 1, axis=0))
                    + _wrss(np.diff(sorted_baseline, 1, axis=1))
                )

            penalty_rows[i, j] = fit_penalty_r
            penalty_cols[i, j] = fit_penalty_c
            fidelity[i, j] = fit_fidelity

    # add fidelity and penalty to params before further processing
    params = {'fidelity': fidelity, 'penalty_rows': penalty_rows, 'penalty_columns': penalty_cols}
    if opt_method == 'ucurve':
        eps = np.finfo(float).eps
        penalty_rows = (penalty_rows - penalty_rows.min()) / max(np.ptp(penalty_rows), eps)
        penalty_cols = (penalty_cols - penalty_cols.min()) / max(np.ptp(penalty_cols), eps)
        fidelity = (fidelity - fidelity.min()) / max(np.ptp(fidelity), eps)
        if euclidean:
            metric = np.sqrt(fidelity**2 + penalty_rows**2 + penalty_cols**2)
        else:  # graph distance from the origin, ie. only travelling along x, y, and z axes
            metric = fidelity + penalty_rows + penalty_cols
    else:
        step_r = np.log10(lam_range_r[1] / lam_range_r[0])
        step_c = np.log10(lam_range_c[1] / lam_range_c[0])
        if opt_method == 'vcurve':
            penalty_rows_grad = _gradient_magnitude(np.log10(penalty_rows), step_r, step_c)
            penalty_cols_grad = _gradient_magnitude(np.log10(penalty_cols), step_r, step_c)
            fidelity_grad = _gradient_magnitude(np.log10(fidelity), step_r, step_c)

            metric = np.sqrt(penalty_rows_grad**2 + penalty_cols_grad**2 + fidelity_grad**2)
        else:
            metric = -_gaussian_curvature(
                np.log10(penalty_rows), np.log10(penalty_cols), np.log10(fidelity), step_r,
                step_c
            )

    best_idx = np.unravel_index(np.argmin(metric), metric.shape)
    best_lam = (lam_range_r[best_idx[0]], lam_range_c[best_idx[1]])
    baseline, best_params = optimizer_obj.method_call(
        y, **{optimizer_obj.method_param: best_lam}, **method_kws
    )
    params.update({'optimal_parameter': best_lam, 'metric': metric, 'method_params': best_params})

    return baseline, params


def _gradient_magnitude(array, row_step=1., col_step=1.):
    """
    Calculates the magnitude of the gradient in two dimensions.

    Parameters
    ----------
    array : numpy.ndarray, shape (N, M)
        The array to calculate the gradient of.
    row_step : float, optional
        The step size along the rows. Default is 1.
    col_step : float, optional
        The step size along the columns. Default is 1.

    Returns
    -------
    numpy.ndarray, shape (N, M)
        The magnitude of the gradient of the input array.

    """
    # using edge_order=2 typically produces larger values on the edges -> reduces chance edges
    # are accidentally selected as minima
    row_gradient, col_gradient = np.gradient(array, row_step, col_step, edge_order=2)
    return np.sqrt(row_gradient**2 + col_gradient**2)


def _gaussian_curvature(X, Y, Z, row_step, col_step):
    """
    Calculates the Gaussian curvature of the surface defined by `X`, `Y` and `Z`.

    Parameters
    ----------
    X : numpy.ndarray, shape (N, M)
        The matrix of points for one dimension.
    Y : numpy.ndarray, shape (N, M)
        The matrix of points for the second dimension.
    Z : numpy.ndarray, shape (N, M)
        The matrix of points for the third dimension.
    row_step : float, optional
        The step size along the rows for `X`, `Y`, and `Z`.
    col_step : float, optional
        The step size along the columns for `X`, `Y`, and `Z`.

    Returns
    -------
    numpy.ndarray, shape (N, M)
        The Gaussian curvature at each point of the surface.

    Notes
    -----
    Equation 9 in [1]_ is a simplification assuming that the surface Z can be expressed as a
    function of X, Y (ie. a Monge patch [2]_), and in the 3D case produces Equation 15 in [2]_.
    Since the reweighting in baseline correction might make the various penalty terms not
    continuously increasing with varying lam values, safer to not use that simplification
    and instead calculate the full term from [2]_ and [3]_.

    Unlike for 2D, the sign of the Gaussian curvature does not change if the X, Y, Z axes are
    swapped among themselves.

    Skips validation for `X`, `Y`, and `Z` since this is only used internally, but for future
    reference, they need to all be the same shape (`N`, `M`) with both `N` and `M` greater or
    equal to 3.

    References
    ----------
    .. [1] Belge, M., et al. Efficient determination of multiple regularization parameters
        in a generalized L-curve framework. Inverse Problems, 2002, 18, 1161-1183.
    .. [2] Weisstein, Eric W. "Gaussian Curvature." From MathWorld--A Wolfram Resource.
        https://mathworld.wolfram.com/GaussianCurvature.html
    .. [3] Weisstein, Eric W. "Fundamental Forms." From MathWorld--A Wolfram Resource.
        https://mathworld.wolfram.com/FundamentalForms.html

    """
    dX_r, dX_c = np.gradient(X, row_step, col_step, edge_order=2)
    dY_r, dY_c = np.gradient(Y, row_step, col_step, edge_order=2)
    dZ_r, dZ_c = np.gradient(Z, row_step, col_step, edge_order=2)

    d2X_rr, d2X_rc = np.gradient(dX_r, row_step, col_step, edge_order=2)
    d2X_cc = np.gradient(dX_c, col_step, axis=1, edge_order=2)
    d2Y_rr, d2Y_rc = np.gradient(dY_r, row_step, col_step, edge_order=2)
    d2Y_cc = np.gradient(dY_c, col_step, axis=1, edge_order=2)
    d2Z_rr, d2Z_rc = np.gradient(dZ_r, row_step, col_step, edge_order=2)
    d2Z_cc = np.gradient(dZ_c, col_step, axis=1, edge_order=2)

    # stacking along a new axis makes following the math from [2] and [3] much simpler
    d_r = np.stack((dX_r, dY_r, dZ_r), axis=-1)
    d_c = np.stack((dX_c, dY_c, dZ_c), axis=-1)

    d2_rr = np.stack((d2X_rr, d2Y_rr, d2Z_rr), axis=-1)
    d2_cc = np.stack((d2X_cc, d2Y_cc, d2Z_cc), axis=-1)
    d2_rc = np.stack((d2X_rc, d2Y_rc, d2Z_rc), axis=-1)

    # first fundamental forms from [3]
    # dot products, so same as (d_r * d_r).sum(axis=-1), but faster
    # TODO slightly faster and more readable to use np.vecdot once min supported numpy is v2.0
    E = np.einsum('ijk,ijk->ij', d_r, d_r)
    F = np.einsum('ijk,ijk->ij', d_r, d_c)
    G = np.einsum('ijk,ijk->ij', d_c, d_c)

    eps = np.finfo(float).eps
    normal_vec = np.cross(d_r, d_c, axis=-1)
    normal_vec /= np.maximum(np.linalg.norm(normal_vec, axis=-1, keepdims=True), eps)

    # second fundamental forms from [3]
    # TODO same comment about replacing with np.vecdot as above
    e = np.einsum('ijk,ijk->ij', normal_vec, d2_rr)
    f = np.einsum('ijk,ijk->ij', normal_vec, d2_rc)
    g = np.einsum('ijk,ijk->ij', normal_vec, d2_cc)

    return (e * g - f**2) / np.maximum(E * G - F**2, eps)
